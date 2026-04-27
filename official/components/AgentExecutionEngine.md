# AgentExecutionEngine

> 출처: https://rllm-project.readthedocs.io/en/latest/core-concepts/execution-engine/  
> 참고: https://medium.com/@kaige.yang0110/rllm-agent-execution-engine-9d01cb15713c

---

## 개요

`AgentExecutionEngine`은 에이전트-환경 상호작용을 **오케스트레이션**하는 실행 엔진이다. rLLM 파이프라인에서 "무엇을 학습시킬 것인가(에이전트/환경)"와 "어떻게 학습시킬 것인가(RL 인프라)" 사이의 다리 역할을 한다.

핵심 책임:
1. **에피소드 실행** - agent-env 루프를 실행하고 trajectory를 수집
2. **비동기 병렬화** - 수백 개의 에피소드를 동시에 실행하여 처리량 극대화
3. **토큰 예산 관리** - 응답 길이·스텝 수·시간 제한으로 에피소드 종료 결정
4. **LLM 백엔드 추상화** - OpenAI API, verl, tinker 등 백엔드를 통일된 인터페이스로 래핑

---

## 클래스 계층

```
AgentExecutionEngine
    └── AsyncAgentExecutionEngine   # AgentPPOTrainer가 실제로 사용하는 서브클래스
```

`AsyncAgentExecutionEngine`은 별도 로직 없이 부모 클래스를 그대로 상속한다.

---

## 생성자 주요 파라미터

```python
class AgentExecutionEngine:
    def __init__(
        self,
        engine_name="openai",       # "openai" | "verl" | "tinker"
        agent_class=None,           # BaseAgent 서브클래스
        env_class=None,             # BaseEnv 서브클래스
        agent_args=None,            # agent_class(**agent_args)에 전달
        env_args=None,              # env_class.from_dict({**task, **env_args})에 전달
        n_parallel_agents=128,      # 동시 실행할 최대 에이전트-환경 쌍 수
        max_steps=5,                # 에피소드당 최대 환경 스텝 수
        max_response_length=8192,   # 에피소드당 최대 응답 토큰 수
        max_prompt_length=1024,     # 최대 프롬프트 토큰 수
        trajectory_timeout=None,    # 에피소드 타임아웃 (초), 미설정 시 1e9
        gamma=0.2,                  # MC 리턴 할인율
        api_retries=3,              # LLM API 호출 재시도 횟수
        retry_limit=3,              # trajectory 수준 재시도 횟수
        overlong_filter=False,      # 실패·초과 trajectory의 gradient 기여 제거
        ...
    )
```

**`engine_name`에 따른 LLM 백엔드:**

| `engine_name` | 백엔드 | 사용 환경 |
|---|---|---|
| `"openai"` | OpenAI Completions API | 외부 API, 평가, 소규모 실험 |
| `"verl"` | verl async rollout manager | 분산 멀티-GPU 학습 |
| `"tinker"` | TinkerEngine | 단일 머신 학습 |

---

## 에이전트-환경 실행 루프

`run_agent_trajectory_async()` 메서드가 단일 에피소드의 핵심 루프를 담당한다.

```
[초기화]
env.reset()  →  초기 observation 획득
agent.reset()
agent.update_from_env(obs, reward=0.0, done=False, info)

[스텝 루프 (max_steps 반복)]
messages = agent.chat_completions             # 프롬프트 구성
response = await get_model_response(messages) # 비동기 LLM 호출
action = agent.update_from_model(response)    # 응답 파싱 → Action

# env.step은 ThreadPoolExecutor로 블로킹 방지
obs, reward, done, info = await executor.run(env.step, action)
agent.update_from_env(obs, reward, done, info)

# 종료 조건 체크 (아래 참조)
if 종료조건: break

[에피소드 종료]
if hasattr(env, "compute_final_reward"):
    reward = await executor.run(env.compute_final_reward)
env.close()
compute_mc_return(trajectory, gamma)   # G_t = r_t + γ*G_{t+1}
```

> **설계 포인트**: env 관련 호출(`step`, `reset`, `close`)은 모두 `ThreadPoolExecutor`를 통해 실행하여 비동기 이벤트 루프가 블로킹되지 않도록 한다.

---

## 종료 조건

에피소드는 다음 조건 중 하나에 해당하면 종료된다:

| 종료 이유 | 트리거 |
|---|---|
| `ENV_DONE` | `env.step`이 `done=True` 반환 |
| `MAX_STEPS` | `max_steps` 반복 도달 |
| `TRUNCATION` | 누적 응답 토큰 수 ≥ `max_response_length` |
| `TIMEOUT` | 경과 시간 ≥ `trajectory_timeout` |
| `ENV_TIMEOUT` | `env.step` 호출 자체가 타임아웃 |
| `PROMPT_TRUNCATION` | 스텝별 프롬프트가 `max_prompt_length` 초과 (`enforce_max_prompt_length=True` 시) |

---

## 주요 공개 메서드

### `update_envs_and_agents(envs, agents)`
학습 배치 시작 전 `AgentPPOTrainer`가 호출한다. 미리 초기화된 `BaseEnv`·`BaseAgent` 인스턴스 목록을 등록한다.

---

### `async trajectory_generator(reset_seed, timing_raw, mode, **kwargs)`
학습 시 사용하는 **기본 비동기 제너레이터**. `asyncio.as_completed`로 완료되는 trajectory를 즉시 yield하며, `Semaphore(n_parallel_agents)`로 동시 실행 수를 제한한다.

```python
async for item in engine.trajectory_generator(mode="Token", ...):
    # 완료된 trajectory부터 순서 없이 yield됨
    process(item)
```

---

### `async execute_tasks(tasks: list[dict]) -> list[Trajectory]`
오프라인 추론용 배치 API. `agent_class`와 `env_class`를 직접 받아 on-the-fly로 인스턴스를 생성한다.

```python
# env 인스턴스화 방식
env = env_class.from_dict({**task, **env_args})   # task: 태스크별 데이터, env_args: 공통 설정
agent = agent_class(**agent_args)
```

반환값: 입력 순서가 보장된 `list[Trajectory]`.

```python
trajectories = asyncio.run(engine.execute_tasks(tasks))
```

---

## 반환 모드 (mode 파라미터)

`trajectory_generator`와 내부 실행 메서드는 `mode` 파라미터로 반환 형식을 선택한다:

| 모드 | 반환 타입 | 주요 내용 | 사용 시점 |
|---|---|---|---|
| `"Text"` | `Trajectory` | 전체 스텝·보상·MC 리턴 객체 | 평가, 디버깅 |
| `"Token"` | `dict` (텐서) | 토큰 ID, 응답 마스크, 보상 | 학습 (trajectory 수준 어드밴티지) |
| `"Step"` | `dict` (문자열) | 스텝별 프롬프트/응답 | 학습 (스텝 수준 어드밴티지) |
| `"Conversation"` | `list[dict]` | OpenAI 메시지 포맷 원문 | 디버깅 |

**학습 시**: 기본적으로 `"Token"` 모드를 사용하며, `stepwise_advantage` 활성화 시 `"Step"` 모드로 전환된다.

---

## 병렬화 아키텍처

```
AgentPPOTrainer.generate_agent_trajectories_async()
    └── Thread(runner)
            └── asyncio.run(consume())
                    └── async for item in engine.trajectory_generator(...)
                            └── Semaphore(n_parallel_agents)  ←─ 동시 실행 상한
                                    └── run_agent_trajectory_with_retry()  [retry_limit=3]
                                            └── run_agent_trajectory_async()
                                                    ├── LLM 호출: 완전 비동기 (OpenAI/verl API)
                                                    └── Env 호출: ThreadPoolExecutor(max_workers)
```

**`n_parallel_agents` 기본값 계산:**
```python
n_parallel_agents = train_batch_size × rollout_n   # 배치 내 전체 rollout 수
```
예: 배치 크기 64, 프롬프트당 4개 rollout → `n_parallel_agents = 256`

`asyncio.as_completed` 덕분에 빠르게 완료된 trajectory는 느린 것을 기다리지 않고 즉시 처리된다.

---

## AgentPPOTrainer와의 연결 (전체 흐름)

```
AgentPPOTrainer.fit_agent()
  │
  ├── [1] init_envs_and_agents(batch)
  │         for each task in batch:
  │             env = env_class.from_dict({**env_args, **task})
  │             agent = agent_class(**agent_args)
  │         engine.update_envs_and_agents(envs, agents)
  │
  ├── [2] generate_agent_trajectory()   [mode="Token"]
  │         engine.trajectory_generator(mode="Token")
  │             → 토큰 dict 목록
  │             → _transform_agent_trajectories()
  │             → DataProto (input_ids, response, response_mask, token_level_scores, ...)
  │
  └── [3] PPO 어드밴티지 계산 + 액터 업데이트
              DataProto → verl/tinker 학습 루프
```

**`overlong_filter` 동작**: `overlong_filter=True`이고 trajectory가 `TRUNCATION`·`MAX_STEPS`·`TIMEOUT`으로 종료되었으며 `reward == 0`이면, `response_mask`를 전부 0으로 설정한다. 실패한 trajectory가 gradient에 기여하지 않도록 방지하는 필터다.

---

## 주요 YAML 설정

```yaml
rllm:
  agent:
    max_steps: 5
    trajectory_timeout: 3600
    overlong_filter: false
    agent_args: {}
    engine_args:
      n_parallel_agents: 256
  env:
    env_args: {}
  filter_token_mismatch: true   # 토큰 불일치 trajectory 마스킹
  stepwise_advantage:
    enable: false               # true면 "Step" 모드로 전환
data:
  max_response_length: 8192
  max_prompt_length: 1024
  train_batch_size: 64
actor_rollout_ref:
  rollout:
    n: 4                        # 프롬프트당 rollout 수
```

---

## 관련 컴포넌트

| 컴포넌트 | 관계 |
|---|---|
| `BaseAgent` | 엔진이 `reset()`, `update_from_env()`, `update_from_model()`, `chat_completions`를 호출 |
| `BaseEnv` | 엔진이 `from_dict()`로 초기화 후 `reset()`, `step()`, `close()`를 호출 |
| `AgentPPOTrainer` | 엔진의 상위 호출자. 배치 준비 → trajectory 수집 → RL 업데이트 오케스트레이션 |
| `Trajectory` | 엔진이 수집하는 에피소드 기록. PPO 학습의 기반 데이터 |
| `DataProto` | trajectory를 verl/tinker 학습 루프에 전달하기 위한 텐서 포맷 |
