# Section 2. 핵심 컴포넌트 Deep Dive

> 소요 시간: 25분  
> 목표: 각 컴포넌트의 역할과 인터페이스를 코드 수준에서 이해

컴포넌트를 아래 순서로 살펴본다. 데이터가 흐르는 방향을 따라가면 전체 그림이 잡힌다.

```
BaseAgent  +  BaseEnv
      ↓
AgentExecutionEngine  (trajectory 수집·병렬화)
      ↓
AgentTrainer  (RL 학습 루프)
```

---

## 2-1. BaseAgent — 정책(Policy) 정의하기

### 역할

에이전트는 **환경의 관찰을 받아 → LLM에 전달할 메시지를 구성하고 → LLM 응답을 행동으로 변환**하는 역할을 한다.

RL 용어로: `BaseAgent`는 **정책 함수(policy function)** 다.

### 반드시 구현할 인터페이스

```python
from rllm import BaseAgent
from rllm.data import Action

class MyAgent(BaseAgent):
    
    def reset(self) -> None:
        """새 에피소드 시작 시 내부 상태 초기화."""
        self.messages = []
    
    def update_from_env(self, observation, reward, done, info) -> None:
        """환경으로부터 피드백을 받아 메시지 히스토리 업데이트.
        
        observation: 환경이 보내는 관찰값 (문제 텍스트, 도구 실행 결과 등)
        reward:      이 스텝의 보상 (첫 스텝은 0.0)
        done:        에피소드 종료 여부
        info:        추가 메타데이터
        """
        self.messages.append({"role": "user", "content": observation})
    
    def update_from_model(self, response) -> Action:
        """LLM 응답을 받아 행동(Action)으로 변환.
        
        실제 행동값 추출이 이 메서드의 핵심 책임이다.
        """
        self.messages.append({"role": "assistant", "content": response.text})
        return Action(value=response.text)
    
    @property
    def chat_completions(self):
        """LLM에 전달할 메시지 목록. AgentExecutionEngine이 읽어간다."""
        return self.messages
```

### 핵심 설계 포인트: 에이전트는 LLM을 직접 호출하지 않는다

```
일반적인 에이전트 코드:           rLLM 에이전트:
─────────────────────────       ──────────────────────────────
response = openai.chat(         messages = agent.chat_completions
    messages=messages           # 메시지 준비만 함
)                               
                                # 실제 호출은 AgentExecutionEngine이:
                                response = await llm_backend(messages)
                                # → 비동기, 병렬, 재시도 모두 자동 처리
```

에이전트는 **메시지 포맷만 준비**하고, 실제 LLM 호출은 `AgentExecutionEngine`이 담당한다.
이 분리 덕분에 수백 개의 에이전트를 동시에 비동기로 실행할 수 있다.

### 실전 예시: MathAgent

```python
class MathAgent(BaseAgent):
    def __init__(self):
        self.instruction = (
            "Let's think step by step, "
            "and put your final answer within \\boxed{}."
        )
        self.messages = []

    def reset(self):
        self.messages = []

    def update_from_env(self, observation, reward, done, info):
        if not self.messages:
            # 에피소드 첫 스텝: 시스템 프롬프트 추가
            self.messages.append({"role": "system", "content": self.instruction})
        self.messages.append({"role": "user", "content": observation})

    def update_from_model(self, response) -> Action:
        self.messages.append({"role": "assistant", "content": response.text})
        return Action(value=response.text)

    @property
    def chat_completions(self):
        return self.messages
```

---

## 2-2. BaseEnv — 환경과 보상 함수 설계

### 역할

환경은 **태스크를 제공하고, 에이전트의 행동을 평가하여 보상을 반환**한다.

RL 용어로: `BaseEnv`는 **환경(Environment)** 이다. 인터페이스는 OpenAI Gymnasium과 동일하다.

### 반드시 구현할 인터페이스

```python
from rllm import BaseEnv
from rllm.data import Action

class MyEnv(BaseEnv):

    @staticmethod
    def from_dict(env_args: dict) -> "MyEnv":
        """AgentExecutionEngine이 환경을 초기화할 때 사용하는 팩토리 메서드.
        
        env_args = 공통 설정 + 태스크별 데이터(question, answer 등)가 합쳐진 딕셔너리
        """
        return MyEnv(
            question=env_args["question"],
            answer=env_args["answer"],
        )

    def reset(self) -> tuple:
        """에피소드 초기화. 초기 관찰값과 메타데이터를 반환."""
        return self.question, {"task_id": self.task_id}

    def step(self, action: Action) -> tuple:
        """에이전트 행동 평가. 보상 함수의 핵심 구현 위치.
        
        반환: (다음 관찰값, 보상, terminated, truncated, info)
        """
        reward = self._evaluate(action.value)
        done = reward > 0 or self.attempts >= self.max_attempts
        return "", reward, done, False, {}
```

### Gymnasium 인터페이스와의 비교

```
Gymnasium:    obs, info = env.reset()
BaseEnv:      obs, info = env.reset()            # 동일

Gymnasium:    obs, reward, terminated, truncated, info = env.step(action)
BaseEnv:      obs, reward, terminated, truncated, info = env.step(action)  # 동일
```

RL 연구자에게 완전히 익숙한 인터페이스다.

### 보상 함수 설계 원칙

보상 함수는 `step()` 내부에서 호출된다. **에이전트 코드와 완전히 분리**되어 있으므로, 같은 에이전트를 다른 보상 체계로 재사용할 수 있다.

| 태스크 유형 | 보상 방식 | 예시 |
|---|---|---|
| 수학 추론 | 정답 여부 (0 또는 1) | `math_reward_fn(response, answer)` |
| 코드 생성 | 테스트 통과 수 / 실행 결과 정확도 | 코드 실행 후 결과 비교 |
| 도구 사용 | 최종 실행 결과의 정확도 | 도구 출력값 평가 |
| 멀티에이전트 | Judge 에이전트가 보상 생성 | Solver-Judge 워크플로우 |

### 실전 예시: MathEnv

```python
from rllm.reward import math_reward_fn  # rLLM 내장 수학 보상 함수

class MathEnv(BaseEnv):
    def __init__(self, question: str, answer: str, max_attempts: int = 3):
        self.question = question
        self.answer = answer
        self.max_attempts = max_attempts
        self.attempts = 0

    @staticmethod
    def from_dict(env_args: dict) -> "MathEnv":
        return MathEnv(
            question=env_args["question"],
            answer=env_args["answer"],
            max_attempts=env_args.get("max_attempts", 3),
        )

    def reset(self):
        self.attempts = 0
        return self.question, {"max_attempts": self.max_attempts}

    def step(self, action: Action):
        self.attempts += 1
        reward = math_reward_fn(action.value, self.answer)  # 정답: 1.0, 오답: 0.0
        terminated = reward > 0.0 or self.attempts >= self.max_attempts
        
        # 자기수정(self-correction) 피드백
        if not terminated:
            feedback = "Your answer is incorrect. Please try again."
        else:
            feedback = ""
        
        return feedback, reward, terminated, False, {"attempts": self.attempts}
```

---

## 2-3. AgentExecutionEngine — 병렬 Trajectory 수집

### 역할

에이전트와 환경 사이의 상호작용을 **오케스트레이션**하는 실행 엔진이다.

4가지 핵심 책임:
1. **에피소드 실행** — agent-env 루프를 실행하고 trajectory 수집
2. **비동기 병렬화** — 수백 개의 에피소드를 동시에 실행
3. **토큰 예산 관리** — 응답 길이·스텝 수·시간 제한으로 에피소드 종료 결정
4. **LLM 백엔드 추상화** — OpenAI API, verl, tinker를 통일된 인터페이스로 래핑

### 에피소드 실행 흐름

```
[에피소드 초기화]
env = env_class.from_dict({**env_args, **task})
obs, info = env.reset()
agent.reset()
agent.update_from_env(obs, reward=0.0, done=False, info=info)

[스텝 루프 (max_steps 반복)]
  messages = agent.chat_completions          # 1. 프롬프트 구성
  response = await llm_backend(messages)     # 2. LLM 비동기 호출
  action = agent.update_from_model(response) # 3. 응답 파싱 → Action
  obs, reward, done, _, info = env.step(action)  # 4. 환경 스텝
  agent.update_from_env(obs, reward, done, info)  # 5. 피드백 수신
  if done: break

[에피소드 종료]
compute_mc_return(trajectory, gamma)  # 몬테카를로 리턴 계산
```

### 에피소드 종료 조건

| 종료 이유 | 트리거 |
|---|---|
| `ENV_DONE` | `env.step`이 `done=True` 반환 (목표 달성 또는 최대 시도 초과) |
| `MAX_STEPS` | `max_steps` 반복 횟수 도달 |
| `TRUNCATION` | 누적 응답 토큰 수 ≥ `max_response_length` |
| `TIMEOUT` | 경과 시간 ≥ `trajectory_timeout` |
| `ENV_TIMEOUT` | `env.step` 호출 자체가 타임아웃 |
| `PROMPT_TRUNCATION` | 스텝별 프롬프트가 `max_prompt_length` 초과 |

### 병렬화 아키텍처

```
AgentTrainer
  └── Thread(runner)
        └── asyncio.run(consume())
              └── async for trajectory in engine.trajectory_generator()
                    └── Semaphore(n_parallel_agents=256)  ← 동시 실행 상한
                          └── run_agent_trajectory_with_retry()  [retry=3]
                                ├── LLM 호출: 완전 비동기 (await)
                                └── Env 호출: ThreadPoolExecutor (블로킹 방지)
```

- `asyncio.as_completed`: 빠른 trajectory부터 즉시 처리. 느린 에피소드를 기다리지 않음
- `ThreadPoolExecutor`: 환경의 `step()` 호출이 비동기 이벤트 루프를 블로킹하지 않도록 분리

### 주요 파라미터

```python
AgentExecutionEngine(
    engine_name="verl",      # "openai" | "verl" | "tinker"
    n_parallel_agents=256,   # 동시 실행 에피소드 수 (배치_크기 × rollout_n)
    max_steps=5,             # 에피소드당 최대 스텝
    max_response_length=8192,# 최대 응답 토큰
    overlong_filter=False,   # True: 실패·초과 trajectory의 gradient 기여 제거
)
```

---

## 2-4. AgentTrainer — RL 학습 루프 오케스트레이션

### 역할

`AgentTrainer`는 **사용자용 퍼사드(facade)**다. 설정만 받고 내부 트레이너를 자동으로 선택·실행한다.

```python
# 사용자가 보는 인터페이스 (단순)
trainer = AgentTrainer(
    agent_class=MathAgent,
    env_class=MathEnv,
    train_dataset=train_ds,
    val_dataset=val_ds,
    config={
        "data.train_batch_size": 64,
        "actor_rollout_ref.rollout.n": 4,    # 프롬프트당 rollout 수 (GRPO용)
        "algorithm.adv_estimator": "grpo",
    },
    backend="verl",
)
trainer.train()
```

### `fit_agent()` 학습 루프 8단계

```
for epoch in total_epochs:
  for batch in train_dataloader:
    │
    ├── [1] 배치 준비
    │       batch.repeat(n=4)  → 프롬프트당 4개 rollout 생성 (GRPO)
    │
    ├── [2] 환경/에이전트 초기화
    │       env = MathEnv.from_dict({**env_args, **task})
    │       agent = MathAgent(**agent_args)
    │
    ├── [3] Trajectory 수집 (AgentExecutionEngine)
    │       256개 에피소드 비동기 병렬 실행
    │       → DataProto (토큰·보상·마스크 텐서)
    │
    ├── [4] 보상 계산
    │       각 trajectory의 최종 reward 확정
    │
    ├── [5] Rejection Sampling (선택적)
    │       solve_none 제거 (모두 실패 → 학습 신호 없음)
    │       solve_all 제거 (모두 성공 → 어드밴티지 = 0)
    │
    ├── [6] 어드밴티지 계산
    │       log_prob(actor) + ref_log_prob(ref_policy)
    │       → compute_advantage(adv_estimator="grpo")
    │
    ├── [7] 모델 업데이트
    │       actor_rollout_wg.update_actor(batch)
    │
    └── [8] 검증·로깅
            _validate_agent()  (test_freq 스텝마다)
            wandb.log(metrics)
```

### 지원 RL 알고리즘

| 알고리즘 | 설정값 | Critic 필요 | 특징 |
|---|---|---|---|
| PPO + GAE | `"gae"` | 필요 | 안정적, value function 학습 |
| GRPO | `"grpo"` | 불필요 | 메모리 효율적, 그룹 내 상대 어드밴티지 |
| REINFORCE++ | `"reinforce_plus_plus"` | 불필요 | 기본 정책 기울기 개선 |
| RLOO | `"rloo"` | 불필요 | Leave-One-Out 추정 |

### GRPO 동작 원리

```
같은 프롬프트로 4개 rollout 생성:
  rollout_1: "\\boxed{42}"   → reward = 1.0  (정답)
  rollout_2: "\\boxed{41}"   → reward = 0.0  (오답)
  rollout_3: "\\boxed{42}"   → reward = 1.0  (정답)
  rollout_4: "\\boxed{43}"   → reward = 0.0  (오답)

그룹 평균 보상 = 0.5
어드밴티지:
  rollout_1: 1.0 - 0.5 = +0.5  (평균보다 좋음 → 강화)
  rollout_2: 0.0 - 0.5 = -0.5  (평균보다 나쁨 → 억제)
```

Critic 네트워크 없이 그룹 내 비교만으로 어드밴티지를 계산하므로 메모리 효율적이다.

---

> **핵심 요약**
> - `BaseAgent`: 메시지 구성 + 응답 파싱만. LLM 직접 호출 안 함
> - `BaseEnv`: Gymnasium과 동일한 인터페이스. 보상 함수가 이 안에 위치
> - `AgentExecutionEngine`: 수백 개 에피소드를 비동기 병렬로 실행
> - `AgentTrainer`: 8단계 학습 루프를 자동 실행. 사용자는 설정만 제공

---

**다음 섹션**: [Section 3. rLLM SDK](../03_sdk/README.md)
