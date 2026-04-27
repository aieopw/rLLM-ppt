# AgentTrainer

> 출처: https://rllm-project.readthedocs.io/en/latest/core-concepts/agent_trainer/  
> 참고: https://medium.com/@kaige.yang0110/rllm-train-llm-for-tool-use-45f48dcfe058

---

## 개요

`AgentTrainer`는 rLLM의 **RL 학습 루프 오케스트레이터**다. trajectory 수집(AgentExecutionEngine)과 모델 업데이트(PPO/GRPO 등 RL 알고리즘)를 연결하여 전체 학습 파이프라인을 실행한다.

역할 요약:
- 데이터셋 → 환경/에이전트 초기화 → trajectory 수집 → 보상 계산 → 어드밴티지 추정 → 모델 업데이트 사이클 반복
- 사용자는 `agent_class`, `env_class`, `config`만 전달하면 나머지는 트레이너가 처리

---

## AgentTrainer vs AgentPPOTrainer

두 클래스는 **역할이 다른 별개의 클래스**다:

| 클래스 | 위치 | 역할 |
|---|---|---|
| `AgentTrainer` | `rllm/trainer/agent_trainer.py` | **사용자용 퍼사드(facade)**. 설정만 받고 내부 트레이너를 띄우는 얇은 래퍼 |
| `AgentPPOTrainer` | `rllm/trainer/verl/agent_ppo_trainer.py` | **실제 학습 엔진**. PPO 루프·어드밴티지·모델 업데이트를 직접 수행 |

사용자는 `AgentTrainer`만 직접 다루고, `AgentPPOTrainer`는 Ray 원격 액터 내부에서 자동으로 생성된다.

---

## AgentTrainer (퍼사드) 사용법

```python
from rllm import AgentTrainer

trainer = AgentTrainer(
    agent_class=MyAgent,         # BaseAgent 서브클래스
    env_class=MyEnv,             # BaseEnv 서브클래스
    agent_args={"max_len": 512},
    env_args={"max_attempts": 3},
    train_dataset=train_ds,
    val_dataset=val_ds,
    config={
        "data.train_batch_size": 64,
        "actor_rollout_ref.rollout.n": 4,
        "rllm.agent.max_steps": 5,
        "algorithm.adv_estimator": "grpo",
    },
    backend="verl",              # "verl" | "tinker" (deprecated)
)
trainer.train()
```

---

## 트레이너 변형

`backend="verl"`에서 사용 패턴에 따라 내부적으로 다른 트레이너 클래스가 선택된다:

| 클래스 | 사용 시점 | 핵심 차별점 |
|---|---|---|
| `AgentPPOTrainer` | 기본 (agent_class + env_class) | 커스텀 BaseAgent/BaseEnv 기반 |
| `AgentWorkflowPPOTrainer` | workflow_class 전달 시 | Solver-Judge 등 멀티에이전트 워크플로우 |
| `AgentSdkTrainer` | agent_run_func 전달 시 | 기존 에이전트 코드를 함수로 래핑 |
| `PipelineAgentPPOTrainer` | 비-hybrid-engine 설정 시 | 액터/롤아웃 워커 분리 |

---

## 전체 학습 스택 (Call Stack)

```
AgentTrainer.train()
    └── _train_verl()
          └── Ray 원격 TaskRunner.run()
                ├── GPU 워커 그룹 생성 (actor, critic, ref_policy)
                ├── AgentPPOTrainer 인스턴스화
                ├── trainer.init_workers()   ← AsyncAgentExecutionEngine 생성
                └── trainer.fit_agent()      ← 학습 루프
```

`init_workers()`는 verl의 분산 워커(FSDP/Megatron 기반)를 Ray 액터로 초기화하고, `AsyncAgentExecutionEngine`을 생성하여 학습 준비를 마친다.

---

## `fit_agent()` 학습 루프

```
for epoch in total_epochs:
  for batch in train_dataloader:
    │
    ├── [1] 배치 준비
    │       batch.repeat(n=rollout.n)   # 프롬프트당 n개 rollout 생성
    │
    ├── [2] 환경/에이전트 초기화
    │       init_envs_and_agents(batch)
    │       engine.update_envs_and_agents(envs, agents)
    │
    ├── [3] Trajectory 수집
    │       generate_agent_trajectory()   →   DataProto (토큰·보상·마스크)
    │
    ├── [4] 보상 계산
    │       reward_fn(batch)   또는   rm_wg.compute_rm_score(batch)
    │
    ├── [5] Rejection Sampling (선택)
    │       solve_none 그룹 제거 (모두 실패)
    │       solve_all 그룹 제거 (모두 성공, 학습 신호 없음)
    │
    ├── [6] 어드밴티지 계산
    │       actor_rollout_wg.compute_log_prob(batch)
    │       ref_policy_wg.compute_ref_log_prob(batch)
    │       compute_advantage(batch, adv_estimator=config.algorithm.adv_estimator)
    │
    ├── [7] 모델 업데이트
    │       critic_wg.update_critic(batch)   (critic 사용 시)
    │       actor_rollout_wg.update_actor(batch)
    │
    └── [8] 검증·로깅
            _validate_agent()   (test_freq 스텝마다)
            logger.log(metrics)
```

---

## DataProto: 학습 데이터 포맷

`DataProto`는 verl의 통합 데이터 컨테이너로, trajectory 수집 결과를 모델 업데이트에 전달하는 역할을 한다.

**텐서 배치** (shape: `[B, seq_len]`):

| 필드 | 설명 |
|---|---|
| `input_ids` | 프롬프트 + 응답 전체 토큰 |
| `responses` | 응답 토큰만 분리 |
| `response_mask` | loss 계산 대상 마스크 (도구 토큰 등 제외) |
| `token_level_scores` | 스텝별 보상 (마지막 토큰에 배치) |
| `advantages` | 어드밴티지 추정값 |
| `old_log_probs` | 수집 시점의 액터 로그 확률 |

**비-텐서 배치** (`non_tensor_batch`):

| 필드 | 설명 |
|---|---|
| `uid` | 프롬프트별 고유 ID (GRPO 그룹핑 기준) |
| `is_last_step` | 에피소드 마지막 스텝 여부 (stepwise_advantage 시) |
| `extra_info` | 데이터셋의 원본 환경 설정 JSON |

---

## 지원 RL 알고리즘

`config.algorithm.adv_estimator`로 선택:

| 값 | 알고리즘 | Critic 필요 여부 |
|---|---|---|
| `"gae"` | PPO + Generalized Advantage Estimation | 필요 |
| `"grpo"` | Group Relative Policy Optimization | 불필요 |
| `"reinforce_plus_plus"` | REINFORCE++ (분산 감소) | 불필요 |
| `"rloo"` | REINFORCE Leave-One-Out | 불필요 |
| `"rloo_vectorized"` | 벡터화 RLOO | 불필요 |

**GRPO 동작 원리**: `rollout.n > 1`로 동일 프롬프트에 여러 trajectory를 생성하고, UID로 그룹핑하여 그룹 내 평균 보상 대비 상대적 어드밴티지를 계산한다.

---

## 주요 고급 기능

### Rejection Sampling
`config.rllm.rejection_sample.enable = True` + `multiplier` (데이터 과잉 생성 비율)

- `solve_none`: UID의 모든 trajectory가 실패 → 드롭 (학습 신호 없음)
- `solve_all`: UID의 모든 trajectory가 성공 → 드롭 (GRPO에서 어드밴티지 = 0)
- `solve_partial`: 일부 성공 → 학습에 사용

보통 `multiplier=2~4`로 설정하여 필터링 후 원하는 배치 크기를 확보한다.

---

### Stepwise Advantage
`config.rllm.stepwise_advantage.enable = True`

멀티-턴 에피소드에서 각 스텝에 독립적인 크레딧을 부여하는 방식:

| 모드 | 동작 |
|---|---|
| `"per_step"` | 각 스텝을 독립 샘플로 취급. Monte Carlo 리턴을 스텝별 보상으로 사용 |
| `"broadcast"` | 마지막 스텝의 어드밴티지를 에피소드 내 모든 스텝에 전파 |

---

### 멀티에이전트 학습 (Solver-Judge)

`AgentWorkflowPPOTrainer`를 통해 지원. 트레이너 자체는 단일 에이전트이며, 멀티에이전트 로직은 `workflow_class` 내부에 캡슐화된다.

```python
trainer = AgentTrainer(
    workflow_class=SolverJudgeWorkflow,
    workflow_args={
        "solver_class": SolverAgent,
        "judge_class": JudgeAgent,
    },
    ...
)
```

---

## 주요 YAML 설정 경로

```yaml
rllm:
  agent:
    max_steps: 5
    trajectory_timeout: null
    overlong_filter: false
    engine_args:
      n_parallel_agents: 256
  rejection_sample:
    enable: false
    multiplier: 1
  stepwise_advantage:
    enable: false
    mode: broadcast
algorithm:
  adv_estimator: grpo
actor_rollout_ref:
  rollout:
    n: 4           # GRPO 그룹 크기
    mode: async    # AgentPPOTrainer 필수 설정
data:
  train_batch_size: 64
  max_response_length: 8192
trainer:
  total_epochs: 3
  test_freq: 100
  logger: ["wandb"]
```

---

## 관련 컴포넌트

| 컴포넌트 | 관계 |
|---|---|
| `BaseAgent` | 트레이너가 `agent_class(**agent_args)`로 인스턴스화하여 엔진에 전달 |
| `BaseEnv` | 트레이너가 `env_class.from_dict({**env_args, **task})`로 인스턴스화하여 엔진에 전달 |
| `AgentExecutionEngine` | `fit_agent()` 루프에서 trajectory 수집 담당. `DataProto` 형태로 반환 |
| `DataProto` | trajectory 데이터를 verl/tinker 학습 루프에 전달하는 통합 데이터 포맷 |
| `rllm SDK` | `AgentSdkTrainer` 경로를 통해 기존 에이전트 코드를 학습 가능한 형태로 래핑 |
