# Section 5. 고급 기능 — 실전 활용

> 소요 시간: 5분  
> 목표: rLLM의 차별화된 고급 기능 이해

---

## 5-1. 멀티에이전트 학습: Solver-Judge 워크플로우

### 아이디어

단일 에이전트 RL의 한계: 보상 함수를 사람이 직접 설계해야 한다.  
**Solver-Judge 방식**: 보상 함수 자체를 또 다른 LLM(Judge)이 담당하고, Solver와 Judge를 **동시에 RL로 최적화**한다.

```
┌─────────────┐   문제 제출      ┌─────────────┐
│   데이터셋   │ ──────────────► │   Solver    │
└─────────────┘                 │  (풀이 생성) │
                                └──────┬──────┘
                                       │ 풀이
                                       ▼
                                ┌─────────────┐
                                │    Judge    │
                                │  (풀이 평가) │
                                └──────┬──────┘
                                       │ 보상 신호
                         ┌─────────────┴──────────────┐
                         │             │               │
                         ▼             ▼               │
                   Solver 학습   Judge 학습            │
                  (더 좋은 풀이) (더 정확한 평가)       │
                         │                             │
                         └─────────────────────────────┘
                                   반복
```

### 구현

```python
from rllm import AgentTrainer

trainer = AgentTrainer(
    workflow_class=SolverJudgeWorkflow,
    workflow_args={
        "solver_class": SolverAgent,
        "judge_class": JudgeAgent,
    },
    train_dataset=dataset,
    config={...},
    backend="verl",
)
trainer.train()
```

### Per-role 어드밴티지

역할마다 다른 RL 알고리즘을 적용할 수 있다.

```python
config = {
    "traj_group_adv_estimator_map": {
        "solver": "grpo",       # Solver: 그룹 상대 어드밴티지
        "judge": "reinforce",   # Judge: 기본 정책 기울기
    }
}
```

Solver는 같은 문제에 대해 여러 풀이를 비교(GRPO)하고, Judge는 각 평가의 절대적 품질을 학습(REINFORCE)하는 것이 자연스럽기 때문이다.

---

## 5-2. Rejection Sampling — 학습 효율 향상

### 문제

RL 학습 중 두 가지 쓸모없는 데이터가 생긴다.

1. **모두 실패한 그룹** (`solve_none`): 같은 프롬프트에 n개의 rollout이 전부 실패(reward=0)  
   → GRPO 어드밴티지가 모두 음수 → 학습이 단순 억제만 됨

2. **모두 성공한 그룹** (`solve_all`): 같은 프롬프트에 n개의 rollout이 전부 성공(reward=1)  
   → GRPO 어드밴티지가 모두 0 → 학습 신호가 없음

### 해결

```python
config = {
    "rllm.rejection_sample.enable": True,
    "rllm.rejection_sample.multiplier": 2,  # 필요량의 2배 rollout 생성
}
```

```
총 128개 프롬프트, rollout_n=4, multiplier=2

1단계: 256개 프롬프트 rollout 실행 (128 × 2)
2단계: solve_none 제거 (전부 실패 그룹)
        solve_all  제거 (전부 성공 그룹)
3단계: 남은 데이터에서 128 × 4 = 512개 선택
        → 학습에 의미 있는 데이터만 사용
```

**효과**: 실제 학습에 기여하는 데이터 비율 증가 → 학습 효율 향상.

---

## 5-3. Stepwise Advantage — 멀티-턴 크레딧 할당

### 문제

멀티-턴 에피소드에서 에피소드 전체에 하나의 보상을 부여하면, 중간 스텝들의 기여도를 정확히 알 수 없다.

```
스텝 1: 검색 실행  → 어떤 기여를 했는가?
스텝 2: 결과 분석  → 어떤 기여를 했는가?
스텝 3: 최종 답변  → reward = 1.0 (정답)
```

### 해결

```yaml
rllm:
  stepwise_advantage:
    enable: true
    mode: "per_step"   # 또는 "broadcast"
```

#### `per_step` 모드

각 스텝을 독립적인 학습 샘플로 취급한다. Monte Carlo 리턴(`G_t = r_t + γ·G_{t+1}`)을 스텝별 보상으로 사용한다.

```
스텝 1: G_1 = r_1 + 0.2 × G_2
스텝 2: G_2 = r_2 + 0.2 × G_3
스텝 3: G_3 = r_3  (최종 보상)
```

#### `broadcast` 모드

마지막 스텝의 어드밴티지를 에피소드 내 모든 스텝에 동일하게 전파한다. 구현이 단순하고 수렴이 안정적이다.

---

## 5-4. VLM 및 LoRA 지원

### Vision-Language Model (VLM) 학습

이미지를 입력으로 받아 텍스트를 생성하는 멀티모달 모델 학습이 가능하다.

```python
# verl 백엔드에서 공식 지원
trainer = AgentTrainer(
    agent_class=VLMAgent,    # 이미지 + 텍스트 처리
    env_class=Geo3KEnv,      # 기하학 문제 (이미지 포함)
    config={...},
    backend="verl",
)
```

지원 모델: Qwen-2.5-VL, Kimi-VL 등

### LoRA 파인튜닝

전체 파라미터를 업데이트하지 않고 저랭크 행렬(Low-Rank Adaptation)만 학습한다.

```yaml
# verl 백엔드 설정
actor_rollout_ref.actor:
  lora_rank: 16
  lora_alpha: 32
  lora_target_modules: ["q_proj", "v_proj"]
```

- GPU 메모리 사용량 대폭 감소
- 소수 GPU 환경에서도 대형 모델 RL 학습 가능

---

## 5-5. overlong_filter — 실패 Trajectory 필터링

```yaml
rllm.agent.overlong_filter: true
```

에피소드가 `TRUNCATION`이나 `TIMEOUT`으로 종료되고 reward = 0이면, 해당 trajectory의 `response_mask`를 전부 0으로 설정한다.

**효과**: 불완전한(잘린) trajectory가 gradient에 기여하지 않도록 방지.

---

> **핵심 요약**
> - **Solver-Judge**: 보상 함수 자체를 RL로 학습 — 역할별 다른 알고리즘 적용 가능
> - **Rejection Sampling**: 학습 신호가 없는 데이터(전부 성공/실패)를 필터링
> - **Stepwise Advantage**: 멀티-턴 에피소드에서 각 스텝의 기여도를 정확히 계산
> - **VLM + LoRA**: 이미지 입력 모델, 파라미터 효율적 학습 모두 공식 지원

---

**다음 섹션**: [Section 6. 타 프레임워크 비교](../06_comparison/README.md)
