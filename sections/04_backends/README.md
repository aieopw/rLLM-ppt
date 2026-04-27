# Section 4. 학습 백엔드: verl vs tinker

> 소요 시간: 10분  
> 목표: 어떤 상황에서 어떤 백엔드를 선택해야 하는지 이해

---

## 4-1. 왜 학습 백엔드가 중요한가?

LLM을 RL로 학습할 때는 두 단계가 번갈아 실행된다.

```
생성(Rollout) 단계          학습(Training) 단계
─────────────────           ────────────────────
에이전트가 trajectory 수집   수집된 trajectory로 모델 파라미터 업데이트
LLM이 텍스트를 생성          역전파(backprop) + 옵티마이저 스텝
```

문제는 이 두 단계의 **최적 GPU 병렬화 전략이 완전히 다르다**는 것이다.

| 단계 | 최적 병렬화 | 이유 |
|---|---|---|
| **생성(Rollout)** | 작은 TP(텐서병렬), 많은 DP(데이터병렬) | 배치로 병렬 생성, 자기회귀 특성 |
| **학습(Training)** | 큰 TP + PP(파이프라인병렬) | 대규모 모델 파라미터를 GPU에 분산 |

두 단계 사이에 GPU 구성을 전환(resharding)해야 하는데, 이 비용이 기존 프레임워크의 병목이었다.

---

## 4-2. verl — 대규모 분산 학습 백엔드

### 개요

verl(Volcano Engine Reinforcement Learning)은 ByteDance Seed 팀이 개발한 분산 멀티-GPU LLM 강화학습 프레임워크다. 논문 **HybridFlow** (ASPLOS 2025)의 오픈소스 구현이며, rLLM의 주 GPU 학습 백엔드다.

```python
trainer = AgentTrainer(
    agent_class=MyAgent,
    env_class=MyEnv,
    config={...},
    backend="verl",   # GPU 분산 학습
)
```

### 핵심 기술: 3D-HybridEngine

verl의 성능 비결은 생성↔학습 전환 비용을 거의 0으로 만드는 **3D-HybridEngine**이다.

```
학습 단계 구성 (Megatron-LM)    →    생성 단계 구성 (vLLM)
DP=4, TP=4, PP=2                     DP=16, TP=2, PP=1
                 ↕ 전환 비용 ≈ 0
                 (메모리 중복 제거, 통신 최소화)
```

동일한 GPU로 두 단계에 서로 다른 최적 구성을 적용하면서, 전환 오버헤드를 거의 제거했다.

### 분산 학습 전략: FSDP vs Megatron-LM

verl은 두 가지 분산 학습 백엔드를 지원한다.

#### FSDP (Fully Sharded Data Parallel)

PyTorch 공식 분산 학습 방식. 모델 파라미터를 모든 GPU에 샤딩(sharding)하고, 포워드/백워드 패스 중 필요한 부분만 동적으로 수집(all-gather)한다.

```
GPU 0: [Layer 0~4 파라미터]    ─┐
GPU 1: [Layer 5~9 파라미터]    ─┤  → 필요할 때 all-gather
GPU 2: [Layer 10~14 파라미터]  ─┤
GPU 3: [Layer 15~19 파라미터]  ─┘
```

```yaml
actor_rollout_ref.actor.strategy: fsdp2  # PyTorch 2.4+ 권장
```

#### Megatron-LM

NVIDIA가 개발한 대규모 모델 학습 프레임워크. 3가지 병렬화를 결합한다.

```
Tensor Parallelism (TP):   행렬 연산을 여러 GPU에 분할
Pipeline Parallelism (PP): 모델 레이어를 여러 GPU에 분할
Expert Parallelism (EP):   MoE 모델의 전문가(expert)를 분산
```

```yaml
pipeline_model_parallel_size: 2
tensor_model_parallel_size: 4
```

#### FSDP vs Megatron-LM 선택 기준

| 항목 | FSDP | Megatron-LM |
|---|---|---|
| **권장 모델 크기** | ~70B | 70B 이상 |
| **권장 GPU 수** | 1~32 | 32개 이상 |
| **설정 복잡도** | 낮음 | 높음 |
| **주요 용도** | 연구·프로토타입 | 프로덕션·대형 모델 |
| **요구사항** | PyTorch만 | NVIDIA Apex, TransformerEngine 필요 |

### 성능 지표

HybridFlow 논문 실험 결과:

| 비교 대상 | verl 처리량 향상 |
|---|---|
| TRL | 5~10배 |
| OpenRLHF | 2~5배 |
| DeepSpeed + ZeRO | 3~8배 |

### 모델 규모별 권장 구성

| 모델 크기 | GPU 수 | 권장 전략 |
|---|---|---|
| 7B~13B | 4~8 GPU | FSDP |
| 34B~70B | 8~32 GPU | FSDP 또는 Megatron-LM |
| 100B~671B | 32GPU 이상 | Megatron-LM + EP |

### 지원 RL 알고리즘

verl 백엔드에서 사용 가능한 알고리즘:

| 알고리즘 | Critic 필요 | 특징 |
|---|---|---|
| PPO | 필요 | 안정적, GAE 기반 어드밴티지 |
| GRPO | 불필요 | 메모리 50% 절감, 그룹 상대 보상 |
| RLOO | 불필요 | 간단한 구현, 작은 배치에 적합 |
| REINFORCE++ | 불필요 | 기본 정책 기울기 개선 |
| DAPO | 불필요 | Qwen3-235B 기준 알고리즘 |

---

## 4-3. tinker — 경량 실험 백엔드 (deprecated)

### 현재 상태

> ⚠️ `backend="tinker"` 옵션은 현재 **deprecated**. 신규 프로젝트는 verl 사용을 권장한다.

### 설계 철학

tinker는 "인프라 복잡도 90% 제거, 알고리즘 제어 90% 보존"을 목표로 설계되었다.

- **빠른 피드백**: 아이디어 → 실험 결과까지의 사이클 최소화
- **높은 제어권**: 알고리즘 로직을 세밀하게 조정 가능

단일 머신/CPU 환경에서 빠른 RL 실험을 위해 설계된 경량 백엔드였다.

### verl과의 비교

| 항목 | tinker | verl |
|---|---|---|
| **현재 상태** | deprecated | 활성 개발 중 |
| **배포 규모** | 단일 머신/CPU | 분산 멀티-GPU |
| **설정 복잡도** | 낮음 | 중간~높음 |
| **확장성** | 단일 머신 한계 | 671B 모델까지 |
| **피드백 속도** | 빠름 | 상대적으로 느림 |
| **설치** | `rllm[tinker]` (deprecated) | `rllm[verl]` |

---

## 4-4. 백엔드 선택 가이드

```
내 상황은?
   │
   ├── 단일 GPU / 소규모 실험 ────► verl + FSDP (1~4 GPU)
   │
   ├── 7B~70B 모델 RL 학습 ────────► verl + FSDP (4~32 GPU)
   │
   ├── 70B 이상 대규모 학습 ────────► verl + Megatron-LM (32GPU+)
   │
   └── VLM(Vision-Language) 학습 ──► verl (공식 지원)
```

### 메모리 최적화 옵션 (verl)

```yaml
# Gradient checkpointing (메모리 절약, 속도 소폭 감소)
gradient_checkpointing: true

# 파라미터/그래디언트 오프로딩 (메모리 추가 절약)
actor_rollout_ref.actor.fsdp_config.offload_policy: true

# 시퀀스 패킹 (처리량 증가)
pack_sequences: true

# LoRA (파라미터 효율적 학습, GPU 메모리 절약)
lora_rank: 16
lora_alpha: 32
```

---

> **핵심 요약**
> - verl은 생성↔학습 단계를 최적 구성으로 전환하는 HybridFlow 아키텍처가 핵심
> - FSDP는 소규모(~70B), Megatron-LM은 대규모(70B+) 학습에 적합
> - tinker는 deprecated — 신규 프로젝트는 항상 verl을 사용할 것
> - 대부분의 연구 실험: verl + FSDP + 소수 GPU 조합으로 시작

---

**다음 섹션**: [Section 5. 고급 기능](../05_advanced/README.md)
