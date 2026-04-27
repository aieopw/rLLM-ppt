# verl (학습 백엔드)

> 출처: https://verl.readthedocs.io/en/latest/  
> GitHub: https://github.com/volcengine/verl  
> 논문: HybridFlow (ASPLOS 2025)

---

## 개요

verl(Volcano Engine Reinforcement Learning)은 ByteDance Seed 팀이 개발한 **분산 멀티-GPU LLM 강화학습 프레임워크**다. 학술 논문 HybridFlow의 오픈소스 구현으로, rLLM의 GPU 학습 백엔드로 사용된다.

- 최대 671B 파라미터 모델까지 확장 가능
- 기존 최신 프레임워크(TRL, OpenRLHF) 대비 **1.5~20배 처리량 향상**
- PyTorch, vLLM, Megatron-LM, SGLang과 통합

rLLM에서의 사용:
```python
trainer = AgentTrainer(
    agent_class=MyAgent,
    env_class=MyEnv,
    config={...},
    backend="verl",   # GPU 분산 학습
)
```

---

## 핵심 아키텍처: HybridFlow

verl의 성능 비결은 **HybridFlow 프로그래밍 모델**이다. RL 학습에서 반복되는 두 단계(생성·학습)를 효율적으로 연결하는 것이 핵심 문제다.

### 문제: 생성 vs 학습의 비효율

| 단계 | 최적 구성 | 특징 |
|---|---|---|
| **생성(Rollout)** | 작은 TP, 많은 DP | 배치 병렬, 자기회귀 생성 |
| **학습(Training)** | 큰 TP + PP | 대규모 모델 파라미터 분산 |

두 단계를 번갈아 실행하려면 GPU간 파라미터 재배치(resharding)가 필요하다. 기존 방법은 이 전환 비용이 크거나, 두 단계 중 하나를 희생해 최적화했다.

### 해결: 3D-HybridEngine

verl은 **3D-HybridEngine**으로 이 문제를 해결한다:

```
학습 단계 (Megatron 구성)       생성 단계 (vLLM 구성)
DP=4, TP=4, PP=2         →     DP=16, TP=2, PP=1
       ↑ 전환 비용 ≈ 0 (메모리 중복 제거, 통신 최소화)
```

- 학습과 생성에 **서로 다른 병렬화 전략** 적용 가능
- 메모리 중복 없이 두 구성을 동시에 관리
- 전환 오버헤드를 거의 0으로 감소

### Single-Controller 패러다임

단일 `RLTrainer` 프로세스가 전체 계산 그래프를 관리한다:
- 매크로 작업(rollout 스케줄링, 보상 계산, 학습 디스패칭) 조율
- 복잡한 5D 병렬화 전략은 Model Engine 내부에 캡슐화
- 사용자는 RL 알고리즘 구현에만 집중 가능

---

## 분산 학습 전략: FSDP vs Megatron-LM

verl은 두 가지 분산 학습 백엔드를 지원한다.

### FSDP (Fully Sharded Data Parallel)

PyTorch 공식 분산 학습 방식. 모델 파라미터를 모든 GPU에 샤딩하고, 포워드/백워드 패스 중 필요한 부분만 동적으로 수집(all-gather)한다.

- **FSDP2** (PyTorch 2.4+): 처리량·메모리 효율 개선, `torch.compile`과 호환
- CPU 오프로딩으로 메모리 절약 가능
- 설정이 상대적으로 단순

```yaml
actor_rollout_ref.actor.strategy: fsdp2
actor_rollout_ref.ref.strategy: fsdp2
critic.strategy: fsdp2
```

### Megatron-LM

NVIDIA가 개발한 대규모 모델 학습 프레임워크. 텐서·파이프라인·전문가 병렬화를 결합해 수백 GPU로 확장한다.

- **Tensor Parallelism (TP)**: 행렬 연산을 여러 GPU에 분할
- **Pipeline Parallelism (PP)**: 모델 레이어를 여러 GPU에 분할
- **Expert Parallelism (EP)**: MoE 모델의 전문가를 분산
- **Context Parallelism (CP)**: 긴 시퀀스 처리 최적화

```yaml
pipeline_model_parallel_size: 2
tensor_model_parallel_size: 4
expert_model_parallel_size: 1
```

### 선택 기준

| 항목 | FSDP | Megatron-LM |
|---|---|---|
| **권장 규모** | 1~32 GPU | 32GPU+ |
| **모델 크기** | ~70B | 70B~ |
| **설정 복잡도** | 낮음 | 높음 |
| **주요 용도** | 연구·프로토타입 | 프로덕션·대형 모델 |
| **요구사항** | PyTorch만 필요 | NVIDIA Apex, TransformerEngine 필요 |

---

## 지원 RL 알고리즘

| 알고리즘 | 특징 | Critic 필요 |
|---|---|---|
| **PPO** | 안정적, GAE 기반 어드밴티지 | 필요 |
| **GRPO** | 그룹 내 상대 보상, 메모리 50% 절감 | 불필요 |
| **RLOO** | 간단한 구현, 작은 배치에 적합 | 불필요 |
| **REINFORCE++** | 기본 정책 기울기 개선 | 불필요 |
| **DAPO** | 분산 최적화, Qwen3-235B 기준 알고리즘 | 불필요 |
| **ReMax** | 보상 최대화 기반 | 불필요 |
| **PRIME** | 주요 정책 추출 | 불필요 |

---

## 확장성 및 하드웨어 요구사항

**최소 요구사항**
- Python: 3.9+
- CUDA: 12.1+
- GPU: NVIDIA CUDA 지원

**모델 규모별 권장 구성**

| 모델 크기 | GPU 수 | 권장 전략 |
|---|---|---|
| 7B~13B | 4~8 GPU | FSDP |
| 34B~70B | 8~32 GPU | FSDP 또는 Megatron-LM |
| 100B~671B | 32GPU+ | Megatron-LM + EP |

**메모리 최적화 옵션**

```yaml
# Gradient checkpointing
gradient_checkpointing: true

# 파라미터/그래디언트 오프로딩
actor_rollout_ref.actor.fsdp_config.offload_policy: true

# 시퀀스 패킹 (처리량 증가)
pack_sequences: true

# LoRA (파라미터 효율적 학습)
lora_rank: 16
lora_alpha: 32
```

---

## 성능

HybridFlow 논문 실험 결과, 기존 RLHF 프레임워크 대비:

| 비교 대상 | 처리량 향상 |
|---|---|
| TRL | 5~10배 |
| OpenRLHF | 2~5배 |
| DeepSpeed + ZeRO | 3~8배 |

개선 요인:
1. 3D-HybridEngine으로 학습↔생성 전환 비용 최소화
2. 두 단계에 최적화된 별도 병렬화 전략 적용
3. Flash Attention 2, LigerKernel(fused Triton 커널) 활용

---

## 고급 기능

**VLM (Vision-Language Model) 학습**

Qwen-2.5-VL, Kimi-VL 등 멀티모달 모델 지원. Vision 인코더를 고정하고 LoRA로 언어 모델만 효율적으로 학습.

**도구 호출 및 에이전트 학습**

VerlTool 프레임워크로 도구 사용 강화학습 지원:
- 수학 추론, SQL 생성, 웹 검색 등
- 비동기 Rollout으로 약 2배 속도 향상

**보상 함수 유형**

| 유형 | 설명 | 예시 |
|---|---|---|
| 모델 기반 | 별도 보상 모델 네트워크 | RLHF |
| 함수 기반 | 정답 확인으로 자동 평가 | 수학, 코딩 |

---

## 설치

```bash
# rLLM에서 verl 백엔드 사용
uv pip install "rllm[verl] @ git+https://github.com/rllm-org/rllm.git"

# verl 단독 설치
pip install verl
```
