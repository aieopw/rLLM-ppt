# rLLM 공식 문서 정리

> 출처: https://rllm-project.readthedocs.io/en/latest/  
> GitHub: https://github.com/rllm-org/rllm  
> 슬로건: "Democratizing Reinforcement Learning for LLMs"

---

## 1. rLLM이란?

rLLM은 **LLM 기반 에이전트를 강화학습(RL)으로 학습시키기 위한 오픈소스 프레임워크**다.

에이전트와 환경을 정의하면, rLLM이 trajectory 수집과 RL 학습 루프를 자동으로 처리한다. 사용자는 "무엇을 학습시킬 것인가(에이전트/환경)"에만 집중하고, "어떻게 학습시킬 것인가(인프라)"는 rLLM이 담당한다.

### 핵심 성과
- 4B 모델 → 235B 모델을 금융 태스크에서 능가
- 1.5B 모델 → O1-Preview를 수학 추론에서 능가

---

## 2. 핵심 아키텍처

### 전체 파이프라인

```
에이전트 실행 → trajectory 자동 수집 → 보상 계산 → RL 기반 모델 업데이트
```

### 주요 컴포넌트

| 컴포넌트 | 역할 |
|---|---|
| **BaseAgent** | 에이전트 정의용 베이스 클래스. 사용자가 상속하여 커스텀 에이전트 구현 |
| **BaseEnv** | 환경 정의용 베이스 클래스. 태스크와 보상(feedback) 제공 |
| **AgentExecutionEngine** | 에이전트-환경 상호작용 오케스트레이션. 비동기·병렬 trajectory 생성 |
| **AgentTrainer** | RL 학습 루프 오케스트레이션 (샘플러 ↔ 모델 트레이너) |
| **rLLM SDK** | 기존 에이전트 프레임워크(LangGraph 등)를 학습 가능한 워크플로우로 변환 |

---

## 3. 주요 특징

### 3-1. 프레임워크 무관 (Framework Agnostic)
어떤 에이전트 프레임워크와도 호환된다:
- LangGraph, SmolAgent, Strands
- OpenAI Agents SDK, Google ADK
- 순수 `openai.OpenAI` 클라이언트

### 3-2. 최소한의 코드 수정
`@rllm.rollout` 데코레이터 하나로 모든 LLM 호출을 자동 추적:

```python
@rllm.rollout
def my_agent(observation):
    # 기존 에이전트 코드 그대로
    response = client.chat.completions.create(...)
    return response
```

### 3-3. CLI 우선 워크플로우
50개 이상의 내장 벤치마크 포함:

```bash
rllm model setup      # 모델 설정
rllm eval gsm8k       # 평가
rllm train gsm8k      # 학습
```

### 3-4. 다양한 RL 알고리즘 지원
- GRPO
- REINFORCE
- RLOO (REINFORCE Leave-One-Out)
- Rejection Sampling
- 그 외 다수

### 3-5. 이중 학습 백엔드

| 백엔드 | 적합한 환경 | 특징 |
|---|---|---|
| **verl** | 분산 멀티-GPU | FSDP / Megatron 기반, 대규모 학습 |
| **tinker** | 단일 머신 / CPU | 가볍고 빠른 실험, Python >= 3.11 필요 |

동일한 API로 두 백엔드를 자유롭게 전환 가능.

### 3-6. 고급 기능
- **멀티에이전트 학습**: Solver-Judge 워크플로우 (solver와 judge를 동시에 RL로 최적화)
- **VLM 학습**: Vision-Language Model 학습 지원 (verl 백엔드)
- **LoRA 파인튜닝**: verl, tinker 양쪽에서 LoRA 지원
- **Per-role 어드밴티지**: 역할별로 다른 RL 알고리즘 적용 가능 (예: solver는 GRPO, judge는 REINFORCE)

---

## 4. 설치

```bash
# 기본 설치 (Tinker 백엔드)
uv pip install "rllm @ git+https://github.com/rllm-org/rllm.git"

# GPU 학습용 (verl 백엔드)
uv pip install "rllm[verl] @ git+https://github.com/rllm-org/rllm.git"
```

**요구사항**: Python >= 3.11

---

## 5. 예제 및 활용 사례

### 공식 예제
| 예제 | 설명 |
|---|---|
| GSM8K | 수학 추론 에이전트 학습 (LoRA 포함) |
| Geo3K | VLM 기반 시각-언어 에이전트 |
| Solver-Judge | 멀티에이전트 워크플로우 |
| LangGraph RAG | rLLM SDK로 LangGraph 에이전트 학습 |

### 커뮤니티 활용 사례
- **Alibaba Tongyi DeepResearch**: 딥 리서치 에이전트
- **Terminal-Bench-RL**: 장기 호라이즌 태스크
- **PettingLLMs (ICLR'26)**: 멀티에이전트 시나리오
- **SETA**: 환경 스케일링

---

## 6. 설계 철학

rLLM의 핵심 설계 원칙은 **관심사 분리(Separation of Concerns)**:

- **사용자 영역**: 에이전트 로직과 환경(태스크·보상) 정의
- **rLLM 영역**: trajectory 수집, 병렬화, RL 최적화 인프라

이를 통해 RL 인프라 지식 없이도 LLM 에이전트를 강화학습으로 개선할 수 있다.

---

## 7. 문서 구조 (공식 사이트 네비게이션)

- **Getting Started**: Installation, Quick Start
- **Core Concepts**: Overview (주요 컴포넌트), Agent & Environment, AgentTrainer, RL Algorithms
- **Examples**: GSM8K, Geo3K, Solver-Judge, Tinker RL, SDK(LangGraph) 등
- **API Reference**: 전체 모듈·클래스·함수 레퍼런스

---

## 8. 프로젝트 현황 (2026년 4월 기준)

- GitHub Stars: 5,400+
- Forks: 546
- 언어: Python (72.3%), Jupyter Notebook (26.1%), Shell (1.3%)
- 최신 버전: v0.2.1+ (Tinker 백엔드, LoRA/VLM 지원, Eval Protocol 포함)
