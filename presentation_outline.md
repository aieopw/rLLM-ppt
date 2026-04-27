# rLLM 발표 자료 전체 목차

> 교육 대상: 강화학습 연구자, LLM에 대해 기본적인 지식만 있는 연구자  
> 예상 발표 시간: 60~90분

---

## Section 0. 오프닝 / 왜 지금 rLLM인가? (5분)

**목표**: 발표의 맥락 설정, 청중의 관심 유도

- 강화학습 연구자가 LLM을 만났을 때 느끼는 간극
  - "RL 알고리즘은 알겠는데, LLM에 어떻게 붙이지?"
  - trajectory 수집, 병렬화, 분산 학습 — 직접 구현하면 수백 줄
- rLLM이 해결하는 문제: **인프라 걱정 없이 RL 알고리즘에만 집중**
- 핵심 성과로 기대감 형성
  - 1.5B 모델이 O1-Preview를 수학 추론에서 능가
  - 4B 모델이 235B 모델을 금융 태스크에서 능가

---

## Section 1. rLLM 철학과 설계 원칙 (10분)

**목표**: 프레임워크 전체를 관통하는 핵심 아이디어 이해

### 1-1. 관심사 분리(Separation of Concerns)
- **사용자 영역**: 무엇을 학습시킬 것인가
  - 에이전트 로직 (`BaseAgent`)
  - 환경과 보상 함수 (`BaseEnv`)
- **rLLM 영역**: 어떻게 학습시킬 것인가
  - Trajectory 수집, 병렬화, RL 최적화 인프라

### 1-2. 강화학습 연구자 관점에서의 rLLM
- 기존 RL과의 매핑
  - `BaseEnv.step()` → Gym 환경의 `step()`과 동일한 인터페이스
  - `BaseAgent` → 정책(policy) 역할
  - trajectory → RL의 episode
  - `AgentTrainer` → RL 학습 루프
- LLM이 action space로 자연어(텍스트)를 사용하는 RL 에이전트

### 1-3. 전체 파이프라인 한 눈에 보기
```
에이전트 실행 → trajectory 자동 수집 → 보상 계산 → RL 기반 모델 업데이트
```

---

## Section 2. 핵심 컴포넌트 Deep Dive (25분)

**목표**: 각 컴포넌트의 역할과 인터페이스를 코드 수준에서 이해

### 2-1. BaseAgent — 정책(Policy) 정의하기 (7분)

- 역할: LLM 호출 준비(메시지 구성) + 응답 파싱(Action 변환)
- 반드시 구현할 3가지 메서드
  - `reset()`: 에피소드 초기화
  - `update_from_env(observation, reward, done, info)`: 환경 피드백 수신
  - `update_from_model(response) → Action`: LLM 응답 → 행동 변환
- 핵심 설계 포인트: **에이전트는 LLM을 직접 호출하지 않는다**
  - `chat_completions` 프로퍼티로 메시지만 준비
  - 실제 LLM 호출은 `AgentExecutionEngine`이 담당 → 비동기 병렬화 가능
- 실습 코드: `MathAgent` 구현 예시

### 2-2. BaseEnv — 환경과 보상 함수 설계 (7분)

- 역할: 태스크 제공 + 행동 평가 + 보상 반환
- Gymnasium 표준 인터페이스
  - `reset() → (observation, info)`
  - `step(action) → (observation, reward, terminated, truncated, info)`
  - `from_dict(env_args) → BaseEnv`: 팩토리 메서드 (병렬 초기화용)
- 보상 함수 설계 원칙
  - 에이전트 코드와 완전히 분리 → 같은 에이전트를 다른 보상 체계로 재사용 가능
  - 태스크별 보상 예시: 수학(0/1), 도구 호출(실행 결과), 멀티에이전트(Judge 에이전트)
- 실습 코드: `MathEnv` 구현 예시

### 2-3. AgentExecutionEngine — 병렬 Trajectory 수집 (6분)

- 역할: 에이전트-환경 상호작용 오케스트레이션
- 핵심 기능
  - 비동기 병렬화: Semaphore로 최대 `n_parallel_agents`개 동시 실행
  - 토큰 예산 관리: 응답 길이·스텝 수·시간 제한으로 에피소드 종료 결정
  - LLM 백엔드 추상화: `"openai"` | `"verl"` | `"tinker"` 통일 인터페이스
- 에피소드 종료 조건 6가지: `ENV_DONE`, `MAX_STEPS`, `TRUNCATION`, `TIMEOUT`, `ENV_TIMEOUT`, `PROMPT_TRUNCATION`
- 병렬화 아키텍처 다이어그램
  - `asyncio.as_completed` → 빠른 trajectory부터 즉시 처리
  - ThreadPoolExecutor → env 호출 블로킹 방지

### 2-4. AgentTrainer — RL 학습 루프 오케스트레이션 (5분)

- 역할: 사용자용 퍼사드(facade). 설정만 받고 내부 트레이너를 자동 선택
- `fit_agent()` 학습 루프 8단계
  1. 배치 준비 (프롬프트당 n개 rollout)
  2. 환경/에이전트 초기화
  3. Trajectory 수집 → `DataProto` 변환
  4. 보상 계산
  5. Rejection Sampling (선택)
  6. 어드밴티지 계산
  7. 모델 업데이트
  8. 검증·로깅
- 지원 RL 알고리즘: PPO(GAE), GRPO, REINFORCE++, RLOO
- GRPO 동작 원리: 동일 프롬프트 n개 rollout → 그룹 내 상대적 어드밴티지

---

## Section 3. rLLM SDK — 기존 에이전트 프레임워크 연동 (10분)

**목표**: 이미 존재하는 에이전트 코드를 RL로 학습하는 방법 이해

### 3-1. SDK 방식 vs BaseAgent/BaseEnv 방식
| | BaseAgent/BaseEnv | rLLM SDK |
|---|---|---|
| 적합한 상황 | 에이전트를 처음부터 설계 | 기존 프레임워크 에이전트 활용 |
| 코드 작성량 | 많음 | 최소 (`agent_run_func`만) |

### 3-2. 핵심 아이디어: Traced 클라이언트
- `get_chat_client()` → 기존 LLM 클라이언트를 교체, 모든 LLM 호출 자동 추적
- `agent_run_func(question, ground_truth, ...) → float` : 보상을 반환하는 함수

### 3-3. 지원 프레임워크 연동 방법
- **LangGraph**: `ChatOpenAI(client=traced_client)` — 한 줄 교체
- **SmolAgent**: `OpenAIServerModel(api_base=rllm_server_url)`
- **OpenAI Agents SDK / Google ADK / Strands**: 동일한 패턴

### 3-4. 실습 코드: LangGraph RAG 에이전트를 RL로 학습하기

---

## Section 4. 학습 백엔드: verl vs tinker (10분)

**목표**: 어떤 상황에서 어떤 백엔드를 선택해야 하는지 이해

### 4-1. 왜 두 가지 백엔드가 필요한가?
- 생성(Rollout)과 학습(Training)의 최적 병렬화 전략이 다르다
  - 생성: 작은 TP, 많은 DP (배치 병렬)
  - 학습: 큰 TP + PP (파라미터 분산)

### 4-2. verl — 대규모 분산 학습 백엔드
- HybridFlow 아키텍처 (ASPLOS 2025 논문)
- **3D-HybridEngine**: 학습↔생성 전환 비용 ≈ 0
  - 학습(Megatron, DP=4 TP=4 PP=2) ↔ 생성(vLLM, DP=16 TP=2)
- FSDP vs Megatron-LM 선택 기준
  - FSDP: ~70B, 1~32 GPU, 연구·프로토타입
  - Megatron-LM: 70B+, 32GPU+, 프로덕션
- 성능: TRL 대비 5~10배, OpenRLHF 대비 2~5배 처리량
- 최대 671B 파라미터 모델 지원

### 4-3. tinker — 경량 실험 백엔드 (deprecated)
- 설계 목표: 인프라 복잡도 90% 제거, 알고리즘 제어 90% 보존
- 단일 머신/CPU 환경에서 빠른 실험 사이클
- **현재 deprecated** — 신규 프로젝트는 verl 권장

### 4-4. 백엔드 선택 가이드
| 상황 | 권장 백엔드 |
|---|---|
| 알고리즘 검증, 소규모 실험 | verl + FSDP (소수 GPU) |
| 7B~70B 모델 RL 학습 | verl + FSDP |
| 70B+ 대규모 학습 | verl + Megatron-LM |
| VLM 학습 | verl (공식 지원) |

---

## Section 5. 고급 기능 — 실전 활용 (5분)

**목표**: rLLM의 차별화된 기능 이해

### 5-1. 멀티에이전트 학습: Solver-Judge 워크플로우
- Solver와 Judge를 동시에 RL로 최적화
- Per-role 어드밴티지: Solver → GRPO, Judge → REINFORCE
- `AgentWorkflowPPOTrainer`를 통해 지원

### 5-2. Rejection Sampling
- `solve_none` 제거: 모두 실패 → 학습 신호 없음
- `solve_all` 제거: 모두 성공 → GRPO 어드밴티지 = 0
- `multiplier=2~4`로 데이터 과잉 생성 후 필터링

### 5-3. Stepwise Advantage
- 멀티-턴 에피소드에서 각 스텝별 크레딧 부여
- `per_step`: 각 스텝을 독립 샘플로 취급
- `broadcast`: 마지막 스텝 어드밴티지를 전 스텝에 전파

### 5-4. VLM 및 LoRA 지원
- Vision-Language Model 학습 (verl 백엔드)
- LoRA 파인튜닝 (verl, tinker 양쪽 지원)

---

## Section 6. 다른 LLM 학습 프레임워크와의 비교 (10분)

**목표**: rLLM의 포지셔닝과 장단점을 객관적으로 이해

### 6-1. 비교 프레임워크 분류
- **에이전트 학습 프레임워크**: rLLM, TRL, OpenRLHF
- **에이전트 실행 프레임워크**: LangGraph, SmolAgent, OpenAI Agents SDK, Google ADK, Strands

### 6-2. rLLM vs TRL / OpenRLHF
| 항목 | rLLM | TRL | OpenRLHF |
|---|---|---|---|
| **주요 초점** | 멀티-턴 에이전트 RL | 단일-턴 RLHF | RLHF/RLAIF |
| **에이전트 프레임워크 호환** | 프레임워크 무관 | 없음 | 없음 |
| **처리량** | verl 기반 (최고 수준) | 중간 | 중간 |
| **멀티에이전트 학습** | 지원 (Solver-Judge) | 미지원 | 미지원 |
| **비동기 병렬 rollout** | 기본 지원 | 제한적 | 제한적 |

### 6-3. rLLM의 핵심 장점
1. **프레임워크 무관**: LangGraph, SmolAgent 등 기존 에이전트 코드 재사용
2. **최소 코드 수정**: `@rllm.rollout` 데코레이터 또는 traced 클라이언트 교체만으로 RL 연결
3. **비동기 병렬화**: 수백 개 에피소드 동시 실행으로 샘플 효율 극대화
4. **멀티에이전트 RL**: 여러 에이전트를 동시에 최적화하는 공식 지원

### 6-4. rLLM의 한계 / 주의점
- v0.2 수준의 **초기 프레임워크** — API 변경 가능성 있음
- tinker 백엔드 deprecated로 **verl 의존성 증가** (복잡한 분산 설정 필요)
- 복잡한 보상 함수 설계는 **여전히 사용자 책임**
- 커뮤니티·문서 성숙도가 TRL 대비 낮음

---

## Section 7. 실습 가이드 / 시작하는 법 (5분)

**목표**: 발표 후 직접 실험을 시작할 수 있도록 안내

### 7-1. 빠른 시작 경로
```bash
# 설치
uv pip install "rllm[verl] @ git+https://github.com/rllm-org/rllm.git"

# 내장 벤치마크로 바로 시작
rllm model setup
rllm eval gsm8k
rllm train gsm8k
```

### 7-2. 커스텀 태스크 구현 순서
1. `BaseEnv` 상속 → `reset()`, `step()`, `from_dict()` 구현 (보상 함수 포함)
2. `BaseAgent` 상속 → `update_from_env()`, `update_from_model()` 구현
3. `AgentTrainer` 설정 후 `trainer.train()`

### 7-3. 기존 에이전트 코드가 있다면 (SDK 방식)
1. LLM 클라이언트를 `get_chat_client()`로 교체
2. `agent_run_func` 작성 (보상 반환)
3. `AgentTrainer(agent_run_func=...).train()`

### 7-4. 참고 예제
| 난이도 | 예제 | 설명 |
|---|---|---|
| 입문 | GSM8K | 수학 추론 에이전트 RL |
| 중급 | LangGraph RAG | SDK 방식으로 기존 에이전트 학습 |
| 고급 | Solver-Judge | 멀티에이전트 동시 최적화 |
| 고급 | Geo3K | VLM 기반 시각-언어 에이전트 |

---

## Section 8. 마무리 (5분)

- rLLM 핵심 3줄 요약
  1. **관심사 분리**: 에이전트/환경 정의 → rLLM이 RL 인프라 담당
  2. **프레임워크 무관**: 어떤 에이전트 프레임워크와도 호환
  3. **확장 가능**: 단일 GPU 실험 → 671B 모델 분산 학습까지
- Q&A

---

## 부록 (필요 시 참고)

- A. 에이전트 프레임워크 비교 (LangGraph / SmolAgent / OpenAI Agents SDK / Google ADK / Strands)
- B. RL 알고리즘 상세: GRPO vs PPO vs RLOO 비교
- C. verl HybridFlow 아키텍처 심층 분석
- D. 커뮤니티 활용 사례: Alibaba DeepResearch, PettingLLMs(ICLR'26), SETA
