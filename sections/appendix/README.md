# 부록 (Appendix)

> 본 발표 중 시간 관계상 생략되었거나, 더 깊이 알고 싶은 내용을 정리한다.

---

## 부록 A. 에이전트 프레임워크 상세 비교

rLLM SDK를 통해 연동 가능한 에이전트 프레임워크들의 상세 비교.

### A-1. LangGraph

**핵심 추상화**: 상태 머신 (노드 + 엣지)

```python
from langgraph.graph import StateGraph, MessagesState, START, END

graph = StateGraph(MessagesState)
graph.add_node("llm", llm_node)
graph.add_node("tools", tools_node)
graph.add_edge(START, "llm")
graph.add_conditional_edges("llm", should_continue, {"tools": "tools", "end": END})
graph.add_edge("tools", "llm")  # 루프
agent = graph.compile()
```

**특징**:
- 흐름을 사람이 **미리 설계**. LLM은 각 노드에서의 판단만 담당
- Checkpointing으로 상태 저장·복원, 시간 여행 디버깅 가능
- 복잡한 워크플로우, 프로덕션 환경에 적합
- 학습 곡선: 중상 (그래프 개념 이해 필요)

**rLLM 연동**:
```python
from rllm.sdk import get_chat_client_async
from langchain_openai import ChatOpenAI

traced = get_chat_client_async(base_url="http://localhost:8000/v1", api_key="EMPTY")
llm = ChatOpenAI(model="your-model", async_client=traced)  # 한 줄 교체
```

---

### A-2. SmolAgent (HuggingFace)

**핵심 추상화**: 코드 생성 기반 실행

```python
from smolagents import CodeAgent, InferenceClientModel, tool

@tool
def search(query: str) -> str:
    """웹에서 정보를 검색합니다."""
    return f"검색 결과: {query}"

model = InferenceClientModel(model_id="meta-llama/Llama-3.3-70B-Instruct")
agent = CodeAgent(tools=[search], model=model)
result = agent.run("AI의 역사를 검색해서 요약해줘")
```

**특징**:
- LLM이 Python 코드를 직접 작성하여 실행 → 복잡한 제어 흐름 자유롭게 표현
- 전체 라이브러리 ~1000줄 수준의 경량 설계
- 빠른 프로토타입, 동적 문제 해결에 적합
- 보안: LLM이 생성한 코드를 실행하므로 샌드박싱 고려 필요

**LangGraph와의 차이**:
- LangGraph: 사람이 흐름 설계 → 예측 가능, 제어 가능
- SmolAgent: LLM이 실행 시점에 결정 → 유연, 예측 어려움

---

### A-3. OpenAI Agents SDK

**핵심 추상화**: 함수 도구 호출 + 에이전트 핸드오프

```python
from openai import OpenAI
from openai.lib._tools import ToolDefinition

client = OpenAI()

tools = [
    ToolDefinition(name="search", description="웹 검색", parameters={...}),
]

response = client.responses.create(
    model="gpt-4o",
    input="AI 최신 뉴스를 찾아줘",
    tools=tools,
)
```

**특징**:
- OpenAI 생태계에 최적화
- 에이전트 간 핸드오프(handoff) 내장 지원
- 가드레일(Guardrails) 기능 내장

---

### A-4. Google ADK (Agent Development Kit)

**핵심 추상화**: 계층적 에이전트 구조

**특징**:
- Google 생태계 (Vertex AI, Gemini) 통합
- 멀티에이전트 오케스트레이션에 강점
- Streaming 실행 지원

---

### A-5. Strands

**핵심 추상화**: 스트리밍 에이전트

**특징**:
- 실시간 응답 스트리밍에 특화
- Amazon Bedrock과 통합

---

## 부록 B. RL 알고리즘 상세 비교

### B-1. GRPO (Group Relative Policy Optimization)

DeepSeek-R1에서 사용된 알고리즘. rLLM에서 가장 자주 사용된다.

**동작 원리**:
```
1. 동일 프롬프트로 n개 rollout 생성 (rollout_n=4~8)
2. 각 rollout의 보상 r_i 계산
3. 그룹 평균 보상: μ = mean(r_1, ..., r_n)
4. 어드밴티지: A_i = (r_i - μ) / std(r_1, ..., r_n)
5. policy gradient 업데이트
```

**장점**:
- Critic 네트워크 불필요 → 메모리 약 50% 절감
- 그룹 내 상대 비교로 안정적인 학습 신호
- 구현이 단순

**단점**:
- 그룹 내 분산이 0이면 (모두 성공 or 모두 실패) 학습 신호 없음
- → Rejection Sampling으로 해결

---

### B-2. PPO (Proximal Policy Optimization)

전통적인 RLHF에서 사용되는 알고리즘.

**동작 원리**:
```
1. Critic(Value network)으로 V(s) 추정
2. GAE(Generalized Advantage Estimation): A = r + γV(s') - V(s)
3. Clipped surrogate objective로 policy 업데이트
4. Critic도 동시에 업데이트
```

**장점**:
- Critic 덕분에 더 안정적인 어드밴티지 추정
- 오랜 기간 검증된 알고리즘

**단점**:
- Critic 네트워크 추가 메모리 필요
- 학습 복잡도 증가

---

### B-3. RLOO (REINFORCE Leave-One-Out)

```
n개 rollout 중 하나를 남기고, 나머지의 평균 보상을 baseline으로 사용:
A_i = r_i - mean(r_j for j ≠ i)
```

**특징**:
- Critic 불필요
- 작은 배치에서도 안정적

---

### B-4. 알고리즘 선택 가이드

| 상황 | 권장 알고리즘 |
|---|---|
| 시작점, 간단한 실험 | GRPO |
| 안정성이 최우선 | PPO |
| 작은 배치 크기 | RLOO |
| 멀티에이전트 (역할별 다름) | GRPO + REINFORCE 조합 |

---

## 부록 C. verl HybridFlow 아키텍처 심층 분석

### C-1. 문제 정의

LLM RL 학습에서 핵심 병목은 생성(rollout)과 학습(training)의 최적 병렬화 전략이 다르다는 점이다.

```
생성(Rollout) 최적 구성:
  - 많은 배치를 동시에 처리
  - 텐서 병렬화(TP)는 작게, 데이터 병렬화(DP)는 크게
  - vLLM과 같은 추론 최적화 엔진 사용

학습(Training) 최적 구성:
  - 대규모 모델 파라미터를 GPU에 분산
  - TP와 PP를 크게 설정 (Megatron-LM)
  - 역전파를 위한 활성화(activation) 저장 필요
```

### C-2. 기존 방법의 한계

| 방식 | 문제점 |
|---|---|
| **분리 배포** (생성/학습 서버 별도) | 생성↔학습 전환마다 네트워크로 파라미터 전송 필요 |
| **통합 배포** (같은 GPU) | 두 단계 중 하나에만 최적화 가능 |

### C-3. HybridFlow 해결책

**Single-Controller 패러다임**: 단일 `RLTrainer` 프로세스가 전체 계산 그래프를 관리한다.

```
RLTrainer (CPU 프로세스)
├── 생성 단계: vLLM 엔진 기동 (DP=16, TP=2)
│     각 GPU에 최적 추론 구성 할당
│
├── 파라미터 전환: resharding (비용 ≈ 0)
│     메모리 중복 제거 알고리즘으로 GPU 간 재배치
│
└── 학습 단계: Megatron-LM 기동 (DP=4, TP=4, PP=2)
      각 GPU에 최적 학습 구성 할당
```

**성능 비결**: resharding 시 실제로 GPU 간 데이터를 복사하지 않고, 각 GPU가 이미 가진 파라미터 샤드를 재해석하여 사용. 통신 비용 최소화.

---

## 부록 D. 커뮤니티 활용 사례

### D-1. Alibaba Tongyi DeepResearch

딥 리서치 에이전트. 복잡한 질문에 대해 웹 검색, 문서 분석, 종합 보고서 작성을 자동화.

- 멀티-턴 검색 + 분석 에이전트
- rLLM으로 검색 전략과 분석 품질을 RL로 최적화

### D-2. PettingLLMs (ICLR'26)

멀티에이전트 시나리오에서 LLM 에이전트 행동 연구.

- 여러 에이전트가 협력·경쟁하는 환경
- rLLM의 멀티에이전트 학습 기능 활용

### D-3. Terminal-Bench-RL

터미널 명령어 실행, 파일 조작 등 장기 호라이즌 태스크.

- 수십 스텝에 걸친 복잡한 에이전트 행동
- rLLM의 stepwise_advantage로 각 명령어 단계별 크레딧 할당

### D-4. SETA (환경 스케일링)

다양한 복잡도의 환경에서 에이전트 성능 연구.

- 환경 난이도를 점진적으로 증가시키는 커리큘럼 학습
- rLLM의 BaseEnv를 상속하여 커스텀 환경 구현

### D-5. Princeton Goedel Team (tinker 시절)

수학 정리 증명 에이전트.

- Lean 4 증명 어시스턴트와 통합
- 단계적 증명 생성 + 자기수정

---

## 부록 E. DataProto — 내부 데이터 포맷 이해

`AgentTrainer`가 trajectory를 verl 학습 루프에 전달할 때 사용하는 통합 데이터 컨테이너.

```
DataProto
├── 텐서 배치 (shape: [B, seq_len])
│   ├── input_ids:         프롬프트 + 응답 전체 토큰
│   ├── responses:         응답 토큰만
│   ├── response_mask:     loss 계산 대상 마스크
│   ├── token_level_scores: 스텝별 보상
│   ├── advantages:        어드밴티지 추정값
│   └── old_log_probs:     수집 시점의 액터 로그 확률
│
└── 비-텐서 배치 (non_tensor_batch)
    ├── uid:        프롬프트별 고유 ID (GRPO 그룹핑 기준)
    ├── is_last_step: 에피소드 마지막 스텝 여부
    └── extra_info:   데이터셋 원본 환경 설정
```

**`uid`의 역할**: GRPO에서 같은 프롬프트로 생성된 rollout들을 그룹핑하여 그룹 내 어드밴티지를 계산하는 데 사용한다.
