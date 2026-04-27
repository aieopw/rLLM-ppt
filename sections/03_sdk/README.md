# Section 3. rLLM SDK — 기존 에이전트 프레임워크 연동

> 소요 시간: 10분  
> 목표: 이미 존재하는 에이전트 코드를 최소 수정으로 RL 학습에 연결하는 방법 이해

---

## 3-1. 두 가지 연동 방식

Section 2에서 소개한 `BaseAgent` / `BaseEnv` 방식은 에이전트를 **처음부터 rLLM 스타일로 구현**하는 경우다.

하지만 현실에서는 이미 LangGraph, SmolAgent 등으로 만든 에이전트가 있을 수 있다.  
**rLLM SDK는 이 코드를 그대로 두고 RL 학습에 연결하는 방법을 제공한다.**

| 방식 | 적합한 상황 | 코드 작성량 |
|---|---|---|
| `BaseAgent` / `BaseEnv` | 에이전트를 처음부터 설계 | 많음 (두 클래스 모두 구현) |
| **rLLM SDK** | **기존 프레임워크 에이전트 활용** | **최소 (`agent_run_func`만)** |

---

## 3-2. 핵심 아이디어: Traced 클라이언트

SDK 방식의 핵심은 단 하나다.

> **기존 LLM 클라이언트를 rLLM의 "추적(traced)" 클라이언트로 교체한다.**

traced 클라이언트는 기존 `openai.OpenAI`와 **완전히 동일한 인터페이스**를 가지면서, 모든 LLM 호출을 자동으로 기록(trajectory 수집)한다.

```python
from rllm.sdk import get_chat_client, get_chat_client_async

# 동기 traced 클라이언트
client = get_chat_client(base_url="http://localhost:8000/v1", api_key="EMPTY")

# 비동기 traced 클라이언트
async_client = get_chat_client_async(base_url="http://localhost:8000/v1", api_key="EMPTY")
```

이 클라이언트를 기존 에이전트에 주입하면 끝이다. 에이전트 로직은 단 한 줄도 바꾸지 않는다.

### `agent_run_func`: 보상을 반환하는 함수

SDK 방식에서 사용자가 작성하는 것은 `agent_run_func` 하나다.

```python
async def agent_run_func(
    **kwargs   # 데이터셋 레코드의 모든 필드가 키워드 인자로 전달됨
) -> float:    # 반환값: 보상 (RL 학습 신호)
    
    # 1. traced 클라이언트 생성
    client = get_chat_client_async(...)
    
    # 2. 기존 에이전트 코드 실행 (변경 없음)
    result = await my_existing_agent(client, **kwargs)
    
    # 3. 보상 계산 후 반환
    return compute_reward(result, kwargs["ground_truth"])
```

---

## 3-3. 작동 원리

```
AgentTrainer(agent_run_func=..., backend="verl")
        ↓
  agent_run_func 감지 → AgentSdkTrainer 자동 선택
        ↓
  for batch in train_dataloader:
    ├── [1] 배치 샘플별 agent_run_func 병렬 실행
    │         traced 클라이언트가 LLM 호출 자동 추적
    │         → trajectory 자동 수집
    │
    ├── [2] 보상: agent_run_func의 반환값(float) 사용
    │
    ├── [3] 어드밴티지 계산 (GRPO, REINFORCE 등)
    │
    └── [4] 모델 업데이트 (verl 백엔드)
```

---

## 3-4. 지원 프레임워크 연동 예시

### LangGraph 연동

LangGraph에서 LLM을 담당하는 `ChatOpenAI` 클라이언트만 교체한다.

```python
from rllm.sdk import get_chat_client_async
from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph, MessagesState, START, END

# 기존 LangGraph 코드 (변경 없음)
def build_rag_agent(llm):
    def llm_node(state: MessagesState):
        response = llm.invoke(state["messages"])
        return {"messages": [response]}
    
    graph = StateGraph(MessagesState)
    graph.add_node("llm", llm_node)
    graph.add_edge(START, "llm")
    graph.add_edge("llm", END)
    return graph.compile()

# rLLM 연동 (이 부분만 추가)
async def agent_run_func(question: str, ground_truth: str, **kwargs) -> float:
    # traced 클라이언트 생성 후 ChatOpenAI에 주입 (한 줄 교체)
    traced_client = get_chat_client_async(base_url="http://localhost:8000/v1", api_key="EMPTY")
    llm = ChatOpenAI(model="your-model", async_client=traced_client)
    
    agent = build_rag_agent(llm)  # 기존 코드 그대로
    result = await agent.ainvoke({"messages": [{"role": "user", "content": question}]})
    
    answer = result["messages"][-1].content
    return 1.0 if ground_truth.lower() in answer.lower() else 0.0

# 학습 시작
from rllm import AgentTrainer

trainer = AgentTrainer(
    agent_run_func=agent_run_func,
    train_dataset=hotpotqa_train,
    val_dataset=hotpotqa_val,
    config={"algorithm.adv_estimator": "grpo", "actor_rollout_ref.rollout.n": 4},
    backend="verl",
)
trainer.train()
```

### SmolAgent 연동

```python
from smolagents import CodeAgent, OpenAIServerModel
from rllm.sdk import get_chat_client
from rllm import AgentTrainer

# SmolAgent는 서버 URL로 LLM 연결 → rLLM 서버 URL로 교체
model = OpenAIServerModel(
    model_id="your-model",
    api_base="http://localhost:8000/v1",  # traced 서버 엔드포인트
    api_key="EMPTY",
)

agent = CodeAgent(tools=[my_tool], model=model)

async def agent_run_func(question: str, ground_truth: str, **kwargs) -> float:
    result = agent.run(question)
    return 1.0 if ground_truth in str(result) else 0.0

trainer = AgentTrainer(agent_run_func=agent_run_func, train_dataset=..., config=...)
trainer.train()
```

### 순수 OpenAI 클라이언트 연동

```python
from rllm.sdk import get_chat_client
from rllm.reward import math_reward_fn
from rllm import AgentTrainer

def rollout(question: str, ground_truth: str, **kwargs) -> float:
    # openai.OpenAI() 대신 get_chat_client() 사용 (한 줄 교체)
    client = get_chat_client(base_url="http://localhost:8000/v1", api_key="EMPTY")
    
    response = client.chat.completions.create(
        model="deepseek-r1-distill-qwen-1.5b",
        messages=[
            {"role": "system", "content": "Solve step by step. Put final answer in \\boxed{}."},
            {"role": "user", "content": question},
        ],
        max_tokens=2048,
    )
    
    return float(math_reward_fn(response.choices[0].message.content, ground_truth))

trainer = AgentTrainer(agent_run_func=rollout, train_dataset=train_ds, config=config)
trainer.train()
```

---

## 3-5. 지원 프레임워크 목록

rLLM SDK는 OpenAI 호환 인터페이스를 사용하는 모든 프레임워크와 호환된다.

| 프레임워크 | 교체 대상 | 교체 방법 |
|---|---|---|
| **LangGraph** | `ChatOpenAI` | `client=traced_client` 파라미터 |
| **SmolAgent** | `InferenceClientModel` | `OpenAIServerModel(api_base=rllm_url)` |
| **OpenAI Agents SDK** | `OpenAI()` 클라이언트 | `get_chat_client()` 로 교체 |
| **Google ADK** | LLM 클라이언트 | OpenAI 호환 방식으로 교체 |
| **Strands** | LLM 클라이언트 | OpenAI 호환 방식으로 교체 |
| **순수 openai** | `openai.OpenAI()` | `get_chat_client()` 로 교체 |

---

> **핵심 요약**
> - SDK 방식: 기존 에이전트 코드 변경 없이 LLM 클라이언트 한 줄만 교체
> - `agent_run_func`만 작성하면 됨 — 입력은 데이터셋 필드, 출력은 float 보상
> - LangGraph, SmolAgent, OpenAI Agents SDK 등 어떤 프레임워크와도 호환
> - 내부적으로 `AgentSdkTrainer`가 자동 선택되어 RL 학습 루프 실행

---

**다음 섹션**: [Section 4. 학습 백엔드](../04_backends/README.md)
