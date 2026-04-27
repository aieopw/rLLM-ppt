# LangGraph

> 출처: https://langchain-ai.github.io/langgraph/  
> GitHub: https://github.com/langchain-ai/langgraph

---

## 개요

LangGraph는 LLM 에이전트 워크플로우를 **그래프(방향 그래프)**로 정의하는 프레임워크다. 에이전트가 수행할 작업을 노드(node)로, 작업 간의 흐름을 엣지(edge)로 표현한다. 명시적인 상태(State) 관리와 순환 루프를 지원하여, "LLM이 판단 → 도구 호출 → 결과 확인 → 다시 판단"과 같은 반복적인 에이전트 동작을 자연스럽게 구현할 수 있다.

---

## 핵심 개념

### State (상태)

에이전트의 메모리. 노드 간에 전달되며 그래프 전체가 공유하는 데이터 구조다.

```python
from typing import TypedDict
from langgraph.graph import MessagesState  # 메시지 히스토리용 내장 상태

class AgentState(TypedDict):
    messages: list   # 대화 히스토리
    context: str     # 추가 컨텍스트
```

### Node (노드)

그래프에서 실행되는 작업 단위. Python 함수로 정의하며, 현재 상태를 받아 업데이트된 상태를 반환한다.

```python
def llm_node(state: MessagesState):
    response = model.invoke(state["messages"])
    return {"messages": [response]}
```

### Edge (엣지)

노드 간의 흐름을 정의한다.

| 종류 | 설명 |
|---|---|
| **Normal Edge** | 한 노드에서 다음 노드로 고정 연결 |
| **Conditional Edge** | 함수 반환값에 따라 동적으로 다음 노드 결정 |
| **START / END** | 그래프의 진입점과 종료점 |

### Checkpointing

그래프 실행의 각 단계 상태를 자동으로 저장한다. 이를 통해 장기 실행 에이전트의 상태 복원, 인간 개입(Human-in-the-Loop), 디버깅 시 과거 상태 재현이 가능하다.

---

## 기본 사용 예시

```python
from langgraph.graph import StateGraph, MessagesState, START, END
from langchain_openai import ChatOpenAI
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage, ToolMessage

# 1. 도구 정의
@tool
def add(a: int, b: int) -> int:
    """두 수를 더합니다."""
    return a + b

@tool
def multiply(a: int, b: int) -> int:
    """두 수를 곱합니다."""
    return a * b

tools = [add, multiply]

# 2. LLM 초기화 (도구 바인딩)
model = ChatOpenAI(model="gpt-4o")
model_with_tools = model.bind_tools(tools)

# 3. 노드 정의
def llm_node(state: MessagesState):
    response = model_with_tools.invoke(state["messages"])
    return {"messages": [response]}

def tools_node(state: MessagesState):
    last_message = state["messages"][-1]
    results = []
    for tool_call in last_message.tool_calls:
        if tool_call["name"] == "add":
            result = add.invoke(tool_call["args"])
        elif tool_call["name"] == "multiply":
            result = multiply.invoke(tool_call["args"])
        results.append(ToolMessage(content=str(result), tool_call_id=tool_call["id"]))
    return {"messages": results}

# 4. 조건부 엣지 함수
def should_continue(state: MessagesState):
    last = state["messages"][-1]
    if hasattr(last, "tool_calls") and last.tool_calls:
        return "tools"
    return "end"

# 5. 그래프 구성
graph = StateGraph(MessagesState)
graph.add_node("llm", llm_node)
graph.add_node("tools", tools_node)
graph.add_edge(START, "llm")
graph.add_conditional_edges("llm", should_continue, {"tools": "tools", "end": END})
graph.add_edge("tools", "llm")   # 도구 실행 후 LLM으로 돌아오는 루프

agent = graph.compile()

# 6. 실행
result = agent.invoke({"messages": [HumanMessage(content="15와 3을 더한 후 10을 곱해줘")]})
print(result["messages"][-1].content)
```

**실행 흐름**:
```
START → llm_node → [도구 호출?] → tools_node → llm_node → [완료] → END
```

---

## rLLM SDK 연동

LangGraph에서 LLM을 담당하는 `ChatOpenAI`에 **traced 클라이언트**를 주입하면, 모든 LLM 호출이 자동으로 추적된다. 나머지 LangGraph 코드는 그대로 유지된다.

```python
from rllm.sdk import get_chat_client, get_chat_client_async
from langchain_openai import ChatOpenAI

# 1. traced 클라이언트 생성
traced_client = get_chat_client(base_url="http://localhost:8000/v1", api_key="EMPTY")
traced_async_client = get_chat_client_async(base_url="http://localhost:8000/v1", api_key="EMPTY")

# 2. ChatOpenAI에 주입 (이 한 줄만 바뀜)
model = ChatOpenAI(
    model="your-model",
    client=traced_client,
    async_client=traced_async_client,
)

# 3. 이하 LangGraph 코드는 동일
model_with_tools = model.bind_tools(tools)
```

`agent_run_func`에서 이 에이전트를 실행하면 rLLM이 trajectory를 자동 수집한다:

```python
from rllm import AgentTrainer

async def agent_run_func(question: str, ground_truth: str, **kwargs) -> float:
    result = await agent.ainvoke({"messages": [HumanMessage(content=question)]})
    answer = result["messages"][-1].content
    return 1.0 if ground_truth in answer else 0.0

trainer = AgentTrainer(agent_run_func=agent_run_func, train_dataset=..., config=...)
trainer.train()
```

---

## 멀티에이전트 지원

**Subgraph(서브그래프)** 방식으로 에이전트를 모듈화할 수 있다. 전문화된 에이전트 각각을 독립 그래프로 구성하고, 오케스트레이터 그래프에서 노드로 포함시킨다.

```python
# 전문 에이전트 (서브그래프)
specialist_graph = StateGraph(MessagesState)
specialist_graph.add_node("search", search_node)
specialist_graph.add_edge(START, "search")
specialist_graph.add_edge("search", END)
specialist = specialist_graph.compile()

# 오케스트레이터 그래프
main_graph = StateGraph(MessagesState)
main_graph.add_node("orchestrator", orchestrator_node)
main_graph.add_node("specialist", specialist)   # 서브그래프를 노드로 추가
main_graph.add_edge(START, "orchestrator")
main_graph.add_conditional_edges("orchestrator", route, {"specialist": "specialist", "end": END})
main_graph.add_edge("specialist", "orchestrator")
```

---

## 다른 프레임워크와의 비교

| 특징 | LangGraph |
|---|---|
| **핵심 추상화** | 상태 머신 (노드 + 엣지) |
| **제어 흐름 정의** | 코드에서 명시적으로 선언 |
| **상태 관리** | 중앙집중식 TypedDict |
| **순환 워크플로우** | 조건부 엣지로 루프 표현 |
| **디버깅** | Checkpointing + 시간 여행 디버깅 |
| **학습 곡선** | 중상 (그래프 개념 이해 필요) |
| **적합한 상황** | 복잡한 워크플로우, 프로덕션, 인간 개입이 필요한 시스템 |

SmolAgent처럼 LLM이 흐름을 동적으로 결정하는 방식과 달리, LangGraph는 **사람이 미리 흐름을 설계**하고 LLM은 각 노드에서의 판단만 담당한다. 예측 가능성과 제어 가능성이 높다.
