# SmolAgent

> 출처: https://huggingface.co/docs/smolagents/en/index  
> GitHub: https://github.com/huggingface/smolagents

---

## 개요

SmolAgent는 HuggingFace가 만든 **경량 에이전트 프레임워크**다. 핵심 아이디어는 LLM이 도구를 사용하는 방식을 단순화하는 것으로, 특히 **LLM이 직접 Python 코드를 작성하여 행동을 실행**하는 `CodeAgent` 방식이 특징이다. 전체 라이브러리가 ~1000줄 수준으로 작고, 몇 줄의 코드만으로 에이전트를 시작할 수 있다.

---

## 핵심 개념

### CodeAgent

LLM이 행동을 **Python 코드**로 표현하는 에이전트. LLM이 코드를 생성하면 SmolAgent가 실행하고 결과를 다시 LLM에 전달한다. 복잡한 제어 흐름(조건, 반복 등)을 자유롭게 표현할 수 있다.

```
사용자 요청 → LLM이 Python 코드 생성 → 코드 실행 → 결과 반환 → LLM이 다음 코드 생성 → ...
→ final_answer() 호출 시 종료
```

### ToolCallingAgent

LLM이 행동을 **구조화된 JSON**으로 표현하는 에이전트. 코드를 실행하지 않고 미리 정의된 도구를 JSON 형태로 호출한다. 더 예측 가능하고 안전하다.

### Tool (@tool 데코레이터)

에이전트가 호출할 수 있는 함수. `@tool` 데코레이터로 간단하게 정의하며, 함수의 타입 힌트와 docstring이 LLM의 시스템 프롬프트에 자동으로 포함된다.

```python
from smolagents import tool

@tool
def add(a: int, b: int) -> int:
    """두 수를 더합니다.
    
    Args:
        a: 첫 번째 정수
        b: 두 번째 정수
    """
    return a + b
```

도구 정의 규칙:
- 모든 파라미터에 타입 힌트 필수
- Docstring에 설명과 `Args:` 섹션 포함 (LLM이 이 정보를 사용)
- 함수 이름이 도구 식별자가 됨

---

## 기본 사용 예시

### CodeAgent

```python
from smolagents import CodeAgent, InferenceClientModel, tool

@tool
def add(a: int, b: int) -> int:
    """두 수를 더합니다."""
    return a + b

@tool
def multiply(a: int, b: int) -> int:
    """두 수를 곱합니다."""
    return a * b

model = InferenceClientModel(model_id="meta-llama/Llama-3.3-70B-Instruct")

agent = CodeAgent(
    tools=[add, multiply],
    model=model,
    add_base_tools=True,   # 파이썬 인터프리터, 웹 검색 등 기본 도구 추가
)

result = agent.run("15와 3을 더한 후 10을 곱해줘")
print(result)  # 180
```

에이전트 내부 동작(로그):
```
Step 0:
Executing code:
    result = add(a=15, b=3)
    final_result = multiply(a=result, b=10)
    final_answer(final_result)
    
Out - Final answer: 180
```

### ToolCallingAgent

```python
from smolagents import ToolCallingAgent, InferenceClientModel, tool

@tool
def search_web(query: str) -> str:
    """웹에서 정보를 검색합니다."""
    return f"검색 결과: {query}에 관한 정보..."

model = InferenceClientModel(model_id="meta-llama/Llama-3.3-70B-Instruct")

agent = ToolCallingAgent(
    tools=[search_web],
    model=model,
)

result = agent.run("최근 AI 뉴스를 찾아줘")
print(result)
```

---

## rLLM SDK 연동

SmolAgent는 `OpenAIServerModel`을 통해 OpenAI 호환 서버와 연동한다. rLLM SDK의 traced 클라이언트는 OpenAI 호환 인터페이스를 제공하므로, 서버 URL을 traced 엔드포인트로 지정하면 된다.

```python
from smolagents import CodeAgent, OpenAIServerModel
from rllm.sdk import get_chat_client

# rLLM traced 클라이언트 서버 주소 사용
model = OpenAIServerModel(
    model_id="your-model",
    api_base="http://localhost:8000/v1",   # rLLM/vLLM 서버
    api_key="EMPTY",
)

agent = CodeAgent(tools=[tool1, tool2], model=model)

# agent_run_func으로 래핑하여 AgentTrainer에 전달
from rllm import AgentTrainer

async def agent_run_func(question: str, ground_truth: str, **kwargs) -> float:
    result = agent.run(question)
    return 1.0 if ground_truth in str(result) else 0.0

trainer = AgentTrainer(agent_run_func=agent_run_func, train_dataset=..., config=...)
trainer.train()
```

---

## 멀티에이전트 지원

`managed_agents` 파라미터로 다른 에이전트를 하위 에이전트로 등록하면, 매니저 에이전트가 필요에 따라 위임한다.

```python
from smolagents import CodeAgent, InferenceClientModel

model = InferenceClientModel(model_id="meta-llama/Llama-3.3-70B-Instruct")

# 전문 에이전트
web_agent = CodeAgent(tools=[search_web], model=model)
web_agent.name = "web_search_agent"
web_agent.description = "웹 검색이 필요할 때 사용"

# 매니저 에이전트
manager = CodeAgent(
    tools=[],
    model=model,
    managed_agents=[web_agent],   # 하위 에이전트 등록
)

result = manager.run("AI 최신 논문을 검색해서 요약해줘")
```

---

## 다른 프레임워크와의 비교

| 특징 | SmolAgent |
|---|---|
| **핵심 추상화** | 코드 생성 기반 실행 |
| **제어 흐름 정의** | LLM이 동적으로 코드로 작성 |
| **상태 관리** | 암시적 (에이전트 내부 관리) |
| **순환 워크플로우** | LLM이 필요에 따라 반복 생성 |
| **디버깅** | `agent.logs`로 각 단계 추적 |
| **학습 곡선** | 낮음 (직관적, 최소 코드) |
| **적합한 상황** | 빠른 프로토타입, 동적 문제 해결, 경량 배포 |

LangGraph가 흐름을 **사람이 미리 설계**한다면, SmolAgent는 **LLM이 실행 시점에 동적으로 결정**한다. 유연성이 높지만, LLM이 생성한 코드를 실행하므로 보안 샌드박싱을 고려해야 한다.
