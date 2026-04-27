# 순수 openai.OpenAI 클라이언트

> 출처: https://platform.openai.com/docs/guides/function-calling  
> GitHub: https://github.com/openai/openai-python

---

## 개요

프레임워크 없이 `openai.OpenAI` 클라이언트를 직접 사용하는 방식이다. LangGraph, SmolAgent 등의 에이전트 프레임워크는 이 클라이언트 위에 추상화 레이어를 얹은 것이다. 직접 사용하면 추상화가 없어 코드가 길어지지만, 모든 것을 완전히 제어할 수 있다. rLLM SDK와의 연동이 가장 단순한 방법이기도 하다.

---

## 핵심 개념

### client.chat.completions.create()

LLM에 메시지를 보내고 응답을 받는 기본 API. `messages` 리스트로 대화 이력을 관리한다.

```python
from openai import OpenAI

client = OpenAI(api_key="sk-...")

response = client.chat.completions.create(
    model="gpt-4o",
    messages=[
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "안녕하세요!"},
    ],
)

print(response.choices[0].message.content)
```

### 도구 호출 (Function Calling)

`tools` 파라미터에 JSON 스키마로 도구를 정의하면, LLM이 도구 호출 여부와 인자를 결정한다. `finish_reason == "tool_calls"`일 때 도구를 실행하고 결과를 메시지에 추가한 뒤 다시 API를 호출하는 루프를 직접 구현해야 한다.

---

## 기본 사용 예시

```python
from openai import OpenAI
import json

client = OpenAI(api_key="sk-...")

# 1. 도구를 JSON 스키마로 정의
tools = [
    {
        "type": "function",
        "function": {
            "name": "add",
            "description": "두 수를 더합니다.",
            "parameters": {
                "type": "object",
                "properties": {
                    "a": {"type": "integer", "description": "첫 번째 수"},
                    "b": {"type": "integer", "description": "두 번째 수"},
                },
                "required": ["a", "b"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "multiply",
            "description": "두 수를 곱합니다.",
            "parameters": {
                "type": "object",
                "properties": {
                    "a": {"type": "integer"},
                    "b": {"type": "integer"},
                },
                "required": ["a", "b"],
            },
        },
    },
]

# 2. 실제 함수 구현
def add(a: int, b: int) -> int:
    return a + b

def multiply(a: int, b: int) -> int:
    return a * b

def execute_tool(name: str, args: dict) -> str:
    if name == "add":
        return str(add(**args))
    elif name == "multiply":
        return str(multiply(**args))
    return "unknown tool"

# 3. 에이전트 루프 직접 구현
def run_agent(user_message: str) -> str:
    messages = [{"role": "user", "content": user_message}]

    while True:
        response = client.chat.completions.create(
            model="gpt-4o",
            messages=messages,
            tools=tools,
            tool_choice="auto",
        )

        choice = response.choices[0]

        # 도구 호출이 없으면 최종 응답 반환
        if choice.finish_reason != "tool_calls":
            return choice.message.content

        # 어시스턴트 메시지를 히스토리에 추가
        messages.append({"role": "assistant", "content": choice.message.content})

        # 도구를 실행하고 결과를 히스토리에 추가
        for tool_call in choice.message.tool_calls:
            args = json.loads(tool_call.function.arguments)
            result = execute_tool(tool_call.function.name, args)
            messages.append({
                "role": "tool",
                "tool_call_id": tool_call.id,
                "content": result,
            })

# 4. 실행
answer = run_agent("15와 3을 더한 후 10을 곱해줘")
print(answer)  # 180
```

---

## 비동기 패턴

```python
from openai import AsyncOpenAI
import asyncio
import json

async_client = AsyncOpenAI(api_key="sk-...")

async def run_agent_async(user_message: str) -> str:
    messages = [{"role": "user", "content": user_message}]

    while True:
        response = await async_client.chat.completions.create(
            model="gpt-4o",
            messages=messages,
            tools=tools,
            tool_choice="auto",
        )

        choice = response.choices[0]
        if choice.finish_reason != "tool_calls":
            return choice.message.content

        messages.append({"role": "assistant", "content": choice.message.content})
        for tool_call in choice.message.tool_calls:
            args = json.loads(tool_call.function.arguments)
            result = execute_tool(tool_call.function.name, args)
            messages.append({
                "role": "tool",
                "tool_call_id": tool_call.id,
                "content": result,
            })
```

---

## rLLM SDK 연동 (가장 단순한 패턴)

`openai.OpenAI` 클라이언트를 `get_chat_client()`로 교체하기만 하면 된다. 나머지 코드는 한 줄도 바꾸지 않아도 된다.

```python
# 기존 코드:
# client = OpenAI(api_key="sk-...")

# rLLM SDK로 교체 (이 한 줄만!):
from rllm.sdk import get_chat_client
client = get_chat_client(base_url="http://localhost:8000/v1", api_key="EMPTY")

# 이하 에이전트 루프 코드는 동일 (OpenAI 인터페이스 호환)
def run_agent(user_message: str) -> str:
    messages = [{"role": "user", "content": user_message}]
    while True:
        response = client.chat.completions.create(
            model="your-model",
            messages=messages,
            tools=tools,
            tool_choice="auto",
        )
        # ... (위와 동일)
```

`AgentTrainer`와 연결:

```python
from rllm import AgentTrainer

def agent_run_func(question: str, ground_truth: str, **kwargs) -> float:
    answer = run_agent(question)
    return 1.0 if ground_truth.lower() in answer.lower() else 0.0

trainer = AgentTrainer(
    agent_run_func=agent_run_func,
    train_dataset=train_ds,
    config=config,
    backend="verl",
)
trainer.train()
```

---

## 다른 프레임워크와의 비교

| 특징 | 순수 OpenAI 클라이언트 |
|---|---|
| **추상화 수준** | 없음 (가장 낮음) |
| **도구 정의** | JSON 스키마 직접 작성 |
| **에이전트 루프** | 개발자가 직접 구현 |
| **상태 관리** | `messages` 리스트를 직접 관리 |
| **멀티에이전트** | 직접 구현 필요 |
| **학습 곡선** | 중간 (OpenAI API 이해 필요, 프레임워크 불필요) |
| **rLLM 연동 난이도** | 매우 낮음 (클라이언트 1줄 교체) |
| **적합한 상황** | rLLM SDK 학습 시작점, 완전한 제어가 필요한 경우, 의존성 최소화 |

에이전트 프레임워크들은 이 패턴의 반복되는 부분(루프 관리, 도구 실행, 메시지 추가)을 자동화한 것이다. 프레임워크를 처음 배우기 전에 이 패턴을 이해하면 프레임워크의 역할이 명확해진다.
