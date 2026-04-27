# OpenAI Agents SDK

> 출처: https://openai.github.io/openai-agents-python/  
> GitHub: https://github.com/openai/openai-agents-python

---

## 개요

OpenAI Agents SDK는 OpenAI가 직접 개발한 공식 에이전트 프레임워크다. 이전의 실험적 라이브러리인 Swarm을 계승하여 프로덕션 수준으로 발전시킨 것으로, `Agent`, `Runner`, `Handoff`라는 세 가지 핵심 개념을 중심으로 멀티에이전트 시스템을 구성한다.

---

## 핵심 개념

### Agent

instructions(시스템 프롬프트), tools, handoffs로 구성된 LLM 단위. 특정 역할과 도구를 갖춘 독립적인 에이전트다.

```python
from agents import Agent

agent = Agent(
    name="Assistant",
    instructions="You are a helpful assistant.",
    model="gpt-4o",
    tools=[get_weather, fetch_news],
    handoffs=[billing_agent, refund_agent],   # 위임 가능한 에이전트 목록
)
```

### Runner

에이전트 실행을 관리하는 엔진. LLM 호출 루프와 도구 실행을 자동으로 처리한다.

```python
from agents import Runner

# 동기
result = Runner.run_sync(agent, "서울의 날씨는 어때?")

# 비동기
result = await Runner.run(agent, "최신 AI 뉴스를 알려줘")

print(result.final_output)
```

### @function_tool

Python 함수를 LLM이 호출 가능한 도구로 변환한다. 함수명, docstring, 타입 힌트에서 JSON 스키마를 자동 생성한다.

```python
from agents import function_tool

@function_tool
def get_weather(city: str) -> str:
    """주어진 도시의 날씨를 가져옵니다."""
    return f"{city}의 날씨는 맑음"
```

### Handoff (에이전트 간 위임)

한 에이전트가 다른 에이전트로 작업을 위임하는 메커니즘. 트리아지(분류) 에이전트가 전문 에이전트로 라우팅하는 패턴에 적합하다.

### Guardrail

입출력 검증. 에이전트의 응답이 특정 조건을 만족하는지 검사하여 안전성과 예측 가능성을 보장한다.

---

## 기본 사용 예시

```python
from agents import Agent, Runner, function_tool

@function_tool
def add(a: int, b: int) -> int:
    """두 수를 더합니다."""
    return a + b

@function_tool
def multiply(a: int, b: int) -> int:
    """두 수를 곱합니다."""
    return a * b

agent = Agent(
    name="MathAssistant",
    instructions="수학 문제를 단계별로 풀어드립니다.",
    model="gpt-4o",
    tools=[add, multiply],
)

result = Runner.run_sync(agent, "15와 3을 더한 후 10을 곱해줘")
print(result.final_output)  # 180
```

---

## Handoff 패턴 예시

```python
from agents import Agent, Runner, handoff

# 전문 에이전트 정의
billing_agent = Agent(
    name="Billing Agent",
    instructions="결제 및 청구 문제를 처리합니다.",
)

refund_agent = Agent(
    name="Refund Agent",
    instructions="환불 요청을 처리합니다.",
)

# 트리아지 에이전트: 문의를 적절한 전문 에이전트로 라우팅
triage_agent = Agent(
    name="Triage Agent",
    instructions="고객 문의를 분석하여 적절한 담당 에이전트로 위임합니다.",
    handoffs=[
        billing_agent,
        handoff(
            refund_agent,
            tool_name_override="transfer_to_refund_team",
            tool_description_override="환불 관련 요청을 환불 팀으로 전달합니다.",
        ),
    ],
)

result = await Runner.run(triage_agent, "환불을 받고 싶은데 어떻게 하나요?")
print(result.final_output)
```

---

## rLLM SDK 연동

`Agent` 생성 시 `model_client` 파라미터에 traced 클라이언트를 주입하면, 모든 LLM 호출이 자동으로 추적된다.

```python
from agents import Agent, Runner, function_tool
from rllm.sdk import get_chat_client
from rllm import AgentTrainer

# 1. traced 클라이언트 생성
traced_client = get_chat_client(base_url="http://localhost:8000/v1", api_key="EMPTY")

# 2. Agent에 traced 클라이언트 주입 (이 한 줄만 추가)
agent = Agent(
    name="MathAssistant",
    instructions="수학 문제를 풀어드립니다.",
    model="your-model",
    model_client=traced_client,
    tools=[add, multiply],
)

# 3. agent_run_func 작성
async def agent_run_func(question: str, ground_truth: str, **kwargs) -> float:
    result = await Runner.run(agent, question)
    return 1.0 if ground_truth in result.final_output else 0.0

# 4. 학습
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

| 특징 | OpenAI Agents SDK |
|---|---|
| **핵심 추상화** | Agent + Runner + Handoff |
| **도구 정의** | `@function_tool` 데코레이터 |
| **멀티에이전트** | Handoff(위임) 패턴 |
| **상태 관리** | Runner가 대화 이력 자동 관리 |
| **학습 곡선** | 낮음 (핵심 개념이 명확) |
| **적합한 상황** | 빠른 구현, 역할 기반 멀티에이전트, 프로덕션 시스템 |

LangGraph처럼 그래프를 명시적으로 정의하지 않아도 되고, SmolAgent처럼 코드를 생성하지도 않는다. 에이전트의 역할(instructions)과 위임 대상(handoffs)을 선언적으로 기술하는 방식이다.
