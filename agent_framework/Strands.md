# Strands Agents

> 출처: https://strandsagents.com/latest/  
> GitHub: https://github.com/strands-agents/sdk-python

---

## 개요

Strands Agents는 AWS가 개발한 에이전트 프레임워크로, AWS Bedrock 생태계에 최적화되어 있다. 핵심 철학은 **최대한 단순하게**: `@tool` 데코레이터로 함수를 도구로 만들고, `Agent` 클래스에 넘기면 끝이다. 다른 프레임워크 대비 코드량이 가장 적고, 별도의 그래프나 러너 개념 없이도 에이전트를 즉시 실행할 수 있다.

---

## 핵심 개념

### Agent 클래스

도구 목록과 모델을 받아 에이전트를 구성한다. 인스턴스를 함수처럼 호출하면 바로 실행된다.

```python
from strands import Agent

agent = Agent(
    tools=[tool1, tool2],
    model=BedrockModel(model_id="us.amazon.claude-3-5-sonnet-20241022-v2:0"),
)

response = agent("질문 또는 지시를 여기에 입력")
```

### @tool 데코레이터

Python 함수를 에이전트의 도구로 등록한다. 함수의 docstring과 타입 힌트가 LLM의 시스템 프롬프트에 자동 포함된다.

```python
from strands import tool

@tool
def calculator(expression: str) -> float:
    """
    수식을 계산합니다.
    
    Args:
        expression: 계산할 수식 문자열 (예: '2 + 3 * 4')
    """
    return float(eval(expression))
```

### BedrockModel

AWS Bedrock의 LLM 프로바이더. Claude, Llama 등 Bedrock에서 지원하는 모델을 지정한다.

```python
from strands.models import BedrockModel

model = BedrockModel(
    model_id="us.amazon.claude-3-5-sonnet-20241022-v2:0",
    region="us-west-2",
    temperature=0.7,
)
```

---

## 기본 사용 예시

```python
from strands import Agent, tool
from strands.models import BedrockModel

# 1. 도구 정의
@tool
def add(a: int, b: int) -> int:
    """두 수를 더합니다."""
    return a + b

@tool
def multiply(a: int, b: int) -> int:
    """두 수를 곱합니다."""
    return a * b

@tool
def fetch_wikipedia(topic: str) -> str:
    """Wikipedia에서 주제에 대한 정보를 가져옵니다."""
    return f"{topic}에 대한 Wikipedia 내용..."

# 2. 모델 설정
model = BedrockModel(
    model_id="us.amazon.claude-3-5-sonnet-20241022-v2:0",
    region="us-west-2",
)

# 3. 에이전트 생성 및 실행 (직접 호출)
agent = Agent(tools=[add, multiply, fetch_wikipedia], model=model)

response = agent("1764의 제곱근을 구하고, 그 숫자에 대해 Wikipedia에서 찾아줘")
print(response)
```

### 도구 동적 로딩

```python
# tools/ 디렉토리에 있는 @tool 함수들을 자동으로 로드
agent = Agent(load_tools_from_directory=True)
```

---

## rLLM SDK 연동

Strands의 `model` 파라미터에 OpenAI 호환 래퍼를 만들어 traced 클라이언트를 주입한다.

```python
from strands import Agent, tool
from rllm.sdk import get_chat_client
from rllm import AgentTrainer

# 1. traced 클라이언트 생성
traced_client = get_chat_client(base_url="http://localhost:8000/v1", api_key="EMPTY")

# 2. Strands 호환 모델 래퍼 작성
class RLLMModel:
    def __init__(self, client, model_name: str):
        self.client = client
        self.model_name = model_name

    def __call__(self, prompt: str, **kwargs) -> str:
        response = self.client.chat.completions.create(
            model=self.model_name,
            messages=[{"role": "user", "content": prompt}],
            **kwargs,
        )
        return response.choices[0].message.content

# 3. 에이전트 생성 (traced 모델 주입)
rllm_model = RLLMModel(traced_client, model_name="your-model")
agent = Agent(tools=[add, multiply], model=rllm_model)

# 4. agent_run_func 작성
def agent_run_func(question: str, ground_truth: str, **kwargs) -> float:
    response = agent(question)
    return 1.0 if ground_truth.lower() in str(response).lower() else 0.0

# 5. 학습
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

| 특징 | Strands Agents |
|---|---|
| **핵심 추상화** | Agent + @tool |
| **도구 정의** | `@tool` 데코레이터 (가장 간단) |
| **실행 방식** | 에이전트 인스턴스를 직접 호출 |
| **멀티에이전트** | `managed_agents` 파라미터로 위임 |
| **최적화 대상** | AWS Bedrock, Claude, Llama |
| **학습 곡선** | 매우 낮음 (Agent + @tool만 알면 됨) |
| **적합한 상황** | AWS 환경, 빠른 프로토타입, 단순한 도구 중심 에이전트 |

다른 프레임워크들이 Runner, Graph, Session 등의 부가 개념을 도입하는 데 비해, Strands는 `Agent(tools=[...])` → 직접 호출이라는 최소한의 패턴을 유지한다. AWS Bedrock과의 통합이 네이티브로 제공된다는 점이 가장 큰 차별점이다.
