# Google ADK (Agent Development Kit)

> 출처: https://google.github.io/adk-docs/  
> GitHub: https://github.com/google/adk-python

---

## 개요

Google ADK는 Google이 개발한 에이전트 프레임워크로, Gemini 모델과 Vertex AI 생태계에 최적화되어 있다. 가장 큰 특징은 **에이전트 타입을 두 가지로 명확히 분리**한다는 점이다: LLM이 동적으로 판단하는 `LlmAgent`와, 순서나 구조가 미리 정해진 워크플로우 에이전트(`SequentialAgent`, `ParallelAgent`)다. 이 둘을 조합하여 복잡한 멀티에이전트 시스템을 구성한다.

---

## 핵심 개념

### LlmAgent

LLM이 도구 사용 여부와 순서를 동적으로 결정하는 일반 에이전트.

```python
from google.adk.agents import Agent

researcher = Agent(
    name="researcher",
    model="gemini-2.5-flash",
    instruction="주어진 주제를 철저히 조사합니다. 필요한 도구를 활용하세요.",
    tools=[google_search, web_scraper],
)
```

### SequentialAgent

여러 sub-agent를 **정해진 순서대로** 실행하는 워크플로우 에이전트. LLM이 아닌 결정론적 흐름이다.

### ParallelAgent

여러 sub-agent를 **동시에** 실행하고 결과를 통합하는 워크플로우 에이전트.

### Runner & Session

- **Runner**: 에이전트 실행 엔진
- **Session**: 대화 상태와 메모리를 관리하는 컨테이너

```python
from google.adk import Runner

runner = Runner()
result = runner.run_sync(agent=researcher, input="AI의 최신 동향을 조사해줘")
```

---

## 기본 사용 예시

```python
from google.adk.agents import Agent
from google.adk import Runner

# 1. 에이전트 정의
researcher = Agent(
    name="researcher",
    model="gemini-2.5-flash",
    instruction="주어진 주제를 깊이 있게 조사하세요.",
    tools=[google_search],
)

# 2. 실행
runner = Runner()

# 동기
result = runner.run_sync(agent=researcher, input="양자 컴퓨팅의 최신 발전을 설명해줘")
print(result.output)

# 비동기
result = await runner.run(agent=researcher, input="기계학습의 미래는?")
print(result.output)
```

---

## 멀티에이전트 오케스트레이션

### SequentialAgent (순차 처리)

각 에이전트가 이전 에이전트의 출력을 받아 처리하는 파이프라인 패턴.

```python
from google.adk.agents import Agent, SequentialAgent

# 각 단계를 담당하는 전문 에이전트
parser_agent = Agent(
    name="parser",
    model="gemini-2.5-flash",
    instruction="문서에서 텍스트와 구조를 추출합니다.",
    tools=[document_parser],
)

extractor_agent = Agent(
    name="extractor",
    model="gemini-2.5-flash",
    instruction="파싱된 텍스트에서 핵심 정보를 추출합니다.",
    tools=[information_extractor],
)

summarizer_agent = Agent(
    name="summarizer",
    model="gemini-2.5-flash",
    instruction="추출된 정보를 간결하게 요약합니다.",
    tools=[summary_generator],
)

# 순차 파이프라인 구성
document_pipeline = SequentialAgent(
    name="document_processor",
    sub_agents=[parser_agent, extractor_agent, summarizer_agent],
    instruction="문서를 파싱 → 추출 → 요약 순서로 처리합니다.",
)

runner = Runner()
result = runner.run_sync(agent=document_pipeline, input="annual_report.pdf를 처리해줘")
```

### ParallelAgent (병렬 처리)

```python
from google.adk.agents import ParallelAgent

search_agent = Agent(name="searcher", model="gemini-2.5-flash", ...)
analytics_agent = Agent(name="analyzer", model="gemini-2.5-flash", ...)
trend_agent = Agent(name="trend_spotter", model="gemini-2.5-flash", ...)

# 세 에이전트를 동시 실행
analysis_engine = ParallelAgent(
    name="parallel_analyzer",
    sub_agents=[search_agent, analytics_agent, trend_agent],
    instruction="모든 에이전트를 병렬로 실행하고 결과를 통합합니다.",
)

result = await runner.run(agent=analysis_engine, input="AI 시장 분석")
```

---

## rLLM SDK 연동

Google ADK는 Gemini 모델을 기본으로 하지만, LangChain의 ChatOpenAI를 통해 OpenAI 호환 traced 클라이언트를 주입할 수 있다.

```python
from google.adk.agents import Agent
from google.adk import Runner
from rllm.sdk import get_chat_client_async
from langchain_openai import ChatOpenAI
from rllm import AgentTrainer

# 1. traced 클라이언트 생성
traced_async_client = get_chat_client_async(
    base_url="http://localhost:8000/v1",
    api_key="EMPTY",
)

# 2. LangChain ChatOpenAI에 주입
custom_llm = ChatOpenAI(
    async_client=traced_async_client,
    model="your-model",
)

# 3. 에이전트 정의 (커스텀 모델 지정)
agent = Agent(
    name="researcher",
    model=custom_llm,    # traced LLM 주입
    instruction="주어진 주제를 조사합니다.",
    tools=[...],
)

runner = Runner()

# 4. agent_run_func 작성
async def agent_run_func(question: str, ground_truth: str, **kwargs) -> float:
    result = await runner.run(agent=agent, input=question)
    return 1.0 if ground_truth in result.output else 0.0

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

| 특징 | Google ADK |
|---|---|
| **핵심 추상화** | LlmAgent + SequentialAgent/ParallelAgent |
| **에이전트 타입** | LLM 기반(동적) vs 워크플로우(결정론적) 명확히 분리 |
| **멀티에이전트** | Sequential/Parallel 에이전트로 오케스트레이션 |
| **최적화 대상** | Gemini 모델, Vertex AI, Google Cloud |
| **상태 관리** | Session 객체로 체계적 관리 |
| **학습 곡선** | 중상 (에이전트 타입 구분 이해 필요) |
| **적합한 상황** | Google Cloud 환경, 복잡한 순차/병렬 워크플로우 |

LangGraph가 그래프 엣지로 흐름을 정의한다면, Google ADK는 `SequentialAgent`/`ParallelAgent`라는 전용 클래스로 워크플로우를 표현한다. 개념이 더 명시적이고 읽기 쉽다는 장점이 있다.
