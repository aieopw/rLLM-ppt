# rLLM SDK

> 출처: https://rllm-project.readthedocs.io/en/latest/  
> 참고: https://rllm-project.com/post.html?post=rllm_v0.2.md

---

## 개요

rLLM SDK는 **기존 에이전트 프레임워크(LangGraph, SmolAgent, OpenAI Agents SDK 등)를 최소한의 코드 수정으로 강화학습에 연결하는 통합 도구**다.

BaseAgent/BaseEnv 방식이 rLLM 기본 클래스를 상속하여 에이전트와 환경을 처음부터 구현하는 방식이라면, SDK 방식은 **이미 작성된 에이전트 코드를 그대로 두고 LLM 클라이언트만 교체**하여 RL 학습 파이프라인에 연결한다.

---

## 핵심 아이디어: Traced 클라이언트

SDK 방식의 핵심은 **LLM 클라이언트를 rLLM의 추적(traced) 클라이언트로 교체**하는 것이다.

```python
from rllm.sdk import get_chat_client, get_chat_client_async

# 동기
client = get_chat_client(base_url="http://localhost:8000/v1", api_key="EMPTY")

# 비동기
client = get_chat_client_async(base_url="http://localhost:8000/v1", api_key="EMPTY")
```

이 클라이언트를 기존 에이전트에 주입하면, rLLM이 모든 LLM 호출을 자동으로 추적하여 trajectory를 수집한다. 에이전트 로직은 그대로 유지된다.

---

## 주요 API

### `get_chat_client()` / `get_chat_client_async()`

OpenAI 호환 인터페이스를 제공하는 traced 클라이언트를 생성한다.

| 파라미터 | 타입 | 설명 |
|---|---|---|
| `base_url` | str | LLM 서버 URL (vLLM, OpenAI 등) |
| `api_key` | str | API 키 |

반환된 클라이언트는 기존 `openai.OpenAI` 클라이언트와 동일한 인터페이스를 가지므로, `ChatOpenAI`, `openai.OpenAI` 등 어디에든 그대로 주입할 수 있다.

---

### `agent_run_func`

SDK 방식의 진입점. `AgentTrainer`에 `agent_run_func` 파라미터로 전달하는 함수다.

```python
async def agent_run_func(
    **kwargs   # 데이터셋 레코드의 모든 필드가 키워드 인자로 전달됨
) -> float:    # 반환값: 보상 (RL 학습 신호)
    ...
    return reward
```

- **입력**: 데이터셋 레코드 필드 (question, ground_truth 등)
- **출력**: `float` — 보상값. rLLM이 이 값을 RL 학습 신호로 사용한다
- 함수 내부에서 traced 클라이언트를 사용하면 모든 LLM 호출이 자동으로 추적된다

---

## BaseAgent/BaseEnv 방식과의 비교

| 측면 | BaseAgent/BaseEnv | rLLM SDK |
|---|---|---|
| **적합한 상황** | 에이전트를 처음부터 설계 | 기존 프레임워크 에이전트 활용 |
| **코드 작성량** | 많음 (두 클래스 모두 구현) | 최소 (`agent_run_func`만 작성) |
| **프레임워크 의존성** | rLLM 기본 클래스에 종속 | 프레임워크 무관 |
| **상태/trajectory 관리** | 에이전트가 직접 관리 | rLLM이 투명하게 추적 |
| **AgentTrainer 파라미터** | `agent_class`, `env_class` | `agent_run_func` |
| **내부 트레이너 클래스** | `AgentPPOTrainer` | `AgentSdkTrainer` |

`agent_run_func`를 전달하면 `AgentTrainer` 내부에서 자동으로 `AgentSdkTrainer` 경로로 라우팅된다.

---

## 지원 프레임워크

traced 클라이언트를 주입할 수 있는 모든 프레임워크와 호환된다:

- LangGraph (LangChain)
- SmolAgent (HuggingFace)
- OpenAI Agents SDK
- Google ADK
- Strands
- 순수 `openai.OpenAI` 클라이언트

---

## 실행 흐름

```
AgentTrainer(agent_run_func=..., backend="verl")
    ↓
내부 라우팅: agent_run_func 감지 → AgentSdkTrainer 선택
    ↓
for batch in train_dataloader:
  ├── [1] 배치 샘플별 agent_run_func 병렬 실행 (Ray 비동기)
  │       ↳ 실행 중 traced 클라이언트가 LLM 호출 자동 추적
  │
  ├── [2] Trajectory 수집
  │       LLM 호출 추적 데이터 → DataProto 변환
  │
  ├── [3] 보상: agent_run_func의 반환값(float) 사용
  │
  ├── [4] 어드밴티지 계산 (GRPO, REINFORCE 등)
  │
  └── [5] 모델 업데이트 (verl/tinker 백엔드)
```

---

## 사용 예시 1: 수학 추론 (직접 호출)

```python
from rllm import AgentTrainer
from rllm.sdk import get_chat_client
from rllm.reward import math_reward_fn

def rollout(**kwargs):
    question = kwargs["question"]
    ground_truth = kwargs["ground_truth"]

    client = get_chat_client(base_url="http://localhost:8000/v1", api_key="EMPTY")

    response = client.chat.completions.create(
        model="deepseek-r1-distill-qwen-1.5b",
        messages=[
            {"role": "system", "content": "Solve step by step. Put final answer in \\boxed{}."},
            {"role": "user", "content": question},
        ],
        max_tokens=2048,
    )

    reward = math_reward_fn(response.choices[0].message.content, ground_truth)
    return float(reward)

trainer = AgentTrainer(
    agent_run_func=rollout,
    train_dataset=train_ds,
    val_dataset=val_ds,
    config=config,
    backend="verl",
)
trainer.train()
```

---

## 사용 예시 2: LangGraph RAG 에이전트

```python
from rllm import AgentTrainer
from rllm.sdk import get_chat_client_async
from langchain_openai import ChatOpenAI

async def run_search_agent(question: str, ground_truth: str, **kwargs) -> float:
    # traced 클라이언트를 LangChain에 주입
    client = get_chat_client_async(base_url="http://localhost:8000/v1", api_key="EMPTY")
    llm = ChatOpenAI(client=client, model="gpt-4")

    # 기존 LangGraph 에이전트 코드 그대로 사용
    agent = create_rag_graph(llm)
    result = await agent.ainvoke({"question": question, "max_search_turns": 3})

    # 보상 계산
    return 1.0 if ground_truth.lower() in result.get("answer", "").lower() else 0.0

trainer = AgentTrainer(
    agent_run_func=run_search_agent,
    train_dataset=hotpotqa_train,
    val_dataset=hotpotqa_val,
    config=config,
    backend="verl",
)
trainer.train()
```

---

## 주요 설정

`AgentTrainer`에 전달하는 `config`에서 SDK 방식에서도 동일한 설정 키를 사용한다:

```yaml
rllm:
  agent:
    max_steps: 5              # 에피소드당 최대 LLM 호출 수
    trajectory_timeout: 60   # 에이전트 실행 타임아웃 (초)

data:
  train_batch_size: 32
  max_response_length: 8192

algorithm:
  adv_estimator: grpo        # GRPO, reinforce_plus_plus, rloo 등

actor_rollout_ref:
  rollout:
    n: 4                     # 프롬프트당 생성 rollout 수 (GRPO 그룹 크기)

trainer:
  total_epochs: 3
  test_freq: 100
  logger: ["wandb"]
```

---

## 설계 원칙

SDK는 rLLM의 **관심사 분리** 원칙을 극단까지 밀어붙인 결과다:

- **에이전트 프레임워크**: 에이전트 로직과 도구 사용은 LangGraph 등 기존 프레임워크가 담당
- **rLLM SDK**: LLM 호출 추적, trajectory 수집, RL 학습 인프라만 담당

사용자는 에이전트 동작(what)과 보상 계산(how good)만 정의하면 된다. RL 학습 루프 전체는 rLLM이 처리한다.

---

## 관련 컴포넌트

| 컴포넌트 | 관계 |
|---|---|
| `AgentTrainer` | `agent_run_func` 전달 시 내부적으로 `AgentSdkTrainer`를 선택하여 SDK 학습 루프 실행 |
| `AgentExecutionEngine` | SDK 방식에서는 traced 클라이언트가 직접 추적하므로 사용하지 않음 |
| `BaseAgent` / `BaseEnv` | SDK 방식의 대안. 에이전트/환경을 처음부터 구현할 때 사용 |
| `DataProto` | SDK에서 수집된 trajectory 데이터를 verl/tinker 학습 루프에 전달하는 포맷 |
