# Section 7. 실습 가이드 — 오늘 바로 시작하는 법

> 소요 시간: 5분  
> 목표: 발표 후 직접 실험을 시작할 수 있도록 구체적인 경로 안내

---

## 7-1. 설치

```bash
# GPU 학습용 (verl 백엔드 포함) — 권장
uv pip install "rllm[verl] @ git+https://github.com/rllm-org/rllm.git"

# 또는 pip
pip install "rllm[verl] @ git+https://github.com/rllm-org/rllm.git"
```

**요구사항**:
- Python >= 3.11
- CUDA 12.1+ (GPU 학습 시)

---

## 7-2. 내장 벤치마크로 바로 시작

코드 한 줄 없이 CLI로 바로 시작할 수 있다.

```bash
# 1. 모델 설정
rllm model setup

# 2. 사전 평가 (학습 전 성능 확인)
rllm eval gsm8k

# 3. RL 학습 시작
rllm train gsm8k

# 4. 학습 후 평가
rllm eval gsm8k
```

50개 이상의 내장 벤치마크 중 일부:

| 벤치마크 | 태스크 유형 |
|---|---|
| `gsm8k` | 초등 수학 추론 |
| `math` | 고등 수학 추론 |
| `aime` | 경시대회 수학 |
| `humaneval` | 코드 생성 |

---

## 7-3. 경로 A: 커스텀 태스크 — BaseAgent/BaseEnv 방식

RL 연구자에게 권장하는 경로. 에이전트와 환경을 완전히 제어할 수 있다.

### 단계 1: 환경 구현

```python
from rllm import BaseEnv
from rllm.data import Action

class MyEnv(BaseEnv):
    
    @staticmethod
    def from_dict(env_args: dict) -> "MyEnv":
        return MyEnv(
            question=env_args["question"],
            answer=env_args["answer"],
        )
    
    def reset(self):
        self.attempts = 0
        return self.question, {}
    
    def step(self, action: Action):
        self.attempts += 1
        # ← 보상 함수를 여기에 구현
        reward = 1.0 if self.answer in action.value else 0.0
        done = reward > 0 or self.attempts >= 3
        return "", reward, done, False, {}
```

### 단계 2: 에이전트 구현

```python
from rllm import BaseAgent
from rllm.data import Action

class MyAgent(BaseAgent):
    
    def reset(self):
        self.messages = []
    
    def update_from_env(self, observation, reward, done, info):
        if not self.messages:
            self.messages.append({
                "role": "system",
                "content": "Answer the question concisely."
            })
        self.messages.append({"role": "user", "content": observation})
    
    def update_from_model(self, response) -> Action:
        self.messages.append({"role": "assistant", "content": response.text})
        return Action(value=response.text)
    
    @property
    def chat_completions(self):
        return self.messages
```

### 단계 3: 학습 시작

```python
from datasets import load_dataset
from rllm import AgentTrainer

# 데이터셋 준비
dataset = load_dataset("gsm8k", "main")
train_ds = [{"question": d["question"], "answer": d["answer"]} 
            for d in dataset["train"]]
val_ds = [{"question": d["question"], "answer": d["answer"]} 
          for d in dataset["test"]]

# 학습 설정 및 시작
trainer = AgentTrainer(
    agent_class=MyAgent,
    env_class=MyEnv,
    train_dataset=train_ds,
    val_dataset=val_ds,
    config={
        "model.path": "Qwen/Qwen2.5-7B-Instruct",
        "data.train_batch_size": 64,
        "actor_rollout_ref.rollout.n": 4,
        "algorithm.adv_estimator": "grpo",
        "rllm.agent.max_steps": 3,
        "trainer.total_epochs": 3,
    },
    backend="verl",
)
trainer.train()
```

---

## 7-4. 경로 B: 기존 에이전트 코드 활용 — SDK 방식

LangGraph, SmolAgent 등 이미 에이전트 코드가 있다면 이 경로가 빠르다.

```python
from rllm import AgentTrainer
from rllm.sdk import get_chat_client_async

# 기존 에이전트 코드 (변경 없음)
async def my_existing_agent(client, question):
    response = await client.chat.completions.create(
        model="your-model",
        messages=[{"role": "user", "content": question}],
    )
    return response.choices[0].message.content

# rLLM 연동: agent_run_func 작성
async def agent_run_func(question: str, answer: str, **kwargs) -> float:
    client = get_chat_client_async(base_url="http://localhost:8000/v1", api_key="EMPTY")
    result = await my_existing_agent(client, question)
    return 1.0 if answer in result else 0.0

# 학습 시작
trainer = AgentTrainer(
    agent_run_func=agent_run_func,
    train_dataset=train_ds,
    val_dataset=val_ds,
    config={...},
    backend="verl",
)
trainer.train()
```

---

## 7-5. 참고 예제 (난이도 순)

| 난이도 | 예제 | 설명 | 시작점 |
|---|---|---|---|
| ⭐ 입문 | GSM8K | 수학 추론 에이전트 RL | `rllm train gsm8k` |
| ⭐ 입문 | Tinker RL | 경량 단일 머신 실험 | 공식 문서 Tinker RL 예제 |
| ⭐⭐ 중급 | LangGraph RAG | SDK 방식으로 기존 RAG 에이전트 RL 학습 | 공식 문서 SDK 예제 |
| ⭐⭐⭐ 고급 | Solver-Judge | 멀티에이전트 동시 최적화 | 공식 문서 Solver-Judge 예제 |
| ⭐⭐⭐ 고급 | Geo3K | VLM 기반 시각-언어 에이전트 | 공식 문서 VLM 예제 |

---

## 7-6. 디버깅 팁

### 로컬에서 먼저 테스트

```python
# AgentExecutionEngine을 직접 사용하여 단일 trajectory 확인
import asyncio
from rllm.env import AgentExecutionEngine

engine = AgentExecutionEngine(
    engine_name="openai",  # 외부 API로 빠른 테스트
    agent_class=MyAgent,
    env_class=MyEnv,
    max_steps=3,
)

tasks = [{"question": "1+1=?", "answer": "2"}]
trajectories = asyncio.run(engine.execute_tasks(tasks))
print(trajectories[0])  # trajectory 내용 확인
```

### 주요 설정 체크리스트

```yaml
# 자주 조정하는 설정들
data:
  train_batch_size: 64        # GPU 메모리에 따라 조정
  max_response_length: 8192   # 응답이 잘린다면 늘릴 것

actor_rollout_ref:
  rollout:
    n: 4                      # GRPO 그룹 크기 (보통 4~8)

rllm:
  agent:
    max_steps: 5              # 멀티-턴 에피소드 최대 스텝
    overlong_filter: false    # 실패 trajectory 필터링 (선택)
  rejection_sample:
    enable: false             # 데이터 효율 향상 (선택)
```

---

## 7-7. 참고 링크

- 공식 문서: https://rllm-project.readthedocs.io/en/latest/
- GitHub: https://github.com/rllm-org/rllm
- 커뮤니티 예제: GitHub Issues + Discussions

---

> **핵심 요약**
> - 빠른 시작: `rllm train gsm8k` 로 코드 없이 즉시 실험
> - 커스텀 태스크: BaseEnv(보상 함수) → BaseAgent → AgentTrainer 순서
> - 기존 에이전트: LLM 클라이언트 한 줄 교체 → `agent_run_func` 작성
> - 먼저 소규모(`engine_name="openai"`, 단일 GPU)로 디버깅 후 분산 학습으로 확장

---

**다음 섹션**: [Section 8. 마무리](../08_closing/README.md)
