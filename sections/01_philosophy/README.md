# Section 1. rLLM 철학과 설계 원칙

> 소요 시간: 10분  
> 목표: 프레임워크 전체를 관통하는 핵심 아이디어 이해

---

## 1-1. 관심사 분리 (Separation of Concerns)

rLLM의 모든 설계 결정은 하나의 원칙에서 출발한다.

```
┌─────────────────────────────────────────────────────┐
│                   사용자 영역                         │
│                                                      │
│   "무엇을 학습시킬 것인가?"                            │
│                                                      │
│   ├── 에이전트 로직 (BaseAgent)                       │
│   │     어떤 메시지를 LLM에 보낼지                    │
│   │     LLM 응답을 어떤 행동으로 해석할지              │
│   │                                                  │
│   └── 환경 & 보상 함수 (BaseEnv)                     │
│         어떤 태스크를 풀어야 하는지                   │
│         얼마나 잘 풀었는지 (보상)                     │
│                                                      │
└──────────────────────────┬──────────────────────────┘
                           │
┌──────────────────────────▼──────────────────────────┐
│                   rLLM 영역                           │
│                                                      │
│   "어떻게 학습시킬 것인가?"                            │
│                                                      │
│   ├── Trajectory 수집 (AgentExecutionEngine)         │
│   ├── 비동기 병렬화 (수백 개 에피소드 동시 실행)       │
│   ├── 분산 학습 인프라 (verl 백엔드)                  │
│   └── RL 최적화 루프 (AgentTrainer)                  │
│                                                      │
└─────────────────────────────────────────────────────┘
```

**결론**: 사용자는 도메인 지식(무엇)에만 집중하고, 시스템 엔지니어링(어떻게)은 rLLM이 담당한다.

---

## 1-2. 강화학습 연구자 관점에서의 rLLM

RL을 알고 있다면 rLLM은 놀랍도록 익숙하다. 기존 RL 개념이 rLLM에서 어떻게 매핑되는지 보자.

### RL 개념 → rLLM 컴포넌트 매핑

| 기존 RL 개념 | rLLM 컴포넌트 | 설명 |
|---|---|---|
| **환경 (Environment)** | `BaseEnv` | `env.step()` → `BaseEnv.step()` — 완전히 동일한 Gymnasium 인터페이스 |
| **정책 (Policy)** | `BaseAgent` | LLM이 정책 함수 역할. 관찰(observation) → 행동(action) |
| **에피소드 (Episode)** | Trajectory | 한 번의 에이전트-환경 상호작용 기록 |
| **학습 루프** | `AgentTrainer` | trajectory 수집 → 어드밴티지 계산 → 정책 업데이트 반복 |
| **행동 공간 (Action Space)** | 자연어 텍스트 | LLM이 생성하는 텍스트가 곧 행동 |
| **관찰 공간 (Observation)** | 텍스트 / 도구 실행 결과 | 문제 설명, 코드 실행 결과, 검색 결과 등 |

### 핵심 차이: 행동 공간이 자연어

전통적인 RL에서 행동 공간은 이산적(discrete)이거나 연속적(continuous)이었다. rLLM에서는 행동 공간이 **자연어 텍스트**다.

```
전통 RL:    정책(상태) → 숫자 [0, 1, 2, ...]
rLLM RL:    정책(상태) → 텍스트 "Step 1: 먼저 \\boxed{42}를 계산합니다..."
```

정책(policy) 함수가 곧 LLM이다. LLM을 RL로 학습한다는 것은 이 정책을 개선하는 것이다.

---

## 1-3. 전체 파이프라인 한 눈에 보기

### 학습 사이클

```
┌──────────┐    관찰(observation)    ┌──────────┐
│          │ ──────────────────────► │          │
│ BaseEnv  │                         │ BaseAgent│
│  (환경)  │ ◄────────────────────── │  (정책)  │
│          │    행동(action)          │          │
└────┬─────┘                         └────┬─────┘
     │                                    │
     │ step(action)                       │ chat_completions
     │ → reward                          │ → update_from_model()
     │                                    │
     └───────────── Trajectory ──────────►│
                  (에피소드 기록)          │
                       │                  │
                       ▼                  │
              AgentExecutionEngine        │
              (수백 개 병렬 실행)          │
                       │                  │
                       ▼                  │
               AgentTrainer               │
              ┌────────────────┐          │
              │ 1. 어드밴티지  │          │
              │    계산        │          │
              │ 2. PPO/GRPO   │          │
              │    업데이트    │          │
              │ 3. 모델 파라미 │          │
              │    터 갱신     │          │
              └───────┬────────┘          │
                      │                   │
                      └── 개선된 정책 ───►│
                                (다음 에피소드)
```

### 사용자가 작성하는 코드 최소화

```python
# 사용자가 정의하는 것 (전부)
class MathAgent(BaseAgent):       # 정책 정의
    def update_from_env(self, obs, reward, done, info):
        self.messages.append({"role": "user", "content": obs})
    
    def update_from_model(self, response) -> Action:
        return Action(value=response.text)

class MathEnv(BaseEnv):           # 환경 & 보상 함수 정의
    def step(self, action):
        reward = math_reward_fn(action.value, self.answer)
        return "", reward, True, False, {}

# rLLM이 처리하는 것 (전부 자동)
trainer = AgentTrainer(
    agent_class=MathAgent,
    env_class=MathEnv,
    train_dataset=dataset,
    config={"algorithm.adv_estimator": "grpo"},
    backend="verl",
)
trainer.train()  # trajectory 수집 → 병렬화 → 분산 학습 → RL 업데이트
```

---

## 1-4. rLLM이 지향하는 것

### 프레임워크 무관 (Framework Agnostic)

에이전트를 직접 구현하지 않아도 된다. 이미 LangGraph, SmolAgent 등으로 만든 에이전트가 있다면, rLLM SDK를 통해 그대로 RL 학습에 연결할 수 있다.

```
LangGraph 에이전트  ┐
SmolAgent 에이전트  ├─► rLLM SDK ─► RL 학습 파이프라인
OpenAI Agents SDK  ┘
```

### CLI 우선 워크플로우

50개 이상의 내장 벤치마크를 제공하여 코드 없이도 바로 시작 가능:

```bash
rllm model setup      # 모델 설정
rllm eval gsm8k       # 평가
rllm train gsm8k      # 학습
```

---

> **핵심 요약**
> 1. rLLM은 "무엇(에이전트/환경)"과 "어떻게(RL 인프라)"를 명확히 분리한다
> 2. RL 연구자에게 익숙한 Gym 인터페이스를 그대로 사용한다
> 3. LLM을 정책(policy)으로, 텍스트를 행동 공간으로 다루는 RL 프레임워크다

---

**다음 섹션**: [Section 2. 핵심 컴포넌트 Deep Dive](../02_components/README.md)
