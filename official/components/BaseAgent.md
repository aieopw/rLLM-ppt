# BaseAgent

> 출처: https://rllm-project.readthedocs.io/en/v0.2.0/core-concepts/agent_env/  
> 참고: https://medium.com/@kaige.yang0110/rllm-agent-and-env-167f02b4542a

---

## 개요

`BaseAgent`는 rLLM에서 모든 에이전트의 추상 기반 클래스다. 에이전트가 언어 모델과 환경 사이에서 어떻게 상호작용해야 하는지의 계약(contract)을 정의한다.

에이전트는 **환경의 관찰(observation)을 받아 → LLM에 전달할 메시지를 구성하고 → 모델의 응답을 행동(action)으로 변환하여 → 다시 환경에 전달**하는 역할을 한다.

---

## 추상 메서드 (반드시 구현해야 함)

### `reset()`
새 에피소드 시작 시 에이전트의 내부 상태를 초기화한다.

```python
def reset(self) -> None:
    self.messages = []
    self.trajectory = Trajectory()
```

---

### `update_from_env(observation, reward, done, info)`
환경으로부터 피드백을 받아 에이전트 상태를 업데이트한다.

| 파라미터 | 타입 | 설명 |
|---|---|---|
| `observation` | str / dict | 환경이 반환한 관찰값 (문제, 도구 실행 결과 등) |
| `reward` | float | 이 스텝의 보상 (초기 스텝은 0.0) |
| `done` | bool | 에피소드 종료 여부 |
| `info` | dict | 추가 메타데이터 |

에이전트는 이 메서드에서 observation을 LLM에 전달할 메시지 포맷으로 변환한다.

---

### `update_from_model(response) → Action`
LLM의 응답을 받아 에이전트 상태를 업데이트하고, 환경에 전달할 `Action`을 반환한다.

```python
action: Action = agent.update_from_model(response)
env.step(action)
```

모델 응답을 파싱하여 실제 행동값(예: 수식, 도구 호출 등)을 추출하는 것이 이 메서드의 핵심 책임이다.

---

## 프로퍼티 (Properties)

### `chat_completions`
LLM에 전달할 메시지 목록을 반환한다. OpenAI chat completion 포맷을 따른다.

```python
# AgentExecutionEngine 내부에서 이렇게 사용됨
messages = agent.chat_completions
response = await get_model_response(messages)
```

에이전트가 메시지 히스토리를 어떻게 구성할지(system prompt, user/assistant 턴 등)는 이 프로퍼티에서 결정된다.

---

### `trajectory`
현재 에피소드의 전체 상호작용 이력(trajectory)을 반환한다. RL 학습의 기반 데이터가 된다.

---

### `get_current_state()`
trajectory의 가장 최근 스텝을 반환한다. trajectory가 비어있으면 `None` 반환.

```python
cur_step = agent.get_current_state()
```

---

## AgentExecutionEngine과의 실행 흐름

`BaseAgent`는 단독으로 실행되지 않고, `AgentExecutionEngine`에 의해 오케스트레이션된다.

```
[에피소드 시작]
agent.reset()
↓
agent.update_from_env(observation=초기관찰, reward=0.0, done=False, info=info)
↓
[스텝 루프]
  messages = agent.chat_completions
  ↓
  response = LLM 추론(messages)
  ↓
  action = agent.update_from_model(response)
  ↓
  next_obs, reward, done, info = env.step(action)
  ↓
  agent.update_from_env(observation=next_obs, reward=reward, done=done, info=info)
  ↓
  cur_step = agent.get_current_state()
  ↓
  [done이면 종료, 아니면 루프 반복]
↓
[에피소드 종료: trajectory 수집 완료]
```

**종료 조건** (셋 중 하나):
- 환경이 `done=True` 반환
- 응답 토큰이 `max_response_length` 초과
- 스텝 수가 `max_steps` 초과

---

## 커스텀 에이전트 구현 예시: MathAgent

수학 추론 태스크를 위한 에이전트 구현:

```python
class MathAgent(BaseAgent):
    def __init__(self):
        self.instruction = "Let's think step by step, and put your final answer within \\boxed{}."
        self.messages = []
        self._trajectory = Trajectory()

    def reset(self):
        self.messages = []
        self._trajectory = Trajectory()

    def update_from_env(self, observation, reward, done, info):
        # 문제를 system + user 메시지로 구성
        if not self.messages:
            self.messages.append({"role": "system", "content": self.instruction})
        self.messages.append({"role": "user", "content": observation})

    def update_from_model(self, response) -> Action:
        # 모델 응답을 메시지 히스토리에 추가
        self.messages.append({"role": "assistant", "content": response.text})
        # 응답에서 실제 행동값 추출
        return Action(value=response.text)

    @property
    def chat_completions(self):
        return self.messages

    @property
    def trajectory(self):
        return self._trajectory
```

**MathAgent의 특징:**
- 단일 턴: 문제 1개 → 답변 1개
- `\boxed{}`로 최종 답 마킹
- thinking 토큰 추출 지원 (설정 시)
- 자기수정(self-correction) 다중 시도 지원

---

## 설계 원칙

### 에이전트의 두 가지 책임
1. **메시지 구성**: `chat_completions`를 통해 LLM에 전달할 컨텍스트를 어떻게 구성할 것인가
2. **응답 파싱**: `update_from_model()`에서 LLM 출력을 환경이 실행할 수 있는 `Action`으로 변환

### 에이전트가 직접 LLM을 호출하지 않는다
에이전트는 메시지 포맷만 준비하고, 실제 LLM 호출은 `AgentExecutionEngine`이 담당한다. 이를 통해 비동기·병렬 추론, 토큰 버짓 관리 등을 프레임워크 수준에서 처리할 수 있다.

---

## 관련 컴포넌트

| 컴포넌트 | 관계 |
|---|---|
| `BaseEnv` | 에이전트가 상호작용하는 환경. `step()`, `reset()` 인터페이스 제공 |
| `AgentExecutionEngine` | 에이전트를 실행하고 trajectory를 수집하는 오케스트레이터 |
| `Trajectory` | 에피소드의 전체 스텝 기록. RL 학습 데이터로 변환됨 |
| `Action` | `update_from_model()`이 반환하는 행동 객체 |
