# BaseEnv

> 출처: https://rllm-project.readthedocs.io/en/v0.2.0/core-concepts/agent_env/  
> 참고: https://medium.com/@kaige.yang0110/rllm-agent-and-env-167f02b4542a

---

## 개요

`BaseEnv`는 rLLM에서 모든 환경의 추상 기반 클래스다. **Gymnasium API 표준**을 따르며, 에이전트에게 태스크를 제공하고 에이전트의 행동을 평가하여 보상(reward)을 돌려주는 역할을 한다.

환경의 네 가지 핵심 책임:
1. **태스크 정의** - 에이전트가 풀어야 할 문제나 시나리오 제공
2. **관찰 생성** - 에이전트 의사결정을 위한 관찰값(observation) 생성
3. **행동 평가** - 에이전트 응답을 평가하고 보상 반환
4. **에피소드 관리** - 상호작용의 종료 시점 결정

---

## 추상 메서드 (반드시 구현해야 함)

### `reset() → (observation, info)`
새 에피소드 시작 시 환경을 초기화하고 초기 관찰값을 반환한다.

```python
def reset(self) -> tuple[Any, dict]:
    # 환경 초기화
    self.attempts = 0
    self.is_correct = False
    observation = self.task["question"]
    info = {"max_attempts": self.max_attempts}
    return observation, info
```

| 반환값 | 타입 | 설명 |
|---|---|---|
| `observation` | str / dict | 에이전트에게 제공할 초기 관찰값 (문제, 초기 상태 등) |
| `info` | dict | 추가 메타데이터 (시도 횟수, 설정값 등) |

---

### `step(action) → (observation, reward, terminated, truncated, info)`
에이전트의 행동을 실행하고 결과를 반환한다. **보상 함수(reward function)의 핵심 구현 위치**다.

```python
def step(self, action: Action) -> tuple[Any, float, bool, bool, dict]:
    self.attempts += 1
    reward = math_reward_fn(action.value, self.task["answer"])
    terminated = reward > 0.0 or self.attempts >= self.max_attempts
    observation = self._get_feedback(action, reward)
    info = {"attempts": self.attempts, "is_correct": reward > 0.0}
    return observation, reward, terminated, False, info
```

| 반환값 | 타입 | 설명 |
|---|---|---|
| `observation` | str / dict | 다음 스텝을 위한 관찰값 (자기수정 피드백, 도구 실행 결과 등) |
| `reward` | float | 이 행동에 대한 보상 |
| `terminated` | bool | 에피소드 정상 종료 여부 (목표 달성 또는 최대 시도 초과) |
| `truncated` | bool | 에피소드 강제 종료 여부 (시간 제한 등) |
| `info` | dict | 시도 횟수, 정답 여부 등 추가 정보 |

---

### `from_dict(env_args) → BaseEnv` (static)
딕셔너리 설정으로부터 환경 인스턴스를 생성하는 정적 팩토리 메서드다.

```python
@staticmethod
@abstractmethod
def from_dict(env_args: dict) -> "BaseEnv":
    ...
```

**`AgentExecutionEngine`이 환경을 초기화할 때 이 메서드를 사용한다:**

```python
# AgentExecutionEngine 내부
env = env_class.from_dict({**env_args, **task})
#                          ↑ 정적 설정   ↑ 태스크별 데이터
```

- `env_args`: 환경 전체에 공통된 설정 (예: `max_attempts=3`)
- `task`: 데이터셋에서 온 태스크별 데이터 (예: `{"question": "...", "answer": "..."}`)

두 딕셔너리를 병합하여 전달하므로, 구현 시 이 두 출처를 모두 고려해야 한다.

---

### `close()` (선택 구현)
환경 리소스를 정리하는 메서드. 기본 구현이 제공되며 필요 시 오버라이드한다.

---

## AgentExecutionEngine과의 실행 흐름

```
[환경 초기화]
env = env_class.from_dict({**env_args, **task})
↓
observation, info = env.reset()
agent.update_from_env(observation, reward=0.0, done=False, info=info)
↓
[스텝 루프]
  action = agent.update_from_model(LLM 응답)
  ↓
  observation, reward, terminated, truncated, info = env.step(action)
  ↓
  done = terminated or truncated
  agent.update_from_env(observation, reward, done, info)
  ↓
  [done이면 종료]
```

---

## 구현 예시

### MathEnv (수학 추론)

```python
class MathEnv(BaseEnv):
    def __init__(self, question: str, answer: str, max_attempts: int = 3):
        self.question = question
        self.answer = answer
        self.max_attempts = max_attempts
        self.attempts = 0

    @staticmethod
    def from_dict(env_args: dict) -> "MathEnv":
        return MathEnv(
            question=env_args["question"],
            answer=env_args["answer"],
            max_attempts=env_args.get("max_attempts", 3),
        )

    def reset(self):
        self.attempts = 0
        return self.question, {"max_attempts": self.max_attempts}

    def step(self, action):
        self.attempts += 1
        reward = math_reward_fn(action.value, self.answer)  # 정답이면 1.0, 오답이면 0.0
        terminated = reward > 0.0 or self.attempts >= self.max_attempts
        # 자기수정(self-correction)을 위한 피드백 관찰값
        feedback = f"Your answer is {'correct' if reward > 0 else 'incorrect'}. Try again." if not terminated else ""
        return feedback, reward, terminated, False, {"attempts": self.attempts}
```

**특징:**
- `math_reward_fn`으로 수식 정답 평가 (rLLM 내장 함수)
- `max_attempts`까지 자기수정 허용
- 정답 시 `reward=1.0`, 오답 시 `reward=0.0`

---

### ToolEnv (도구 호출)

Python 도구 실행 결과를 에이전트에게 피드백으로 돌려주는 환경.

```
에이전트가 도구 호출 코드를 생성
  → ToolEnv.step()이 실제로 Python 코드 실행
  → 실행 결과(stdout, 오류 등)를 observation으로 반환
  → 최종 결과를 reward function으로 평가
```

**특징:**
- tool spec과 reward function을 초기화 시 주입
- `ToolAgent`와 짝을 이루어 사용

---

## 보상 함수(Reward Function) 설계

보상 함수는 `step()` 내부에서 호출되며, 환경이 **유일하게 보상을 결정하는 주체**다.

| 태스크 유형 | 보상 방식 |
|---|---|
| 수학 추론 | `math_reward_fn`: 정답 여부 (0 또는 1) |
| 도구 사용 | 최종 실행 결과의 정확도 평가 |
| 멀티에이전트 Judge | Judge 에이전트가 보상 생성 |

보상 함수는 에이전트 코드와 완전히 분리되어 환경에 위치하므로, 같은 에이전트를 다른 보상 체계를 가진 환경에 재사용할 수 있다.

---

## BaseAgent와의 비교

| | `BaseAgent` | `BaseEnv` |
|---|---|---|
| **역할** | LLM 호출 준비 + 응답 파싱 | 태스크 제공 + 행동 평가 |
| **핵심 출력** | `chat_completions`, `Action` | `observation`, `reward` |
| **보상 결정** | 없음 (수동적 수신) | 있음 (능동적 계산) |
| **상태 관리** | 대화 히스토리, trajectory | 태스크 진행 상태 |

---

## 관련 컴포넌트

| 컴포넌트 | 관계 |
|---|---|
| `BaseAgent` | 환경의 관찰값을 받아 행동을 생성. `step()`의 결과를 소비 |
| `AgentExecutionEngine` | `from_dict()`로 환경을 초기화하고 `reset()`, `step()`을 호출 |
| `Action` | `step()`에 전달되는 에이전트 행동 객체 |
| `math_reward_fn` | rLLM 내장 수학 보상 함수 |
