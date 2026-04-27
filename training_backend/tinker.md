# tinker (학습 백엔드)

> 출처: https://rllm-project.readthedocs.io/en/latest/examples/tinker_rl/  
> GitHub: https://github.com/thinking-machines-lab/tinker-cookbook  
> 논문: OpenTinker (arXiv:2601.07376)  
> ⚠️ **현재 상태**: deprecated (`backend="tinker"` 옵션은 더 이상 권장되지 않음)

---

## 개요

tinker는 Thinking Machines Lab이 개발한 **경량 LLM 학습 API**로, rLLM의 기본 포함 백엔드였다. 단일 머신/CPU 환경에서 빠른 RL 실험을 위해 설계되었다.

설계 목표: **인프라 복잡도 90% 제거, 알고리즘 제어 90% 보존**

현재 rLLM에서 `backend="tinker"`는 deprecated 처리되었다. 신규 프로젝트에서는 verl 백엔드 사용을 권장한다.

```python
trainer = AgentTrainer(
    agent_class=MyAgent,
    env_class=MyEnv,
    config={...},
    backend="tinker",   # deprecated
)
```

---

## 설계 철학

tinker는 RL 연구자의 두 가지 상충하는 요구를 동시에 충족하려 했다:

- **빠른 피드백**: 아이디어 → 실험 결과까지의 사이클을 최소화
- **높은 제어권**: 알고리즘 로직을 세밀하게 조정 가능

기존 프레임워크들은 이 두 가지를 양립 불가능한 것으로 간주했다. tinker는 인프라 계층과 알고리즘 계층을 명확히 분리함으로써 이를 해결하려 했다.

```
┌─────────────────────────────────────┐
│         rLLM (사용자 코드)             │
│  에이전트 로직, 환경, 보상 함수 정의        │
└──────────────┬──────────────────────┘
               │
┌──────────────▼──────────────────────┐
│         tinker (백엔드)               │
│  모델 서빙, 롤아웃 생성                  │
│  그래디언트 계산, 체크포인팅               │
└─────────────────────────────────────┘
```

---

## 아키텍처

### 비동기(async-first) 설계

tinker는 에이전트 학습과 워크플로우 학습을 모두 지원하는 비동기 기반 아키텍처다. 롤아웃 생성과 그래디언트 계산이 별도 스트림으로 처리된다.

### 저수준 프리미티브

tinker API는 다음 핵심 연산으로 거의 모든 학습 방법을 표현할 수 있도록 설계되었다:

| 프리미티브 | 역할 |
|---|---|
| `forward_backward` | 그래디언트 계산 |
| `optim_step` | 옵티마이저 스텝 |
| `save_state` | 전체 상태 체크포인팅 |
| `sample` | 평가/추론용 샘플링 |

### rLLM과의 역할 분담

| 컴포넌트 | 담당 |
|---|---|
| **rLLM** | 데이터셋, 워크플로우 정의, 어드밴티지 계산, 트레이너 오케스트레이션 |
| **tinker** | 모델 서빙, 롤아웃 생성, 그래디언트 계산, 체크포인팅 |

---

## 지원 RL 알고리즘

**강화학습**

| 알고리즘 | 용도 |
|---|---|
| **GRPO** | 주요 어드밴티지 추정자. 에이전트(solver) 역할에 적합 |
| **REINFORCE** | 보조 어드밴티지 추정자. 판단자(judge) 역할에 적합 |
| **RLOO** | Reparameterized Leave-One-Out |

**지도 학습 / 기타**

| 방법 | 설명 |
|---|---|
| **SFT** | Supervised Fine-Tuning |
| **DPO** | Direct Preference Optimization |
| **Distillation** | 지식 증류 |

**다중 역할 에이전트 지원**

`traj_group_adv_estimator_map`으로 역할별 다른 알고리즘 적용:

```python
config = {
    "traj_group_adv_estimator_map": {
        "solver": "grpo",
        "judge": "reinforce",
    }
}
```

---

## 하드웨어 요구사항

- **Python**: >= 3.11 (필수)
- **배포 대상**: 단일 머신 / CPU

tinker는 세 가지 배포 모드를 지원했다:

| 모드 | 설명 |
|---|---|
| **로컬 CPU** | 프로토타이핑, 낮은 사양 머신 |
| **단일 GPU** | 개발 머신의 GPU 1개 |
| **Thinking Machines 관리 인프라** | 로컬에서 코드 작성, 클라우드 GPU에서 실행 |

---

## verl과의 비교

| 항목 | tinker | verl |
|---|---|---|
| **현재 상태** | deprecated | 활성 개발 |
| **배포 규모** | 단일 머신/CPU | 분산 멀티-GPU |
| **설정 복잡도** | 낮음 | 중간~높음 |
| **확장성** | 단일 머신 한계 | 671B 모델까지 |
| **피드백 속도** | 빠름 | 상대적으로 느림 |
| **기본 설치** | rLLM 기본 포함 (deprecated) | `rllm[verl]` 별도 설치 |
| **Python 요구사항** | >= 3.11 | >= 3.9 |

---

## 설치

```bash
# tinker 백엔드 포함 설치 (deprecated)
uv pip install "rllm[tinker] @ git+https://github.com/rllm-org/rllm.git"

# 현재 권장: verl 백엔드 사용
uv pip install "rllm[verl] @ git+https://github.com/rllm-org/rllm.git"
```

---

## 채택 사례 (deprecated 이전)

tinker는 다음 연구 그룹에서 사용된 바 있다:

- **Princeton Goedel Team**: 수학 정리 증명 에이전트 학습
- **Stanford Rotskoff Chemistry Group**: 화학 추론 파인튜닝
- **Berkeley SkyRL Group**: 멀티에이전트 비동기 오프-정책 RL
