# Section 8. 마무리

> 소요 시간: 5분  
> 목표: 핵심 내용 정리, 질의응답

---

## 8-1. rLLM 3줄 요약

발표 전체를 세 문장으로 압축하면:

> **1. 관심사 분리**: 에이전트와 환경(보상 함수)만 정의하면, rLLM이 trajectory 수집·병렬화·RL 최적화 인프라를 모두 처리한다.
>
> **2. 프레임워크 무관**: LangGraph, SmolAgent, OpenAI Agents SDK 등 어떤 에이전트 코드도 LLM 클라이언트 한 줄 교체만으로 RL 학습에 연결할 수 있다.
>
> **3. 확장 가능**: 단일 GPU 소규모 실험부터 671B 파라미터 모델 분산 학습까지 동일한 코드로 동작한다.

---

## 8-2. 컴포넌트 전체 지도

```
사용자가 정의하는 것
├── BaseAgent  (정책: 메시지 구성 + 응답 파싱)
└── BaseEnv    (환경: 태스크 제공 + 보상 반환)
          │
          ▼ (또는 SDK 방식: agent_run_func + traced 클라이언트)
          │
rLLM이 처리하는 것
├── AgentExecutionEngine
│     비동기 병렬 trajectory 수집 (수백 개 동시)
│
└── AgentTrainer
      RL 학습 루프 (8단계 자동 실행)
      ├── 배치 준비 + rollout 생성
      ├── 어드밴티지 계산 (GRPO / PPO / RLOO)
      └── 모델 업데이트
              │
              ▼
      학습 백엔드
      └── verl (권장)
            ├── FSDP  (~70B, 소규모)
            └── Megatron-LM (70B+, 대규모)
```

---

## 8-3. 오늘 배운 것 체크리스트

- [ ] rLLM의 관심사 분리 원칙을 설명할 수 있다
- [ ] `BaseAgent`의 세 메서드 (`reset`, `update_from_env`, `update_from_model`)를 구현할 수 있다
- [ ] `BaseEnv.step()`에서 보상 함수를 설계할 수 있다
- [ ] `AgentExecutionEngine`이 비동기 병렬화를 어떻게 처리하는지 설명할 수 있다
- [ ] SDK 방식으로 기존 에이전트를 RL 학습에 연결하는 한 줄 수정을 알고 있다
- [ ] verl의 3D-HybridEngine이 생성↔학습 전환 비용을 줄이는 원리를 설명할 수 있다
- [ ] rLLM vs TRL의 차이점과 각각이 적합한 상황을 구별할 수 있다

---

## 8-4. 다음 단계 제안

### 단기 (이번 주)
1. `rllm train gsm8k` 로 내장 벤치마크 실행
2. `MathAgent` + `MathEnv` 코드 직접 작성해보기
3. 자신의 연구 태스크에 맞는 보상 함수 설계 스케치

### 중기 (이번 달)
1. 기존에 갖고 있는 에이전트 코드를 rLLM SDK로 연결
2. GRPO vs RLOO 알고리즘 비교 실험
3. Rejection Sampling 효과 측정

### 장기
1. 멀티에이전트 Solver-Judge 워크플로우 실험
2. 자체 벤치마크 환경 구축 및 rLLM 커뮤니티 기여

---

## 8-5. Q&A에서 자주 나오는 질문

**Q. rLLM 없이 직접 구현하는 것과 비교하면 얼마나 코드가 줄어드나요?**  
A. trajectory 수집 + 병렬화 + 분산 학습 인프라를 직접 구현하면 수천 줄이 필요하다. rLLM을 쓰면 사용자 코드는 보통 50~100줄 수준이다.

**Q. OpenAI API (외부 모델)로도 RL 학습이 가능한가요?**  
A. `engine_name="openai"` 로 평가와 trajectory 수집은 가능하다. 하지만 외부 API 모델의 파라미터를 직접 업데이트할 수는 없으므로, 실제 RL 학습(gradient 업데이트)은 자신이 소유한 모델(로컬 vLLM 서버)이 필요하다.

**Q. GRPO와 PPO 중 무엇을 먼저 써봐야 하나요?**  
A. 대부분의 에이전트 RL 실험에서는 **GRPO를 먼저 권장**한다. Critic 네트워크가 필요 없어 GPU 메모리를 절약할 수 있고, 구현도 단순하다. PPO는 Critic을 통해 더 안정적인 학습이 필요할 때 시도한다.

**Q. tinker가 deprecated됐는데, CPU만 있으면 실험이 불가능한가요?**  
A. `engine_name="openai"`로 외부 API를 사용하면 trajectory 수집과 평가는 CPU로도 가능하다. 다만 모델 파라미터 업데이트(학습)는 GPU가 필요하다. GPU가 없다면 클라우드 GPU를 활용하거나, HuggingFace의 TRL을 CPU 환경에서 사용하는 것도 방법이다.

---

> 발표를 들어주셔서 감사합니다.  
> GitHub: https://github.com/rllm-org/rllm  
> 공식 문서: https://rllm-project.readthedocs.io/en/latest/
