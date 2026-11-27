## 1. 배경 — 왜 필요한가

현재 시스템은 후보 인스턴스마다 처리량을 숫자로 내놓고, 그 값이
**SLO 판정(`min_throughput_rps` 만족 여부)과 추천 순위 점수**에 그대로 들어간다.

그런데 그 값의 정체는 `predict_eager_runtime.py:430` 한 줄이다.

```python
predicted_throughput_rps = batch_size / (predicted_median_ms / 1000.0)
```

바로 위 주석이 스스로 한계를 적고 있다.

> `TODO(throughput)`: naive single-stream estimate — ignores request queuing/batch-formation
> wait time, multiple concurrent streams, and steady-state GPU utilization effects
> (e.g. thermal/clock throttling under sustained load), so it's an **upper bound**,
> not a measured number.

**추천 결과를 좌우하는 지표인데 실측 근거가 하나도 없다.** 이 파트는 그 근거를 만든다.

### 왜 처리량이 필요한가 (VRAM만으로 안 되는 이유)

xMem의 VRAM 예측은 **"이 모델이 이 GPU에 올라가긴 하나"** 를 거르는 feasibility 필터다.
같은 모델이 T4(16GB)에도 A10G(24GB)에도 올라가면, VRAM만으로는 **둘 중 뭐가 나은지 구분이 안 된다.**
그 둘을 가르는 객관적 지표가 처리량이고, 거기서 비용 비교(`처리량 ÷ 시간요금`)와
필요 대수 산정이 나온다.

---

## 2. 처리량의 정의 — 하나가 아니다

어떻게 재느냐에 따라 값이 **2배까지** 달라진다. 셋을 구분한다.

| | 뜻 | 재는 법 | 쓰임 |
|---|---|---|---|
| **A. 단일 요청** | 요청 하나를 끝까지 처리했을 때의 환산 처리량 | iteration **마다** `synchronize()` → `batch ÷ median_e2e` | **예측기와 같은 정의.** 유도식 검증용 |
| **B. 버스트** | 클럭이 부스트된 상태에서 연속 처리 | 지속 측정의 **첫 5초 윈도우** | A→C 격차를 분해하는 중간점 |
| **C. 지속** | 부하가 계속 걸린 상태의 안정 처리량 | **60초** 돌린 뒤 정상상태 구간 | **"실제 처리량".** 제품이 써야 할 값 |

### 제품이 내놔야 하는 것은 C 하나

사용자의 실제 질문은 "이 인스턴스를 띄워두면 초당 몇 건인가"이고, 나머지가 전부 여기서 파생된다.

```
필요 대수 = ceil(요구 rps ÷ C)
월 비용   = 대수 × 시간요금 × 730
순위 지표 = C ÷ 시간요금
SLO 판정  = C ≥ min_throughput_rps
```

### 그런데 스칼라가 아니라 배치별 곡선이어야 한다

제품이 답해야 할 질문이 둘이다.

1. **"내가 고른 설정이면 얼마?"** → 사용자 배치에서의 C
2. **"이 인스턴스에서 SLO 지키며 낼 수 있는 최대는?"** → `p90 ≤ SLO` 를 만족하는 배치 중 최대 C

②가 인스턴스 선택을 실제로 결정한다. 배치를 키우면 처리량은 오르지만 지연시간도 같이 올라
어느 지점부터 SLO를 깬다. **둘 다 배치별 C 곡선 하나에서 나온다.**

### A·B를 함께 재는 이유

C만 재면 값은 얻지만 **측정하지 않은 조합으로 일반화할 근거가 없다.**

- **A** — 예측기와 정의가 같은 **유일한** 값. "예측이 틀린 건지, 정의가 다른 건지"를 가르는 유일한 수단.
- **B** — A→C 격차를 **두 원인으로 분해**한다. A→B는 파이프라이닝(스케줄링), B→C는 스로틀링(발열·전력).
  두 원인이 서로 다른 축에 의존하므로(전자는 모델 구조, 후자는 GPU) 분해해야 확장이 가능하다.
  `C/A` 하나로 뭉치면 블랙박스 계수가 되어 안 본 조합에 적용할 명분이 없다.

### 주의 — C가 A보다 클지 작을지 미리 알 수 없다

```
A → B : 올라간다 (동기화 제거, 호스트 오버헤드 숨김)
B → C : 내려간다 (클럭 하락)
```

두 방향이 반대다. 그리고 배치에 따라 뒤집힐 가능성이 높다.

- **작은 배치** — GPU가 놀아 호스트 오버헤드 비중이 큼 → 이득 큼, 발열 적음 → **C > A** (예측이 과소추정)
- **큰 배치** — GPU가 꽉 차 숨길 오버헤드 없음 → 이득 ≈1, 발열 최대 → **C < A** (예측이 과대추정)

따라서 **"현재 처리량이 낙관적이다"라고 단정할 수 없고**, 어디서 뒤집히는지를 아는 것이
이 측정의 실질적 결과다. 그리고 이 때문에 **보정 계수는 스칼라가 아니라 배치 의존**이어야 한다.

---

## 3. 측정 설계

### 3.1 지속 측정은 시간 기반 (60초)

**초안에서 가장 크게 고친 부분이다.** 처음엔 "100회 반복"으로 잡았는데,
ResNet-18 배치 8이면 **1초도 안 된다.** 1초 측정은 GPU가 부스트 클럭에 올라간
가장 좋은 순간만 보고 끝난다. T4는 70W 수동냉각이라 수십 초 부하에서 클럭이 떨어지고,
A10G/L40S도 정도만 다를 뿐 같다.

**"실제 처리량"을 묻는 작업에서 1초 측정은 답이 아니라 또 다른 상한이다.**

60초를 돌리고 5초 윈도우로 잘라 시계열로 기록한다. 한 번 측정으로 셋이 나온다.

```
첫 윈도우          = B (버스트)
후반 윈도우 median = C (지속)
C ÷ B              = 스로틀링 계수  ← 이 값 자체가 산출물
```

클럭은 **고정하지 않는다** — 클럭이 떨어지는 것 자체가 측정 대상이다.

### 3.2 구간 4분할

```
[CPU→GPU 전송] [GPU 연산] [GPU→CPU 회수] [동기화]
```

전체 시간만 재면 "몇 % 틀렸다"까지만 알고 **어디가 틀렸는지**를 모른다.
예측기의 breakdown도 같은 구간(`h2d_ms / kernel_sum_ms / d2h_ms / sync_ms /
exposed_schedule_ms`)으로 나오므로, 같은 경계로 재면 항목별 대조가 된다.

### 3.3 측정 격자

예측기의 검증 격자와 **정확히 일치**시킨다.

| 축 | 값 | 근거 |
|---|---|---|
| batch | 1, 8, 16, 32, 64, 128 | `predict_eager_runtime.SUPPORTED_BATCH_SIZES` |
| seq_len | 128 | 벗어나면 예측기가 warning |
| resolution | 224 | 동일 |
| audio_samples | 32000 (16kHz × 2초) | 동일 |
| dtype | fp16 | 예측기가 fp16만 지원 |
| mode | prefill | 예측기가 prefill만 지원 |

### 3.4 단위

**1 request = 1 sample** (이미지 1장, 시퀀스 1개). 제품 SLO가 `min_throughput_rps`이므로
`req/s`로 통일한다. 기존 스크립트의 `images/sec`·`samples/sec`와 값은 같고 이름만 맞춘다.

---

## 4. 무엇을 얼마나 재는가

### 4.1 모델 선정 기준 — 이름이 아니라 커널 구성

두 계수가 각각 무엇에 의존하는지로 고른다.

| 계수 | 결정 변수 | 무엇이 커버하나 |
|---|---|---|
| `pipelining_gain` (A→B) | **호스트 오버헤드 비중** = 커널이 잘게 많이 쪼개졌나 | **모델 구조.** 배치로는 안 쓸린다 |
| `throttle_ratio` (B→C) | **GPU 점유율(전력)** | **배치 스윕이 이미 커버한다** |

즉 **모델은 "그래프 구조가 극단적으로 다른 2개"면 충분하다.** 유사한 모델을 다섯 개 가져와도
같은 점을 다섯 번 찍는 것이다.

| 모델 | 타입 | 커널 구성 | 호스트 오버헤드 | 역할 |
|---|---|---|---|---|
| `microsoft/resnet-18` | `vision_cls` | conv2d 20여 개 + BN + ReLU, 작고 많음 | **높음** | 보정 |
| `facebook/opt-125m` | `decoder_llm` | 12층 대형 GEMM + SDPA, 크고 적음 | **낮음** | 보정 |
| `google-t5/t5-small` | `text_encdec` | enc+dec, cross-attention | 중간 | 제품 타입 커버 |
| `microsoft/resnet-50` | `vision_cls` | — | — | **holdout** |
| `facebook/opt-350m` | `decoder_llm` | — | — | **holdout** |

- **BERT를 안 쓰는 이유**: `text_encoder` 타입인데 `runtime_adapter._SUPPORTED_CLOUDGPUFIT_TYPES`가
  `{decoder_llm, vision_cls, text_encdec}` 뿐이라 **제품 경로에서 거부된다.** 계수를 뽑아도 쓸 데가 없다.
- **Wav2Vec2 후순위**: `audio_encoder`도 같은 이유로 제품에서 막혀 있다.
  예측기 자체는 지원하므로 나중에 제품에 열 때 추가한다.
- **holdout 분리**: 보정에 쓴 모델로 검증하면 안 된다.
  저장소의 `p90_calibration_factor.json`이 이미 같은 규율을 쓰고 있다
  (calibration 8종 48행 / holdout 4종 24행 / holdout_coverage 0.958).

### 4.2 GPU 선정 — 2×2여야 하는 이유

- **g4dn.xlarge (T4)** — conv 전용 보정 상수 `host_schedule_scale`이 **1.0**인 유일한 기준선
- **g5.xlarge (A10G)** — 같은 상수가 **2.319** (`core_vision_mape_grid_search`로 맞춘 값)

아키텍처 2종 × GPU 2종이어야 **상호작용**이 보인다.

```
            T4      A10G
ResNet      8%      25%     ← conv × GPU 조합에서만 커짐
OPT         8%       9%
```

이런 결과가 나오면 **오차가 conv와 GPU의 상호작용에서 온다**는 것이 데이터로 드러나고,
범인이 `host_schedule_scale`이라고 지목할 수 있다. 1×2나 2×1로는 이 상호작용을 볼 수 없다.

### 4.3 규모와 비용

| 단계 | 대상 | 시간 | 비용 |
|---|---|---|---|
| 1 | T4에서 5종 × 6배치 | 약 35분 | ~$0.53 |
| 2 | A10G에서 3종 × 6배치 | 약 21분 | ~$1.01 |
| (선택) | `g5.2xlarge` 1종 — vCPU 프록시 검증 | 약 15분 | ~$0.50 |

**전체 2시간, 2달러 안쪽.** 전 조합(4 GPU × 5 아키텍처 × 6 배치 = 120개)은 재지 않는다 —
**전 조합을 잴 수 없다는 것이 예측기가 존재하는 이유**이고, 실측은 예측을 대체하는 것이 아니라
표본으로 검증하는 것이다.

---

## 5. 기존 실측 스크립트에서 고쳐야 할 것

팀이 쓰던 5개 스크립트를 예측기 코드와 대조한 결과다.

**① 5개 중 4개가 예측기와 다른 것을 재고 있다.**
예측기는 `simulate_e2e_pipeline()`에서 `h2d + 커널 + d2h + sync`를 합산한 **E2E**를 예측한다.
`hardware_profile.json`에 GPU별 `t_h2d_base`/`bw_h2d_GBs`/`t_d2h_base`/`bw_d2h_GBs`가
실측값으로 들어있다. 그런데 기존 스크립트는 **ResNet만** 매 iteration 전송을 포함하고,
BERT/OPT/T5/Wav2Vec2는 루프 밖에서 한 번만 GPU로 올려 **연산 시간만** 잰다.

→ ResNet에서 전송을 빼는 것이 아니라, **나머지 4개에 전송을 추가**해야 비교가 성립한다.
현재 유일하게 정의가 맞는 스크립트가 ResNet이다.

**② 배포모드(`torch.compile`)는 현재 예측 대상이 아니다.**
`fxgraph_cache_v3.py`와 `fxgraph_eager_final.py`가 `engine_mode != "eager"`를 예외로 막고,
주석에 `"Treat compiled prediction as a separate model."`이라고 명시돼 있다.
패키징된 `.pkl`과 P90 보정 계수가 전부 eager 전용이다.
→ 배포모드를 실측해도 **대조할 예측값이 없다.** 이번 범위에서 제외한다.

**③ Wav2Vec2 config가 축소판이다.**
기존 스크립트는 `Wav2Vec2Config(num_hidden_layers=6, ...)`을 손으로 만드는데,
실제 `facebook/wav2vec2-base-960h`는 12층이다. 예측기는 HF config를 읽으므로 대조가 성립하지 않는다.
→ 모든 모델을 HF model id로만 구성한다.

### 부수적으로 확인한 것

- **ResNet 오차가 유독 컸던 원인 후보**: `fxgraph_host_v9.py:37`이 conv2d가 있는 그래프에만
  `host_schedule_scale`을 곱한다. 그 값이 T4 1.0 / A10G 2.319 / L4·L40S 2.4로 GPU마다 다르고,
  `core_vision_mape_grid_search`로 맞춘 값이다. 구간 분해 실측으로 직접 검증 가능하다.
- **`TOKEN_BYTES = 4` 불일치**: 예측기는 토큰당 4바이트로 H2D를 계산하는데
  `token_input()`이 만드는 텐서는 `torch.long`(8바이트)다. 배치 128 × seq 2048에서
  1MB 차이가 되어 h2d 오차로 보이기 시작한다. **고치지 않고 기록만 한다** (아래 8. 참조).

---

## 6. 예측에 어떻게 돌려주는가

### 6.1 처리량을 FX 그래프로 직접 예측하는 것은 불가능하다

FX 그래프 예측이 성립하는 이유는 **지연시간이 그래프의 가산 속성**이기 때문이다.
반면 **처리량은 가산이 아니다** — GEMM 노드 하나의 "처리량"은 정의 자체가 없다.
그리고 실측 처리량이 `batch ÷ latency`와 갈라지는 원인이 전부 그래프 밖에 있다.

| 원인 | 어디 속성인가 | 그래프에 있나 |
|---|---|---|
| 요청 간 겹침(호스트 런치 오버헤드 숨김) | 스케줄링 | 부분적 |
| 클럭 스로틀링 | GPU 전력·발열 | **없음** |
| 큐잉·배치 형성 대기 | 서빙 시스템 | **없음** |

### 6.2 대신 세 조각으로 분해한다

```
A (단일요청)   ← 예측기가 이미 냄            batch ÷ predicted_median_ms
A → B (버스트) ← 기존 breakdown으로 해석식 계산 가능
B → C (지속)   ← 그래프로 불가. 타깃별 실측 상수
```

**A→B는 새 모델 없이 계산할 수 있다.** A와 B의 차이는 주로 요청마다 `synchronize()`를
하느냐 안 하느냐에서 오는데, 그 비용이 예측기 breakdown에 이미 있다 —
`sync_ms`(하드웨어 프로파일의 `t_sync`), `exposed_schedule_ms`, `host_enqueue_raw_ms`.
실측의 역할은 그 식이 맞는지 **검증**하는 것이다. 블랙박스 계수를 곱하는 것보다
설득력이 있고, 발표에서 "왜 그런지"를 설명할 수 있다.

**B→C만 실측 상수로 남는다.** 그리고 이것은 저장소에 **이미 같은 패턴이 있다** —
`targets/<instance>/p90_calibration_factor.json`이 48행 실측으로 뽑은 보정 계수를
타깃별 JSON으로 저장하고 예측 후에 곱한다. 처리량 보정도 같은 모양으로 얹는다.

```json
targets/g4dn.xlarge/throughput_calibration.json
{
  "method": "measured_sustained_ratio",
  "pipelining_gain": { "by_batch": { "1": 1.42, "8": 1.31, ... } },
  "throttle_ratio":  { "by_batch": { "1": 0.99, "8": 0.95, ... } },
  "measurement_duration_s": 60,
  "calibration_models": ["resnet-18", "opt-125m"],
  "holdout_models": ["resnet-50", "opt-350m"],
  "application": "sustained_rps = derived_rps * pipelining_gain * throttle_ratio"
}
```

**LightGBM은 재학습하지 않는다.** 노드 단위 학습셋에 모델 단위 측정치를 섞으면 학습 단위가 깨진다.
계수는 예측 **후에** 곱한다 — P90 계수가 그렇게 돼 있는 것과 같은 이유다.

### 6.3 검증 가능한 가설 하나

`pipelining_gain`이 의존하는 것은 아키텍처 이름이 아니라 **호스트 오버헤드 비중**이고,
그 값은 예측기가 이미 계산한다. 그렇다면:

```
x축: host_enqueue_raw_ms / predicted_e2e_ms   (예측기가 준 값)
y축: 실측 pipelining_gain (= B/A)
```

**점들이 하나의 곡선 위에 모이면** 아키텍처 축이 불필요하다는 뜻이고,
계수를 안 본 아키텍처에도 자동 적용할 수 있다.
**흩어지면** 아키텍처별 표가 필요하다는 뜻이다.

2모델 × 6배치 × 2GPU = **24점**이면 판정된다. 추가 측정 비용이 없다.

---

## 7. 검토했지만 채택하지 않은 대안

| 대안 | 왜 안 쓰나 |
|---|---|
| **처리량을 FX 노드 타깃으로 LightGBM 학습** | 처리량은 가산 속성이 아니라 노드 단위 타깃이 정의되지 않음. 학습 단위(커널)와 측정 단위(모델 전체)가 불일치. 데이터도 60행 수준 |
| **`workload_type` × `instance` 2축 표 + AutoConfig feature 회귀** | ① 축이 너무 거침 — "이미지 분류"에 ResNet-18(11M, conv)과 ViT-L(300M, transformer)이 같이 들어감. `workload_type`은 **입력 모양**의 축이지 연산 구성의 축이 아님 ② 연산량을 config로 재구성하려면 아키텍처별 수식이 필요한데 그게 FX 그래프가 하는 일 — 중복이고 "새 아키텍처 추가 비용 0"이 깨짐 ③ 8월 VRAM 회귀안이 기각된 외삽 논리가 그대로 적용. **단, 6.3 가설이 기각되면 fallback으로 유효** |
| **실측 없이 이론 계산 (roofline 등)** | 호스트 런치 오버헤드와 스로틀링을 원리적으로 못 잡음. 이 둘이 A↔C 격차의 전부 |
| **이산사건 시뮬레이션(SimPy)으로 큐잉까지** | 시뮬레이션의 입력이 "인스턴스 1대의 처리량"인데 그 값이 아직 없음. **순서상 이 작업 다음** |
| **배포모드(`torch.compile`) 측정** | 예측기가 eager 전용이라 대조할 값이 없음 (5-②) |
| **지속 측정을 반복 횟수(100회)로** | 1초도 안 되어 스로틀링을 못 잡음. 고치려던 문제를 반복하게 됨 (3.1) |
| **전 조합(120개) 전수 측정** | 전 조합을 잴 수 없다는 것이 예측기의 존재 이유. 표본 검증으로 충분 (4.3) |
| **클럭 고정(`nvidia-smi -lgc`)** | 클럭이 떨어지는 것 자체가 측정 대상 |

---

## 8. 작업 원칙

- **실측은 보정하지 않는다.** 예측과 안 맞으면 그 사실을 기록한다. 보정 상수·이상치 제거·
  재시도 후 좋은 값 채택은 하지 않는다.
- **예측기 코드를 고치지 않는다.** `TOKEN_BYTES` 같은 불일치를 발견해도 목록으로만 보고한다.
  측정 도구가 측정 대상을 바꾸면 검증이 성립하지 않는다.
- **측정 조건에 최적화를 끼워넣지 않는다.** `channels_last`, `autocast`, `compile`, TF32,
  cudnn benchmark 전부 제외 — 예측기가 모델링하지 않는 것들이라 실측만 빨라진다.
- **처리량 세 정의를 섞지 않는다.** 필드 이름에 항상 어느 정의인지 드러낸다.

---

## 9. 산출물

1. **배치별 처리량 곡선** (모델 × 인스턴스) — 포화점, OOM 한계 포함
2. **스로틀링 시계열** — 60초 동안 처리량이 어떻게 떨어지는가
3. **`throughput_calibration.json`** — 타깃별 보정 계수 (6.2)
4. **예측 대조 리포트** — 처리량 MAPE, 구간별 오차 원인
5. **처리량당 비용 표** (`req/s per $/h`) + **SLO 필요 대수 표**
6. 6.3 가설의 판정 결과

**①~④는 예측의 신뢰도 근거**가 되고(현재 팀에 이 데이터가 없다),
**⑤는 제품에 바로 붙일 수 있는 값**이다.

---

## 10. 진행 상태와 요청

**완료**: 설계 문서 6건 (`script/task/00~06`) — 에이전트가 코드를 작성할 명령서 형태

**다음**: 코드 작성 → 노트북에서 dry-run 검증 → GPU 실측 → 대조·분석

**요청 사항**

1. **AWS GPU 인스턴스 2시간** (g4dn.xlarge + g5.xlarge). 비용 2달러 안쪽
2. **5-①에 대한 확인** — 기존 실측 스크립트 4개가 전송을 제외한 것이
   의도된 설계였는지, 아니면 맞춰야 할 부분인지
3. **범위 확인** — `audio_encoder`(Wav2Vec2)와 `text_encoder`(BERT)를 제품에서 열 계획이
   있는지. 있다면 보정 계수 대상에 포함한다

**확인이 필요한 항목 (고치지 않고 보고만)**

- `predict_eager_runtime.py`의 `TOKEN_BYTES = 4` vs `token_input()`의 `torch.long`(8바이트)
- `p90_calibration_factor.json`의 `modelwise_cv_meets_target: false` (0.896 < 0.90)
  — holdout은 통과했으나 모델 단위 교차검증은 미달. 심사 질문 후보

---

## 부록 — 폴더 구조와 실행 방법

```
measure/    GPU에서 도는 측정      harness.py · run_measure.py · run_plan.py · workloads/
analysis/   노트북에서 도는 해석   compare.py · analyze.py · calibrate.py
common/     공통                  catalog.py · results_io.py
models.json 모델·타깃 카탈로그
```

모든 명령은 **저장소 루트에서 `python -m`** 으로 실행한다 (파일 경로로 부르면 import가 실패한다).

```
python -m common.catalog --check
python -m measure.harness                                   # GPU 스모크 테스트
python -m measure.run_plan --roles calibration,holdout      # 카탈로그 모델 일괄 측정
python -m measure.run_measure --model microsoft/resnet-18 --out results/x.jsonl
python -m analysis.compare   --results "results/*/*.jsonl" --target g4dn.xlarge
python -m analysis.analyze   --results "results/*/*.jsonl"
python -m analysis.calibrate --results "results/*/*.jsonl" --predictions "results/predictions_*.json"
```

예측기(`compare.py`)는 `$CLOUDGPUFIT_ROOT` 또는 옆 폴더 `../CloudGPUFit` 에서 찾는다.
