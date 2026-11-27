# HANDOFF — 처리량(Throughput) 실측 하네스

> 작성 2026-09-30 · 갱신 2026-11-09 (AWS g4dn·g6 본측정 완료, 처리량 결론 확정) · **갱신 2026-11-16 (2라운드 generate 본측정 5종 완료, 1차 분석 — §3.7)** · 담당 Dailiz · **다음 에이전트가 이 문서만 읽고 작업을 이어받을 수 있게 쓴 인수인계 문서**
> 기준 커밋: `script@29ca685` (측정 시점 코드. 이 문서 갱신 커밋은 그 뒤) · `CloudGPUFit@d667003` 으로 예측(현재 로컬 `localPrototype@2d6198b` — generate 그래프 추적 안정화뿐, 처리량 예측 무관) (**`localPrototype` 브랜치**, 팀원 작업 브랜치. `origin/main` 은 오래된 커밋이라 기준이 아니다)
> 옛 본: `task/_archive/HANDOFF.2026-11-09.md` (10/29 본), `task/_archive/HANDOFF.2026-10-29.md`
> 원격: `script` = `github.com/INUcloudwave/throughput` · CloudGPUFit = 팀 저장소

---

## 0. 읽는 순서와 우선순위

1. **이 문서** — 현재 상태, 다음 할 일, 함정
2. [`README.md`](README.md) — 설계 근거(왜 A/B/C 셋인지, 왜 이 모델·GPU인지, 기각한 대안). **설계의 기준 문서**
3. [`task/00-README.md`](task/00-README.md) — 전 명령서 공통 규칙(T1·T2·M1~M3·D1~D7), 디렉터리 구조, 실행법
4. **결과와 결론은 §3.6** (1라운드 AWS g4dn·g6), **§3.7** (2라운드 generate, 5종 1차). 다음 작업은 §4 — 측정은 끝났고 팀 공유·발표 정리가 남았다. 미결 과제(generate 검증, L4 재측정, BERT)는 §4.3

**문서끼리 어긋날 때의 우선순위**
- 설계: `README.md` > 명령서
- 명령서끼리: **나중 명령서의 정정 절이 우선한다** — `08 §7`(다른 명령서 정정표), `07 §11`(E1~E6), `09`(A의 정의 변경)
- 파일 경로·명령: 명령서 본문의 `script/harness.py`, `python run_measure.py` 같은 표기는 **옛 표기**다. `task/00-README.md`의 "실행 방법이 바뀌었다" 표로 읽는다 (`python -m measure.run_measure` 등). 본문은 일부러 안 고쳤다.

> ⚠️ `task/` 와 `results/`(fixtures 제외)는 **gitignore 대상**이다. GitHub에서 clone하면 명령서와 Colab 실측 결과가 없다. 반드시 로컬 폴더(`~/Desktop/University/cloudwave/script`)에서 작업한다.

---

## 1. 한 줄 요약

제품(CloudGPUFit)은 후보 인스턴스마다 처리량을 내놓고 그 값이 **SLO 판정과 추천 순위**에 들어가는데, 그 값은 `batch / predicted_median_ms` 나눗셈 한 줄이고 실측 근거가 없다.
이 저장소는 **실제 GPU에서 처리량을 세 가지 정의(A/B/C)로 재고, 예측과 대조하고, 타깃별 보정 계수(`throughput_calibration_<target>.json`)를 만드는 하네스**다.
**2026-11 AWS 본측정으로 결론이 났다 (§3.6).**
- 제품의 처리량 식(`batch ÷ 지연`)은 **지속 부하를 고려해도 유효**하다. g4dn(T4) 7모델 126조건, g6(L4) 2모델 10조건에서 C÷A ≈ 1.00
- 그래서 **처리량 보정 계수 k 는 쓰지 않는다.** g4dn calibrate `inconclusive`, k 가 모델마다 0.76~1.26으로 반대 방향, 모델 하나씩 빼는 검증에서 보정 후 오차가 9.7% → 10.8%로 악화
- 제품 처리량의 오차는 **예측기의 지연 예측**에서 나온다 (배치 8 이상 평균 g4dn 9.7%, g6 13%, 모델별 방향이 다름) → 예측기 담당에게 넘길 내용
- 알려진 한계: **L4 는 장시간 부하에서 80℃·전력 한도로 클럭이 35~48% 떨어져 큰 배치에서 처리량이 줄고, 예측이 최대 약 25% 높다.** 텍스트 모델은 **첫 토큰(prefill) 기준까지만** 검증했다(제품은 generate 기본, J2)
- Colab 에서 본 큰 오차(예측이 25~37% 높음)는 **Colab 환경 탓**이었다 (느린 CPU, 75~81℃). 측정 환경이 결론을 바꾼다

> (역사) **보정의 방향이 바뀌었다 (11).** 처음 설계는 `예측 × pipelining_gain(B/A) × throttle_ratio(C/B)` 였다. Colab v4에서 B/A≈1(0.94~1.07)이고 지속 하락의 원인이 전력 한도라는 것이 확인돼, 지금의 1순위는 **직접 보정 계수 `k = C ÷ P`**(예측에 곱하면 평형 처리량, 약 0.8~0.93 예상)다. 기존 가설 1·2는 "참고(구 방식)"로 남아 있다.

---

## 2. 전체 아키텍처

### 2.1 시스템 전체 — 처리량이 어디서 쓰이나

```
[web/ (Next.js 마법사)]  모델 검색 → 유형 판별 → 파라미터 → 리전/예산 → SLO 입력
        │ POST /jobs
        ▼
[orchestrator/ (FastAPI, main.py:process_job, 워커 1개)]
   1. VRAM      xmem_runner → predict_vram.py (xMem, xmem-cpu 컨테이너)    → required_vram_gb
   2. 후보      aws_pricing(실시간 가격) + instance_filter(VRAM·리전·예산)  → 후보 인스턴스 (29종)
   3. Runtime   runtime_adapter → eager_runtime.predict_runtime_targets()
                → predicted_median_ms / p90_ms / predicted_throughput_rps   ← ★ 이 하네스가 검증·보정하는 값
        │ GET /jobs/{id}
        ▼
[web/lib/slo.ts]      predicted_throughput_rps >= slo.min_throughput_rps 판정
[web/lib/ranking.ts]  latency·throughput 가중 점수로 순위 (가격은 점수에 안 들어감 — 제품 결정)
```

처리량 값이 만들어지는 곳 (CloudGPUFit, **읽기 전용**):

| 위치 | 내용 |
|---|---|
| `orchestrator/eager_runtime/predict_eager_runtime.py` (`predicted_throughput_rps = batch_size / (predicted_median_ms / 1000.0)`) | 주석 `TODO(throughput)`: 큐잉·동시 스트림·지속 부하 무시한 **상한**. v6에서 `predicted_median_ms` 는 첫 토큰 보정(`first_token_calibration.json`)을 곱한 값이고 보정 전 값은 `raw_predicted_median_ms` |
| `orchestrator/runtime_adapter.py:187` | 실제 프로파일이 없는 인스턴스(예: g4dn.2xlarge)는 4개 프로파일(g4dn/g5/g6/g6e `.xlarge`) 중 하나를 빌려 vCPU 배율로 median을 줄이고 **같은 나눗셈으로 처리량을 다시 계산** (`FIXME(latency-proxy)`) |
| `orchestrator/runtime_adapter.py` | `SUPPORTED_WORKLOAD_TYPES = {decoder_llm, vision_cls, text_encdec, audio_encoder}` (12 이전 이름 `_SUPPORTED_CLOUDGPUFIT_TYPES`, audio 없음). BERT(`text_encoder`)는 제품 경로에서 거부. **decoder_llm·text_encdec는 `params.mode` 가 없으면 generate**(prefill+decode, `max_new_tokens` 기본 128)로 예측한다 — 이 하네스는 prefill(첫 토큰)만 잰다 (D-12c, §3.4 J2) |
| `eager_runtime/targets/<instance>/` | 타깃별 LightGBM 아티팩트, `hardware_profile.json`, `p90_calibration_factor.json`, `runtime_manifest.json`(`predictor_version = eager_v6_first_token_structural`), `first_token_calibration.json`(**g6에만 있음**, §3.4 J1) |

### 2.2 저장소 관계

```
~/Desktop/University/cloudwave/
├── CloudGPUFit/   팀 저장소. 예측기(orchestrator/eager_runtime) 포함 — 읽기만 한다 (D5)
├── script/        이 저장소 (처리량 하네스). 2026-09-29 CloudGPUFit 밖으로 분리
├── venv/          Mac용 Python 3.13 venv (torch 2.14, transformers, lightgbm) — dry-run·analyze·calibrate 용
└── venv-pred/     공식 예측 json 을 만드는 venv (12, D-12b): Python 3.11 / torch 2.6.0 CPU / transformers 4.45.1 / lightgbm 4.x / torchvision 0.21.0
```

- `analysis/compare.py`가 예측기를 찾는 순서: `--eager-runtime-root` → `$CLOUDGPUFIT_ROOT/orchestrator/eager_runtime` → `../CloudGPUFit/orchestrator/eager_runtime`
- `predictions_<target>.json`에 `predictor_source`(커밋·**브랜치**·dirty 여부·타깃 manifest의 `predictor_version`·`first_token_calibration_exists`)와 최상위 `predictor_version` 이 기록된다 (12 §6.1).

### 2.3 하네스 내부 구조와 데이터 흐름

```
measure/      (GPU 인스턴스에서 실행. --dry-run만 노트북)
  harness.py         측정 코어. workload를 모른다. A/B/B_cold/C 측정, 예열(burn_in), 평형 판정, 쿨다운, 환경 프로브·env pin 검사
  run_measure.py     모델 1개 × 배치 격자 × 반복 → jsonl 1줄/조건 (schema v5, append). warm(기본)/cold 모드, 경고 포착
  run_plan.py        models.json에서 role로 골라 run_measure를 "서브프로세스로" 반복 호출
  env_pin.json       측정 환경 고정값 (python 3.11 / torch 2.6.0 / cu124 / transformers 4.45.1 — D-11a)
  workloads/
    base.py          WorkloadSpec 계약, config 로딩, workload_type 판별(예측기에서 베껴 적음)
    registry.py      workload_type → spec
    __init__.py      import 부작용으로 등록 (vision_cls, text, text_encdec, audio_encoder)
    vision_cls.py    ResNet 등 이미지 분류
    text.py          decoder_llm(CausalLM+마지막 토큰 LM head, v6) + text_encoder(백본)
    text_encdec.py   T5 등 (Seq2SeqLM, decoder 길이 1, logits, v6)
    audio_encoder.py Wav2Vec2 등
analysis/     (노트북/CPU에서 실행)
  compare.py         예측 vs 실측 대조. eager_runtime을 import하는 유일한 파일. 구정의 행 표시·환경 혼합 경고
  analyze.py         배치별 처리량 곡선·포화점·처리량당 비용·SLO 필요 대수 (예측기 불필요)
  calibrate.py       직접 보정 계수 k=C÷P(11) + 구 방식 가설 1·2 + 아티팩트 (predictions json만 읽음)
common/
  catalog.py         models.json 로더 + --check
  results_io.py      jsonl 읽기·반복 집계(중앙값+n/평균/표준편차)·환경 지문·정의 현재성(`definition_is_current`)·합성 데이터 차단
models.json          모델·타깃 카탈로그 — 모델 목록의 "원본" (g6/g6e 는 `measure:false` — 측정하려면 true 로 바꾸거나 `--force`)
requirements-measure.lock.txt   측정 인스턴스 설치용 lock (torch 2.6.0+cu124)
```

```
run_plan ──(subprocess)──> run_measure ──> harness + workloads/<type> ──> results/<instance>/<org--model>.jsonl
                                                                               │
                ┌──────────────────────────────────────────────────────────────┼─────────────────┐
                ▼                                                              ▼                 │
   compare.py (+eager_runtime) ──> compare_<target>.md/csv                analyze.py            │
                │                  predictions_<target>.json ──┐          analysis_*.md/csv/png │
                │                                              ▼                                 │
                └────────────────────────────────────────> calibrate.py <────────────────────────┘
                                                           throughput_calibration_<target>.json
                                                           calibration_report.md, hypothesis_*.png
```

### 2.4 핵심 개념 — 처리량 세 정의 (절대 섞지 않는다, D7)

| | 정의 | 측정 방식 (`harness.py`) | jsonl 필드 |
|---|---|---|---|
| **A 단일요청** | 예측기와 같은 정의 | iteration마다 `synchronize()`. 워밍업 20회 + 50회. **전체 시간은 벽시계**(`perf_counter`, 09에서 변경), 구간(h2d/compute/d2h)은 CUDA event | `throughput_rps_single`, `latency_*_ms`, `gpu_span_*`, `host_gap_median_ms`, `h2d/compute/d2h_median_ms`, `residual_median_ms` |
| **B 버스트** | 연속 처리의 첫 구간 | 10초 시간 기반 워밍업 후 지속 측정의 **첫 5초 윈도우** | `throughput_rps_burst` |
| **B_cold 식은 버스트** (cold 모드만) | 쿨다운 직후 웜업 없는 첫 5초 | 10에서 추가. B 와 별개의 새 필드 (D7) | `throughput_rps_burst_cold`, `throttle_ratio_cold`, `cold_window` |
| **C 지속** | "실제 처리량" — 제품이 써야 할 값 | 지속 측정(최소 60초, **평형 판정 미통과면 30초씩 연장, 상한 240초**)의 **후반 50% 윈도우 median** | `throughput_rps_steady`, `steady_check` |

- `pipelining_gain = B / A` (스케줄링·동기화 제거 효과, 모델 구조 의존)
- `throttle_ratio = C / B` (클럭·발열, GPU 의존)
- **직접 보정 계수 `k = C ÷ P`** (11): `sustained_rps = P × k` (P = `predicted_throughput_rps`, 첫 토큰 보정 후 값). main(batch≥8) 구간 중앙값, 배치 1은 별도 보고. 분해 `k = (C/A) ÷ (P/A)` 로 예측기 오차와 지속 하락을 구분. 구 방식(`× pipelining_gain × throttle_ratio`)은 참고
- **열 모드** (11): `warm`(기본) = 실행당 1회 예열(burn-in, 평형까지 60~600초) 후 쿨다운 없이 연달아 잰다 → 보정용 본측정. `cold` = 10의 동작(쿨다운→B_cold→A→지속) → 분석용. **warm·cold 의 A 는 섞어 비교하지 않는다**(같은 조건에서도 A 가 20% 가까이 다르다, 11 F4)
- 단위: **1 request = 1 sample**, `req/s`. tokens/s 안 씀.
- 측정 격자(예측기 검증 격자와 동일): batch `1,8,16,32,64,128`, fp16, eager, **prefill(첫 토큰)**, resolution 224 / seq_len 128 / T5 encoder 128·**decoder 1(v6)** / audio 32000
- **텍스트 정의(12, 예측기 v6):** decoder_llm = `AutoModelForCausalLM` + LM head 를 마지막 위치 1개에만, D2H = `logits (batch,1,vocab)`; text_encdec = `AutoModelForSeq2SeqLM`, decoder 입력 1개(`decoder_start_token_id`), D2H = `logits (batch,1,vocab)`. 행에 `workload_definition = first_token_logits_v6` 가 기록되고 v4 까지의 OPT·T5 실측(`v1`)은 새 예측과 묶이지 않는다(compare 의 `stale_workload_definition`)

### 2.5 불변 규칙 (위반하면 검증이 성립하지 않는다)

- **M1** 예측기와 같은 정의의 값(A)을 반드시 낸다: `AutoConfig` → `from_config`(랜덤 초기화) → `.half().eval()`, 같은 입력 shape·D2H 대상·구간 경계
- **M2** 새 워크로드 = `workloads/<type>.py` 1개 + 등록. 공통 파일을 고쳐야 하면 설계가 틀린 것 → 고치기 전에 보고 (05에만 적용되는 규칙이고, 10·11·12는 §1 IN에 적힌 공통 파일만 고쳤다)
- **M3/D6** 실측은 보정하지 않는다. 이상치 제거·재시도 후 좋은 값 채택 금지. 이상하면 `warnings`에 기록
- **D1** `channels_last`/`autocast`/`compile`/TF32/cudnn benchmark 금지 · **D2** compile 모드 측정 안 함 · **D3** `from_pretrained` 가중치 안 받음 · **D4** 측정 코드에서 `eager_runtime` import 금지(`compare.py`만 예외) · **D5** `../CloudGPUFit/` 수정 금지 · 클럭 고정(`nvidia-smi -lgc`) 금지

---

## 3. 현재 진행 상황

### 3.1 명령서별 상태

실제 진행 순서: `01,02 → 03 → 04,06 → 07(1차) → 08 → 09 → 05 → 10 → (Colab v4) → 11 → 12 → [Colab 스모크] → AWS 본측정 → 07(2차)`

| # | 내용 | 상태 | 비고 |
|---|---|---|---|
| 01 | 측정 코어 `harness.py` | ✅ | |
| 02 | WorkloadSpec 계약 + `vision_cls` | ✅ | |
| 03 | `run_measure.py` CLI, jsonl 스키마 | ✅ | 현재 **schema v5** (v3 → 10에서 v4 → 11에서 v5, 둘 다 필드 추가뿐) |
| 04 | `compare.py` 예측 대조 | ✅ | 모델 열(I2)은 10에서 해결 |
| 06 | `analyze.py` 곡선·포화·비용·대수 | ✅ | |
| 07 | `calibrate.py` 보정 아티팩트 | ✅ 1차 / ⬜ 2차 | 2차는 AWS 본측정 후. 11이 직접 보정 계수 `k=C÷P` 를 추가 |
| 08 | 카탈로그·`results_io`·`run_plan`·`param_keys` | ✅ | `ecd537b` 패키지 구조 |
| 09 | A를 벽시계로 (schema v3) | ✅ | v2 행은 `legacy_single_definition` 경고 |
| 05 | 나머지 워크로드 3종 | ✅ dry-run (`2aa8425`) | 텍스트 2종의 정의는 12에서 바뀜. GPU 확인(G1~G4)은 스모크에 얹음 |
| 10 | 측정 프로토콜 보강 | ✅ (`8f81b4b`) | 쿨다운·B_cold·A 시간 웜업·반복 집계·순서 기록·throttle 사유·compare 모델 열·I9. Colab v4 로 GPU 확인 완료 |
| 11 | 평형 측정·환경 고정·직접 보정 계수 | ✅ 노트북 (`6e4473d`) · ✅ Colab 스모크 v5 (10/29, 24행 ok) · ✅ AWS (§3.6) | warm 모드+예열·평형 판정, env pin(**D-11a: Python 3.11 / torch 2.6.0+cu124 / transformers 4.45.1**), 반복 3·n/평균/표준편차, `k=C÷P`(+모델 하나씩 빼는 검증), 경고 포착. 합성 픽스처 `synthetic_warm_k` 로 k=0.854 `apply` 확인 |
| 14-A | 2라운드 하네스 (generate · 새 프로토콜 · OOM) | ✅ 노트북 · ✅ AWS 5종 (§3.7) | schema **v7**. generate 워크로드(`generate_request_e2e_v1`), 워밍업 3+측정 5, 대표 조건만 지속 측정(C), OOM 을 결과로 기록(`oom`/`skipped_oom`/`sustained_fallback`), 모델 재사용, `model_config` 저장, `models_r2.json`. 분석은 14-B |
| 14-B | 2라운드 분석 (generate 대조 · 최적 배치 · 예측기 일치율) | ✅ 노트북 · ✅ 2라운드 실데이터 1차 (§3.7) | compare 에 generate 대조(prefill·decode·TPOT, `model_config` 전달, 대체 예측 제외), analyze 에 A 기준 곡선·SLO 단계·토큰/초·비용·OOM 지도·대표 조건 C/A(`analysis/round2.py`), 새 `analysis/agreement.py`(예측기 일치율, `analysis/selection.py` 공용 규칙) |
| 15 | 워밍업 나누기 (`--warmup-rest`) | ✅ 노트북 · ✅ AWS 5종 (카나리 g6 첫 호출 경고 0) | 실행(프로세스)의 첫 조건만 `--warmup`, 나머지는 N 회. 행에 `warmup_used` (v7 안의 추가 필드). `run_plan` 이 옵션을 넘기고 호출 수 변화(48→38)를 출력 |
| 17 | 인스턴스 추천 (요청량 → 대수·배치·비용) | ✅ 노트북 (§3.8, §8 참고값 재현·1·2라운드 분석·agreement 회귀 동일) | 새 `analysis/recommend.py` + `selection` 공용 도우미. 실측 곡선(A, 앞 3샘플)으로 SLO 만족 구성 중 시간당 비용 최소(최저 비용안)·예산 안 T 최소(예산 활용안), 섞는 구성 최대 2종(능력 비례 분배), 판정 T·`wait×T` 표시, 크기 파일(`perf_base` 차용, 값은 사용자) |
| 18 | 추천 일치율 (예측 곡선 추천 → 실측 평가) | ✅ 노트북 (§3.9, §8 참고값 재현·회귀 동일) | 새 `analysis/recommend_agreement.py`. 예측 곡선(대조 CSV)으로 고른 최저 비용안을 실측 곡선으로 평가 — 격자(P90 / 중앙값 × 여유 배수) × 목표 사용률마다 넘침·SLO 위반·비용 차이·원인·동급 포함률. `agreement.load_points` 에 선택 인자 하나 |
| 16 | 시계 차이 허용치 + 실패 조건 재측정 | ✅ 노트북 (`10f865b`, 단위·로더·dry-run 테스트, 1·2라운드 분석 회귀 동일) · ⏳ g4dn 실패 8조건 재측정 중(11/16 12:55 KST 시작, §5.5) | generate `wall < gpu_span` 허용치 `max(1ms, 100ppm × gpu_span)` + 행 warning `clock_skew:wall_lt_gpu_span_ms=`, `run_plan --only-params`, 로더가 재측정 행으로 error 행 대체(`superseded_error_rows=N`) |
| 12 | 예측기 v6 동기화 | ✅ (`0a65ea9`) · ✅ Colab 스모크 v5 · ✅ AWS (§3.6) | decoder_llm·text_encdec 를 첫 토큰 로짓 정의로, 구정의 행 가드, audio_encoder 제품 지원(`wav2vec2` role → coverage), `venv-pred` 로 원본 예측기 재예측, vision 재대조 |

git 이력: `a4612f3` 분리 → `7438c79` 09 → `ecd537b` 디렉터리 정리 → `953d751` meta 지연 import → `2aa8425` 05 → `8f81b4b` 10 → `6e4473d` 11 → `e0055af` ReadMe 수정 → `0a65ea9` 12 → `8b43144` Qwen2-1.5B 추가·CUDA 없으면 즉시 종료·ok 0행이면 실패 → `e1ba444` dry-run meta-safe autocast(Qwen2 rotary)·dry-run 행 0개면 실패 → `29ca685` g6 measure=true

### 3.2 실측 현황 — Colab T4, ResNet-18/50 (첫 실 GPU 측정, stage1)

원본: `results/results_colab/` (보고서 `colab_t4_resnet_report.md`, 원본 jsonl `colab-t4/*.jsonl`, schema v3, 12행 전부 ok)

| 모델 | C @ b16 | C @ b128 | 포화 | 비고 |
|---|---|---|---|---|
| ResNet-18 | 2,150 rps (p90 7.4ms) | 2,400 rps (p90 54ms) | b16 | b≥8에서 A≈B≈C (±3%) |
| ResNet-50 | 749 rps (p90 21.5ms) | 792 rps (p90 162ms) | b16 | 동일 |

확인된 것
- 두 모델 모두 **GPU 바운드**. `host_gap`이 벽시계의 1% 미만이라 `pipelining_gain`≈1.0 (숨길 호스트 오버헤드가 없음)
- 배치 16 이후 처리량은 거의 안 늘고 p90만 배치에 비례해 늘어난다 → "SLO 아래 최대 배치" 로직의 근거

**아직 말할 수 없는 것** (결론으로 쓰면 안 됨)
- **예측 정확도**: 대조 리포트 `compare_g5.xlarge.md`는 예측=A10G, 실측=T4라 **무효** (MAPE +108%는 GPU 차이). T4 예측이 막혀 있음 → §3.4 B1
- **스로틀링 크기**: `throttle_ratio` 0.98~1.00이지만 측정 설계 탓(B가 10초 워밍업 뒤라 이미 뜨거움, 배치 오름차순이라 뒤 배치는 69~72℃에서 시작, 70W 전력 한도에 붙은 안정 클럭). 콜드 스타트 B가 필요
- **보정 계수**: `throughput_calibration_colab-t4.json`은 ResNet-18 6행뿐이라 사용 불가. 가설 1·2 모두 `deferred`, holdout 0행
- Colab은 g4dn.xlarge가 아니다(2 vCPU Xeon 2.0GHz, torch 2.11, 조건당 1회). GPU 바운드 결과만 옮겨질 가능성이 있음

### 3.2a T4 예측 재대조 (P0, 2026-10-06 — 예측기 `eager_v4` 시점. v6 재대조는 §3.2c)

원본: `results/results_colab/compare_t4/<model>/` (생성 경위 `compare_t4/README.md`), Mac 재현본 `compare_t4_mac/` (값 동일).
B1 방법 ②(예측기 복사본에서 manifest 경로만 수정)로 `target=g4dn.xlarge` 예측을 뽑았다. 같은 방식으로 다시 낸 g5 예측이 Colab에서 만든 g5 예측과 12/12 완전 일치해 환경 동일성을 확인했다.

| 모델 | 처리량 오차 (예측 vs 실측 A, b≥8) | 평균 절대오차 | compute 구간 비율 (예측/실측) | P90 오차 (b≥8) |
|---|---|---|---|---|
| ResNet-18 | −11.5% ~ +11.5% | 약 9% | 0.83 ~ 1.10 | +54 ~ +83% |
| ResNet-50 | +4% ~ +26% | 약 18% | 0.77 ~ 0.95 | +34 ~ +59% |

- 배치가 클수록 처리량을 **높게** 예측한다. 원인은 **GPU 연산 시간 과소예측**. h2d 차이는 호스트가 달라 정상
- P90은 `median×1.1` 하한 × g4dn 계수 1.334 때문에 크게 보수적. Colab 실측은 P90≈median이라 차이가 큼 → 제품에서 T4가 지연시간 SLO에 쉽게 탈락하는 쪽
- A≈C(±3%)라 오차의 거의 전부가 **예측기 A**에서 나온다. 처리량 보정 계수로는 못 고친다
- Colab 계수(ResNet-18 표)를 ResNet-50 예측에 손으로 적용해 본 holdout 결과: b≥8 평균 절대오차 18.5% → 17.2%(거의 변화 없음). **b1 계수(1.476×1.119)는 오차를 +78% → +194%로 키운다 → 사용 금지 확인**
  (`calibrate.py` 는 실측 타깃 `colab-t4` 와 예측 타깃 `g4dn.xlarge` 이름이 달라 자동으로 묶지 못한다. AWS 측정 후에는 자동)
- **아직 할 일:** `colab_t4_resnet_report.md` §4.1을 이 결과로 갱신 (P0 마지막 단계)

### 3.2b Colab T4 v4 실측 (2026-10-06, 10 구현 후) — 11 이 나온 근거

원본 `results/colab-t4-v4/` (`colab-t4/` 1분 측정 24조건, `long/` 5~10분 4건, `compare_g4dn/` 옛 예측 대조). 확정된 사실 (명령서 11 §0.1 F1~F9):
- **B/A ≈ 1** (0.94~1.07, 4개 아키텍처) → 계수에서 제외하고 "≈1 판정"만
- **지속 하락의 원인은 전력 한도(`sw_power_cap`)**, 평형까지 약 3분. 식은 상태에서 60초만 재면 C 를 4~11% 과대평가 (ResNet-18 b32 2125 vs 평형 2041, OPT-125m b32 606 vs 545)
- **A 는 온도에 따라 다르다** (OPT-125m b32 식은 658 / 데운 527) → "평형 상태의 A"로 통일하고 모드를 기록
- **C/A 는 모델마다 다르다** (OPT 0.83, ResNet-18 0.91) → 단일 k 가설 기각 → 보정 기준을 `C÷예측` 으로
- 예측/C 는 전력 한도 조건에서 1.07~1.25 로 좁게 모이고 배치 1 은 1.13~1.64 로 흩어짐(CPU 병목)
- 같은 장비 반복 간 C 차이 2~5%, **다른 날·장비·CUDA 빌드는 7~16%** → 환경 고정·기록
- `warnings.warn` 경고가 jsonl 에 안 남던 문제, `run_measure` 를 모델마다 따로 부르면 대기 온도가 앞 모델의 열로 잡히는 문제
- **이 실측의 OPT·T5 는 v4 정의(백본·decoder 128)** 라 예측기 v6 와 비교할 수 없다 (§3.2c). ResNet-18 은 유효.

### 3.2c 예측기 v6 재대조 (12, 2026-10-29)

- **vision_cls 예측은 v4(`29cb029`)와 v6(`d667003`)가 12개 조건 모두 소수 끝까지 같다 (Δ 0.00%).** 따라서 §3.2a 의 결론은 그대로 유효. 표는 `colab_t4_resnet_report.md` §4.1a, 산출물은 `results/results_colab/compare_t4_v6/<model>/`
- **환경 차이 없음:** Mac venv(torch 2.14.0)와 `venv-pred`(torch 2.6.0)로 g4dn 예측 6조건(ResNet-18/OPT-125m/T5-small × b1·32)의 `predicted_median_ms` 상대 차이 전부 0.0000%
- **구조 동일성:** OPT-125m(141 모듈/125,239,296 파라미터)·OPT-350m(274/331,196,416)·T5-small(277/60,506,624)·BERT-base(228/109,482,240)에서 예측기가 만드는 모델과 하네스 spec 모델의 `named_modules()` 타입 목록·파라미터 수·meta forward 출력 모양이 같다. OPT lm_head 는 입력 임베딩과 묶인 채(가중치 공유 유지)
- v4 의 OPT·T5 실측은 `compare_g4dn_v6/` 에 `stale_workload_definition` 으로 표시되고 요약에서 빠진다. 값은 해석하지 않는다

### 3.3 합성 픽스처 회귀 검증 (R1)

`results/fixtures/`의 합성 입력으로 compare/analyze/calibrate를 돌려 `results/fixtures/baseline/`과 비교하면 **타임스탬프 외 동일**하다 (2026-09-30 재확인, numpy 버전 차이로 1e-16 수준 부동소수 잡음만 있음). 명령은 §5.3.

### 3.4 알려진 문제 · 블로커

| ID | 문제 | 영향 | 처리 방향 |
|---|---|---|---|
| ~~B1~~ | ~~g4dn manifest 역슬래시~~ | — | ✅ **해결** — v6(`d667003`)에서 0개. 원본 `eager_runtime` 으로 바로 예측한다. 복사본 `/tmp/cgf_fixed` 불필요 |
| ~~I2~~ | ~~compare 모델 열 없음~~ | — | ✅ 10 에서 해결 (모델 열·정렬·제목 표기·반복 열) |
| I3/I4 | ResNet-18 b1 의 A 가 비정상(1.476), B 가 콜드를 못 잼 | 그 행은 계수로 쓰면 안 됨 | 10(시간 웜업·B_cold·쿨다운)→11(warm 모드로 방향 전환, F3). **새 프로토콜의 GPU 확인은 11 §11.2 스모크 대기** |
| ~~I5~~ | ~~아티팩트 calibration_models 에 데이터 없음~~ | — | ✅ 05 로 해소 (실제 데이터는 본측정 후; `calibration_rows` 를 같이 볼 것) |
| I6 | `task/`, `results/`가 gitignore | 다른 머신에서 명령서·실측 결과 없음 | 공유가 필요하면 팀과 정책 결정 |
| I7 | README 부록의 `--results "results/*/*.jsonl"` 가 `results/fixtures/*.jsonl`(합성)까지 잡음 → 합성 가드로 종료 | 문서대로 치면 실패 | 인스턴스 폴더를 명시. README 부록 수정은 사용자에게 제안만 |
| I8 | Mac venv(torch 2.14)에서 예측기가 `OMP: Error #15` — torch 의 libomp 와 lightgbm 의 Homebrew libomp 충돌 | Mac 기본 venv 에서 compare 불가 | `venv/` 는 심볼릭 링크로 해결(§5.2). **`venv-pred`(torch 2.6.0)에서는 재현되지 않았다** (2026-10-29) — 공식 예측은 venv-pred 로 낸다 |
| ~~I9~~ | ~~`_measured_bytes()` 장치 판단~~ | — | ✅ 10 에서 해결(run_measure 가 정한 device 사용). `audio_encoder.py` 의 meta 우회 코드는 그대로 둠 |
| **J1** | **`first_token_calibration.json` 이 g6.xlarge 에만 있다.** g4dn·g5·g6e manifest 는 이 파일을 가리키지만 파일이 없어 **보정 없이** 나간다(`predicted_median_ms == raw_predicted_median_ms`). g6 의 규칙은 `decoder_large_lm_head`(decoder_llm, scale, 배치 [1,8,16], seq 64~256) 하나뿐 | 타깃마다 같은 모델의 예측 보정 여부가 다르다. 하네스는 보정하지 않는다(M3), 흉내 내지 않는다 | 팀 확인(§3.5-7). 하네스는 `predictor_source.first_token_calibration_exists` 로 기록만 |
| **J2** | **제품의 텍스트 경로는 mode 가 없으면 generate(prefill+decode)** 인데 하네스는 prefill(첫 토큰)만 잰다 | 텍스트 k 는 prefill(첫 토큰) 기준이며 **제품의 generate 처리량에 바로 적용할 수 없다** | D-12c: 이 저장소 범위 밖, 팀 논의. 리포트·HANDOFF 에 이 문구를 유지 |
| J3 | 예측기 경고 문구 "outside the measured range 64-256" 와 상수 `CALIBRATED_MIN/MAX_SEQUENCE_LENGTH = 64/1024` 불일치 (256 은 g6 보정 규칙의 범위로 보임) | 경고 범위를 오독할 수 있음 | 보고만. 하네스는 상수(64~1024) 기준으로 경고 |
| J4 | env pin 의 `numpy` 는 `null`(검사 안 함). Colab 은 Python 3.13 이라 `env_pin_mismatch:python` | Colab 행은 아티팩트 제외라 영향 없음 | AWS 는 uv 로 Python 3.11.18 venv → `--strict-env` 통과. AWS 실제 numpy 2.4.6 (행마다 기록) |
| J6 | **L4(g6)는 온도 임계값을 보고하지 않아** 폴백 표(H100/V100 근거, 종료 87℃)를 쓴다 → thermal guard 82℃. g6 본측정에서 b128·반복 2회차·Wav2Vec2 가 이 guard 로 중단 | L4 의 실제 한계보다 보수적일 수 있음 (확인 불가) | ✅ 13: `--thermal-guard-c <℃>`(run_measure·run_plan)로 guard 를 직접 정한다(장치가 shutdown 을 보고하면 그 이상은 거부). GPU 이름별 표 `measure/thermal_overrides.json` 도 있으나 **값은 비어 있다**(근거 있는 값만 넣는다, D-13a). 행에 `thermal_guard_c`·`thermal_guard_source`(schema v6) 기록 |
| J7 | Qwen2(transformers 4.45.1)는 logits 를 fp32 로 낸다 → D2H 가 예측식(fp16)의 2배, `output_bytes mismatch` 경고 | 기록만 (M3) | 예측기 담당 공유 |
| J5 | 11 의 임계값(τ=0.05, 부트스트랩 2000회, 평형 기울기 1%/분, 예열 2℃·6윈도우·60/600초, 쿨다운 +5℃·120초)은 모두 **임의값** | τ=0.05 는 실측 B/A 범위(0.94~1.07)보다 좁아 `inconclusive`가 나올 수 있음 | AWS 데이터를 보고 다시 정한다 |

### 3.5 팀 확인 대기 (README §10, 답 못 받음)

1. ~~AWS 승인~~ → g4dn 전체(7모델, $1.8)·g6 축소(3모델, 과열 보호로 부분 완료) 측정함. g5·g6e 는 측정 안 함 (C÷A≈1 이 두 GPU 에서 확인돼 우선순위 낮음). 원래 계획: **g4dn·g5·g6·g6e 4종 × 6모델 × 6배치 × 반복 3, 약 12시간·약 $12.6(+30% 여유 별도)** (11 §12 의 5모델 기준 10시간·$10.5 에서 wav2vec2 추가로 증가). 원래 요청(2시간·$2)과 크게 다르다 — 줄이는 손잡이: 배치 {1,8,32,128}만(→ 2/3), 반복 3은 main 구간에만
2. 기존 팀 실측 스크립트 4개(BERT/OPT/T5/Wav2Vec2)가 H2D/D2H 전송을 뺀 것이 의도였는지 — 이 하네스는 **전송 포함(예측기 정의)**으로 잰다
3. ~~`audio_encoder` 를 제품에서 열 계획이 있는지~~ → 예측기·제품 모두 audio_encoder 를 지원하게 됨(D-12a). `text_encoder`(BERT)만 아직 제품에서 거부. 단 `audio_chunks` 파라미터(예측기는 받음)는 하네스가 받지 않는다 — 제품이 audio 를 열 때 재결정
4. (보고만) 예측기 불일치: `TOKEN_BYTES = 4` vs 실제 `torch.long` 8바이트 / `audio_output_length()` 가 conv 커널 무시(100 vs 실제 99) / BERT forward 의 데이터 의존 `.item()` 2건 / g4dn·g6 의 `p90_calibration_factor.json` `modelwise_cv_meets_target: false`. (OPT-350m `project_out` 512 vs 1024 불일치는 v6 의 D2H=vocab 로 **해소**)
5. ~~B1 manifest 역슬래시~~ → 해결됨
6. (공유) T4 재대조(§3.2a): 연산 과소예측, P90 과대예측 — vision 은 v6 에서도 그대로(§3.2c)
7. **(신규) `first_token_calibration.json` 이 g6 에만 있는 것이 의도인가?** g4dn·g5·g6e 는 manifest 가 가리키는데 파일이 없다 (J1)
8. **(신규, D-12c) 제품 텍스트 경로가 generate 기본인 것** — 하네스의 텍스트 k 는 prefill(첫 토큰) 기준이라 generate 처리량에 적용 불가. 팀이 어느 정의로 처리량을 낼지 결정 필요
10. **(신규, 미전달) AWS 결과의 예측기 관련 발견** — 모델별 오차 방향(ResNet 과대, Qwen·Wav2Vec2·T5(b≥32) 과소), P90 40~110% 과대, L4 OPT b32·b64 +19~25%(고온 구간), Qwen fp32 출력(J7), 예측기 검증에 torchvision ResNet 을 썼다면 제품(HF)과 다를 수 있음 — §3.6
11. **(신규) 처리량 보정 불필요 → P6(제품 연결) 불필요.** 제품 담당에게 전달. L4 큰 배치 과대예측 안내 여부는 제품 쪽 판단
9. (공유) D-11a 근거: k=C÷P 의 P 는 median 모델(예측기 담당 팀원의 Python 3.11.11 / torch 2.6.0+cu124 / CUDA 12.4 환경)에서 나오므로 그 환경에 pin 했다. P90 계수 담당 팀원은 torch 2.13/2.14 + transformers 4.45.x 라 k 에는 쓰이지 않아 기준으로 삼지 않았다

### 3.6 AWS 본측정 결과 (2026-11) ★

원본·리포트: `results/g4dn.xlarge/` (`SUMMARY.md`, `compare/`, `calibrate/`, `run_g4dn.log`), `results/g6.xlarge/` (`compare/`, `run_g6.log`), 시험 실행 `results/trial/g4dn.xlarge/`. 노션 정리: 졸업작품 → 최종 → 인스턴스 → g4dn.xlarge / g6.

**측정 환경 (두 인스턴스 공통)**: us-east-1b 온디맨드, AMI `ami-053b4d546beb23324` (Deep Learning Base AMI with Single CUDA, Amazon Linux 2023), driver 595.112.07, Python 3.11.18 (uv venv) / torch 2.6.0+cu124 / **cuDNN 9.1** (`unset LD_LIBRARY_PATH` — §5.2) / transformers 4.45.1 / numpy 2.4.6, `--strict-env` 통과, dirty=False, warm 모드

| | g4dn.xlarge (T4) | g6.xlarge (L4) |
|---|---|---|
| 하네스 커밋 | `e1ba444` | `29ca685` |
| 규모 | 7모델(calibration·holdout·coverage, Qwen2-1.5B 포함) × 6배치 × 반복 3 = **126행 전부 ok·평형 통과** | ResNet-18·OPT-125m·Wav2Vec2 × 6배치 × 반복 2 계획 → **10행만 ok** (b1~64 반복 1회. b128·반복 2·Wav2Vec2 는 thermal guard 82℃ 로 중단, J6) |
| 소요·비용 | 본측정 3.4시간, 약 $1.8 | 약 1시간, 약 $1 |
| GPU 상태 | 최고 45℃, sw_power_cap, 클럭 975~1590MHz | b16 이상 79~81℃, sw_power_cap, 클럭 1065~1650MHz (최대 2040) |
| C÷A (b≥8) | 0.97~1.02 (중앙값 1.001) | 0.99~1.06 |
| 반복 CV | ≤ 0.44% | (반복 1회) |
| 예측 vs C 오차 (b≥8 평균 \|err\|) | 9.7% | 13.0% |
| calibrate `sustained_correction` | **inconclusive**, k 중앙값 1.027 (0.76~1.26), `k_varies_by_model`, LOO 9.7% → 10.8% (악화) | 표본 미달 (모델 2개, 조건 8개 — 기준 3·10) |

**g4dn 모델별 (b≥8)**: ResNet-18/50 예측 +2~19% 높음(배치 클수록 커짐, compute 과소예측) · OPT-125m/350m −4~+1% · Qwen2-1.5B −9~−19% · T5-small b8 +31%, b≥32 −9~−20% · Wav2Vec2 −8~−14%. 배치 1 은 −32~+60% (`small_batch_not_calibrated`). P90 예측은 실측보다 +40~+110%.

**g6 (L4)**: T4 대비 1.2~2.4배 빠름(최대 b16). **배치를 키우면 처리량이 줄어든다** — ResNet-18 b16 5,058 → b64 4,504, OPT-125m b16 1,293 → b64 1,117 (T4 는 계속 증가). 배치 오름차순 측정이라 온도 누적과 섞여 있다. 예측은 OPT b32·b64 에서 +19~25% (T4 에선 ±1%) — 고온·저클럭이 예측에 반영되지 않은 것으로 보임. 단일 k(중앙값 약 0.93)를 같은 데이터에 적용하면 13% → 약 10%지만 표본 미달·검증 없음이라 **적용하지 않는다**.

**처리량당 비용 (rps per $/h, 단가 g4dn $0.526·g6 $0.805 카탈로그 값)**: b≥8 에서 L4 가 T4 보다 1.1~1.5배 유리, b1 은 T4 가 약 1.2배 유리. p90 지연은 같은 배치에서 L4 가 대략 절반.

**결론 (§1 과 같음)**: 처리량 식은 유효, 처리량 보정 계수는 쓰지 않음, 오차는 예측기(지연 예측)·모델별, L4 장시간 고온은 알려진 한계, 텍스트는 첫 토큰 기준까지만.

**Colab vs AWS (같은 T4, 같은 정의)**: OPT-125m b32 C — Colab v5 470 / g4dn 655 / 예측 647. ResNet-18 b32 — Colab 1,944 / g4dn 2,273 / 예측 2,451. Colab 은 2 vCPU·75~81℃·세션마다 장비가 달라 예측 오차를 25~37% 로 과장했다.

### 3.7 2라운드 본측정 결과 (2026-11-16, 1차) ★

> **2026-11-18 갱신: g7e.2xlarge 측정 완료(564행 전부 ok)·g4dn r2_fix 포함으로 분석을 다시 냈다 → `results/analysis_r2/`(analyze). 아래 표 중 갱신 표시가 있는 것은 6종 기준.** g7e: RTX PRO 6000 Blackwell Server Edition 96GB, Xeon Platinum 8559C 8 vCPU, torch 2.7.1+cu128(g7 과 같은 이유 — `env_pin_mismatch` 564행), 하네스 `2eb1283`, dirty=False, 최고 58℃, 반복 흔들림 중앙값 0.15%·p95 2.1%, 생성 토큰 불일치 0. **예측 대조(compare)는 g7e 가 아직 없다** — Mac `venv-pred` 로 돌려야 한다(§4.1). gr6.4xlarge 는 여전히 미측정.
>
> **1차 결과다.** 빠진 것: g4dn 실패 8조건(명령서 16 으로 재측정 중 → `results/r2_fix/`), gr6.4xlarge(vCPU 할당량 — 팀원 인스턴스와 공유), g7e.2xlarge(us-east-1 capacity 부족, 여러 AZ 실패). 이 셋이 들어오면 분석·일치율을 다시 돌린다(§4.1).

원본: `results/r2/<instance>/*.jsonl`(인스턴스당 94파일), 로그 `results/r2/run_<g>_r2.log`. 1차 분석 출력: `results/analysis_r2_prelim/` — analyze(`best_batch_summary_r2`·`slo_sweep`·`oom_map`·`representative_ca`), `compare/<instance>/`(venv-pred, Mac 에서 5개 병렬 약 30분), `agreement/`.

**측정 환경 (공통)**: us-east-1 온디맨드, AMI `ami-0620a46344caa3def`(Deep Learning Base AMI, AL2023 — 1라운드 `ami-053…` 와 다름), driver 595.112.07, 하네스 `e03d2c7`(15 까지), dirty=False, schema v7, generate eager HF `generate()` 정적 배치. 프로토콜: 모델당 예열 1회 → 실행 첫 조건 워밍업 3·이후 1(15) → 측정 **3회**(g6 만 카나리라 5회), 지속 측정 C 는 대표 조건(b32·입력 256·출력 128 / 이미지 b32·224)만.

| 인스턴스 | GPU (VRAM) | torch | 열 보호 | 측정 시간 (UTC 11/15) | 행 | ok | oom + skipped | error |
|---|---|---|---|---|---|---|---|---|
| g4dn.xlarge | T4 (16GB) | 2.6.0+cu124 | 장치값(96℃) | 17:03–23:24 (6.4h) | 564 | 498 | 29 + 29 | **8** → r2_fix |
| g5.xlarge | A10G (24GB) | 2.6.0+cu124 | 장치값(98℃) | 17:13–22:04 (4.9h) | 564 | 529 | 21 + 14 | 0 |
| g6.xlarge | L4 (24GB) | 2.6.0+cu124 | `--thermal-guard-c 85` | 13:18–22:17 (9.0h, 5회) | 564 | 529 | 21 + 14 | 0 |
| g6e.xlarge | L40S (48GB) | 2.6.0+cu124 | `--thermal-guard-c 88` | 17:20–22:12 (4.9h) | 564 | 554 | 10 + 0 | 0 |
| g7.2xlarge | RTX PRO 4500 Blackwell (32GB) | **2.7.1+cu128** | `--thermal-guard-c 92` | 17:31–21:13 (3.7h) | 564 | 540 | 16 + 8 | 0 |
| g7e.2xlarge | RTX PRO 6000 Blackwell Server Edition (96GB) | **2.7.1+cu128** | `--thermal-guard-c 85` | 11/16 17:02–20:16 (3.2h) | 564 | **564** | 0 + 0 | 0 |
| gr6.4xlarge | L4 | — | — | 미측정 (할당량) | | | | |

- **g7(Blackwell, sm_120)**: torch 2.6.0 은 sm_90 까지만 있어 `no kernel image` → **g7·g7e 만 torch 2.7.1+cu128**, `--strict-env` 없이 측정(행마다 `env_pin_mismatch:torch=2.7.1` 표시). transformers 4.45.1 은 같다. 보고서에 한계로 적는다
- **열 보호 값**: T.Limit 방식 GPU(L4·L40S·Blackwell)는 `현재 온도 + T.Limit 여유` = 동작 한계를 넣었다(L40S 25+63=88, RTX PRO 4500 25+67=92). 하네스 fallback 표(83/85/87℃)와 달라 `thermal_guard_cli_unverified`·`thermal_slowdown_zone` 경고가 나오지만 실제 감속 온도보다 낮았다
- **g4dn error 8행**: Qwen2-1.5B·TinyLlama 출력 512 의 b128(입력 128·256·512)과 b64(입력 512). 호출 72~140초에서 CUDA 이벤트 시계와 `perf_counter` 의 drift(≈14 ppm)가 고정 허용치 1ms 를 넘었다 → 명령서 16(허용치 `max(1ms, 100ppm)`, `--only-params`, 로더 대체)
- **비용(측정 시간만, 대략)**: g4dn $3.4 · g5 $4.9 · g6 $7.2 · g6e $9.1 · g7 $9.4 · g7e $10.8 ≈ **$45** (설정·회수 시간 별도)

**결과 1 — 지속 측정은 더 필요 없다 (대표 조건 C/A)**

| | g4dn | g5 | g6 | g6e | g7 | g7e |
|---|---|---|---|---|---|---|
| C/A 중앙값 (13조건) | 0.999 | 1.000 | 1.002 | 1.006 | 1.001 | 1.004 |
| 범위 | 0.989–1.013 | 0.997–1.008 | 0.992–1.020 | 0.979–1.027 | 0.992–1.037 | 0.993–1.043 |

6개 GPU 모두(g7e 포함, 2026-11-18) **"A 로 충분"**, C 확대 대상 모델 0. 전력 상한(`sw_power_cap`)은 g6e ViT-large(84℃, 클럭 2040→1335MHz, C/A 0.965)와 g7 13개 중 10개(클럭 2370→1755~2130MHz)에서 걸렸지만 처리량 변화는 ±4% 안. 1라운드의 "L4 장시간 고온 하락"은 2라운드 프로토콜(예열·대표 조건)에서는 재현되지 않았다.

**결과 2 — 작은 배치는 CPU(호스트) 한계, 큰 배치는 메모리 대역폭** (출력 토큰당 시간 ms, params 중앙값)

| 모델 | 배치 | g4dn T4 | g5 A10G | g6 L4 | g6e L40S | g7 | g7e |
|---|---|---|---|---|---|---|---|
| Qwen2-1.5B | 1 | 32.2 | 27.5 | 24.3 | 24.1 | 13.8 | 12.9 |
| Qwen2-1.5B | 32 | 50.6 | 28.8 | 39.8 | 25.0 | 16.9 | 13.2 |
| Qwen2-1.5B | 128 | 143.3 | 62.7 | 116.3 | 42.1 | 47.8 | 23.6 |
| TinyLlama-1.1B | 1 | 24.3 | 21.0 | 18.2 | 18.7 | 10.9 | 10.0 |
| T5-3B | 1 | 42.6 | 35.5 | 31.0 | 32.6 | 18.5 | 17.0 |

(2026-11-18 갱신: g7e 열 추가, g4dn Qwen b128 은 r2_fix 재측정이 들어가 132.5 → 143.3 — 1차 값은 출력 512 조건이 빠진 중앙값이었다)

- b1 에서 L40S = L4: eager `generate()` 가 토큰마다 커널을 하나씩 제출해 GPU 가 CPU 를 기다린다
- g7 이 b1 에서 가장 빠른 이유는 **CPU 세대(Xeon 6975P)와 torch 2.7.1 이 섞여 있어 가를 수 없다**. 가르려면 g6 에 torch 2.7.1 을 깔고 Qwen b1 만 재면 된다(약 10분, 미실시)
- b32 이상은 decode 가 메모리 대역폭에 묶여 **g5(A10G 600GB/s) > g6(L4 300GB/s)**. g6e·g7 이 가장 빠르다
- 1.1~1.5B 모델의 b1 토큰당 시간(≈24ms)이 SLO 단계 25ms/token 바로 아래라, 이 단계의 최적 배치는 측정 잡음(최댓값)에 따라 b1↔b8 로 흔들린다. 단계 값 재검토 후보

**결과 3 — 비용 1위 (100만 출력 토큰당, 조건 94개)**

| SLO | g4dn | g5 | g6 | g6e | g7 | g7e |
|---|---|---|---|---|---|---|
| 없음 (94) | 10 | **68** | 1 | 9 | 0 | 6 |
| 25ms/token (81) | 7 | 31 | 2 | 4 | 0 | **37** |
| 50ms/token (81) | 10 | **49** | 0 | 2 | 0 | 20 |
| 100ms/token (81) | 10 | **68** | 0 | 1 | 0 | 2 |
| 이미지 50·100ms (13) | 0 | 0 | 1 | **8** | 0 | 4 |

(2026-11-18 갱신, 6종·r2_fix 포함 — `results/analysis_r2/best_batch_summary_r2.csv`. 1차(5종) 값: 없음 g4dn 10·g5 69·g6 3·g6e 12·g7 0, 25ms/token 7·33·2·22·17. **g7e 가 들어오면서 25ms/token 의 g6e·g7 1위가 거의 전부 g7e 로 옮겨 갔다**)

가격(us-east-1 온디맨드 $/h): g4dn 0.526 · g5 1.006 · g6 0.8048 · g6e 1.861 · gr6.4xlarge 1.5392 · g7.2xlarge 2.52 · g7e.2xlarge 3.3631 (`results/prices_us-east-1_r2.json` 의 null 4종을 2026-11-16 에 채움). **가장 빠른 GPU 가 가장 싸지 않다** — SLO 가 느슨하면 g5, 빡빡하면 g6e·g7. 25ms/token 에서 1.1~1.5B 모델은 g4dn·g5 에 만족 배치가 없다.

**결과 4 — 예측기 대조·일치율** (CloudGPUFit `localPrototype`, venv-pred, compare → agreement)

- 요청 지연 모델별 평균 오차 대략 **5~25%**. prefill 오차가 decode 보다 크다(Qwen·TinyLlama prefill +15~50% 과대). T5-small·base 는 decode 를 계속 약 20% 짧게 예측
- 실측 최대 ÷ 예측 중앙값: 중앙값 g4dn 0.98 · g5 1.05 · g6 1.10 · g6e 1.17 · g7 1.12, p95 1.29~1.59 → 예측기는 **g6e·g7 을 10~17% 빠르게 본다**
- 배치 선택(변형 (가) 예측 P90): SLO 없음 정확 일치 64~73/75, 손실 최대 2.7~20.5% / 25ms/token 정확 일치 19/35~28/48, 손실 최대 50~97%
- 변형 (나) 중앙값×1.05: 25ms/token 정확 일치가 크게 오르지만(g7 26→52/66, g6e 28→40/48) **실측 SLO 위반**이 생긴다(g7 12, g6 9~12). 1.05 는 위 편향보다 작다
- GPU 선택: 1위 일치 SLO 없음 48/75(비용 손실 중앙값 0%, 최대 +26.5%), 25ms/token 25/48(중앙값 +7.3%, 최대 **+199%** — TinyLlama 에서 실측 g6e 대신 예측 g7)
- **예측기 문제 (고치지 않고 예측기 담당에게 전달, D5)**:
  1. GPT-2 계열, 입력+출력 ≥ 640 (9조합 중 5개, 5인스턴스 385행): decode export 가 `cache_len=2048` 에서 실패(`Attempting to broadcast a dimension of length 2049`) → prefill 만 예측(`prefill_fallback`, 통계 제외). cache 기준 길이를 `n_positions`(1024)로 잘라야 할 것으로 보임
  2. MobileNetV2: `MobileNetV2ForImageClassification is not supported yet`(HF FX 추적 미지원) → 인스턴스당 24행 전부 예측 실패

**팀원(지연시간 파트) 보고서와 맞출 것 (2026-11-16 검토, 아직 확인 못 함)**
1. **Qwen 체크포인트** — 팀원 검증은 `Qwen/Qwen2.5-1.5B-Instruct`, 우리 실측은 `Qwen/Qwen2-1.5B`(사용자 결정). 구조는 거의 같지만 다른 모델이다. 보고서 표기는 사용자 결정대로, 일치율 비교 시 어느 체크포인트로 예측했는지 확인
2. **P90** — 제품 `slo.ts` 는 `predicted_p90_ms` 를 쓰는데 팀원 보고서는 대표값(중앙값)만 설명한다. 예측기가 P90 을 계속 내는지 확인 (일치율 변형 (가)/(나) 선택과 연결)
3. **조건 수** — 팀원 표 6-1 은 배치 1·8·16·32·128 로 395개, 우리는 564개(배치 64 추가 — "처리량 추이 확인용으로 추가"라고 보고서에 적는다 — 와 GPT-2 길이 3×3 vs 팀원 2×2). GPT-2 길이 조건 확인
4. **소프트웨어 버전** — 팀원 표 5-1 은 PyTorch 2.13.0·CUDA 13.0 (transformers 4.45.1), 우리 측정·env pin 은 2.6.0+cu124 (g7·g7e 는 2.7.1+cu128). 예측과 실측의 차이 원인이 될 수 있어 보고서 한계로 적는다
5. **측정 방식** — 팀원은 워밍업 3 + 5회 중앙값, 우리는 워밍업 3/1 + 3회(SLO 는 최대값). 두 보고서에 각각 명시
6. 팀원 보고서 자체: 식 3-4 `Crequest = Phour × Treq / 3.6e6` 은 배치 1회 비용이라 요청당이면 B 로 나눠야 한다 · 3.5절 추천에 배치 선택이 없다(처리량 파트의 최적 배치가 들어갈 자리) · 표 3-1 마지막 행 깨짐 · 7.2절(같은 GPU 의 vCPU 차이 ≤ 2.9%)은 우리가 xlarge 만 재는 근거로 인용

**1차 결과의 한계**: g6 은 SLO 판정 최대값을 5회 중에서 골랐다(앞 3회와 차이 p95 0.5%, 최종본은 3회로 맞춘다) · g4dn 8조건 빠짐 · gr6·g7e 없음 · g7 은 torch 버전이 다르다 · 예측기 일치율은 한 예측기 커밋 기준.

### 3.8 인스턴스 추천 결과 (명령서 17, 2026-11-17) ★

입력: `results/r2` + `results/r2_fix`(g4dn 8조건 대체, `superseded_error_rows=8`), 측정 앞 3샘플(`--max-samples 3`, g6 만 5회 중 앞 3회), `prices_us-east-1_r2.json`, 요청량 0.5~100 요청/초 12단계(이미지 10·100·1,000·10,000 장/초). 출력 `results/recommend/` (기본값 = 목표 사용률 0.8, 94조건, 약 37초). **금액은 시간당 기준, 월 환산은 × 720(24 × 30, 제품과 같음) 표시용.**

17 §11 정정(2026-11-17) 두 가지가 들어갔다: **월 환산 730 → 720**(시간당 금액·순위·절감률·구성은 그대로, 월 금액만 × 720/730 — 수정 전 csv 4,044행과 비교해 바뀐 열은 `hours_per_month`·`cost_usd_month`·`single_cost_usd_month` 뿐) · **목표 사용률 `--target-utilization`(기본 0.8, 임의값)** — 대수 = ⌈요청량 ÷ (cap × 0.8)⌉, 운영 배치·T·사용률 표시는 실제 cap 기준(전체 행 최대 사용률 0.79998).

**C. g7e 추가 후 (6종, 2026-11-18) — 지금 `results/recommend/` 의 숫자 (목표 사용률 0.8)** — 아래 A·B 는 5종 시점 기록이다.

| SLO (generate 972건) | 섞는 쪽이 더 싼 건수 | 절감률 중앙값 | 10% 초과 | 최대 | 자주 나온 조합 | 판정 통과 / 경계 | 최저 비용안에 g7e 포함 |
|---|---|---|---|---|---|---|---|
| 25ms/token | 249 | 6.7% | 91 | 26.1% | g4dn+g5 69, g6e+g7e 45, g7+g7e 42 | 206 / 766 | 268 |
| 50ms/token | 336 | 5.1% | 95 | 23.9% | g4dn+g5 114, g5+g7e 62, g5+g6 47 | 559 / 413 | 134 |
| 100ms/token | 309 | 5.0% | 78 | 23.9% | g4dn+g5 170, g5+g6 58, g5+g6e 28 | 860 / 112 | 36 |
| 없음 | 314 | 5.0% | 68 | 23.9% | g4dn+g5 189, g5+g6 51, g5+g7e 26 | — | — |

- 한 종류 1위 (50ms/token, 요청/초 0.5·1·10·100): g4dn 73·63·22·9, g5 3·6·34·53, g6 4·8·7·1, g6e 1·3·11·3, g7e 0·1·7·15. g7 은 0 (25ms/token 의 최저 비용안에 99건 들어간다)
- 이미지 13조건 × 4단계: 50ms 13건·100ms 13건·없음 13건 섞는 쪽이 쌈, 중앙값 9.5~12.1%, 최대 20.7%. 조합 g6+g6e 12, g4dn+g6 6, g4dn+g6e 6. 한 종류 1위(100ms, 10·100·1,000·10,000 장/초): g4dn 13·13·7·1, g6 0·0·3·5, g6e 0·0·1·4, g7e 0·0·2·3
- Qwen2-1.5B [128, 256] 50ms/token 최저 비용안: 0.5·1 g4dn 1 b8 · 2 g4dn 1 b16 · 3 g6 1 b16 · 5 g6 1 b32 ($0.805/h) · 7 g5 1 b32 · 10 g4dn 1 + g5 1 ($1.53/h) · 15 g6e 1 b64 ($1.86/h) · 20 g4dn 1 + g6e 1 ($2.39/h, 한 종류 g5 3대 대비 −20.9%) · 30 **g7e 1** b64 ($3.36/h) · 50 **g6e 1 + g7e 1** ($5.22/h, 분배 36/64%) · 100 **g7e 3** ($10.09/h, $7,264/월)
- 1위와 2위의 시간당 비용 차이(50ms/token): 중앙값 15.1%, 5% 이내 364건·10% 이내 450건 / 972
- `--target-utilization 1.0` (6종): 25ms/token 203·6.7%·66·25.4% / 50ms/token 281·5.0%·70·23.9% / 100ms/token 260·5.0%·67·23.9% / 없음 262·4.9%·69·23.9%
- g7e 는 g7 처럼 torch 2.7.1·8 vCPU·다른 CPU 세대라 측정 조건이 다르다. **명령서 18 의 일치율에는 아직 g7e 가 없다**(대조 CSV 없음) — 예측기가 g7e 를 어떻게 보는지 모른 채 추천에 들어가 있다

**A. §8 참고값 재현 (`--target-utilization 1.0`)** (5종 시점) — 시험 코드(`Claude outputs/recommend_trial/`)와 갈린 곳은 동률 순서 규칙 1건뿐이다.
- 표 (1) Qwen2-1.5B [128, 256] 50ms/token: 종류별 대수·운영 배치 30칸과 섞는 구성 4건 **모두 같음** (월 금액은 720 기준: 예 g5 9대 $9.05/h = $6,519/월)
- 표 (3): **행 단위까지 같음** — generate 972건 중 275건 섞는 쪽이 쌈, 절감률 중앙값 4.8%, 10% 초과 57, 최대 23.9% (최저 비용안·한 종류 최저에는 대수 상한이 없다. `--max-instances` 는 예산 활용안 탐색에만 — §11 정정)
- 표 (2): generate 4단계 **모두 같음**(100 요청/초 g5 53·g6e 15·g4dn 12·g6 1). 이미지 10,000 장/초 1건만 다르다(MobileNetV2 해상도 256): g5 4대 = g6 5대 = $4.024/h 동률 → §4.4 순서(비용 → 종류 수 → **T** → 이름)로 g6. 시험 코드는 순서 규칙이 없어 g5 → 우리 g6 5 vs 참고 g6 4·g5 1

target 1.0 의 섞는 구성 요약(generate 972건): 25ms/token 151건·5.0%·10% 초과 40·최대 34.0% / 50ms/token 275·4.8%·57·23.9% / 100ms/token 261·4.8%·66·23.9% / 없음 262·4.8%·68·23.9%. 판정(통과·경계): 25ms/token 135·837, 50ms/token 416·556, 100ms/token 653·319.

**B. 기본값 (목표 사용률 0.8) — 5종 시점의 숫자 (지금 `results/recommend/` 는 C)**

섞는 구성 (generate, 조건 81 × 요청량 12 = 972건):

| SLO | 섞는 쪽이 더 싼 건수 | 절감률 중앙값 | 10% 초과 | 최대 | 자주 나온 조합 | 판정 통과 / 경계 |
|---|---|---|---|---|---|---|
| 25ms/token | 183 | 6.7% | 61 | 34.0% | g4dn+g5 69, g5+g6 34, g5+g6e 25 | 176 / 796 |
| 50ms/token | 337 | 4.8% | 80 | 23.9% | g4dn+g5 137, g5+g6e 106, g5+g6 51 | 528 / 444 |
| 100ms/token | 307 | 5.0% | 74 | 23.9% | g4dn+g5 193, g5+g6 59, g5+g6e 31 | 853 / 119 |
| 없음 | 311 | 5.0% | 66 | 23.9% | g4dn+g5 210, g5+g6 52, g5+g6e 27 | — |

이미지 13조건 × 4단계 = 52건: 50ms 13건·100ms 14건·없음 13건 섞는 쪽이 쌈, 중앙값 7.5~8.3%, 10% 초과 5, 최대 28.4%(없음 22.1%). 판정 50·100ms 통과 51·경계 1. 자주 나온 조합 g6+g6e 6.

한 종류 1위 (50ms/token, 요청/초 0.1·1·10·100): g4dn 77·63·22·9, g5 1·6·35·58, g6e 0·4·17·13, g6 3·8·7·1 — 요청량이 적으면 SLO 를 만족하는 가장 싼 g4dn, 많으면 g5·g6e. 이미지(100ms, 10·100·1,000·10,000 장/초): g4dn 13·13·8·1, g6 0·0·3·5, g6e 0·0·2·7. 14-B 의 "$/100만 토큰 1위 g5" 는 요청량이 아주 많을 때의 결과다.

Qwen2-1.5B [128, 256] 50ms/token 의 최저 비용안 (0.8): 0.1 요청/초 g4dn 1 ($0.526/h, $379/월) · 3 g6 1 b16 · 5 g6 1 b32 ($0.805/h, 사용률 0.80) · 10 **g4dn 1 + g5 1** ($1.53/h — target 1.0 이면 g5 1대 $1.01) · 15 g6e 1 · 30 g4dn 1 + g5 3 ($3.54/h) · 50 g4dn 1 + g5 5 ($5.56/h) · 100 g5 1 + g6e 5 ($10.31/h, $7,424/월; 한 종류 최저 g5 11대 $11.07/h). target 1.0 보다 대수가 늘어 1위가 바뀌는 칸이 생긴다(10 요청/초: g5 1대는 cap 12.4 × 0.8 = 9.9 < 10).

1위와 2위(다른 구성)의 시간당 비용 차이 (명령서 18 의 동급 기준 근거, `recommend_mix.md`): generate 50ms/token 중앙값 18.2%, 5% 이내 374건·10% 이내 453건 / 972.

**한계**: 요청이 고르게 들어온다는 가정 · 목표 사용률 0.8 은 임의값(18 에서 예측 오차로 다시 확인) · 대기는 `wait×T` 표시뿐(시뮬레이션 없음) · 크기 파일의 가격·RAM 이 비어 있어 xlarge(g7 은 2xlarge)만 후보 · 구간표의 섞기 허용 열은 대수가 정수라 요청량에 따라 톱니처럼 자주 바뀐다(구간 경계는 1% 눈금의 '약') · 실측 곡선 그대로(여유 배수 1.0) — 여유 배수·동급 기준은 명령서 18.

### 3.9 추천 일치율 — 예측 곡선으로 고른 구성을 실측으로 평가 (명령서 18, 2026-11-17) ★

> **2026-11-18 갱신 — 6종(g7e 포함).** g7e 대조 CSV(`results/analysis_r2_prelim/compare/g7e.2xlarge/`, 예측기 `c153bb2` — 다른 5종과 같은 커밋)가 이미 있어 그대로 다시 돌렸다 → `results/recommend_agreement/`. 아래 "기본 경로" 표 이하는 **5종 시점 기록**이다.
>
> | 지연 판정 · 목표 사용률 | 넘침 (/2,448) | 심한 넘침 (u_m > 1.5) | 넘치지 않은 칸의 비용 차이 평균 · p90 |
> |---|---|---|---|
> | 중앙값 × 1.0 · 1.0 | 724 (29.6%) | 136 | +7.7% · +31% |
> | **중앙값 × 1.0 · 0.8** | **353 (14.4%)** | 39 | +3.2% · +23% |
> | 중앙값 × 1.2 · 0.8 | 274 (11.2%) | 37 | +8.5% · +40% |
> | 중앙값 × 1.0 · 0.7 | 211 (8.6%) | 21 | +1.8% · +25% |
> | P90 · 0.8 | 152 (6.2%) | 11 | +11.7% · +53% |
> | P90 · 0.7 | 72 (2.9%) | 6 | +9.9% · +52% |
>
> - **g7e 가 넘침의 주원인이 됐다**: 중앙값×1.0·0.8 의 353건 중 원인 종류 g7e 219 · g6 85 · g6e 20 · g7 19 · g4dn 7 · g5 3. g7e 는 SLO 경계 갈림 125 + 같은 배치 처리량 과대 94 — 다른 GPU 와 달리 **처리량 자체를 과대 예측**하는 몫이 크다. 대조 CSV 의 실측 중앙값 ÷ 예측 중앙값(중앙값): g4dn 0.99 · g5 1.05 · g6 1.09 · g6e 1.16 · g7 1.12 · **g7e 1.20** (p90 1.39)
> - 원인 전체: SLO 경계 갈림 243 · 처리량 과대 110 (5종 때 266·17). 모델: T5-3B 154 · TinyLlama 77 · Qwen 45 · GPT-2 XL 40 · T5-base 36. 예측 cap ÷ 실측 cap 중앙값 1.63·p90 2.22
> - **P90 판정의 비용이 크게 줄었다** (넘치지 않은 칸 평균 +69% → +12%): 5종일 때 P90 이 보수적으로 고르면 비싼 구성밖에 없었는데, g7e 가 들어와 보수적이면서 덜 비싼 선택지가 생겼다
> - 동급(중앙값×1.0·0.8): 5% 54.5% (종류 62.4%) · 10% 56.7% (68.6%) · 20% 60.7% (78.3%), 묶음 평균 1.6·2.5·4.8개
> - 목표 사용률 0.8 의 근거(예측 편향)도 g7e 를 넣으면 "10~17%" 가 아니라 **"10~20%"** 다 (1/1.2 ≈ 0.83)

입력: 실측 = `results/r2` + `r2_fix` jsonl(앞 3샘플), 예측 = 대조 CSV `results/analysis_r2_prelim/compare/*/compare_*.csv`(agreement 의 제외 규칙), `prices_us-east-1_r2.json`. 94조건 중 **75조건** 사용(5종 모두 후보) — 뺀 19조건: `prefill_fallback` 15(GPT-2 계열 입력+출력 ≥ 640), 예측 실패 4(MobileNetV2). 단계 25·50·100ms/token·이미지 50·100ms(SLO 없음은 평가 안 함) × 요청량 기본 → 격자 한 칸에 **2,448칸**, 격자 24칸(P90 × target 4 + 중앙값 × margin 5 × target 4). 출력 `results/recommend_agreement/` (약 7초).

**대조 CSV 가 낡았다 (트랩 I)**: g4dn 8점(r2_fix 로 대체된 Qwen·TinyLlama 출력 512 조건)은 CSV 에 실측 error 로 남아 있어 agreement 규칙이 **예측까지** 뺐다. 실측 곡선에는 들어 있다. compare 를 r2_fix 포함으로 다시 돌리면 들어온다.

**§8 참고값 재현 (시험용 경로 `--measured-from-compare --max-samples 0`)** — 표 (1) 24칸 전부(넘침·0.9<u≤1·구성 일치·비용 차이 중앙값·p90·최대) **같음**. 표 (2) 넘침 건수·u_m 최대 전부 같음, 짝수 개 중앙값 3칸만 0.01 차(시험 코드 = 위쪽 가운데 값, 여기 = 두 값 평균: 이미지 1.06→1.05, 1.2·0.8 의 50ms/token 1.16→1.15·100ms/token 1.13→1.12). 표 (3) 시험 코드 규칙(쓸 수 있는 최대 배치)으로 262/23 같음, 명령서 §4.3 규칙(용량 배치)으로는 263/22. 원인 종류 g6 97·g6e 89·g7 78·g5 14·g4dn 7, 비율 중앙값 1.64·p90 2.18 같음.

**기본 경로 (jsonl, 앞 3샘플) — 격자 요약** (실측 불가·추천 불가·SLO 위반은 전 칸 0 → 실패 = 넘침)

| 변형 | margin | target 1.0 | target 0.9 | target 0.8 | target 0.7 |
|---|---|---|---|---|---|
| (가) P90 | — | 349 · +66% | 206 · +65% | **82 · +66%** | **17 · +67%** |
| (나) 중앙값 | 1.0 | 624 · +1.8% | 425 · +1.4% | **283 · +1.1%** | **188 · +1.4%** |
| (나) | 1.05 | 610 · +3.8% | 403 · +3.3% | 250 · +3.0% | **175 · +3.1%** |
| (나) | 1.1 | 598 · +5.5% | 381 · +4.6% | 222 · +4.4% | **157 · +4.4%** |
| (나) | 1.2 | 546 · +9.7% | 327 · +8.4% | 181 · +8.3% | **132 · +8.6%** |
| (나) | 1.3 | 493 · +28.7% | 312 · +28.3% | 167 · +27.8% | **113 · +28.2%** |

셀 = 넘침 건수(/2,448) · 비용 차이 **평균**(중앙값은 전 칸 0%; p90 은 중앙값×1.0 23~26%, P90 100~103%; 최대 P90 +2,014%). 굵게 = 지배당하지 않는 칸(실패도 비용도 다른 칸보다 나쁘지 않은 칸). **실패 0 인 조합은 없다** — 가장 적은 것은 P90·target 0.7 의 17건(0.7%, 비용 평균 +67%), 중앙값 계열에서는 ×1.3·0.7 의 113건(4.6%, +28%).

- **SLO 단계별 (중앙값×1.0·target 0.8)**: 25ms/token 114 (u_m 중앙값 1.26, 최대 7.60) · 50ms/token 88 (1.17, 1.56) · 100ms/token 81 (1.13, 1.58) · 이미지 0. P90·0.8: 9 · 12 · 61 · 0 — P90 은 100ms/token 에 넘침이 남는다
- **원인 (중앙값×1.0·0.8, 283건)**: SLO 경계에서 배치가 갈림 266 · 같은 배치의 처리량 과대 예측 17. 원인 종류 g6 94 · g6e 89 · g7 78 · g5 14 · g4dn 8, 예측 cap ÷ 실측 cap 중앙값 1.65·p90 2.17. 몰리는 곳: g7·g6 의 25ms/token(62·48), g6e 의 50·100ms/token(47·39). 모델: T5-3B 128, TinyLlama 51, GPT-2 XL 37, Qwen 33
- **P90 은 처리량 과대 쪽**: P90·target 1.0 의 349건 중 280건이 같은 배치 처리량 과대(경계 갈림 69). 대신 비용이 크다 — P90·0.8 에서 비용 차이 ≥ +100% 가 266칸, 그중 264칸이 25ms/token(Qwen 입력 512·T5-3B 에서 중앙값 +1,000~1,700%)
- **여유 배수를 키웠는데 실패로 바뀐 칸이 있다 (§7-3, 단조라고 가정하지 않는다)**: 같은 (조건·단계·요청량·target)에서 margin 1.0→1.05 43칸, 1.05→1.1 26, 1.1→1.2 54, 1.2→1.3 57. 둘 다 넘침인데 u_m 이 커진 칸 193. 배수가 쓸 수 있는 배치를 줄이면 예측 추천이 다른 종류로 옮겨 가 그 종류에서 넘친다 (예: Qwen [128, 128] 50ms/token 30 요청/초 target 0.9, ×1.1 정상 → ×1.2 넘침 u_m 1.007)
- **비용 차이 음수(예측이 더 싸게 고름)**: 전 격자에서 넘침 6,408·여유 부족 5,555칸뿐, 정상 칸에는 없다
- **동급 기준 (중앙값×1.0·0.8)**: 실측 최적 구성이 예측 동급 묶음 안에 든 비율 5% 54.2%(묶음 평균 2.41개) · 10% 56.3%(4.01) · 20% 60.1%(7.42). 종류 집합 기준 67.6% · 73.1% · 81.7%. P90·0.8 은 47.1 · 48.2 · 50.4%
- **운영 배치 일치 (실패 칸 제외)**: 중앙값×1.0·0.8 74.3%(종류 단위 77.5%), P90·0.8 74.0%. 판정 교차(예측→실측, 중앙값×1.0·0.8): 통과→통과 1,057 · 통과→경계 109 · 경계→통과 117 · 경계→경계 882

**한계**: 예측은 한 예측기 커밋 기준의 대조 CSV 다(g4dn 8점 누락) · 섞기 최대 2종·요청 균일 가정은 17 과 같다 · 표는 관찰이다 — "예측 곡선으로 고른 구성이 실측에서 모자랐다" 이지 원인을 예측기 탓으로 단정하지 않는다 · 권장값은 정하지 않았다(§4.1-7 사용자 결정 대기).

---

## 4. 앞으로 할 일 (우선순위 순)

### 4.1 지금 할 일 (2026-11-16, 2라운드 — 2026-11-18 갱신)
0. **(2026-11-18) g7e 반영 완료** — 측정 564행 전부 ok, analyze(`results/analysis_r2/`)·추천(`results/recommend/`)·추천 일치율(`results/recommend_agreement/`)을 6종으로 다시 냈다(§3.7 갱신 표시·§3.8 C·§3.9 머리). 남은 것: **g4dn compare 를 r2_fix 포함으로 다시**(대조 CSV 에 8점이 error 로 남음), **14-B agreement 를 6종으로 다시**(`results/analysis_r2_prelim/agreement/` 는 5종), gr6.4xlarge 측정, 예측기 담당에게 g7e 과소예측(실측/예측 1.20) 전달
1. **g4dn 8조건 재측정 회수** — `results/r2_fix/g4dn.xlarge/` (명령서 16, §5.5). 회수 후 g4dn 종료
2. **gr6.4xlarge** (vCPU 16 — 팀원 인스턴스가 끝나면), **g7e.2xlarge** (capacity — 서브넷 "기본 설정 없음"으로 재시도, 안 되면 g7e.4xlarge 를 같은 GPU 근거(팀원 보고서 7.2절)와 함께 검토). g7e 는 torch 2.7.1+cu128
3. **최종 분석** — `--results "results/r2/*/*.jsonl" "results/r2_fix/*/*.jsonl"`, g6 은 측정 3회로 맞춘다(방법 미정: 분석에서 앞 3샘플만 쓰는 옵션 또는 파생 파일). compare(venv-pred, Mac 터미널에서 `python -u`) → agreement
4. **예측기 담당에게 전달** — §3.7 결과 4 의 GPT-2 decode export·MobileNetV2 미지원, 인스턴스별 편향(g6e·g7 과소예측)
5. (선택) g7 의 b1 속도가 CPU 때문인지 torch 2.7.1 때문인지 — g6 + torch 2.7.1 로 Qwen b1 만
6. **추천 로직 — 2026-11-17 결정, 명령서 [`task/17-instance-recommendation.md`](task/17-instance-recommendation.md) ✅ 구현 (§3.8, 실행법 §5.6 끝).** 남은 것: `results/instance_sizes_us-east-1.json` 의 가격·RAM 을 사용자가 채운다 → 크기 후보로 다시 돌린다. 명령서 18(일치율)도 ✅ (아래 7). 원래 결정: SLO·VRAM 을 조건으로 비용 최소(요청량 → 대수·운영 배치. 계산 기준은 시간당 비용, 월 환산은 표시용 — 제품 화면은 버튼으로 시간당/월 전환), 섞는 구성 최대 2종, 최저 비용안 + 예산 활용안, 판정은 처리 시간 T·대기 포함 2T 는 표시만. 결정 근거·실측 사전 계산: Notion `졸업작품/최종/인스턴스 추천 로직`, 시험 코드 `cloudwave/Claude outputs/recommend_trial/`. 여유 배수·동급 기준 숫자는 명령서 18(예측 곡선 일치율)에서 정한다
7. **명령서 [`task/18-recommendation-agreement.md`](task/18-recommendation-agreement.md) 작성됨(미구현, 2026-11-17).** 예측 곡선으로 고른 구성을 실측 곡선으로 평가해 여유 배수·목표 사용률·동급 기준의 근거를 낸다. 사전 계산(`Claude outputs/recommend_trial/agree_trial.py`): 예측 중앙값·여유 1.0·목표 0.8 에서 2,448칸 중 285칸이 실측 기준 용량 부족 — 목표 사용률 0.8 만으로는 넘침이 없어지지 않는다(SLO 경계에서 쓸 수 있는 배치가 갈리는 것이 주원인)

7. **추천 정책 값 정하기 (사용자) — 명령서 [`task/18-recommendation-agreement.md`](task/18-recommendation-agreement.md) ✅ 구현, 결과 §3.9.** 여유 배수·목표 사용률·동급 기준의 후보별 실패 건수와 비용 차이가 `results/recommend_agreement/recommend_agreement.md` 에 있다. 실패 0 인 조합은 없다. 정한 뒤 17 의 기본값(`selection.TARGET_UTILIZATION`·`SIMILAR_PCT`)과 제품 제안에 반영. 그 전에 compare 를 r2_fix 포함으로 다시 돌리면 g4dn 8점 예측이 들어온다(§3.9 트랩 I)

### 4.1a 이전 할 일 (2026-11-09, 1라운드)
1. **팀 공유** — 예측기 담당(BoSeok Kang): §3.5-10. 제품 담당(kyj2001): §3.5-11, D-12c(generate) 결정 요청
2. **발표·보고서 (P7)** — Colab vs AWS, T4 vs L4 처리량 곡선·최적 배치(L4 는 b16 근처), 예측 vs 실측 표, 처리량당 비용, "보정 불필요" 결론과 근거(LOO)
3. AWS 정리 — 인스턴스·EBS 볼륨이 남아 있지 않은지 콘솔 확인 (중지 상태도 디스크 요금)

### 4.2 완료
P0(T4 재대조) · P1(05) · P2(10) · P3(I2) · 11 · 12 · N1(Colab 스모크 v5, 10/29) · N2 · P4(g4dn 전체, g6 부분) · P5(g4dn calibrate → inconclusive). **P6(제품 연결)은 보정 불필요로 하지 않는다.** 아래 N1~P6 은 기록으로 남긴 원래 계획이다.

### 4.3 미결 과제 (하지 않은 것 — 필요해지면)
- **generate 검증 (D-12c, 가장 가치 큼).** 제품은 텍스트 모델을 generate(prefill + 128토큰 디코딩)로 예측하는데 하네스는 첫 토큰까지만 잰다 → 제품 화면의 텍스트 처리량은 미검증. 하려면: generate 워크로드(프롬프트 128, `max_new_tokens=128` 고정 = `min_new_tokens`, KV 캐시 켬)를 예측기 `generate_request_e2e` 정의에 맞춰 추가(명령서 1개), 지표는 요청 전체 median·생성 토큰/초·TTFT. GPU 1~2시간/타깃. 범위는 "단일 스트림, HF generate 기준"(vLLM 등 서빙 엔진과 다름). 팀 결정 후 진행
- **L4 재측정 (보정 계수 근거 확보용, 우선순위 낮음).** 조건: L4 용 thermal guard 기준 결정(J6), 모델 사이 쿨다운, `--batch-order desc` 도 재서 배치 효과와 온도 누적 분리, 모델 3개 이상·반복 2 이상, g6 `insufficient capacity` 시 다른 AZ. 근본 해결은 예측기 쪽(데워진 상태의 L4 프로파일)이라 사후 k 보다 그쪽을 권한다
- **다음 측정 라운드 (13).** g6(L4) 전체 재측정 → g5(A10G) 측정. g6 은 `--thermal-guard-c` 로 guard 를 정하고 시작 전 `nvidia-smi -q -d TEMPERATURE` 출력을 저장. 분석: `python -m analysis.analyze --results "results/g4dn.xlarge/*.jsonl" "results/g6.xlarge/*.jsonl" --slo-p90-ms 50 --prices <가격 파일> [--vram-requirements <json>]` → 조건별 md 의 `## 8. 최적 배치` + `best_batch_summary.{md,csv}`. 표의 `▼ 하락` 은 포화가 아니라 배치를 키웠는데 처리량이 줄어든 것(원인 단정 금지). 다음은 명령서 14(큐잉 시뮬레이션, C).
- **BERT(text_encoder) — 2026-11-09 측정 가능하게 바꿈, GPU 측정은 아직.** 제품(`runtime_adapter`)은 거부하지만 예측기(`predict_runtime`)는 예측한다(g4dn 24조건 전부 ok 확인, BERT-Base 는 예측기 P90 보정 모델에도 있다). 새 role `predictor_check`(실측 + 예측기 직접 대조, calibrate 의 k 풀에는 안 들어감)와 `param_grid`(`seq_len` 64·128·256·512)로 카탈로그에 넣었다.
  - dry-run 실패 원인 2곳(transformers 4.45.1): `warn_if_padding_and_no_attention_mask`(pad 경고), `_prepare_4d_attention_mask_for_sdpa`(마스크 전부 1 검사). `run_measure._meta_safe_data_dependent_checks` 가 **meta 에서만** 우회한다. GPU 에서는 두 검사가 forward 마다 호스트 동기화를 일으키며 실측에 그대로 포함된다(입력은 예측기와 같이 input_ids 만, M1)
  - 결과 파일: `results/<instance>/google-bert--bert-base-uncased__seq_len-<L>.jsonl`. compare 는 `model [seq_len=L]` 로 표시하고 params 가 있는 행이 있을 때만 csv 에 `params` 열을 만든다. analyze 는 같은 모델의 params 가 여럿일 때만 파일명에 붙인다 → 기존 결과·R1 기준선은 타임스탬프 외 동일(2026-11-09 확인)
  - 실행: `python -m measure.run_plan --only google-bert/bert-base-uncased` (4길이 × 6배치 × 반복 3 = 72조건, g4dn 기준 약 2시간. 줄이려면 `--batch-sizes 1,8,32,64`)
  - 다음: 제품 담당에게 text_encoder 를 막은 이유 확인, 팀원 BERT-Base 실측과 대조
- g5(A10G)·g6e(L40S) 미측정 — C÷A≈1 이 T4·L4 에서 확인돼 우선순위 낮음

### N1. Colab 스모크 — 11 §11.2 + 12 §8.2 (약 20분, AWS 전에 반드시)
`pip install -r requirements-measure.lock.txt` 후 런타임 재시작(torch 2.6.0+cu124). 그 뒤:
```bash
python -m measure.harness                                          # env 새 필드(None 목록)·임계값 출처
python -m measure.run_plan --only microsoft/resnet-18 --batch-sizes 8,32 --repeats 3 --instance-type colab-t4 --force --out-dir results/colab-t4-v5
python -m measure.run_plan --only facebook/opt-125m   --batch-sizes 1,32 --repeats 3 --instance-type colab-t4 --force --out-dir results/colab-t4-v5   # 12 반영 후: 출력 바이트 batch×50272×2, workload_definition v6
python -m measure.run_plan --only google-t5/t5-small  --batch-sizes 1,32 --repeats 3 --instance-type colab-t4 --force --out-dir results/colab-t4-v5   # 출력 바이트 batch×32128×2
python -m measure.run_plan --only facebook/wav2vec2-base-960h --batch-sizes 1,32 --repeats 3 --instance-type colab-t4 --force --out-dir results/colab-t4-v5  # 05 §6.2 G1~G4 (출력 길이 99, CPU 잔존 파라미터 없음)
```
확인: 전 조건 ok, 모든 행에 `burn_in`·`steady_check`·새 env 필드, OPT b1 의 `tail_cv` 경고가 `py_warning:` 으로 남는지, 두 번째 모델의 예열이 첫 모델보다 짧은지, `condition_start_temp_c` 분포·C 반복 CV(5% 초과 조건은 원인). 보고 항목은 11 §14·12 §11.

### N2. AWS 사전 준비 (승인 후)
- 팀 승인(§3.5-1, 비용 $12.6+30%). **vCPU 할당량(G 계열) 확인이 먼저**, g4dn 1대로 10분 시험(모델 1 × 배치 2) → 본측정
- **모든 인스턴스를 같은 AMI ID 로** — Python 3.11, torch 2.6.0+cu124 이 도는 드라이버(CUDA 12.4 이상). `--strict-env` 를 켠다. AMI ID 는 이 문서에 적는다(아직 없음)
- 미결정: env pin 의 numpy (J4)

### P4. AWS 본측정 (11 §12 + 12 §7)
| 인스턴스 | 조건 수 (6모델 × 6배치 × 반복 3) | 시간 | 단가 | 비용 |
|---|---|---|---|---|
| g4dn.xlarge (T4) | 108 | 약 3시간 | $0.526/h | 약 $1.6 |
| g5.xlarge (A10G) | 108 | 약 3시간 | $1.006/h | 약 $3.0 |
| g6.xlarge (L4) | 108 | 약 3시간 | $0.805/h | 약 $2.4 |
| g6e.xlarge (L40S) | 108 | 약 3시간 | $1.861/h | 약 $5.6 |
| 합계 | 432 | **약 12시간** | | **약 $12.6** (+ 준비·연장 여유 30%) |

- 단가는 `CloudGPUFit/orchestrator/instance_catalog.example.json` 값이다 — 실제 가격을 재확인한다
- 인스턴스에서: `pip install -r requirements-measure.lock.txt` → `python -m measure.harness` → `python -m measure.run_plan --roles calibration,holdout,coverage --strict-env` (warm 모드 기본, IMDSv2 로 인스턴스 타입 자동 감지, 결과 `results/<instance>/`)
- **GPU 켜기 전 노트북에서 `--dry-run` 필수**. 결과 jsonl 을 노트북으로 가져와 compare/analyze/calibrate 실행

### P5. 07 2차 — 직접 보정 계수 판정 (코드 무수정, 인자만)
- 예측 json 은 `venv-pred` 로: `../venv-pred/bin/python -m analysis.compare --results "results/g4dn.xlarge/*.jsonl" --target g4dn.xlarge` (타깃마다)
- `python -m analysis.calibrate --results "results/g4dn.xlarge/*.jsonl,results/g5.xlarge/*.jsonl,..." --predictions "results/predictions_g4dn.xlarge.json,..."` (`results/*/*.jsonl` 금지 — I7)
- 보는 것: 타깃별 `sustained_correction`(status `apply|no_correction|inconclusive|insufficient`, value, small 구간 플래그, LOO 오차율, `software_fp`). **AWS 타깃(카탈로그에 있는 인스턴스)·같은 software_fp·warm·평형 통과 행으로만** 만든다. 텍스트 k 는 prefill(첫 토큰) 기준(J2)
- 구 방식 가설 1·2 는 "참고". 기각 시 fallback 은 표(`table_by_*`)

### P6. 제품 연결 (CloudGPUFit 쪽 — **팀 합의 필요, 이 저장소 범위 밖**)
- 아티팩트를 `eager_runtime/targets/<instance>/` 에 두고 예측 **후** 곱하기 (P90 계수와 같은 패턴). **텍스트는 제품이 generate 기본이라 정의 정리가 먼저(D-12c)**
- `runtime_adapter.py` 의 빌린 프로파일(vCPU 배율) 재계산 경로에도 같은 계수가 적용돼야 함
- `slo.ts`/`ranking.ts` 가 C(지속)를 쓰게 하고 필드 이름에 정의 표시. 처리량당 비용·SLO 필요 대수는 `aws_pricing.py` 와 연결
- 보간 규칙(아티팩트 `interpolation_rule`)의 적용 코드는 제품 쪽 구현

### P7. 발표·보고서 산출물
배치별 곡선, 스로틀링 시계열(전력 한도 vs 온도), 대조 리포트(오차율 평균±표준편차), 처리량당 비용 표, 직접 보정 계수 판정과 LOO 결과 (README §9)

---

## 5. 작업 방법

### 5.1 작업 흐름 (지금까지의 방식)
1. 설계/수정 사항을 **명령서**(`task/NN-*.md`)로 쓴다 — IN/OUT, 원칙, 규격표, 트랩, 인수기준, 하지 말 것, 완료 보고 형식
2. 코딩 에이전트가 명령서대로 구현
3. **완료 보고** 필수 4항목: 인수기준별 결과 / 실제로 걸린 트랩 / 예측기에서 발견한 불일치(고치지 말고 목록) / 명령서에 대한 이견
4. 검토 후 다음 명령서. 공통 파일을 바꿔야 하면 먼저 보고

### 5.2 환경
- **노트북(Mac, NVIDIA GPU 없음)**: `--dry-run`, compare(예측기, CPU 전용), analyze, calibrate. 저장소 루트에서 `../venv/bin/python -m ...`
  - compare 전 1회: venv의 `torch/lib/libomp.dylib`를 `/opt/homebrew/opt/libomp/lib/libomp.dylib` 심볼릭 링크로 교체해야 한다 (I8, 2026-10-06 적용됨)
- **공식 예측 json 은 `venv-pred`** (12, D-12b): Python 3.11 / torch 2.6.0 CPU / transformers 4.45.1 / `lightgbm>=4,<5`(설치된 버전은 기록만; 2026-10-29 기준 lightgbm 4.7.0, numpy 2.4.6, pandas 3.1.0, torchvision 0.21.0). 만드는 법: `brew install python@3.11` → `python3.11 -m venv ../venv-pred` → `../venv-pred/bin/pip install torch==2.6.0 torchvision==0.21.0 transformers==4.45.1 "lightgbm>=4,<5" pandas numpy scipy scikit-learn` (**torchvision 필수** — 예측기 `fxgraph_reduction_v2` 가 import). 예측: `../venv-pred/bin/python -m analysis.compare --results ... --target <인스턴스>`. 원본 `../CloudGPUFit/orchestrator/eager_runtime` 을 그대로 쓴다(B1 해결, `/tmp/cgf_fixed` 삭제). `venv-pred` 와 Mac venv(torch 2.14)의 예측 값은 일치(차이 0)
- **GPU**: Colab T4(`--instance-type colab-t4 --force`; 11 부터 pin 은 Python 3.11 / torch 2.6.0+cu124 이므로 Colab 첫 셀에서 `pip install -r requirements-measure.lock.txt` 후 런타임 재시작) 또는 AWS g4dn/g5/g6/g6e(같은 AMI)
- 의존성: `transformers==4.45.1` 고정(예측기 `requirements-runtime.txt`와 일치해야 M1 성립). torch 버전은 D-11a 로 **pin**(`measure/env_pin.json`, 불일치는 행 warning `env_pin_mismatch:*`, `--strict-env` 면 종료)

### 5.2a AWS 측정 절차와 함정 (2026-11 실제로 한 것)
1. 콘솔: 인스턴스 유형, AMI `ami-053b4d546beb23324`, 키 `lwr_throughput`(로컬 `cloudwave/aws/`), 보안 그룹 `lwr-sg`(SSH 는 **내 IP** — 네트워크가 바뀌면 인바운드 규칙을 다시 "내 IP" 로), 스토리지 100GiB, **온디맨드**. 사용자 이름 `ec2-user`(Amazon Linux, 패키지는 `dnf`)
2. 코드 올리기: 저장소가 private 이라 clone 대신 Mac 에서 `rsync -av -e "ssh -i aws/lwr_throughput.pem" --exclude 'results/' --exclude '__pycache__/' --exclude 'task/' script/ ec2-user@<IP>:~/throughput/` → EC2 에서 `git checkout -- results` (안 하면 추적 파일 삭제로 dirty=True)
3. 환경: `curl -LsSf https://astral.sh/uv/install.sh | sh` → `export PATH="$HOME/.local/bin:$PATH"` → `uv venv -p 3.11 --seed .venv` → `pip install -r requirements-measure.lock.txt` → **`echo 'unset LD_LIBRARY_PATH' >> .venv/bin/activate`** (AMI 의 `/usr/local/cuda` 경로 때문에 시스템 cuDNN 9.2 가 먼저 잡힘 → torch 동봉 9.1 을 쓰게 함. `torch.backends.cudnn.version()` 이 90100 인지 확인)
4. `python -m measure.harness` 로 `instance_type`·AMI 자동 감지 확인 → 시험 실행(`--repeats 1 --out-dir results/trial`) → 본측정
5. 본측정은 tmux 안에서: `tmux new -s main` 을 **따로 입력**한 뒤(여러 줄을 한 번에 붙이면 나머지가 tmux 밖에서 실행됨) `python -m measure.run_plan ... --strict-env 2>&1 | tee ~/run_<target>.log; sudo shutdown -h +10` (끝나면 자동 **중지**, 디스크 유지). 출력은 버퍼링돼 화면이 비어 보여도 `results/<target>/*.jsonl` 줄 수로 진행 확인
6. 회수: Mac 에서 `scp -r ec2-user@<IP>:~/throughput/results/<target> script/results/` → 인스턴스 **종료**
7. 재시작이 `insufficient capacity` 면(AZ 에 GPU 자리 없음) **인스턴스 유형을 t3.medium 으로 바꿔 켠 뒤** 파일만 회수 (G 계열 vCPU 할당량도 안 씀)
8. g4dn 7모델 본측정 3.4시간. 조건당 약 1~3분(평형 판정 연장 포함)
9. 일부 조건만 `status=error` 로 끝났으면 **원본 jsonl 은 두고** 그 조건만 `--only-params` 로 다시 재서 `results/r2_fix/<인스턴스>/` 에 받는다(§5.5). 분석에는 둘 다 넘기면 로더가 error 행을 뺀다
10. **2라운드에서 추가로 알게 된 것 (2026-11-15~16)**
   - AMI: 2라운드는 `ami-0620a46344caa3def` (같은 DLAMI 의 새 버전, driver 595.112.07 동일). 콘솔에서 고른 AMI 의 실제 ID 는 행의 `ec2_ami_id` 로 확인한다
   - **Blackwell(g7·g7e, sm_120)**: lock 의 torch 2.6.0+cu124 로는 `no kernel image is available`. 환경 설정 끝에 `pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu128` → `torch.cuda.get_arch_list()` 에 `sm_120`, fp16 행렬곱 확인 → 본측정은 **`--strict-env` 없이** (행에 `env_pin_mismatch` 가 남는다). 이름 조회(`get_device_name`)는 2.6 에서도 되므로 반드시 실제 연산으로 확인
   - **열 보호 값**: 시작 전 `nvidia-smi -q -d TEMPERATURE`. `GPU Shutdown Temp` 가 숫자(T4 96, A10G 98)면 `--thermal-guard-c` 를 주지 않는다(장치값 − 여유). `T.Limit` 방식(L4·L40S·Blackwell)이면 **현재 온도 + `GPU T.Limit Temp`** = 동작 한계를 준다 (L4 85, L40S 88, RTX PRO 4500 92)
   - **capacity**: `Insufficient capacity` 는 그 AZ 에 자리가 없다는 뜻(할당량과 무관). 네트워크 설정 → 서브넷을 다른 AZ 또는 "기본 설정 없음". 오류 메시지가 자리 있는 AZ **ID**(`use1-az2` 등)를 알려주는데 콘솔의 AZ 이름(us-east-1a…)과 계정마다 대응이 다르다 — VPC → 서브넷의 "가용 영역 ID" 열로 찾는다. g7e.2xlarge 는 11/16 새벽·낮 모두 실패
   - **vCPU 할당량 32 는 팀 계정 공용**이다. 띄우기 전에 실행 중인 G 인스턴스 vCPU 합을 확인 (xlarge 4, 2xlarge 8, 4xlarge 16)
   - tmux 안에서 붙여넣은 명령은 **Enter 를 눌러야** 시작한다(g6 카나리 45분 지연). 시작 직후 `ps aux | grep run_plan | grep -v grep` 으로 확인
   - 회수: 중지된 인스턴스는 퍼블릭 IP 가 바뀐다. zsh 에서는 원격 와일드카드를 따옴표로 — `scp -i aws/lwr_throughput.pem 'ec2-user@<IP>:~/run_*_r2.log' script/results/r2/`. 결과는 `results/r2/<target>/` 으로
   - 재측정용 인스턴스는 **종료하지 말고 중지**해 두면 `.venv` 가 남아 rsync 만 다시 하면 된다
   - compare(예측기 호출)는 Mac 터미널에서 `../venv-pred/bin/python -u -m analysis.compare ...` — `-u` 가 없으면 진행 줄이 버퍼링돼 로그가 비어 보인다. 5개 병렬이면 CPU 5코어 100%·약 30분(`renice +20` 으로 양보 가능)

### 5.3 명령 모음 (전부 저장소 루트에서 `python -m`)

```bash
# 카탈로그 검증 (네트워크 안 씀, 단 torch/transformers import는 함)
python -m common.catalog --check

# GPU 스모크 (GPU에서만)
python -m measure.harness

# 공식 예측 + 대조 (12) — 예측기를 부르는 건 venv-pred 로
../venv-pred/bin/python -m analysis.compare --results "results/g4dn.xlarge/*.jsonl" --target g4dn.xlarge

# 노트북 dry-run (GPU 켜기 전 필수)
python -m measure.run_plan --roles calibration,holdout,coverage --dry-run
python -m measure.run_plan --roles predictor_check --dry-run   # BERT 4길이 (2026-11-09)
python -m measure.run_measure --model microsoft/resnet-18 --out results/x.jsonl --dry-run

# 측정 환경 설치 (Colab 첫 셀 / AWS 인스턴스, 명령서 11 §5.1) — 설치 후 런타임 재시작
pip install -r requirements-measure.lock.txt

# GPU 측정 — 모델마다 run_measure 를 따로 부르지 말고 run_plan 을 쓴다 (11 F9: 대기 온도가 앞 모델 열로 잡힘)
python -m measure.run_plan --roles calibration,holdout,coverage            # 카탈로그 기반 일괄 (11부터 warm 모드 기본)
#   [--thermal-guard-c 85]  # 13: guard 온도 직접 지정 (run_measure 도 동일)
python -m measure.run_measure --model microsoft/resnet-18 --out results/x.jsonl --param resolution=224

# 분석 (노트북) — results/*/*.jsonl 은 fixtures까지 잡으므로 쓰지 않는다 (I7)
python -m analysis.compare   --results "results/g4dn.xlarge/*.jsonl" --target g4dn.xlarge
python -m analysis.analyze   --results "results/g4dn.xlarge/*.jsonl" "results/g5.xlarge/*.jsonl" \
       --prices prices.json --slo-throughput-rps 5000 \
       [--slo-p90-ms 50] [--vram-requirements vram.json]   # 13: 지연 SLO 안의 최적 배치(§8)·best_batch_summary
python -m analysis.calibrate --results "results/g4dn.xlarge/*.jsonl,results/g5.xlarge/*.jsonl" \
       --predictions "results/predictions_g4dn.xlarge.json,results/predictions_g5.xlarge.json"
```
`prices.json` 형식: `{"g4dn.xlarge": {"usd_per_hour": 0.526, "region": "us-east-1"}, ...}` (예시는 `results/fixtures/synthetic_prices.json`)

**R1 회귀 검증** (공통 파일을 바꿨으면 반드시. 출력은 `results/fixtures/out/`, 기준은 `results/fixtures/baseline/`):
```bash
python -m analysis.compare   --results results/fixtures/synthetic_measured.jsonl \
       --predictions results/fixtures/synthetic_predictions_g6.xlarge.json --allow-synthetic
python -m analysis.analyze   --results results/fixtures/synthetic_analysis_input.jsonl \
       --prices results/fixtures/synthetic_prices.json --slo-throughput-rps 5000 --allow-synthetic
python -m analysis.calibrate --results results/fixtures/stage1_measured.jsonl \
       --predictions results/fixtures/stage1_predictions_g4dn.xlarge.json \
       --calibration-models microsoft/resnet-18 --holdout-models microsoft/resnet-50 --allow-synthetic
python -m analysis.calibrate --results results/fixtures/stage2_measured.jsonl \
       --predictions "results/fixtures/stage2_predictions_*.json" --allow-synthetic
```
- stage1 기준 출력은 **모델 인자를 명시**해서 만든 것이다(카탈로그 기본값을 쓰면 opt-125m이 calibration에 들어가 값이 달라짐)
- calibrate는 stage1·stage2 출력이 같은 `results/fixtures/out/` 파일명에 덮어쓰므로 하나씩 돌리고 비교
- 합성 픽스처(stage1/2, synthetic_*)는 schema v2라 `legacy_single_definition` 경고가 뜨는 게 정상. 11·12 픽스처(`synthetic_warm_k*`, `synthetic_mixed_env`)는 v5이고 decoder_llm 행에 `workload_definition` 이 있다
- 12 이후 stage2 baseline 의 `sustained_correction` 에는 옛 opt-125m 행이 `stale_workload_definition` 으로 제외된다고 나온다 (정상)
- JSON 비교는 `generated_at`, `source_*` 제외, 부동소수는 허용오차(1e-12)로

### 5.5 2라운드 (generate) 실행 — 14-A

노트북에서 (GPU 없이):
```bash
python -m common.catalog --check --catalog models_r2.json            # 13개 모델·94 실행·인스턴스당 564조건
python -m measure.run_plan --catalog models_r2.json --roles sweep --dry-run --repeats 1 --warmup 3 --iters 5 \
       --sustained-policy representative --out-dir results            # 564개 dry_run 행 (/tmp/run_plan_dry_*.jsonl)
python -m unittest discover -s tests -t .                              # generate 워크로드·OOM 경로·results_io v7 (GPU 불필요)
```
GPU 인스턴스에서 (시험 측정 §8, g6.xlarge 에서 Qwen 만 — 약 1~2시간):
```bash
python -m measure.run_plan --catalog models_r2.json --only Qwen/Qwen2-1.5B \
  --repeats 1 --warmup 3 --iters 5 --sustained-policy representative \
  --thermal-guard-c <GPU별 값> --strict-env --out-dir results
```
본측정은 `--roles sweep` (명령서 14-A §8-4, 워밍업 나누기는 명령서 15):
```bash
python -m measure.run_plan --catalog models_r2.json --roles sweep \
  --repeats 1 --warmup 3 --warmup-rest 1 --iters 5 --sustained-policy representative \
  --thermal-guard-c <GPU별 값> --strict-env --out-dir results
```
규칙:
- **워밍업 (명령서 15):** 실행마다 첫 조건 3회, 같은 실행의 이후 조건 1회 — 새 프로세스의 일회성 비용(CUDA·커널·`generate()` 첫 실행)은 첫 조건에서 치르고, 이후 배치는 메모리 확보만 남는다(모델 재사용). 열 평형은 예열이 맡는다. `--warmup-rest` 를 안 주면(기본 None) 모든 조건이 `--warmup` 이라 1라운드와 같다. 행의 `warmup_used` = 그 조건에서 실제로 받은 워밍업 횟수(`warmup` 은 CLI 로 받은 값 그대로). "첫 조건" 은 워밍업을 끝까지 마친 첫 조건이라, 첫 조건이 OOM 이면 다음 조건이 `--warmup` 횟수를 쓴다. `--repeats` 가 2 이상이어도 실행의 첫 조건 하나만 `--warmup` 이다. 예열(`--burn-in-shared` 포함)·지속 측정 워밍업·`--single-warmup-s` 는 그대로. 첫 호출 경고(트랩 H)가 워밍업 1회 부족을 드러내므로 카나리(g6) 결과에서 확인한다. 호출 수는 실행 하나(배치 6개) 48 → 38 (−21%)
- **프로토콜:** 모델당 예열 1회(대표 조건 배치 32·입력 256·출력 128, OOM 이면 16) → 조건마다 워밍업 3 + 측정 5(중앙값). 지속 측정 C 는 대표 조건에서만(LLM·T5 120초+, 이미지 60초+). 기본값(`--sustained-policy all`, `--repeats 3`, `--iters 50` …)은 1라운드와 같다
- **예열은 모델당 1회:** `run_plan` 은 `--sustained-policy representative` 일 때 모델의 **첫 실행**(= 대표 params 조합, `expand_with_order` 가 맨 앞에 둔다)만 예열하고 같은 모델의 뒤 실행에는 `--burn-in-shared` 를 붙인다 — 행에는 `burn_in_shared_with_previous_run` 경고만 남는다(`burn_in_skipped` 와 다른 뜻)
- **OOM 은 결과다:** `status=oom`(+`oom_stage`, 그때까지의 최대 메모리) → 같은 실행의 더 큰 배치는 `skipped_oom`(`skipped_due_to_batch`). 모델 생성이 OOM 이면 전 배치 `skipped_oom`. 프로세스는 0 으로 끝나고 `run_plan` 이 마지막에 개수를 낸다
- **대표 배치(32) OOM → 배치 16 으로 C 측정:** `row_kind="sustained_fallback"`, `batch_size=16`, `sustained_fallback_from_batch=32`. A 필드는 비어 있다(배치 16 의 A 는 정상 조건 행에 있다)
- **분석에 섞이지 않게:** `results_io.load_rows` 는 기본으로 v7 의 `oom`·`skipped_oom`·`sustained_fallback` 행을 빼고 stderr 에 개수를 알린다. 14-B 는 `include_aux_rows=True` + `split_aux_rows()` 로 따로 읽는다. v6 이하의 `oom` 행은 예전처럼 그대로 남는다
- **generate 행의 정의:** `workload_definition="generate_request_e2e_v1"` — `results_io.CURRENT_WORKLOAD_DEFINITIONS`(첫 토큰 정의)와 달라서 compare·calibrate 가 첫 토큰 예측과 묶지 않는다(트랩 E). 14-B 가 generate 대조를 따로 만든다
- **config 저장:** 각 행의 `model_config` = 실측에 쓴 `config.to_dict()`. 14-B 의 compare 가 이 값을 예측기 `model_config` 로 넘긴다
- **mode=generate 는 warm 모드만:** `--thermal-mode cold` 는 거부한다
- **시계 차이 허용치 (명령서 16):** generate 의 `wall_ms < gpu_span_ms` 검사 허용치는 `tol_ms = max(1.0, 1e-4 × gpu_span_ms)`(100 ppm). CUDA 이벤트 시계와 호스트 `perf_counter` 의 속도 차이(≈14 ppm, g4dn 2라운드 8조건 에러의 원인 — 호출이 약 70초를 넘으면 고정 1ms 를 넘는다)가 호출 길이에 비례해 커지기 때문이다. 허용치 안이면 통과하고 조건 행 warnings 에 `clock_skew:wall_lt_gpu_span_ms=<최대 차이, 소수 3자리>` 를 한 번 남긴다. 샘플 값(`wall_ms`·`gpu_span_ms`)은 보정하지 않는다. 허용치를 넘으면 `RuntimeError`(메시지에 `tol_ms`). forward(이미지·1라운드) 경로의 `wall_ms < gpu_span_ms` 검사(`harness.py` 의 `at sample`)는 호출이 짧아 문제없으므로 바꾸지 않았다
- **일부 조건만 다시 재기 (`--only-params`):** `run_plan --only-params max_new_tokens=512,seq_len=512` — 펼친 params 가 모든 키=값을 만족하는 실행만(값은 카탈로그 값 타입으로 비교). `--only`·`--batch-sizes` 와 함께 쓴다. 맞는 실행이 0개거나 모르는 키·타입이 안 맞는 값이면 에러. `--sustained-policy representative` 에서 대표 조건이 아닌 실행은 `--no-sustained` 가 된다. g4dn 실패 8조건(Qwen2-1.5B·TinyLlama 각 4조건) 재측정 — 출력 512 고정:
```bash
python -m measure.run_plan --catalog models_r2.json --roles sweep --only <모델> --only-params max_new_tokens=512,seq_len=<128|256|512> --batch-sizes <128 | 64,128> \
  --repeats 1 --warmup 3 --warmup-rest 1 --iters 3 --sustained-policy representative --strict-env --out-dir results/r2_fix
```
  (입력 128·256 은 배치 128 한 개, 입력 512 는 배치 64,128. `--thermal-guard-c` 는 본측정과 같은 값을 준다)
- **재측정 행이 실패 행을 대체 (로더):** 키 = (`target_instance`, `model`, `params_key`, `batch_size`). 같은 키에 `status=error` 행과 **나중 `run_id`** 의 `status ∈ {ok, oom}` 행이 있으면 `results_io.load_rows` 가 error 행을 분석 전체에서 뺀다(원본 파일은 그대로) — 출력에 `superseded_error_rows=N`. 같은 키에 서로 다른 run 의 ok 조건 행이 둘 이상이면 키와 두 파일 경로를 적고 에러로 끝낸다(2라운드 v7 행만 검사 — 1라운드의 재측정 중복은 `dedupe_latest` 가 예전처럼 다룬다). 분석 명령은 둘 다 넘긴다: `python -m analysis.analyze --results "results/r2/*/*.jsonl" "results/r2_fix/*/*.jsonl" ...` (`compare`·`calibrate` 의 `--results` 도 여러 인자를 받는다)

### 5.6 2라운드 분석 — 14-B

```bash
# 1) 대조 (인스턴스별 폴더에서 — compare 는 예측 타깃 하나당 한 번)
python -m analysis.compare --results "results/<instance>/*.jsonl"
# 2) 분석 — 새 인자(--slo-per-token-ms / --slo-ms)를 줘야 2라운드 리포트가 생긴다
python -m analysis.analyze --results "results/*/*.jsonl" --prices results/prices_us-east-1_r2.json \
       --slo-per-token-ms 25,50,100 --slo-ms 50,100
# 3) 일치율 (compare CSV 만 읽는다 — 예측기를 다시 부르지 않는다)
python -m analysis.agreement --compare "results/*/compare/compare_*.csv" \
       --prices results/prices_us-east-1_r2.json --slo-per-token-ms 25,50,100 --slo-ms 50,100
```
- **가격은 사용자가 채운다:** `results/prices_us-east-1_r2.json` 은 g4dn·g5·g6 만 1라운드 값이고 나머지 4종(g6e·gr6·g7·g7e)은 `null` 이다. `null` 은 "가격 없음" — 비용 열을 비우고 비용 순위에서 뺀다(0원이 아니다)
- **곡선의 기준:** v7 행 중 `sustained_measured == false` 가 있는 곡선(인스턴스×모델×params)은 **A**(`throughput_rps_single`)로 그린다. 대표 조건 한 점만 C 를 쓰면 그 점만 튀기 때문이다 — C 는 `representative_ca.md` 에만. `representative_ca.md` 의 GPU 판정은 대표 조건 C/A **중앙값**이 1±0.05 안인지로 하고, 1±0.05 를 벗어난 모델은 GPU 판정과 별개로 'C 확대 대상 모델' 표에 온도·클럭·전력·제한 사유(호출 중 최악값)와 함께 따로 적는다. 1라운드 행(v6 이하)은 언제나 C 라 기존 출력이 그대로다. 구현: `results_io.curve_basis`
- **SLO 판정 지연:** v7 = 측정 5회의 **최대값**(`latency_max_ms`), 1라운드 = 측정 50회의 p90. 5개로 낸 p90 은 보간값이라 불안정하다. 한도 = generate 는 출력 토큰당 값 × `max_new_tokens`, 이미지는 ms. 단계 값(25·50·100ms/token, 50·100ms)은 임의로 정한 값이다
- **비용:** generate 는 100만 출력 토큰당 $(주) + 1,000요청당 $, 이미지는 100만 장당 $. 토큰/초 = 배치 × `generated_tokens` ÷ 요청 지연(입력 토큰을 더하지 않는다)
- **새 파일은 새 인자를 줄 때만:** `best_batch_summary_r2`, `slo_sweep`, `oom_map`, `representative_ca`, `normalized_throughput_curves_r2.png`, `cost_rank_r2.png`. 인자 없이 v7 행을 분석하면 조건별 md(A 기준 표·OOM 표시)와 기존 `best_batch_summary` 만 나오고 안내 문장이 stderr 에 뜬다
- **OOM 행:** v7 `oom`·`skipped_oom` 은 곡선에서 빠지고 표에 'OOM' 으로 남는다(analyze 는 `include_aux_rows=True` 로 읽어 `sustained_fallback` 행만 따로 뗀다). compare 는 이 행들을 대조하지 않고 md 에 목록으로 남긴다
- **대체 예측 제외(트랩 D):** 예측기가 generate 그래프를 못 뽑으면 prefill 만 예측한다. 표시: `prediction_scope == "generate_prefill_fallback"`, `generation_coverage == "prefill_only"`, `decode_included == false`, `generate_fallback_reason`, `generate_target_status == "validation_pending_forward_graph"`, warnings 의 "only Prefill latency is predicted" (CloudGPUFit `generate/service.py` `fallback_result`, `FALLBACK_WARNING`). 하나라도 있으면 행은 CSV 에 남기고 `prediction_excluded_reason=prefill_fallback` 으로 통계에서 뺀다. `architecture_validation_status != "validated"`(GPT-2 등)는 `prediction_experimental` 표시만 하고 통계에 포함한다
- **일치율 재현(§9-2):** `python -m analysis.agreement --compare results/g4dn.xlarge/compare/compare_g4dn.xlarge.csv results/g4dn.xlarge/compare_bert/compare_g4dn.xlarge.csv results/g6.xlarge/compare/compare_g6.xlarge.csv --prices results/prices_us-east-1.json --slo-ms 50,100` → Notion 시험(`Claude outputs/agreement_trial/`)과 같은 수. 기준 출력 `results/fixtures/baseline/agreement_r1/`
- 예측기 P90 계수 등은 `../CloudGPUFit/` 를 고치지 않고 **제안으로만** 적는다 (D5)

**인스턴스 추천 (명령서 17)** — 노트북, 약 40초 (SLO 단계 전부·구간표 포함):
```bash
python -m analysis.recommend --results "results/r2/*/*.jsonl" "results/r2_fix/*/*.jsonl" \
       --prices results/prices_us-east-1_r2.json --max-samples 3 \
       --demand-rps 0.5,1,2,3,5,7,10,15,20,30,50,100 --image-demand-rps 10,100,1000,10000 --image-breakpoint-range 5,30000 \
       [--slo-per-token-ms 25,50,100 --slo-ms 50,100] [--budget-usd-hour 5 | --budget-usd-month 3650] \
       [--sizes results/instance_sizes_us-east-1.json [--min-ram-gb 32]] [--only <모델> --only-params k=v] [--detail] \
       --out-dir results/recommend
```
- 출력: `recommend_summary.{md,csv}`(조건 × SLO × 요청량: 최저 비용안·한 종류 최저·절감률·예산 활용안·동급 수), `recommend_breakpoints.{md,csv}`(1% 로그 눈금으로 훑은 최저 비용 종류의 구간), `recommend_winners.md`(종류별 1위 횟수·판정 분포), `recommend_mix.md`(섞는 구성 요약·조합 상위 10·1위와 2위 비용 차이 분포), `--detail` 이면 `recommend_<model>_<params>.md`(종류별 전체 후보)
- **계산은 시간당, 월 환산은 표시:** md 금액 셀은 `시간당 (월 환산)`(1달러 미만 소수 3자리), csv 는 `cost_usd_hour`·`cost_usd_month`·`hours_per_month`. `--hours-per-month`(기본 **720** = 24 × 30, 제품 `web/lib/workloadSchema.ts` 와 같음 — §11 정정)는 월 환산·`--budget-usd-month`·`--demand-monthly` 변환에만 쓴다 — 순위·절감률은 바뀌지 않는다
- **목표 사용률 `--target-utilization`(기본 0.8, 0 초과 1 이하 — 임의값, §11 정정):** 대수 = ⌈요청량 ÷ (cap × target)⌉, 성립 = Σ 대수 × cap × target ≥ 요청량(최소 구성·예산 활용안 탐색 모두). 운영 배치·T·분배 비율·사용률 열은 실제 cap 기준이라 사용률 ≤ target. csv 에 `target_utilization` 열. §8 참고값은 `--target-utilization 1.0` 으로 재현된다
- **규칙:** 쓸 수 있는 배치 = `lat ≤ 한도`(T 로만, `wait×T` 로 거르지 않는다) · 한계 처리량 = 그 중 rps 최댓값(2% 동률로 고른 배치가 아니다) · 대수 ⌈요청량 ÷ cap⌉(상대 1e-9) · 섞는 구성은 능력 비례 분배, 종류별 운영 배치 = `rps ≥ u × cap_i` 인 가장 작은 배치, 구성 T = 종류별 최댓값 · 최저 비용안 = 시간당 비용 → 종류 수 → T → 이름 · 예산 활용안 = 예산 안(대수를 늘린 구성 포함)에서 T → 사용률 → 비용 → 이름
- **거부:** 요청량·예산 ≤ 0, `--max-types` ∉ {1,2}, `--latency-margin ≠ 1`(실측에는 여유 배수를 곱하지 않는다 — 18 의 예측 곡선용 자리), 가격 0·음수. 가격 null 은 후보에서 빼고 개수를 찍는다(0원이 아니다)
- **`--max-instances`(기본 64) = 예산 활용안 탐색의 대수 상한:** 최저 비용안·한 종류 최저에는 상한이 없다(대수가 몇 대든 성립하는 최소 구성은 전부 후보 — T5-3B·GPT-2 XL 의 100 요청/초는 g6e 70대·g5 137대 등). 예산 활용안은 예산 안에서 대수를 늘려 보는데, 한 종류를 이 대수까지만 늘린다. 예산으로는 더 살 수 있는데 상한에서 멈춘 행은 경고(stderr)·csv `budget_search_truncated`·md ⚠ 표시
- **크기 파일** `results/instance_sizes_us-east-1.json`: 같은 GPU 의 다른 크기(g4dn.2xlarge 등 21개)가 `perf_base`(xlarge, g7 은 2xlarge) 곡선을 빌린다. 목록·vCPU 는 CloudGPUFit 에서 베꼈고 **가격·RAM 은 전부 null — 사용자가 채운다**. 측정 인스턴스의 RAM 은 `_measured` 에. `--min-ram-gb` 는 RAM 이 null 인 후보도 뺀다. 차용한 크기는 표에 † · 같은 패밀리 큰 크기가 작은 크기를 이기면 경고(트랩 J). g7e·gr6 는 측정이 없어 후보가 되지 않는다
- 이미지 요청량(`--image-demand-rps`)·구간 범위(`--image-breakpoint-range`)는 명령서에 없던 인자다 — 없으면 generate 와 같은 값을 쓴다

**추천 일치율 (명령서 18)** — 노트북, 약 7초. 예측기를 부르지 않는다(대조 CSV 만 읽는다):
```bash
python -m analysis.recommend_agreement --results "results/r2/*/*.jsonl" "results/r2_fix/*/*.jsonl" \
       --compare "results/analysis_r2_prelim/compare/*/compare_*.csv" --prices results/prices_us-east-1_r2.json \
       [--margins 1.0,1.05,1.1,1.2,1.3 --targets 1.0,0.9,0.8,0.7 --similar-pcts 5,10,20] [--no-p90] [--only <모델> --only-params k=v] \
       --out-dir results/recommend_agreement
```
- 출력: `recommend_agreement.md`(격자 요약·SLO 단계별·원인 종류·원인·경계선·동급·운영 배치/판정), `recommend_agreement.csv`(격자 요약, `dominated` 열), `recommend_agreement_similar.csv`, `recommend_agreement_rows.csv`(칸 단위 — 분류·u_m·두 구성·두 비용·원인), `recommend_agreement_frontier.png`
- **규칙:** 실측 곡선은 jsonl 전체(예측이 없는 배치도 남는다), 예측 곡선은 대조 CSV(예측 실패·`prediction_excluded_reason`·구정의·**실측 상태 ok 아님** 행 제외 — agreement 와 같음). 조건마다 두 곡선이 다 있고 가격이 있는 인스턴스만 후보(2개 미만이면 조건 제외). 여유 배수는 예측 곡선에만, 목표 사용률은 두 추천에 같은 값. 분류: 실측 불가 / 추천 불가 / SLO 위반 / 넘침(u_m > 1) / 여유 부족(target < u_m ≤ 1) / 정상 — 칸마다 하나, 합 = 칸 수. 원인 = 구성 안에서 예측 cap ÷ 실측 cap 이 가장 큰 종류의 **용량 배치**가 다르면 '배치가 갈림'(괄호에 시험 코드 규칙 = 쓸 수 있는 최대 배치). 경계선의 비용 축은 비용 차이 **평균**(중앙값은 거의 0%). SLO 없음 단계는 평가하지 않는다
- **`--measured-from-compare`(시험용):** 실측 곡선을 대조 CSV 의 실측 열로 만든다 — §8 참고값 재현 확인 전용(`--max-samples 0` 과 함께). 평소에는 쓰지 않는다
- 대조 CSV 가 실측 jsonl 보다 낡았으면(재측정 행이 CSV 에 error 로 남음) 머리말에 점 수를 적는다. compare 를 다시 돌려 해결한다

### 5.4 확장 절차 (08 §6)
- **같은 타입 새 체크포인트**: `models.json` 1행 → `catalog --check` → `run_plan --only <id> --dry-run` → GPU 측정 → compare/analyze → (calibration/holdout이면) calibrate. **코드 수정 0**
- **새 워크로드 타입**: 예측기가 지원하는지 먼저 확인 → 판별표가 예측기와 같은지 확인(다르면 동기화만 허용, diff 보고) → `workloads/<type>.py` + `__init__.py` import → `models.json`에 타입·모델
- **새 타깃**: `models.json` `targets[].measure=true` → 예측기 `targets/<instance>/` 존재 확인 → 가격 파일에 추가

---

## 6. 고려사항 · 함정

### 6.1 "베껴 적은" 값 — CloudGPUFit 원본이 바뀌면 손으로 맞춘다
| 이 저장소 | 원본 (CloudGPUFit) |
|---|---|
| `measure/workloads/base.py` `resolve_workload_type`, `config_int` | `orchestrator/eager_runtime/predict_eager_runtime.py` `workload_type_for`, `config_int` (12 에서 본문 동일 확인) |
| `measure/run_measure.py`, `common/catalog.py` `SUPPORTED_BATCH_SIZES` | `predict_eager_runtime.py` `SUPPORTED_BATCH_SIZES` |
| `analysis/calibrate.py` `_GRID_PARAM_DEFAULTS` | 예측기 검증 격자 (224 / 128 / **T5 encoder 128·decoder 1(v6)** / 32000) |
| `models.json` `workload_types.*.product_supported` | `orchestrator/runtime_adapter.py` `SUPPORTED_WORKLOAD_TYPES` (audio_encoder 포함) |
| `measure/workloads/vision_cls.py` 입력·출력 바이트 식 | 예측기 `bytes_fn` (vision), 텍스트는 `TOKEN_BYTES=4` |
| `measure/workloads/text.py` `LastTokenOutputProjection`, `restrict_causal_lm_to_last_token`, `_CALIBRATED_MIN/MAX_SEQ_LEN`(64/1024) | `eager_runtime/first_token_models.py`, `predict_eager_runtime.py` `CALIBRATED_*_SEQUENCE_LENGTH` |
| `measure/workloads/text_encdec.py` decoder 기본 1·`decoder_start_token_id` 규칙·출력 바이트 | `predict_eager_runtime.py` `build_dynamic_model_config()` text_encdec 분기, `first_decoder_input` |
| `common/results_io.py` `CURRENT_WORKLOAD_DEFINITIONS` | 예측기가 정의를 바꾸면 이 표 한 곳만 고친다 (spec 의 `definition` 은 같이) |
| `results/instance_sizes_us-east-1.json` — 크기 목록·vCPU (가격·RAM 은 사용자 값) | `orchestrator/instance_filter.py` `SUPPORTED_GPU_INSTANCES` (2026-11-17 베낌, 26종 중 측정 5종 제외 21종) |
| `analysis/selection.py` `HOURS_PER_MONTH`(720) | `web/lib/workloadSchema.ts` `BUDGET_HOURS_PER_MONTH = 720` (17 §11 정정으로 맞춤 — 제품 값이 바뀌면 같이 고친다) |
| `measure/workloads/generate.py` — 요청 지연 정의·H2D/D2H 바이트(`batch×2×S×8`, `batch×N×8`)·위치 한계·`decode_cache_range` | CloudGPUFit `c153bb2` `eager_runtime/generate/service.py` `aggregate_request`(388~411줄)·`check_position_limits`, `export_graph.py` `build_config`(96~117줄)·`supports_num_logits_to_keep`(184~196줄), `aggregate_generate_request_e2e_v35.py`(82~88줄) |

CloudGPUFit에 새 커밋이 생기면 위 원본들의 diff부터 확인한다.

### 6.2 측정·해석 함정
- **A의 정의는 09에서 바뀌었다**: 전체 시간 = 벽시계. schema v2 행(합성 픽스처, `results/resnet18_dryrun.jsonl`)과 섞어 해석하지 말 것
- `wall_ms < gpu_span_ms`면 타이머 위치가 틀린 것 → harness가 예외를 던진다(의도된 동작)
- `host_gap/wall > 10%`면 host-bound 경고, `throttle_ratio > 1.05`면 워밍업 부족 경고, `tail_cv > 5%`면 윈도우 변동 경고 — **경고만, 값은 안 버린다**
- 텍스트 워크로드의 `input_bytes mismatch` 경고(4 vs 8바이트)는 예측기 불일치를 그대로 드러내는 **정상 동작**. (05 트랩 T 의 `output_bytes mismatch`(OPT-350m)는 v6 에서 사라졌다)
- **`workload_definition`**: 행의 정의 표시. decoder_llm·text_encdec 의 `v1`(또는 필드 없음) 행은 예측기 v6 와 묶이지 않는다 — compare 는 `stale_workload_definition` 경고 + 요약 제외, calibrate 의 `sustained_correction` 은 입력에서 제외하고 개수를 warnings 에 적는다. 행은 삭제하지 않는다 (M3)
- **텍스트 k 는 prefill(첫 토큰) 기준**이며 제품의 generate(기본 mode) 처리량에 바로 적용할 수 없다 (D-12c, J2)
- **k 의 방향**: `k = C÷P` 는 곱하면 평형 처리량이 되는 값(≈0.8~0.93)이고 "예측/C"(1.07~1.25)의 역수다. 리포트에서 둘을 섞어 쓰지 않는다
- **warm 과 cold 의 A 는 섞지 않는다** (`mixed_thermal_mode` 경고). 같은 `target_instance` 안에서 `software_fp` 가 섞이면 `mixed_env` 경고 — 보정 아티팩트는 한 `software_fp`·AWS 타깃·warm·평형 통과 행으로만
- 실측 환경 ≠ 예측 타깃이면 compare 리포트 상단에 경고가 붙는다. 그 리포트로 예측 정확도를 말하지 말 것
- 합성 데이터는 `synthetic_*` 파일명 또는 `fixtures/` 아래 → `--allow-synthetic` 없으면 세 분석 스크립트가 종료. 합성 출력은 `results/fixtures/out/`로만 간다(`targets/`로 잘못 복사 방지)
- 보정 계수는 **calibration 모델로 만들고 holdout으로만 검증** (catalog `--check`가 겹침을 막음)
- A10G의 `host_schedule_scale`=2.319(conv2d 그래프에만 적용, `fxgraph_host_v9.py`), T4=1.0 — ResNet 오차가 A10G에서만 크면 이 상수가 1순위 용의자 (README §4.2)
- 포화 판정 임계값 10%, 가설 판정 임계값 0.1은 **임의값**이다. 보고서에 그렇게 적는다

### 6.3 기각한 대안 (다시 제안하기 전에 README §7 확인)
FX 노드 단위 처리량 학습, workload_type×instance 2축 표 + config 회귀(단, 가설 1 기각 시 fallback), roofline 이론 계산, SimPy 큐잉 시뮬레이션(순서상 이 작업 다음), compile 모드, 반복 횟수 기반 지속 측정, 전 조합 측정, 클럭 고정.

### 6.4 범위 밖
vLLM·TensorRT·`torch.compile`·연속 배칭(generate 는 eager HF `generate()` 정적 배치만 — 14-A 로 generate/KV cache 는 **범위 안**), 양자화, 다중 GPU, 큐잉·배치 형성 대기(서빙 시스템), CloudGPUFit 코드 수정, 추천 로직 변경.

---

## 7. 파일 인덱스

| 무엇 | 어디 |
|---|---|
| 설계 근거 | `README.md` |
| 공통 규칙·실행법 | `task/00-README.md` |
| 명령서 01~14-A | `task/01-harness-core.md` … `task/12-predictor-v6-sync.md`, `13-next-round-and-best-batch.md`, **`14a-generate-round2-harness.md`** (최신) |
| 옛 인수인계 | `task/_archive/HANDOFF.2026-09-30.md`, `.2026-10-26.md`, `.2026-10-29.md` |
| 모델·타깃 카탈로그 | `models.json` (1라운드 재현용 — 건드리지 않는다), `models_r2.json` (2라운드, 14-A) |
| 14-B 합성 v7 분석 픽스처·기준선 | `results/fixtures/synthetic_r2_analysis.jsonl`(+ `synthetic_r2_predictions_<inst>.json`, `synthetic_prices_r2.json`; `python -m tests.make_r2_analysis_fixture` 로 재생성), 기준 출력 `results/fixtures/baseline/{r2_analyze,r2_compare,r2_agreement,agreement_r1}/` |
| 2라운드 가격 파일 | `results/prices_us-east-1_r2.json` (2026-11-16 7종 모두 채움) |
| 추천 일치율 (18) | `analysis/recommend_agreement.py`, 테스트 `tests/test_recommend_agreement.py`, 출력 `results/recommend_agreement/` (§3.9, §5.6) |
| 인스턴스 추천 (17) | `analysis/recommend.py`, 테스트 `tests/test_recommend.py`, 크기 파일 `results/instance_sizes_us-east-1.json`(값은 사용자), 출력 `results/recommend/` (§3.8, §5.6) |
| 2라운드 원본·1차 분석 | `results/r2/<instance>/`, `results/r2/run_*_r2.log`, 재측정 `results/r2_fix/`, 1차 분석 `results/analysis_r2_prelim/` (§3.7) |
| 14-A 테스트·합성 v7 픽스처 | `tests/` (`python -m unittest discover -s tests -t .`), `results/fixtures/synthetic_r2_generate.jsonl` (`python -m tests.make_r2_fixture` 로 재생성) |
| Colab 실측 원본·보고서 | `results/results_colab/` (`colab_t4_resnet_report.md`가 요약) |
| 실패한 T4 예측 흔적 (역사적) | `results/predictions_g4dn.xlarge.json`, `results/compare_g4dn.xlarge.md` (dry-run 행 대상, B1 에러 — B1 은 v6 에서 해결) |
| Colab v4 실측·장시간 측정 | `results/colab-t4-v4/` (`colab-t4/`, `long/README.md`, `compare_g4dn/` 옛 대조, `compare_g4dn_v6/` v6 대조 + 구정의 표시) |
| T4 예측 재대조 | `results/results_colab/compare_t4/`(v4 예측기, 복사본), `compare_t4_mac/`, **`compare_t4_v6/`(v6 원본, 12)** — 각 폴더 README 에 생성 경위 |
| 측정 환경 고정 | `measure/env_pin.json`, `requirements-measure.lock.txt` |
| 11·12 합성 픽스처 | `results/fixtures/synthetic_warm_k.jsonl`(+ `synthetic_warm_k_predictions_g4dn.xlarge.json`, k=0.854 `apply`), `synthetic_mixed_env.jsonl`, `synthetic_repeats.jsonl`(10) |
| 회귀 기준 출력 | `results/fixtures/baseline/{compare,analyze,calibrate_stage1,calibrate_stage2,run_measure}/` |
| 예측기 | `../CloudGPUFit/orchestrator/eager_runtime/` (`README_TARGETS.md`) |
| 제품 파이프라인 | `../CloudGPUFit/orchestrator/README.md`, `main.py`, `runtime_adapter.py`, `instance_filter.py` |
| 처리량 소비처 | `../CloudGPUFit/web/lib/slo.ts`, `web/lib/ranking.ts` |
