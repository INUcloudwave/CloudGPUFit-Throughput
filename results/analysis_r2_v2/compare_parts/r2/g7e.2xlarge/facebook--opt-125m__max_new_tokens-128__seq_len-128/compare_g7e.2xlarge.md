# 예측 처리량 vs 실측 처리량 — 예측 타깃 g7e.2xlarge / 실측 g7e.2xlarge (NVIDIA RTX PRO 6000 Blackwell Server Edition)

> 처리량 정의: 초당 처리 건수(rps) = batch ÷ 1회 forward 벽시계 시간 (H2D·D2H 포함).  
> 한 건 = 입력 1개 (이미지 1장 / 128토큰 문장 1개 / 오디오 2초). 토큰/초가 아니며, 디코딩(generate)은 포함하지 않는다.  
> 오차율 = |예측 − 실측| ÷ 실측. 실측 = 평형 지속 처리량 C (thermal_mode=warm, 평형 판정 통과).  
> 오차율은 예측기 출력과 실제 인스턴스 실측의 차이이며, 예측기 내부 ML 모델의 학습 오차가 아니다.

측정: 2026-11-16T17:04:38.203137+00:00, torch 2.7.1+cu128, driver 595.112.07
실측 행 6개 (ok 6 / oom 0 / error 0 / dry_run 0), 예측 성공 6개
중복으로 버린 실측 행: 0

## 1. 처리량 ★
| model | batch | n | 예측 P | A 중앙값 | C 중앙값 | C 평균 ± 표준편차 | C CV | P/C | 오차율(%) | 평형 판정 |
|---|---|---|---|---|---|---|---|---|---|---|
| facebook/opt-125m [max_new_tokens=128, seq_len=128] | 1 | 1 | 2.46 | 2.04 | — | — | - | — | — | - |
| facebook/opt-125m [max_new_tokens=128, seq_len=128] | 8 | 1 | 19.03 | 16.08 | — | — | - | — | — | - |
| facebook/opt-125m [max_new_tokens=128, seq_len=128] | 16 | 1 | 38.11 | 31.91 | — | — | - | — | — | - |
| facebook/opt-125m [max_new_tokens=128, seq_len=128] | 32 | 1 | 72.79 | 63.05 | — | — | - | — | — | - |
| facebook/opt-125m [max_new_tokens=128, seq_len=128] | 64 | 1 | 135.01 | 111.41 | — | — | - | — | — | - |
| facebook/opt-125m [max_new_tokens=128, seq_len=128] | 128 | 1 | 220.95 | 181.81 | — | — | - | — | — | - |

요약 [facebook/opt-125m [max_new_tokens=128, seq_len=128]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +19.5% / MPE +19.5% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [전체]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +19.5% / MPE +19.5% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 

→ "예측 vs A" 가 유도식의 정확도.
→ "예측 vs C" 가 제품 사용자가 실제로 겪는 괴리.

## 2. 지연시간 (처리량 오차의 원인 진단)
| model | batch | pred_median | meas_median | err% | pred_p90 | meas_p90 | err% |
|---|---|---|---|---|---|---|---|
| facebook/opt-125m [max_new_tokens=128, seq_len=128] | 1 | 405.76 | 490.39 | -17.3% | 442.56 | 490.73 | -9.8% |
| facebook/opt-125m [max_new_tokens=128, seq_len=128] | 8 | 420.28 | 497.46 | -15.5% | 462.05 | 498.71 | -7.4% |
| facebook/opt-125m [max_new_tokens=128, seq_len=128] | 16 | 419.88 | 501.45 | -16.3% | 454.38 | 503.52 | -9.8% |
| facebook/opt-125m [max_new_tokens=128, seq_len=128] | 32 | 439.61 | 507.54 | -13.4% | 494.99 | 510.05 | -3.0% |
| facebook/opt-125m [max_new_tokens=128, seq_len=128] | 64 | 474.05 | 574.46 | -17.5% | 612.46 | 575.17 | +6.5% |
| facebook/opt-125m [max_new_tokens=128, seq_len=128] | 128 | 579.33 | 704.03 | -17.7% | 915.01 | 704.05 | +30.0% |

## 3. 구간별 비율 (predicted / measured)
| model | batch | h2d | compute | d2h | host_gap (실측) | sync_ms (예측) | 비율 | 비고 |
|---|---|---|---|---|---|---|---|---|
| facebook/opt-125m [max_new_tokens=128, seq_len=128] | 1 | 0.057 | — | 0.017 | 0.04 | — | — |  |
| facebook/opt-125m [max_new_tokens=128, seq_len=128] | 8 | 0.058 | — | 0.022 | 0.03 | — | — |  |
| facebook/opt-125m [max_new_tokens=128, seq_len=128] | 16 | 0.060 | — | 0.030 | 0.03 | — | — |  |
| facebook/opt-125m [max_new_tokens=128, seq_len=128] | 32 | 0.073 | — | 0.045 | 0.04 | — | — |  |
| facebook/opt-125m [max_new_tokens=128, seq_len=128] | 64 | 0.094 | — | 0.075 | 0.04 | — | — |  |
| facebook/opt-125m [max_new_tokens=128, seq_len=128] | 128 | 0.164 | — | 0.136 | 0.03 | — | — |  |

→ compute 열이 1.0에서 크게 벗어나면 host_schedule_scale 을 의심한다.
→ h2d/d2h 열이 벗어나면 bytes 정의 또는 대역폭 상수를 의심한다.
→ host_gap/sync_ms는 09부터 근사 대조가 가능하다 (04 트랩 D 갱신) — **MAPE에는 넣지 않는다**: host_gap엔 sync 반환 말고도 Python 루프 비용이 섞여 있어 정의가 정확히 같지 않다.

## 4. 정의 간 격차 (예측기에 대응값 없음)
| model | batch | A(단일) | B(버스트) | B_cold | C(지속) | pipelining_gain | throttle_ratio | throttle_ratio_cold | 예측기 오차 P/A−1 | 지속 하락 C/A |
|---|---|---|---|---|---|---|---|---|---|---|
| facebook/opt-125m [max_new_tokens=128, seq_len=128] | 1 | 2.04 | — | — | — | — | — | — | +20.9% | — |
| facebook/opt-125m [max_new_tokens=128, seq_len=128] | 8 | 16.08 | — | — | — | — | — | — | +18.4% | — |
| facebook/opt-125m [max_new_tokens=128, seq_len=128] | 16 | 31.91 | — | — | — | — | — | — | +19.4% | — |
| facebook/opt-125m [max_new_tokens=128, seq_len=128] | 32 | 63.05 | — | — | — | — | — | — | +15.5% | — |
| facebook/opt-125m [max_new_tokens=128, seq_len=128] | 64 | 111.41 | — | — | — | — | — | — | +21.2% | — |
| facebook/opt-125m [max_new_tokens=128, seq_len=128] | 128 | 181.81 | — | — | — | — | — | — | +21.5% | — |

→ A→B 가 파이프라이닝 이득, B→C 가 스로틀링.
→ 제품의 처리량을 현실화하려면 이 두 계수가 필요하다.

## 5. 관찰 (해석 아님)
- bytes 불일치가 있었던 조건: 없음
- 예측기 warnings 원문:
  - facebook/opt-125m batch=1: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - facebook/opt-125m batch=8: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - facebook/opt-125m batch=16: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - facebook/opt-125m batch=32: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - facebook/opt-125m batch=64: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - facebook/opt-125m batch=128: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
- 실측 warnings 원문:
  - facebook/opt-125m batch=1: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - facebook/opt-125m batch=1: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - facebook/opt-125m batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - facebook/opt-125m batch=1: burn_in_shared_with_previous_run
  - facebook/opt-125m batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - facebook/opt-125m batch=8: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - facebook/opt-125m batch=8: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - facebook/opt-125m batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - facebook/opt-125m batch=8: burn_in_shared_with_previous_run
  - facebook/opt-125m batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - facebook/opt-125m batch=16: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - facebook/opt-125m batch=16: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - facebook/opt-125m batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - facebook/opt-125m batch=16: burn_in_shared_with_previous_run
  - facebook/opt-125m batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - facebook/opt-125m batch=32: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - facebook/opt-125m batch=32: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - facebook/opt-125m batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - facebook/opt-125m batch=32: burn_in_shared_with_previous_run
  - facebook/opt-125m batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - facebook/opt-125m batch=64: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - facebook/opt-125m batch=64: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - facebook/opt-125m batch=64: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - facebook/opt-125m batch=64: burn_in_shared_with_previous_run
  - facebook/opt-125m batch=64: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - facebook/opt-125m batch=128: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - facebook/opt-125m batch=128: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - facebook/opt-125m batch=128: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - facebook/opt-125m batch=128: burn_in_shared_with_previous_run
  - facebook/opt-125m batch=128: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
- OOM이 난 배치: 없음
- 예측 실패한 배치: 없음

## 6. 2라운드 대조 (schema v7)

오차 = (예측 − 실측) ÷ 실측. 처리량 오차는 **측정 기준(`measured_basis`)** 에 따른다: `single` = 2라운드 그 외 조건(A, 측정 5회 중앙값), `steady` = C 를 잰 대표 조건. 2라운드의 처리량 오차는 single 기준이다 — 1라운드에서 C/A ≈ 1 을 확인했기 때문 (대표 조건 C/A 는 `analyze` 의 `representative_ca.md`). p90 오차는 기록만 하고 요약 판정에 쓰지 않는다 (예측기가 `p90_status=diagnostic_uncalibrated` 로 표시).
지연은 배치 하나의 처리 시간이다. 요청이 대기열에서 기다리는 시간은 포함하지 않는다.

### 6.1 generate — 요청 지연·prefill·decode 상세

| model | batch | 기준 | 예측 지연 | 실측 지연 | 지연 오차 | prefill 예측/실측 | prefill 오차 | decode 예측/실측 | decode 오차 | TPOT 오차 | 처리량 오차 | 비고 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| facebook/opt-125m [max_new_tokens=128, seq_len=128] | 1 | single | 405.8 | 490.4 | -17.3% | 3.6/4.9 | -27.2% | 402.2/485.2 | -17.1% | -17.1% | +20.9% |  |
| facebook/opt-125m [max_new_tokens=128, seq_len=128] | 8 | single | 420.3 | 497.5 | -15.5% | 4.0/4.8 | -17.3% | 416.3/492.4 | -15.5% | -15.5% | +18.4% |  |
| facebook/opt-125m [max_new_tokens=128, seq_len=128] | 16 | single | 419.9 | 501.5 | -16.3% | 4.4/5.7 | -21.8% | 415.4/495.5 | -16.2% | -16.2% | +19.4% |  |
| facebook/opt-125m [max_new_tokens=128, seq_len=128] | 32 | single | 439.6 | 507.5 | -13.4% | 6.4/8.3 | -22.9% | 433.2/499.0 | -13.2% | -13.2% | +15.5% |  |
| facebook/opt-125m [max_new_tokens=128, seq_len=128] | 64 | single | 474.0 | 574.5 | -17.5% | 11.6/14.2 | -18.1% | 462.4/560.1 | -17.4% | -17.4% | +21.2% |  |
| facebook/opt-125m [max_new_tokens=128, seq_len=128] | 128 | single | 579.3 | 704.0 | -17.7% | 20.2/25.4 | -20.4% | 559.1/678.4 | -17.6% | -17.6% | +21.5% |  |

### 6.2 generate — 모델별 평균 절대오차 (범위), 배치 1 과 배치 8 이상

| model | 구분 | n | 요청 지연 | prefill | decode(토큰당 TPOT) |
|---|---|---|---|---|---|
| facebook/opt-125m | 배치 1 | 1 | 17.3% (17.3~17.3) | 27.2% (27.2~27.2) | 17.1% (17.1~17.1) |
| facebook/opt-125m | 배치 ≥ 8 | 5 | 16.1% (13.4~17.7) | 20.1% (17.3~22.9) | 16.0% (13.2~17.6) |

### 6.3 오차가 어디서 나나 — prefill vs decode (부호 있는 오차의 중앙값)

| model | n | prefill 오차 중앙값 | decode 오차 중앙값 | 더 큰 쪽 |
|---|---|---|---|---|
| facebook/opt-125m | 6 | -21.1% | -16.6% | prefill |

→ 예측기 담당에게 넘길 근거다. 부호가 +면 예측이 실측보다 크다 (과대 예측).

### 6.5 대조에서 제외한 행

없음

