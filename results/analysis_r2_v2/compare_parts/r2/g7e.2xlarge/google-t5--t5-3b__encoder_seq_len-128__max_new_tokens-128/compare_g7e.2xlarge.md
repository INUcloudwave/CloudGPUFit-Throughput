# 예측 처리량 vs 실측 처리량 — 예측 타깃 g7e.2xlarge / 실측 g7e.2xlarge (NVIDIA RTX PRO 6000 Blackwell Server Edition)

> 처리량 정의: 초당 처리 건수(rps) = batch ÷ 1회 forward 벽시계 시간 (H2D·D2H 포함).  
> 한 건 = 입력 1개 (이미지 1장 / 128토큰 문장 1개 / 오디오 2초). 토큰/초가 아니며, 디코딩(generate)은 포함하지 않는다.  
> 오차율 = |예측 − 실측| ÷ 실측. 실측 = 평형 지속 처리량 C (thermal_mode=warm, 평형 판정 통과).  
> 오차율은 예측기 출력과 실제 인스턴스 실측의 차이이며, 예측기 내부 ML 모델의 학습 오차가 아니다.

측정: 2026-11-16T19:22:22.012163+00:00, torch 2.7.1+cu128, driver 595.112.07
실측 행 6개 (ok 6 / oom 0 / error 0 / dry_run 0), 예측 성공 6개
중복으로 버린 실측 행: 0

## 1. 처리량 ★
| model | batch | n | 예측 P | A 중앙값 | C 중앙값 | C 평균 ± 표준편차 | C CV | P/C | 오차율(%) | 평형 판정 |
|---|---|---|---|---|---|---|---|---|---|---|
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=128] | 1 | 1 | 0.50 | 0.46 | — | — | - | — | — | - |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=128] | 8 | 1 | 3.90 | 3.48 | — | — | - | — | — | - |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=128] | 16 | 1 | 7.77 | 6.92 | — | — | - | — | — | - |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=128] | 32 | 1 | 15.37 | 13.77 | — | — | - | — | — | - |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=128] | 64 | 1 | 25.96 | 24.09 | — | — | - | — | — | - |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=128] | 128 | 1 | 38.30 | 25.84 | — | — | - | — | — | - |

요약 [google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=128]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +16.7% / MPE +16.7% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [전체]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +16.7% / MPE +16.7% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 

→ "예측 vs A" 가 유도식의 정확도.
→ "예측 vs C" 가 제품 사용자가 실제로 겪는 괴리.

## 2. 지연시간 (처리량 오차의 원인 진단)
| model | batch | pred_median | meas_median | err% | pred_p90 | meas_p90 | err% |
|---|---|---|---|---|---|---|---|
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=128] | 1 | 2013.14 | 2180.07 | -7.7% | 2019.27 | 2180.95 | -7.4% |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=128] | 8 | 2050.31 | 2295.62 | -10.7% | 2094.31 | 2297.21 | -8.8% |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=128] | 16 | 2058.39 | 2311.88 | -11.0% | 2182.27 | 2312.34 | -5.6% |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=128] | 32 | 2081.37 | 2324.29 | -10.5% | 2624.93 | 2326.39 | +12.8% |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=128] | 64 | 2465.48 | 2656.53 | -7.2% | 3660.22 | 2657.43 | +37.7% |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=128] | 128 | 3342.37 | 4953.16 | -32.5% | 5746.64 | 4953.29 | +16.0% |

## 3. 구간별 비율 (predicted / measured)
| model | batch | h2d | compute | d2h | host_gap (실측) | sync_ms (예측) | 비율 | 비고 |
|---|---|---|---|---|---|---|---|---|
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=128] | 1 | 0.054 | — | 0.014 | 0.05 | — | — |  |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=128] | 8 | 0.053 | — | 0.017 | 0.06 | — | — |  |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=128] | 16 | 0.057 | — | 0.026 | 0.05 | — | — |  |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=128] | 32 | 0.077 | — | 0.039 | 0.04 | — | — |  |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=128] | 64 | 0.107 | — | 0.050 | 0.05 | — | — |  |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=128] | 128 | 0.145 | — | 0.091 | 0.06 | — | — |  |

→ compute 열이 1.0에서 크게 벗어나면 host_schedule_scale 을 의심한다.
→ h2d/d2h 열이 벗어나면 bytes 정의 또는 대역폭 상수를 의심한다.
→ host_gap/sync_ms는 09부터 근사 대조가 가능하다 (04 트랩 D 갱신) — **MAPE에는 넣지 않는다**: host_gap엔 sync 반환 말고도 Python 루프 비용이 섞여 있어 정의가 정확히 같지 않다.

## 4. 정의 간 격차 (예측기에 대응값 없음)
| model | batch | A(단일) | B(버스트) | B_cold | C(지속) | pipelining_gain | throttle_ratio | throttle_ratio_cold | 예측기 오차 P/A−1 | 지속 하락 C/A |
|---|---|---|---|---|---|---|---|---|---|---|
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=128] | 1 | 0.46 | — | — | — | — | — | — | +8.3% | — |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=128] | 8 | 3.48 | — | — | — | — | — | — | +12.0% | — |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=128] | 16 | 6.92 | — | — | — | — | — | — | +12.3% | — |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=128] | 32 | 13.77 | — | — | — | — | — | — | +11.7% | — |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=128] | 64 | 24.09 | — | — | — | — | — | — | +7.7% | — |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=128] | 128 | 25.84 | — | — | — | — | — | — | +48.2% | — |

→ A→B 가 파이프라이닝 이득, B→C 가 스로틀링.
→ 제품의 처리량을 현실화하려면 이 두 계수가 필요하다.

## 5. 관찰 (해석 아님)
- bytes 불일치가 있었던 조건: 없음
- 예측기 warnings 원문:
  - google-t5/t5-3b batch=1: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - google-t5/t5-3b batch=8: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - google-t5/t5-3b batch=16: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - google-t5/t5-3b batch=32: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - google-t5/t5-3b batch=64: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - google-t5/t5-3b batch=128: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
- 실측 warnings 원문:
  - google-t5/t5-3b batch=1: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-3b batch=1: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-3b batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-3b batch=1: burn_in_shared_with_previous_run
  - google-t5/t5-3b batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-3b batch=8: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-3b batch=8: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-3b batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-3b batch=8: burn_in_shared_with_previous_run
  - google-t5/t5-3b batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-3b batch=16: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-3b batch=16: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-3b batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-3b batch=16: burn_in_shared_with_previous_run
  - google-t5/t5-3b batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-3b batch=32: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-3b batch=32: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-3b batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-3b batch=32: burn_in_shared_with_previous_run
  - google-t5/t5-3b batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-3b batch=64: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-3b batch=64: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-3b batch=64: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-3b batch=64: burn_in_shared_with_previous_run
  - google-t5/t5-3b batch=64: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-3b batch=128: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-3b batch=128: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-3b batch=128: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-3b batch=128: burn_in_shared_with_previous_run
  - google-t5/t5-3b batch=128: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
- OOM이 난 배치: 없음
- 예측 실패한 배치: 없음

## 6. 2라운드 대조 (schema v7)

오차 = (예측 − 실측) ÷ 실측. 처리량 오차는 **측정 기준(`measured_basis`)** 에 따른다: `single` = 2라운드 그 외 조건(A, 측정 5회 중앙값), `steady` = C 를 잰 대표 조건. 2라운드의 처리량 오차는 single 기준이다 — 1라운드에서 C/A ≈ 1 을 확인했기 때문 (대표 조건 C/A 는 `analyze` 의 `representative_ca.md`). p90 오차는 기록만 하고 요약 판정에 쓰지 않는다 (예측기가 `p90_status=diagnostic_uncalibrated` 로 표시).
지연은 배치 하나의 처리 시간이다. 요청이 대기열에서 기다리는 시간은 포함하지 않는다.

### 6.1 generate — 요청 지연·prefill·decode 상세

| model | batch | 기준 | 예측 지연 | 실측 지연 | 지연 오차 | prefill 예측/실측 | prefill 오차 | decode 예측/실측 | decode 오차 | TPOT 오차 | 처리량 오차 | 비고 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=128] | 1 | single | 2013.1 | 2180.1 | -7.7% | 22.0/29.6 | -25.5% | 1991.1/2150.3 | -7.4% | -7.4% | +8.3% |  |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=128] | 8 | single | 2050.3 | 2295.6 | -10.7% | 27.4/29.8 | -7.9% | 2022.9/2265.4 | -10.7% | -10.7% | +12.0% |  |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=128] | 16 | single | 2058.4 | 2311.9 | -11.0% | 38.6/40.1 | -3.7% | 2019.8/2271.5 | -11.1% | -11.1% | +12.3% |  |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=128] | 32 | single | 2081.4 | 2324.3 | -10.5% | 61.2/68.3 | -10.4% | 2020.1/2255.4 | -10.4% | -10.4% | +11.7% |  |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=128] | 64 | single | 2465.5 | 2656.5 | -7.2% | 110.9/130.2 | -14.8% | 2354.6/2526.0 | -6.8% | -6.8% | +7.7% |  |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=128] | 128 | single | 3342.4 | 4953.2 | -32.5% | 218.7/250.7 | -12.8% | 3123.7/4702.1 | -33.6% | -33.6% | +48.2% |  |

### 6.2 generate — 모델별 평균 절대오차 (범위), 배치 1 과 배치 8 이상

| model | 구분 | n | 요청 지연 | prefill | decode(토큰당 TPOT) |
|---|---|---|---|---|---|
| google-t5/t5-3b | 배치 1 | 1 | 7.7% (7.7~7.7) | 25.5% (25.5~25.5) | 7.4% (7.4~7.4) |
| google-t5/t5-3b | 배치 ≥ 8 | 5 | 14.4% (7.2~32.5) | 9.9% (3.7~14.8) | 14.5% (6.8~33.6) |

### 6.3 오차가 어디서 나나 — prefill vs decode (부호 있는 오차의 중앙값)

| model | n | prefill 오차 중앙값 | decode 오차 중앙값 | 더 큰 쪽 |
|---|---|---|---|---|
| google-t5/t5-3b | 6 | -11.6% | -10.6% | prefill |

→ 예측기 담당에게 넘길 근거다. 부호가 +면 예측이 실측보다 크다 (과대 예측).

### 6.5 대조에서 제외한 행

없음

