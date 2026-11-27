# 예측 처리량 vs 실측 처리량 — 예측 타깃 g7e.2xlarge / 실측 g7e.2xlarge (NVIDIA RTX PRO 6000 Blackwell Server Edition)

> 처리량 정의: 초당 처리 건수(rps) = batch ÷ 1회 forward 벽시계 시간 (H2D·D2H 포함).  
> 한 건 = 입력 1개 (이미지 1장 / 128토큰 문장 1개 / 오디오 2초). 토큰/초가 아니며, 디코딩(generate)은 포함하지 않는다.  
> 오차율 = |예측 − 실측| ÷ 실측. 실측 = 평형 지속 처리량 C (thermal_mode=warm, 평형 판정 통과).  
> 오차율은 예측기 출력과 실제 인스턴스 실측의 차이이며, 예측기 내부 ML 모델의 학습 오차가 아니다.

측정: 2026-11-16T19:32:58.982161+00:00, torch 2.7.1+cu128, driver 595.112.07
실측 행 6개 (ok 6 / oom 0 / error 0 / dry_run 0), 예측 성공 6개
중복으로 버린 실측 행: 0

## 1. 처리량 ★
| model | batch | n | 예측 P | A 중앙값 | C 중앙값 | C 평균 ± 표준편차 | C CV | P/C | 오차율(%) | 평형 판정 |
|---|---|---|---|---|---|---|---|---|---|---|
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=256] | 1 | 1 | 0.25 | 0.23 | — | — | - | — | — | - |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=256] | 8 | 1 | 1.95 | 1.73 | — | — | - | — | — | - |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=256] | 16 | 1 | 3.82 | 3.49 | — | — | - | — | — | - |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=256] | 32 | 1 | 7.14 | 6.32 | — | — | - | — | — | - |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=256] | 64 | 1 | 10.09 | 6.91 | — | — | - | — | — | - |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=256] | 128 | 1 | 12.59 | 7.33 | — | — | - | — | — | - |

요약 [google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=256]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +26.9% / MPE +26.9% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [전체]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +26.9% / MPE +26.9% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 

→ "예측 vs A" 가 유도식의 정확도.
→ "예측 vs C" 가 제품 사용자가 실제로 겪는 괴리.

## 2. 지연시간 (처리량 오차의 원인 진단)
| model | batch | pred_median | meas_median | err% | pred_p90 | meas_p90 | err% |
|---|---|---|---|---|---|---|---|
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=256] | 1 | 4020.69 | 4362.48 | -7.8% | 4035.12 | 4368.13 | -7.6% |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=256] | 8 | 4102.83 | 4612.64 | -11.1% | 4379.09 | 4613.68 | -5.1% |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=256] | 16 | 4190.85 | 4583.91 | -8.6% | 5118.44 | 4599.80 | +11.3% |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=256] | 32 | 4480.15 | 5066.73 | -11.6% | 7292.02 | 5170.13 | +41.0% |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=256] | 64 | 6342.78 | 9261.02 | -31.5% | 11233.79 | 9262.26 | +21.3% |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=256] | 128 | 10165.55 | 17456.35 | -41.8% | 19225.73 | 17457.71 | +10.1% |

## 3. 구간별 비율 (predicted / measured)
| model | batch | h2d | compute | d2h | host_gap (실측) | sync_ms (예측) | 비율 | 비고 |
|---|---|---|---|---|---|---|---|---|
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=256] | 1 | 0.047 | — | 0.015 | 0.06 | — | — |  |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=256] | 8 | 0.056 | — | 0.023 | 0.06 | — | — |  |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=256] | 16 | 0.078 | — | 0.040 | 0.05 | — | — |  |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=256] | 32 | 0.099 | — | 0.051 | 0.06 | — | — |  |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=256] | 64 | 0.155 | — | 0.089 | 0.09 | — | — |  |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=256] | 128 | 0.258 | — | 0.166 | 0.14 | — | — |  |

→ compute 열이 1.0에서 크게 벗어나면 host_schedule_scale 을 의심한다.
→ h2d/d2h 열이 벗어나면 bytes 정의 또는 대역폭 상수를 의심한다.
→ host_gap/sync_ms는 09부터 근사 대조가 가능하다 (04 트랩 D 갱신) — **MAPE에는 넣지 않는다**: host_gap엔 sync 반환 말고도 Python 루프 비용이 섞여 있어 정의가 정확히 같지 않다.

## 4. 정의 간 격차 (예측기에 대응값 없음)
| model | batch | A(단일) | B(버스트) | B_cold | C(지속) | pipelining_gain | throttle_ratio | throttle_ratio_cold | 예측기 오차 P/A−1 | 지속 하락 C/A |
|---|---|---|---|---|---|---|---|---|---|---|
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=256] | 1 | 0.23 | — | — | — | — | — | — | +8.5% | — |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=256] | 8 | 1.73 | — | — | — | — | — | — | +12.4% | — |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=256] | 16 | 3.49 | — | — | — | — | — | — | +9.4% | — |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=256] | 32 | 6.32 | — | — | — | — | — | — | +13.1% | — |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=256] | 64 | 6.91 | — | — | — | — | — | — | +46.0% | — |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=256] | 128 | 7.33 | — | — | — | — | — | — | +71.7% | — |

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
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=256] | 1 | single | 4020.7 | 4362.5 | -7.8% | 22.0/30.3 | -27.3% | 3998.7/4331.7 | -7.7% | -7.7% | +8.5% |  |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=256] | 8 | single | 4102.8 | 4612.6 | -11.1% | 40.3/42.9 | -6.1% | 4062.5/4569.3 | -11.1% | -11.1% | +12.4% |  |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=256] | 16 | single | 4190.8 | 4583.9 | -8.6% | 68.4/79.4 | -13.9% | 4122.5/4504.2 | -8.5% | -8.5% | +9.4% |  |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=256] | 32 | single | 4480.2 | 5066.7 | -11.6% | 127.6/149.9 | -14.9% | 4352.6/4916.5 | -11.5% | -11.5% | +13.1% |  |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=256] | 64 | single | 6342.8 | 9261.0 | -31.5% | 248.1/287.0 | -13.5% | 6094.6/8973.7 | -32.1% | -32.1% | +46.0% |  |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=256] | 128 | single | 10165.6 | 17456.3 | -41.8% | 493.8/592.1 | -16.6% | 9671.7/16863.8 | -42.6% | -42.6% | +71.7% |  |

### 6.2 generate — 모델별 평균 절대오차 (범위), 배치 1 과 배치 8 이상

| model | 구분 | n | 요청 지연 | prefill | decode(토큰당 TPOT) |
|---|---|---|---|---|---|
| google-t5/t5-3b | 배치 1 | 1 | 7.8% (7.8~7.8) | 27.3% (27.3~27.3) | 7.7% (7.7~7.7) |
| google-t5/t5-3b | 배치 ≥ 8 | 5 | 20.9% (8.6~41.8) | 13.0% (6.1~16.6) | 21.2% (8.5~42.6) |

### 6.3 오차가 어디서 나나 — prefill vs decode (부호 있는 오차의 중앙값)

| model | n | prefill 오차 중앙값 | decode 오차 중앙값 | 더 큰 쪽 |
|---|---|---|---|---|
| google-t5/t5-3b | 6 | -14.4% | -11.3% | prefill |

→ 예측기 담당에게 넘길 근거다. 부호가 +면 예측이 실측보다 크다 (과대 예측).

### 6.5 대조에서 제외한 행

없음

