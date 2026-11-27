# 예측 처리량 vs 실측 처리량 — 예측 타깃 g7e.2xlarge (NVIDIA RTX PRO 6000 Blackwell Server Edition) / 실측 g7e.2xlarge (NVIDIA RTX PRO 6000 Blackwell Server Edition)

> 처리량 정의: 초당 처리 건수(rps) = batch ÷ 1회 forward 벽시계 시간 (H2D·D2H 포함).  
> 한 건 = 입력 1개 (이미지 1장 / 128토큰 문장 1개 / 오디오 2초). 토큰/초가 아니며, 디코딩(generate)은 포함하지 않는다.  
> 오차율 = |예측 − 실측| ÷ 실측. 실측 = 평형 지속 처리량 C (thermal_mode=warm, 평형 판정 통과).  
> 오차율은 예측기 출력과 실제 인스턴스 실측의 차이이며, 예측기 내부 ML 모델의 학습 오차가 아니다.

측정: 2026-11-16T20:14:53.902542+00:00, torch 2.7.1+cu128, driver 595.112.07
실측 행 6개 (ok 6 / oom 0 / error 0 / dry_run 0), 예측 성공 6개
중복으로 버린 실측 행: 0

## 1. 처리량 ★
| model | batch | n | 예측 P | A 중앙값 | C 중앙값 | C 평균 ± 표준편차 | C CV | P/C | 오차율(%) | 평형 판정 |
|---|---|---|---|---|---|---|---|---|---|---|
| google/vit-large-patch16-224 | 1 | 1 | 233.19 | 229.53 | — | — | - | — | — | - |
| google/vit-large-patch16-224 | 8 | 1 | 1138.48 | 1337.91 | — | — | - | — | — | - |
| google/vit-large-patch16-224 | 16 | 1 | 1539.96 | 1504.19 | — | — | - | — | — | - |
| google/vit-large-patch16-224 | 32 | 1 | 1838.93 | 1861.31 | 1862.88 | 1862.88 ± - | - | 0.987 | 1.3 | 통과 |
| google/vit-large-patch16-224 | 64 | 1 | 2068.58 | 1932.97 | — | — | - | — | — | - |
| google/vit-large-patch16-224 | 128 | 1 | 2008.56 | 2071.67 | — | — | - | — | — | - |

요약 [google/vit-large-patch16-224]: 오차율(|P−C|/C) 평균 ± 표준편차 1.3% ± - (n=1 조건)
      예측 vs A → MAPE +5.0% / MPE -1.4% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 -1.3% 낮다
요약 [전체]: 오차율(|P−C|/C) 평균 ± 표준편차 1.3% ± - (n=1 조건)
      예측 vs A → MAPE +5.0% / MPE -1.4% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 -1.3% 낮다

→ "예측 vs A" 가 유도식의 정확도.
→ "예측 vs C" 가 제품 사용자가 실제로 겪는 괴리.

## 2. 지연시간 (처리량 오차의 원인 진단)
| model | batch | pred_median | meas_median | err% | pred_p90 | meas_p90 | err% |
|---|---|---|---|---|---|---|---|
| google/vit-large-patch16-224 | 1 | 4.29 | 4.36 | -1.6% | 4.72 | 4.36 | +8.2% |
| google/vit-large-patch16-224 | 8 | 7.03 | 5.98 | +17.5% | 7.80 | 5.99 | +30.3% |
| google/vit-large-patch16-224 | 16 | 10.39 | 10.64 | -2.3% | 11.43 | 10.65 | +7.4% |
| google/vit-large-patch16-224 | 32 | 17.40 | 17.19 | +1.2% | 19.14 | 17.22 | +11.2% |
| google/vit-large-patch16-224 | 64 | 30.94 | 33.11 | -6.6% | 34.03 | 33.11 | +2.8% |
| google/vit-large-patch16-224 | 128 | 63.73 | 61.79 | +3.1% | 70.10 | 61.82 | +13.4% |

## 3. 구간별 비율 (predicted / measured)
| model | batch | h2d | compute | d2h | host_gap (실측) | sync_ms (예측) | 비율 | 비고 |
|---|---|---|---|---|---|---|---|---|
| google/vit-large-patch16-224 | 1 | 0.460 | 0.999 | 0.008 | 0.02 | 0.00 | 0.152 | host_schedule_scale=1.000(vision_conv2d) |
| google/vit-large-patch16-224 | 8 | 0.770 | 1.182 | 0.155 | 0.02 | 0.00 | 0.173 | host_schedule_scale=1.000(vision_conv2d) |
| google/vit-large-patch16-224 | 16 | 0.820 | 0.981 | 0.109 | 0.02 | 0.00 | 0.152 | host_schedule_scale=1.000(vision_conv2d) |
| google/vit-large-patch16-224 | 32 | 0.901 | 1.015 | 0.226 | 0.02 | 0.00 | 0.148 | host_schedule_scale=1.000(vision_conv2d) |
| google/vit-large-patch16-224 | 64 | 0.947 | 0.935 | 0.419 | 0.02 | 0.00 | 0.152 | host_schedule_scale=1.000(vision_conv2d) |
| google/vit-large-patch16-224 | 128 | 0.971 | 1.032 | 0.736 | 0.02 | 0.00 | 0.139 | host_schedule_scale=1.000(vision_conv2d) |

→ compute 열이 1.0에서 크게 벗어나면 host_schedule_scale 을 의심한다.
→ h2d/d2h 열이 벗어나면 bytes 정의 또는 대역폭 상수를 의심한다.
→ host_gap/sync_ms는 09부터 근사 대조가 가능하다 (04 트랩 D 갱신) — **MAPE에는 넣지 않는다**: host_gap엔 sync 반환 말고도 Python 루프 비용이 섞여 있어 정의가 정확히 같지 않다.

## 4. 정의 간 격차 (예측기에 대응값 없음)
| model | batch | A(단일) | B(버스트) | B_cold | C(지속) | pipelining_gain | throttle_ratio | throttle_ratio_cold | 예측기 오차 P/A−1 | 지속 하락 C/A |
|---|---|---|---|---|---|---|---|---|---|---|
| google/vit-large-patch16-224 | 1 | 229.53 | — | — | — | — | — | — | +1.6% | — |
| google/vit-large-patch16-224 | 8 | 1337.91 | — | — | — | — | — | — | -14.9% | — |
| google/vit-large-patch16-224 | 16 | 1504.19 | — | — | — | — | — | — | +2.4% | — |
| google/vit-large-patch16-224 | 32 | 1861.31 | 1863.78 | — | 1862.88 | 1.001 | 1.000 | — | -1.2% | 1.001 |
| google/vit-large-patch16-224 | 64 | 1932.97 | — | — | — | — | — | — | +7.0% | — |
| google/vit-large-patch16-224 | 128 | 2071.67 | — | — | — | — | — | — | -3.0% | — |

→ A→B 가 파이프라이닝 이득, B→C 가 스로틀링.
→ 제품의 처리량을 현실화하려면 이 두 계수가 필요하다.

## 5. 관찰 (해석 아님)
- bytes 불일치가 있었던 조건: 없음
- 예측기 warnings 원문:
  - google/vit-large-patch16-224 batch=1: Eager P90 for this target has no E2E calibration data yet (identity factor); use predicted_median_ms.
  - google/vit-large-patch16-224 batch=8: Eager P90 for this target has no E2E calibration data yet (identity factor); use predicted_median_ms.
  - google/vit-large-patch16-224 batch=16: Eager P90 for this target has no E2E calibration data yet (identity factor); use predicted_median_ms.
  - google/vit-large-patch16-224 batch=32: Eager P90 for this target has no E2E calibration data yet (identity factor); use predicted_median_ms.
  - google/vit-large-patch16-224 batch=64: Eager P90 for this target has no E2E calibration data yet (identity factor); use predicted_median_ms.
  - google/vit-large-patch16-224 batch=128: Eager P90 for this target has no E2E calibration data yet (identity factor); use predicted_median_ms.
- 실측 warnings 원문:
  - google/vit-large-patch16-224 batch=1: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google/vit-large-patch16-224 batch=1: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google/vit-large-patch16-224 batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google/vit-large-patch16-224 batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable
  - google/vit-large-patch16-224 batch=8: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google/vit-large-patch16-224 batch=8: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google/vit-large-patch16-224 batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google/vit-large-patch16-224 batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable
  - google/vit-large-patch16-224 batch=16: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google/vit-large-patch16-224 batch=16: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google/vit-large-patch16-224 batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google/vit-large-patch16-224 batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable
  - google/vit-large-patch16-224 batch=32: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google/vit-large-patch16-224 batch=32: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google/vit-large-patch16-224 batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google/vit-large-patch16-224 batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable
  - google/vit-large-patch16-224 batch=64: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google/vit-large-patch16-224 batch=64: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google/vit-large-patch16-224 batch=64: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google/vit-large-patch16-224 batch=64: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable
  - google/vit-large-patch16-224 batch=128: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google/vit-large-patch16-224 batch=128: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google/vit-large-patch16-224 batch=128: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google/vit-large-patch16-224 batch=128: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable
- OOM이 난 배치: 없음
- 예측 실패한 배치: 없음

## 6. 2라운드 대조 (schema v7)

오차 = (예측 − 실측) ÷ 실측. 처리량 오차는 **측정 기준(`measured_basis`)** 에 따른다: `single` = 2라운드 그 외 조건(A, 측정 5회 중앙값), `steady` = C 를 잰 대표 조건. 2라운드의 처리량 오차는 single 기준이다 — 1라운드에서 C/A ≈ 1 을 확인했기 때문 (대표 조건 C/A 는 `analyze` 의 `representative_ca.md`). p90 오차는 기록만 하고 요약 판정에 쓰지 않는다 (예측기가 `p90_status=diagnostic_uncalibrated` 로 표시).
지연은 배치 하나의 처리 시간이다. 요청이 대기열에서 기다리는 시간은 포함하지 않는다.

### 6.5 대조에서 제외한 행

없음

