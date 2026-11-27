# 예측 처리량 vs 실측 처리량 — 예측 타깃 g4dn.xlarge (Tesla T4) / 실측 colab-t4 (Tesla T4)

측정: 2026-10-06T05:36:15.966538+00:00, torch 2.11.0+cu130, driver 580.82.07
실측 행 6개 (ok 6 / oom 0 / error 0 / dry_run 0), 예측 성공 6개
중복으로 버린 실측 행: 0

> ⚠️ **실측 환경(['colab-t4'])이 예측 타깃('g4dn.xlarge')과 다릅니다 — 호스트가 달라 h2d/d2h·디스패치 값이 어긋나는 게 정상입니다 (트랩 G).**

## 1. 처리량 ★
| model | batch | 예측 rps | 실측 A(단일) | 오차% | 실측 C(지속) | 예측 vs C | throttle | 반복 | C 퍼짐 |
|---|---|---|---|---|---|---|---|---|---|
| google-t5/t5-small | 1 | 64.89 | 49.52 | +31.0% | 45.61 | +42.3% | 0.954 | 1 | - |
| google-t5/t5-small | 8 | 421.47 | 376.96 | +11.8% | 351.09 | +20.0% | 0.935 | 1 | - |
| google-t5/t5-small | 16 | 579.50 | 595.56 | -2.7% | 591.66 | -2.1% | 0.983 | 1 | - |
| google-t5/t5-small | 32 | 645.78 | 596.06 | +8.3% | 601.88 | +7.3% | 1.010 | 1 | - |
| google-t5/t5-small | 64 | 694.20 | 615.44 | +12.8% | 623.89 | +11.3% | 1.010 | 1 | - |
| google-t5/t5-small | 128 | 711.18 | 632.01 | +12.5% | 634.46 | +12.1% | 1.004 | 1 | - |

요약 [google-t5/t5-small]: 예측 vs A → MAPE +13.2% / MPE +12.3% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 +15.2% 높다
요약 [전체]: 예측 vs A → MAPE +13.2% / MPE +12.3% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 +15.2% 높다

→ "예측 vs A" 가 유도식의 정확도.
→ "예측 vs C" 가 제품 사용자가 실제로 겪는 괴리.

## 2. 지연시간 (처리량 오차의 원인 진단)
| model | batch | pred_median | meas_median | err% | pred_p90 | meas_p90 | err% |
|---|---|---|---|---|---|---|---|
| google-t5/t5-small | 1 | 15.41 | 20.19 | -23.7% | 22.62 | 21.66 | +4.4% |
| google-t5/t5-small | 8 | 18.98 | 21.22 | -10.6% | 27.86 | 22.30 | +24.9% |
| google-t5/t5-small | 16 | 27.61 | 26.87 | +2.8% | 40.52 | 27.19 | +49.0% |
| google-t5/t5-small | 32 | 49.55 | 53.69 | -7.7% | 72.72 | 54.14 | +34.3% |
| google-t5/t5-small | 64 | 92.19 | 103.99 | -11.3% | 135.29 | 104.95 | +28.9% |
| google-t5/t5-small | 128 | 179.98 | 202.53 | -11.1% | 264.13 | 203.16 | +30.0% |

## 3. 구간별 비율 (predicted / measured)
| model | batch | h2d | compute | d2h | host_gap (실측) | sync_ms (예측) | 비율 | 비고 |
|---|---|---|---|---|---|---|---|---|
| google-t5/t5-small | 1 | 0.058 | 0.767 | 0.364 | 0.03 | 0.01 | 0.187 | host_schedule_scale=1.000(vision_conv2d) |
| google-t5/t5-small | 8 | 0.075 | 0.895 | 1.194 | 0.02 | 0.01 | 0.253 | host_schedule_scale=1.000(vision_conv2d) |
| google-t5/t5-small | 16 | 0.074 | 1.027 | 1.903 | 0.03 | 0.01 | 0.166 | host_schedule_scale=1.000(vision_conv2d) |
| google-t5/t5-small | 32 | 0.079 | 0.919 | 1.913 | 0.07 | 0.01 | 0.079 | host_schedule_scale=1.000(vision_conv2d) |
| google-t5/t5-small | 64 | 0.092 | 0.882 | 1.970 | 0.11 | 0.01 | 0.051 | host_schedule_scale=1.000(vision_conv2d) |
| google-t5/t5-small | 128 | 0.165 | 0.883 | 1.982 | 0.11 | 0.01 | 0.049 | host_schedule_scale=1.000(vision_conv2d) |

→ compute 열이 1.0에서 크게 벗어나면 host_schedule_scale 을 의심한다.
→ h2d/d2h 열이 벗어나면 bytes 정의 또는 대역폭 상수를 의심한다.
→ host_gap/sync_ms는 09부터 근사 대조가 가능하다 (04 트랩 D 갱신) — **MAPE에는 넣지 않는다**: host_gap엔 sync 반환 말고도 Python 루프 비용이 섞여 있어 정의가 정확히 같지 않다.

## 4. 정의 간 격차 (예측기에 대응값 없음)
| model | batch | A(단일) | B(버스트) | B_cold | C(지속) | pipelining_gain | throttle_ratio | throttle_ratio_cold |
|---|---|---|---|---|---|---|---|---|
| google-t5/t5-small | 1 | 49.52 | 47.79 | 47.61 | 45.61 | 0.965 | 0.954 | 0.958 |
| google-t5/t5-small | 8 | 376.96 | 375.66 | 370.45 | 351.09 | 0.997 | 0.935 | 0.948 |
| google-t5/t5-small | 16 | 595.56 | 602.14 | 607.64 | 591.66 | 1.011 | 0.983 | 0.974 |
| google-t5/t5-small | 32 | 596.06 | 595.71 | 605.12 | 601.88 | 0.999 | 1.010 | 0.995 |
| google-t5/t5-small | 64 | 615.44 | 617.47 | 624.12 | 623.89 | 1.003 | 1.010 | 1.000 |
| google-t5/t5-small | 128 | 632.01 | 631.98 | 635.79 | 634.46 | 1.000 | 1.004 | 0.998 |

→ A→B 가 파이프라이닝 이득, B→C 가 스로틀링.
→ 제품의 처리량을 현실화하려면 이 두 계수가 필요하다.

## 5. 관찰 (해석 아님)
- bytes 불일치가 있었던 조건: ['google-t5/t5-small b1', 'google-t5/t5-small b8', 'google-t5/t5-small b16', 'google-t5/t5-small b32', 'google-t5/t5-small b64', 'google-t5/t5-small b128']
- 예측기 warnings 원문:
  - 없음
- 실측 warnings 원문:
  - google-t5/t5-small batch=1: input_bytes mismatch: expected 1024 (predictor formula), measured 2048 (actual tensor)
  - google-t5/t5-small batch=1: cooldown_target_above_60c: target 77.0C > 60C — idle temperature is already high, so B_cold is hard to call 'cold'
  - google-t5/t5-small batch=8: input_bytes mismatch: expected 8192 (predictor formula), measured 16384 (actual tensor)
  - google-t5/t5-small batch=8: cooldown_target_above_60c: target 77.0C > 60C — idle temperature is already high, so B_cold is hard to call 'cold'
  - google-t5/t5-small batch=16: input_bytes mismatch: expected 16384 (predictor formula), measured 32768 (actual tensor)
  - google-t5/t5-small batch=16: cooldown_target_above_60c: target 77.0C > 60C — idle temperature is already high, so B_cold is hard to call 'cold'
  - google-t5/t5-small batch=32: input_bytes mismatch: expected 32768 (predictor formula), measured 65536 (actual tensor)
  - google-t5/t5-small batch=32: cooldown_target_above_60c: target 77.0C > 60C — idle temperature is already high, so B_cold is hard to call 'cold'
  - google-t5/t5-small batch=64: input_bytes mismatch: expected 65536 (predictor formula), measured 131072 (actual tensor)
  - google-t5/t5-small batch=64: cooldown_target_above_60c: target 77.0C > 60C — idle temperature is already high, so B_cold is hard to call 'cold'
  - google-t5/t5-small batch=128: input_bytes mismatch: expected 131072 (predictor formula), measured 262144 (actual tensor)
  - google-t5/t5-small batch=128: cooldown_target_above_60c: target 77.0C > 60C — idle temperature is already high, so B_cold is hard to call 'cold'
- OOM이 난 배치: 없음
- 예측 실패한 배치: 없음
