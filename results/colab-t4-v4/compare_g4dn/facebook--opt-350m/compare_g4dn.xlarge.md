# 예측 처리량 vs 실측 처리량 — 예측 타깃 g4dn.xlarge (Tesla T4) / 실측 colab-t4 (Tesla T4)

측정: 2026-10-06T05:25:24.337718+00:00, torch 2.11.0+cu130, driver 580.82.07
실측 행 6개 (ok 6 / oom 0 / error 0 / dry_run 0), 예측 성공 6개
중복으로 버린 실측 행: 0

> ⚠️ **실측 환경(['colab-t4'])이 예측 타깃('g4dn.xlarge')과 다릅니다 — 호스트가 달라 h2d/d2h·디스패치 값이 어긋나는 게 정상입니다 (트랩 G).**

## 1. 처리량 ★
| model | batch | 예측 rps | 실측 A(단일) | 오차% | 실측 C(지속) | 예측 vs C | throttle | 반복 | C 퍼짐 |
|---|---|---|---|---|---|---|---|---|---|
| facebook/opt-350m | 1 | 54.02 | 52.28 | +3.3% | 47.83 | +13.0% | 0.939 | 1 | - |
| facebook/opt-350m | 8 | 198.09 | 171.12 | +15.8% | 177.37 | +11.7% | 1.103 | 1 | - |
| facebook/opt-350m | 16 | 201.78 | 167.05 | +20.8% | 175.34 | +15.1% | 1.111 | 1 | - |
| facebook/opt-350m | 32 | 208.08 | 160.05 | +30.0% | 172.83 | +20.4% | 1.029 | 1 | - |
| facebook/opt-350m | 64 | 210.65 | 164.85 | +27.8% | 171.08 | +23.1% | 0.978 | 1 | - |
| facebook/opt-350m | 128 | 212.95 | 178.80 | +19.1% | 177.88 | +19.7% | 0.994 | 1 | - |

요약 [facebook/opt-350m]: 예측 vs A → MAPE +19.5% / MPE +19.5% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 +17.2% 높다
요약 [전체]: 예측 vs A → MAPE +19.5% / MPE +19.5% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 +17.2% 높다

→ "예측 vs A" 가 유도식의 정확도.
→ "예측 vs C" 가 제품 사용자가 실제로 겪는 괴리.

## 2. 지연시간 (처리량 오차의 원인 진단)
| model | batch | pred_median | meas_median | err% | pred_p90 | meas_p90 | err% |
|---|---|---|---|---|---|---|---|
| facebook/opt-350m | 1 | 18.51 | 19.13 | -3.2% | 27.17 | 20.54 | +32.2% |
| facebook/opt-350m | 8 | 40.39 | 46.75 | -13.6% | 59.31 | 47.17 | +25.7% |
| facebook/opt-350m | 16 | 79.29 | 95.78 | -17.2% | 116.37 | 97.26 | +19.6% |
| facebook/opt-350m | 32 | 153.79 | 199.94 | -23.1% | 225.69 | 202.80 | +11.3% |
| facebook/opt-350m | 64 | 303.83 | 388.24 | -21.7% | 445.87 | 396.25 | +12.5% |
| facebook/opt-350m | 128 | 601.09 | 715.90 | -16.0% | 882.12 | 734.21 | +20.1% |

## 3. 구간별 비율 (predicted / measured)
| model | batch | h2d | compute | d2h | host_gap (실측) | sync_ms (예측) | 비율 | 비고 |
|---|---|---|---|---|---|---|---|---|
| facebook/opt-350m | 1 | 0.075 | 0.972 | 0.654 | 0.03 | 0.01 | 0.190 | host_schedule_scale=1.000(vision_conv2d) |
| facebook/opt-350m | 8 | 0.074 | 0.860 | 3.625 | 0.02 | 0.01 | 0.223 | host_schedule_scale=1.000(vision_conv2d) |
| facebook/opt-350m | 16 | 0.076 | 0.823 | 3.749 | 0.03 | 0.01 | 0.202 | host_schedule_scale=1.000(vision_conv2d) |
| facebook/opt-350m | 32 | 0.085 | 0.764 | 3.896 | 0.04 | 0.01 | 0.126 | host_schedule_scale=1.000(vision_conv2d) |
| facebook/opt-350m | 64 | 0.112 | 0.778 | 3.772 | 0.05 | 0.01 | 0.109 | host_schedule_scale=1.000(vision_conv2d) |
| facebook/opt-350m | 128 | 0.161 | 0.834 | 3.947 | 0.05 | 0.01 | 0.103 | host_schedule_scale=1.000(vision_conv2d) |

→ compute 열이 1.0에서 크게 벗어나면 host_schedule_scale 을 의심한다.
→ h2d/d2h 열이 벗어나면 bytes 정의 또는 대역폭 상수를 의심한다.
→ host_gap/sync_ms는 09부터 근사 대조가 가능하다 (04 트랩 D 갱신) — **MAPE에는 넣지 않는다**: host_gap엔 sync 반환 말고도 Python 루프 비용이 섞여 있어 정의가 정확히 같지 않다.

## 4. 정의 간 격차 (예측기에 대응값 없음)
| model | batch | A(단일) | B(버스트) | B_cold | C(지속) | pipelining_gain | throttle_ratio | throttle_ratio_cold |
|---|---|---|---|---|---|---|---|---|
| facebook/opt-350m | 1 | 52.28 | 50.92 | 45.80 | 47.83 | 0.974 | 0.939 | 1.044 |
| facebook/opt-350m | 8 | 171.12 | 160.81 | 178.67 | 177.37 | 0.940 | 1.103 | 0.993 |
| facebook/opt-350m | 16 | 167.05 | 157.86 | 175.82 | 175.34 | 0.945 | 1.111 | 0.997 |
| facebook/opt-350m | 32 | 160.05 | 167.98 | 173.84 | 172.83 | 1.050 | 1.029 | 0.994 |
| facebook/opt-350m | 64 | 164.85 | 175.01 | 174.54 | 171.08 | 1.062 | 0.978 | 0.980 |
| facebook/opt-350m | 128 | 178.80 | 178.92 | 181.31 | 177.88 | 1.001 | 0.994 | 0.981 |

→ A→B 가 파이프라이닝 이득, B→C 가 스로틀링.
→ 제품의 처리량을 현실화하려면 이 두 계수가 필요하다.

## 5. 관찰 (해석 아님)
- bytes 불일치가 있었던 조건: ['facebook/opt-350m b1', 'facebook/opt-350m b8', 'facebook/opt-350m b16', 'facebook/opt-350m b32', 'facebook/opt-350m b64', 'facebook/opt-350m b128']
- 예측기 warnings 원문:
  - 없음
- 실측 warnings 원문:
  - facebook/opt-350m batch=1: input_bytes mismatch: expected 512 (predictor formula), measured 1024 (actual tensor)
  - facebook/opt-350m batch=1: output_bytes mismatch: expected 262144 (predictor formula), measured 131072 (actual tensor)
  - facebook/opt-350m batch=1: cooldown_target_above_60c: target 78.0C > 60C — idle temperature is already high, so B_cold is hard to call 'cold'
  - facebook/opt-350m batch=8: input_bytes mismatch: expected 4096 (predictor formula), measured 8192 (actual tensor)
  - facebook/opt-350m batch=8: output_bytes mismatch: expected 2097152 (predictor formula), measured 1048576 (actual tensor)
  - facebook/opt-350m batch=8: cooldown_target_above_60c: target 78.0C > 60C — idle temperature is already high, so B_cold is hard to call 'cold'
  - facebook/opt-350m batch=16: input_bytes mismatch: expected 8192 (predictor formula), measured 16384 (actual tensor)
  - facebook/opt-350m batch=16: output_bytes mismatch: expected 4194304 (predictor formula), measured 2097152 (actual tensor)
  - facebook/opt-350m batch=16: cooldown_target_above_60c: target 78.0C > 60C — idle temperature is already high, so B_cold is hard to call 'cold'
  - facebook/opt-350m batch=32: input_bytes mismatch: expected 16384 (predictor formula), measured 32768 (actual tensor)
  - facebook/opt-350m batch=32: output_bytes mismatch: expected 8388608 (predictor formula), measured 4194304 (actual tensor)
  - facebook/opt-350m batch=32: cooldown_target_above_60c: target 78.0C > 60C — idle temperature is already high, so B_cold is hard to call 'cold'
  - facebook/opt-350m batch=64: input_bytes mismatch: expected 32768 (predictor formula), measured 65536 (actual tensor)
  - facebook/opt-350m batch=64: output_bytes mismatch: expected 16777216 (predictor formula), measured 8388608 (actual tensor)
  - facebook/opt-350m batch=64: cooldown_target_above_60c: target 78.0C > 60C — idle temperature is already high, so B_cold is hard to call 'cold'
  - facebook/opt-350m batch=128: input_bytes mismatch: expected 65536 (predictor formula), measured 131072 (actual tensor)
  - facebook/opt-350m batch=128: output_bytes mismatch: expected 33554432 (predictor formula), measured 16777216 (actual tensor)
  - facebook/opt-350m batch=128: cooldown_target_above_60c: target 78.0C > 60C — idle temperature is already high, so B_cold is hard to call 'cold'
- OOM이 난 배치: 없음
- 예측 실패한 배치: 없음
