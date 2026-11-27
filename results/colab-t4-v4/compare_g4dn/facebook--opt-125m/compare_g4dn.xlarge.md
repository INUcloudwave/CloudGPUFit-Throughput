# 예측 처리량 vs 실측 처리량 — 예측 타깃 g4dn.xlarge (Tesla T4) / 실측 colab-t4 (Tesla T4)

측정: 2026-10-06T05:13:50.438794+00:00, torch 2.11.0+cu130, driver 580.82.07
실측 행 6개 (ok 6 / oom 0 / error 0 / dry_run 0), 예측 성공 6개
중복으로 버린 실측 행: 0

> ⚠️ **실측 환경(['colab-t4'])이 예측 타깃('g4dn.xlarge')과 다릅니다 — 호스트가 달라 h2d/d2h·디스패치 값이 어긋나는 게 정상입니다 (트랩 G).**

## 1. 처리량 ★
| model | batch | 예측 rps | 실측 A(단일) | 오차% | 실측 C(지속) | 예측 vs C | throttle | 반복 | C 퍼짐 |
|---|---|---|---|---|---|---|---|---|---|
| facebook/opt-125m | 1 | 124.63 | 102.80 | +21.2% | 101.33 | +23.0% | 1.105 | 1 | - |
| facebook/opt-125m | 8 | 560.23 | 540.95 | +3.6% | 523.69 | +7.0% | 0.963 | 1 | - |
| facebook/opt-125m | 16 | 612.89 | 541.35 | +13.2% | 553.27 | +10.8% | 1.059 | 1 | - |
| facebook/opt-125m | 32 | 645.52 | 527.22 | +22.4% | 565.56 | +14.1% | 1.130 | 1 | - |
| facebook/opt-125m | 64 | 658.67 | 524.68 | +25.5% | 556.46 | +18.4% | 1.064 | 1 | - |
| facebook/opt-125m | 128 | 680.71 | 529.04 | +28.7% | 571.24 | +19.2% | 1.014 | 1 | - |

요약 [facebook/opt-125m]: 예측 vs A → MAPE +19.1% / MPE +19.1% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 +15.4% 높다
요약 [전체]: 예측 vs A → MAPE +19.1% / MPE +19.1% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 +15.4% 높다

→ "예측 vs A" 가 유도식의 정확도.
→ "예측 vs C" 가 제품 사용자가 실제로 겪는 괴리.

## 2. 지연시간 (처리량 오차의 원인 진단)
| model | batch | pred_median | meas_median | err% | pred_p90 | meas_p90 | err% |
|---|---|---|---|---|---|---|---|
| facebook/opt-125m | 1 | 8.02 | 9.73 | -17.5% | 12.20 | 10.21 | +19.4% |
| facebook/opt-125m | 8 | 14.28 | 14.79 | -3.4% | 20.96 | 17.45 | +20.1% |
| facebook/opt-125m | 16 | 26.11 | 29.56 | -11.7% | 38.31 | 29.88 | +28.2% |
| facebook/opt-125m | 32 | 49.57 | 60.70 | -18.3% | 72.75 | 61.43 | +18.4% |
| facebook/opt-125m | 64 | 97.17 | 121.98 | -20.3% | 142.59 | 127.01 | +12.3% |
| facebook/opt-125m | 128 | 188.04 | 241.95 | -22.3% | 275.95 | 242.94 | +13.6% |

## 3. 구간별 비율 (predicted / measured)
| model | batch | h2d | compute | d2h | host_gap (실측) | sync_ms (예측) | 비율 | 비고 |
|---|---|---|---|---|---|---|---|---|
| facebook/opt-125m | 1 | 0.080 | 0.831 | 0.532 | 0.03 | 0.01 | 0.199 | host_schedule_scale=1.000(vision_conv2d) |
| facebook/opt-125m | 8 | 0.057 | 0.963 | 1.810 | 0.03 | 0.01 | 0.182 | host_schedule_scale=1.000(vision_conv2d) |
| facebook/opt-125m | 16 | 0.086 | 0.877 | 1.911 | 0.03 | 0.01 | 0.219 | host_schedule_scale=1.000(vision_conv2d) |
| facebook/opt-125m | 32 | 0.099 | 0.809 | 1.958 | 0.03 | 0.01 | 0.169 | host_schedule_scale=1.000(vision_conv2d) |
| facebook/opt-125m | 64 | 0.129 | 0.788 | 1.975 | 0.04 | 0.01 | 0.153 | host_schedule_scale=1.000(vision_conv2d) |
| facebook/opt-125m | 128 | 0.183 | 0.768 | 1.983 | 0.05 | 0.01 | 0.104 | host_schedule_scale=1.000(vision_conv2d) |

→ compute 열이 1.0에서 크게 벗어나면 host_schedule_scale 을 의심한다.
→ h2d/d2h 열이 벗어나면 bytes 정의 또는 대역폭 상수를 의심한다.
→ host_gap/sync_ms는 09부터 근사 대조가 가능하다 (04 트랩 D 갱신) — **MAPE에는 넣지 않는다**: host_gap엔 sync 반환 말고도 Python 루프 비용이 섞여 있어 정의가 정확히 같지 않다.

## 4. 정의 간 격차 (예측기에 대응값 없음)
| model | batch | A(단일) | B(버스트) | B_cold | C(지속) | pipelining_gain | throttle_ratio | throttle_ratio_cold |
|---|---|---|---|---|---|---|---|---|
| facebook/opt-125m | 1 | 102.80 | 91.71 | 92.68 | 101.33 | 0.892 | 1.105 | 1.093 |
| facebook/opt-125m | 8 | 540.95 | 543.88 | 571.21 | 523.69 | 1.005 | 0.963 | 0.917 |
| facebook/opt-125m | 16 | 541.35 | 522.23 | 553.91 | 553.27 | 0.965 | 1.059 | 0.999 |
| facebook/opt-125m | 32 | 527.22 | 500.69 | 562.67 | 565.56 | 0.950 | 1.130 | 1.005 |
| facebook/opt-125m | 64 | 524.68 | 522.84 | 556.17 | 556.46 | 0.996 | 1.064 | 1.001 |
| facebook/opt-125m | 128 | 529.04 | 563.57 | 577.47 | 571.24 | 1.065 | 1.014 | 0.989 |

→ A→B 가 파이프라이닝 이득, B→C 가 스로틀링.
→ 제품의 처리량을 현실화하려면 이 두 계수가 필요하다.

## 5. 관찰 (해석 아님)
- bytes 불일치가 있었던 조건: ['facebook/opt-125m b1', 'facebook/opt-125m b8', 'facebook/opt-125m b16', 'facebook/opt-125m b32', 'facebook/opt-125m b64', 'facebook/opt-125m b128']
- 예측기 warnings 원문:
  - 없음
- 실측 warnings 원문:
  - facebook/opt-125m batch=1: input_bytes mismatch: expected 512 (predictor formula), measured 1024 (actual tensor)
  - facebook/opt-125m batch=8: input_bytes mismatch: expected 4096 (predictor formula), measured 8192 (actual tensor)
  - facebook/opt-125m batch=8: cooldown_timeout: last reading 55C vs target 43.0C (needs 2 consecutive readings <= target) after 30s; proceeding (M3)
  - facebook/opt-125m batch=16: input_bytes mismatch: expected 8192 (predictor formula), measured 16384 (actual tensor)
  - facebook/opt-125m batch=16: cooldown_timeout: last reading 70C vs target 43.0C (needs 2 consecutive readings <= target) after 30s; proceeding (M3)
  - facebook/opt-125m batch=32: input_bytes mismatch: expected 16384 (predictor formula), measured 32768 (actual tensor)
  - facebook/opt-125m batch=32: cooldown_timeout: last reading 71C vs target 43.0C (needs 2 consecutive readings <= target) after 30s; proceeding (M3)
  - facebook/opt-125m batch=64: input_bytes mismatch: expected 32768 (predictor formula), measured 65536 (actual tensor)
  - facebook/opt-125m batch=64: cooldown_timeout: last reading 72C vs target 43.0C (needs 2 consecutive readings <= target) after 30s; proceeding (M3)
  - facebook/opt-125m batch=128: input_bytes mismatch: expected 65536 (predictor formula), measured 131072 (actual tensor)
  - facebook/opt-125m batch=128: cooldown_timeout: last reading 72C vs target 43.0C (needs 2 consecutive readings <= target) after 30s; proceeding (M3)
- OOM이 난 배치: 없음
- 예측 실패한 배치: 없음
