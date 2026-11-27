# 예측 처리량 vs 실측 처리량 — 예측 타깃 g4dn.xlarge (Tesla T4) / 실측 colab-t4 (Tesla T4)

> 처리량 정의: 초당 처리 건수(rps) = batch ÷ 1회 forward 벽시계 시간 (H2D·D2H 포함).  
> 한 건 = 입력 1개 (이미지 1장 / 128토큰 문장 1개 / 오디오 2초). 토큰/초가 아니며, 디코딩(generate)은 포함하지 않는다.  
> 오차율 = |예측 − 실측| ÷ 실측. 실측 = 평형 지속 처리량 C (thermal_mode=warm, 평형 판정 통과).  
> 오차율은 예측기 출력과 실제 인스턴스 실측의 차이이며, 예측기 내부 ML 모델의 학습 오차가 아니다.

측정: 2026-10-06T05:36:15.966538+00:00, torch 2.11.0+cu130, driver 580.82.07
실측 행 6개 (ok 6 / oom 0 / error 0 / dry_run 0), 예측 성공 6개
중복으로 버린 실측 행: 0

> ⚠️ **실측 환경(['colab-t4'])이 예측 타깃('g4dn.xlarge')과 다릅니다 — 호스트가 달라 h2d/d2h·디스패치 값이 어긋나는 게 정상입니다 (트랩 G).**

> ⚠️ **stale_workload_definition: google-t5/t5-small 6행 — 예측기 v6와 정의가 달라 대조 무효 (표에는 남기고 오차 요약에서 제외했다)**

## 1. 처리량 ★
| model | batch | n | 예측 P | A 중앙값 | C 중앙값 | C 평균 ± 표준편차 | C CV | P/C | 오차율(%) | 평형 판정 |
|---|---|---|---|---|---|---|---|---|---|---|
| google-t5/t5-small ⚠구정의(v1) | 1 | 1 | 81.74 | 49.52 | 45.61 | 45.61 ± - | - | — | — | - |
| google-t5/t5-small ⚠구정의(v1) | 8 | 1 | 559.83 | 376.96 | 351.09 | 351.09 ± - | - | — | — | - |
| google-t5/t5-small ⚠구정의(v1) | 16 | 1 | 873.45 | 595.56 | 591.66 | 591.66 ± - | - | — | — | - |
| google-t5/t5-small ⚠구정의(v1) | 32 | 1 | 1113.06 | 596.06 | 601.88 | 601.88 ± - | - | — | — | - |
| google-t5/t5-small ⚠구정의(v1) | 64 | 1 | 1319.74 | 615.44 | 623.89 | 623.89 ± - | - | — | — | - |
| google-t5/t5-small ⚠구정의(v1) | 128 | 1 | 1418.37 | 632.01 | 634.46 | 634.46 ± - | - | — | — | - |

요약 [google-t5/t5-small]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE — / MPE — (n=0/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 높다
요약 [전체]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE — / MPE — (n=0/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 높다

→ "예측 vs A" 가 유도식의 정확도.
→ "예측 vs C" 가 제품 사용자가 실제로 겪는 괴리.

## 2. 지연시간 (처리량 오차의 원인 진단)
| model | batch | pred_median | meas_median | err% | pred_p90 | meas_p90 | err% |
|---|---|---|---|---|---|---|---|
| google-t5/t5-small ⚠구정의(v1) | 1 | 12.23 | 20.19 | — | 18.51 | 21.66 | — |
| google-t5/t5-small ⚠구정의(v1) | 8 | 14.29 | 21.22 | — | 22.52 | 22.30 | — |
| google-t5/t5-small ⚠구정의(v1) | 16 | 18.32 | 26.87 | — | 27.10 | 27.19 | — |
| google-t5/t5-small ⚠구정의(v1) | 32 | 28.75 | 53.69 | — | 42.19 | 54.14 | — |
| google-t5/t5-small ⚠구정의(v1) | 64 | 48.49 | 103.99 | — | 71.17 | 104.95 | — |
| google-t5/t5-small ⚠구정의(v1) | 128 | 90.24 | 202.53 | — | 132.43 | 203.16 | — |

## 3. 구간별 비율 (predicted / measured)
| model | batch | h2d | compute | d2h | host_gap (실측) | sync_ms (예측) | 비율 | 비고 |
|---|---|---|---|---|---|---|---|---|
| google-t5/t5-small ⚠구정의(v1) | 1 | — | — | — | 0.03 | 0.01 | 0.187 | host_schedule_scale=1.000(vision_conv2d) |
| google-t5/t5-small ⚠구정의(v1) | 8 | — | — | — | 0.02 | 0.01 | 0.253 | host_schedule_scale=1.000(vision_conv2d) |
| google-t5/t5-small ⚠구정의(v1) | 16 | — | — | — | 0.03 | 0.01 | 0.166 | host_schedule_scale=1.000(vision_conv2d) |
| google-t5/t5-small ⚠구정의(v1) | 32 | — | — | — | 0.07 | 0.01 | 0.079 | host_schedule_scale=1.000(vision_conv2d) |
| google-t5/t5-small ⚠구정의(v1) | 64 | — | — | — | 0.11 | 0.01 | 0.051 | host_schedule_scale=1.000(vision_conv2d) |
| google-t5/t5-small ⚠구정의(v1) | 128 | — | — | — | 0.11 | 0.01 | 0.049 | host_schedule_scale=1.000(vision_conv2d) |

→ compute 열이 1.0에서 크게 벗어나면 host_schedule_scale 을 의심한다.
→ h2d/d2h 열이 벗어나면 bytes 정의 또는 대역폭 상수를 의심한다.
→ host_gap/sync_ms는 09부터 근사 대조가 가능하다 (04 트랩 D 갱신) — **MAPE에는 넣지 않는다**: host_gap엔 sync 반환 말고도 Python 루프 비용이 섞여 있어 정의가 정확히 같지 않다.

## 4. 정의 간 격차 (예측기에 대응값 없음)
| model | batch | A(단일) | B(버스트) | B_cold | C(지속) | pipelining_gain | throttle_ratio | throttle_ratio_cold | 예측기 오차 P/A−1 | 지속 하락 C/A |
|---|---|---|---|---|---|---|---|---|---|---|
| google-t5/t5-small ⚠구정의(v1) | 1 | 49.52 | 47.79 | 47.61 | 45.61 | 0.965 | 0.954 | 0.958 | — | 0.921 |
| google-t5/t5-small ⚠구정의(v1) | 8 | 376.96 | 375.66 | 370.45 | 351.09 | 0.997 | 0.935 | 0.948 | — | 0.931 |
| google-t5/t5-small ⚠구정의(v1) | 16 | 595.56 | 602.14 | 607.64 | 591.66 | 1.011 | 0.983 | 0.974 | — | 0.993 |
| google-t5/t5-small ⚠구정의(v1) | 32 | 596.06 | 595.71 | 605.12 | 601.88 | 0.999 | 1.010 | 0.995 | — | 1.010 |
| google-t5/t5-small ⚠구정의(v1) | 64 | 615.44 | 617.47 | 624.12 | 623.89 | 1.003 | 1.010 | 1.000 | — | 1.014 |
| google-t5/t5-small ⚠구정의(v1) | 128 | 632.01 | 631.98 | 635.79 | 634.46 | 1.000 | 1.004 | 0.998 | — | 1.004 |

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
