# 예측 처리량 vs 실측 처리량 — 예측 타깃 g6.xlarge (NVIDIA L4) / 실측 g6.xlarge (NVIDIA L4)

> 처리량 정의: 초당 처리 건수(rps) = batch ÷ 1회 forward 벽시계 시간 (H2D·D2H 포함).  
> 한 건 = 입력 1개 (이미지 1장 / 128토큰 문장 1개 / 오디오 2초). 토큰/초가 아니며, 디코딩(generate)은 포함하지 않는다.  
> 오차율 = |예측 − 실측| ÷ 실측. 실측 = 평형 지속 처리량 C (thermal_mode=warm, 평형 판정 통과).  
> 오차율은 예측기 출력과 실제 인스턴스 실측의 차이이며, 예측기 내부 ML 모델의 학습 오차가 아니다.

측정: 2026-11-03T15:38:01.013096+00:00, torch 2.6.0+cu124, driver 595.112.07
실측 행 12개 (ok 10 / oom 0 / error 2 / dry_run 0), 예측 성공 12개
중복으로 버린 실측 행: 0

## 1. 처리량 ★
| model | batch | n | 예측 P | A 중앙값 | C 중앙값 | C 평균 ± 표준편차 | C CV | P/C | 오차율(%) | 평형 판정 |
|---|---|---|---|---|---|---|---|---|---|---|
| facebook/opt-125m | 1 | 1 | 138.57 | 130.05 | 135.09 | 135.09 ± - | - | 1.026 | 2.6 | 통과 (연장 2) |
| facebook/opt-125m | 8 | 1 | 1049.79 | 1020.43 | 1080.50 | 1080.50 ± - | - | 0.972 | 2.8 | 통과 |
| facebook/opt-125m | 16 | 1 | 1347.07 | 1279.79 | 1293.16 | 1293.16 ± - | - | 1.042 | 4.2 | 통과 |
| facebook/opt-125m | 32 | 1 | 1404.52 | 1179.31 | 1176.82 | 1176.82 ± - | - | 1.193 | 19.3 | 통과 |
| facebook/opt-125m | 64 | 1 | 1399.22 | 1114.87 | 1117.11 | 1117.11 ± - | - | 1.253 | 25.3 | 통과 |
| facebook/opt-125m | 128 | 1 | 1209.70 | — | — | — | - | — | — | - |
| microsoft/resnet-18 | 1 | 1 | 563.30 | 387.11 | 402.51 | 402.51 ± - | - | 1.399 | 39.9 | 통과 |
| microsoft/resnet-18 | 8 | 1 | 4372.59 | 3112.79 | 3230.46 | 3230.46 ± - | - | 1.354 | 35.4 | 통과 |
| microsoft/resnet-18 | 16 | 1 | 5233.90 | 5109.79 | 5057.59 | 5057.59 ± - | - | 1.035 | 3.5 | 통과 |
| microsoft/resnet-18 | 32 | 1 | 5187.47 | 4670.76 | 4663.73 | 4663.73 ± - | - | 1.112 | 11.2 | 통과 |
| microsoft/resnet-18 | 64 | 1 | 4603.30 | 4512.17 | 4503.90 | 4503.90 ± - | - | 1.022 | 2.2 | 통과 |
| microsoft/resnet-18 | 128 | 1 | 4073.08 | — | — | — | - | — | — | - |

요약 [facebook/opt-125m]: 오차율(|P−C|/C) 평균 ± 표준편차 10.8% ± 10.7% (n=5 조건)
      예측 vs A → MAPE +11.9% / MPE +11.9% (n=5/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 +9.7% 높다
요약 [microsoft/resnet-18]: 오차율(|P−C|/C) 평균 ± 표준편차 18.4% ± 17.9% (n=5 조건)
      예측 vs A → MAPE +20.3% / MPE +20.3% (n=5/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 +18.4% 높다
요약 [전체]: 오차율(|P−C|/C) 평균 ± 표준편차 14.6% ± 14.5% (n=10 조건)
      예측 vs A → MAPE +16.1% / MPE +16.1% (n=10/12)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 +14.1% 높다

→ "예측 vs A" 가 유도식의 정확도.
→ "예측 vs C" 가 제품 사용자가 실제로 겪는 괴리.

## 2. 지연시간 (처리량 오차의 원인 진단)
| model | batch | pred_median | meas_median | err% | pred_p90 | meas_p90 | err% |
|---|---|---|---|---|---|---|---|
| facebook/opt-125m | 1 | 7.22 | 7.69 | -6.1% | 9.15 | 7.78 | +17.7% |
| facebook/opt-125m | 8 | 7.62 | 7.84 | -2.8% | 10.22 | 7.89 | +29.6% |
| facebook/opt-125m | 16 | 11.88 | 12.50 | -5.0% | 14.81 | 12.62 | +17.4% |
| facebook/opt-125m | 32 | 22.78 | 27.13 | -16.0% | 28.41 | 27.57 | +3.1% |
| facebook/opt-125m | 64 | 45.74 | 57.41 | -20.3% | 57.04 | 57.94 | -1.6% |
| facebook/opt-125m | 128 | 105.81 | — | — | 131.96 | — | — |
| microsoft/resnet-18 | 1 | 1.78 | 2.58 | -31.3% | 2.21 | 2.62 | -15.7% |
| microsoft/resnet-18 | 8 | 1.83 | 2.57 | -28.8% | 2.51 | 2.61 | -3.7% |
| microsoft/resnet-18 | 16 | 3.06 | 3.13 | -2.4% | 4.33 | 3.19 | +35.9% |
| microsoft/resnet-18 | 32 | 6.17 | 6.85 | -10.0% | 8.52 | 6.94 | +22.8% |
| microsoft/resnet-18 | 64 | 13.90 | 14.18 | -2.0% | 18.83 | 14.41 | +30.7% |
| microsoft/resnet-18 | 128 | 31.43 | — | — | 41.90 | — | — |

## 3. 구간별 비율 (predicted / measured)
| model | batch | h2d | compute | d2h | host_gap (실측) | sync_ms (예측) | 비율 | 비고 |
|---|---|---|---|---|---|---|---|---|
| facebook/opt-125m | 1 | 0.063 | 0.944 | 0.645 | 0.02 | 0.00 | 0.238 | host_schedule_scale=1.000(vision_conv2d) |
| facebook/opt-125m | 8 | 0.071 | 0.978 | 0.898 | 0.02 | 0.00 | 0.219 | host_schedule_scale=1.000(vision_conv2d) |
| facebook/opt-125m | 16 | 0.077 | 0.954 | 0.949 | 0.02 | 0.00 | 0.208 | host_schedule_scale=1.000(vision_conv2d) |
| facebook/opt-125m | 32 | 0.084 | 0.840 | 0.969 | 0.02 | 0.00 | 0.175 | host_schedule_scale=1.000(vision_conv2d) |
| facebook/opt-125m | 64 | 0.108 | 0.796 | 0.986 | 0.02 | 0.00 | 0.155 | host_schedule_scale=1.000(vision_conv2d) |
| facebook/opt-125m | 128 | — | — | — | — | 0.00 | — | host_schedule_scale=1.000(vision_conv2d) |
| microsoft/resnet-18 | 1 | 0.616 | 0.705 | 0.036 | 0.02 | 0.00 | 0.176 | host_schedule_scale=2.400(vision_conv2d) |
| microsoft/resnet-18 | 8 | 0.916 | 0.712 | 0.059 | 0.02 | 0.00 | 0.179 | host_schedule_scale=2.400(vision_conv2d) |
| microsoft/resnet-18 | 16 | 0.954 | 0.986 | 0.447 | 0.02 | 0.00 | 0.220 | host_schedule_scale=2.400(vision_conv2d) |
| microsoft/resnet-18 | 32 | 0.972 | 0.895 | 0.542 | 0.02 | 0.00 | 0.191 | host_schedule_scale=2.400(vision_conv2d) |
| microsoft/resnet-18 | 64 | 0.984 | 0.982 | 0.627 | 0.03 | 0.00 | 0.147 | host_schedule_scale=2.400(vision_conv2d) |
| microsoft/resnet-18 | 128 | — | — | — | — | 0.00 | — | host_schedule_scale=2.400(vision_conv2d) |

→ compute 열이 1.0에서 크게 벗어나면 host_schedule_scale 을 의심한다.
→ h2d/d2h 열이 벗어나면 bytes 정의 또는 대역폭 상수를 의심한다.
→ host_gap/sync_ms는 09부터 근사 대조가 가능하다 (04 트랩 D 갱신) — **MAPE에는 넣지 않는다**: host_gap엔 sync 반환 말고도 Python 루프 비용이 섞여 있어 정의가 정확히 같지 않다.

## 4. 정의 간 격차 (예측기에 대응값 없음)
| model | batch | A(단일) | B(버스트) | B_cold | C(지속) | pipelining_gain | throttle_ratio | throttle_ratio_cold | 예측기 오차 P/A−1 | 지속 하락 C/A |
|---|---|---|---|---|---|---|---|---|---|---|
| facebook/opt-125m | 1 | 130.05 | 135.31 | — | 135.09 | 1.040 | 0.998 | — | +6.5% | 1.039 |
| facebook/opt-125m | 8 | 1020.43 | 1099.51 | — | 1080.50 | 1.077 | 0.983 | — | +2.9% | 1.059 |
| facebook/opt-125m | 16 | 1279.79 | 1294.92 | — | 1293.16 | 1.012 | 0.999 | — | +5.3% | 1.010 |
| facebook/opt-125m | 32 | 1179.31 | 1184.21 | — | 1176.82 | 1.004 | 0.994 | — | +19.1% | 0.998 |
| facebook/opt-125m | 64 | 1114.87 | 1117.94 | — | 1117.11 | 1.003 | 0.999 | — | +25.5% | 1.002 |
| facebook/opt-125m | 128 | — | — | — | — | — | — | — | — | — |
| microsoft/resnet-18 | 1 | 387.11 | 407.05 | — | 402.51 | 1.052 | 0.989 | — | +45.5% | 1.040 |
| microsoft/resnet-18 | 8 | 3112.79 | 3233.53 | — | 3230.46 | 1.039 | 0.999 | — | +40.5% | 1.038 |
| microsoft/resnet-18 | 16 | 5109.79 | 5084.41 | — | 5057.59 | 0.995 | 0.995 | — | +2.4% | 0.990 |
| microsoft/resnet-18 | 32 | 4670.76 | 4667.65 | — | 4663.73 | 0.999 | 0.999 | — | +11.1% | 0.998 |
| microsoft/resnet-18 | 64 | 4512.17 | 4510.30 | — | 4503.90 | 1.000 | 0.999 | — | +2.0% | 0.998 |
| microsoft/resnet-18 | 128 | — | — | — | — | — | — | — | — | — |

→ A→B 가 파이프라이닝 이득, B→C 가 스로틀링.
→ 제품의 처리량을 현실화하려면 이 두 계수가 필요하다.

## 5. 관찰 (해석 아님)
- bytes 불일치가 있었던 조건: ['facebook/opt-125m b1', 'facebook/opt-125m b8', 'facebook/opt-125m b16', 'facebook/opt-125m b32', 'facebook/opt-125m b64', 'facebook/opt-125m b128']
- 예측기 warnings 원문:
  - facebook/opt-125m batch=1: decoder_llm predicts prompt processing plus an LM head over only the final hidden-state position; autoregressive decode repetition is not included
  - facebook/opt-125m batch=8: decoder_llm predicts prompt processing plus an LM head over only the final hidden-state position; autoregressive decode repetition is not included
  - facebook/opt-125m batch=16: decoder_llm predicts prompt processing plus an LM head over only the final hidden-state position; autoregressive decode repetition is not included
  - facebook/opt-125m batch=32: decoder_llm predicts prompt processing plus an LM head over only the final hidden-state position; autoregressive decode repetition is not included
  - facebook/opt-125m batch=64: decoder_llm predicts prompt processing plus an LM head over only the final hidden-state position; autoregressive decode repetition is not included
  - facebook/opt-125m batch=128: decoder_llm predicts prompt processing plus an LM head over only the final hidden-state position; autoregressive decode repetition is not included
- 실측 warnings 원문:
  - facebook/opt-125m batch=1: py_warning:UserWarning:thermal_warm_zone: 79C >= slowdown threshold - 8C = 75C (burn-in window 0)
  - facebook/opt-125m batch=1: input_bytes mismatch: expected 512 (predictor formula), measured 1024 (actual tensor)
  - facebook/opt-125m batch=1: py_warning:UserWarning:thermal_warm_zone: 76C >= slowdown threshold - 8C = 75C (sustained window 0)
  - facebook/opt-125m batch=8: py_warning:UserWarning:thermal_warm_zone: 79C >= slowdown threshold - 8C = 75C (burn-in window 0)
  - facebook/opt-125m batch=8: input_bytes mismatch: expected 4096 (predictor formula), measured 8192 (actual tensor)
  - facebook/opt-125m batch=8: py_warning:UserWarning:thermal_warm_zone: 75C >= slowdown threshold - 8C = 75C (sustained window 2)
  - facebook/opt-125m batch=16: py_warning:UserWarning:thermal_warm_zone: 79C >= slowdown threshold - 8C = 75C (burn-in window 0)
  - facebook/opt-125m batch=16: input_bytes mismatch: expected 8192 (predictor formula), measured 16384 (actual tensor)
  - facebook/opt-125m batch=16: py_warning:UserWarning:thermal_warm_zone: 78C >= slowdown threshold - 8C = 75C (sustained window 0)
  - facebook/opt-125m batch=32: py_warning:UserWarning:thermal_warm_zone: 79C >= slowdown threshold - 8C = 75C (burn-in window 0)
  - facebook/opt-125m batch=32: input_bytes mismatch: expected 16384 (predictor formula), measured 32768 (actual tensor)
  - facebook/opt-125m batch=32: py_warning:UserWarning:thermal_warm_zone: 79C >= slowdown threshold - 8C = 75C (sustained window 0)
  - facebook/opt-125m batch=64: py_warning:UserWarning:thermal_warm_zone: 79C >= slowdown threshold - 8C = 75C (burn-in window 0)
  - facebook/opt-125m batch=64: input_bytes mismatch: expected 32768 (predictor formula), measured 65536 (actual tensor)
  - facebook/opt-125m batch=64: py_warning:UserWarning:thermal_warm_zone: 80C >= slowdown threshold - 8C = 75C (sustained window 0)
  - facebook/opt-125m batch=128: py_warning:UserWarning:thermal_warm_zone: 79C >= slowdown threshold - 8C = 75C (burn-in window 0)
  - facebook/opt-125m batch=128: input_bytes mismatch: expected 65536 (predictor formula), measured 131072 (actual tensor)
  - facebook/opt-125m batch=128: py_warning:UserWarning:thermal_warm_zone: 81C >= slowdown threshold - 8C = 75C (sustained window 0)
  - microsoft/resnet-18 batch=16: py_warning:UserWarning:thermal_warm_zone: 76C >= slowdown threshold - 8C = 75C (sustained window 0)
  - microsoft/resnet-18 batch=32: py_warning:UserWarning:thermal_warm_zone: 79C >= slowdown threshold - 8C = 75C (sustained window 0)
  - microsoft/resnet-18 batch=64: py_warning:UserWarning:thermal_warm_zone: 80C >= slowdown threshold - 8C = 75C (sustained window 0)
  - microsoft/resnet-18 batch=128: py_warning:UserWarning:thermal_warm_zone: 81C >= slowdown threshold - 8C = 75C (sustained window 0)
- OOM이 난 배치: 없음
- 예측 실패한 배치: 없음
