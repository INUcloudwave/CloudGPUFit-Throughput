# 예측 처리량 vs 실측 처리량 — 예측 타깃 g4dn.xlarge (Tesla T4) / 실측 g4dn.xlarge (Tesla T4)

> 처리량 정의: 초당 처리 건수(rps) = batch ÷ 1회 forward 벽시계 시간 (H2D·D2H 포함).  
> 한 건 = 입력 1개 (이미지 1장 / 128토큰 문장 1개 / 오디오 2초). 토큰/초가 아니며, 디코딩(generate)은 포함하지 않는다.  
> 오차율 = |예측 − 실측| ÷ 실측. 실측 = 평형 지속 처리량 C (thermal_mode=warm, 평형 판정 통과).  
> 오차율은 예측기 출력과 실제 인스턴스 실측의 차이이며, 예측기 내부 ML 모델의 학습 오차가 아니다.

측정: 2026-11-01T17:53:18.846120+00:00, torch 2.6.0+cu124, driver 595.112.07
실측 행 42개 (ok 42 / oom 0 / error 0 / dry_run 0), 예측 성공 42개
중복으로 버린 실측 행: 0

## 1. 처리량 ★
| model | batch | n | 예측 P | A 중앙값 | C 중앙값 | C 평균 ± 표준편차 | C CV | P/C | 오차율(%) | 평형 판정 |
|---|---|---|---|---|---|---|---|---|---|---|
| Qwen/Qwen2-1.5B | 1 | 3 | 24.65 | 33.09 | 36.28 | 36.29 ± 0.05 | 0.1% | 0.679 | 32.1 | 통과 (3/3, 연장 1) |
| Qwen/Qwen2-1.5B | 8 | 3 | 52.93 | 62.65 | 62.36 | 62.34 ± 0.03 | 0.0% | 0.849 | 15.1 | 통과 (3/3) |
| Qwen/Qwen2-1.5B | 16 | 3 | 54.25 | 64.92 | 64.64 | 64.65 ± 0.04 | 0.1% | 0.839 | 16.1 | 통과 (3/3) |
| Qwen/Qwen2-1.5B | 32 | 3 | 54.42 | 67.39 | 67.12 | 67.15 ± 0.06 | 0.1% | 0.811 | 18.9 | 통과 (3/3) |
| Qwen/Qwen2-1.5B | 64 | 3 | 54.59 | 66.97 | 66.77 | 66.78 ± 0.04 | 0.1% | 0.818 | 18.2 | 통과 (3/3) |
| Qwen/Qwen2-1.5B | 128 | 3 | 53.92 | 59.28 | 59.20 | 59.20 ± 0.04 | 0.1% | 0.911 | 8.9 | 통과 (3/3) |
| facebook/opt-125m | 1 | 3 | 119.20 | 106.34 | 110.24 | 110.17 ± 0.18 | 0.2% | 1.081 | 8.1 | 통과 (3/3, 연장 1) |
| facebook/opt-125m | 8 | 3 | 549.63 | 582.23 | 591.90 | 591.91 ± 0.16 | 0.0% | 0.929 | 7.1 | 통과 (3/3) |
| facebook/opt-125m | 16 | 3 | 609.40 | 605.44 | 609.61 | 609.54 ± 0.21 | 0.0% | 1.000 | 0.0 | 통과 (3/3) |
| facebook/opt-125m | 32 | 3 | 646.45 | 651.57 | 655.20 | 655.01 ± 0.38 | 0.1% | 0.987 | 1.3 | 통과 (3/3) |
| facebook/opt-125m | 64 | 3 | 662.24 | 663.99 | 666.05 | 666.15 ± 0.22 | 0.0% | 0.994 | 0.6 | 통과 (3/3) |
| facebook/opt-125m | 128 | 3 | 685.79 | 685.48 | 686.20 | 686.10 ± 0.28 | 0.0% | 0.999 | 0.1 | 통과 (3/3) |
| facebook/opt-350m | 1 | 3 | 53.33 | 55.09 | 55.75 | 55.74 ± 0.11 | 0.2% | 0.957 | 4.3 | 통과 (3/3, 연장 1) |
| facebook/opt-350m | 8 | 3 | 197.74 | 198.12 | 200.76 | 200.72 ± 0.13 | 0.1% | 0.985 | 1.5 | 통과 (3/3) |
| facebook/opt-350m | 16 | 3 | 202.10 | 205.22 | 203.80 | 203.86 ± 0.17 | 0.1% | 0.992 | 0.8 | 통과 (3/3) |
| facebook/opt-350m | 32 | 3 | 208.77 | 214.00 | 214.34 | 214.35 ± 0.06 | 0.0% | 0.974 | 2.6 | 통과 (3/3) |
| facebook/opt-350m | 64 | 3 | 211.54 | 218.28 | 218.32 | 218.40 ± 0.15 | 0.1% | 0.969 | 3.1 | 통과 (3/3) |
| facebook/opt-350m | 128 | 3 | 213.94 | 223.20 | 223.35 | 223.36 ± 0.06 | 0.0% | 0.958 | 4.2 | 통과 (3/3) |
| facebook/wav2vec2-base-960h | 1 | 3 | 109.10 | 125.41 | 127.21 | 127.19 ± 0.15 | 0.1% | 0.858 | 14.2 | 통과 (3/3) |
| facebook/wav2vec2-base-960h | 8 | 3 | 376.06 | 422.12 | 409.49 | 409.52 ± 0.65 | 0.2% | 0.918 | 8.2 | 통과 (3/3, 연장 2) |
| facebook/wav2vec2-base-960h | 16 | 3 | 427.18 | 483.46 | 475.93 | 475.86 ± 0.18 | 0.0% | 0.898 | 10.2 | 통과 (3/3) |
| facebook/wav2vec2-base-960h | 32 | 3 | 430.00 | 498.23 | 494.99 | 494.98 ± 0.05 | 0.0% | 0.869 | 13.1 | 통과 (3/3) |
| facebook/wav2vec2-base-960h | 64 | 3 | 434.58 | 507.81 | 507.52 | 507.15 ± 0.76 | 0.1% | 0.856 | 14.4 | 통과 (3/3) |
| facebook/wav2vec2-base-960h | 128 | 3 | 445.31 | 503.11 | 501.62 | 501.71 ± 0.28 | 0.1% | 0.888 | 11.2 | 통과 (3/3) |
| google-t5/t5-small | 1 | 3 | 81.74 | 54.85 | 55.11 | 55.10 ± 0.06 | 0.1% | 1.483 | 48.3 | 통과 (3/3) |
| google-t5/t5-small | 8 | 3 | 559.83 | 423.45 | 425.93 | 426.06 ± 0.43 | 0.1% | 1.314 | 31.4 | 통과 (3/3, 연장 1) |
| google-t5/t5-small | 16 | 3 | 873.45 | 841.93 | 848.15 | 849.32 ± 2.41 | 0.3% | 1.030 | 3.0 | 통과 (3/3) |
| google-t5/t5-small | 32 | 3 | 1113.06 | 1388.00 | 1398.26 | 1398.42 ± 0.40 | 0.0% | 0.796 | 20.4 | 통과 (3/3) |
| google-t5/t5-small | 64 | 3 | 1319.74 | 1491.77 | 1500.87 | 1501.69 ± 1.52 | 0.1% | 0.879 | 12.1 | 통과 (3/3) |
| google-t5/t5-small | 128 | 3 | 1418.37 | 1560.88 | 1563.67 | 1563.65 ± 0.56 | 0.0% | 0.907 | 9.3 | 통과 (3/3) |
| microsoft/resnet-18 | 1 | 3 | 475.43 | 313.47 | 322.03 | 322.64 ± 1.17 | 0.4% | 1.476 | 47.6 | 통과 (3/3) |
| microsoft/resnet-18 | 8 | 3 | 1824.74 | 1945.03 | 1952.96 | 1952.79 ± 2.12 | 0.1% | 0.934 | 6.6 | 통과 (3/3) |
| microsoft/resnet-18 | 16 | 3 | 2193.75 | 2141.34 | 2154.19 | 2153.97 ± 0.44 | 0.0% | 1.018 | 1.8 | 통과 (3/3) |
| microsoft/resnet-18 | 32 | 3 | 2451.15 | 2272.73 | 2273.00 | 2272.86 ± 0.35 | 0.0% | 1.078 | 7.8 | 통과 (3/3) |
| microsoft/resnet-18 | 64 | 3 | 2635.22 | 2369.84 | 2371.70 | 2371.73 ± 0.13 | 0.0% | 1.111 | 11.1 | 통과 (3/3) |
| microsoft/resnet-18 | 128 | 3 | 2693.68 | 2409.49 | 2409.40 | 2409.14 ± 0.56 | 0.0% | 1.118 | 11.8 | 통과 (3/3) |
| microsoft/resnet-50 | 1 | 3 | 218.26 | 134.75 | 136.43 | 136.35 ± 0.59 | 0.4% | 1.600 | 60.0 | 통과 (3/3, 연장 2) |
| microsoft/resnet-50 | 8 | 3 | 761.25 | 733.64 | 733.05 | 733.06 ± 0.13 | 0.0% | 1.038 | 3.8 | 통과 (3/3) |
| microsoft/resnet-50 | 16 | 3 | 863.04 | 777.08 | 776.14 | 776.00 ± 0.28 | 0.0% | 1.112 | 11.2 | 통과 (3/3) |
| microsoft/resnet-50 | 32 | 3 | 935.04 | 803.12 | 802.45 | 802.27 ± 0.40 | 0.1% | 1.165 | 16.5 | 통과 (3/3) |
| microsoft/resnet-50 | 64 | 3 | 980.14 | 827.08 | 827.64 | 827.50 ± 0.30 | 0.0% | 1.184 | 18.4 | 통과 (3/3) |
| microsoft/resnet-50 | 128 | 3 | 994.38 | 834.77 | 835.70 | 835.70 ± 0.13 | 0.0% | 1.190 | 19.0 | 통과 (3/3) |

요약 [Qwen/Qwen2-1.5B]: 오차율(|P−C|/C) 평균 ± 표준편차 18.2% ± 7.7% (n=6 조건)
      예측 vs A → MAPE +17.4% / MPE -17.4% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 -18.2% 낮다
요약 [facebook/opt-125m]: 오차율(|P−C|/C) 평균 ± 표준편차 2.9% ± 3.7% (n=6 조건)
      예측 vs A → MAPE +3.2% / MPE +1.0% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 -0.2% 낮다
요약 [facebook/opt-350m]: 오차율(|P−C|/C) 평균 ± 표준편차 2.8% ± 1.4% (n=6 조건)
      예측 vs A → MAPE +2.4% / MPE -2.4% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 -2.8% 낮다
요약 [facebook/wav2vec2-base-960h]: 오차율(|P−C|/C) 평균 ± 표준편차 11.9% ± 2.5% (n=6 조건)
      예측 vs A → MAPE +12.5% / MPE -12.5% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 -11.9% 낮다
요약 [google-t5/t5-small]: 오차율(|P−C|/C) 평균 ± 표준편차 20.8% ± 16.7% (n=6 조건)
      예측 vs A → MAPE +20.9% / MPE +7.4% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 +6.8% 높다
요약 [microsoft/resnet-18]: 오차율(|P−C|/C) 평균 ± 표준편차 14.5% ± 16.6% (n=6 조건)
      예측 vs A → MAPE +15.2% / MPE +13.1% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 +12.3% 높다
요약 [microsoft/resnet-50]: 오차율(|P−C|/C) 평균 ± 표준편차 21.5% ± 19.7% (n=6 조건)
      예측 vs A → MAPE +21.8% / MPE +21.8% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 +21.5% 높다
요약 [전체]: 오차율(|P−C|/C) 평균 ± 표준편차 13.2% ± 13.4% (n=42 조건)
      예측 vs A → MAPE +13.4% / MPE +1.6% (n=42/42)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 +1.1% 높다

→ "예측 vs A" 가 유도식의 정확도.
→ "예측 vs C" 가 제품 사용자가 실제로 겪는 괴리.

## 2. 지연시간 (처리량 오차의 원인 진단)
| model | batch | pred_median | meas_median | err% | pred_p90 | meas_p90 | err% |
|---|---|---|---|---|---|---|---|
| Qwen/Qwen2-1.5B | 1 | 40.58 | 30.22 | +34.3% | 65.08 | 30.78 | +111.5% |
| Qwen/Qwen2-1.5B | 8 | 151.15 | 127.70 | +18.4% | 221.81 | 128.51 | +72.6% |
| Qwen/Qwen2-1.5B | 16 | 294.95 | 246.45 | +19.7% | 432.84 | 247.56 | +74.8% |
| Qwen/Qwen2-1.5B | 32 | 587.97 | 474.87 | +23.8% | 862.86 | 477.17 | +80.8% |
| Qwen/Qwen2-1.5B | 64 | 1172.39 | 955.70 | +22.7% | 1720.50 | 958.78 | +79.4% |
| Qwen/Qwen2-1.5B | 128 | 2373.78 | 2159.17 | +9.9% | 3483.56 | 2163.09 | +61.0% |
| facebook/opt-125m | 1 | 8.39 | 9.40 | -10.8% | 13.11 | 9.70 | +35.2% |
| facebook/opt-125m | 8 | 14.56 | 13.74 | +5.9% | 21.36 | 13.92 | +53.5% |
| facebook/opt-125m | 16 | 26.26 | 26.43 | -0.7% | 38.53 | 26.81 | +43.7% |
| facebook/opt-125m | 32 | 49.50 | 49.11 | +0.8% | 72.64 | 50.00 | +45.3% |
| facebook/opt-125m | 64 | 96.64 | 96.39 | +0.3% | 141.82 | 96.97 | +46.3% |
| facebook/opt-125m | 128 | 186.65 | 186.73 | -0.0% | 273.91 | 187.72 | +45.9% |
| facebook/opt-350m | 1 | 18.75 | 18.15 | +3.3% | 27.52 | 18.44 | +49.2% |
| facebook/opt-350m | 8 | 40.46 | 40.38 | +0.2% | 59.49 | 41.31 | +44.0% |
| facebook/opt-350m | 16 | 79.17 | 77.97 | +1.5% | 116.18 | 80.25 | +44.8% |
| facebook/opt-350m | 32 | 153.28 | 149.53 | +2.5% | 224.93 | 150.01 | +49.9% |
| facebook/opt-350m | 64 | 302.54 | 293.20 | +3.2% | 443.99 | 295.25 | +50.4% |
| facebook/opt-350m | 128 | 598.31 | 573.47 | +4.3% | 878.03 | 575.26 | +52.6% |
| facebook/wav2vec2-base-960h | 1 | 9.17 | 7.97 | +15.0% | 14.60 | 8.23 | +77.4% |
| facebook/wav2vec2-base-960h | 8 | 21.27 | 18.95 | +12.2% | 33.54 | 19.47 | +72.2% |
| facebook/wav2vec2-base-960h | 16 | 37.45 | 33.09 | +13.2% | 57.87 | 33.63 | +72.1% |
| facebook/wav2vec2-base-960h | 32 | 74.42 | 64.23 | +15.9% | 126.62 | 65.07 | +94.6% |
| facebook/wav2vec2-base-960h | 64 | 147.27 | 126.03 | +16.8% | 248.05 | 127.93 | +93.9% |
| facebook/wav2vec2-base-960h | 128 | 287.44 | 254.42 | +13.0% | 455.87 | 256.35 | +77.8% |
| google-t5/t5-small | 1 | 12.23 | 18.23 | -32.9% | 18.51 | 18.66 | -0.8% |
| google-t5/t5-small | 8 | 14.29 | 18.89 | -24.4% | 22.52 | 19.37 | +16.2% |
| google-t5/t5-small | 16 | 18.32 | 19.00 | -3.6% | 27.10 | 19.39 | +39.7% |
| google-t5/t5-small | 32 | 28.75 | 23.05 | +24.7% | 42.19 | 23.32 | +81.0% |
| google-t5/t5-small | 64 | 48.49 | 42.90 | +13.0% | 71.17 | 43.41 | +64.0% |
| google-t5/t5-small | 128 | 90.24 | 82.00 | +10.0% | 132.43 | 82.82 | +59.9% |
| microsoft/resnet-18 | 1 | 2.10 | 3.19 | -34.1% | 3.52 | 3.24 | +8.8% |
| microsoft/resnet-18 | 8 | 4.38 | 4.11 | +6.6% | 7.16 | 4.18 | +71.3% |
| microsoft/resnet-18 | 16 | 7.29 | 7.47 | -2.4% | 12.57 | 7.51 | +67.4% |
| microsoft/resnet-18 | 32 | 13.06 | 14.08 | -7.3% | 22.26 | 14.35 | +55.2% |
| microsoft/resnet-18 | 64 | 24.29 | 27.01 | -10.1% | 43.17 | 27.61 | +56.3% |
| microsoft/resnet-18 | 128 | 47.52 | 53.12 | -10.6% | 83.40 | 54.15 | +54.0% |
| microsoft/resnet-50 | 1 | 4.58 | 7.42 | -38.3% | 8.08 | 7.46 | +8.3% |
| microsoft/resnet-50 | 8 | 10.51 | 10.90 | -3.6% | 17.49 | 10.94 | +60.0% |
| microsoft/resnet-50 | 16 | 18.54 | 20.59 | -10.0% | 31.34 | 20.90 | +49.9% |
| microsoft/resnet-50 | 32 | 34.22 | 39.84 | -14.1% | 57.65 | 40.22 | +43.3% |
| microsoft/resnet-50 | 64 | 65.30 | 77.38 | -15.6% | 111.41 | 78.07 | +42.7% |
| microsoft/resnet-50 | 128 | 128.72 | 153.34 | -16.1% | 217.35 | 154.21 | +40.9% |

## 3. 구간별 비율 (predicted / measured)
| model | batch | h2d | compute | d2h | host_gap (실측) | sync_ms (예측) | 비율 | 비고 |
|---|---|---|---|---|---|---|---|---|
| Qwen/Qwen2-1.5B | 1 | 0.064 | 1.348 | 0.496 | 0.02 | 0.01 | 0.242 | host_schedule_scale=1.000(vision_conv2d) |
| Qwen/Qwen2-1.5B | 8 | 0.048 | 1.189 | 0.499 | 0.04 | 0.01 | 0.142 | host_schedule_scale=1.000(vision_conv2d) |
| Qwen/Qwen2-1.5B | 16 | 0.043 | 1.202 | 0.500 | 0.05 | 0.01 | 0.107 | host_schedule_scale=1.000(vision_conv2d) |
| Qwen/Qwen2-1.5B | 32 | 0.046 | 1.243 | 0.500 | 0.06 | 0.01 | 0.086 | host_schedule_scale=1.000(vision_conv2d) |
| Qwen/Qwen2-1.5B | 64 | 0.063 | 1.231 | 0.500 | 0.07 | 0.01 | 0.076 | host_schedule_scale=1.000(vision_conv2d) |
| Qwen/Qwen2-1.5B | 128 | 0.099 | 1.103 | 0.500 | 0.06 | 0.01 | 0.099 | host_schedule_scale=1.000(vision_conv2d) |
| facebook/opt-125m | 1 | 0.078 | 0.896 | 0.882 | 0.02 | 0.01 | 0.305 | host_schedule_scale=1.000(vision_conv2d) |
| facebook/opt-125m | 8 | 0.088 | 1.064 | 0.964 | 0.02 | 0.01 | 0.288 | host_schedule_scale=1.000(vision_conv2d) |
| facebook/opt-125m | 16 | 0.089 | 0.996 | 0.983 | 0.02 | 0.01 | 0.253 | host_schedule_scale=1.000(vision_conv2d) |
| facebook/opt-125m | 32 | 0.119 | 1.009 | 0.992 | 0.02 | 0.01 | 0.235 | host_schedule_scale=1.000(vision_conv2d) |
| facebook/opt-125m | 64 | 0.162 | 1.003 | 0.997 | 0.02 | 0.01 | 0.225 | host_schedule_scale=1.000(vision_conv2d) |
| facebook/opt-125m | 128 | 0.227 | 1.000 | 0.999 | 0.03 | 0.01 | 0.208 | host_schedule_scale=1.000(vision_conv2d) |
| facebook/opt-350m | 1 | 0.076 | 1.036 | 0.873 | 0.02 | 0.01 | 0.306 | host_schedule_scale=1.000(vision_conv2d) |
| facebook/opt-350m | 8 | 0.082 | 1.003 | 0.966 | 0.02 | 0.01 | 0.278 | host_schedule_scale=1.000(vision_conv2d) |
| facebook/opt-350m | 16 | 0.084 | 1.016 | 0.979 | 0.02 | 0.01 | 0.255 | host_schedule_scale=1.000(vision_conv2d) |
| facebook/opt-350m | 32 | 0.109 | 1.026 | 0.994 | 0.02 | 0.01 | 0.239 | host_schedule_scale=1.000(vision_conv2d) |
| facebook/opt-350m | 64 | 0.146 | 1.032 | 0.997 | 0.02 | 0.01 | 0.240 | host_schedule_scale=1.000(vision_conv2d) |
| facebook/opt-350m | 128 | 0.216 | 1.044 | 0.998 | 0.02 | 0.01 | 0.293 | host_schedule_scale=1.000(vision_conv2d) |
| facebook/wav2vec2-base-960h | 1 | 0.354 | 1.162 | 0.433 | 0.03 | 0.01 | 0.210 | host_schedule_scale=1.000(vision_conv2d) |
| facebook/wav2vec2-base-960h | 8 | 0.732 | 1.127 | 0.995 | 0.03 | 0.01 | 0.195 | host_schedule_scale=1.000(vision_conv2d) |
| facebook/wav2vec2-base-960h | 16 | 0.811 | 1.136 | 1.003 | 0.03 | 0.01 | 0.170 | host_schedule_scale=1.000(vision_conv2d) |
| facebook/wav2vec2-base-960h | 32 | 0.868 | 1.163 | 1.004 | 0.04 | 0.01 | 0.141 | host_schedule_scale=1.000(vision_conv2d) |
| facebook/wav2vec2-base-960h | 64 | 0.909 | 1.172 | 1.008 | 0.05 | 0.01 | 0.110 | host_schedule_scale=1.000(vision_conv2d) |
| facebook/wav2vec2-base-960h | 128 | 0.945 | 1.133 | 1.010 | 0.07 | 0.01 | 0.084 | host_schedule_scale=1.000(vision_conv2d) |
| google-t5/t5-small | 1 | 0.058 | 0.673 | 0.814 | 0.02 | 0.01 | 0.305 | host_schedule_scale=1.000(vision_conv2d) |
| google-t5/t5-small | 8 | 0.066 | 0.758 | 0.966 | 0.02 | 0.01 | 0.295 | host_schedule_scale=1.000(vision_conv2d) |
| google-t5/t5-small | 16 | 0.075 | 0.967 | 0.983 | 0.02 | 0.01 | 0.284 | host_schedule_scale=1.000(vision_conv2d) |
| google-t5/t5-small | 32 | 0.088 | 1.255 | 0.988 | 0.03 | 0.01 | 0.217 | host_schedule_scale=1.000(vision_conv2d) |
| google-t5/t5-small | 64 | 0.104 | 1.135 | 0.995 | 0.03 | 0.01 | 0.167 | host_schedule_scale=1.000(vision_conv2d) |
| google-t5/t5-small | 128 | 0.143 | 1.104 | 0.998 | 0.04 | 0.01 | 0.136 | host_schedule_scale=1.000(vision_conv2d) |
| microsoft/resnet-18 | 1 | 0.745 | 0.673 | 0.065 | 0.03 | 0.01 | 0.213 | host_schedule_scale=1.000(vision_conv2d) |
| microsoft/resnet-18 | 8 | 0.946 | 1.085 | 0.616 | 0.02 | 0.01 | 0.277 | host_schedule_scale=1.000(vision_conv2d) |
| microsoft/resnet-18 | 16 | 0.967 | 0.980 | 0.743 | 0.02 | 0.01 | 0.234 | host_schedule_scale=1.000(vision_conv2d) |
| microsoft/resnet-18 | 32 | 0.982 | 0.922 | 0.881 | 0.03 | 0.01 | 0.218 | host_schedule_scale=1.000(vision_conv2d) |
| microsoft/resnet-18 | 64 | 0.990 | 0.889 | 0.855 | 0.03 | 0.01 | 0.206 | host_schedule_scale=1.000(vision_conv2d) |
| microsoft/resnet-18 | 128 | 0.994 | 0.882 | 0.936 | 0.03 | 0.01 | 0.178 | host_schedule_scale=1.000(vision_conv2d) |
| microsoft/resnet-50 | 1 | 0.746 | 0.622 | 0.065 | 0.03 | 0.01 | 0.218 | host_schedule_scale=1.000(vision_conv2d) |
| microsoft/resnet-50 | 8 | 0.937 | 0.966 | 0.660 | 0.02 | 0.01 | 0.244 | host_schedule_scale=1.000(vision_conv2d) |
| microsoft/resnet-50 | 16 | 0.964 | 0.899 | 0.704 | 0.02 | 0.01 | 0.220 | host_schedule_scale=1.000(vision_conv2d) |
| microsoft/resnet-50 | 32 | 0.980 | 0.855 | 0.713 | 0.03 | 0.01 | 0.201 | host_schedule_scale=1.000(vision_conv2d) |
| microsoft/resnet-50 | 64 | 0.988 | 0.838 | 0.869 | 0.03 | 0.01 | 0.172 | host_schedule_scale=1.000(vision_conv2d) |
| microsoft/resnet-50 | 128 | 0.992 | 0.833 | 0.914 | 0.04 | 0.01 | 0.133 | host_schedule_scale=1.000(vision_conv2d) |

→ compute 열이 1.0에서 크게 벗어나면 host_schedule_scale 을 의심한다.
→ h2d/d2h 열이 벗어나면 bytes 정의 또는 대역폭 상수를 의심한다.
→ host_gap/sync_ms는 09부터 근사 대조가 가능하다 (04 트랩 D 갱신) — **MAPE에는 넣지 않는다**: host_gap엔 sync 반환 말고도 Python 루프 비용이 섞여 있어 정의가 정확히 같지 않다.

## 4. 정의 간 격차 (예측기에 대응값 없음)
| model | batch | A(단일) | B(버스트) | B_cold | C(지속) | pipelining_gain | throttle_ratio | throttle_ratio_cold | 예측기 오차 P/A−1 | 지속 하락 C/A |
|---|---|---|---|---|---|---|---|---|---|---|
| Qwen/Qwen2-1.5B | 1 | 33.09 | 36.23 | — | 36.28 | 1.095 | 1.001 | — | -25.5% | 1.096 |
| Qwen/Qwen2-1.5B | 8 | 62.65 | 62.51 | — | 62.36 | 0.998 | 0.998 | — | -15.5% | 0.995 |
| Qwen/Qwen2-1.5B | 16 | 64.92 | 64.80 | — | 64.64 | 0.998 | 0.997 | — | -16.4% | 0.996 |
| Qwen/Qwen2-1.5B | 32 | 67.39 | 67.23 | — | 67.12 | 0.998 | 0.998 | — | -19.2% | 0.996 |
| Qwen/Qwen2-1.5B | 64 | 66.97 | 66.83 | — | 66.77 | 0.998 | 0.999 | — | -18.5% | 0.997 |
| Qwen/Qwen2-1.5B | 128 | 59.28 | 59.21 | — | 59.20 | 0.999 | 1.000 | — | -9.0% | 0.999 |
| facebook/opt-125m | 1 | 106.34 | 110.33 | — | 110.24 | 1.038 | 0.999 | — | +12.1% | 1.037 |
| facebook/opt-125m | 8 | 582.23 | 593.29 | — | 591.90 | 1.019 | 0.998 | — | -5.6% | 1.017 |
| facebook/opt-125m | 16 | 605.44 | 609.40 | — | 609.61 | 1.007 | 1.000 | — | +0.7% | 1.007 |
| facebook/opt-125m | 32 | 651.57 | 655.36 | — | 655.20 | 1.006 | 1.000 | — | -0.8% | 1.006 |
| facebook/opt-125m | 64 | 663.99 | 664.96 | — | 666.05 | 1.001 | 1.002 | — | -0.3% | 1.003 |
| facebook/opt-125m | 128 | 685.48 | 685.36 | — | 686.20 | 1.000 | 1.001 | — | +0.0% | 1.001 |
| facebook/opt-350m | 1 | 55.09 | 55.55 | — | 55.75 | 1.008 | 1.004 | — | -3.2% | 1.012 |
| facebook/opt-350m | 8 | 198.12 | 201.41 | — | 200.76 | 1.017 | 0.997 | — | -0.2% | 1.013 |
| facebook/opt-350m | 16 | 205.22 | 204.12 | — | 203.80 | 0.995 | 0.998 | — | -1.5% | 0.993 |
| facebook/opt-350m | 32 | 214.00 | 214.29 | — | 214.34 | 1.001 | 1.000 | — | -2.4% | 1.002 |
| facebook/opt-350m | 64 | 218.28 | 218.29 | — | 218.32 | 1.000 | 1.000 | — | -3.1% | 1.000 |
| facebook/opt-350m | 128 | 223.20 | 222.93 | — | 223.35 | 0.999 | 1.002 | — | -4.2% | 1.001 |
| facebook/wav2vec2-base-960h | 1 | 125.41 | 126.85 | — | 127.21 | 1.012 | 1.003 | — | -13.0% | 1.014 |
| facebook/wav2vec2-base-960h | 8 | 422.12 | 409.65 | — | 409.49 | 0.970 | 1.000 | — | -10.9% | 0.970 |
| facebook/wav2vec2-base-960h | 16 | 483.46 | 475.53 | — | 475.93 | 0.984 | 1.001 | — | -11.6% | 0.984 |
| facebook/wav2vec2-base-960h | 32 | 498.23 | 494.30 | — | 494.99 | 0.992 | 1.001 | — | -13.7% | 0.993 |
| facebook/wav2vec2-base-960h | 64 | 507.81 | 507.11 | — | 507.52 | 0.999 | 1.001 | — | -14.4% | 0.999 |
| facebook/wav2vec2-base-960h | 128 | 503.11 | 501.37 | — | 501.62 | 0.997 | 1.001 | — | -11.5% | 0.997 |
| google-t5/t5-small | 1 | 54.85 | 54.84 | — | 55.11 | 1.000 | 1.005 | — | +49.0% | 1.005 |
| google-t5/t5-small | 8 | 423.45 | 426.34 | — | 425.93 | 1.007 | 0.999 | — | +32.2% | 1.006 |
| google-t5/t5-small | 16 | 841.93 | 848.81 | — | 848.15 | 1.008 | 0.999 | — | +3.7% | 1.007 |
| google-t5/t5-small | 32 | 1388.00 | 1400.01 | — | 1398.26 | 1.009 | 0.999 | — | -19.8% | 1.007 |
| google-t5/t5-small | 64 | 1491.77 | 1503.49 | — | 1500.87 | 1.008 | 0.998 | — | -11.5% | 1.006 |
| google-t5/t5-small | 128 | 1560.88 | 1564.37 | — | 1563.67 | 1.002 | 1.000 | — | -9.1% | 1.002 |
| microsoft/resnet-18 | 1 | 313.47 | 322.63 | — | 322.03 | 1.029 | 0.998 | — | +51.7% | 1.027 |
| microsoft/resnet-18 | 8 | 1945.03 | 1958.60 | — | 1952.96 | 1.007 | 0.997 | — | -6.2% | 1.004 |
| microsoft/resnet-18 | 16 | 2141.34 | 2154.21 | — | 2154.19 | 1.006 | 1.000 | — | +2.4% | 1.006 |
| microsoft/resnet-18 | 32 | 2272.73 | 2272.29 | — | 2273.00 | 1.000 | 1.000 | — | +7.9% | 1.000 |
| microsoft/resnet-18 | 64 | 2369.84 | 2369.48 | — | 2371.70 | 1.000 | 1.001 | — | +11.2% | 1.001 |
| microsoft/resnet-18 | 128 | 2409.49 | 2406.94 | — | 2409.40 | 0.999 | 1.001 | — | +11.8% | 1.000 |
| microsoft/resnet-50 | 1 | 134.75 | 137.14 | — | 136.43 | 1.018 | 0.995 | — | +62.0% | 1.012 |
| microsoft/resnet-50 | 8 | 733.64 | 734.63 | — | 733.05 | 1.001 | 0.998 | — | +3.8% | 0.999 |
| microsoft/resnet-50 | 16 | 777.08 | 776.24 | — | 776.14 | 0.999 | 1.000 | — | +11.1% | 0.999 |
| microsoft/resnet-50 | 32 | 803.12 | 800.70 | — | 802.45 | 0.997 | 1.002 | — | +16.4% | 0.999 |
| microsoft/resnet-50 | 64 | 827.08 | 827.51 | — | 827.64 | 1.001 | 1.000 | — | +18.5% | 1.001 |
| microsoft/resnet-50 | 128 | 834.77 | 835.39 | — | 835.70 | 1.001 | 1.000 | — | +19.1% | 1.001 |

→ A→B 가 파이프라이닝 이득, B→C 가 스로틀링.
→ 제품의 처리량을 현실화하려면 이 두 계수가 필요하다.

## 5. 관찰 (해석 아님)
- bytes 불일치가 있었던 조건: ['Qwen/Qwen2-1.5B b1', 'Qwen/Qwen2-1.5B b8', 'Qwen/Qwen2-1.5B b16', 'Qwen/Qwen2-1.5B b32', 'Qwen/Qwen2-1.5B b64', 'Qwen/Qwen2-1.5B b128', 'facebook/opt-125m b1', 'facebook/opt-125m b8', 'facebook/opt-125m b16', 'facebook/opt-125m b32', 'facebook/opt-125m b64', 'facebook/opt-125m b128', 'facebook/opt-350m b1', 'facebook/opt-350m b8', 'facebook/opt-350m b16', 'facebook/opt-350m b32', 'facebook/opt-350m b64', 'facebook/opt-350m b128', 'facebook/wav2vec2-base-960h b1', 'facebook/wav2vec2-base-960h b8', 'facebook/wav2vec2-base-960h b16', 'facebook/wav2vec2-base-960h b32', 'facebook/wav2vec2-base-960h b64', 'facebook/wav2vec2-base-960h b128', 'google-t5/t5-small b1', 'google-t5/t5-small b8', 'google-t5/t5-small b16', 'google-t5/t5-small b32', 'google-t5/t5-small b64', 'google-t5/t5-small b128']
- 예측기 warnings 원문:
  - Qwen/Qwen2-1.5B batch=1: decoder_llm predicts prompt processing plus an LM head over only the final hidden-state position; autoregressive decode repetition is not included
  - Qwen/Qwen2-1.5B batch=8: decoder_llm predicts prompt processing plus an LM head over only the final hidden-state position; autoregressive decode repetition is not included
  - Qwen/Qwen2-1.5B batch=16: decoder_llm predicts prompt processing plus an LM head over only the final hidden-state position; autoregressive decode repetition is not included
  - Qwen/Qwen2-1.5B batch=32: decoder_llm predicts prompt processing plus an LM head over only the final hidden-state position; autoregressive decode repetition is not included
  - Qwen/Qwen2-1.5B batch=64: decoder_llm predicts prompt processing plus an LM head over only the final hidden-state position; autoregressive decode repetition is not included
  - Qwen/Qwen2-1.5B batch=128: decoder_llm predicts prompt processing plus an LM head over only the final hidden-state position; autoregressive decode repetition is not included
  - facebook/opt-125m batch=1: decoder_llm predicts prompt processing plus an LM head over only the final hidden-state position; autoregressive decode repetition is not included
  - facebook/opt-125m batch=8: decoder_llm predicts prompt processing plus an LM head over only the final hidden-state position; autoregressive decode repetition is not included
  - facebook/opt-125m batch=16: decoder_llm predicts prompt processing plus an LM head over only the final hidden-state position; autoregressive decode repetition is not included
  - facebook/opt-125m batch=32: decoder_llm predicts prompt processing plus an LM head over only the final hidden-state position; autoregressive decode repetition is not included
  - facebook/opt-125m batch=64: decoder_llm predicts prompt processing plus an LM head over only the final hidden-state position; autoregressive decode repetition is not included
  - facebook/opt-125m batch=128: decoder_llm predicts prompt processing plus an LM head over only the final hidden-state position; autoregressive decode repetition is not included
  - facebook/opt-350m batch=1: decoder_llm predicts prompt processing plus an LM head over only the final hidden-state position; autoregressive decode repetition is not included
  - facebook/opt-350m batch=8: decoder_llm predicts prompt processing plus an LM head over only the final hidden-state position; autoregressive decode repetition is not included
  - facebook/opt-350m batch=16: decoder_llm predicts prompt processing plus an LM head over only the final hidden-state position; autoregressive decode repetition is not included
  - facebook/opt-350m batch=32: decoder_llm predicts prompt processing plus an LM head over only the final hidden-state position; autoregressive decode repetition is not included
  - facebook/opt-350m batch=64: decoder_llm predicts prompt processing plus an LM head over only the final hidden-state position; autoregressive decode repetition is not included
  - facebook/opt-350m batch=128: decoder_llm predicts prompt processing plus an LM head over only the final hidden-state position; autoregressive decode repetition is not included
- 실측 warnings 원문:
  - Qwen/Qwen2-1.5B batch=1: input_bytes mismatch: expected 512 (predictor formula), measured 1024 (actual tensor)
  - Qwen/Qwen2-1.5B batch=1: output_bytes mismatch: expected 303872 (predictor formula), measured 607744 (actual tensor)
  - Qwen/Qwen2-1.5B batch=8: input_bytes mismatch: expected 4096 (predictor formula), measured 8192 (actual tensor)
  - Qwen/Qwen2-1.5B batch=8: output_bytes mismatch: expected 2430976 (predictor formula), measured 4861952 (actual tensor)
  - Qwen/Qwen2-1.5B batch=16: input_bytes mismatch: expected 8192 (predictor formula), measured 16384 (actual tensor)
  - Qwen/Qwen2-1.5B batch=16: output_bytes mismatch: expected 4861952 (predictor formula), measured 9723904 (actual tensor)
  - Qwen/Qwen2-1.5B batch=32: input_bytes mismatch: expected 16384 (predictor formula), measured 32768 (actual tensor)
  - Qwen/Qwen2-1.5B batch=32: output_bytes mismatch: expected 9723904 (predictor formula), measured 19447808 (actual tensor)
  - Qwen/Qwen2-1.5B batch=64: input_bytes mismatch: expected 32768 (predictor formula), measured 65536 (actual tensor)
  - Qwen/Qwen2-1.5B batch=64: output_bytes mismatch: expected 19447808 (predictor formula), measured 38895616 (actual tensor)
  - Qwen/Qwen2-1.5B batch=128: input_bytes mismatch: expected 65536 (predictor formula), measured 131072 (actual tensor)
  - Qwen/Qwen2-1.5B batch=128: output_bytes mismatch: expected 38895616 (predictor formula), measured 77791232 (actual tensor)
  - facebook/opt-125m batch=1: input_bytes mismatch: expected 512 (predictor formula), measured 1024 (actual tensor)
  - facebook/opt-125m batch=8: input_bytes mismatch: expected 4096 (predictor formula), measured 8192 (actual tensor)
  - facebook/opt-125m batch=16: input_bytes mismatch: expected 8192 (predictor formula), measured 16384 (actual tensor)
  - facebook/opt-125m batch=32: input_bytes mismatch: expected 16384 (predictor formula), measured 32768 (actual tensor)
  - facebook/opt-125m batch=64: input_bytes mismatch: expected 32768 (predictor formula), measured 65536 (actual tensor)
  - facebook/opt-125m batch=128: input_bytes mismatch: expected 65536 (predictor formula), measured 131072 (actual tensor)
  - facebook/opt-350m batch=1: input_bytes mismatch: expected 512 (predictor formula), measured 1024 (actual tensor)
  - facebook/opt-350m batch=8: input_bytes mismatch: expected 4096 (predictor formula), measured 8192 (actual tensor)
  - facebook/opt-350m batch=16: input_bytes mismatch: expected 8192 (predictor formula), measured 16384 (actual tensor)
  - facebook/opt-350m batch=32: input_bytes mismatch: expected 16384 (predictor formula), measured 32768 (actual tensor)
  - facebook/opt-350m batch=64: input_bytes mismatch: expected 32768 (predictor formula), measured 65536 (actual tensor)
  - facebook/opt-350m batch=128: input_bytes mismatch: expected 65536 (predictor formula), measured 131072 (actual tensor)
  - facebook/wav2vec2-base-960h batch=1: output_bytes mismatch: expected 153600 (predictor formula), measured 152064 (actual tensor)
  - facebook/wav2vec2-base-960h batch=8: output_bytes mismatch: expected 1228800 (predictor formula), measured 1216512 (actual tensor)
  - facebook/wav2vec2-base-960h batch=16: output_bytes mismatch: expected 2457600 (predictor formula), measured 2433024 (actual tensor)
  - facebook/wav2vec2-base-960h batch=32: output_bytes mismatch: expected 4915200 (predictor formula), measured 4866048 (actual tensor)
  - facebook/wav2vec2-base-960h batch=64: output_bytes mismatch: expected 9830400 (predictor formula), measured 9732096 (actual tensor)
  - facebook/wav2vec2-base-960h batch=128: output_bytes mismatch: expected 19660800 (predictor formula), measured 19464192 (actual tensor)
  - google-t5/t5-small batch=1: input_bytes mismatch: expected 516 (predictor formula), measured 1032 (actual tensor)
  - google-t5/t5-small batch=8: input_bytes mismatch: expected 4128 (predictor formula), measured 8256 (actual tensor)
  - google-t5/t5-small batch=16: input_bytes mismatch: expected 8256 (predictor formula), measured 16512 (actual tensor)
  - google-t5/t5-small batch=32: input_bytes mismatch: expected 16512 (predictor formula), measured 33024 (actual tensor)
  - google-t5/t5-small batch=64: input_bytes mismatch: expected 33024 (predictor formula), measured 66048 (actual tensor)
  - google-t5/t5-small batch=128: input_bytes mismatch: expected 66048 (predictor formula), measured 132096 (actual tensor)
- OOM이 난 배치: 없음
- 예측 실패한 배치: 없음
