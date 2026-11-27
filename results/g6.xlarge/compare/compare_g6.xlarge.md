# 예측 처리량 vs 실측 처리량 — 예측 타깃 g6.xlarge (NVIDIA L4) / 실측 g6.xlarge (NVIDIA L4)

> 처리량 정의: 초당 처리 건수(rps) = batch ÷ 1회 forward 벽시계 시간 (H2D·D2H 포함).  
> 한 건 = 입력 1개 (이미지 1장 / 128토큰 문장 1개 / 오디오 2초). 토큰/초가 아니며, 디코딩(generate)은 포함하지 않는다.  
> 오차율 = |예측 − 실측| ÷ 실측. 실측 = 평형 지속 처리량 C (thermal_mode=warm, 평형 판정 통과).  
> 오차율은 예측기 출력과 실제 인스턴스 실측의 차이이며, 예측기 내부 ML 모델의 학습 오차가 아니다.

측정: 2026-11-10T09:28:26.720980+00:00, torch 2.6.0+cu124, driver 595.112.07
실측 행 66개 (ok 66 / oom 0 / error 0 / dry_run 0), 예측 성공 66개
중복으로 버린 실측 행: 0

> ⚠️ **steady_check.passed == false 인 행 2개 (표의 '평형 판정' 열 참고; 행은 버리지 않았다)**

## 1. 처리량 ★
| model | batch | n | 예측 P | A 중앙값 | C 중앙값 | C 평균 ± 표준편차 | C CV | P/C | 오차율(%) | 평형 판정 |
|---|---|---|---|---|---|---|---|---|---|---|
| Qwen/Qwen2-1.5B | 1 | 3 | 48.04 | 42.17 | 46.52 | 46.48 ± 0.07 | 0.1% | 1.033 | 3.3 | 통과 (3/3, 연장 1) |
| Qwen/Qwen2-1.5B | 8 | 3 | 145.63 | 114.46 | 113.47 | 114.09 ± 2.12 | 1.9% | 1.283 | 28.3 | 통과 (3/3, 연장 7) |
| Qwen/Qwen2-1.5B | 16 | 3 | 148.23 | 113.25 | 118.53 | 116.64 ± 3.42 | 2.9% | 1.251 | 25.1 | 통과 (3/3) |
| Qwen/Qwen2-1.5B | 32 | 3 | 141.46 | 119.34 | 115.98 | 115.91 ± 0.46 | 0.4% | 1.220 | 22.0 | 통과 (3/3, 연장 2) |
| Qwen/Qwen2-1.5B | 64 | 3 | 128.63 | 105.53 | 103.88 | 104.60 ± 1.27 | 1.2% | 1.238 | 23.8 | 통과 (3/3, 연장 3) |
| Qwen/Qwen2-1.5B | 128 | 3 | 123.89 | 97.22 | 96.82 | 96.70 ± 0.21 | 0.2% | 1.280 | 28.0 | 통과 (3/3, 연장 3) |
| facebook/opt-125m | 1 | 3 | 138.57 | 128.31 | 133.66 | 133.10 ± 1.54 | 1.2% | 1.037 | 3.7 | 통과 (3/3, 연장 1) |
| facebook/opt-125m | 8 | 3 | 1049.79 | 1028.77 | 1099.92 | 1096.62 ± 6.19 | 0.6% | 0.954 | 4.6 | 통과 (3/3, 연장 1) |
| facebook/opt-125m | 16 | 3 | 1347.07 | 1266.11 | 1295.24 | 1295.74 ± 33.00 | 2.5% | 1.040 | 4.0 | 통과 (3/3, 연장 2) |
| facebook/opt-125m | 32 | 3 | 1404.52 | 1182.45 | 1141.53 | 1147.43 ± 29.82 | 2.6% | 1.230 | 23.0 | 통과 (3/3, 연장 9) |
| facebook/opt-125m | 64 | 3 | 1399.22 | 1080.76 | 1083.85 | 1081.70 ± 8.16 | 0.8% | 1.291 | 29.1 | 통과 (3/3, 연장 5) |
| facebook/opt-125m | 128 | 3 | 1209.70 | 1011.33 | 1030.52 | 1027.78 ± 6.43 | 0.6% | 1.174 | 17.4 | 통과 (3/3, 연장 4) |
| facebook/opt-350m | 1 | 3 | 80.15 | 67.71 | 69.06 | 69.08 ± 0.04 | 0.1% | 1.160 | 16.0 | 통과 (3/3, 연장 1) |
| facebook/opt-350m | 8 | 3 | 398.93 | 392.26 | 397.64 | 393.52 ± 7.54 | 1.9% | 1.003 | 0.3 | 통과 (3/3, 연장 9) |
| facebook/opt-350m | 16 | 3 | 429.14 | 375.48 | 358.08 | 359.00 ± 1.97 | 0.5% | 1.198 | 19.8 | 통과 (3/3, 연장 2) |
| facebook/opt-350m | 32 | 3 | 437.92 | 361.18 | 366.12 | 366.35 ± 2.24 | 0.6% | 1.196 | 19.6 | 통과 (3/3, 연장 4) |
| facebook/opt-350m | 64 | 3 | 389.89 | 336.20 | 339.59 | 335.45 ± 7.55 | 2.3% | 1.148 | 14.8 | 통과 (3/3, 연장 5) |
| facebook/opt-350m | 128 | 3 | 352.11 | 331.44 | 330.53 | 330.64 ± 2.50 | 0.8% | 1.065 | 6.5 | 통과 (3/3) |
| facebook/wav2vec2-base-960h | 1 | 3 | 167.95 | 152.89 | 153.90 | 153.92 ± 0.12 | 0.1% | 1.091 | 9.1 | 통과 (3/3, 연장 2) |
| facebook/wav2vec2-base-960h | 8 | 3 | 601.72 | 870.31 | 839.48 | 840.03 ± 4.17 | 0.5% | 0.717 | 28.3 | 통과 (3/3, 연장 8) |
| facebook/wav2vec2-base-960h | 16 | 3 | 616.49 | 858.84 | 855.73 | 852.58 ± 7.93 | 0.9% | 0.720 | 28.0 | 통과 (3/3, 연장 2) |
| facebook/wav2vec2-base-960h | 32 | 3 | 574.59 | 814.61 | 817.05 | 815.44 ± 10.51 | 1.3% | 0.703 | 29.7 | 미통과 (2/3, 연장 10) |
| facebook/wav2vec2-base-960h | 64 | 3 | 546.11 | 810.69 | 816.58 | 816.77 ± 9.95 | 1.2% | 0.669 | 33.1 | 통과 (3/3, 연장 5) |
| facebook/wav2vec2-base-960h | 128 | 3 | 524.08 | 774.85 | 778.67 | 783.76 ± 9.99 | 1.3% | 0.673 | 32.7 | 통과 (3/3, 연장 2) |
| google-bert/bert-base-uncased [seq_len=64] | 1 | 3 | 179.27 | 177.32 | 181.12 | 180.91 ± 0.49 | 0.3% | 0.990 | 1.0 | 통과 (3/3, 연장 1) |
| google-bert/bert-base-uncased [seq_len=64] | 8 | 3 | 1257.91 | 1482.56 | 1505.38 | 1504.88 ± 5.01 | 0.3% | 0.836 | 16.4 | 통과 (3/3) |
| google-bert/bert-base-uncased [seq_len=64] | 16 | 3 | 2556.11 | 2883.55 | 2944.78 | 2945.37 ± 1.77 | 0.1% | 0.868 | 13.2 | 통과 (3/3) |
| google-bert/bert-base-uncased [seq_len=64] | 32 | 3 | 3245.87 | 3255.25 | 3260.82 | 3268.39 ± 19.15 | 0.6% | 0.995 | 0.5 | 통과 (3/3, 연장 4) |
| google-bert/bert-base-uncased [seq_len=64] | 64 | 3 | 3142.62 | 2796.44 | 2892.17 | 2906.79 ± 52.52 | 1.8% | 1.087 | 8.7 | 통과 (3/3, 연장 3) |
| google-bert/bert-base-uncased [seq_len=64] | 128 | 3 | 3232.94 | 2867.00 | 2883.89 | 2877.93 ± 25.39 | 0.9% | 1.121 | 12.1 | 통과 (3/3, 연장 10) |
| google-bert/bert-base-uncased [seq_len=128] | 1 | 3 | 164.92 | 180.42 | 183.32 | 183.18 ± 0.61 | 0.3% | 0.900 | 10.0 | 통과 (3/3, 연장 2) |
| google-bert/bert-base-uncased [seq_len=128] | 8 | 3 | 1030.79 | 1435.84 | 1462.50 | 1462.44 ± 0.97 | 0.1% | 0.705 | 29.5 | 통과 (3/3, 연장 3) |
| google-bert/bert-base-uncased [seq_len=128] | 16 | 3 | 1596.06 | 1652.22 | 1621.42 | 1621.19 ± 9.32 | 0.6% | 0.984 | 1.6 | 통과 (3/3, 연장 3) |
| google-bert/bert-base-uncased [seq_len=128] | 32 | 3 | 1552.39 | 1454.18 | 1464.98 | 1458.61 ± 11.48 | 0.8% | 1.060 | 6.0 | 통과 (3/3, 연장 1) |
| google-bert/bert-base-uncased [seq_len=128] | 64 | 3 | 1595.15 | 1438.66 | 1441.68 | 1422.30 ± 37.66 | 2.6% | 1.106 | 10.6 | 통과 (3/3, 연장 8) |
| google-bert/bert-base-uncased [seq_len=128] | 128 | 3 | 1516.67 | 1412.15 | 1414.49 | 1413.22 ± 5.86 | 0.4% | 1.072 | 7.2 | 통과 (3/3, 연장 1) |
| google-bert/bert-base-uncased [seq_len=256] | 1 | 3 | 158.28 | 183.03 | 185.18 | 184.64 ± 1.09 | 0.6% | 0.855 | 14.5 | 통과 (3/3, 연장 2) |
| google-bert/bert-base-uncased [seq_len=256] | 8 | 3 | 765.64 | 812.74 | 814.58 | 811.90 ± 7.87 | 1.0% | 0.940 | 6.0 | 통과 (3/3, 연장 2) |
| google-bert/bert-base-uncased [seq_len=256] | 16 | 3 | 744.56 | 739.89 | 728.28 | 725.42 ± 5.32 | 0.7% | 1.022 | 2.2 | 통과 (3/3, 연장 12) |
| google-bert/bert-base-uncased [seq_len=256] | 32 | 3 | 772.19 | 712.49 | 707.92 | 709.47 ± 3.58 | 0.5% | 1.091 | 9.1 | 미통과 (2/3, 연장 10) |
| google-bert/bert-base-uncased [seq_len=256] | 64 | 3 | 740.28 | 697.58 | 700.70 | 699.00 ± 4.93 | 0.7% | 1.056 | 5.6 | 통과 (3/3, 연장 8) |
| google-bert/bert-base-uncased [seq_len=256] | 128 | 3 | 688.71 | 687.28 | 671.20 | 669.37 ± 3.22 | 0.5% | 1.026 | 2.6 | 통과 (3/3, 연장 2) |
| google-bert/bert-base-uncased [seq_len=512] | 1 | 3 | 150.53 | 181.26 | 187.27 | 186.77 ± 1.00 | 0.5% | 0.804 | 19.6 | 통과 (3/3, 연장 2) |
| google-bert/bert-base-uncased [seq_len=512] | 8 | 3 | 350.14 | 338.36 | 348.16 | 349.27 ± 2.00 | 0.6% | 1.006 | 0.6 | 통과 (3/3, 연장 3) |
| google-bert/bert-base-uncased [seq_len=512] | 16 | 3 | 363.21 | 343.42 | 343.86 | 344.73 ± 1.75 | 0.5% | 1.056 | 5.6 | 통과 (3/3) |
| google-bert/bert-base-uncased [seq_len=512] | 32 | 3 | 343.50 | 337.29 | 337.96 | 338.50 ± 1.10 | 0.3% | 1.016 | 1.6 | 통과 (3/3) |
| google-bert/bert-base-uncased [seq_len=512] | 64 | 3 | 315.11 | 324.10 | 325.03 | 325.32 ± 1.19 | 0.4% | 0.969 | 3.1 | 통과 (3/3) |
| google-bert/bert-base-uncased [seq_len=512] | 128 | 3 | 282.27 | 321.55 | 322.04 | 322.22 ± 0.89 | 0.3% | 0.876 | 12.4 | 통과 (3/3, 연장 1) |
| google-t5/t5-small | 1 | 3 | 68.39 | 68.68 | 69.61 | 69.61 ± 0.06 | 0.1% | 0.982 | 1.8 | 통과 (3/3, 연장 1) |
| google-t5/t5-small | 8 | 3 | 509.07 | 534.10 | 539.84 | 540.00 ± 0.90 | 0.2% | 0.943 | 5.7 | 통과 (3/3) |
| google-t5/t5-small | 16 | 3 | 935.03 | 1057.62 | 1077.59 | 1079.71 ± 3.81 | 0.4% | 0.868 | 13.2 | 통과 (3/3) |
| google-t5/t5-small | 32 | 3 | 1545.73 | 2115.53 | 2159.72 | 2156.45 ± 9.76 | 0.5% | 0.716 | 28.4 | 통과 (3/3, 연장 2) |
| google-t5/t5-small | 64 | 3 | 2031.00 | 2776.43 | 2842.77 | 2815.48 ± 55.61 | 2.0% | 0.714 | 28.6 | 통과 (3/3, 연장 3) |
| google-t5/t5-small | 128 | 3 | 2153.88 | 2494.00 | 2428.95 | 2437.15 ± 20.91 | 0.9% | 0.887 | 11.3 | 통과 (3/3, 연장 7) |
| microsoft/resnet-18 | 1 | 3 | 563.30 | 387.17 | 398.21 | 398.40 ± 0.43 | 0.1% | 1.415 | 41.5 | 통과 (3/3) |
| microsoft/resnet-18 | 8 | 3 | 4372.59 | 3093.69 | 3175.59 | 3176.49 ± 6.34 | 0.2% | 1.377 | 37.7 | 통과 (3/3) |
| microsoft/resnet-18 | 16 | 3 | 5233.90 | 5015.55 | 5011.67 | 5039.76 ± 49.72 | 1.0% | 1.044 | 4.4 | 통과 (3/3, 연장 9) |
| microsoft/resnet-18 | 32 | 3 | 5187.47 | 4639.81 | 4588.10 | 4601.78 ± 29.31 | 0.6% | 1.131 | 13.1 | 통과 (3/3, 연장 3) |
| microsoft/resnet-18 | 64 | 3 | 4603.30 | 4426.82 | 4491.86 | 4496.70 ± 51.53 | 1.1% | 1.025 | 2.5 | 통과 (3/3, 연장 5) |
| microsoft/resnet-18 | 128 | 3 | 4073.08 | 3874.77 | 3899.50 | 3894.11 ± 15.38 | 0.4% | 1.045 | 4.5 | 통과 (3/3, 연장 3) |
| microsoft/resnet-50 | 1 | 3 | 221.42 | 164.77 | 167.11 | 167.10 ± 0.23 | 0.1% | 1.325 | 32.5 | 통과 (3/3, 연장 1) |
| microsoft/resnet-50 | 8 | 3 | 1772.58 | 1328.80 | 1346.98 | 1348.04 ± 4.26 | 0.3% | 1.316 | 31.6 | 통과 (3/3, 연장 3) |
| microsoft/resnet-50 | 16 | 3 | 1986.49 | 1779.53 | 1764.67 | 1772.86 ± 22.59 | 1.3% | 1.126 | 12.6 | 통과 (3/3, 연장 7) |
| microsoft/resnet-50 | 32 | 3 | 1655.27 | 1459.57 | 1448.14 | 1452.45 ± 8.96 | 0.6% | 1.143 | 14.3 | 통과 (3/3, 연장 5) |
| microsoft/resnet-50 | 64 | 3 | 1425.22 | 1336.76 | 1341.15 | 1342.17 ± 5.34 | 0.4% | 1.063 | 6.3 | 통과 (3/3) |
| microsoft/resnet-50 | 128 | 3 | 1291.96 | 1214.57 | 1213.63 | 1214.58 ± 2.78 | 0.2% | 1.065 | 6.5 | 통과 (3/3) |

요약 [Qwen/Qwen2-1.5B]: 오차율(|P−C|/C) 평균 ± 표준편차 21.7% ± 9.4% (n=6 조건)
      예측 vs A → MAPE +23.3% / MPE +23.3% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 +21.7% 높다
요약 [facebook/opt-125m]: 오차율(|P−C|/C) 평균 ± 표준편차 13.6% ± 11.1% (n=6 조건)
      예측 vs A → MAPE +14.0% / MPE +14.0% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 +12.1% 높다
요약 [facebook/opt-350m]: 오차율(|P−C|/C) 평균 ± 표준편차 12.9% ± 7.8% (n=6 조건)
      예측 vs A → MAPE +13.0% / MPE +13.0% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 +12.9% 높다
요약 [facebook/wav2vec2-base-960h]: 오차율(|P−C|/C) 평균 ± 표준편차 26.8% ± 8.9% (n=6 조건)
      예측 vs A → MAPE +27.2% / MPE -23.9% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 -23.8% 낮다
요약 [google-bert/bert-base-uncased [seq_len=128]]: 오차율(|P−C|/C) 평균 ± 표준편차 10.8% ± 9.7% (n=6 조건)
      예측 vs A → MAPE +10.9% / MPE -2.5% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 -2.9% 낮다
요약 [google-bert/bert-base-uncased [seq_len=256]]: 오차율(|P−C|/C) 평균 ± 표준편차 6.7% ± 4.6% (n=6 조건)
      예측 vs A → MAPE +5.8% / MPE -0.7% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 -0.2% 낮다
요약 [google-bert/bert-base-uncased [seq_len=512]]: 오차율(|P−C|/C) 평균 ± 표준편차 7.1% ± 7.4% (n=6 조건)
      예측 vs A → MAPE +7.2% / MPE -3.5% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 -4.5% 낮다
요약 [google-bert/bert-base-uncased [seq_len=64]]: 오차율(|P−C|/C) 평균 ± 표준편차 8.6% ± 6.6% (n=6 조건)
      예측 vs A → MAPE +8.8% / MPE -0.1% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 -1.7% 낮다
요약 [google-t5/t5-small]: 오차율(|P−C|/C) 평균 ± 표준편차 14.8% ± 11.3% (n=6 조건)
      예측 vs A → MAPE +14.0% / MPE -14.0% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 -14.8% 낮다
요약 [microsoft/resnet-18]: 오차율(|P−C|/C) 평균 ± 표준편차 17.3% ± 17.7% (n=6 조건)
      예측 vs A → MAPE +18.7% / MPE +18.7% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 +17.3% 높다
요약 [microsoft/resnet-50]: 오차율(|P−C|/C) 평균 ± 표준편차 17.3% ± 11.9% (n=6 조건)
      예측 vs A → MAPE +17.6% / MPE +17.6% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 +17.3% 높다
요약 [전체]: 오차율(|P−C|/C) 평균 ± 표준편차 14.3% ± 11.1% (n=66 조건)
      예측 vs A → MAPE +14.6% / MPE +3.8% (n=66/66)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 +3.0% 높다

→ "예측 vs A" 가 유도식의 정확도.
→ "예측 vs C" 가 제품 사용자가 실제로 겪는 괴리.

## 2. 지연시간 (처리량 오차의 원인 진단)
| model | batch | pred_median | meas_median | err% | pred_p90 | meas_p90 | err% |
|---|---|---|---|---|---|---|---|
| Qwen/Qwen2-1.5B | 1 | 20.82 | 23.72 | -12.2% | 37.14 | 23.89 | +55.5% |
| Qwen/Qwen2-1.5B | 8 | 54.93 | 69.89 | -21.4% | 92.07 | 70.62 | +30.4% |
| Qwen/Qwen2-1.5B | 16 | 107.94 | 141.28 | -23.6% | 180.91 | 143.73 | +25.9% |
| Qwen/Qwen2-1.5B | 32 | 226.21 | 268.14 | -15.6% | 379.13 | 269.57 | +40.6% |
| Qwen/Qwen2-1.5B | 64 | 497.54 | 606.47 | -18.0% | 833.87 | 613.90 | +35.8% |
| Qwen/Qwen2-1.5B | 128 | 1033.19 | 1316.63 | -21.5% | 1731.61 | 1336.92 | +29.5% |
| facebook/opt-125m | 1 | 7.22 | 7.79 | -7.4% | 9.15 | 7.83 | +16.9% |
| facebook/opt-125m | 8 | 7.62 | 7.78 | -2.0% | 10.22 | 7.82 | +30.7% |
| facebook/opt-125m | 16 | 11.88 | 12.64 | -6.0% | 14.81 | 12.90 | +14.9% |
| facebook/opt-125m | 32 | 22.78 | 27.06 | -15.8% | 28.41 | 27.52 | +3.3% |
| facebook/opt-125m | 64 | 45.74 | 59.22 | -22.8% | 57.04 | 60.12 | -5.1% |
| facebook/opt-125m | 128 | 105.81 | 126.57 | -16.4% | 131.96 | 128.08 | +3.0% |
| facebook/opt-350m | 1 | 12.48 | 14.77 | -15.5% | 15.56 | 14.85 | +4.8% |
| facebook/opt-350m | 8 | 20.05 | 20.39 | -1.7% | 25.01 | 21.09 | +18.6% |
| facebook/opt-350m | 16 | 37.28 | 42.61 | -12.5% | 46.50 | 43.60 | +6.7% |
| facebook/opt-350m | 32 | 73.07 | 88.60 | -17.5% | 91.13 | 89.83 | +1.4% |
| facebook/opt-350m | 64 | 164.15 | 190.36 | -13.8% | 204.71 | 191.86 | +6.7% |
| facebook/opt-350m | 128 | 363.52 | 386.19 | -5.9% | 453.34 | 388.65 | +16.6% |
| facebook/wav2vec2-base-960h | 1 | 5.95 | 6.54 | -9.0% | 7.61 | 6.58 | +15.6% |
| facebook/wav2vec2-base-960h | 8 | 13.30 | 9.19 | +44.6% | 16.58 | 9.29 | +78.5% |
| facebook/wav2vec2-base-960h | 16 | 25.95 | 18.63 | +39.3% | 32.37 | 19.12 | +69.3% |
| facebook/wav2vec2-base-960h | 32 | 55.69 | 39.28 | +41.8% | 69.45 | 40.12 | +73.1% |
| facebook/wav2vec2-base-960h | 64 | 117.19 | 78.94 | +48.4% | 146.15 | 80.16 | +82.3% |
| facebook/wav2vec2-base-960h | 128 | 244.24 | 165.19 | +47.8% | 304.59 | 167.56 | +81.8% |
| google-bert/bert-base-uncased [seq_len=64] | 1 | 5.58 | 5.64 | -1.1% | 7.63 | 5.69 | +34.3% |
| google-bert/bert-base-uncased [seq_len=64] | 8 | 6.36 | 5.40 | +17.9% | 7.93 | 5.44 | +45.7% |
| google-bert/bert-base-uncased [seq_len=64] | 16 | 6.26 | 5.55 | +12.8% | 8.26 | 5.59 | +47.7% |
| google-bert/bert-base-uncased [seq_len=64] | 32 | 9.86 | 9.83 | +0.3% | 12.29 | 9.94 | +23.6% |
| google-bert/bert-base-uncased [seq_len=64] | 64 | 20.37 | 22.89 | -11.0% | 25.40 | 23.24 | +9.3% |
| google-bert/bert-base-uncased [seq_len=64] | 128 | 39.59 | 44.65 | -11.3% | 49.38 | 45.77 | +7.9% |
| google-bert/bert-base-uncased [seq_len=128] | 1 | 6.06 | 5.54 | +9.4% | 7.56 | 5.59 | +35.2% |
| google-bert/bert-base-uncased [seq_len=128] | 8 | 7.76 | 5.57 | +39.3% | 9.68 | 5.61 | +72.5% |
| google-bert/bert-base-uncased [seq_len=128] | 16 | 10.02 | 9.68 | +3.5% | 12.50 | 9.87 | +26.6% |
| google-bert/bert-base-uncased [seq_len=128] | 32 | 20.61 | 22.01 | -6.3% | 25.71 | 22.83 | +12.6% |
| google-bert/bert-base-uncased [seq_len=128] | 64 | 40.12 | 44.49 | -9.8% | 50.04 | 45.66 | +9.6% |
| google-bert/bert-base-uncased [seq_len=128] | 128 | 84.40 | 90.64 | -6.9% | 105.25 | 91.98 | +14.4% |
| google-bert/bert-base-uncased [seq_len=256] | 1 | 6.32 | 5.46 | +15.6% | 7.88 | 5.51 | +43.0% |
| google-bert/bert-base-uncased [seq_len=256] | 8 | 10.45 | 9.84 | +6.2% | 13.03 | 10.02 | +30.0% |
| google-bert/bert-base-uncased [seq_len=256] | 16 | 21.49 | 21.62 | -0.6% | 26.80 | 22.83 | +17.4% |
| google-bert/bert-base-uncased [seq_len=256] | 32 | 41.44 | 44.91 | -7.7% | 51.68 | 45.85 | +12.7% |
| google-bert/bert-base-uncased [seq_len=256] | 64 | 86.45 | 91.75 | -5.8% | 107.82 | 93.40 | +15.4% |
| google-bert/bert-base-uncased [seq_len=256] | 128 | 185.85 | 186.24 | -0.2% | 231.78 | 189.57 | +22.3% |
| google-bert/bert-base-uncased [seq_len=512] | 1 | 6.64 | 5.52 | +20.4% | 8.28 | 5.58 | +48.4% |
| google-bert/bert-base-uncased [seq_len=512] | 8 | 22.85 | 23.64 | -3.4% | 28.49 | 23.98 | +18.8% |
| google-bert/bert-base-uncased [seq_len=512] | 16 | 44.05 | 46.59 | -5.4% | 54.94 | 47.41 | +15.9% |
| google-bert/bert-base-uncased [seq_len=512] | 32 | 93.16 | 94.87 | -1.8% | 116.18 | 96.34 | +20.6% |
| google-bert/bert-base-uncased [seq_len=512] | 64 | 203.11 | 197.47 | +2.9% | 253.29 | 199.90 | +26.7% |
| google-bert/bert-base-uncased [seq_len=512] | 128 | 453.47 | 398.08 | +13.9% | 565.53 | 408.79 | +38.3% |
| google-t5/t5-small | 1 | 14.62 | 14.56 | +0.4% | 18.24 | 14.64 | +24.5% |
| google-t5/t5-small | 8 | 15.71 | 14.98 | +4.9% | 19.60 | 15.04 | +30.3% |
| google-t5/t5-small | 16 | 17.11 | 15.13 | +13.1% | 21.34 | 15.21 | +40.3% |
| google-t5/t5-small | 32 | 20.70 | 15.13 | +36.9% | 25.82 | 15.17 | +70.1% |
| google-t5/t5-small | 64 | 31.51 | 23.05 | +36.7% | 39.48 | 23.59 | +67.4% |
| google-t5/t5-small | 128 | 59.43 | 51.32 | +15.8% | 74.11 | 51.80 | +43.1% |
| microsoft/resnet-18 | 1 | 1.78 | 2.58 | -31.3% | 2.21 | 2.61 | -15.3% |
| microsoft/resnet-18 | 8 | 1.83 | 2.59 | -29.2% | 2.51 | 2.64 | -4.7% |
| microsoft/resnet-18 | 16 | 3.06 | 3.19 | -4.2% | 4.33 | 3.22 | +34.6% |
| microsoft/resnet-18 | 32 | 6.17 | 6.90 | -10.6% | 8.52 | 6.96 | +22.3% |
| microsoft/resnet-18 | 64 | 13.90 | 14.46 | -3.8% | 18.83 | 14.60 | +29.0% |
| microsoft/resnet-18 | 128 | 31.43 | 33.03 | -4.9% | 41.90 | 33.38 | +25.5% |
| microsoft/resnet-50 | 1 | 4.52 | 6.07 | -25.6% | 5.63 | 6.14 | -8.2% |
| microsoft/resnet-50 | 8 | 4.51 | 6.02 | -25.0% | 6.43 | 6.06 | +6.2% |
| microsoft/resnet-50 | 16 | 8.05 | 8.99 | -10.4% | 11.96 | 9.07 | +31.9% |
| microsoft/resnet-50 | 32 | 19.33 | 21.92 | -11.8% | 26.63 | 22.21 | +19.9% |
| microsoft/resnet-50 | 64 | 44.91 | 47.88 | -6.2% | 59.70 | 48.32 | +23.6% |
| microsoft/resnet-50 | 128 | 99.07 | 105.39 | -6.0% | 129.98 | 105.89 | +22.8% |

## 3. 구간별 비율 (predicted / measured)
| model | batch | h2d | compute | d2h | host_gap (실측) | sync_ms (예측) | 비율 | 비고 |
|---|---|---|---|---|---|---|---|---|
| Qwen/Qwen2-1.5B | 1 | 0.056 | 1.184 | 0.463 | 0.02 | 0.00 | 0.191 | host_schedule_scale=1.000(vision_conv2d) |
| Qwen/Qwen2-1.5B | 8 | 0.050 | 1.060 | 0.493 | 0.03 | 0.00 | 0.128 | host_schedule_scale=1.000(vision_conv2d) |
| Qwen/Qwen2-1.5B | 16 | 0.053 | 1.030 | 0.497 | 0.03 | 0.00 | 0.117 | host_schedule_scale=1.000(vision_conv2d) |
| Qwen/Qwen2-1.5B | 32 | 0.062 | 1.138 | 0.498 | 0.04 | 0.00 | 0.108 | host_schedule_scale=1.000(vision_conv2d) |
| Qwen/Qwen2-1.5B | 64 | 0.076 | 1.106 | 0.499 | 0.04 | 0.00 | 0.094 | host_schedule_scale=1.000(vision_conv2d) |
| Qwen/Qwen2-1.5B | 128 | 0.098 | 1.057 | 0.499 | 0.05 | 0.00 | 0.077 | host_schedule_scale=1.000(vision_conv2d) |
| facebook/opt-125m | 1 | 0.062 | 0.932 | 0.640 | 0.02 | 0.00 | 0.227 | host_schedule_scale=1.000(vision_conv2d) |
| facebook/opt-125m | 8 | 0.071 | 0.986 | 0.906 | 0.02 | 0.00 | 0.225 | host_schedule_scale=1.000(vision_conv2d) |
| facebook/opt-125m | 16 | 0.079 | 0.943 | 0.943 | 0.02 | 0.00 | 0.204 | host_schedule_scale=1.000(vision_conv2d) |
| facebook/opt-125m | 32 | 0.093 | 0.842 | 0.973 | 0.02 | 0.00 | 0.183 | host_schedule_scale=1.000(vision_conv2d) |
| facebook/opt-125m | 64 | 0.111 | 0.771 | 0.984 | 0.02 | 0.00 | 0.163 | host_schedule_scale=1.000(vision_conv2d) |
| facebook/opt-125m | 128 | 0.166 | 0.835 | 0.993 | 0.03 | 0.00 | 0.146 | host_schedule_scale=1.000(vision_conv2d) |
| facebook/opt-350m | 1 | 0.061 | 0.848 | 0.688 | 0.02 | 0.00 | 0.226 | host_schedule_scale=1.000(vision_conv2d) |
| facebook/opt-350m | 8 | 0.069 | 0.986 | 0.917 | 0.02 | 0.00 | 0.209 | host_schedule_scale=1.000(vision_conv2d) |
| facebook/opt-350m | 16 | 0.077 | 0.876 | 0.947 | 0.02 | 0.00 | 0.202 | host_schedule_scale=1.000(vision_conv2d) |
| facebook/opt-350m | 32 | 0.081 | 0.825 | 0.975 | 0.02 | 0.00 | 0.169 | host_schedule_scale=1.000(vision_conv2d) |
| facebook/opt-350m | 64 | 0.108 | 0.862 | 0.986 | 0.03 | 0.00 | 0.154 | host_schedule_scale=1.000(vision_conv2d) |
| facebook/opt-350m | 128 | 0.162 | 0.941 | 0.993 | 0.03 | 0.00 | 0.142 | host_schedule_scale=1.000(vision_conv2d) |
| facebook/wav2vec2-base-960h | 1 | 0.210 | 0.921 | 0.285 | 0.02 | 0.00 | 0.167 | host_schedule_scale=1.000(vision_conv2d) |
| facebook/wav2vec2-base-960h | 8 | 0.651 | 1.460 | 0.952 | 0.02 | 0.00 | 0.168 | host_schedule_scale=1.000(vision_conv2d) |
| facebook/wav2vec2-base-960h | 16 | 0.769 | 1.403 | 0.980 | 0.03 | 0.00 | 0.137 | host_schedule_scale=1.000(vision_conv2d) |
| facebook/wav2vec2-base-960h | 32 | 0.862 | 1.425 | 0.996 | 0.03 | 0.00 | 0.132 | host_schedule_scale=1.000(vision_conv2d) |
| facebook/wav2vec2-base-960h | 64 | 0.921 | 1.492 | 1.001 | 0.03 | 0.00 | 0.123 | host_schedule_scale=1.000(vision_conv2d) |
| facebook/wav2vec2-base-960h | 128 | 0.955 | 1.485 | 1.005 | 0.03 | 0.00 | 0.114 | host_schedule_scale=1.000(vision_conv2d) |
| google-bert/bert-base-uncased [seq_len=64] | 1 | 0.063 | 1.004 | 0.210 | 0.02 | 0.00 | 0.172 | host_schedule_scale=1.000(vision_conv2d) |
| google-bert/bert-base-uncased [seq_len=64] | 8 | 0.067 | 1.196 | 0.717 | 0.02 | 0.00 | 0.232 | host_schedule_scale=1.000(vision_conv2d) |
| google-bert/bert-base-uncased [seq_len=64] | 16 | 0.072 | 1.145 | 0.833 | 0.02 | 0.00 | 0.222 | host_schedule_scale=1.000(vision_conv2d) |
| google-bert/bert-base-uncased [seq_len=64] | 32 | 0.066 | 1.010 | 0.972 | 0.02 | 0.00 | 0.157 | host_schedule_scale=1.000(vision_conv2d) |
| google-bert/bert-base-uncased [seq_len=64] | 64 | 0.076 | 0.890 | 0.986 | 0.03 | 0.00 | 0.137 | host_schedule_scale=1.000(vision_conv2d) |
| google-bert/bert-base-uncased [seq_len=64] | 128 | 0.103 | 0.886 | 0.992 | 0.03 | 0.00 | 0.131 | host_schedule_scale=1.000(vision_conv2d) |
| google-bert/bert-base-uncased [seq_len=128] | 1 | 0.064 | 1.110 | 0.385 | 0.02 | 0.00 | 0.171 | host_schedule_scale=1.000(vision_conv2d) |
| google-bert/bert-base-uncased [seq_len=128] | 8 | 0.072 | 1.420 | 0.836 | 0.02 | 0.00 | 0.223 | host_schedule_scale=1.000(vision_conv2d) |
| google-bert/bert-base-uncased [seq_len=128] | 16 | 0.066 | 1.043 | 0.974 | 0.02 | 0.00 | 0.165 | host_schedule_scale=1.000(vision_conv2d) |
| google-bert/bert-base-uncased [seq_len=128] | 32 | 0.075 | 0.938 | 0.987 | 0.03 | 0.00 | 0.136 | host_schedule_scale=1.000(vision_conv2d) |
| google-bert/bert-base-uncased [seq_len=128] | 64 | 0.101 | 0.901 | 0.994 | 0.03 | 0.00 | 0.128 | host_schedule_scale=1.000(vision_conv2d) |
| google-bert/bert-base-uncased [seq_len=128] | 128 | 0.151 | 0.930 | 0.996 | 0.03 | 0.00 | 0.122 | host_schedule_scale=1.000(vision_conv2d) |
| google-bert/bert-base-uncased [seq_len=256] | 1 | 0.063 | 1.171 | 0.570 | 0.02 | 0.00 | 0.234 | host_schedule_scale=1.000(vision_conv2d) |
| google-bert/bert-base-uncased [seq_len=256] | 8 | 0.064 | 1.069 | 0.978 | 0.02 | 0.00 | 0.156 | host_schedule_scale=1.000(vision_conv2d) |
| google-bert/bert-base-uncased [seq_len=256] | 16 | 0.074 | 0.997 | 0.987 | 0.03 | 0.00 | 0.135 | host_schedule_scale=1.000(vision_conv2d) |
| google-bert/bert-base-uncased [seq_len=256] | 32 | 0.099 | 0.922 | 0.993 | 0.03 | 0.00 | 0.128 | host_schedule_scale=1.000(vision_conv2d) |
| google-bert/bert-base-uncased [seq_len=256] | 64 | 0.148 | 0.942 | 0.997 | 0.03 | 0.00 | 0.120 | host_schedule_scale=1.000(vision_conv2d) |
| google-bert/bert-base-uncased [seq_len=256] | 128 | 0.236 | 0.998 | 0.998 | 0.03 | 0.00 | 0.112 | host_schedule_scale=1.000(vision_conv2d) |
| google-bert/bert-base-uncased [seq_len=512] | 1 | 0.065 | 1.222 | 0.719 | 0.02 | 0.00 | 0.229 | host_schedule_scale=1.000(vision_conv2d) |
| google-bert/bert-base-uncased [seq_len=512] | 8 | 0.073 | 0.969 | 0.986 | 0.03 | 0.00 | 0.134 | host_schedule_scale=1.000(vision_conv2d) |
| google-bert/bert-base-uncased [seq_len=512] | 16 | 0.098 | 0.946 | 0.993 | 0.03 | 0.00 | 0.128 | host_schedule_scale=1.000(vision_conv2d) |
| google-bert/bert-base-uncased [seq_len=512] | 32 | 0.148 | 0.982 | 0.997 | 0.03 | 0.00 | 0.122 | host_schedule_scale=1.000(vision_conv2d) |
| google-bert/bert-base-uncased [seq_len=512] | 64 | 0.237 | 1.030 | 0.998 | 0.03 | 0.00 | 0.114 | host_schedule_scale=1.000(vision_conv2d) |
| google-bert/bert-base-uncased [seq_len=512] | 128 | 0.296 | 1.142 | 0.999 | 0.04 | 0.00 | 0.100 | host_schedule_scale=1.000(vision_conv2d) |
| google-t5/t5-small | 1 | 0.046 | 1.008 | 0.671 | 0.02 | 0.00 | 0.218 | host_schedule_scale=1.000(vision_conv2d) |
| google-t5/t5-small | 8 | 0.054 | 1.054 | 0.902 | 0.02 | 0.00 | 0.226 | host_schedule_scale=1.000(vision_conv2d) |
| google-t5/t5-small | 16 | 0.059 | 1.136 | 0.940 | 0.02 | 0.00 | 0.216 | host_schedule_scale=1.000(vision_conv2d) |
| google-t5/t5-small | 32 | 0.073 | 1.378 | 0.967 | 0.02 | 0.00 | 0.214 | host_schedule_scale=1.000(vision_conv2d) |
| google-t5/t5-small | 64 | 0.081 | 1.377 | 0.982 | 0.03 | 0.00 | 0.143 | host_schedule_scale=1.000(vision_conv2d) |
| google-t5/t5-small | 128 | 0.119 | 1.162 | 0.991 | 0.03 | 0.00 | 0.130 | host_schedule_scale=1.000(vision_conv2d) |
| microsoft/resnet-18 | 1 | 0.610 | 0.705 | 0.036 | 0.02 | 0.00 | 0.173 | host_schedule_scale=2.400(vision_conv2d) |
| microsoft/resnet-18 | 8 | 0.916 | 0.708 | 0.059 | 0.02 | 0.00 | 0.172 | host_schedule_scale=2.400(vision_conv2d) |
| microsoft/resnet-18 | 16 | 0.952 | 0.966 | 0.412 | 0.02 | 0.00 | 0.214 | host_schedule_scale=2.400(vision_conv2d) |
| microsoft/resnet-18 | 32 | 0.968 | 0.889 | 0.563 | 0.02 | 0.00 | 0.160 | host_schedule_scale=2.400(vision_conv2d) |
| microsoft/resnet-18 | 64 | 0.983 | 0.961 | 0.698 | 0.03 | 0.00 | 0.143 | host_schedule_scale=2.400(vision_conv2d) |
| microsoft/resnet-18 | 128 | 0.991 | 0.948 | 0.786 | 0.03 | 0.00 | 0.136 | host_schedule_scale=2.400(vision_conv2d) |
| microsoft/resnet-50 | 1 | 0.603 | 0.753 | 0.035 | 0.02 | 0.00 | 0.169 | host_schedule_scale=2.400(vision_conv2d) |
| microsoft/resnet-50 | 8 | 0.914 | 0.752 | 0.058 | 0.02 | 0.00 | 0.173 | host_schedule_scale=2.400(vision_conv2d) |
| microsoft/resnet-50 | 16 | 0.941 | 0.896 | 0.338 | 0.02 | 0.00 | 0.170 | host_schedule_scale=2.400(vision_conv2d) |
| microsoft/resnet-50 | 32 | 0.967 | 0.880 | 0.550 | 0.03 | 0.00 | 0.143 | host_schedule_scale=2.400(vision_conv2d) |
| microsoft/resnet-50 | 64 | 0.982 | 0.937 | 0.625 | 0.03 | 0.00 | 0.132 | host_schedule_scale=2.400(vision_conv2d) |
| microsoft/resnet-50 | 128 | 0.990 | 0.939 | 0.779 | 0.03 | 0.00 | 0.126 | host_schedule_scale=2.400(vision_conv2d) |

→ compute 열이 1.0에서 크게 벗어나면 host_schedule_scale 을 의심한다.
→ h2d/d2h 열이 벗어나면 bytes 정의 또는 대역폭 상수를 의심한다.
→ host_gap/sync_ms는 09부터 근사 대조가 가능하다 (04 트랩 D 갱신) — **MAPE에는 넣지 않는다**: host_gap엔 sync 반환 말고도 Python 루프 비용이 섞여 있어 정의가 정확히 같지 않다.

## 4. 정의 간 격차 (예측기에 대응값 없음)
| model | batch | A(단일) | B(버스트) | B_cold | C(지속) | pipelining_gain | throttle_ratio | throttle_ratio_cold | 예측기 오차 P/A−1 | 지속 하락 C/A |
|---|---|---|---|---|---|---|---|---|---|---|
| Qwen/Qwen2-1.5B | 1 | 42.17 | 46.42 | — | 46.52 | 1.101 | 1.002 | — | +13.9% | 1.103 |
| Qwen/Qwen2-1.5B | 8 | 114.46 | 114.82 | — | 113.47 | 1.003 | 0.988 | — | +27.2% | 0.991 |
| Qwen/Qwen2-1.5B | 16 | 113.25 | 114.71 | — | 118.53 | 1.013 | 1.033 | — | +30.9% | 1.047 |
| Qwen/Qwen2-1.5B | 32 | 119.34 | 119.22 | — | 115.98 | 0.999 | 0.973 | — | +18.5% | 0.972 |
| Qwen/Qwen2-1.5B | 64 | 105.53 | 104.18 | — | 103.88 | 0.987 | 0.997 | — | +21.9% | 0.984 |
| Qwen/Qwen2-1.5B | 128 | 97.22 | 99.62 | — | 96.82 | 1.025 | 0.972 | — | +27.4% | 0.996 |
| facebook/opt-125m | 1 | 128.31 | 134.29 | — | 133.66 | 1.047 | 0.995 | — | +8.0% | 1.042 |
| facebook/opt-125m | 8 | 1028.77 | 1096.25 | — | 1099.92 | 1.066 | 1.003 | — | +2.0% | 1.069 |
| facebook/opt-125m | 16 | 1266.11 | 1266.97 | — | 1295.24 | 1.001 | 1.022 | — | +6.4% | 1.023 |
| facebook/opt-125m | 32 | 1182.45 | 1189.90 | — | 1141.53 | 1.006 | 0.959 | — | +18.8% | 0.965 |
| facebook/opt-125m | 64 | 1080.76 | 1093.67 | — | 1083.85 | 1.012 | 0.991 | — | +29.5% | 1.003 |
| facebook/opt-125m | 128 | 1011.33 | 1014.67 | — | 1030.52 | 1.003 | 1.016 | — | +19.6% | 1.019 |
| facebook/opt-350m | 1 | 67.71 | 69.00 | — | 69.06 | 1.019 | 1.001 | — | +18.4% | 1.020 |
| facebook/opt-350m | 8 | 392.26 | 390.57 | — | 397.64 | 0.996 | 1.018 | — | +1.7% | 1.014 |
| facebook/opt-350m | 16 | 375.48 | 377.29 | — | 358.08 | 1.005 | 0.949 | — | +14.3% | 0.954 |
| facebook/opt-350m | 32 | 361.18 | 362.48 | — | 366.12 | 1.004 | 1.010 | — | +21.2% | 1.014 |
| facebook/opt-350m | 64 | 336.20 | 336.53 | — | 339.59 | 1.001 | 1.009 | — | +16.0% | 1.010 |
| facebook/opt-350m | 128 | 331.44 | 326.26 | — | 330.53 | 0.984 | 1.013 | — | +6.2% | 0.997 |
| facebook/wav2vec2-base-960h | 1 | 152.89 | 154.39 | — | 153.90 | 1.010 | 0.997 | — | +9.8% | 1.007 |
| facebook/wav2vec2-base-960h | 8 | 870.31 | 851.60 | — | 839.48 | 0.979 | 0.986 | — | -30.9% | 0.965 |
| facebook/wav2vec2-base-960h | 16 | 858.84 | 845.47 | — | 855.73 | 0.984 | 1.012 | — | -28.2% | 0.996 |
| facebook/wav2vec2-base-960h | 32 | 814.61 | 800.43 | — | 817.05 | 0.983 | 1.021 | — | -29.5% | 1.003 |
| facebook/wav2vec2-base-960h | 64 | 810.69 | 808.28 | — | 816.58 | 0.997 | 1.010 | — | -32.6% | 1.007 |
| facebook/wav2vec2-base-960h | 128 | 774.85 | 774.21 | — | 778.67 | 0.999 | 1.006 | — | -32.4% | 1.005 |
| google-bert/bert-base-uncased [seq_len=64] | 1 | 177.32 | 179.88 | — | 181.12 | 1.014 | 1.007 | — | +1.1% | 1.021 |
| google-bert/bert-base-uncased [seq_len=64] | 8 | 1482.56 | 1499.05 | — | 1505.38 | 1.011 | 1.004 | — | -15.2% | 1.015 |
| google-bert/bert-base-uncased [seq_len=64] | 16 | 2883.55 | 2926.31 | — | 2944.78 | 1.015 | 1.006 | — | -11.4% | 1.021 |
| google-bert/bert-base-uncased [seq_len=64] | 32 | 3255.25 | 3231.55 | — | 3260.82 | 0.993 | 1.009 | — | -0.3% | 1.002 |
| google-bert/bert-base-uncased [seq_len=64] | 64 | 2796.44 | 2792.79 | — | 2892.17 | 0.999 | 1.036 | — | +12.4% | 1.034 |
| google-bert/bert-base-uncased [seq_len=64] | 128 | 2867.00 | 2827.97 | — | 2883.89 | 0.986 | 1.020 | — | +12.8% | 1.006 |
| google-bert/bert-base-uncased [seq_len=128] | 1 | 180.42 | 183.34 | — | 183.32 | 1.016 | 1.000 | — | -8.6% | 1.016 |
| google-bert/bert-base-uncased [seq_len=128] | 8 | 1435.84 | 1465.60 | — | 1462.50 | 1.021 | 0.998 | — | -28.2% | 1.019 |
| google-bert/bert-base-uncased [seq_len=128] | 16 | 1652.22 | 1619.89 | — | 1621.42 | 0.980 | 1.001 | — | -3.4% | 0.981 |
| google-bert/bert-base-uncased [seq_len=128] | 32 | 1454.18 | 1460.80 | — | 1464.98 | 1.005 | 1.003 | — | +6.8% | 1.007 |
| google-bert/bert-base-uncased [seq_len=128] | 64 | 1438.66 | 1433.92 | — | 1441.68 | 0.997 | 1.005 | — | +10.9% | 1.002 |
| google-bert/bert-base-uncased [seq_len=128] | 128 | 1412.15 | 1413.22 | — | 1414.49 | 1.001 | 1.001 | — | +7.4% | 1.002 |
| google-bert/bert-base-uncased [seq_len=256] | 1 | 183.03 | 185.65 | — | 185.18 | 1.014 | 0.997 | — | -13.5% | 1.012 |
| google-bert/bert-base-uncased [seq_len=256] | 8 | 812.74 | 807.15 | — | 814.58 | 0.993 | 1.009 | — | -5.8% | 1.002 |
| google-bert/bert-base-uncased [seq_len=256] | 16 | 739.89 | 725.75 | — | 728.28 | 0.981 | 1.003 | — | +0.6% | 0.984 |
| google-bert/bert-base-uncased [seq_len=256] | 32 | 712.49 | 711.28 | — | 707.92 | 0.998 | 0.995 | — | +8.4% | 0.994 |
| google-bert/bert-base-uncased [seq_len=256] | 64 | 697.58 | 692.56 | — | 700.70 | 0.993 | 1.012 | — | +6.1% | 1.004 |
| google-bert/bert-base-uncased [seq_len=256] | 128 | 687.28 | 679.45 | — | 671.20 | 0.989 | 0.988 | — | +0.2% | 0.977 |
| google-bert/bert-base-uncased [seq_len=512] | 1 | 181.26 | 186.74 | — | 187.27 | 1.030 | 1.003 | — | -17.0% | 1.033 |
| google-bert/bert-base-uncased [seq_len=512] | 8 | 338.36 | 337.35 | — | 348.16 | 0.997 | 1.032 | — | +3.5% | 1.029 |
| google-bert/bert-base-uncased [seq_len=512] | 16 | 343.42 | 343.04 | — | 343.86 | 0.999 | 1.002 | — | +5.8% | 1.001 |
| google-bert/bert-base-uncased [seq_len=512] | 32 | 337.29 | 337.57 | — | 337.96 | 1.001 | 1.001 | — | +1.8% | 1.002 |
| google-bert/bert-base-uncased [seq_len=512] | 64 | 324.10 | 323.25 | — | 325.03 | 0.997 | 1.005 | — | -2.8% | 1.003 |
| google-bert/bert-base-uncased [seq_len=512] | 128 | 321.55 | 322.58 | — | 322.04 | 1.003 | 0.998 | — | -12.2% | 1.002 |
| google-t5/t5-small | 1 | 68.68 | 69.61 | — | 69.61 | 1.014 | 1.000 | — | -0.4% | 1.014 |
| google-t5/t5-small | 8 | 534.10 | 539.67 | — | 539.84 | 1.010 | 1.000 | — | -4.7% | 1.011 |
| google-t5/t5-small | 16 | 1057.62 | 1084.42 | — | 1077.59 | 1.025 | 0.994 | — | -11.6% | 1.019 |
| google-t5/t5-small | 32 | 2115.53 | 2169.13 | — | 2159.72 | 1.025 | 0.996 | — | -26.9% | 1.021 |
| google-t5/t5-small | 64 | 2776.43 | 2786.06 | — | 2842.77 | 1.003 | 1.020 | — | -26.8% | 1.024 |
| google-t5/t5-small | 128 | 2494.00 | 2485.18 | — | 2428.95 | 0.996 | 0.977 | — | -13.6% | 0.974 |
| microsoft/resnet-18 | 1 | 387.17 | 397.77 | — | 398.21 | 1.027 | 1.001 | — | +45.5% | 1.029 |
| microsoft/resnet-18 | 8 | 3093.69 | 3180.91 | — | 3175.59 | 1.028 | 0.998 | — | +41.3% | 1.026 |
| microsoft/resnet-18 | 16 | 5015.55 | 5007.47 | — | 5011.67 | 0.998 | 1.001 | — | +4.4% | 0.999 |
| microsoft/resnet-18 | 32 | 4639.81 | 4645.26 | — | 4588.10 | 1.001 | 0.988 | — | +11.8% | 0.989 |
| microsoft/resnet-18 | 64 | 4426.82 | 4499.51 | — | 4491.86 | 1.016 | 0.998 | — | +4.0% | 1.015 |
| microsoft/resnet-18 | 128 | 3874.77 | 3890.49 | — | 3899.50 | 1.004 | 1.002 | — | +5.1% | 1.006 |
| microsoft/resnet-50 | 1 | 164.77 | 167.08 | — | 167.11 | 1.014 | 1.000 | — | +34.4% | 1.014 |
| microsoft/resnet-50 | 8 | 1328.80 | 1347.05 | — | 1346.98 | 1.014 | 1.000 | — | +33.4% | 1.014 |
| microsoft/resnet-50 | 16 | 1779.53 | 1762.75 | — | 1764.67 | 0.991 | 1.001 | — | +11.6% | 0.992 |
| microsoft/resnet-50 | 32 | 1459.57 | 1454.11 | — | 1448.14 | 0.996 | 0.996 | — | +13.4% | 0.992 |
| microsoft/resnet-50 | 64 | 1336.76 | 1336.31 | — | 1341.15 | 1.000 | 1.004 | — | +6.6% | 1.003 |
| microsoft/resnet-50 | 128 | 1214.57 | 1214.07 | — | 1213.63 | 1.000 | 1.000 | — | +6.4% | 0.999 |

→ A→B 가 파이프라이닝 이득, B→C 가 스로틀링.
→ 제품의 처리량을 현실화하려면 이 두 계수가 필요하다.

## 5. 관찰 (해석 아님)
- bytes 불일치가 있었던 조건: ['Qwen/Qwen2-1.5B b1', 'Qwen/Qwen2-1.5B b8', 'Qwen/Qwen2-1.5B b16', 'Qwen/Qwen2-1.5B b32', 'Qwen/Qwen2-1.5B b64', 'Qwen/Qwen2-1.5B b128', 'facebook/opt-125m b1', 'facebook/opt-125m b8', 'facebook/opt-125m b16', 'facebook/opt-125m b32', 'facebook/opt-125m b64', 'facebook/opt-125m b128', 'facebook/opt-350m b1', 'facebook/opt-350m b8', 'facebook/opt-350m b16', 'facebook/opt-350m b32', 'facebook/opt-350m b64', 'facebook/opt-350m b128', 'facebook/wav2vec2-base-960h b1', 'facebook/wav2vec2-base-960h b8', 'facebook/wav2vec2-base-960h b16', 'facebook/wav2vec2-base-960h b32', 'facebook/wav2vec2-base-960h b64', 'facebook/wav2vec2-base-960h b128', 'google-bert/bert-base-uncased b1', 'google-bert/bert-base-uncased b8', 'google-bert/bert-base-uncased b16', 'google-bert/bert-base-uncased b32', 'google-bert/bert-base-uncased b64', 'google-bert/bert-base-uncased b128', 'google-bert/bert-base-uncased b1', 'google-bert/bert-base-uncased b8', 'google-bert/bert-base-uncased b16', 'google-bert/bert-base-uncased b32', 'google-bert/bert-base-uncased b64', 'google-bert/bert-base-uncased b128', 'google-bert/bert-base-uncased b1', 'google-bert/bert-base-uncased b8', 'google-bert/bert-base-uncased b16', 'google-bert/bert-base-uncased b32', 'google-bert/bert-base-uncased b64', 'google-bert/bert-base-uncased b128', 'google-bert/bert-base-uncased b1', 'google-bert/bert-base-uncased b8', 'google-bert/bert-base-uncased b16', 'google-bert/bert-base-uncased b32', 'google-bert/bert-base-uncased b64', 'google-bert/bert-base-uncased b128', 'google-t5/t5-small b1', 'google-t5/t5-small b8', 'google-t5/t5-small b16', 'google-t5/t5-small b32', 'google-t5/t5-small b64', 'google-t5/t5-small b128']
- 예측기 warnings 원문:
  - Qwen/Qwen2-1.5B batch=1: decoder_llm predicts prompt processing plus an LM head over only the final hidden-state position; autoregressive decode repetition is not included
  - Qwen/Qwen2-1.5B batch=8: decoder_llm predicts prompt processing plus an LM head over only the final hidden-state position; autoregressive decode repetition is not included
  - Qwen/Qwen2-1.5B batch=16: decoder_llm predicts prompt processing plus an LM head over only the final hidden-state position; autoregressive decode repetition is not included
  - Qwen/Qwen2-1.5B batch=32: decoder_llm predicts prompt processing plus an LM head over only the final hidden-state position; autoregressive decode repetition is not included
  - Qwen/Qwen2-1.5B batch=32: the structural first-token correction is extrapolated beyond its measured batch/sequence range
  - Qwen/Qwen2-1.5B batch=64: decoder_llm predicts prompt processing plus an LM head over only the final hidden-state position; autoregressive decode repetition is not included
  - Qwen/Qwen2-1.5B batch=64: the structural first-token correction is extrapolated beyond its measured batch/sequence range
  - Qwen/Qwen2-1.5B batch=128: decoder_llm predicts prompt processing plus an LM head over only the final hidden-state position; autoregressive decode repetition is not included
  - Qwen/Qwen2-1.5B batch=128: the structural first-token correction is extrapolated beyond its measured batch/sequence range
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
  - Qwen/Qwen2-1.5B batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - Qwen/Qwen2-1.5B batch=1: py_warning:UserWarning:thermal_warm_zone: 75C >= slowdown threshold - 8C = 75C (burn-in window 7)
  - Qwen/Qwen2-1.5B batch=1: py_warning:UserWarning:thermal_slowdown_zone: 84C >= slowdown threshold 83C (burn-in window 14)
  - Qwen/Qwen2-1.5B batch=1: input_bytes mismatch: expected 512 (predictor formula), measured 1024 (actual tensor)
  - Qwen/Qwen2-1.5B batch=1: output_bytes mismatch: expected 303872 (predictor formula), measured 607744 (actual tensor)
  - Qwen/Qwen2-1.5B batch=1: py_warning:UserWarning:thermal_warm_zone: 80C >= slowdown threshold - 8C = 75C (sustained window 0)
  - Qwen/Qwen2-1.5B batch=1: py_warning:UserWarning:thermal_warm_zone: 75C >= slowdown threshold - 8C = 75C (sustained window 0)
  - Qwen/Qwen2-1.5B batch=1: py_warning:UserWarning:thermal_warm_zone: 79C >= slowdown threshold - 8C = 75C (sustained window 0)
  - Qwen/Qwen2-1.5B batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - Qwen/Qwen2-1.5B batch=8: py_warning:UserWarning:thermal_warm_zone: 75C >= slowdown threshold - 8C = 75C (burn-in window 7)
  - Qwen/Qwen2-1.5B batch=8: py_warning:UserWarning:thermal_slowdown_zone: 84C >= slowdown threshold 83C (burn-in window 14)
  - Qwen/Qwen2-1.5B batch=8: input_bytes mismatch: expected 4096 (predictor formula), measured 8192 (actual tensor)
  - Qwen/Qwen2-1.5B batch=8: output_bytes mismatch: expected 2430976 (predictor formula), measured 4861952 (actual tensor)
  - Qwen/Qwen2-1.5B batch=8: py_warning:UserWarning:thermal_warm_zone: 75C >= slowdown threshold - 8C = 75C (sustained window 13)
  - Qwen/Qwen2-1.5B batch=8: py_warning:UserWarning:thermal_slowdown_zone: 83C >= slowdown threshold 83C (sustained window 20)
  - Qwen/Qwen2-1.5B batch=8: py_warning:UserWarning:thermal_warm_zone: 77C >= slowdown threshold - 8C = 75C (sustained window 0)
  - Qwen/Qwen2-1.5B batch=8: py_warning:UserWarning:thermal_warm_zone: 75C >= slowdown threshold - 8C = 75C (sustained window 2)
  - Qwen/Qwen2-1.5B batch=8: py_warning:UserWarning:thermal_slowdown_zone: 83C >= slowdown threshold 83C (sustained window 11)
  - Qwen/Qwen2-1.5B batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - Qwen/Qwen2-1.5B batch=16: py_warning:UserWarning:thermal_warm_zone: 75C >= slowdown threshold - 8C = 75C (burn-in window 7)
  - Qwen/Qwen2-1.5B batch=16: py_warning:UserWarning:thermal_slowdown_zone: 84C >= slowdown threshold 83C (burn-in window 14)
  - Qwen/Qwen2-1.5B batch=16: input_bytes mismatch: expected 8192 (predictor formula), measured 16384 (actual tensor)
  - Qwen/Qwen2-1.5B batch=16: output_bytes mismatch: expected 4861952 (predictor formula), measured 9723904 (actual tensor)
  - Qwen/Qwen2-1.5B batch=16: py_warning:UserWarning:thermal_warm_zone: 77C >= slowdown threshold - 8C = 75C (sustained window 0)
  - Qwen/Qwen2-1.5B batch=16: py_warning:UserWarning:트랩 D: throttle_ratio=1.0518 > 1.05 - the burst window may not have been fully warmed up
  - Qwen/Qwen2-1.5B batch=16: py_warning:UserWarning:thermal_warm_zone: 75C >= slowdown threshold - 8C = 75C (sustained window 1)
  - Qwen/Qwen2-1.5B batch=16: py_warning:UserWarning:thermal_slowdown_zone: 83C >= slowdown threshold 83C (sustained window 9)
  - Qwen/Qwen2-1.5B batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - Qwen/Qwen2-1.5B batch=32: py_warning:UserWarning:thermal_warm_zone: 75C >= slowdown threshold - 8C = 75C (burn-in window 7)
  - Qwen/Qwen2-1.5B batch=32: py_warning:UserWarning:thermal_slowdown_zone: 84C >= slowdown threshold 83C (burn-in window 14)
  - Qwen/Qwen2-1.5B batch=32: input_bytes mismatch: expected 16384 (predictor formula), measured 32768 (actual tensor)
  - Qwen/Qwen2-1.5B batch=32: output_bytes mismatch: expected 9723904 (predictor formula), measured 19447808 (actual tensor)
  - Qwen/Qwen2-1.5B batch=32: py_warning:UserWarning:thermal_warm_zone: 75C >= slowdown threshold - 8C = 75C (sustained window 2)
  - Qwen/Qwen2-1.5B batch=32: py_warning:UserWarning:thermal_slowdown_zone: 83C >= slowdown threshold 83C (sustained window 10)
  - Qwen/Qwen2-1.5B batch=32: py_warning:UserWarning:thermal_warm_zone: 75C >= slowdown threshold - 8C = 75C (sustained window 8)
  - Qwen/Qwen2-1.5B batch=32: py_warning:UserWarning:thermal_slowdown_zone: 83C >= slowdown threshold 83C (sustained window 15)
  - Qwen/Qwen2-1.5B batch=32: py_warning:UserWarning:thermal_warm_zone: 76C >= slowdown threshold - 8C = 75C (sustained window 0)
  - Qwen/Qwen2-1.5B batch=64: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - Qwen/Qwen2-1.5B batch=64: py_warning:UserWarning:thermal_warm_zone: 75C >= slowdown threshold - 8C = 75C (burn-in window 7)
  - Qwen/Qwen2-1.5B batch=64: py_warning:UserWarning:thermal_slowdown_zone: 84C >= slowdown threshold 83C (burn-in window 14)
  - Qwen/Qwen2-1.5B batch=64: input_bytes mismatch: expected 32768 (predictor formula), measured 65536 (actual tensor)
  - Qwen/Qwen2-1.5B batch=64: output_bytes mismatch: expected 19447808 (predictor formula), measured 38895616 (actual tensor)
  - Qwen/Qwen2-1.5B batch=64: py_warning:UserWarning:thermal_warm_zone: 80C >= slowdown threshold - 8C = 75C (sustained window 0)
  - Qwen/Qwen2-1.5B batch=64: py_warning:UserWarning:thermal_slowdown_zone: 83C >= slowdown threshold 83C (sustained window 6)
  - Qwen/Qwen2-1.5B batch=64: py_warning:UserWarning:thermal_warm_zone: 79C >= slowdown threshold - 8C = 75C (sustained window 0)
  - Qwen/Qwen2-1.5B batch=64: py_warning:UserWarning:thermal_warm_zone: 76C >= slowdown threshold - 8C = 75C (sustained window 7)
  - Qwen/Qwen2-1.5B batch=64: py_warning:UserWarning:thermal_slowdown_zone: 83C >= slowdown threshold 83C (sustained window 14)
  - Qwen/Qwen2-1.5B batch=128: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - Qwen/Qwen2-1.5B batch=128: py_warning:UserWarning:thermal_warm_zone: 75C >= slowdown threshold - 8C = 75C (burn-in window 7)
  - Qwen/Qwen2-1.5B batch=128: py_warning:UserWarning:thermal_slowdown_zone: 84C >= slowdown threshold 83C (burn-in window 14)
  - Qwen/Qwen2-1.5B batch=128: input_bytes mismatch: expected 65536 (predictor formula), measured 131072 (actual tensor)
  - Qwen/Qwen2-1.5B batch=128: output_bytes mismatch: expected 38895616 (predictor formula), measured 77791232 (actual tensor)
  - Qwen/Qwen2-1.5B batch=128: py_warning:UserWarning:thermal_warm_zone: 80C >= slowdown threshold - 8C = 75C (sustained window 0)
  - Qwen/Qwen2-1.5B batch=128: py_warning:UserWarning:thermal_warm_zone: 76C >= slowdown threshold - 8C = 75C (sustained window 10)
  - Qwen/Qwen2-1.5B batch=128: py_warning:UserWarning:thermal_slowdown_zone: 83C >= slowdown threshold 83C (sustained window 17)
  - Qwen/Qwen2-1.5B batch=128: py_warning:UserWarning:thermal_warm_zone: 77C >= slowdown threshold - 8C = 75C (sustained window 3)
  - Qwen/Qwen2-1.5B batch=128: py_warning:UserWarning:thermal_slowdown_zone: 83C >= slowdown threshold 83C (sustained window 8)
  - facebook/opt-125m batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - facebook/opt-125m batch=1: py_warning:UserWarning:thermal_warm_zone: 79C >= slowdown threshold - 8C = 75C (burn-in window 0)
  - facebook/opt-125m batch=1: py_warning:UserWarning:thermal_slowdown_zone: 83C >= slowdown threshold 83C (burn-in window 14)
  - facebook/opt-125m batch=1: input_bytes mismatch: expected 512 (predictor formula), measured 1024 (actual tensor)
  - facebook/opt-125m batch=1: py_warning:UserWarning:thermal_warm_zone: 76C >= slowdown threshold - 8C = 75C (sustained window 0)
  - facebook/opt-125m batch=1: py_warning:UserWarning:thermal_warm_zone: 78C >= slowdown threshold - 8C = 75C (sustained window 0)
  - facebook/opt-125m batch=1: py_warning:UserWarning:thermal_warm_zone: 79C >= slowdown threshold - 8C = 75C (sustained window 0)
  - facebook/opt-125m batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - facebook/opt-125m batch=8: py_warning:UserWarning:thermal_warm_zone: 79C >= slowdown threshold - 8C = 75C (burn-in window 0)
  - facebook/opt-125m batch=8: py_warning:UserWarning:thermal_slowdown_zone: 83C >= slowdown threshold 83C (burn-in window 14)
  - facebook/opt-125m batch=8: input_bytes mismatch: expected 4096 (predictor formula), measured 8192 (actual tensor)
  - facebook/opt-125m batch=8: py_warning:UserWarning:thermal_warm_zone: 76C >= slowdown threshold - 8C = 75C (sustained window 0)
  - facebook/opt-125m batch=8: py_warning:UserWarning:thermal_slowdown_zone: 83C >= slowdown threshold 83C (sustained window 6)
  - facebook/opt-125m batch=8: py_warning:UserWarning:thermal_warm_zone: 75C >= slowdown threshold - 8C = 75C (sustained window 8)
  - facebook/opt-125m batch=8: py_warning:UserWarning:thermal_warm_zone: 76C >= slowdown threshold - 8C = 75C (sustained window 11)
  - facebook/opt-125m batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - facebook/opt-125m batch=16: py_warning:UserWarning:thermal_warm_zone: 79C >= slowdown threshold - 8C = 75C (burn-in window 0)
  - facebook/opt-125m batch=16: py_warning:UserWarning:thermal_slowdown_zone: 83C >= slowdown threshold 83C (burn-in window 14)
  - facebook/opt-125m batch=16: input_bytes mismatch: expected 8192 (predictor formula), measured 16384 (actual tensor)
  - facebook/opt-125m batch=16: py_warning:UserWarning:thermal_warm_zone: 81C >= slowdown threshold - 8C = 75C (sustained window 0)
  - facebook/opt-125m batch=16: py_warning:UserWarning:thermal_slowdown_zone: 83C >= slowdown threshold 83C (sustained window 2)
  - facebook/opt-125m batch=16: py_warning:UserWarning:thermal_slowdown_zone: 83C >= slowdown threshold 83C (sustained window 1)
  - facebook/opt-125m batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - facebook/opt-125m batch=32: py_warning:UserWarning:thermal_warm_zone: 79C >= slowdown threshold - 8C = 75C (burn-in window 0)
  - facebook/opt-125m batch=32: py_warning:UserWarning:thermal_slowdown_zone: 83C >= slowdown threshold 83C (burn-in window 14)
  - facebook/opt-125m batch=32: input_bytes mismatch: expected 16384 (predictor formula), measured 32768 (actual tensor)
  - facebook/opt-125m batch=32: py_warning:UserWarning:thermal_warm_zone: 75C >= slowdown threshold - 8C = 75C (sustained window 20)
  - facebook/opt-125m batch=32: py_warning:UserWarning:thermal_slowdown_zone: 83C >= slowdown threshold 83C (sustained window 29)
  - facebook/opt-125m batch=32: py_warning:UserWarning:thermal_warm_zone: 76C >= slowdown threshold - 8C = 75C (sustained window 0)
  - facebook/opt-125m batch=32: py_warning:UserWarning:thermal_slowdown_zone: 83C >= slowdown threshold 83C (sustained window 10)
  - facebook/opt-125m batch=32: py_warning:UserWarning:thermal_warm_zone: 75C >= slowdown threshold - 8C = 75C (sustained window 0)
  - facebook/opt-125m batch=32: py_warning:UserWarning:thermal_slowdown_zone: 83C >= slowdown threshold 83C (sustained window 9)
  - facebook/opt-125m batch=64: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - facebook/opt-125m batch=64: py_warning:UserWarning:thermal_warm_zone: 79C >= slowdown threshold - 8C = 75C (burn-in window 0)
  - facebook/opt-125m batch=64: py_warning:UserWarning:thermal_slowdown_zone: 83C >= slowdown threshold 83C (burn-in window 14)
  - facebook/opt-125m batch=64: input_bytes mismatch: expected 32768 (predictor formula), measured 65536 (actual tensor)
  - facebook/opt-125m batch=64: py_warning:UserWarning:thermal_warm_zone: 81C >= slowdown threshold - 8C = 75C (sustained window 0)
  - facebook/opt-125m batch=64: py_warning:UserWarning:thermal_warm_zone: 76C >= slowdown threshold - 8C = 75C (sustained window 0)
  - facebook/opt-125m batch=64: py_warning:UserWarning:thermal_slowdown_zone: 83C >= slowdown threshold 83C (sustained window 9)
  - facebook/opt-125m batch=64: py_warning:UserWarning:thermal_slowdown_zone: 83C >= slowdown threshold 83C (sustained window 0)
  - facebook/opt-125m batch=64: py_warning:UserWarning:thermal_warm_zone: 81C >= slowdown threshold - 8C = 75C (sustained window 4)
  - facebook/opt-125m batch=128: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - facebook/opt-125m batch=128: py_warning:UserWarning:thermal_warm_zone: 79C >= slowdown threshold - 8C = 75C (burn-in window 0)
  - facebook/opt-125m batch=128: py_warning:UserWarning:thermal_slowdown_zone: 83C >= slowdown threshold 83C (burn-in window 14)
  - facebook/opt-125m batch=128: input_bytes mismatch: expected 65536 (predictor formula), measured 131072 (actual tensor)
  - facebook/opt-125m batch=128: py_warning:UserWarning:thermal_slowdown_zone: 83C >= slowdown threshold 83C (sustained window 0)
  - facebook/opt-125m batch=128: py_warning:UserWarning:thermal_warm_zone: 81C >= slowdown threshold - 8C = 75C (sustained window 1)
  - facebook/opt-125m batch=128: py_warning:UserWarning:thermal_warm_zone: 81C >= slowdown threshold - 8C = 75C (sustained window 0)
  - facebook/opt-125m batch=128: py_warning:UserWarning:thermal_slowdown_zone: 83C >= slowdown threshold 83C (sustained window 5)
  - facebook/opt-125m batch=128: py_warning:UserWarning:thermal_warm_zone: 82C >= slowdown threshold - 8C = 75C (sustained window 3)
  - facebook/opt-350m batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - facebook/opt-350m batch=1: py_warning:UserWarning:thermal_warm_zone: 80C >= slowdown threshold - 8C = 75C (burn-in window 0)
  - facebook/opt-350m batch=1: input_bytes mismatch: expected 512 (predictor formula), measured 1024 (actual tensor)
  - facebook/opt-350m batch=1: py_warning:UserWarning:thermal_warm_zone: 78C >= slowdown threshold - 8C = 75C (sustained window 0)
  - facebook/opt-350m batch=1: py_warning:UserWarning:thermal_warm_zone: 75C >= slowdown threshold - 8C = 75C (sustained window 10)
  - facebook/opt-350m batch=1: py_warning:UserWarning:thermal_warm_zone: 80C >= slowdown threshold - 8C = 75C (sustained window 0)
  - facebook/opt-350m batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - facebook/opt-350m batch=8: py_warning:UserWarning:thermal_warm_zone: 80C >= slowdown threshold - 8C = 75C (burn-in window 0)
  - facebook/opt-350m batch=8: input_bytes mismatch: expected 4096 (predictor formula), measured 8192 (actual tensor)
  - facebook/opt-350m batch=8: py_warning:UserWarning:thermal_warm_zone: 78C >= slowdown threshold - 8C = 75C (sustained window 0)
  - facebook/opt-350m batch=8: py_warning:UserWarning:thermal_slowdown_zone: 83C >= slowdown threshold 83C (sustained window 16)
  - facebook/opt-350m batch=8: py_warning:UserWarning:thermal_warm_zone: 77C >= slowdown threshold - 8C = 75C (sustained window 0)
  - facebook/opt-350m batch=8: py_warning:UserWarning:thermal_warm_zone: 76C >= slowdown threshold - 8C = 75C (sustained window 10)
  - facebook/opt-350m batch=8: py_warning:UserWarning:thermal_slowdown_zone: 83C >= slowdown threshold 83C (sustained window 18)
  - facebook/opt-350m batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - facebook/opt-350m batch=16: py_warning:UserWarning:thermal_warm_zone: 80C >= slowdown threshold - 8C = 75C (burn-in window 0)
  - facebook/opt-350m batch=16: input_bytes mismatch: expected 8192 (predictor formula), measured 16384 (actual tensor)
  - facebook/opt-350m batch=16: py_warning:UserWarning:thermal_warm_zone: 75C >= slowdown threshold - 8C = 75C (sustained window 1)
  - facebook/opt-350m batch=16: py_warning:UserWarning:thermal_slowdown_zone: 83C >= slowdown threshold 83C (sustained window 11)
  - facebook/opt-350m batch=16: py_warning:UserWarning:thermal_warm_zone: 76C >= slowdown threshold - 8C = 75C (sustained window 6)
  - facebook/opt-350m batch=16: py_warning:UserWarning:thermal_slowdown_zone: 83C >= slowdown threshold 83C (sustained window 14)
  - facebook/opt-350m batch=16: py_warning:UserWarning:thermal_warm_zone: 76C >= slowdown threshold - 8C = 75C (sustained window 0)
  - facebook/opt-350m batch=16: py_warning:UserWarning:thermal_slowdown_zone: 83C >= slowdown threshold 83C (sustained window 7)
  - facebook/opt-350m batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - facebook/opt-350m batch=32: py_warning:UserWarning:thermal_warm_zone: 80C >= slowdown threshold - 8C = 75C (burn-in window 0)
  - facebook/opt-350m batch=32: input_bytes mismatch: expected 16384 (predictor formula), measured 32768 (actual tensor)
  - facebook/opt-350m batch=32: py_warning:UserWarning:thermal_warm_zone: 78C >= slowdown threshold - 8C = 75C (sustained window 0)
  - facebook/opt-350m batch=32: py_warning:UserWarning:thermal_slowdown_zone: 83C >= slowdown threshold 83C (sustained window 6)
  - facebook/opt-350m batch=32: py_warning:UserWarning:thermal_warm_zone: 82C >= slowdown threshold - 8C = 75C (sustained window 0)
  - facebook/opt-350m batch=32: py_warning:UserWarning:thermal_warm_zone: 80C >= slowdown threshold - 8C = 75C (sustained window 0)
  - facebook/opt-350m batch=64: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - facebook/opt-350m batch=64: py_warning:UserWarning:thermal_warm_zone: 80C >= slowdown threshold - 8C = 75C (burn-in window 0)
  - facebook/opt-350m batch=64: input_bytes mismatch: expected 32768 (predictor formula), measured 65536 (actual tensor)
  - facebook/opt-350m batch=64: py_warning:UserWarning:thermal_slowdown_zone: 83C >= slowdown threshold 83C (sustained window 0)
  - facebook/opt-350m batch=64: py_warning:UserWarning:thermal_warm_zone: 80C >= slowdown threshold - 8C = 75C (sustained window 3)
  - facebook/opt-350m batch=64: py_warning:UserWarning:thermal_warm_zone: 81C >= slowdown threshold - 8C = 75C (sustained window 0)
  - facebook/opt-350m batch=64: py_warning:UserWarning:thermal_warm_zone: 82C >= slowdown threshold - 8C = 75C (sustained window 0)
  - facebook/opt-350m batch=128: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - facebook/opt-350m batch=128: py_warning:UserWarning:thermal_warm_zone: 80C >= slowdown threshold - 8C = 75C (burn-in window 0)
  - facebook/opt-350m batch=128: input_bytes mismatch: expected 65536 (predictor formula), measured 131072 (actual tensor)
  - facebook/opt-350m batch=128: py_warning:UserWarning:thermal_warm_zone: 78C >= slowdown threshold - 8C = 75C (sustained window 0)
  - facebook/opt-350m batch=128: py_warning:UserWarning:thermal_slowdown_zone: 83C >= slowdown threshold 83C (sustained window 5)
  - facebook/opt-350m batch=128: py_warning:UserWarning:thermal_warm_zone: 82C >= slowdown threshold - 8C = 75C (sustained window 0)
  - facebook/wav2vec2-base-960h batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - facebook/wav2vec2-base-960h batch=1: py_warning:UserWarning:thermal_warm_zone: 81C >= slowdown threshold - 8C = 75C (burn-in window 0)
  - facebook/wav2vec2-base-960h batch=1: py_warning:UserWarning:thermal_slowdown_zone: 83C >= slowdown threshold 83C (burn-in window 5)
  - facebook/wav2vec2-base-960h batch=1: output_bytes mismatch: expected 153600 (predictor formula), measured 152064 (actual tensor)
  - facebook/wav2vec2-base-960h batch=1: py_warning:UserWarning:thermal_warm_zone: 75C >= slowdown threshold - 8C = 75C (sustained window 0)
  - facebook/wav2vec2-base-960h batch=1: py_warning:UserWarning:thermal_warm_zone: 80C >= slowdown threshold - 8C = 75C (sustained window 0)
  - facebook/wav2vec2-base-960h batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - facebook/wav2vec2-base-960h batch=8: py_warning:UserWarning:thermal_warm_zone: 81C >= slowdown threshold - 8C = 75C (burn-in window 0)
  - facebook/wav2vec2-base-960h batch=8: py_warning:UserWarning:thermal_slowdown_zone: 83C >= slowdown threshold 83C (burn-in window 5)
  - facebook/wav2vec2-base-960h batch=8: output_bytes mismatch: expected 1228800 (predictor formula), measured 1216512 (actual tensor)
  - facebook/wav2vec2-base-960h batch=8: py_warning:UserWarning:thermal_warm_zone: 79C >= slowdown threshold - 8C = 75C (sustained window 0)
  - facebook/wav2vec2-base-960h batch=8: py_warning:UserWarning:thermal_slowdown_zone: 83C >= slowdown threshold 83C (sustained window 16)
  - facebook/wav2vec2-base-960h batch=8: py_warning:UserWarning:thermal_warm_zone: 75C >= slowdown threshold - 8C = 75C (sustained window 15)
  - facebook/wav2vec2-base-960h batch=8: py_warning:UserWarning:thermal_slowdown_zone: 83C >= slowdown threshold 83C (sustained window 23)
  - facebook/wav2vec2-base-960h batch=8: py_warning:UserWarning:thermal_warm_zone: 76C >= slowdown threshold - 8C = 75C (sustained window 0)
  - facebook/wav2vec2-base-960h batch=8: py_warning:UserWarning:thermal_slowdown_zone: 83C >= slowdown threshold 83C (sustained window 8)
  - facebook/wav2vec2-base-960h batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - facebook/wav2vec2-base-960h batch=16: py_warning:UserWarning:thermal_warm_zone: 81C >= slowdown threshold - 8C = 75C (burn-in window 0)
  - facebook/wav2vec2-base-960h batch=16: py_warning:UserWarning:thermal_slowdown_zone: 83C >= slowdown threshold 83C (burn-in window 5)
  - facebook/wav2vec2-base-960h batch=16: output_bytes mismatch: expected 2457600 (predictor formula), measured 2433024 (actual tensor)
  - facebook/wav2vec2-base-960h batch=16: py_warning:UserWarning:thermal_warm_zone: 80C >= slowdown threshold - 8C = 75C (sustained window 0)
  - facebook/wav2vec2-base-960h batch=16: py_warning:UserWarning:thermal_slowdown_zone: 83C >= slowdown threshold 83C (sustained window 3)
  - facebook/wav2vec2-base-960h batch=16: py_warning:UserWarning:thermal_warm_zone: 81C >= slowdown threshold - 8C = 75C (sustained window 0)
  - facebook/wav2vec2-base-960h batch=16: py_warning:UserWarning:thermal_slowdown_zone: 83C >= slowdown threshold 83C (sustained window 0)
  - facebook/wav2vec2-base-960h batch=16: py_warning:UserWarning:thermal_warm_zone: 81C >= slowdown threshold - 8C = 75C (sustained window 6)
  - facebook/wav2vec2-base-960h batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - facebook/wav2vec2-base-960h batch=32: py_warning:UserWarning:thermal_warm_zone: 81C >= slowdown threshold - 8C = 75C (burn-in window 0)
  - facebook/wav2vec2-base-960h batch=32: py_warning:UserWarning:thermal_slowdown_zone: 83C >= slowdown threshold 83C (burn-in window 5)
  - facebook/wav2vec2-base-960h batch=32: output_bytes mismatch: expected 4915200 (predictor formula), measured 4866048 (actual tensor)
  - facebook/wav2vec2-base-960h batch=32: py_warning:UserWarning:thermal_warm_zone: 82C >= slowdown threshold - 8C = 75C (sustained window 0)
  - facebook/wav2vec2-base-960h batch=32: py_warning:UserWarning:thermal_slowdown_zone: 83C >= slowdown threshold 83C (sustained window 1)
  - facebook/wav2vec2-base-960h batch=32: py_warning:UserWarning:thermal_warm_zone: 81C >= slowdown threshold - 8C = 75C (sustained window 0)
  - facebook/wav2vec2-base-960h batch=32: py_warning:UserWarning:thermal_warm_zone: 79C >= slowdown threshold - 8C = 75C (sustained window 0)
  - facebook/wav2vec2-base-960h batch=32: py_warning:UserWarning:thermal_slowdown_zone: 83C >= slowdown threshold 83C (sustained window 3)
  - facebook/wav2vec2-base-960h batch=32: steady_not_reached: tail slope 1.39 %/min > 1.0 after 240s (max 240s); recorded as is (M3)
  - facebook/wav2vec2-base-960h batch=64: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - facebook/wav2vec2-base-960h batch=64: py_warning:UserWarning:thermal_warm_zone: 81C >= slowdown threshold - 8C = 75C (burn-in window 0)
  - facebook/wav2vec2-base-960h batch=64: py_warning:UserWarning:thermal_slowdown_zone: 83C >= slowdown threshold 83C (burn-in window 5)
  - facebook/wav2vec2-base-960h batch=64: output_bytes mismatch: expected 9830400 (predictor formula), measured 9732096 (actual tensor)
  - facebook/wav2vec2-base-960h batch=64: py_warning:UserWarning:thermal_warm_zone: 81C >= slowdown threshold - 8C = 75C (sustained window 0)
  - facebook/wav2vec2-base-960h batch=64: py_warning:UserWarning:thermal_slowdown_zone: 83C >= slowdown threshold 83C (sustained window 7)
  - facebook/wav2vec2-base-960h batch=64: py_warning:UserWarning:thermal_slowdown_zone: 83C >= slowdown threshold 83C (sustained window 0)
  - facebook/wav2vec2-base-960h batch=64: py_warning:UserWarning:thermal_warm_zone: 81C >= slowdown threshold - 8C = 75C (sustained window 1)
  - facebook/wav2vec2-base-960h batch=128: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - facebook/wav2vec2-base-960h batch=128: py_warning:UserWarning:thermal_warm_zone: 81C >= slowdown threshold - 8C = 75C (burn-in window 0)
  - facebook/wav2vec2-base-960h batch=128: py_warning:UserWarning:thermal_slowdown_zone: 83C >= slowdown threshold 83C (burn-in window 5)
  - facebook/wav2vec2-base-960h batch=128: output_bytes mismatch: expected 19660800 (predictor formula), measured 19464192 (actual tensor)
  - facebook/wav2vec2-base-960h batch=128: py_warning:UserWarning:thermal_warm_zone: 82C >= slowdown threshold - 8C = 75C (sustained window 0)
  - facebook/wav2vec2-base-960h batch=128: py_warning:UserWarning:thermal_slowdown_zone: 83C >= slowdown threshold 83C (sustained window 3)
  - facebook/wav2vec2-base-960h batch=128: py_warning:UserWarning:thermal_warm_zone: 81C >= slowdown threshold - 8C = 75C (sustained window 0)
  - facebook/wav2vec2-base-960h batch=128: py_warning:UserWarning:thermal_slowdown_zone: 83C >= slowdown threshold 83C (sustained window 8)
  - google-bert/bert-base-uncased batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-bert/bert-base-uncased batch=1: py_warning:UserWarning:thermal_warm_zone: 82C >= slowdown threshold - 8C = 75C (burn-in window 0)
  - google-bert/bert-base-uncased batch=1: py_warning:UserWarning:thermal_slowdown_zone: 83C >= slowdown threshold 83C (burn-in window 1)
  - google-bert/bert-base-uncased batch=1: input_bytes mismatch: expected 256 (predictor formula), measured 512 (actual tensor)
  - google-bert/bert-base-uncased batch=1: py_warning:UserWarning:thermal_warm_zone: 75C >= slowdown threshold - 8C = 75C (sustained window 7)
  - google-bert/bert-base-uncased batch=1: py_warning:UserWarning:thermal_warm_zone: 76C >= slowdown threshold - 8C = 75C (sustained window 0)
  - google-bert/bert-base-uncased batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-bert/bert-base-uncased batch=8: py_warning:UserWarning:thermal_warm_zone: 82C >= slowdown threshold - 8C = 75C (burn-in window 0)
  - google-bert/bert-base-uncased batch=8: py_warning:UserWarning:thermal_slowdown_zone: 83C >= slowdown threshold 83C (burn-in window 1)
  - google-bert/bert-base-uncased batch=8: input_bytes mismatch: expected 2048 (predictor formula), measured 4096 (actual tensor)
  - google-bert/bert-base-uncased batch=8: py_warning:UserWarning:thermal_warm_zone: 75C >= slowdown threshold - 8C = 75C (sustained window 9)
  - google-bert/bert-base-uncased batch=8: py_warning:UserWarning:thermal_warm_zone: 76C >= slowdown threshold - 8C = 75C (sustained window 0)
  - google-bert/bert-base-uncased batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-bert/bert-base-uncased batch=16: py_warning:UserWarning:thermal_warm_zone: 82C >= slowdown threshold - 8C = 75C (burn-in window 0)
  - google-bert/bert-base-uncased batch=16: py_warning:UserWarning:thermal_slowdown_zone: 83C >= slowdown threshold 83C (burn-in window 1)
  - google-bert/bert-base-uncased batch=16: input_bytes mismatch: expected 4096 (predictor formula), measured 8192 (actual tensor)
  - google-bert/bert-base-uncased batch=16: py_warning:UserWarning:thermal_warm_zone: 77C >= slowdown threshold - 8C = 75C (sustained window 0)
  - google-bert/bert-base-uncased batch=16: py_warning:UserWarning:thermal_warm_zone: 75C >= slowdown threshold - 8C = 75C (sustained window 2)
  - google-bert/bert-base-uncased batch=16: py_warning:UserWarning:thermal_slowdown_zone: 83C >= slowdown threshold 83C (sustained window 11)
  - google-bert/bert-base-uncased batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-bert/bert-base-uncased batch=32: py_warning:UserWarning:thermal_warm_zone: 82C >= slowdown threshold - 8C = 75C (burn-in window 0)
  - google-bert/bert-base-uncased batch=32: py_warning:UserWarning:thermal_slowdown_zone: 83C >= slowdown threshold 83C (burn-in window 1)
  - google-bert/bert-base-uncased batch=32: input_bytes mismatch: expected 8192 (predictor formula), measured 16384 (actual tensor)
  - google-bert/bert-base-uncased batch=32: py_warning:UserWarning:thermal_slowdown_zone: 83C >= slowdown threshold 83C (sustained window 0)
  - google-bert/bert-base-uncased batch=32: py_warning:UserWarning:thermal_warm_zone: 82C >= slowdown threshold - 8C = 75C (sustained window 6)
  - google-bert/bert-base-uncased batch=32: py_warning:UserWarning:thermal_warm_zone: 76C >= slowdown threshold - 8C = 75C (sustained window 0)
  - google-bert/bert-base-uncased batch=32: py_warning:UserWarning:thermal_slowdown_zone: 83C >= slowdown threshold 83C (sustained window 5)
  - google-bert/bert-base-uncased batch=64: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-bert/bert-base-uncased batch=64: py_warning:UserWarning:thermal_warm_zone: 82C >= slowdown threshold - 8C = 75C (burn-in window 0)
  - google-bert/bert-base-uncased batch=64: py_warning:UserWarning:thermal_slowdown_zone: 83C >= slowdown threshold 83C (burn-in window 1)
  - google-bert/bert-base-uncased batch=64: input_bytes mismatch: expected 16384 (predictor formula), measured 32768 (actual tensor)
  - google-bert/bert-base-uncased batch=64: py_warning:UserWarning:thermal_warm_zone: 75C >= slowdown threshold - 8C = 75C (sustained window 3)
  - google-bert/bert-base-uncased batch=64: py_warning:UserWarning:thermal_slowdown_zone: 83C >= slowdown threshold 83C (sustained window 11)
  - google-bert/bert-base-uncased batch=64: py_warning:UserWarning:thermal_warm_zone: 82C >= slowdown threshold - 8C = 75C (sustained window 0)
  - google-bert/bert-base-uncased batch=64: py_warning:UserWarning:thermal_slowdown_zone: 83C >= slowdown threshold 83C (sustained window 0)
  - google-bert/bert-base-uncased batch=64: py_warning:UserWarning:thermal_warm_zone: 82C >= slowdown threshold - 8C = 75C (sustained window 1)
  - google-bert/bert-base-uncased batch=64: py_warning:UserWarning:트랩 D: throttle_ratio=1.0708 > 1.05 - the burst window may not have been fully warmed up
  - google-bert/bert-base-uncased batch=128: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-bert/bert-base-uncased batch=128: py_warning:UserWarning:thermal_warm_zone: 82C >= slowdown threshold - 8C = 75C (burn-in window 0)
  - google-bert/bert-base-uncased batch=128: py_warning:UserWarning:thermal_slowdown_zone: 83C >= slowdown threshold 83C (burn-in window 1)
  - google-bert/bert-base-uncased batch=128: input_bytes mismatch: expected 32768 (predictor formula), measured 65536 (actual tensor)
  - google-bert/bert-base-uncased batch=128: py_warning:UserWarning:thermal_warm_zone: 76C >= slowdown threshold - 8C = 75C (sustained window 0)
  - google-bert/bert-base-uncased batch=128: py_warning:UserWarning:thermal_slowdown_zone: 83C >= slowdown threshold 83C (sustained window 12)
  - google-bert/bert-base-uncased batch=128: py_warning:UserWarning:thermal_slowdown_zone: 83C >= slowdown threshold 83C (sustained window 0)
  - google-bert/bert-base-uncased batch=128: py_warning:UserWarning:thermal_warm_zone: 82C >= slowdown threshold - 8C = 75C (sustained window 2)
  - google-bert/bert-base-uncased batch=128: py_warning:UserWarning:thermal_warm_zone: 81C >= slowdown threshold - 8C = 75C (sustained window 1)
  - google-bert/bert-base-uncased batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-bert/bert-base-uncased batch=1: py_warning:UserWarning:thermal_warm_zone: 81C >= slowdown threshold - 8C = 75C (burn-in window 0)
  - google-bert/bert-base-uncased batch=1: py_warning:UserWarning:thermal_slowdown_zone: 84C >= slowdown threshold 83C (burn-in window 1)
  - google-bert/bert-base-uncased batch=1: input_bytes mismatch: expected 512 (predictor formula), measured 1024 (actual tensor)
  - google-bert/bert-base-uncased batch=1: py_warning:UserWarning:thermal_warm_zone: 76C >= slowdown threshold - 8C = 75C (sustained window 0)
  - google-bert/bert-base-uncased batch=1: py_warning:UserWarning:thermal_warm_zone: 79C >= slowdown threshold - 8C = 75C (sustained window 0)
  - google-bert/bert-base-uncased batch=1: py_warning:UserWarning:thermal_warm_zone: 78C >= slowdown threshold - 8C = 75C (sustained window 0)
  - google-bert/bert-base-uncased batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-bert/bert-base-uncased batch=8: py_warning:UserWarning:thermal_warm_zone: 81C >= slowdown threshold - 8C = 75C (burn-in window 0)
  - google-bert/bert-base-uncased batch=8: py_warning:UserWarning:thermal_slowdown_zone: 84C >= slowdown threshold 83C (burn-in window 1)
  - google-bert/bert-base-uncased batch=8: input_bytes mismatch: expected 4096 (predictor formula), measured 8192 (actual tensor)
  - google-bert/bert-base-uncased batch=8: py_warning:UserWarning:thermal_warm_zone: 75C >= slowdown threshold - 8C = 75C (sustained window 17)
  - google-bert/bert-base-uncased batch=8: py_warning:UserWarning:thermal_warm_zone: 76C >= slowdown threshold - 8C = 75C (sustained window 0)
  - google-bert/bert-base-uncased batch=8: py_warning:UserWarning:thermal_slowdown_zone: 83C >= slowdown threshold 83C (sustained window 8)
  - google-bert/bert-base-uncased batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-bert/bert-base-uncased batch=16: py_warning:UserWarning:thermal_warm_zone: 81C >= slowdown threshold - 8C = 75C (burn-in window 0)
  - google-bert/bert-base-uncased batch=16: py_warning:UserWarning:thermal_slowdown_zone: 84C >= slowdown threshold 83C (burn-in window 1)
  - google-bert/bert-base-uncased batch=16: input_bytes mismatch: expected 8192 (predictor formula), measured 16384 (actual tensor)
  - google-bert/bert-base-uncased batch=16: py_warning:UserWarning:thermal_slowdown_zone: 83C >= slowdown threshold 83C (sustained window 0)
  - google-bert/bert-base-uncased batch=16: py_warning:UserWarning:thermal_warm_zone: 81C >= slowdown threshold - 8C = 75C (sustained window 3)
  - google-bert/bert-base-uncased batch=16: py_warning:UserWarning:thermal_warm_zone: 76C >= slowdown threshold - 8C = 75C (sustained window 0)
  - google-bert/bert-base-uncased batch=16: py_warning:UserWarning:thermal_slowdown_zone: 83C >= slowdown threshold 83C (sustained window 5)
  - google-bert/bert-base-uncased batch=16: py_warning:UserWarning:thermal_warm_zone: 82C >= slowdown threshold - 8C = 75C (sustained window 0)
  - google-bert/bert-base-uncased batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-bert/bert-base-uncased batch=32: py_warning:UserWarning:thermal_warm_zone: 81C >= slowdown threshold - 8C = 75C (burn-in window 0)
  - google-bert/bert-base-uncased batch=32: py_warning:UserWarning:thermal_slowdown_zone: 84C >= slowdown threshold 83C (burn-in window 1)
  - google-bert/bert-base-uncased batch=32: input_bytes mismatch: expected 16384 (predictor formula), measured 32768 (actual tensor)
  - google-bert/bert-base-uncased batch=32: py_warning:UserWarning:thermal_warm_zone: 80C >= slowdown threshold - 8C = 75C (sustained window 0)
  - google-bert/bert-base-uncased batch=32: py_warning:UserWarning:thermal_warm_zone: 82C >= slowdown threshold - 8C = 75C (sustained window 0)
  - google-bert/bert-base-uncased batch=32: py_warning:UserWarning:thermal_slowdown_zone: 83C >= slowdown threshold 83C (sustained window 4)
  - google-bert/bert-base-uncased batch=64: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-bert/bert-base-uncased batch=64: py_warning:UserWarning:thermal_warm_zone: 81C >= slowdown threshold - 8C = 75C (burn-in window 0)
  - google-bert/bert-base-uncased batch=64: py_warning:UserWarning:thermal_slowdown_zone: 84C >= slowdown threshold 83C (burn-in window 1)
  - google-bert/bert-base-uncased batch=64: input_bytes mismatch: expected 32768 (predictor formula), measured 65536 (actual tensor)
  - google-bert/bert-base-uncased batch=64: py_warning:UserWarning:thermal_warm_zone: 82C >= slowdown threshold - 8C = 75C (sustained window 0)
  - google-bert/bert-base-uncased batch=64: py_warning:UserWarning:thermal_warm_zone: 81C >= slowdown threshold - 8C = 75C (sustained window 0)
  - google-bert/bert-base-uncased batch=64: py_warning:UserWarning:thermal_slowdown_zone: 83C >= slowdown threshold 83C (sustained window 13)
  - google-bert/bert-base-uncased batch=64: py_warning:UserWarning:thermal_slowdown_zone: 83C >= slowdown threshold 83C (sustained window 14)
  - google-bert/bert-base-uncased batch=128: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-bert/bert-base-uncased batch=128: py_warning:UserWarning:thermal_warm_zone: 81C >= slowdown threshold - 8C = 75C (burn-in window 0)
  - google-bert/bert-base-uncased batch=128: py_warning:UserWarning:thermal_slowdown_zone: 84C >= slowdown threshold 83C (burn-in window 1)
  - google-bert/bert-base-uncased batch=128: input_bytes mismatch: expected 65536 (predictor formula), measured 131072 (actual tensor)
  - google-bert/bert-base-uncased batch=128: py_warning:UserWarning:thermal_warm_zone: 78C >= slowdown threshold - 8C = 75C (sustained window 0)
  - google-bert/bert-base-uncased batch=128: py_warning:UserWarning:thermal_slowdown_zone: 83C >= slowdown threshold 83C (sustained window 17)
  - google-bert/bert-base-uncased batch=128: py_warning:UserWarning:thermal_warm_zone: 81C >= slowdown threshold - 8C = 75C (sustained window 0)
  - google-bert/bert-base-uncased batch=128: py_warning:UserWarning:thermal_warm_zone: 82C >= slowdown threshold - 8C = 75C (sustained window 0)
  - google-bert/bert-base-uncased batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-bert/bert-base-uncased batch=1: py_warning:UserWarning:thermal_warm_zone: 81C >= slowdown threshold - 8C = 75C (burn-in window 0)
  - google-bert/bert-base-uncased batch=1: py_warning:UserWarning:thermal_slowdown_zone: 83C >= slowdown threshold 83C (burn-in window 3)
  - google-bert/bert-base-uncased batch=1: input_bytes mismatch: expected 1024 (predictor formula), measured 2048 (actual tensor)
  - google-bert/bert-base-uncased batch=1: py_warning:UserWarning:thermal_warm_zone: 79C >= slowdown threshold - 8C = 75C (sustained window 0)
  - google-bert/bert-base-uncased batch=1: py_warning:UserWarning:thermal_warm_zone: 81C >= slowdown threshold - 8C = 75C (sustained window 0)
  - google-bert/bert-base-uncased batch=1: py_warning:UserWarning:thermal_warm_zone: 77C >= slowdown threshold - 8C = 75C (sustained window 0)
  - google-bert/bert-base-uncased batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-bert/bert-base-uncased batch=8: py_warning:UserWarning:thermal_warm_zone: 81C >= slowdown threshold - 8C = 75C (burn-in window 0)
  - google-bert/bert-base-uncased batch=8: py_warning:UserWarning:thermal_slowdown_zone: 83C >= slowdown threshold 83C (burn-in window 3)
  - google-bert/bert-base-uncased batch=8: input_bytes mismatch: expected 8192 (predictor formula), measured 16384 (actual tensor)
  - google-bert/bert-base-uncased batch=8: py_warning:UserWarning:thermal_warm_zone: 77C >= slowdown threshold - 8C = 75C (sustained window 0)
  - google-bert/bert-base-uncased batch=8: py_warning:UserWarning:thermal_warm_zone: 80C >= slowdown threshold - 8C = 75C (sustained window 0)
  - google-bert/bert-base-uncased batch=8: py_warning:UserWarning:thermal_warm_zone: 76C >= slowdown threshold - 8C = 75C (sustained window 10)
  - google-bert/bert-base-uncased batch=8: py_warning:UserWarning:thermal_slowdown_zone: 83C >= slowdown threshold 83C (sustained window 19)
  - google-bert/bert-base-uncased batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-bert/bert-base-uncased batch=16: py_warning:UserWarning:thermal_warm_zone: 81C >= slowdown threshold - 8C = 75C (burn-in window 0)
  - google-bert/bert-base-uncased batch=16: py_warning:UserWarning:thermal_slowdown_zone: 83C >= slowdown threshold 83C (burn-in window 3)
  - google-bert/bert-base-uncased batch=16: input_bytes mismatch: expected 16384 (predictor formula), measured 32768 (actual tensor)
  - google-bert/bert-base-uncased batch=16: py_warning:UserWarning:thermal_warm_zone: 75C >= slowdown threshold - 8C = 75C (sustained window 0)
  - google-bert/bert-base-uncased batch=16: py_warning:UserWarning:thermal_slowdown_zone: 83C >= slowdown threshold 83C (sustained window 6)
  - google-bert/bert-base-uncased batch=16: py_warning:UserWarning:thermal_warm_zone: 79C >= slowdown threshold - 8C = 75C (sustained window 0)
  - google-bert/bert-base-uncased batch=16: py_warning:UserWarning:thermal_slowdown_zone: 84C >= slowdown threshold 83C (sustained window 3)
  - google-bert/bert-base-uncased batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-bert/bert-base-uncased batch=32: py_warning:UserWarning:thermal_warm_zone: 81C >= slowdown threshold - 8C = 75C (burn-in window 0)
  - google-bert/bert-base-uncased batch=32: py_warning:UserWarning:thermal_slowdown_zone: 83C >= slowdown threshold 83C (burn-in window 3)
  - google-bert/bert-base-uncased batch=32: input_bytes mismatch: expected 32768 (predictor formula), measured 65536 (actual tensor)
  - google-bert/bert-base-uncased batch=32: py_warning:UserWarning:thermal_warm_zone: 81C >= slowdown threshold - 8C = 75C (sustained window 0)
  - google-bert/bert-base-uncased batch=32: py_warning:UserWarning:thermal_slowdown_zone: 83C >= slowdown threshold 83C (sustained window 4)
  - google-bert/bert-base-uncased batch=32: py_warning:UserWarning:thermal_slowdown_zone: 83C >= slowdown threshold 83C (sustained window 0)
  - google-bert/bert-base-uncased batch=32: py_warning:UserWarning:thermal_warm_zone: 81C >= slowdown threshold - 8C = 75C (sustained window 2)
  - google-bert/bert-base-uncased batch=32: py_warning:UserWarning:thermal_warm_zone: 77C >= slowdown threshold - 8C = 75C (sustained window 0)
  - google-bert/bert-base-uncased batch=32: py_warning:UserWarning:thermal_slowdown_zone: 83C >= slowdown threshold 83C (sustained window 12)
  - google-bert/bert-base-uncased batch=32: steady_not_reached: tail slope -1.73 %/min > 1.0 after 240s (max 240s); recorded as is (M3)
  - google-bert/bert-base-uncased batch=64: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-bert/bert-base-uncased batch=64: py_warning:UserWarning:thermal_warm_zone: 81C >= slowdown threshold - 8C = 75C (burn-in window 0)
  - google-bert/bert-base-uncased batch=64: py_warning:UserWarning:thermal_slowdown_zone: 83C >= slowdown threshold 83C (burn-in window 3)
  - google-bert/bert-base-uncased batch=64: input_bytes mismatch: expected 65536 (predictor formula), measured 131072 (actual tensor)
  - google-bert/bert-base-uncased batch=64: py_warning:UserWarning:thermal_slowdown_zone: 83C >= slowdown threshold 83C (sustained window 0)
  - google-bert/bert-base-uncased batch=64: py_warning:UserWarning:thermal_warm_zone: 82C >= slowdown threshold - 8C = 75C (sustained window 2)
  - google-bert/bert-base-uncased batch=64: py_warning:UserWarning:thermal_warm_zone: 80C >= slowdown threshold - 8C = 75C (sustained window 0)
  - google-bert/bert-base-uncased batch=64: py_warning:UserWarning:thermal_slowdown_zone: 83C >= slowdown threshold 83C (sustained window 4)
  - google-bert/bert-base-uncased batch=64: py_warning:UserWarning:thermal_warm_zone: 76C >= slowdown threshold - 8C = 75C (sustained window 0)
  - google-bert/bert-base-uncased batch=64: py_warning:UserWarning:thermal_slowdown_zone: 83C >= slowdown threshold 83C (sustained window 14)
  - google-bert/bert-base-uncased batch=128: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-bert/bert-base-uncased batch=128: py_warning:UserWarning:thermal_warm_zone: 81C >= slowdown threshold - 8C = 75C (burn-in window 0)
  - google-bert/bert-base-uncased batch=128: py_warning:UserWarning:thermal_slowdown_zone: 83C >= slowdown threshold 83C (burn-in window 3)
  - google-bert/bert-base-uncased batch=128: input_bytes mismatch: expected 131072 (predictor formula), measured 262144 (actual tensor)
  - google-bert/bert-base-uncased batch=128: py_warning:UserWarning:thermal_warm_zone: 82C >= slowdown threshold - 8C = 75C (sustained window 0)
  - google-bert/bert-base-uncased batch=128: py_warning:UserWarning:thermal_warm_zone: 77C >= slowdown threshold - 8C = 75C (sustained window 0)
  - google-bert/bert-base-uncased batch=128: py_warning:UserWarning:thermal_slowdown_zone: 83C >= slowdown threshold 83C (sustained window 11)
  - google-bert/bert-base-uncased batch=128: py_warning:UserWarning:thermal_warm_zone: 76C >= slowdown threshold - 8C = 75C (sustained window 1)
  - google-bert/bert-base-uncased batch=128: py_warning:UserWarning:thermal_slowdown_zone: 83C >= slowdown threshold 83C (sustained window 10)
  - google-bert/bert-base-uncased batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-bert/bert-base-uncased batch=1: py_warning:UserWarning:thermal_warm_zone: 82C >= slowdown threshold - 8C = 75C (burn-in window 0)
  - google-bert/bert-base-uncased batch=1: py_warning:UserWarning:thermal_slowdown_zone: 83C >= slowdown threshold 83C (burn-in window 1)
  - google-bert/bert-base-uncased batch=1: input_bytes mismatch: expected 2048 (predictor formula), measured 4096 (actual tensor)
  - google-bert/bert-base-uncased batch=1: py_warning:UserWarning:thermal_slowdown_zone: 83C >= slowdown threshold 83C (sustained window 0)
  - google-bert/bert-base-uncased batch=1: py_warning:UserWarning:thermal_warm_zone: 82C >= slowdown threshold - 8C = 75C (sustained window 2)
  - google-bert/bert-base-uncased batch=1: py_warning:UserWarning:thermal_warm_zone: 80C >= slowdown threshold - 8C = 75C (sustained window 0)
  - google-bert/bert-base-uncased batch=1: py_warning:UserWarning:thermal_warm_zone: 82C >= slowdown threshold - 8C = 75C (sustained window 0)
  - google-bert/bert-base-uncased batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-bert/bert-base-uncased batch=8: py_warning:UserWarning:thermal_warm_zone: 82C >= slowdown threshold - 8C = 75C (burn-in window 0)
  - google-bert/bert-base-uncased batch=8: py_warning:UserWarning:thermal_slowdown_zone: 83C >= slowdown threshold 83C (burn-in window 1)
  - google-bert/bert-base-uncased batch=8: input_bytes mismatch: expected 16384 (predictor formula), measured 32768 (actual tensor)
  - google-bert/bert-base-uncased batch=8: py_warning:UserWarning:thermal_warm_zone: 82C >= slowdown threshold - 8C = 75C (sustained window 0)
  - google-bert/bert-base-uncased batch=8: py_warning:UserWarning:thermal_slowdown_zone: 83C >= slowdown threshold 83C (sustained window 1)
  - google-bert/bert-base-uncased batch=8: py_warning:UserWarning:thermal_warm_zone: 81C >= slowdown threshold - 8C = 75C (sustained window 0)
  - google-bert/bert-base-uncased batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-bert/bert-base-uncased batch=16: py_warning:UserWarning:thermal_warm_zone: 82C >= slowdown threshold - 8C = 75C (burn-in window 0)
  - google-bert/bert-base-uncased batch=16: py_warning:UserWarning:thermal_slowdown_zone: 83C >= slowdown threshold 83C (burn-in window 1)
  - google-bert/bert-base-uncased batch=16: input_bytes mismatch: expected 32768 (predictor formula), measured 65536 (actual tensor)
  - google-bert/bert-base-uncased batch=16: py_warning:UserWarning:thermal_warm_zone: 81C >= slowdown threshold - 8C = 75C (sustained window 0)
  - google-bert/bert-base-uncased batch=16: py_warning:UserWarning:thermal_warm_zone: 82C >= slowdown threshold - 8C = 75C (sustained window 0)
  - google-bert/bert-base-uncased batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-bert/bert-base-uncased batch=32: py_warning:UserWarning:thermal_warm_zone: 82C >= slowdown threshold - 8C = 75C (burn-in window 0)
  - google-bert/bert-base-uncased batch=32: py_warning:UserWarning:thermal_slowdown_zone: 83C >= slowdown threshold 83C (burn-in window 1)
  - google-bert/bert-base-uncased batch=32: input_bytes mismatch: expected 65536 (predictor formula), measured 131072 (actual tensor)
  - google-bert/bert-base-uncased batch=32: py_warning:UserWarning:thermal_warm_zone: 82C >= slowdown threshold - 8C = 75C (sustained window 0)
  - google-bert/bert-base-uncased batch=32: py_warning:UserWarning:thermal_warm_zone: 79C >= slowdown threshold - 8C = 75C (sustained window 0)
  - google-bert/bert-base-uncased batch=64: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-bert/bert-base-uncased batch=64: py_warning:UserWarning:thermal_warm_zone: 82C >= slowdown threshold - 8C = 75C (burn-in window 0)
  - google-bert/bert-base-uncased batch=64: py_warning:UserWarning:thermal_slowdown_zone: 83C >= slowdown threshold 83C (burn-in window 1)
  - google-bert/bert-base-uncased batch=64: input_bytes mismatch: expected 131072 (predictor formula), measured 262144 (actual tensor)
  - google-bert/bert-base-uncased batch=64: py_warning:UserWarning:thermal_warm_zone: 82C >= slowdown threshold - 8C = 75C (sustained window 0)
  - google-bert/bert-base-uncased batch=64: py_warning:UserWarning:thermal_warm_zone: 81C >= slowdown threshold - 8C = 75C (sustained window 0)
  - google-bert/bert-base-uncased batch=128: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-bert/bert-base-uncased batch=128: py_warning:UserWarning:thermal_warm_zone: 82C >= slowdown threshold - 8C = 75C (burn-in window 0)
  - google-bert/bert-base-uncased batch=128: py_warning:UserWarning:thermal_slowdown_zone: 83C >= slowdown threshold 83C (burn-in window 1)
  - google-bert/bert-base-uncased batch=128: input_bytes mismatch: expected 262144 (predictor formula), measured 524288 (actual tensor)
  - google-bert/bert-base-uncased batch=128: py_warning:UserWarning:thermal_warm_zone: 82C >= slowdown threshold - 8C = 75C (sustained window 0)
  - google-bert/bert-base-uncased batch=128: py_warning:UserWarning:thermal_warm_zone: 81C >= slowdown threshold - 8C = 75C (sustained window 0)
  - google-t5/t5-small batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-small batch=1: py_warning:UserWarning:thermal_warm_zone: 81C >= slowdown threshold - 8C = 75C (burn-in window 0)
  - google-t5/t5-small batch=1: py_warning:UserWarning:thermal_slowdown_zone: 83C >= slowdown threshold 83C (burn-in window 3)
  - google-t5/t5-small batch=1: input_bytes mismatch: expected 516 (predictor formula), measured 1032 (actual tensor)
  - google-t5/t5-small batch=1: py_warning:UserWarning:thermal_warm_zone: 75C >= slowdown threshold - 8C = 75C (sustained window 0)
  - google-t5/t5-small batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-small batch=8: py_warning:UserWarning:thermal_warm_zone: 81C >= slowdown threshold - 8C = 75C (burn-in window 0)
  - google-t5/t5-small batch=8: py_warning:UserWarning:thermal_slowdown_zone: 83C >= slowdown threshold 83C (burn-in window 3)
  - google-t5/t5-small batch=8: input_bytes mismatch: expected 4128 (predictor formula), measured 8256 (actual tensor)
  - google-t5/t5-small batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-small batch=16: py_warning:UserWarning:thermal_warm_zone: 81C >= slowdown threshold - 8C = 75C (burn-in window 0)
  - google-t5/t5-small batch=16: py_warning:UserWarning:thermal_slowdown_zone: 83C >= slowdown threshold 83C (burn-in window 3)
  - google-t5/t5-small batch=16: input_bytes mismatch: expected 8256 (predictor formula), measured 16512 (actual tensor)
  - google-t5/t5-small batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-small batch=32: py_warning:UserWarning:thermal_warm_zone: 81C >= slowdown threshold - 8C = 75C (burn-in window 0)
  - google-t5/t5-small batch=32: py_warning:UserWarning:thermal_slowdown_zone: 83C >= slowdown threshold 83C (burn-in window 3)
  - google-t5/t5-small batch=32: input_bytes mismatch: expected 16512 (predictor formula), measured 33024 (actual tensor)
  - google-t5/t5-small batch=32: py_warning:UserWarning:thermal_warm_zone: 75C >= slowdown threshold - 8C = 75C (sustained window 12)
  - google-t5/t5-small batch=64: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-small batch=64: py_warning:UserWarning:thermal_warm_zone: 81C >= slowdown threshold - 8C = 75C (burn-in window 0)
  - google-t5/t5-small batch=64: py_warning:UserWarning:thermal_slowdown_zone: 83C >= slowdown threshold 83C (burn-in window 3)
  - google-t5/t5-small batch=64: input_bytes mismatch: expected 33024 (predictor formula), measured 66048 (actual tensor)
  - google-t5/t5-small batch=64: py_warning:UserWarning:thermal_warm_zone: 75C >= slowdown threshold - 8C = 75C (sustained window 5)
  - google-t5/t5-small batch=64: py_warning:UserWarning:thermal_warm_zone: 77C >= slowdown threshold - 8C = 75C (sustained window 0)
  - google-t5/t5-small batch=128: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-small batch=128: py_warning:UserWarning:thermal_warm_zone: 81C >= slowdown threshold - 8C = 75C (burn-in window 0)
  - google-t5/t5-small batch=128: py_warning:UserWarning:thermal_slowdown_zone: 83C >= slowdown threshold 83C (burn-in window 3)
  - google-t5/t5-small batch=128: input_bytes mismatch: expected 66048 (predictor formula), measured 132096 (actual tensor)
  - google-t5/t5-small batch=128: py_warning:UserWarning:thermal_warm_zone: 75C >= slowdown threshold - 8C = 75C (sustained window 10)
  - google-t5/t5-small batch=128: py_warning:UserWarning:thermal_slowdown_zone: 83C >= slowdown threshold 83C (sustained window 19)
  - google-t5/t5-small batch=128: py_warning:UserWarning:thermal_warm_zone: 75C >= slowdown threshold - 8C = 75C (sustained window 15)
  - google-t5/t5-small batch=128: py_warning:UserWarning:thermal_warm_zone: 76C >= slowdown threshold - 8C = 75C (sustained window 6)
  - google-t5/t5-small batch=128: py_warning:UserWarning:thermal_slowdown_zone: 83C >= slowdown threshold 83C (sustained window 14)
  - microsoft/resnet-18 batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - microsoft/resnet-18 batch=1: py_warning:UserWarning:thermal_warm_zone: 78C >= slowdown threshold - 8C = 75C (sustained window 0)
  - microsoft/resnet-18 batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - microsoft/resnet-18 batch=8: py_warning:UserWarning:thermal_warm_zone: 75C >= slowdown threshold - 8C = 75C (sustained window 0)
  - microsoft/resnet-18 batch=8: py_warning:UserWarning:thermal_warm_zone: 76C >= slowdown threshold - 8C = 75C (sustained window 3)
  - microsoft/resnet-18 batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - microsoft/resnet-18 batch=16: py_warning:UserWarning:thermal_warm_zone: 75C >= slowdown threshold - 8C = 75C (sustained window 19)
  - microsoft/resnet-18 batch=16: py_warning:UserWarning:thermal_slowdown_zone: 83C >= slowdown threshold 83C (sustained window 27)
  - microsoft/resnet-18 batch=16: py_warning:UserWarning:thermal_warm_zone: 75C >= slowdown threshold - 8C = 75C (sustained window 0)
  - microsoft/resnet-18 batch=16: py_warning:UserWarning:thermal_slowdown_zone: 83C >= slowdown threshold 83C (sustained window 6)
  - microsoft/resnet-18 batch=16: py_warning:UserWarning:thermal_warm_zone: 76C >= slowdown threshold - 8C = 75C (sustained window 0)
  - microsoft/resnet-18 batch=16: py_warning:UserWarning:thermal_slowdown_zone: 83C >= slowdown threshold 83C (sustained window 8)
  - microsoft/resnet-18 batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - microsoft/resnet-18 batch=32: py_warning:UserWarning:thermal_warm_zone: 76C >= slowdown threshold - 8C = 75C (sustained window 0)
  - microsoft/resnet-18 batch=32: py_warning:UserWarning:thermal_slowdown_zone: 83C >= slowdown threshold 83C (sustained window 8)
  - microsoft/resnet-18 batch=32: py_warning:UserWarning:thermal_warm_zone: 79C >= slowdown threshold - 8C = 75C (sustained window 0)
  - microsoft/resnet-18 batch=32: py_warning:UserWarning:thermal_slowdown_zone: 83C >= slowdown threshold 83C (sustained window 4)
  - microsoft/resnet-18 batch=32: py_warning:UserWarning:thermal_warm_zone: 77C >= slowdown threshold - 8C = 75C (sustained window 0)
  - microsoft/resnet-18 batch=32: py_warning:UserWarning:thermal_slowdown_zone: 83C >= slowdown threshold 83C (sustained window 6)
  - microsoft/resnet-18 batch=64: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - microsoft/resnet-18 batch=64: py_warning:UserWarning:thermal_warm_zone: 76C >= slowdown threshold - 8C = 75C (sustained window 0)
  - microsoft/resnet-18 batch=64: py_warning:UserWarning:thermal_slowdown_zone: 83C >= slowdown threshold 83C (sustained window 13)
  - microsoft/resnet-18 batch=64: py_warning:UserWarning:thermal_warm_zone: 78C >= slowdown threshold - 8C = 75C (sustained window 0)
  - microsoft/resnet-18 batch=64: py_warning:UserWarning:thermal_slowdown_zone: 84C >= slowdown threshold 83C (sustained window 11)
  - microsoft/resnet-18 batch=128: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - microsoft/resnet-18 batch=128: py_warning:UserWarning:thermal_warm_zone: 76C >= slowdown threshold - 8C = 75C (sustained window 3)
  - microsoft/resnet-18 batch=128: py_warning:UserWarning:thermal_slowdown_zone: 83C >= slowdown threshold 83C (sustained window 11)
  - microsoft/resnet-18 batch=128: py_warning:UserWarning:thermal_warm_zone: 80C >= slowdown threshold - 8C = 75C (sustained window 0)
  - microsoft/resnet-18 batch=128: py_warning:UserWarning:thermal_slowdown_zone: 83C >= slowdown threshold 83C (sustained window 0)
  - microsoft/resnet-18 batch=128: py_warning:UserWarning:thermal_warm_zone: 82C >= slowdown threshold - 8C = 75C (sustained window 5)
  - microsoft/resnet-50 batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - microsoft/resnet-50 batch=1: py_warning:UserWarning:thermal_warm_zone: 78C >= slowdown threshold - 8C = 75C (burn-in window 0)
  - microsoft/resnet-50 batch=1: py_warning:UserWarning:thermal_slowdown_zone: 83C >= slowdown threshold 83C (burn-in window 4)
  - microsoft/resnet-50 batch=1: py_warning:UserWarning:thermal_warm_zone: 75C >= slowdown threshold - 8C = 75C (sustained window 0)
  - microsoft/resnet-50 batch=1: py_warning:UserWarning:thermal_warm_zone: 78C >= slowdown threshold - 8C = 75C (sustained window 0)
  - microsoft/resnet-50 batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - microsoft/resnet-50 batch=8: py_warning:UserWarning:thermal_warm_zone: 78C >= slowdown threshold - 8C = 75C (burn-in window 0)
  - microsoft/resnet-50 batch=8: py_warning:UserWarning:thermal_slowdown_zone: 83C >= slowdown threshold 83C (burn-in window 4)
  - microsoft/resnet-50 batch=8: py_warning:UserWarning:thermal_warm_zone: 75C >= slowdown threshold - 8C = 75C (sustained window 8)
  - microsoft/resnet-50 batch=8: py_warning:UserWarning:thermal_warm_zone: 76C >= slowdown threshold - 8C = 75C (sustained window 0)
  - microsoft/resnet-50 batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - microsoft/resnet-50 batch=16: py_warning:UserWarning:thermal_warm_zone: 78C >= slowdown threshold - 8C = 75C (burn-in window 0)
  - microsoft/resnet-50 batch=16: py_warning:UserWarning:thermal_slowdown_zone: 83C >= slowdown threshold 83C (burn-in window 4)
  - microsoft/resnet-50 batch=16: py_warning:UserWarning:thermal_warm_zone: 75C >= slowdown threshold - 8C = 75C (sustained window 0)
  - microsoft/resnet-50 batch=16: py_warning:UserWarning:thermal_warm_zone: 81C >= slowdown threshold - 8C = 75C (sustained window 0)
  - microsoft/resnet-50 batch=16: py_warning:UserWarning:thermal_warm_zone: 75C >= slowdown threshold - 8C = 75C (sustained window 4)
  - microsoft/resnet-50 batch=16: py_warning:UserWarning:thermal_slowdown_zone: 83C >= slowdown threshold 83C (sustained window 12)
  - microsoft/resnet-50 batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - microsoft/resnet-50 batch=32: py_warning:UserWarning:thermal_warm_zone: 78C >= slowdown threshold - 8C = 75C (burn-in window 0)
  - microsoft/resnet-50 batch=32: py_warning:UserWarning:thermal_slowdown_zone: 83C >= slowdown threshold 83C (burn-in window 4)
  - microsoft/resnet-50 batch=32: py_warning:UserWarning:thermal_warm_zone: 80C >= slowdown threshold - 8C = 75C (sustained window 0)
  - microsoft/resnet-50 batch=32: py_warning:UserWarning:thermal_slowdown_zone: 83C >= slowdown threshold 83C (sustained window 4)
  - microsoft/resnet-50 batch=32: py_warning:UserWarning:thermal_warm_zone: 75C >= slowdown threshold - 8C = 75C (sustained window 17)
  - microsoft/resnet-50 batch=32: py_warning:UserWarning:thermal_slowdown_zone: 83C >= slowdown threshold 83C (sustained window 26)
  - microsoft/resnet-50 batch=32: py_warning:UserWarning:thermal_slowdown_zone: 83C >= slowdown threshold 83C (sustained window 0)
  - microsoft/resnet-50 batch=32: py_warning:UserWarning:thermal_warm_zone: 82C >= slowdown threshold - 8C = 75C (sustained window 4)
  - microsoft/resnet-50 batch=64: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - microsoft/resnet-50 batch=64: py_warning:UserWarning:thermal_warm_zone: 78C >= slowdown threshold - 8C = 75C (burn-in window 0)
  - microsoft/resnet-50 batch=64: py_warning:UserWarning:thermal_slowdown_zone: 83C >= slowdown threshold 83C (burn-in window 4)
  - microsoft/resnet-50 batch=64: py_warning:UserWarning:thermal_warm_zone: 81C >= slowdown threshold - 8C = 75C (sustained window 0)
  - microsoft/resnet-50 batch=64: py_warning:UserWarning:thermal_warm_zone: 80C >= slowdown threshold - 8C = 75C (sustained window 0)
  - microsoft/resnet-50 batch=64: py_warning:UserWarning:thermal_slowdown_zone: 83C >= slowdown threshold 83C (sustained window 0)
  - microsoft/resnet-50 batch=64: py_warning:UserWarning:thermal_warm_zone: 82C >= slowdown threshold - 8C = 75C (sustained window 3)
  - microsoft/resnet-50 batch=128: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - microsoft/resnet-50 batch=128: py_warning:UserWarning:thermal_warm_zone: 78C >= slowdown threshold - 8C = 75C (burn-in window 0)
  - microsoft/resnet-50 batch=128: py_warning:UserWarning:thermal_slowdown_zone: 83C >= slowdown threshold 83C (burn-in window 4)
  - microsoft/resnet-50 batch=128: py_warning:UserWarning:thermal_warm_zone: 81C >= slowdown threshold - 8C = 75C (sustained window 0)
  - microsoft/resnet-50 batch=128: py_warning:UserWarning:thermal_warm_zone: 80C >= slowdown threshold - 8C = 75C (sustained window 0)
  - microsoft/resnet-50 batch=128: py_warning:UserWarning:thermal_slowdown_zone: 83C >= slowdown threshold 83C (sustained window 3)
- OOM이 난 배치: 없음
- 예측 실패한 배치: 없음
