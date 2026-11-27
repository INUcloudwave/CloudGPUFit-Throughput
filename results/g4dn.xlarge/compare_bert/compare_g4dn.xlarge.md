# 예측 처리량 vs 실측 처리량 — 예측 타깃 g4dn.xlarge (Tesla T4) / 실측 g4dn.xlarge (Tesla T4)

> 처리량 정의: 초당 처리 건수(rps) = batch ÷ 1회 forward 벽시계 시간 (H2D·D2H 포함).  
> 한 건 = 입력 1개 (이미지 1장 / 128토큰 문장 1개 / 오디오 2초). 토큰/초가 아니며, 디코딩(generate)은 포함하지 않는다.  
> 오차율 = |예측 − 실측| ÷ 실측. 실측 = 평형 지속 처리량 C (thermal_mode=warm, 평형 판정 통과).  
> 오차율은 예측기 출력과 실제 인스턴스 실측의 차이이며, 예측기 내부 ML 모델의 학습 오차가 아니다.

측정: 2026-11-09T14:30:13.006551+00:00, torch 2.6.0+cu124, driver 595.112.07
실측 행 24개 (ok 24 / oom 0 / error 0 / dry_run 0), 예측 성공 24개
중복으로 버린 실측 행: 0

## 1. 처리량 ★
| model | batch | n | 예측 P | A 중앙값 | C 중앙값 | C 평균 ± 표준편차 | C CV | P/C | 오차율(%) | 평형 판정 |
|---|---|---|---|---|---|---|---|---|---|---|
| google-bert/bert-base-uncased [seq_len=64] | 1 | 3 | 163.87 | 145.18 | 145.68 | 145.66 ± 0.32 | 0.2% | 1.125 | 12.5 | 통과 (3/3, 연장 3) |
| google-bert/bert-base-uncased [seq_len=64] | 8 | 3 | 970.48 | 1161.76 | 1181.20 | 1180.77 ± 0.78 | 0.1% | 0.822 | 17.8 | 통과 (3/3) |
| google-bert/bert-base-uncased [seq_len=64] | 16 | 3 | 1323.11 | 1550.46 | 1561.98 | 1562.19 ± 0.85 | 0.1% | 0.847 | 15.3 | 통과 (3/3, 연장 1) |
| google-bert/bert-base-uncased [seq_len=64] | 32 | 3 | 1463.93 | 1585.38 | 1591.01 | 1590.99 ± 0.58 | 0.0% | 0.920 | 8.0 | 통과 (3/3) |
| google-bert/bert-base-uncased [seq_len=64] | 64 | 3 | 1546.56 | 1634.78 | 1637.10 | 1635.26 ± 3.36 | 0.2% | 0.945 | 5.5 | 통과 (3/3, 연장 1) |
| google-bert/bert-base-uncased [seq_len=64] | 128 | 3 | 1629.40 | 1636.06 | 1640.80 | 1639.71 ± 2.53 | 0.2% | 0.993 | 0.7 | 통과 (3/3) |
| google-bert/bert-base-uncased [seq_len=128] | 1 | 3 | 155.07 | 146.52 | 147.86 | 147.78 ± 0.90 | 0.6% | 1.049 | 4.9 | 통과 (3/3) |
| google-bert/bert-base-uncased [seq_len=128] | 8 | 3 | 657.59 | 781.23 | 761.18 | 760.99 ± 0.56 | 0.1% | 0.864 | 13.6 | 통과 (3/3, 연장 1) |
| google-bert/bert-base-uncased [seq_len=128] | 16 | 3 | 723.93 | 795.29 | 793.74 | 793.82 ± 0.75 | 0.1% | 0.912 | 8.8 | 통과 (3/3) |
| google-bert/bert-base-uncased [seq_len=128] | 32 | 3 | 766.08 | 794.29 | 795.65 | 795.61 ± 0.45 | 0.1% | 0.963 | 3.7 | 통과 (3/3) |
| google-bert/bert-base-uncased [seq_len=128] | 64 | 3 | 786.57 | 800.37 | 800.86 | 800.55 ± 2.32 | 0.3% | 0.982 | 1.8 | 통과 (3/3, 연장 1) |
| google-bert/bert-base-uncased [seq_len=128] | 128 | 3 | 815.38 | 847.87 | 848.45 | 847.70 ± 1.55 | 0.2% | 0.961 | 3.9 | 통과 (3/3) |
| google-bert/bert-base-uncased [seq_len=256] | 1 | 3 | 140.72 | 144.96 | 146.77 | 146.83 ± 0.14 | 0.1% | 0.959 | 4.1 | 통과 (3/3, 연장 1) |
| google-bert/bert-base-uncased [seq_len=256] | 8 | 3 | 350.55 | 379.48 | 379.08 | 379.18 ± 0.57 | 0.1% | 0.925 | 7.5 | 통과 (3/3) |
| google-bert/bert-base-uncased [seq_len=256] | 16 | 3 | 368.20 | 395.22 | 393.49 | 393.04 ± 0.83 | 0.2% | 0.936 | 6.4 | 통과 (3/3, 연장 3) |
| google-bert/bert-base-uncased [seq_len=256] | 32 | 3 | 377.14 | 391.76 | 390.04 | 390.40 ± 1.16 | 0.3% | 0.967 | 3.3 | 통과 (3/3) |
| google-bert/bert-base-uncased [seq_len=256] | 64 | 3 | 374.08 | 405.38 | 405.41 | 405.84 ± 1.03 | 0.3% | 0.923 | 7.7 | 통과 (3/3) |
| google-bert/bert-base-uncased [seq_len=256] | 128 | 3 | 377.73 | 402.55 | 403.16 | 403.39 ± 0.66 | 0.2% | 0.937 | 6.3 | 통과 (3/3) |
| google-bert/bert-base-uncased [seq_len=512] | 1 | 3 | 108.80 | 143.91 | 146.50 | 146.43 ± 0.36 | 0.2% | 0.743 | 25.7 | 통과 (3/3) |
| google-bert/bert-base-uncased [seq_len=512] | 8 | 3 | 171.81 | 181.69 | 182.26 | 182.28 ± 0.11 | 0.1% | 0.943 | 5.7 | 통과 (3/3, 연장 1) |
| google-bert/bert-base-uncased [seq_len=512] | 16 | 3 | 171.46 | 182.55 | 182.34 | 182.37 ± 0.15 | 0.1% | 0.940 | 6.0 | 통과 (3/3) |
| google-bert/bert-base-uncased [seq_len=512] | 32 | 3 | 172.08 | 189.75 | 189.67 | 189.70 ± 0.16 | 0.1% | 0.907 | 9.3 | 통과 (3/3) |
| google-bert/bert-base-uncased [seq_len=512] | 64 | 3 | 172.88 | 188.03 | 188.15 | 188.24 ± 0.33 | 0.2% | 0.919 | 8.1 | 통과 (3/3) |
| google-bert/bert-base-uncased [seq_len=512] | 128 | 3 | 174.39 | 183.15 | 183.39 | 183.38 ± 0.24 | 0.1% | 0.951 | 4.9 | 통과 (3/3) |

요약 [google-bert/bert-base-uncased [seq_len=128]]: 오차율(|P−C|/C) 평균 ± 표준편차 6.1% ± 4.3% (n=6 조건)
      예측 vs A → MAPE +6.6% / MPE -4.7% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 -4.5% 낮다
요약 [google-bert/bert-base-uncased [seq_len=256]]: 오차율(|P−C|/C) 평균 ± 표준편차 5.9% ± 1.8% (n=6 조건)
      예측 vs A → MAPE +5.8% / MPE -5.8% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 -5.9% 낮다
요약 [google-bert/bert-base-uncased [seq_len=512]]: 오차율(|P−C|/C) 평균 ± 표준편차 10.0% ± 7.9% (n=6 조건)
      예측 vs A → MAPE +9.7% / MPE -9.7% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 -10.0% 낮다
요약 [google-bert/bert-base-uncased [seq_len=64]]: 오차율(|P−C|/C) 평균 ± 표준편차 10.0% ± 6.4% (n=6 조건)
      예측 vs A → MAPE +9.6% / MPE -5.3% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 -5.8% 낮다
요약 [전체]: 오차율(|P−C|/C) 평균 ± 표준편차 8.0% ± 5.6% (n=24 조건)
      예측 vs A → MAPE +7.9% / MPE -6.4% (n=24/24)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 -6.5% 낮다

→ "예측 vs A" 가 유도식의 정확도.
→ "예측 vs C" 가 제품 사용자가 실제로 겪는 괴리.

## 2. 지연시간 (처리량 오차의 원인 진단)
| model | batch | pred_median | meas_median | err% | pred_p90 | meas_p90 | err% |
|---|---|---|---|---|---|---|---|
| google-bert/bert-base-uncased [seq_len=64] | 1 | 6.10 | 6.89 | -11.4% | 9.11 | 6.94 | +31.3% |
| google-bert/bert-base-uncased [seq_len=64] | 8 | 8.24 | 6.89 | +19.7% | 12.15 | 6.94 | +75.0% |
| google-bert/bert-base-uncased [seq_len=64] | 16 | 12.09 | 10.32 | +17.2% | 17.75 | 10.83 | +63.9% |
| google-bert/bert-base-uncased [seq_len=64] | 32 | 21.86 | 20.18 | +8.3% | 32.08 | 20.30 | +58.0% |
| google-bert/bert-base-uncased [seq_len=64] | 64 | 41.38 | 39.15 | +5.7% | 60.73 | 39.61 | +53.3% |
| google-bert/bert-base-uncased [seq_len=64] | 128 | 78.56 | 78.24 | +0.4% | 115.28 | 79.54 | +44.9% |
| google-bert/bert-base-uncased [seq_len=128] | 1 | 6.45 | 6.82 | -5.5% | 9.46 | 6.87 | +37.7% |
| google-bert/bert-base-uncased [seq_len=128] | 8 | 12.17 | 10.24 | +18.8% | 17.85 | 10.94 | +63.1% |
| google-bert/bert-base-uncased [seq_len=128] | 16 | 22.10 | 20.12 | +9.9% | 32.43 | 20.37 | +59.2% |
| google-bert/bert-base-uncased [seq_len=128] | 32 | 41.77 | 40.29 | +3.7% | 61.30 | 41.00 | +49.5% |
| google-bert/bert-base-uncased [seq_len=128] | 64 | 81.37 | 79.96 | +1.8% | 119.41 | 81.04 | +47.3% |
| google-bert/bert-base-uncased [seq_len=128] | 128 | 156.98 | 150.97 | +4.0% | 230.37 | 153.43 | +50.1% |
| google-bert/bert-base-uncased [seq_len=256] | 1 | 7.11 | 6.90 | +3.0% | 10.43 | 6.98 | +49.4% |
| google-bert/bert-base-uncased [seq_len=256] | 8 | 22.82 | 21.08 | +8.3% | 33.49 | 21.61 | +55.0% |
| google-bert/bert-base-uncased [seq_len=256] | 16 | 43.45 | 40.48 | +7.3% | 63.77 | 41.26 | +54.5% |
| google-bert/bert-base-uncased [seq_len=256] | 32 | 84.85 | 81.68 | +3.9% | 124.52 | 83.25 | +49.6% |
| google-bert/bert-base-uncased [seq_len=256] | 64 | 171.09 | 157.88 | +8.4% | 251.07 | 159.39 | +57.5% |
| google-bert/bert-base-uncased [seq_len=256] | 128 | 338.87 | 317.97 | +6.6% | 497.29 | 320.14 | +55.3% |
| google-bert/bert-base-uncased [seq_len=512] | 1 | 9.19 | 6.95 | +32.3% | 13.49 | 7.00 | +92.8% |
| google-bert/bert-base-uncased [seq_len=512] | 8 | 46.56 | 44.03 | +5.8% | 68.33 | 44.88 | +52.3% |
| google-bert/bert-base-uncased [seq_len=512] | 16 | 93.31 | 87.65 | +6.5% | 136.94 | 89.52 | +53.0% |
| google-bert/bert-base-uncased [seq_len=512] | 32 | 185.96 | 168.65 | +10.3% | 272.90 | 170.45 | +60.1% |
| google-bert/bert-base-uncased [seq_len=512] | 64 | 370.20 | 340.37 | +8.8% | 543.27 | 342.09 | +58.8% |
| google-bert/bert-base-uncased [seq_len=512] | 128 | 734.00 | 698.89 | +5.0% | 1077.16 | 701.95 | +53.5% |

## 3. 구간별 비율 (predicted / measured)
| model | batch | h2d | compute | d2h | host_gap (실측) | sync_ms (예측) | 비율 | 비고 |
|---|---|---|---|---|---|---|---|---|
| google-bert/bert-base-uncased [seq_len=64] | 1 | 0.079 | 0.897 | 0.341 | 0.03 | 0.01 | 0.208 | host_schedule_scale=1.000(vision_conv2d) |
| google-bert/bert-base-uncased [seq_len=64] | 8 | 0.082 | 1.215 | 0.804 | 0.02 | 0.01 | 0.300 | host_schedule_scale=1.000(vision_conv2d) |
| google-bert/bert-base-uncased [seq_len=64] | 16 | 0.072 | 1.184 | 0.981 | 0.02 | 0.01 | 0.223 | host_schedule_scale=1.000(vision_conv2d) |
| google-bert/bert-base-uncased [seq_len=64] | 32 | 0.072 | 1.090 | 0.992 | 0.03 | 0.01 | 0.198 | host_schedule_scale=1.000(vision_conv2d) |
| google-bert/bert-base-uncased [seq_len=64] | 64 | 0.087 | 1.062 | 0.997 | 0.03 | 0.01 | 0.164 | host_schedule_scale=1.000(vision_conv2d) |
| google-bert/bert-base-uncased [seq_len=64] | 128 | 0.097 | 1.006 | 0.999 | 0.04 | 0.01 | 0.129 | host_schedule_scale=1.000(vision_conv2d) |
| google-bert/bert-base-uncased [seq_len=128] | 1 | 0.079 | 0.955 | 0.536 | 0.02 | 0.01 | 0.301 | host_schedule_scale=1.000(vision_conv2d) |
| google-bert/bert-base-uncased [seq_len=128] | 8 | 0.074 | 1.200 | 0.983 | 0.02 | 0.01 | 0.236 | host_schedule_scale=1.000(vision_conv2d) |
| google-bert/bert-base-uncased [seq_len=128] | 16 | 0.073 | 1.106 | 0.991 | 0.03 | 0.01 | 0.197 | host_schedule_scale=1.000(vision_conv2d) |
| google-bert/bert-base-uncased [seq_len=128] | 32 | 0.088 | 1.040 | 0.997 | 0.03 | 0.01 | 0.171 | host_schedule_scale=1.000(vision_conv2d) |
| google-bert/bert-base-uncased [seq_len=128] | 64 | 0.105 | 1.020 | 0.998 | 0.04 | 0.01 | 0.140 | host_schedule_scale=1.000(vision_conv2d) |
| google-bert/bert-base-uncased [seq_len=128] | 128 | 0.139 | 1.042 | 1.000 | 0.05 | 0.01 | 0.102 | host_schedule_scale=1.000(vision_conv2d) |
| google-bert/bert-base-uncased [seq_len=256] | 1 | 0.079 | 1.042 | 0.687 | 0.02 | 0.01 | 0.308 | host_schedule_scale=1.000(vision_conv2d) |
| google-bert/bert-base-uncased [seq_len=256] | 8 | 0.065 | 1.089 | 0.991 | 0.03 | 0.01 | 0.180 | host_schedule_scale=1.000(vision_conv2d) |
| google-bert/bert-base-uncased [seq_len=256] | 16 | 0.082 | 1.078 | 0.996 | 0.03 | 0.01 | 0.166 | host_schedule_scale=1.000(vision_conv2d) |
| google-bert/bert-base-uncased [seq_len=256] | 32 | 0.105 | 1.041 | 0.998 | 0.04 | 0.01 | 0.141 | host_schedule_scale=1.000(vision_conv2d) |
| google-bert/bert-base-uncased [seq_len=256] | 64 | 0.135 | 1.087 | 1.000 | 0.05 | 0.01 | 0.101 | host_schedule_scale=1.000(vision_conv2d) |
| google-bert/bert-base-uncased [seq_len=256] | 128 | 0.196 | 1.068 | 1.000 | 0.06 | 0.01 | 0.087 | host_schedule_scale=1.000(vision_conv2d) |
| google-bert/bert-base-uncased [seq_len=512] | 1 | 0.081 | 1.344 | 0.808 | 0.02 | 0.01 | 0.301 | host_schedule_scale=1.000(vision_conv2d) |
| google-bert/bert-base-uncased [seq_len=512] | 8 | 0.080 | 1.061 | 0.997 | 0.03 | 0.01 | 0.160 | host_schedule_scale=1.000(vision_conv2d) |
| google-bert/bert-base-uncased [seq_len=512] | 16 | 0.089 | 1.067 | 0.999 | 0.04 | 0.01 | 0.124 | host_schedule_scale=1.000(vision_conv2d) |
| google-bert/bert-base-uncased [seq_len=512] | 32 | 0.137 | 1.106 | 1.000 | 0.05 | 0.01 | 0.104 | host_schedule_scale=1.000(vision_conv2d) |
| google-bert/bert-base-uncased [seq_len=512] | 64 | 0.193 | 1.090 | 1.000 | 0.07 | 0.01 | 0.083 | host_schedule_scale=1.000(vision_conv2d) |
| google-bert/bert-base-uncased [seq_len=512] | 128 | 0.257 | 1.052 | 1.001 | 0.08 | 0.01 | 0.068 | host_schedule_scale=1.000(vision_conv2d) |

→ compute 열이 1.0에서 크게 벗어나면 host_schedule_scale 을 의심한다.
→ h2d/d2h 열이 벗어나면 bytes 정의 또는 대역폭 상수를 의심한다.
→ host_gap/sync_ms는 09부터 근사 대조가 가능하다 (04 트랩 D 갱신) — **MAPE에는 넣지 않는다**: host_gap엔 sync 반환 말고도 Python 루프 비용이 섞여 있어 정의가 정확히 같지 않다.

## 4. 정의 간 격차 (예측기에 대응값 없음)
| model | batch | A(단일) | B(버스트) | B_cold | C(지속) | pipelining_gain | throttle_ratio | throttle_ratio_cold | 예측기 오차 P/A−1 | 지속 하락 C/A |
|---|---|---|---|---|---|---|---|---|---|---|
| google-bert/bert-base-uncased [seq_len=64] | 1 | 145.18 | 146.64 | — | 145.68 | 1.010 | 0.993 | — | +12.9% | 1.003 |
| google-bert/bert-base-uncased [seq_len=64] | 8 | 1161.76 | 1185.09 | — | 1181.20 | 1.020 | 0.997 | — | -16.5% | 1.017 |
| google-bert/bert-base-uncased [seq_len=64] | 16 | 1550.46 | 1569.31 | — | 1561.98 | 1.012 | 0.995 | — | -14.7% | 1.007 |
| google-bert/bert-base-uncased [seq_len=64] | 32 | 1585.38 | 1586.32 | — | 1591.01 | 1.001 | 1.003 | — | -7.7% | 1.004 |
| google-bert/bert-base-uncased [seq_len=64] | 64 | 1634.78 | 1637.19 | — | 1637.10 | 1.001 | 1.000 | — | -5.4% | 1.001 |
| google-bert/bert-base-uncased [seq_len=64] | 128 | 1636.06 | 1637.64 | — | 1640.80 | 1.001 | 1.002 | — | -0.4% | 1.003 |
| google-bert/bert-base-uncased [seq_len=128] | 1 | 146.52 | 147.84 | — | 147.86 | 1.009 | 1.000 | — | +5.8% | 1.009 |
| google-bert/bert-base-uncased [seq_len=128] | 8 | 781.23 | 771.36 | — | 761.18 | 0.987 | 0.987 | — | -15.8% | 0.974 |
| google-bert/bert-base-uncased [seq_len=128] | 16 | 795.29 | 793.44 | — | 793.74 | 0.998 | 1.000 | — | -9.0% | 0.998 |
| google-bert/bert-base-uncased [seq_len=128] | 32 | 794.29 | 796.57 | — | 795.65 | 1.003 | 0.999 | — | -3.6% | 1.002 |
| google-bert/bert-base-uncased [seq_len=128] | 64 | 800.37 | 801.40 | — | 800.86 | 1.001 | 0.999 | — | -1.7% | 1.001 |
| google-bert/bert-base-uncased [seq_len=128] | 128 | 847.87 | 845.20 | — | 848.45 | 0.997 | 1.004 | — | -3.8% | 1.001 |
| google-bert/bert-base-uncased [seq_len=256] | 1 | 144.96 | 146.93 | — | 146.77 | 1.014 | 0.999 | — | -2.9% | 1.013 |
| google-bert/bert-base-uncased [seq_len=256] | 8 | 379.48 | 380.13 | — | 379.08 | 1.002 | 0.997 | — | -7.6% | 0.999 |
| google-bert/bert-base-uncased [seq_len=256] | 16 | 395.22 | 394.46 | — | 393.49 | 0.998 | 0.998 | — | -6.8% | 0.996 |
| google-bert/bert-base-uncased [seq_len=256] | 32 | 391.76 | 390.72 | — | 390.04 | 0.997 | 0.998 | — | -3.7% | 0.996 |
| google-bert/bert-base-uncased [seq_len=256] | 64 | 405.38 | 405.37 | — | 405.41 | 1.000 | 1.000 | — | -7.7% | 1.000 |
| google-bert/bert-base-uncased [seq_len=256] | 128 | 402.55 | 402.49 | — | 403.16 | 1.000 | 1.002 | — | -6.2% | 1.002 |
| google-bert/bert-base-uncased [seq_len=512] | 1 | 143.91 | 146.04 | — | 146.50 | 1.015 | 1.003 | — | -24.4% | 1.018 |
| google-bert/bert-base-uncased [seq_len=512] | 8 | 181.69 | 182.09 | — | 182.26 | 1.002 | 1.001 | — | -5.4% | 1.003 |
| google-bert/bert-base-uncased [seq_len=512] | 16 | 182.55 | 182.11 | — | 182.34 | 0.998 | 1.001 | — | -6.1% | 0.999 |
| google-bert/bert-base-uncased [seq_len=512] | 32 | 189.75 | 189.56 | — | 189.67 | 0.999 | 1.001 | — | -9.3% | 1.000 |
| google-bert/bert-base-uncased [seq_len=512] | 64 | 188.03 | 188.01 | — | 188.15 | 1.000 | 1.001 | — | -8.1% | 1.001 |
| google-bert/bert-base-uncased [seq_len=512] | 128 | 183.15 | 183.27 | — | 183.39 | 1.001 | 1.001 | — | -4.8% | 1.001 |

→ A→B 가 파이프라이닝 이득, B→C 가 스로틀링.
→ 제품의 처리량을 현실화하려면 이 두 계수가 필요하다.

## 5. 관찰 (해석 아님)
- bytes 불일치가 있었던 조건: ['google-bert/bert-base-uncased b1', 'google-bert/bert-base-uncased b8', 'google-bert/bert-base-uncased b16', 'google-bert/bert-base-uncased b32', 'google-bert/bert-base-uncased b64', 'google-bert/bert-base-uncased b128', 'google-bert/bert-base-uncased b1', 'google-bert/bert-base-uncased b8', 'google-bert/bert-base-uncased b16', 'google-bert/bert-base-uncased b32', 'google-bert/bert-base-uncased b64', 'google-bert/bert-base-uncased b128', 'google-bert/bert-base-uncased b1', 'google-bert/bert-base-uncased b8', 'google-bert/bert-base-uncased b16', 'google-bert/bert-base-uncased b32', 'google-bert/bert-base-uncased b64', 'google-bert/bert-base-uncased b128', 'google-bert/bert-base-uncased b1', 'google-bert/bert-base-uncased b8', 'google-bert/bert-base-uncased b16', 'google-bert/bert-base-uncased b32', 'google-bert/bert-base-uncased b64', 'google-bert/bert-base-uncased b128']
- 예측기 warnings 원문:
  - 없음
- 실측 warnings 원문:
  - google-bert/bert-base-uncased batch=1: input_bytes mismatch: expected 256 (predictor formula), measured 512 (actual tensor)
  - google-bert/bert-base-uncased batch=8: input_bytes mismatch: expected 2048 (predictor formula), measured 4096 (actual tensor)
  - google-bert/bert-base-uncased batch=16: input_bytes mismatch: expected 4096 (predictor formula), measured 8192 (actual tensor)
  - google-bert/bert-base-uncased batch=32: input_bytes mismatch: expected 8192 (predictor formula), measured 16384 (actual tensor)
  - google-bert/bert-base-uncased batch=64: input_bytes mismatch: expected 16384 (predictor formula), measured 32768 (actual tensor)
  - google-bert/bert-base-uncased batch=128: input_bytes mismatch: expected 32768 (predictor formula), measured 65536 (actual tensor)
  - google-bert/bert-base-uncased batch=1: input_bytes mismatch: expected 512 (predictor formula), measured 1024 (actual tensor)
  - google-bert/bert-base-uncased batch=8: input_bytes mismatch: expected 4096 (predictor formula), measured 8192 (actual tensor)
  - google-bert/bert-base-uncased batch=16: input_bytes mismatch: expected 8192 (predictor formula), measured 16384 (actual tensor)
  - google-bert/bert-base-uncased batch=32: input_bytes mismatch: expected 16384 (predictor formula), measured 32768 (actual tensor)
  - google-bert/bert-base-uncased batch=64: input_bytes mismatch: expected 32768 (predictor formula), measured 65536 (actual tensor)
  - google-bert/bert-base-uncased batch=128: input_bytes mismatch: expected 65536 (predictor formula), measured 131072 (actual tensor)
  - google-bert/bert-base-uncased batch=1: input_bytes mismatch: expected 1024 (predictor formula), measured 2048 (actual tensor)
  - google-bert/bert-base-uncased batch=8: input_bytes mismatch: expected 8192 (predictor formula), measured 16384 (actual tensor)
  - google-bert/bert-base-uncased batch=16: input_bytes mismatch: expected 16384 (predictor formula), measured 32768 (actual tensor)
  - google-bert/bert-base-uncased batch=32: input_bytes mismatch: expected 32768 (predictor formula), measured 65536 (actual tensor)
  - google-bert/bert-base-uncased batch=64: input_bytes mismatch: expected 65536 (predictor formula), measured 131072 (actual tensor)
  - google-bert/bert-base-uncased batch=128: input_bytes mismatch: expected 131072 (predictor formula), measured 262144 (actual tensor)
  - google-bert/bert-base-uncased batch=1: input_bytes mismatch: expected 2048 (predictor formula), measured 4096 (actual tensor)
  - google-bert/bert-base-uncased batch=8: input_bytes mismatch: expected 16384 (predictor formula), measured 32768 (actual tensor)
  - google-bert/bert-base-uncased batch=16: input_bytes mismatch: expected 32768 (predictor formula), measured 65536 (actual tensor)
  - google-bert/bert-base-uncased batch=32: input_bytes mismatch: expected 65536 (predictor formula), measured 131072 (actual tensor)
  - google-bert/bert-base-uncased batch=64: input_bytes mismatch: expected 131072 (predictor formula), measured 262144 (actual tensor)
  - google-bert/bert-base-uncased batch=128: input_bytes mismatch: expected 262144 (predictor formula), measured 524288 (actual tensor)
- OOM이 난 배치: 없음
- 예측 실패한 배치: 없음
