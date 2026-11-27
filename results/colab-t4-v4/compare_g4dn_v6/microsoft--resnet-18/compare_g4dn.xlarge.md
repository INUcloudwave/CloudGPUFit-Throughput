# 예측 처리량 vs 실측 처리량 — 예측 타깃 g4dn.xlarge (Tesla T4) / 실측 colab-t4 (Tesla T4)

> 처리량 정의: 초당 처리 건수(rps) = batch ÷ 1회 forward 벽시계 시간 (H2D·D2H 포함).  
> 한 건 = 입력 1개 (이미지 1장 / 128토큰 문장 1개 / 오디오 2초). 토큰/초가 아니며, 디코딩(generate)은 포함하지 않는다.  
> 오차율 = |예측 − 실측| ÷ 실측. 실측 = 평형 지속 처리량 C (thermal_mode=warm, 평형 판정 통과).  
> 오차율은 예측기 출력과 실제 인스턴스 실측의 차이이며, 예측기 내부 ML 모델의 학습 오차가 아니다.

측정: 2026-10-06T04:19:16.544841+00:00, torch 2.11.0+cu130, driver 580.82.07
실측 행 6개 (ok 6 / oom 0 / error 0 / dry_run 0), 예측 성공 6개
중복으로 버린 실측 행: 0

> ⚠️ **실측 환경(['colab-t4'])이 예측 타깃('g4dn.xlarge')과 다릅니다 — 호스트가 달라 h2d/d2h·디스패치 값이 어긋나는 게 정상입니다 (트랩 G).**

## 1. 처리량 ★
| model | batch | n | 예측 P | A 중앙값 | C 중앙값 | C 평균 ± 표준편차 | C CV | P/C | 오차율(%) | 평형 판정 |
|---|---|---|---|---|---|---|---|---|---|---|
| microsoft/resnet-18 | 1 | 2 | 475.43 | 299.18 | 289.64 | 289.64 ± 6.06 | 2.1% | 1.641 | 64.1 | - |
| microsoft/resnet-18 | 8 | 2 | 1824.74 | 1775.48 | 1760.23 | 1760.23 ± 10.13 | 0.6% | 1.037 | 3.7 | - |
| microsoft/resnet-18 | 16 | 2 | 2193.75 | 1814.43 | 1804.32 | 1804.32 ± 23.14 | 1.3% | 1.216 | 21.6 | - |
| microsoft/resnet-18 | 32 | 2 | 2451.15 | 2038.93 | 2050.35 | 2050.35 ± 24.38 | 1.2% | 1.195 | 19.5 | - |
| microsoft/resnet-18 | 64 | 2 | 2635.22 | 2175.86 | 2181.70 | 2181.70 ± 24.38 | 1.1% | 1.208 | 20.8 | - |
| microsoft/resnet-18 | 128 | 2 | 2693.68 | 2161.68 | 2160.22 | 2160.22 ± 33.18 | 1.5% | 1.247 | 24.7 | - |

요약 [microsoft/resnet-18]: 오차율(|P−C|/C) 평균 ± 표준편차 25.7% ± 20.2% (n=6 조건)
      예측 vs A → MAPE +24.8% / MPE +24.8% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 +25.7% 높다
요약 [전체]: 오차율(|P−C|/C) 평균 ± 표준편차 25.7% ± 20.2% (n=6 조건)
      예측 vs A → MAPE +24.8% / MPE +24.8% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 +25.7% 높다

→ "예측 vs A" 가 유도식의 정확도.
→ "예측 vs C" 가 제품 사용자가 실제로 겪는 괴리.

## 2. 지연시간 (처리량 오차의 원인 진단)
| model | batch | pred_median | meas_median | err% | pred_p90 | meas_p90 | err% |
|---|---|---|---|---|---|---|---|
| microsoft/resnet-18 | 1 | 2.10 | 3.34 | -37.1% | 3.52 | 4.03 | -12.7% |
| microsoft/resnet-18 | 8 | 4.38 | 4.52 | -2.9% | 7.16 | 4.59 | +56.2% |
| microsoft/resnet-18 | 16 | 7.29 | 8.83 | -17.4% | 12.57 | 8.96 | +40.3% |
| microsoft/resnet-18 | 32 | 13.06 | 15.70 | -16.9% | 22.26 | 15.82 | +40.7% |
| microsoft/resnet-18 | 64 | 24.29 | 29.43 | -17.5% | 43.17 | 29.91 | +44.3% |
| microsoft/resnet-18 | 128 | 47.52 | 59.26 | -19.8% | 83.40 | 59.96 | +39.1% |

## 3. 구간별 비율 (predicted / measured)
| model | batch | h2d | compute | d2h | host_gap (실측) | sync_ms (예측) | 비율 | 비고 |
|---|---|---|---|---|---|---|---|---|
| microsoft/resnet-18 | 1 | 1.059 | 0.639 | 0.058 | 0.03 | 0.01 | 0.195 | host_schedule_scale=1.000(vision_conv2d) |
| microsoft/resnet-18 | 8 | 1.572 | 0.941 | 0.692 | 0.02 | 0.01 | 0.220 | host_schedule_scale=1.000(vision_conv2d) |
| microsoft/resnet-18 | 16 | 1.708 | 0.783 | 0.918 | 0.05 | 0.01 | 0.112 | host_schedule_scale=1.000(vision_conv2d) |
| microsoft/resnet-18 | 32 | 1.856 | 0.777 | 0.989 | 0.06 | 0.01 | 0.095 | host_schedule_scale=1.000(vision_conv2d) |
| microsoft/resnet-18 | 64 | 1.909 | 0.763 | 1.201 | 0.05 | 0.01 | 0.112 | host_schedule_scale=1.000(vision_conv2d) |
| microsoft/resnet-18 | 128 | 1.917 | 0.738 | 1.466 | 0.05 | 0.01 | 0.101 | host_schedule_scale=1.000(vision_conv2d) |

→ compute 열이 1.0에서 크게 벗어나면 host_schedule_scale 을 의심한다.
→ h2d/d2h 열이 벗어나면 bytes 정의 또는 대역폭 상수를 의심한다.
→ host_gap/sync_ms는 09부터 근사 대조가 가능하다 (04 트랩 D 갱신) — **MAPE에는 넣지 않는다**: host_gap엔 sync 반환 말고도 Python 루프 비용이 섞여 있어 정의가 정확히 같지 않다.

## 4. 정의 간 격차 (예측기에 대응값 없음)
| model | batch | A(단일) | B(버스트) | B_cold | C(지속) | pipelining_gain | throttle_ratio | throttle_ratio_cold | 예측기 오차 P/A−1 | 지속 하락 C/A |
|---|---|---|---|---|---|---|---|---|---|---|
| microsoft/resnet-18 | 1 | 299.18 | 286.05 | 281.76 | 289.64 | 0.956 | 1.013 | 1.028 | +58.9% | 0.968 |
| microsoft/resnet-18 | 8 | 1775.48 | 1729.77 | 1764.02 | 1760.23 | 0.974 | 1.018 | 0.998 | +2.8% | 0.991 |
| microsoft/resnet-18 | 16 | 1814.43 | 1787.06 | 1831.79 | 1804.32 | 0.985 | 1.010 | 0.985 | +20.9% | 0.994 |
| microsoft/resnet-18 | 32 | 2038.93 | 2012.81 | 2073.68 | 2050.35 | 0.987 | 1.019 | 0.989 | +20.2% | 1.006 |
| microsoft/resnet-18 | 64 | 2175.86 | 2152.74 | 2211.76 | 2181.70 | 0.989 | 1.013 | 0.986 | +21.1% | 1.003 |
| microsoft/resnet-18 | 128 | 2161.68 | 2141.89 | 2215.01 | 2160.22 | 0.991 | 1.009 | 0.975 | +24.6% | 0.999 |

→ A→B 가 파이프라이닝 이득, B→C 가 스로틀링.
→ 제품의 처리량을 현실화하려면 이 두 계수가 필요하다.

## 5. 관찰 (해석 아님)
- bytes 불일치가 있었던 조건: 없음
- 예측기 warnings 원문:
  - 없음
- 실측 warnings 원문:
  - microsoft/resnet-18 batch=1: cooldown_timeout: last reading 72C vs target 55.0C (needs 2 consecutive readings <= target) after 120s; proceeding (M3)
  - microsoft/resnet-18 batch=8: cooldown_timeout: last reading 56C vs target 55.0C (needs 2 consecutive readings <= target) after 120s; proceeding (M3)
  - microsoft/resnet-18 batch=8: cooldown_timeout: last reading 73C vs target 55.0C (needs 2 consecutive readings <= target) after 120s; proceeding (M3)
  - microsoft/resnet-18 batch=16: cooldown_timeout: last reading 62C vs target 55.0C (needs 2 consecutive readings <= target) after 120s; proceeding (M3)
  - microsoft/resnet-18 batch=16: cooldown_timeout: last reading 72C vs target 55.0C (needs 2 consecutive readings <= target) after 120s; proceeding (M3)
  - microsoft/resnet-18 batch=32: cooldown_timeout: last reading 64C vs target 55.0C (needs 2 consecutive readings <= target) after 120s; proceeding (M3)
  - microsoft/resnet-18 batch=32: cooldown_timeout: last reading 72C vs target 55.0C (needs 2 consecutive readings <= target) after 120s; proceeding (M3)
  - microsoft/resnet-18 batch=64: cooldown_timeout: last reading 65C vs target 55.0C (needs 2 consecutive readings <= target) after 120s; proceeding (M3)
  - microsoft/resnet-18 batch=64: cooldown_timeout: last reading 73C vs target 55.0C (needs 2 consecutive readings <= target) after 120s; proceeding (M3)
  - microsoft/resnet-18 batch=128: cooldown_timeout: last reading 65C vs target 55.0C (needs 2 consecutive readings <= target) after 120s; proceeding (M3)
  - microsoft/resnet-18 batch=128: cooldown_timeout: last reading 72C vs target 55.0C (needs 2 consecutive readings <= target) after 120s; proceeding (M3)
- OOM이 난 배치: 없음
- 예측 실패한 배치: 없음
