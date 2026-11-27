# 예측 처리량 vs 실측 처리량 — 예측 타깃 g4dn.xlarge (Tesla T4) / 실측 colab-t4 (Tesla T4)

> 처리량 정의: 초당 처리 건수(rps) = batch ÷ 1회 forward 벽시계 시간 (H2D·D2H 포함).  
> 한 건 = 입력 1개 (이미지 1장 / 128토큰 문장 1개 / 오디오 2초). 토큰/초가 아니며, 디코딩(generate)은 포함하지 않는다.  
> 오차율 = |예측 − 실측| ÷ 실측. 실측 = 평형 지속 처리량 C (thermal_mode=warm, 평형 판정 통과).  
> 오차율은 예측기 출력과 실제 인스턴스 실측의 차이이며, 예측기 내부 ML 모델의 학습 오차가 아니다.

측정: 2026-10-29T07:19:23.400678+00:00, torch 2.6.0+cu124, driver 580.82.07
실측 행 2개 (ok 2 / oom 0 / error 0 / dry_run 0), 예측 성공 2개
중복으로 버린 실측 행: 0

> ⚠️ **실측 환경(['colab-t4'])이 예측 타깃('g4dn.xlarge')과 다릅니다 — 호스트가 달라 h2d/d2h·디스패치 값이 어긋나는 게 정상입니다 (트랩 G).**

## 1. 처리량 ★
| model | batch | n | 예측 P | A 중앙값 | C 중앙값 | C 평균 ± 표준편차 | C CV | P/C | 오차율(%) | 평형 판정 |
|---|---|---|---|---|---|---|---|---|---|---|
| facebook/wav2vec2-base-960h | 1 | 3 | 109.10 | 115.21 | 112.40 | 111.75 ± 1.34 | 1.2% | 0.971 | 2.9 | 통과 (3/3, 연장 2) |
| facebook/wav2vec2-base-960h | 32 | 3 | 430.00 | 332.75 | 320.91 | 322.27 ± 3.69 | 1.1% | 1.340 | 34.0 | 통과 (3/3, 연장 16) |

요약 [facebook/wav2vec2-base-960h]: 오차율(|P−C|/C) 평균 ± 표준편차 18.5% ± 22.0% (n=2 조건)
      예측 vs A → MAPE +17.3% / MPE +12.0% (n=2/2)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 +15.5% 높다
요약 [전체]: 오차율(|P−C|/C) 평균 ± 표준편차 18.5% ± 22.0% (n=2 조건)
      예측 vs A → MAPE +17.3% / MPE +12.0% (n=2/2)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 +15.5% 높다

→ "예측 vs A" 가 유도식의 정확도.
→ "예측 vs C" 가 제품 사용자가 실제로 겪는 괴리.

## 2. 지연시간 (처리량 오차의 원인 진단)
| model | batch | pred_median | meas_median | err% | pred_p90 | meas_p90 | err% |
|---|---|---|---|---|---|---|---|
| facebook/wav2vec2-base-960h | 1 | 9.17 | 8.68 | +5.6% | 14.60 | 9.55 | +52.9% |
| facebook/wav2vec2-base-960h | 32 | 74.42 | 96.17 | -22.6% | 126.62 | 97.93 | +29.3% |

## 3. 구간별 비율 (predicted / measured)
| model | batch | h2d | compute | d2h | host_gap (실측) | sync_ms (예측) | 비율 | 비고 |
|---|---|---|---|---|---|---|---|---|
| facebook/wav2vec2-base-960h | 1 | 0.331 | 1.069 | 0.385 | 0.03 | 0.01 | 0.186 | host_schedule_scale=1.000(vision_conv2d) |
| facebook/wav2vec2-base-960h | 32 | 1.294 | 0.769 | 1.970 | 0.10 | 0.01 | 0.055 | host_schedule_scale=1.000(vision_conv2d) |

→ compute 열이 1.0에서 크게 벗어나면 host_schedule_scale 을 의심한다.
→ h2d/d2h 열이 벗어나면 bytes 정의 또는 대역폭 상수를 의심한다.
→ host_gap/sync_ms는 09부터 근사 대조가 가능하다 (04 트랩 D 갱신) — **MAPE에는 넣지 않는다**: host_gap엔 sync 반환 말고도 Python 루프 비용이 섞여 있어 정의가 정확히 같지 않다.

## 4. 정의 간 격차 (예측기에 대응값 없음)
| model | batch | A(단일) | B(버스트) | B_cold | C(지속) | pipelining_gain | throttle_ratio | throttle_ratio_cold | 예측기 오차 P/A−1 | 지속 하락 C/A |
|---|---|---|---|---|---|---|---|---|---|---|
| facebook/wav2vec2-base-960h | 1 | 115.21 | 111.25 | — | 112.40 | 0.966 | 1.010 | — | -5.3% | 0.976 |
| facebook/wav2vec2-base-960h | 32 | 332.75 | 319.86 | — | 320.91 | 0.961 | 1.003 | — | +29.2% | 0.964 |

→ A→B 가 파이프라이닝 이득, B→C 가 스로틀링.
→ 제품의 처리량을 현실화하려면 이 두 계수가 필요하다.

## 5. 관찰 (해석 아님)
- bytes 불일치가 있었던 조건: ['facebook/wav2vec2-base-960h b1', 'facebook/wav2vec2-base-960h b32']
- 예측기 warnings 원문:
  - 없음
- 실측 warnings 원문:
  - facebook/wav2vec2-base-960h batch=1: env_pin_mismatch:python=3.13.16(pin 3.11)
  - facebook/wav2vec2-base-960h batch=1: output_bytes mismatch: expected 153600 (predictor formula), measured 152064 (actual tensor)
  - facebook/wav2vec2-base-960h batch=32: env_pin_mismatch:python=3.13.16(pin 3.11)
  - facebook/wav2vec2-base-960h batch=32: output_bytes mismatch: expected 4915200 (predictor formula), measured 4866048 (actual tensor)
- OOM이 난 배치: 없음
- 예측 실패한 배치: 없음
