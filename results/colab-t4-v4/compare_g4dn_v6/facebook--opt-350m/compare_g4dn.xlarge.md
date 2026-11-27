# 예측 처리량 vs 실측 처리량 — 예측 타깃 g4dn.xlarge (Tesla T4) / 실측 colab-t4 (Tesla T4)

> 처리량 정의: 초당 처리 건수(rps) = batch ÷ 1회 forward 벽시계 시간 (H2D·D2H 포함).  
> 한 건 = 입력 1개 (이미지 1장 / 128토큰 문장 1개 / 오디오 2초). 토큰/초가 아니며, 디코딩(generate)은 포함하지 않는다.  
> 오차율 = |예측 − 실측| ÷ 실측. 실측 = 평형 지속 처리량 C (thermal_mode=warm, 평형 판정 통과).  
> 오차율은 예측기 출력과 실제 인스턴스 실측의 차이이며, 예측기 내부 ML 모델의 학습 오차가 아니다.

측정: 2026-10-06T05:25:24.337718+00:00, torch 2.11.0+cu130, driver 580.82.07
실측 행 6개 (ok 6 / oom 0 / error 0 / dry_run 0), 예측 성공 6개
중복으로 버린 실측 행: 0

> ⚠️ **실측 환경(['colab-t4'])이 예측 타깃('g4dn.xlarge')과 다릅니다 — 호스트가 달라 h2d/d2h·디스패치 값이 어긋나는 게 정상입니다 (트랩 G).**

> ⚠️ **stale_workload_definition: facebook/opt-350m 6행 — 예측기 v6와 정의가 달라 대조 무효 (표에는 남기고 오차 요약에서 제외했다)**

## 1. 처리량 ★
| model | batch | n | 예측 P | A 중앙값 | C 중앙값 | C 평균 ± 표준편차 | C CV | P/C | 오차율(%) | 평형 판정 |
|---|---|---|---|---|---|---|---|---|---|---|
| facebook/opt-350m ⚠구정의(v1) | 1 | 1 | 53.33 | 52.28 | 47.83 | 47.83 ± - | - | — | — | - |
| facebook/opt-350m ⚠구정의(v1) | 8 | 1 | 197.74 | 171.12 | 177.37 | 177.37 ± - | - | — | — | - |
| facebook/opt-350m ⚠구정의(v1) | 16 | 1 | 202.10 | 167.05 | 175.34 | 175.34 ± - | - | — | — | - |
| facebook/opt-350m ⚠구정의(v1) | 32 | 1 | 208.77 | 160.05 | 172.83 | 172.83 ± - | - | — | — | - |
| facebook/opt-350m ⚠구정의(v1) | 64 | 1 | 211.54 | 164.85 | 171.08 | 171.08 ± - | - | — | — | - |
| facebook/opt-350m ⚠구정의(v1) | 128 | 1 | 213.94 | 178.80 | 177.88 | 177.88 ± - | - | — | — | - |

요약 [facebook/opt-350m]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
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
| facebook/opt-350m ⚠구정의(v1) | 1 | 18.75 | 19.13 | — | 27.52 | 20.54 | — |
| facebook/opt-350m ⚠구정의(v1) | 8 | 40.46 | 46.75 | — | 59.49 | 47.17 | — |
| facebook/opt-350m ⚠구정의(v1) | 16 | 79.17 | 95.78 | — | 116.18 | 97.26 | — |
| facebook/opt-350m ⚠구정의(v1) | 32 | 153.28 | 199.94 | — | 224.93 | 202.80 | — |
| facebook/opt-350m ⚠구정의(v1) | 64 | 302.54 | 388.24 | — | 443.99 | 396.25 | — |
| facebook/opt-350m ⚠구정의(v1) | 128 | 598.31 | 715.90 | — | 878.03 | 734.21 | — |

## 3. 구간별 비율 (predicted / measured)
| model | batch | h2d | compute | d2h | host_gap (실측) | sync_ms (예측) | 비율 | 비고 |
|---|---|---|---|---|---|---|---|---|
| facebook/opt-350m ⚠구정의(v1) | 1 | — | — | — | 0.03 | 0.01 | 0.190 | host_schedule_scale=1.000(vision_conv2d) |
| facebook/opt-350m ⚠구정의(v1) | 8 | — | — | — | 0.02 | 0.01 | 0.223 | host_schedule_scale=1.000(vision_conv2d) |
| facebook/opt-350m ⚠구정의(v1) | 16 | — | — | — | 0.03 | 0.01 | 0.202 | host_schedule_scale=1.000(vision_conv2d) |
| facebook/opt-350m ⚠구정의(v1) | 32 | — | — | — | 0.04 | 0.01 | 0.126 | host_schedule_scale=1.000(vision_conv2d) |
| facebook/opt-350m ⚠구정의(v1) | 64 | — | — | — | 0.05 | 0.01 | 0.109 | host_schedule_scale=1.000(vision_conv2d) |
| facebook/opt-350m ⚠구정의(v1) | 128 | — | — | — | 0.05 | 0.01 | 0.103 | host_schedule_scale=1.000(vision_conv2d) |

→ compute 열이 1.0에서 크게 벗어나면 host_schedule_scale 을 의심한다.
→ h2d/d2h 열이 벗어나면 bytes 정의 또는 대역폭 상수를 의심한다.
→ host_gap/sync_ms는 09부터 근사 대조가 가능하다 (04 트랩 D 갱신) — **MAPE에는 넣지 않는다**: host_gap엔 sync 반환 말고도 Python 루프 비용이 섞여 있어 정의가 정확히 같지 않다.

## 4. 정의 간 격차 (예측기에 대응값 없음)
| model | batch | A(단일) | B(버스트) | B_cold | C(지속) | pipelining_gain | throttle_ratio | throttle_ratio_cold | 예측기 오차 P/A−1 | 지속 하락 C/A |
|---|---|---|---|---|---|---|---|---|---|---|
| facebook/opt-350m ⚠구정의(v1) | 1 | 52.28 | 50.92 | 45.80 | 47.83 | 0.974 | 0.939 | 1.044 | — | 0.915 |
| facebook/opt-350m ⚠구정의(v1) | 8 | 171.12 | 160.81 | 178.67 | 177.37 | 0.940 | 1.103 | 0.993 | — | 1.037 |
| facebook/opt-350m ⚠구정의(v1) | 16 | 167.05 | 157.86 | 175.82 | 175.34 | 0.945 | 1.111 | 0.997 | — | 1.050 |
| facebook/opt-350m ⚠구정의(v1) | 32 | 160.05 | 167.98 | 173.84 | 172.83 | 1.050 | 1.029 | 0.994 | — | 1.080 |
| facebook/opt-350m ⚠구정의(v1) | 64 | 164.85 | 175.01 | 174.54 | 171.08 | 1.062 | 0.978 | 0.980 | — | 1.038 |
| facebook/opt-350m ⚠구정의(v1) | 128 | 178.80 | 178.92 | 181.31 | 177.88 | 1.001 | 0.994 | 0.981 | — | 0.995 |

→ A→B 가 파이프라이닝 이득, B→C 가 스로틀링.
→ 제품의 처리량을 현실화하려면 이 두 계수가 필요하다.

## 5. 관찰 (해석 아님)
- bytes 불일치가 있었던 조건: ['facebook/opt-350m b1', 'facebook/opt-350m b8', 'facebook/opt-350m b16', 'facebook/opt-350m b32', 'facebook/opt-350m b64', 'facebook/opt-350m b128']
- 예측기 warnings 원문:
  - facebook/opt-350m batch=1: decoder_llm predicts prompt processing plus an LM head over only the final hidden-state position; autoregressive decode repetition is not included
  - facebook/opt-350m batch=8: decoder_llm predicts prompt processing plus an LM head over only the final hidden-state position; autoregressive decode repetition is not included
  - facebook/opt-350m batch=16: decoder_llm predicts prompt processing plus an LM head over only the final hidden-state position; autoregressive decode repetition is not included
  - facebook/opt-350m batch=32: decoder_llm predicts prompt processing plus an LM head over only the final hidden-state position; autoregressive decode repetition is not included
  - facebook/opt-350m batch=64: decoder_llm predicts prompt processing plus an LM head over only the final hidden-state position; autoregressive decode repetition is not included
  - facebook/opt-350m batch=128: decoder_llm predicts prompt processing plus an LM head over only the final hidden-state position; autoregressive decode repetition is not included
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
