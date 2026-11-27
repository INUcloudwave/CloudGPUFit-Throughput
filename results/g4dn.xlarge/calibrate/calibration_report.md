# 처리량 보정 계수 + 가설 검증 — run_stage=stage2, 입력=실제 GPU 실측

> 처리량 정의: 초당 처리 건수(rps) = batch ÷ 1회 forward 벽시계 시간 (H2D·D2H 포함).  
> 한 건 = 입력 1개 (이미지 1장 / 128토큰 문장 1개 / 오디오 2초). 토큰/초가 아니며, 디코딩(generate)은 포함하지 않는다.  
> 오차율 = |예측 − 실측| ÷ 실측. 실측 = 평형 지속 처리량 C (thermal_mode=warm, 평형 판정 통과).  
> 오차율은 예측기 출력과 실제 인스턴스 실측의 차이이며, 예측기 내부 ML 모델의 학습 오차가 아니다.

생성 시각: 2026-11-03T15:05:06.025482+00:00
calibration_models: ['microsoft/resnet-18', 'facebook/opt-125m']
holdout_models: ['microsoft/resnet-50', 'facebook/opt-350m']
타깃: ['g4dn.xlarge']
중복으로 버린 실측 행(전체): 0

## 직접 보정 계수 (C ÷ 예측) — g4dn.xlarge (Tesla T4)
- 정의: k = C ÷ P (P = 예측 처리량, C = 평형 지속 처리량). 예측에 곱하면 평형 처리량. 사용 행 42개 (warm · 평형 판정 통과 · 격자 준수 · 한 software_fp=48960ff8a9); 제외 {'not_in_universe_or_target': 0, 'off_grid': 0, 'not_ok': 0, 'not_warm': 0, 'steady_not_passed': 0, 'env_pin_mismatch': 0, 'no_prediction': 0, 'other_software_fp': 0, 'stale_workload_definition': 0}
- **판정(main, batch≥8): `inconclusive`**, k 중앙값 = 1.027
  - main: 조건 35개 / 모델 7개, 중앙값 1.027, 평균 1.034 ± 0.122, IQR [0.967, 1.120], 범위 [0.761, 1.256], 부트스트랩 95% CI [1.0, 1.098]
  - small(batch=1, 별도 보고): 조건 7개, 중앙값 0.925, IQR [0.676, 1.106], 범위 [0.625, 1.472] — **small_batch_not_calibrated** (배치 1에 계수를 쓰지 말 것)
- 분해(main): k = C/P = (C/A) ÷ (P/A) — P/A 중앙값 0.976, C/A 중앙값 1.001 (예측기 오차 쪽과 지속 하락 쪽을 구분)
- pipelining_gain(B/A, 전 구간) 같은 규칙: `no_correction`, 중앙값 1.001, CI [0.999, 1.006], n=42 → **B/A ≈ 1 확인** (계수에서 제외)

| model | main k 중앙값 | n | small(b1) k 중앙값 | n |
|---|---|---|---|---|
| Qwen/Qwen2-1.5B | 1.192 | 5 | 1.472 | 1 |
| facebook/opt-125m | 1.006 | 5 | 0.925 | 1 |
| facebook/opt-350m | 1.027 | 5 | 1.045 | 1 |
| facebook/wav2vec2-base-960h | 1.126 | 5 | 1.166 | 1 |
| google-t5/t5-small | 1.102 | 5 | 0.674 | 1 |
| microsoft/resnet-18 | 0.927 | 5 | 0.677 | 1 |
| microsoft/resnet-50 | 0.858 | 5 | 0.625 | 1 |

- 모델 하나씩 빼는 검증(LOO, main): 오차율 보정 전 9.7% ± 7.4% → 보정 후 10.8% ± 8.2% (n=35 조건)
  - Qwen/Qwen2-1.5B 제외 학습 k=1.011: 15.5% → 14.5% (n=5)
  - facebook/opt-125m 제외 학습 k=1.038: 1.8% → 3.3% (n=5)
  - facebook/opt-350m 제외 학습 k=1.042: 2.5% → 1.7% (n=5)
  - facebook/wav2vec2-base-960h 제외 학습 k=1.011: 11.4% → 10.5% (n=5)
  - google-t5/t5-small 제외 학습 k=1.021: 15.2% → 15.1% (n=5)
  - microsoft/resnet-18 제외 학습 k=1.038: 7.8% → 10.4% (n=5)
  - microsoft/resnet-50 제외 학습 k=1.057: 13.8% → 20.3% (n=5)
- τ=0.05, 부트스트랩 2000회(조건 단위 재표본, seed 0), IQR/중앙값 0.15, 모델 범위 0.1, 샘플 기준(모델 ≥3, 조건 ≥10) 은 **모두 임의로 정한 값이다** (M3).
- 예측기: commit='2d6198bf53788af1a42c8b462e1169f7e3606120', dirty=False, version='eager_v6_first_token_structural'
- ⚠️ k_varies_by_model: 모델별 k 중앙값 범위 0.333 ≥ 0.1 — 단일 계수 가정이 흔들린다 (모델 축이 필요할 수 있다, F5/F6)

## 참고 (구 방식: pipelining_gain × throttle_ratio — 11에서 직접 보정 계수로 대체)

## 가설 검증
- 가설 1 (pipelining, 전 타깃 공통): verdict=**rejected**, residual_std_ratio=0.07387534376119559, y_range=0.0386475459888449, n=12
  - 임계값 0.1 은 임의로 정한 값이다 (M3, §5.2) — 통계 검정 아님(트랩 F)
  - ⚠️ y_range=0.0386 < 0.05 — residual_std_ratio가 작은 잡음에도 커질 수 있다 (E4). 판정 기준 자체는 바꾸지 않았다.
- 가설 2 (throttle, g4dn.xlarge): verdict=**undetermined**, residual_std_ratio=0.3086902269582463, y_range=0.004512054286374356, n=12
  - 임계값 0.1 은 임의로 정한 값이다 (M3, §5.2) — 통계 검정 아님(트랩 F)
  - ⚠️ y_range=0.0045 < 0.05 — residual_std_ratio가 작은 잡음에도 커질 수 있다 (E4). 판정 기준 자체는 바꾸지 않았다.
- 임계값 0.1 은 **임의로 정한 값이다** (M3, §5.2) — 표본이 작아 통계적 유의성 검정을 하지 않았다 (트랩 F).

![hypothesis pipelining](hypothesis_pipelining.png)
![hypothesis throttle](hypothesis_throttle.png)

## g4dn.xlarge (Tesla T4)
- calibration_rows=12, holdout_rows=12
- excluded_rows={'duplicate': 0, 'oom': 0, 'measure_error': 0, 'prediction_error': 0, 'off_grid_params': 0, 'holdout_skipped_no_prediction': 0, 'holdout_skipped_no_coefficient': 0} (입력 24행과 합계 일치=True)
- holdout MAPE 보정 전 → 후: 12.128674289709002 → 12.066557733795017 (improved=True)
- model_spread 전부 0.15 이내.

