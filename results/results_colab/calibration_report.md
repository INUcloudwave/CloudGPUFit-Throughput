# 처리량 보정 계수 + 가설 검증 — run_stage=stage1, 입력=실제 GPU 실측

> **1차 실행 — 이 아티팩트는 계수 확정본이 아니다 (파이프라인 결함을 찾는 것이 목적).**

생성 시각: 2026-09-29T07:02:16.850252+00:00
calibration_models: ['microsoft/resnet-18', 'facebook/opt-125m']
holdout_models: ['microsoft/resnet-50', 'facebook/opt-350m']
타깃: ['colab-t4']
중복으로 버린 실측 행(전체): 0

## 가설 검증
- 가설 1 (pipelining, 전 타깃 공통): verdict=**deferred**, residual_std_ratio=None, y_range=None, n=0
  - calibration 모델의 workload_type이 1종 — 아키텍처 축 질문 자체가 성립하지 않는다 (§5.3, 트랩 H)
- 가설 2 (throttle, colab-t4): verdict=**deferred**, residual_std_ratio=None, y_range=None, n=0
  - calibration 모델의 workload_type이 1종 — 아키텍처 축 질문 자체가 성립하지 않는다 (§5.3, 트랩 H)
- 임계값 0.1 은 **임의로 정한 값이다** (M3, §5.2) — 표본이 작아 통계적 유의성 검정을 하지 않았다 (트랩 F).

![hypothesis pipelining](hypothesis_pipelining.png)
![hypothesis throttle](hypothesis_throttle.png)

## colab-t4 (Tesla T4)
- calibration_rows=6, holdout_rows=0
- excluded_rows={'duplicate': 0, 'oom': 0, 'measure_error': 0, 'prediction_error': 0, 'off_grid_params': 0, 'holdout_skipped_no_prediction': 6, 'holdout_skipped_no_coefficient': 0} (입력 12행과 합계 일치=True)
- holdout MAPE 보정 전 → 후: None → None (improved=None)
- model_spread 전부 0.15 이내.

