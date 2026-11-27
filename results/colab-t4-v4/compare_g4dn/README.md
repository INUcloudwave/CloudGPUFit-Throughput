# Colab T4 v4 측정(2026-10-06) vs g4dn.xlarge 예측

- 실측: `../colab-t4/{facebook--opt-125m, facebook--opt-350m, google-t5--t5-small}.jsonl` (schema v4, 반복 1회, 쿨다운 최대 30초)
- 예측기: CloudGPUFit@29cb029 복사본 + g4dn manifest 경로만 수정 (`results_colab/compare_t4/README.md` 와 같은 방식). Linux, transformers 4.45.1
- HF config는 실제 `config.json` 값을 오프라인 캐시로 넣어 사용 (t5-small의 task_specific_params는 그래프와 무관해 제외)
- 모델별로 따로 실행 (compare 리포트는 10에서 모델 열이 생겼지만 파일 단위로 두는 편이 읽기 쉽다)
- 실측 환경(colab-t4) ≠ 예측 타깃(g4dn.xlarge). 같은 날 ResNet-18도 9/29보다 10~16% 느렸다 → 예측 정확도의 확정값이 아니다
