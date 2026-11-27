# T4 예측 재대조 — 예측기 v6 (명령서 12 §6.3) — 생성 경위

작성 2026-10-29 · 입력 `results/results_colab/colab-t4/microsoft--resnet-{18,50}.jsonl` (Colab T4 stage1, schema v3)
옛 대조(`compare_t4/`, `compare_t4_mac/`)는 그대로 둔다. 이 폴더는 **예측만 v6로 다시 뽑은** 것이다.

## 무엇을 했나
- 예측기: `CloudGPUFit` 브랜치 **`localPrototype@d667003`** 의 `orchestrator/eager_runtime` **원본** (복사본 아님 — B1 manifest 역슬래시는 0개로 해결됨, D5로 수정 없음).
  타깃 manifest `predictor_version = eager_v6_first_token_structural`. `first_token_calibration.json` 은 g4dn·g5·g6e에 없다(g6에만 있음) → 보정 없이 나간 값이고, vision 은 해당 보정 대상도 아니다.
  각 `predictions_g4dn.xlarge.json` 의 `predictor_source` 에 commit·branch·dirty·`predictor_version`·`first_token_calibration_exists` 가 기록돼 있다.
- 실행 환경(D-12b): `../venv-pred` — Python 3.11.17, torch 2.6.0(CPU), transformers 4.45.1, lightgbm 4.7.0, numpy 2.4.6, pandas 3.1.0, torchvision 0.21.0.
- HF `config.json` 은 온라인으로 받았다 (2026-10-06 복사본 때의 오프라인 캐시 아님).
- 모델별로 따로 실행했다 (`--results` 파일 하나씩, `--out-dir` 분리). 각 폴더의 `run.log` 가 실행 로그.

```
../venv-pred/bin/python -m analysis.compare --results "results/results_colab/colab-t4/microsoft--resnet-<N>.jsonl" \
  --target g4dn.xlarge --out-dir results/results_colab/compare_t4_v6/resnet-<N>
```

## 결과 (v4 예측기 → v6)
vision_cls 는 12개 조건 전부 `predicted_throughput_rps` 가 **v4(`compare_t4/`)와 소수 끝까지 같다(Δ 0.00%)**. 예측 vs 실측 A 오차도 그대로다 — 해석은 `colab_t4_resnet_report.md` §4.1a.

## 해석할 때 주의
- 실측은 Colab(2 vCPU, torch 2.11)이고 예측 타깃은 g4dn.xlarge다. h2d/d2h·호스트 항목 차이는 정상.
- 이 실측은 v3(09 이후 벽시계 A, 조건당 1회·쿨다운 없음·식은/데운 상태 미구분)이다. 확정 정확도가 아니다. batch 1 은 웜업 아티팩트 의심(보고서 §4.2).
