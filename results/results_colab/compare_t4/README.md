# T4 예측 재대조 (HANDOFF P0) — 생성 경위

작성 2026-10-06 · 입력 `results/results_colab/colab-t4/microsoft--resnet-{18,50}.jsonl` (Colab T4 stage1)

## 무엇을 했나
- 예측기: `CloudGPUFit@29cb029` 의 `orchestrator/eager_runtime` **복사본**.
  `targets/g4dn.xlarge/runtime_manifest.json` 의 artifact `path` 14개만 `\` → `/` 로 바꿨다 (HANDOFF B1 방법 ②).
  artifact sha256·크기 검증 20개 전부 통과. 원본 CloudGPUFit은 수정하지 않았다 (D5).
- 그래서 `predictions_g4dn.xlarge.json` 의 `predictor_source.commit` 이 비어 있다 → **원본 커밋 29cb029 + manifest 경로만 수정**.
- 실행 환경: Linux (Python 3.11, torch 2.14.1 CPU, transformers 4.45.1, lightgbm). Mac venv는
  torch와 lightgbm이 libomp를 따로 로드해 `OMP: Error #15` 로 중단돼서 쓰지 않았다.
- HF 접속이 막힌 환경이라 `microsoft/resnet-18`·`resnet-50` 의 `config.json` 구조 필드를 그대로 옮겨
  오프라인 캐시로 넣었다 (id2label은 1000개, 이름만 다름 — 그래프·num_labels 영향 없음).
- **환경 동일성 검증:** 같은 방식으로 g5.xlarge 예측 12조건을 다시 내서 Colab에서 만든
  `results/results_colab/predictions_g5.xlarge.json` 과 비교 → `predicted_median_ms` **12/12 완전 일치(상대오차 0)**.
- 모델별로 따로 실행했다 — `compare` 리포트에 모델 열이 없는 결함(HANDOFF I2) 때문.

```
python -m analysis.compare --results "results/results_colab/colab-t4/microsoft--<model>.jsonl" \
  --target g4dn.xlarge --eager-runtime-root <복사본>/eager_runtime \
  --out-dir results/results_colab/compare_t4/<model>
```

## 해석할 때 주의
- 실측은 Colab(2 vCPU Xeon, torch 2.11)이고 예측 타깃은 g4dn.xlarge다. **h2d/d2h·호스트 항목 차이는 정상.**
- batch 1은 Colab 측정의 웜업 아티팩트 의심 행(보고서 §4.2)이라 정확도 요약에서 뺀다.
