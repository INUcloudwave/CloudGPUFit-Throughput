# Colab T4 v4 측정(2026-10-06) vs g4dn.xlarge 예측 — 예측기 v6 (명령서 12 §6.3)

작성 2026-10-29. 옛 대조(`../compare_g4dn/`)는 그대로 둔다.

- 실측: `../colab-t4/{microsoft--resnet-18, facebook--opt-125m, facebook--opt-350m, google-t5--t5-small}.jsonl` (schema v4, 반복 1회, 쿨다운 최대 30초)
- 예측기: `CloudGPUFit@d667003` (`localPrototype`) **원본**, `eager_v6_first_token_structural`. 환경은 `../../results_colab/compare_t4_v6/README.md` 와 같다 (`../venv-pred`, Python 3.11.17 / torch 2.6.0 CPU / transformers 4.45.1 / lightgbm 4.7.0).
- 모델별 폴더 + 각 폴더의 `run.log`. 명령은 `../../results_colab/compare_t4_v6/README.md` 와 같고 입력만 바뀐다.

## 읽는 법 — 12 §5 구정의 가드
- **`microsoft--resnet-18`**: vision 은 정의가 그대로라 유효한 대조다 (예측 v4→v6 변화 없음).
- **`facebook--opt-125m`, `facebook--opt-350m`, `google-t5--t5-small`**: 이 실측은 v4 정의(OPT=백본 `last_hidden_state`, T5=`AutoModel`·decoder 128·hidden 출력)다.
  예측기 v6 는 OPT=CausalLM+마지막 토큰 LM head(`logits (b,1,vocab)`), T5=Seq2SeqLM·decoder 1·`logits` 로 정의가 바뀌었다.
  그래서 compare 리포트에 `stale_workload_definition` 경고와 `⚠구정의(v1)` 표시가 붙고 **오차 요약에서 제외**된다. 표의 예측값은 참고로만 남겼고 **값은 해석하지 않는다** (M3: 행은 지우지 않았다).
- 새 정의의 텍스트 실측은 11 §11.2 스모크(Colab, 12 반영 후)에서 얻는다.
