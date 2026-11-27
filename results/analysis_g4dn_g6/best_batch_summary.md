# 최적 배치 요약 (지연 SLO)

조건: p90 ≤ 50ms
VRAM 필터: 없음
기준 지표: rps(지속, C). 동률 판정 2% 는 임의값이다 (M3). 실측 행만 쓴다 — 측정하지 않은 인스턴스는 '—' 로 남기고 예측값으로 채우지 않는다 (트랩 F).

| model | workload | g4dn.xlarge 배치 | g4dn.xlarge rps | g4dn.xlarge p90(ms) | g4dn.xlarge rps per $/h | g6.xlarge 배치 | g6.xlarge rps | g6.xlarge p90(ms) | g6.xlarge rps per $/h | rps per $/h 최고 인스턴스 |
|---|---|---|---|---|---|---|---|---|---|---|
| Qwen/Qwen2-1.5B | decoder_llm | 1 | 36.28 | 30.78 | 68.97 | — | — | — | — | g4dn.xlarge |
| facebook/opt-125m | decoder_llm | 16 | 609.61 | 26.81 | 1158.96 | 16 | 1293.16 | 12.62 | 1606.80 | g6.xlarge |
| facebook/opt-350m | decoder_llm | 8 | 200.76 | 41.31 | 381.68 | — | — | — | — | g4dn.xlarge |
| facebook/wav2vec2-base-960h | audio_encoder | 16 | 475.93 | 33.63 | 904.82 | 없음 | — | — | — | g4dn.xlarge |
| google-t5/t5-small | text_encdec | 64 | 1500.87 | 43.41 | 2853.36 | — | — | — | — | g4dn.xlarge |
| microsoft/resnet-18 | vision_cls | 64 | 2371.70 | 27.61 | 4508.94 | 16 | 5057.59 | 3.19 | 6284.29 | g6.xlarge |
| microsoft/resnet-50 | vision_cls | 32 | 802.45 | 40.22 | 1525.56 | — | — | — | — | g4dn.xlarge |

p90 은 배치 하나의 처리 지연(A)이다. 요청이 줄을 서서 기다리는 시간은 포함하지 않는다 — 그건 명령서 14(C)의 몫이다.
※ target_instance 가 None 인 행 (g6.xlarge 1개)은 `env.instance_type` 으로 대신 묶었다 (결과 파일은 고치지 않았다, M3).
