# 예측 처리량 vs 실측 처리량 — 예측 타깃 g5.xlarge (NVIDIA A10G) / 실측 g5.xlarge (NVIDIA A10G)

> 처리량 정의: 초당 처리 건수(rps) = batch ÷ 1회 forward 벽시계 시간 (H2D·D2H 포함).  
> 한 건 = 입력 1개 (이미지 1장 / 128토큰 문장 1개 / 오디오 2초). 토큰/초가 아니며, 디코딩(generate)은 포함하지 않는다.  
> 오차율 = |예측 − 실측| ÷ 실측. 실측 = 평형 지속 처리량 C (thermal_mode=warm, 평형 판정 통과).  
> 오차율은 예측기 출력과 실제 인스턴스 실측의 차이이며, 예측기 내부 ML 모델의 학습 오차가 아니다.

측정: 2026-11-15T18:19:40.612702+00:00, torch 2.6.0+cu124, driver 595.112.07
실측 행 529개 (ok 529 / oom 0 / error 0 / dry_run 0), 예측 성공 505개
중복으로 버린 실측 행: 0

## 1. 처리량 ★
| model | batch | n | 예측 P | A 중앙값 | C 중앙값 | C 평균 ± 표준편차 | C CV | P/C | 오차율(%) | 평형 판정 |
|---|---|---|---|---|---|---|---|---|---|---|
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=128] | 1 | 1 | 0.26 | 0.28 | — | — | - | — | — | - |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=128] | 8 | 1 | 2.04 | 2.23 | — | — | - | — | — | - |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=128] | 16 | 1 | 4.01 | 4.40 | — | — | - | — | — | - |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=128] | 32 | 1 | 7.59 | 8.35 | — | — | - | — | — | - |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=128] | 64 | 1 | 13.47 | 15.57 | — | — | - | — | — | - |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=128] | 128 | 1 | 19.93 | 21.26 | — | — | - | — | — | - |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=256] | 1 | 1 | 0.26 | 0.29 | — | — | - | — | — | - |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=256] | 8 | 1 | 2.01 | 2.19 | — | — | - | — | — | - |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=256] | 16 | 1 | 3.89 | 4.24 | — | — | - | — | — | - |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=256] | 32 | 1 | 6.85 | 7.91 | 7.90 | 7.90 ± - | - | 0.867 | 13.3 | 통과 |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=256] | 64 | 1 | 10.72 | 12.37 | — | — | - | — | — | - |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=256] | 128 | 1 | 14.53 | 14.47 | — | — | - | — | — | - |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=512] | 1 | 1 | 0.26 | 0.28 | — | — | - | — | — | - |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=512] | 8 | 1 | 1.93 | 2.10 | — | — | - | — | — | - |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=512] | 16 | 1 | 3.57 | 3.99 | — | — | - | — | — | - |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=512] | 32 | 1 | 5.60 | 6.71 | — | — | - | — | — | - |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=512] | 64 | 1 | 7.51 | 8.00 | — | — | - | — | — | - |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=512] | 128 | 1 | 9.29 | 8.84 | — | — | - | — | — | - |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=128] | 1 | 1 | 0.13 | 0.14 | — | — | - | — | — | - |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=128] | 8 | 1 | 1.03 | 1.12 | — | — | - | — | — | - |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=128] | 16 | 1 | 2.03 | 2.24 | — | — | - | — | — | - |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=128] | 32 | 1 | 3.80 | 4.32 | — | — | - | — | — | - |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=128] | 64 | 1 | 6.56 | 7.63 | — | — | - | — | — | - |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=128] | 128 | 1 | 9.62 | 9.79 | — | — | - | — | — | - |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=256] | 1 | 1 | 0.13 | 0.14 | — | — | - | — | — | - |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=256] | 8 | 1 | 1.02 | 1.10 | — | — | - | — | — | - |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=256] | 16 | 1 | 2.00 | 2.18 | — | — | - | — | — | - |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=256] | 32 | 1 | 3.53 | 4.13 | — | — | - | — | — | - |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=256] | 64 | 1 | 5.47 | 6.15 | — | — | - | — | — | - |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=256] | 128 | 1 | 7.49 | 7.18 | — | — | - | — | — | - |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=512] | 1 | 1 | 0.13 | 0.14 | — | — | - | — | — | - |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=512] | 8 | 1 | 0.99 | 1.08 | — | — | - | — | — | - |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=512] | 16 | 1 | 1.86 | 2.11 | — | — | - | — | — | - |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=512] | 32 | 1 | 2.97 | 3.51 | — | — | - | — | — | - |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=512] | 64 | 1 | 4.08 | 4.22 | — | — | - | — | — | - |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=512] | 128 | 1 | 5.17 | 4.68 | — | — | - | — | — | - |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=128] | 1 | 1 | 0.07 | 0.07 | — | — | - | — | — | - |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=128] | 8 | 1 | 0.51 | 0.56 | — | — | - | — | — | - |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=128] | 16 | 1 | 1.02 | 1.12 | — | — | - | — | — | - |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=128] | 32 | 1 | 1.83 | 2.14 | — | — | - | — | — | - |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=128] | 64 | 1 | 2.92 | 3.23 | — | — | - | — | — | - |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=128] | 128 | 1 | 4.10 | 3.88 | — | — | - | — | — | - |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=256] | 1 | 1 | 0.07 | 0.07 | — | — | - | — | — | - |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=256] | 8 | 1 | 0.51 | 0.55 | — | — | - | — | — | - |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=256] | 16 | 1 | 0.99 | 1.10 | — | — | - | — | — | - |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=256] | 32 | 1 | 1.70 | 2.01 | — | — | - | — | — | - |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=256] | 64 | 1 | 2.53 | 2.69 | — | — | - | — | — | - |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=256] | 128 | 1 | 3.40 | 3.08 | — | — | - | — | — | - |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=512] | 1 | 1 | 0.07 | 0.07 | — | — | - | — | — | - |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=512] | 8 | 1 | 0.49 | 0.55 | — | — | - | — | — | - |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=512] | 16 | 1 | 0.92 | 1.08 | — | — | - | — | — | - |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=512] | 32 | 1 | 1.45 | 1.66 | — | — | - | — | — | - |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=512] | 64 | 1 | 1.99 | 1.98 | — | — | - | — | — | - |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=512] | 128 | 1 | 2.53 | 2.18 | — | — | - | — | — | - |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=128] | 1 | 1 | 0.34 | 0.38 | — | — | - | — | — | - |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=128] | 8 | 1 | 2.55 | 2.91 | — | — | - | — | — | - |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=128] | 16 | 1 | 5.02 | 5.72 | — | — | - | — | — | - |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=128] | 32 | 1 | 9.43 | 11.24 | — | — | - | — | — | - |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=128] | 64 | 1 | 16.72 | 19.43 | — | — | - | — | — | - |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=128] | 128 | 1 | 24.33 | 24.06 | — | — | - | — | — | - |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=256] | 1 | 1 | 0.34 | 0.37 | — | — | - | — | — | - |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=256] | 8 | 1 | 2.50 | 2.85 | — | — | - | — | — | - |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=256] | 16 | 1 | 4.82 | 5.49 | — | — | - | — | — | - |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=256] | 32 | 1 | 8.55 | 10.38 | 10.37 | 10.37 ± - | - | 0.825 | 17.5 | 통과 |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=256] | 64 | 1 | 13.17 | 13.99 | — | — | - | — | — | - |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=256] | 128 | 1 | 17.16 | 16.20 | — | — | - | — | — | - |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=512] | 1 | 1 | 0.33 | 0.37 | — | — | - | — | — | - |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=512] | 8 | 1 | 2.36 | 2.76 | — | — | - | — | — | - |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=512] | 16 | 1 | 4.32 | 5.17 | — | — | - | — | — | - |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=512] | 32 | 1 | 6.87 | 7.68 | — | — | - | — | — | - |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=512] | 64 | 1 | 8.90 | 8.92 | — | — | - | — | — | - |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=512] | 128 | 1 | 10.41 | 9.78 | — | — | - | — | — | - |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=128] | 1 | 1 | 0.17 | 0.19 | — | — | - | — | — | - |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=128] | 8 | 1 | 1.28 | 1.45 | — | — | - | — | — | - |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=128] | 16 | 1 | 2.54 | 2.89 | — | — | - | — | — | - |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=128] | 32 | 1 | 4.76 | 5.74 | — | — | - | — | — | - |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=128] | 64 | 1 | 8.15 | 8.93 | — | — | - | — | — | - |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=128] | 128 | 1 | 11.59 | 10.82 | — | — | - | — | — | - |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=256] | 1 | 1 | 0.17 | 0.19 | — | — | - | — | — | - |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=256] | 8 | 1 | 1.26 | 1.46 | — | — | - | — | — | - |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=256] | 16 | 1 | 2.48 | 2.87 | — | — | - | — | — | - |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=256] | 32 | 1 | 4.46 | 5.31 | — | — | - | — | — | - |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=256] | 64 | 1 | 6.77 | 6.81 | — | — | - | — | — | - |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=256] | 128 | 1 | 8.81 | 7.86 | — | — | - | — | — | - |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=512] | 1 | 1 | 0.17 | 0.18 | — | — | - | — | — | - |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=512] | 8 | 1 | 1.22 | 1.41 | — | — | - | — | — | - |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=512] | 16 | 1 | 2.26 | 2.76 | — | — | - | — | — | - |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=512] | 32 | 1 | 3.68 | 3.95 | — | — | - | — | — | - |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=512] | 64 | 1 | 4.89 | 4.61 | — | — | - | — | — | - |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=512] | 128 | 1 | 5.83 | 5.07 | — | — | - | — | — | - |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=128] | 1 | 1 | 0.08 | 0.09 | — | — | - | — | — | - |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=128] | 8 | 1 | 0.64 | 0.72 | — | — | - | — | — | - |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=128] | 16 | 1 | 1.26 | 1.44 | — | — | - | — | — | - |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=128] | 32 | 1 | 2.31 | 2.65 | — | — | - | — | — | - |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=128] | 64 | 1 | 3.62 | 3.60 | — | — | - | — | — | - |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=128] | 128 | 1 | 4.84 | 4.20 | — | — | - | — | — | - |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=256] | 1 | 1 | 0.08 | 0.09 | — | — | - | — | — | - |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=256] | 8 | 1 | 0.63 | 0.72 | — | — | - | — | — | - |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=256] | 16 | 1 | 1.23 | 1.42 | — | — | - | — | — | - |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=256] | 32 | 1 | 2.15 | 2.37 | — | — | - | — | — | - |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=256] | 64 | 1 | 3.11 | 2.93 | — | — | - | — | — | - |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=256] | 128 | 1 | 3.93 | 3.30 | — | — | - | — | — | - |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=512] | 1 | 1 | 0.08 | 0.09 | — | — | - | — | — | - |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=512] | 8 | 1 | 0.61 | 0.72 | — | — | - | — | — | - |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=512] | 16 | 1 | 1.12 | 1.38 | — | — | - | — | — | - |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=512] | 32 | 1 | 1.79 | 1.84 | — | — | - | — | — | - |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=512] | 64 | 1 | 2.38 | 2.12 | — | — | - | — | — | - |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=512] | 128 | 1 | 2.83 | 2.32 | — | — | - | — | — | - |
| facebook/opt-125m [max_new_tokens=128, seq_len=128] | 1 | 1 | 1.08 | 0.97 | — | — | - | — | — | - |
| facebook/opt-125m [max_new_tokens=128, seq_len=128] | 8 | 1 | 8.38 | 7.55 | — | — | - | — | — | - |
| facebook/opt-125m [max_new_tokens=128, seq_len=128] | 16 | 1 | 16.35 | 14.99 | — | — | - | — | — | - |
| facebook/opt-125m [max_new_tokens=128, seq_len=128] | 32 | 1 | 30.26 | 27.46 | — | — | - | — | — | - |
| facebook/opt-125m [max_new_tokens=128, seq_len=128] | 64 | 1 | 48.77 | 47.16 | — | — | - | — | — | - |
| facebook/opt-125m [max_new_tokens=128, seq_len=128] | 128 | 1 | 64.62 | 72.21 | — | — | - | — | — | - |
| facebook/opt-125m [max_new_tokens=128, seq_len=256] | 1 | 1 | 1.08 | 0.96 | — | — | - | — | — | - |
| facebook/opt-125m [max_new_tokens=128, seq_len=256] | 8 | 1 | 8.39 | 7.42 | — | — | - | — | — | - |
| facebook/opt-125m [max_new_tokens=128, seq_len=256] | 16 | 1 | 15.54 | 14.47 | — | — | - | — | — | - |
| facebook/opt-125m [max_new_tokens=128, seq_len=256] | 32 | 1 | 25.44 | 24.23 | 24.20 | 24.20 ± - | - | 1.051 | 5.1 | 통과 |
| facebook/opt-125m [max_new_tokens=128, seq_len=256] | 64 | 1 | 36.13 | 38.60 | — | — | - | — | — | - |
| facebook/opt-125m [max_new_tokens=128, seq_len=256] | 128 | 1 | 44.68 | 53.45 | — | — | - | — | — | - |
| facebook/opt-125m [max_new_tokens=128, seq_len=512] | 1 | 1 | 1.08 | 0.96 | — | — | - | — | — | - |
| facebook/opt-125m [max_new_tokens=128, seq_len=512] | 8 | 1 | 8.00 | 7.24 | — | — | - | — | — | - |
| facebook/opt-125m [max_new_tokens=128, seq_len=512] | 16 | 1 | 13.50 | 12.62 | — | — | - | — | — | - |
| facebook/opt-125m [max_new_tokens=128, seq_len=512] | 32 | 1 | 18.80 | 19.47 | — | — | - | — | — | - |
| facebook/opt-125m [max_new_tokens=128, seq_len=512] | 64 | 1 | 23.42 | 27.96 | — | — | - | — | — | - |
| facebook/opt-125m [max_new_tokens=128, seq_len=512] | 128 | 1 | 27.16 | 34.89 | — | — | - | — | — | - |
| facebook/opt-125m [max_new_tokens=256, seq_len=128] | 1 | 1 | 0.54 | 0.48 | — | — | - | — | — | - |
| facebook/opt-125m [max_new_tokens=256, seq_len=128] | 8 | 1 | 4.20 | 3.72 | — | — | - | — | — | - |
| facebook/opt-125m [max_new_tokens=256, seq_len=128] | 16 | 1 | 8.05 | 7.37 | — | — | - | — | — | - |
| facebook/opt-125m [max_new_tokens=256, seq_len=128] | 32 | 1 | 14.13 | 13.01 | — | — | - | — | — | - |
| facebook/opt-125m [max_new_tokens=256, seq_len=128] | 64 | 1 | 21.50 | 21.85 | — | — | - | — | — | - |
| facebook/opt-125m [max_new_tokens=256, seq_len=128] | 128 | 1 | 27.64 | 32.37 | — | — | - | — | — | - |
| facebook/opt-125m [max_new_tokens=256, seq_len=256] | 1 | 1 | 0.54 | 0.48 | — | — | - | — | — | - |
| facebook/opt-125m [max_new_tokens=256, seq_len=256] | 8 | 1 | 4.22 | 3.75 | — | — | - | — | — | - |
| facebook/opt-125m [max_new_tokens=256, seq_len=256] | 16 | 1 | 7.71 | 7.14 | — | — | - | — | — | - |
| facebook/opt-125m [max_new_tokens=256, seq_len=256] | 32 | 1 | 12.14 | 11.87 | — | — | - | — | — | - |
| facebook/opt-125m [max_new_tokens=256, seq_len=256] | 64 | 1 | 16.69 | 18.72 | — | — | - | — | — | - |
| facebook/opt-125m [max_new_tokens=256, seq_len=256] | 128 | 1 | 20.40 | 25.70 | — | — | - | — | — | - |
| facebook/opt-125m [max_new_tokens=256, seq_len=512] | 1 | 1 | 0.54 | 0.49 | — | — | - | — | — | - |
| facebook/opt-125m [max_new_tokens=256, seq_len=512] | 8 | 1 | 3.96 | 3.69 | — | — | - | — | — | - |
| facebook/opt-125m [max_new_tokens=256, seq_len=512] | 16 | 1 | 6.65 | 6.39 | — | — | - | — | — | - |
| facebook/opt-125m [max_new_tokens=256, seq_len=512] | 32 | 1 | 9.22 | 9.90 | — | — | - | — | — | - |
| facebook/opt-125m [max_new_tokens=256, seq_len=512] | 64 | 1 | 11.48 | 14.21 | — | — | - | — | — | - |
| facebook/opt-125m [max_new_tokens=256, seq_len=512] | 128 | 1 | 13.32 | 17.80 | — | — | - | — | — | - |
| facebook/opt-125m [max_new_tokens=512, seq_len=128] | 1 | 1 | 0.27 | 0.24 | — | — | - | — | — | - |
| facebook/opt-125m [max_new_tokens=512, seq_len=128] | 8 | 1 | 2.09 | 1.88 | — | — | - | — | — | - |
| facebook/opt-125m [max_new_tokens=512, seq_len=128] | 16 | 1 | 3.86 | 3.55 | — | — | - | — | — | - |
| facebook/opt-125m [max_new_tokens=512, seq_len=128] | 32 | 1 | 6.14 | 6.00 | — | — | - | — | — | - |
| facebook/opt-125m [max_new_tokens=512, seq_len=128] | 64 | 1 | 8.53 | 9.54 | — | — | - | — | — | - |
| facebook/opt-125m [max_new_tokens=512, seq_len=128] | 128 | 1 | 10.49 | 13.27 | — | — | - | — | — | - |
| facebook/opt-125m [max_new_tokens=512, seq_len=256] | 1 | 1 | 0.27 | 0.24 | — | — | - | — | — | - |
| facebook/opt-125m [max_new_tokens=512, seq_len=256] | 8 | 1 | 2.06 | 1.85 | — | — | - | — | — | - |
| facebook/opt-125m [max_new_tokens=512, seq_len=256] | 16 | 1 | 3.63 | 3.40 | — | — | - | — | — | - |
| facebook/opt-125m [max_new_tokens=512, seq_len=256] | 32 | 1 | 5.36 | 5.51 | — | — | - | — | — | - |
| facebook/opt-125m [max_new_tokens=512, seq_len=256] | 64 | 1 | 7.01 | 8.34 | — | — | - | — | — | - |
| facebook/opt-125m [max_new_tokens=512, seq_len=256] | 128 | 1 | 8.35 | 10.99 | — | — | - | — | — | - |
| facebook/opt-125m [max_new_tokens=512, seq_len=512] | 1 | 1 | 0.27 | 0.24 | — | — | - | — | — | - |
| facebook/opt-125m [max_new_tokens=512, seq_len=512] | 8 | 1 | 1.90 | 1.79 | — | — | - | — | — | - |
| facebook/opt-125m [max_new_tokens=512, seq_len=512] | 16 | 1 | 3.11 | 3.08 | — | — | - | — | — | - |
| facebook/opt-125m [max_new_tokens=512, seq_len=512] | 32 | 1 | 4.20 | 4.69 | — | — | - | — | — | - |
| facebook/opt-125m [max_new_tokens=512, seq_len=512] | 64 | 1 | 5.15 | 6.60 | — | — | - | — | — | - |
| facebook/opt-125m [max_new_tokens=512, seq_len=512] | 128 | 1 | 5.93 | 8.07 | — | — | - | — | — | - |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=128] | 1 | 1 | 0.24 | 0.22 | — | — | - | — | — | - |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=128] | 8 | 1 | 1.88 | 1.64 | — | — | - | — | — | - |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=128] | 16 | 1 | 3.70 | 3.23 | — | — | - | — | — | - |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=128] | 32 | 1 | 6.25 | 6.28 | — | — | - | — | — | - |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=128] | 64 | 1 | 9.61 | 9.25 | — | — | - | — | — | - |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=256] | 1 | 1 | 0.12 | 0.11 | — | — | - | — | — | - |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=256] | 8 | 1 | 0.94 | 0.83 | — | — | - | — | — | - |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=256] | 16 | 1 | 1.78 | 1.65 | — | — | - | — | — | - |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=256] | 32 | 1 | 2.74 | 3.05 | — | — | - | — | — | - |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=256] | 64 | 1 | 3.83 | 3.96 | — | — | - | — | — | - |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=512] | 1 | 1 | 0.06 | 0.06 | — | — | - | — | — | - |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=512] | 8 | 1 | 0.45 | 0.42 | — | — | - | — | — | - |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=512] | 16 | 1 | 0.76 | 0.82 | — | — | - | — | — | - |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=512] | 32 | 1 | 1.04 | 1.25 | — | — | - | — | — | - |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=128] | 1 | 1 | 0.24 | 0.22 | — | — | - | — | — | - |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=128] | 8 | 1 | 1.85 | 1.62 | — | — | - | — | — | - |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=128] | 16 | 1 | 3.55 | 3.15 | — | — | - | — | — | - |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=128] | 32 | 1 | 5.59 | 5.11 | 5.11 | 5.11 ± - | - | 1.094 | 9.4 | 통과 |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=128] | 64 | 1 | 7.69 | 5.94 | — | — | - | — | — | - |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=256] | 1 | 1 | 0.12 | 0.11 | — | — | - | — | — | - |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=256] | 8 | 1 | 0.93 | 0.84 | — | — | - | — | — | - |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=256] | 16 | 1 | 1.72 | 1.65 | — | — | - | — | — | - |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=256] | 32 | 1 | 2.48 | 2.40 | — | — | - | — | — | - |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=512] | 1 | 1 | 0.06 | 0.05 | — | — | - | — | — | - |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=512] | 8 | 1 | 0.44 | 0.41 | — | — | - | — | — | - |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=512] | 16 | 1 | 0.73 | 0.77 | — | — | - | — | — | - |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=512] | 32 | 1 | 0.96 | 1.01 | — | — | - | — | — | - |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=128] | 1 | 1 | 0.24 | 0.22 | — | — | - | — | — | - |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=128] | 8 | 1 | 1.78 | 1.54 | — | — | - | — | — | - |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=128] | 16 | 1 | 3.09 | 2.60 | — | — | - | — | — | - |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=128] | 32 | 1 | 4.20 | 3.02 | — | — | - | — | — | - |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=256] | 1 | 1 | 0.12 | 0.11 | — | — | - | — | — | - |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=256] | 8 | 1 | 0.90 | 0.81 | — | — | - | — | — | - |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=256] | 16 | 1 | 1.51 | 1.32 | — | — | - | — | — | - |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=256] | 32 | 1 | 1.99 | 1.54 | — | — | - | — | — | - |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=512] | 1 | 1 | 0.06 | 0.05 | — | — | - | — | — | - |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=512] | 8 | 1 | 0.42 | 0.41 | — | — | - | — | — | - |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=512] | 16 | 1 | 0.65 | 0.61 | — | — | - | — | — | - |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=128] | 1 | 1 | 0.52 | 0.42 | — | — | - | — | — | - |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=128] | 8 | 1 | 3.93 | 3.16 | — | — | - | — | — | - |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=128] | 16 | 1 | 7.89 | 6.30 | — | — | - | — | — | - |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=128] | 32 | 1 | 15.27 | 12.48 | — | — | - | — | — | - |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=128] | 64 | 1 | 29.98 | 24.79 | — | — | - | — | — | - |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=128] | 128 | 1 | 55.20 | 48.39 | — | — | - | — | — | - |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=256] | 1 | 1 | 0.26 | 0.21 | — | — | - | — | — | - |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=256] | 8 | 1 | 1.95 | 1.60 | — | — | - | — | — | - |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=256] | 16 | 1 | 3.91 | 3.19 | — | — | - | — | — | - |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=256] | 32 | 1 | 7.65 | 6.34 | — | — | - | — | — | - |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=256] | 64 | 1 | 14.65 | 12.51 | — | — | - | — | — | - |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=256] | 128 | 1 | 25.52 | 24.84 | — | — | - | — | — | - |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=512] | 1 | 1 | 0.13 | 0.11 | — | — | - | — | — | - |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=512] | 8 | 1 | 0.97 | 0.79 | — | — | - | — | — | - |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=512] | 16 | 1 | 1.94 | 1.58 | — | — | - | — | — | - |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=512] | 32 | 1 | 3.82 | 3.14 | — | — | - | — | — | - |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=512] | 64 | 1 | 6.64 | 6.24 | — | — | - | — | — | - |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=512] | 128 | 1 | 10.09 | 11.56 | — | — | - | — | — | - |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=128] | 1 | 1 | 0.52 | 0.42 | — | — | - | — | — | - |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=128] | 8 | 1 | 3.96 | 3.12 | — | — | - | — | — | - |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=128] | 16 | 1 | 7.89 | 6.21 | — | — | - | — | — | - |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=128] | 32 | 1 | 15.04 | 12.23 | 12.24 | 12.24 ± - | - | 1.229 | 22.9 | 통과 |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=128] | 64 | 1 | 28.92 | 23.86 | — | — | - | — | — | - |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=128] | 128 | 1 | 49.64 | 45.01 | — | — | - | — | — | - |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=256] | 1 | 1 | 0.26 | 0.21 | — | — | - | — | — | - |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=256] | 8 | 1 | 1.97 | 1.58 | — | — | - | — | — | - |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=256] | 16 | 1 | 3.92 | 3.17 | — | — | - | — | — | - |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=256] | 32 | 1 | 7.58 | 6.27 | — | — | - | — | — | - |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=256] | 64 | 1 | 14.36 | 12.32 | — | — | - | — | — | - |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=256] | 128 | 1 | 23.18 | 23.19 | — | — | - | — | — | - |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=512] | 1 | 1 | 0.13 | 0.11 | — | — | - | — | — | - |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=512] | 8 | 1 | 0.98 | 0.80 | — | — | - | — | — | - |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=512] | 16 | 1 | 1.95 | 1.59 | — | — | - | — | — | - |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=512] | 32 | 1 | 3.79 | 3.14 | — | — | - | — | — | - |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=512] | 64 | 1 | 6.48 | 6.26 | — | — | - | — | — | - |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=512] | 128 | 1 | 9.34 | 10.21 | — | — | - | — | — | - |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=128] | 1 | 1 | 0.52 | 0.42 | — | — | - | — | — | - |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=128] | 8 | 1 | 3.92 | 3.13 | — | — | - | — | — | - |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=128] | 16 | 1 | 7.54 | 6.15 | — | — | - | — | — | - |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=128] | 32 | 1 | 14.26 | 11.77 | — | — | - | — | — | - |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=128] | 64 | 1 | 26.26 | 21.79 | — | — | - | — | — | - |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=128] | 128 | 1 | 38.23 | 30.57 | — | — | - | — | — | - |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=256] | 1 | 1 | 0.26 | 0.21 | — | — | - | — | — | - |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=256] | 8 | 1 | 1.95 | 1.56 | — | — | - | — | — | - |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=256] | 16 | 1 | 3.84 | 3.09 | — | — | - | — | — | - |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=256] | 32 | 1 | 7.35 | 6.03 | — | — | - | — | — | - |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=256] | 64 | 1 | 13.41 | 11.61 | — | — | - | — | — | - |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=256] | 128 | 1 | 18.89 | 15.86 | — | — | - | — | — | - |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=512] | 1 | 1 | 0.13 | 0.11 | — | — | - | — | — | - |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=512] | 8 | 1 | 0.97 | 0.79 | — | — | - | — | — | - |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=512] | 16 | 1 | 1.92 | 1.56 | — | — | - | — | — | - |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=512] | 32 | 1 | 3.66 | 3.08 | — | — | - | — | — | - |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=512] | 64 | 1 | 6.03 | 5.93 | — | — | - | — | — | - |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=512] | 128 | 1 | 8.04 | 7.35 | — | — | - | — | — | - |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=128] | 1 | 1 | 0.98 | 0.77 | — | — | - | — | — | - |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=128] | 8 | 1 | 7.47 | 5.76 | — | — | - | — | — | - |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=128] | 16 | 1 | 14.99 | 11.82 | — | — | - | — | — | - |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=128] | 32 | 1 | 29.80 | 23.32 | — | — | - | — | — | - |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=128] | 64 | 1 | 58.75 | 45.80 | — | — | - | — | — | - |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=128] | 128 | 1 | 113.96 | 90.62 | — | — | - | — | — | - |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=256] | 1 | 1 | 0.49 | 0.39 | — | — | - | — | — | - |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=256] | 8 | 1 | 3.74 | 2.92 | — | — | - | — | — | - |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=256] | 16 | 1 | 7.50 | 5.94 | — | — | - | — | — | - |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=256] | 32 | 1 | 14.92 | 11.81 | — | — | - | — | — | - |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=256] | 64 | 1 | 29.11 | 23.09 | — | — | - | — | — | - |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=256] | 128 | 1 | 54.23 | 45.69 | — | — | - | — | — | - |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=512] | 1 | 1 | 0.25 | 0.19 | — | — | - | — | — | - |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=512] | 8 | 1 | 1.87 | 1.45 | — | — | - | — | — | - |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=512] | 16 | 1 | 3.74 | 2.94 | — | — | - | — | — | - |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=512] | 32 | 1 | 7.46 | 5.85 | — | — | - | — | — | - |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=512] | 64 | 1 | 13.88 | 11.47 | — | — | - | — | — | - |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=512] | 128 | 1 | 23.00 | 22.83 | — | — | - | — | — | - |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=128] | 1 | 1 | 0.98 | 0.78 | — | — | - | — | — | - |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=128] | 8 | 1 | 7.48 | 5.88 | — | — | - | — | — | - |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=128] | 16 | 1 | 14.96 | 11.99 | — | — | - | — | — | - |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=128] | 32 | 1 | 29.49 | 23.71 | 23.63 | 23.63 ± - | - | 1.248 | 24.8 | 통과 |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=128] | 64 | 1 | 57.91 | 45.85 | — | — | - | — | — | - |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=128] | 128 | 1 | 108.24 | 89.03 | — | — | - | — | — | - |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=256] | 1 | 1 | 0.49 | 0.39 | — | — | - | — | — | - |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=256] | 8 | 1 | 3.74 | 2.91 | — | — | - | — | — | - |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=256] | 16 | 1 | 7.48 | 5.91 | — | — | - | — | — | - |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=256] | 32 | 1 | 14.87 | 11.70 | — | — | - | — | — | - |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=256] | 64 | 1 | 28.92 | 22.90 | — | — | - | — | — | - |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=256] | 128 | 1 | 52.02 | 44.90 | — | — | - | — | — | - |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=512] | 1 | 1 | 0.25 | 0.20 | — | — | - | — | — | - |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=512] | 8 | 1 | 1.87 | 1.47 | — | — | - | — | — | - |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=512] | 16 | 1 | 3.74 | 2.99 | — | — | - | — | — | - |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=512] | 32 | 1 | 7.47 | 5.93 | — | — | - | — | — | - |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=512] | 64 | 1 | 13.72 | 11.64 | — | — | - | — | — | - |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=512] | 128 | 1 | 22.07 | 22.84 | — | — | - | — | — | - |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=128] | 1 | 1 | 0.98 | 0.77 | — | — | - | — | — | - |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=128] | 8 | 1 | 7.45 | 5.76 | — | — | - | — | — | - |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=128] | 16 | 1 | 14.70 | 11.63 | — | — | - | — | — | - |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=128] | 32 | 1 | 28.72 | 22.66 | — | — | - | — | — | - |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=128] | 64 | 1 | 53.89 | 43.17 | — | — | - | — | — | - |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=128] | 128 | 1 | 89.17 | 79.22 | — | — | - | — | — | - |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=256] | 1 | 1 | 0.49 | 0.39 | — | — | - | — | — | - |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=256] | 8 | 1 | 3.73 | 2.91 | — | — | - | — | — | - |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=256] | 16 | 1 | 7.42 | 5.92 | — | — | - | — | — | - |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=256] | 32 | 1 | 14.67 | 11.60 | — | — | - | — | — | - |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=256] | 64 | 1 | 27.32 | 22.43 | — | — | - | — | — | - |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=256] | 128 | 1 | 44.01 | 42.06 | — | — | - | — | — | - |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=512] | 1 | 1 | 0.25 | 0.19 | — | — | - | — | — | - |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=512] | 8 | 1 | 1.87 | 1.45 | — | — | - | — | — | - |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=512] | 16 | 1 | 3.73 | 2.94 | — | — | - | — | — | - |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=512] | 32 | 1 | 7.42 | 5.81 | — | — | - | — | — | - |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=512] | 64 | 1 | 13.02 | 11.28 | — | — | - | — | — | - |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=512] | 128 | 1 | 19.29 | 19.96 | — | — | - | — | — | - |
| google/mobilenet_v2_1.0_224 [resolution=128] | 1 | 1 | — | 132.07 | — | — | - | — | — | - |
| google/mobilenet_v2_1.0_224 [resolution=128] | 8 | 1 | — | 1083.10 | — | — | - | — | — | - |
| google/mobilenet_v2_1.0_224 [resolution=128] | 16 | 1 | — | 2146.63 | — | — | - | — | — | - |
| google/mobilenet_v2_1.0_224 [resolution=128] | 32 | 1 | — | 4248.57 | — | — | - | — | — | - |
| google/mobilenet_v2_1.0_224 [resolution=128] | 64 | 1 | — | 8630.45 | — | — | - | — | — | - |
| google/mobilenet_v2_1.0_224 [resolution=128] | 128 | 1 | — | 9439.76 | — | — | - | — | — | - |
| google/mobilenet_v2_1.0_224 [resolution=224] | 1 | 1 | — | 132.43 | — | — | - | — | — | - |
| google/mobilenet_v2_1.0_224 [resolution=224] | 8 | 1 | — | 1050.78 | — | — | - | — | — | - |
| google/mobilenet_v2_1.0_224 [resolution=224] | 16 | 1 | — | 2122.55 | — | — | - | — | — | - |
| google/mobilenet_v2_1.0_224 [resolution=224] | 32 | 1 | — | 3180.10 | 3190.74 | 3190.74 ± - | - | — | — | 통과 |
| google/mobilenet_v2_1.0_224 [resolution=224] | 64 | 1 | — | 3274.56 | — | — | - | — | — | - |
| google/mobilenet_v2_1.0_224 [resolution=224] | 128 | 1 | — | 3318.25 | — | — | - | — | — | - |
| google/mobilenet_v2_1.0_224 [resolution=256] | 1 | 1 | — | 132.30 | — | — | - | — | — | - |
| google/mobilenet_v2_1.0_224 [resolution=256] | 8 | 1 | — | 1071.83 | — | — | - | — | — | - |
| google/mobilenet_v2_1.0_224 [resolution=256] | 16 | 1 | — | 2144.43 | — | — | - | — | — | - |
| google/mobilenet_v2_1.0_224 [resolution=256] | 32 | 1 | — | 2532.98 | — | — | - | — | — | - |
| google/mobilenet_v2_1.0_224 [resolution=256] | 64 | 1 | — | 2615.75 | — | — | - | — | — | - |
| google/mobilenet_v2_1.0_224 [resolution=256] | 128 | 1 | — | 2658.18 | — | — | - | — | — | - |
| google/mobilenet_v2_1.0_224 [resolution=512] | 1 | 1 | — | 130.50 | — | — | - | — | — | - |
| google/mobilenet_v2_1.0_224 [resolution=512] | 8 | 1 | — | 642.75 | — | — | - | — | — | - |
| google/mobilenet_v2_1.0_224 [resolution=512] | 16 | 1 | — | 666.35 | — | — | - | — | — | - |
| google/mobilenet_v2_1.0_224 [resolution=512] | 32 | 1 | — | 681.66 | — | — | - | — | — | - |
| google/mobilenet_v2_1.0_224 [resolution=512] | 64 | 1 | — | 690.24 | — | — | - | — | — | - |
| google/mobilenet_v2_1.0_224 [resolution=512] | 128 | 1 | — | 695.74 | — | — | - | — | — | - |
| google/vit-large-patch16-224 | 1 | 1 | 85.24 | 95.56 | — | — | - | — | — | - |
| google/vit-large-patch16-224 | 8 | 1 | 299.11 | 319.20 | — | — | - | — | — | - |
| google/vit-large-patch16-224 | 16 | 1 | 348.39 | 362.13 | — | — | - | — | — | - |
| google/vit-large-patch16-224 | 32 | 1 | 375.74 | 385.77 | 386.02 | 386.02 ± - | - | 0.973 | 2.7 | 통과 |
| google/vit-large-patch16-224 | 64 | 1 | 388.78 | 415.61 | — | — | - | — | — | - |
| google/vit-large-patch16-224 | 128 | 1 | 399.68 | 418.03 | — | — | - | — | — | - |
| microsoft/resnet-18 [resolution=128] | 1 | 1 | 474.42 | 370.05 | — | — | - | — | — | - |
| microsoft/resnet-18 [resolution=128] | 8 | 1 | 3797.75 | 2790.58 | — | — | - | — | — | - |
| microsoft/resnet-18 [resolution=128] | 16 | 1 | 7384.94 | 5791.94 | — | — | - | — | — | - |
| microsoft/resnet-18 [resolution=128] | 32 | 1 | 10607.79 | 11146.99 | — | — | - | — | — | - |
| microsoft/resnet-18 [resolution=128] | 64 | 1 | 13304.77 | 13914.07 | — | — | - | — | — | - |
| microsoft/resnet-18 [resolution=128] | 128 | 1 | 14946.60 | 15207.61 | — | — | - | — | — | - |
| microsoft/resnet-18 [resolution=224] | 1 | 1 | 474.66 | 353.64 | — | — | - | — | — | - |
| microsoft/resnet-18 [resolution=224] | 8 | 1 | 3059.05 | 2841.65 | — | — | - | — | — | - |
| microsoft/resnet-18 [resolution=224] | 16 | 1 | 4073.03 | 4537.97 | — | — | - | — | — | - |
| microsoft/resnet-18 [resolution=224] | 32 | 1 | 4586.65 | 4890.89 | 4928.73 | 4928.73 ± - | - | 0.931 | 6.9 | 통과 |
| microsoft/resnet-18 [resolution=224] | 64 | 1 | 5068.76 | 5128.32 | — | — | - | — | — | - |
| microsoft/resnet-18 [resolution=224] | 128 | 1 | 5375.62 | 5400.13 | — | — | - | — | — | - |
| microsoft/resnet-18 [resolution=256] | 1 | 1 | 474.69 | 355.84 | — | — | - | — | — | - |
| microsoft/resnet-18 [resolution=256] | 8 | 1 | 2634.68 | 2913.54 | — | — | - | — | — | - |
| microsoft/resnet-18 [resolution=256] | 16 | 1 | 3326.51 | 3643.34 | — | — | - | — | — | - |
| microsoft/resnet-18 [resolution=256] | 32 | 1 | 3743.18 | 3787.82 | — | — | - | — | — | - |
| microsoft/resnet-18 [resolution=256] | 64 | 1 | 4001.70 | 3990.49 | — | — | - | — | — | - |
| microsoft/resnet-18 [resolution=256] | 128 | 1 | 4213.02 | 4156.84 | — | — | - | — | — | - |
| microsoft/resnet-18 [resolution=512] | 1 | 1 | 454.75 | 363.65 | — | — | - | — | — | - |
| microsoft/resnet-18 [resolution=512] | 8 | 1 | 927.68 | 974.25 | — | — | - | — | — | - |
| microsoft/resnet-18 [resolution=512] | 16 | 1 | 994.77 | 1023.68 | — | — | - | — | — | - |
| microsoft/resnet-18 [resolution=512] | 32 | 1 | 1050.66 | 1048.71 | — | — | - | — | — | - |
| microsoft/resnet-18 [resolution=512] | 64 | 1 | 1073.31 | 1056.99 | — | — | - | — | — | - |
| microsoft/resnet-18 [resolution=512] | 128 | 1 | 1082.65 | 1067.70 | — | — | - | — | — | - |
| microsoft/resnet-50 [resolution=128] | 1 | 1 | 186.83 | 152.63 | — | — | - | — | — | - |
| microsoft/resnet-50 [resolution=128] | 8 | 1 | 1494.07 | 1241.68 | — | — | - | — | — | - |
| microsoft/resnet-50 [resolution=128] | 16 | 1 | 2987.12 | 2463.43 | — | — | - | — | — | - |
| microsoft/resnet-50 [resolution=128] | 32 | 1 | 4483.21 | 4636.93 | — | — | - | — | — | - |
| microsoft/resnet-50 [resolution=128] | 64 | 1 | 5318.57 | 5275.62 | — | — | - | — | — | - |
| microsoft/resnet-50 [resolution=128] | 128 | 1 | 5792.69 | 5489.86 | — | — | - | — | — | - |
| microsoft/resnet-50 [resolution=224] | 1 | 1 | 186.83 | 152.09 | — | — | - | — | — | - |
| microsoft/resnet-50 [resolution=224] | 8 | 1 | 1307.30 | 1237.47 | — | — | - | — | — | - |
| microsoft/resnet-50 [resolution=224] | 16 | 1 | 1639.78 | 1697.10 | — | — | - | — | — | - |
| microsoft/resnet-50 [resolution=224] | 32 | 1 | 1822.55 | 1799.37 | 1804.26 | 1804.26 ± - | - | 1.010 | 1.0 | 통과 |
| microsoft/resnet-50 [resolution=224] | 64 | 1 | 1945.04 | 1876.93 | — | — | - | — | — | - |
| microsoft/resnet-50 [resolution=224] | 128 | 1 | 2029.01 | 1943.17 | — | — | - | — | — | - |
| microsoft/resnet-50 [resolution=256] | 1 | 1 | 186.83 | 153.10 | — | — | - | — | — | - |
| microsoft/resnet-50 [resolution=256] | 8 | 1 | 1116.12 | 1241.34 | — | — | - | — | — | - |
| microsoft/resnet-50 [resolution=256] | 16 | 1 | 1329.68 | 1404.06 | — | — | - | — | — | - |
| microsoft/resnet-50 [resolution=256] | 32 | 1 | 1450.86 | 1449.19 | — | — | - | — | — | - |
| microsoft/resnet-50 [resolution=256] | 64 | 1 | 1526.74 | 1509.92 | — | — | - | — | — | - |
| microsoft/resnet-50 [resolution=256] | 128 | 1 | 1570.56 | 1551.74 | — | — | - | — | — | - |
| microsoft/resnet-50 [resolution=512] | 1 | 1 | 186.83 | 153.81 | — | — | - | — | — | - |
| microsoft/resnet-50 [resolution=512] | 8 | 1 | 360.48 | 365.51 | — | — | - | — | — | - |
| microsoft/resnet-50 [resolution=512] | 16 | 1 | 380.73 | 380.48 | — | — | - | — | — | - |
| microsoft/resnet-50 [resolution=512] | 32 | 1 | 392.52 | 388.74 | — | — | - | — | — | - |
| microsoft/resnet-50 [resolution=512] | 64 | 1 | 398.97 | 393.74 | — | — | - | — | — | - |
| microsoft/resnet-50 [resolution=512] | 128 | 1 | 402.37 | 398.81 | — | — | - | — | — | - |
| openai-community/gpt2 [max_new_tokens=128, seq_len=128] | 1 | 1 | 1.23 | 1.08 | — | — | - | — | — | - |
| openai-community/gpt2 [max_new_tokens=128, seq_len=128] | 8 | 1 | 9.37 | 8.58 | — | — | - | — | — | - |
| openai-community/gpt2 [max_new_tokens=128, seq_len=128] | 16 | 1 | 18.49 | 16.94 | — | — | - | — | — | - |
| openai-community/gpt2 [max_new_tokens=128, seq_len=128] | 32 | 1 | 35.20 | 32.47 | — | — | - | — | — | - |
| openai-community/gpt2 [max_new_tokens=128, seq_len=128] | 64 | 1 | 57.86 | 63.14 | — | — | - | — | — | - |
| openai-community/gpt2 [max_new_tokens=128, seq_len=128] | 128 | 1 | 83.27 | 88.17 | — | — | - | — | — | - |
| openai-community/gpt2 [max_new_tokens=128, seq_len=256] | 1 | 1 | 1.24 | 1.06 | — | — | - | — | — | - |
| openai-community/gpt2 [max_new_tokens=128, seq_len=256] | 8 | 1 | 9.33 | 8.40 | — | — | - | — | — | - |
| openai-community/gpt2 [max_new_tokens=128, seq_len=256] | 16 | 1 | 17.86 | 16.80 | — | — | - | — | — | - |
| openai-community/gpt2 [max_new_tokens=128, seq_len=256] | 32 | 1 | 31.36 | 31.17 | 31.41 | 31.41 ± - | - | 0.998 | 0.2 | 통과 |
| openai-community/gpt2 [max_new_tokens=128, seq_len=256] | 64 | 1 | 42.77 | 53.81 | — | — | - | — | — | - |
| openai-community/gpt2 [max_new_tokens=128, seq_len=256] | 128 | 1 | 52.93 | 59.09 | — | — | - | — | — | - |
| openai-community/gpt2 [max_new_tokens=128, seq_len=512] | 1 | 1 | 155.87 | 1.07 | — | — | - | — | — | - |
| openai-community/gpt2 [max_new_tokens=128, seq_len=512] | 8 | 1 | 268.26 | 8.13 | — | — | - | — | — | - |
| openai-community/gpt2 [max_new_tokens=128, seq_len=512] | 16 | 1 | 282.35 | 16.20 | — | — | - | — | — | - |
| openai-community/gpt2 [max_new_tokens=128, seq_len=512] | 32 | 1 | 294.02 | 29.08 | — | — | - | — | — | - |
| openai-community/gpt2 [max_new_tokens=128, seq_len=512] | 64 | 1 | 293.98 | 33.54 | — | — | - | — | — | - |
| openai-community/gpt2 [max_new_tokens=128, seq_len=512] | 128 | 1 | 294.22 | 35.42 | — | — | - | — | — | - |
| openai-community/gpt2 [max_new_tokens=256, seq_len=128] | 1 | 1 | 0.62 | 0.54 | — | — | - | — | — | - |
| openai-community/gpt2 [max_new_tokens=256, seq_len=128] | 8 | 1 | 4.69 | 4.35 | — | — | - | — | — | - |
| openai-community/gpt2 [max_new_tokens=256, seq_len=128] | 16 | 1 | 9.19 | 8.65 | — | — | - | — | — | - |
| openai-community/gpt2 [max_new_tokens=256, seq_len=128] | 32 | 1 | 17.00 | 16.59 | — | — | - | — | — | - |
| openai-community/gpt2 [max_new_tokens=256, seq_len=128] | 64 | 1 | 25.57 | 31.15 | — | — | - | — | — | - |
| openai-community/gpt2 [max_new_tokens=256, seq_len=128] | 128 | 1 | 34.11 | 38.14 | — | — | - | — | — | - |
| openai-community/gpt2 [max_new_tokens=256, seq_len=256] | 1 | 1 | 0.62 | 0.54 | — | — | - | — | — | - |
| openai-community/gpt2 [max_new_tokens=256, seq_len=256] | 8 | 1 | 4.69 | 4.30 | — | — | - | — | — | - |
| openai-community/gpt2 [max_new_tokens=256, seq_len=256] | 16 | 1 | 8.96 | 8.51 | — | — | - | — | — | - |
| openai-community/gpt2 [max_new_tokens=256, seq_len=256] | 32 | 1 | 15.43 | 16.20 | — | — | - | — | — | - |
| openai-community/gpt2 [max_new_tokens=256, seq_len=256] | 64 | 1 | 19.85 | 25.23 | — | — | - | — | — | - |
| openai-community/gpt2 [max_new_tokens=256, seq_len=256] | 128 | 1 | 23.73 | 27.49 | — | — | - | — | — | - |
| openai-community/gpt2 [max_new_tokens=256, seq_len=512] | 1 | 1 | 155.87 | 0.54 | — | — | - | — | — | - |
| openai-community/gpt2 [max_new_tokens=256, seq_len=512] | 8 | 1 | 268.26 | 4.17 | — | — | - | — | — | - |
| openai-community/gpt2 [max_new_tokens=256, seq_len=512] | 16 | 1 | 282.35 | 8.37 | — | — | - | — | — | - |
| openai-community/gpt2 [max_new_tokens=256, seq_len=512] | 32 | 1 | 294.02 | 14.68 | — | — | - | — | — | - |
| openai-community/gpt2 [max_new_tokens=256, seq_len=512] | 64 | 1 | 293.98 | 16.66 | — | — | - | — | — | - |
| openai-community/gpt2 [max_new_tokens=256, seq_len=512] | 128 | 1 | 294.22 | 17.54 | — | — | - | — | — | - |
| openai-community/gpt2 [max_new_tokens=512, seq_len=128] | 1 | 1 | 219.02 | 0.27 | — | — | - | — | — | - |
| openai-community/gpt2 [max_new_tokens=512, seq_len=128] | 8 | 1 | 856.45 | 2.18 | — | — | - | — | — | - |
| openai-community/gpt2 [max_new_tokens=512, seq_len=128] | 16 | 1 | 1047.16 | 4.36 | — | — | - | — | — | - |
| openai-community/gpt2 [max_new_tokens=512, seq_len=128] | 32 | 1 | 1124.42 | 8.38 | — | — | - | — | — | - |
| openai-community/gpt2 [max_new_tokens=512, seq_len=128] | 64 | 1 | 1178.93 | 12.69 | — | — | - | — | — | - |
| openai-community/gpt2 [max_new_tokens=512, seq_len=128] | 128 | 1 | 1228.05 | 14.33 | — | — | - | — | — | - |
| openai-community/gpt2 [max_new_tokens=512, seq_len=256] | 1 | 1 | 210.18 | 0.27 | — | — | - | — | — | - |
| openai-community/gpt2 [max_new_tokens=512, seq_len=256] | 8 | 1 | 516.67 | 2.15 | — | — | - | — | — | - |
| openai-community/gpt2 [max_new_tokens=512, seq_len=256] | 16 | 1 | 556.75 | 4.31 | — | — | - | — | — | - |
| openai-community/gpt2 [max_new_tokens=512, seq_len=256] | 32 | 1 | 586.23 | 7.99 | — | — | - | — | — | - |
| openai-community/gpt2 [max_new_tokens=512, seq_len=256] | 64 | 1 | 609.65 | 10.47 | — | — | - | — | — | - |
| openai-community/gpt2 [max_new_tokens=512, seq_len=256] | 128 | 1 | 613.76 | 11.20 | — | — | - | — | — | - |
| openai-community/gpt2 [max_new_tokens=512, seq_len=512] | 1 | 1 | 155.87 | 0.27 | — | — | - | — | — | - |
| openai-community/gpt2 [max_new_tokens=512, seq_len=512] | 8 | 1 | 268.26 | 2.11 | — | — | - | — | — | - |
| openai-community/gpt2 [max_new_tokens=512, seq_len=512] | 16 | 1 | 282.35 | 4.28 | — | — | - | — | — | - |
| openai-community/gpt2 [max_new_tokens=512, seq_len=512] | 32 | 1 | 294.02 | 6.69 | — | — | - | — | — | - |
| openai-community/gpt2 [max_new_tokens=512, seq_len=512] | 64 | 1 | 293.98 | 7.45 | — | — | - | — | — | - |
| openai-community/gpt2 [max_new_tokens=512, seq_len=512] | 128 | 1 | 294.22 | 7.77 | — | — | - | — | — | - |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=128] | 1 | 1 | 0.81 | 0.59 | — | — | - | — | — | - |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=128] | 8 | 1 | 6.03 | 4.65 | — | — | - | — | — | - |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=128] | 16 | 1 | 11.43 | 9.17 | — | — | - | — | — | - |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=128] | 32 | 1 | 20.14 | 17.33 | — | — | - | — | — | - |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=128] | 64 | 1 | 29.07 | 31.62 | — | — | - | — | — | - |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=128] | 128 | 1 | 33.78 | 35.85 | — | — | - | — | — | - |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=256] | 1 | 1 | 0.81 | 0.57 | — | — | - | — | — | - |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=256] | 8 | 1 | 5.93 | 4.55 | — | — | - | — | — | - |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=256] | 16 | 1 | 10.49 | 8.89 | — | — | - | — | — | - |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=256] | 32 | 1 | 15.36 | 16.44 | 16.41 | 16.41 ± - | - | 0.936 | 6.4 | 통과 |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=256] | 64 | 1 | 18.73 | 21.94 | — | — | - | — | — | - |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=256] | 128 | 1 | 21.04 | 23.45 | — | — | - | — | — | - |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=512] | 1 | 1 | 61.35 | 0.58 | — | — | - | — | — | - |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=512] | 8 | 1 | 93.59 | 4.46 | — | — | - | — | — | - |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=512] | 16 | 1 | 96.92 | 8.49 | — | — | - | — | — | - |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=512] | 32 | 1 | 98.63 | 12.06 | — | — | - | — | — | - |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=512] | 64 | 1 | 98.99 | 13.31 | — | — | - | — | — | - |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=128] | 1 | 1 | 0.41 | 0.30 | — | — | - | — | — | - |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=128] | 8 | 1 | 3.02 | 2.36 | — | — | - | — | — | - |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=128] | 16 | 1 | 5.57 | 4.68 | — | — | - | — | — | - |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=128] | 32 | 1 | 9.00 | 8.86 | — | — | - | — | — | - |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=128] | 64 | 1 | 11.91 | 13.89 | — | — | - | — | — | - |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=128] | 128 | 1 | 13.65 | 15.30 | — | — | - | — | — | - |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=256] | 1 | 1 | 0.41 | 0.29 | — | — | - | — | — | - |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=256] | 8 | 1 | 2.99 | 2.31 | — | — | - | — | — | - |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=256] | 16 | 1 | 5.18 | 4.56 | — | — | - | — | — | - |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=256] | 32 | 1 | 7.16 | 8.28 | — | — | - | — | — | - |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=256] | 64 | 1 | 8.36 | 10.20 | — | — | - | — | — | - |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=256] | 128 | 1 | 9.36 | 10.82 | — | — | - | — | — | - |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=512] | 1 | 1 | 61.35 | 0.29 | — | — | - | — | — | - |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=512] | 8 | 1 | 93.59 | 2.28 | — | — | - | — | — | - |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=512] | 16 | 1 | 96.92 | 4.44 | — | — | - | — | — | - |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=512] | 32 | 1 | 98.63 | 5.96 | — | — | - | — | — | - |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=512] | 64 | 1 | 98.99 | 6.57 | — | — | - | — | — | - |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=128] | 1 | 1 | 109.18 | 0.14 | — | — | - | — | — | - |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=128] | 8 | 1 | 324.03 | 1.16 | — | — | - | — | — | - |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=128] | 16 | 1 | 364.29 | 2.31 | — | — | - | — | — | - |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=128] | 32 | 1 | 387.82 | 4.05 | — | — | - | — | — | - |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=128] | 64 | 1 | 403.20 | 5.28 | — | — | - | — | — | - |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=128] | 128 | 1 | 410.79 | 5.64 | — | — | - | — | — | - |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=256] | 1 | 1 | 95.75 | 0.15 | — | — | - | — | — | - |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=256] | 8 | 1 | 181.46 | 1.18 | — | — | - | — | — | - |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=256] | 16 | 1 | 192.35 | 2.32 | — | — | - | — | — | - |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=256] | 32 | 1 | 200.40 | 3.60 | — | — | - | — | — | - |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=256] | 64 | 1 | 204.24 | 4.17 | — | — | - | — | — | - |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=256] | 128 | 1 | 205.35 | 4.35 | — | — | - | — | — | - |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=512] | 1 | 1 | 61.35 | 0.15 | — | — | - | — | — | - |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=512] | 8 | 1 | 93.59 | 1.16 | — | — | - | — | — | - |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=512] | 16 | 1 | 96.92 | 2.14 | — | — | - | — | — | - |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=512] | 32 | 1 | 98.63 | 2.67 | — | — | - | — | — | - |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=512] | 64 | 1 | 98.99 | 2.92 | — | — | - | — | — | - |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=128] | 1 | 1 | 0.33 | 0.31 | — | — | - | — | — | - |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=128] | 8 | 1 | 2.48 | 2.38 | — | — | - | — | — | - |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=128] | 16 | 1 | 4.63 | 4.70 | — | — | - | — | — | - |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=128] | 32 | 1 | 7.85 | 8.31 | — | — | - | — | — | - |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=128] | 64 | 1 | 10.51 | 10.40 | — | — | - | — | — | - |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=256] | 1 | 1 | 0.33 | 0.31 | — | — | - | — | — | - |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=256] | 8 | 1 | 2.43 | 2.34 | — | — | - | — | — | - |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=256] | 16 | 1 | 4.09 | 4.49 | — | — | - | — | — | - |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=256] | 32 | 1 | 5.57 | 6.13 | 6.13 | 6.13 ± - | - | 0.909 | 9.1 | 통과 |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=256] | 64 | 1 | 6.58 | 6.97 | — | — | - | — | — | - |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=512] | 1 | 1 | 17.74 | 0.31 | — | — | - | — | — | - |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=512] | 8 | 1 | 25.32 | 2.23 | — | — | - | — | — | - |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=512] | 16 | 1 | 25.39 | 3.20 | — | — | - | — | — | - |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=512] | 32 | 1 | 25.29 | 3.87 | — | — | - | — | — | - |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=128] | 1 | 1 | 0.17 | 0.15 | — | — | - | — | — | - |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=128] | 8 | 1 | 1.24 | 1.20 | — | — | - | — | — | - |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=128] | 16 | 1 | 2.22 | 2.38 | — | — | - | — | — | - |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=128] | 32 | 1 | 3.38 | 3.79 | — | — | - | — | — | - |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=128] | 64 | 1 | 4.24 | 4.54 | — | — | - | — | — | - |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=256] | 1 | 1 | 0.17 | 0.16 | — | — | - | — | — | - |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=256] | 8 | 1 | 1.23 | 1.21 | — | — | - | — | — | - |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=256] | 16 | 1 | 2.00 | 2.17 | — | — | - | — | — | - |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=256] | 32 | 1 | 2.55 | 2.90 | — | — | - | — | — | - |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=512] | 1 | 1 | 17.74 | 0.16 | — | — | - | — | — | - |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=512] | 8 | 1 | 25.32 | 1.17 | — | — | - | — | — | - |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=512] | 16 | 1 | 25.39 | 1.60 | — | — | - | — | — | - |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=512] | 32 | 1 | 25.29 | 1.93 | — | — | - | — | — | - |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=128] | 1 | 1 | 44.75 | 0.08 | — | — | - | — | — | - |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=128] | 8 | 1 | 91.01 | 0.61 | — | — | - | — | — | - |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=128] | 16 | 1 | 99.38 | 1.08 | — | — | - | — | — | - |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=128] | 32 | 1 | 103.26 | 1.50 | — | — | - | — | — | - |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=256] | 1 | 1 | 32.27 | 0.08 | — | — | - | — | — | - |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=256] | 8 | 1 | 49.64 | 0.61 | — | — | - | — | — | - |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=256] | 16 | 1 | 51.78 | 0.96 | — | — | - | — | — | - |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=256] | 32 | 1 | 51.73 | 1.22 | — | — | - | — | — | - |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=512] | 1 | 1 | 17.74 | 0.08 | — | — | - | — | — | - |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=512] | 8 | 1 | 25.32 | 0.56 | — | — | - | — | — | - |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=512] | 16 | 1 | 25.39 | 0.73 | — | — | - | — | — | - |

요약 [Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=128]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +8.9% / MPE -8.9% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=256]]: 오차율(|P−C|/C) 평균 ± 표준편차 13.3% ± - (n=1 조건)
      예측 vs A → MAPE +8.4% / MPE -8.3% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 -13.3% 낮다
요약 [Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=512]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +8.8% / MPE -7.2% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=128]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +9.0% / MPE -9.0% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=256]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +8.5% / MPE -7.1% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=512]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +9.5% / MPE -6.0% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=128]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +8.9% / MPE -7.1% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=256]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +9.2% / MPE -5.7% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=512]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +10.5% / MPE -5.0% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=128]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +11.2% / MPE -10.8% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=256]]: 오차율(|P−C|/C) 평균 ± 표준편차 17.5% ± - (n=1 조건)
      예측 vs A → MAPE +10.6% / MPE -8.6% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 -17.5% 낮다
요약 [TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=512]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +9.6% / MPE -7.4% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=128]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +11.2% / MPE -8.9% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=256]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +11.1% / MPE -7.0% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=512]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +11.4% / MPE -4.5% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=128]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +10.5% / MPE -5.2% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=256]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +11.5% / MPE -3.1% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=512]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +13.3% / MPE -2.0% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [facebook/opt-125m [max_new_tokens=128, seq_len=128]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +9.2% / MPE +5.7% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [facebook/opt-125m [max_new_tokens=128, seq_len=256]]: 오차율(|P−C|/C) 평균 ± 표준편차 5.1% ± - (n=1 조건)
      예측 vs A → MAPE +10.1% / MPE +2.5% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 +5.1% 높다
요약 [facebook/opt-125m [max_new_tokens=128, seq_len=512]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +11.9% / MPE -2.1% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [facebook/opt-125m [max_new_tokens=256, seq_len=128]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +9.9% / MPE +4.5% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [facebook/opt-125m [max_new_tokens=256, seq_len=256]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +11.0% / MPE +0.5% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [facebook/opt-125m [max_new_tokens=256, seq_len=512]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +12.4% / MPE -4.7% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [facebook/opt-125m [max_new_tokens=512, seq_len=128]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +11.1% / MPE +0.5% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [facebook/opt-125m [max_new_tokens=512, seq_len=256]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +12.3% / MPE -1.9% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [facebook/opt-125m [max_new_tokens=512, seq_len=512]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +13.1% / MPE -6.6% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=128]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +9.1% / MPE +8.9% (n=5/5)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=256]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +8.9% / MPE +3.5% (n=5/5)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=512]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +10.5% / MPE -1.8% (n=4/4)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=128]]: 오차율(|P−C|/C) 평균 ± 표준편차 9.4% ± - (n=1 조건)
      예측 vs A → MAPE +15.6% / MPE +15.6% (n=5/5)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 +9.4% 높다
요약 [google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=256]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +6.7% / MPE +6.7% (n=4/4)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=512]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +7.0% / MPE +1.9% (n=4/4)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=128]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +20.7% / MPE +20.7% (n=4/4)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=256]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +16.1% / MPE +16.1% (n=4/4)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=512]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +6.4% / MPE +6.4% (n=3/3)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [google-t5/t5-base [encoder_seq_len=128, max_new_tokens=128]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +21.7% / MPE +21.7% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [google-t5/t5-base [encoder_seq_len=128, max_new_tokens=256]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +17.8% / MPE +17.8% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [google-t5/t5-base [encoder_seq_len=128, max_new_tokens=512]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +18.2% / MPE +13.9% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [google-t5/t5-base [encoder_seq_len=256, max_new_tokens=128]]: 오차율(|P−C|/C) 평균 ± 표준편차 22.9% ± - (n=1 조건)
      예측 vs A → MAPE +22.1% / MPE +22.1% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 +22.9% 높다
요약 [google-t5/t5-base [encoder_seq_len=256, max_new_tokens=256]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +18.2% / MPE +18.2% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [google-t5/t5-base [encoder_seq_len=256, max_new_tokens=512]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +17.0% / MPE +14.2% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [google-t5/t5-base [encoder_seq_len=512, max_new_tokens=128]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +22.9% / MPE +22.9% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [google-t5/t5-base [encoder_seq_len=512, max_new_tokens=256]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +21.5% / MPE +21.5% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [google-t5/t5-base [encoder_seq_len=512, max_new_tokens=512]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +16.8% / MPE +16.8% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [google-t5/t5-small [encoder_seq_len=128, max_new_tokens=128]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +27.8% / MPE +27.8% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [google-t5/t5-small [encoder_seq_len=128, max_new_tokens=256]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +25.4% / MPE +25.4% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [google-t5/t5-small [encoder_seq_len=128, max_new_tokens=512]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +22.3% / MPE +22.3% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [google-t5/t5-small [encoder_seq_len=256, max_new_tokens=128]]: 오차율(|P−C|/C) 평균 ± 표준편차 24.8% ± - (n=1 조건)
      예측 vs A → MAPE +25.0% / MPE +25.0% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 +24.8% 높다
요약 [google-t5/t5-small [encoder_seq_len=256, max_new_tokens=256]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +25.2% / MPE +25.2% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [google-t5/t5-small [encoder_seq_len=256, max_new_tokens=512]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +20.9% / MPE +19.8% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [google-t5/t5-small [encoder_seq_len=512, max_new_tokens=128]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +24.5% / MPE +24.5% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [google-t5/t5-small [encoder_seq_len=512, max_new_tokens=256]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +22.2% / MPE +22.2% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [google-t5/t5-small [encoder_seq_len=512, max_new_tokens=512]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +21.8% / MPE +20.7% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [google/mobilenet_v2_1.0_224 [resolution=128]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE — / MPE — (n=0/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [google/mobilenet_v2_1.0_224 [resolution=224]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE — / MPE — (n=0/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [google/mobilenet_v2_1.0_224 [resolution=256]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE — / MPE — (n=0/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [google/mobilenet_v2_1.0_224 [resolution=512]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE — / MPE — (n=0/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [google/vit-large-patch16-224]: 오차율(|P−C|/C) 평균 ± 표준편차 2.7% ± - (n=1 조건)
      예측 vs A → MAPE +5.7% / MPE -5.7% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 -2.7% 낮다
요약 [microsoft/resnet-18 [resolution=128]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +17.1% / MPE +13.5% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [microsoft/resnet-18 [resolution=224]]: 오차율(|P−C|/C) 평균 ± 표준편차 6.9% ± - (n=1 조건)
      예측 vs A → MAPE +10.0% / MPE +4.0% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 -6.9% 낮다
요약 [microsoft/resnet-18 [resolution=256]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +9.1% / MPE +2.6% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [microsoft/resnet-18 [resolution=512]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +6.0% / MPE +3.4% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [microsoft/resnet-50 [resolution=128]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +12.3% / MPE +11.2% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [microsoft/resnet-50 [resolution=224]]: 오차율(|P−C|/C) 평균 ± 표준편차 1.0% ± - (n=1 조건)
      예측 vs A → MAPE +6.9% / MPE +5.7% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 +1.0% 높다
요약 [microsoft/resnet-50 [resolution=256]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +6.6% / MPE +1.5% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [microsoft/resnet-50 [resolution=512]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +4.3% / MPE +3.9% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [openai-community/gpt2 [max_new_tokens=128, seq_len=128]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +9.1% / MPE +4.5% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [openai-community/gpt2 [max_new_tokens=128, seq_len=256]]: 오차율(|P−C|/C) 평균 ± 표준편차 0.2% ± - (n=1 조건)
      예측 vs A → MAPE +11.0% / MPE +0.7% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 -0.2% 낮다
요약 [openai-community/gpt2 [max_new_tokens=128, seq_len=512]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE — / MPE — (n=0/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [openai-community/gpt2 [max_new_tokens=256, seq_len=128]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +9.7% / MPE +0.3% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [openai-community/gpt2 [max_new_tokens=256, seq_len=256]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +11.5% / MPE -1.7% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [openai-community/gpt2 [max_new_tokens=256, seq_len=512]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE — / MPE — (n=0/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [openai-community/gpt2 [max_new_tokens=512, seq_len=128]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE — / MPE — (n=0/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [openai-community/gpt2 [max_new_tokens=512, seq_len=256]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE — / MPE — (n=0/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [openai-community/gpt2 [max_new_tokens=512, seq_len=512]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE — / MPE — (n=0/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [openai-community/gpt2-medium [max_new_tokens=128, seq_len=128]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +20.4% / MPE +15.8% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [openai-community/gpt2-medium [max_new_tokens=128, seq_len=256]]: 오차율(|P−C|/C) 평균 ± 표준편차 6.4% ± - (n=1 조건)
      예측 vs A → MAPE +20.3% / MPE +9.8% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 -6.4% 낮다
요약 [openai-community/gpt2-medium [max_new_tokens=128, seq_len=512]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE — / MPE — (n=0/5)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [openai-community/gpt2-medium [max_new_tokens=256, seq_len=128]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +18.5% / MPE +10.2% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [openai-community/gpt2-medium [max_new_tokens=256, seq_len=256]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +21.6% / MPE +6.5% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [openai-community/gpt2-medium [max_new_tokens=256, seq_len=512]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE — / MPE — (n=0/5)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [openai-community/gpt2-medium [max_new_tokens=512, seq_len=128]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE — / MPE — (n=0/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [openai-community/gpt2-medium [max_new_tokens=512, seq_len=256]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE — / MPE — (n=0/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [openai-community/gpt2-medium [max_new_tokens=512, seq_len=512]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE — / MPE — (n=0/5)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [openai-community/gpt2-xl [max_new_tokens=128, seq_len=128]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +4.0% / MPE +1.2% (n=5/5)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [openai-community/gpt2-xl [max_new_tokens=128, seq_len=256]]: 오차율(|P−C|/C) 평균 ± 표준편차 9.1% ± - (n=1 조건)
      예측 vs A → MAPE +7.2% / MPE -2.2% (n=5/5)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 -9.1% 낮다
요약 [openai-community/gpt2-xl [max_new_tokens=128, seq_len=512]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE — / MPE — (n=0/4)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [openai-community/gpt2-xl [max_new_tokens=256, seq_len=128]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +7.1% / MPE -2.4% (n=5/5)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [openai-community/gpt2-xl [max_new_tokens=256, seq_len=256]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +7.2% / MPE -2.8% (n=4/4)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [openai-community/gpt2-xl [max_new_tokens=256, seq_len=512]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE — / MPE — (n=0/4)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [openai-community/gpt2-xl [max_new_tokens=512, seq_len=128]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE — / MPE — (n=0/4)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [openai-community/gpt2-xl [max_new_tokens=512, seq_len=256]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE — / MPE — (n=0/4)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [openai-community/gpt2-xl [max_new_tokens=512, seq_len=512]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE — / MPE — (n=0/3)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [전체]: 오차율(|P−C|/C) 평균 ± 표준편차 9.9% ± 8.2% (n=12 조건)
      예측 vs A → MAPE +13.5% / MPE +5.5% (n=429/529)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 +0.6% 높다

→ "예측 vs A" 가 유도식의 정확도.
→ "예측 vs C" 가 제품 사용자가 실제로 겪는 괴리.

## 2. 지연시간 (처리량 오차의 원인 진단)
| model | batch | pred_median | meas_median | err% | pred_p90 | meas_p90 | err% |
|---|---|---|---|---|---|---|---|
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=128] | 1 | 3777.31 | 3515.88 | +7.4% | 3845.84 | 3517.54 | +9.3% |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=128] | 8 | 3921.39 | 3584.19 | +9.4% | 4085.31 | 3587.46 | +13.9% |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=128] | 16 | 3989.03 | 3634.66 | +9.7% | 4103.98 | 3636.59 | +12.9% |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=128] | 32 | 4216.82 | 3830.76 | +10.1% | 4632.71 | 3833.53 | +20.8% |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=128] | 64 | 4749.74 | 4109.56 | +15.6% | 5407.27 | 4131.64 | +30.9% |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=128] | 128 | 6421.50 | 6021.01 | +6.7% | 7158.81 | 6021.32 | +18.9% |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=256] | 1 | 3780.77 | 3503.79 | +7.9% | 3836.76 | 3510.97 | +9.3% |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=256] | 8 | 3973.65 | 3661.01 | +8.5% | 4448.05 | 3668.86 | +21.2% |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=256] | 16 | 4109.69 | 3772.03 | +9.0% | 4587.49 | 3776.75 | +21.5% |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=256] | 32 | 4674.17 | 4048.01 | +15.5% | 5311.63 | 4054.55 | +31.0% |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=256] | 64 | 5968.67 | 5173.03 | +15.4% | 6677.92 | 5174.16 | +29.1% |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=256] | 128 | 8811.28 | 8848.42 | -0.4% | 9230.69 | 8848.91 | +4.3% |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=512] | 1 | 3805.09 | 3546.17 | +7.3% | 3832.04 | 3551.35 | +7.9% |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=512] | 8 | 4143.58 | 3809.85 | +8.8% | 5131.76 | 3812.26 | +34.6% |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=512] | 16 | 4478.73 | 4012.84 | +11.6% | 5486.88 | 4012.92 | +36.7% |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=512] | 32 | 5718.02 | 4767.13 | +19.9% | 6662.17 | 4768.03 | +39.7% |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=512] | 64 | 8518.99 | 7998.03 | +6.5% | 9194.31 | 7998.58 | +14.9% |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=512] | 128 | 13782.73 | 14476.75 | -4.8% | 13782.73 | 14477.88 | -4.8% |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=128] | 1 | 7561.55 | 6965.04 | +8.6% | 7680.69 | 6995.34 | +9.8% |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=128] | 8 | 7798.49 | 7119.12 | +9.5% | 8428.75 | 7119.77 | +18.4% |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=128] | 16 | 7879.77 | 7140.31 | +10.4% | 8452.56 | 7141.12 | +18.4% |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=128] | 32 | 8417.21 | 7402.53 | +13.7% | 9467.44 | 7403.40 | +27.9% |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=128] | 64 | 9761.60 | 8384.08 | +16.4% | 11118.43 | 8399.00 | +32.4% |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=128] | 128 | 13307.31 | 13078.16 | +1.8% | 14426.53 | 13078.93 | +10.3% |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=256] | 1 | 7566.40 | 7104.03 | +6.5% | 7656.33 | 7108.19 | +7.7% |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=256] | 8 | 7845.31 | 7303.11 | +7.4% | 9095.35 | 7316.90 | +24.3% |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=256] | 16 | 7995.58 | 7343.76 | +8.9% | 9284.86 | 7376.41 | +25.9% |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=256] | 32 | 9074.72 | 7751.88 | +17.1% | 10577.12 | 7755.41 | +36.4% |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=256] | 64 | 11701.90 | 10402.96 | +12.5% | 13153.32 | 10403.20 | +26.4% |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=256] | 128 | 17084.38 | 17816.54 | -4.1% | 17538.41 | 17817.62 | -1.6% |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=512] | 1 | 7595.98 | 7066.67 | +7.5% | 7647.84 | 7077.90 | +8.1% |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=512] | 8 | 8119.23 | 7391.33 | +9.8% | 10163.07 | 7398.16 | +37.4% |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=512] | 16 | 8624.59 | 7575.03 | +13.9% | 10662.00 | 7576.89 | +40.7% |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=512] | 32 | 10781.64 | 9122.58 | +18.2% | 12536.67 | 9124.88 | +37.4% |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=512] | 64 | 15685.11 | 15176.99 | +3.3% | 16697.21 | 15177.33 | +10.0% |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=512] | 128 | 24745.34 | 27355.62 | -9.5% | 24745.34 | 27356.90 | -9.5% |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=128] | 1 | 15144.07 | 14093.63 | +7.5% | 15320.95 | 14115.03 | +8.5% |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=128] | 8 | 15583.34 | 14341.36 | +8.7% | 17955.11 | 14353.94 | +25.1% |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=128] | 16 | 15744.50 | 14345.45 | +9.8% | 18123.96 | 14357.39 | +26.2% |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=128] | 32 | 17505.99 | 14944.98 | +17.1% | 20346.34 | 14956.52 | +36.0% |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=128] | 64 | 21947.52 | 19821.16 | +10.7% | 24669.09 | 19846.04 | +24.3% |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=128] | 128 | 31212.89 | 32950.07 | -5.3% | 32052.19 | 32950.54 | -2.7% |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=256] | 1 | 15146.40 | 14187.79 | +6.8% | 15285.86 | 14245.55 | +7.3% |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=256] | 8 | 15726.22 | 14518.18 | +8.3% | 19005.07 | 14533.56 | +30.8% |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=256] | 16 | 16112.33 | 14579.81 | +10.5% | 19434.00 | 14584.66 | +33.2% |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=256] | 32 | 18825.92 | 15957.58 | +18.0% | 22065.02 | 15979.30 | +38.1% |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=256] | 64 | 25320.06 | 23786.92 | +6.4% | 27731.48 | 23787.20 | +16.6% |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=256] | 128 | 37679.47 | 41625.33 | -9.5% | 37679.47 | 41626.61 | -9.5% |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=512] | 1 | 15183.06 | 14001.47 | +8.4% | 15285.62 | 14038.28 | +8.9% |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=512] | 8 | 16281.71 | 14560.53 | +11.8% | 20684.37 | 14569.27 | +42.0% |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=512] | 16 | 17441.26 | 14749.22 | +18.3% | 21615.48 | 14766.01 | +46.4% |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=512] | 32 | 22037.00 | 19229.23 | +14.6% | 25068.94 | 19230.37 | +30.4% |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=512] | 64 | 32159.60 | 32372.81 | -0.7% | 32985.85 | 32373.57 | +1.9% |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=512] | 128 | 50660.95 | 58795.94 | -13.8% | 50660.95 | 58796.30 | -13.8% |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=128] | 1 | 2980.04 | 2636.89 | +13.0% | 3009.12 | 2642.62 | +13.9% |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=128] | 8 | 3133.19 | 2744.65 | +14.2% | 3168.38 | 2752.20 | +15.1% |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=128] | 16 | 3185.54 | 2798.26 | +13.8% | 3274.10 | 2806.81 | +16.6% |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=128] | 32 | 3393.78 | 2847.85 | +19.2% | 3526.80 | 2848.94 | +23.8% |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=128] | 64 | 3828.13 | 3293.96 | +16.2% | 4221.00 | 3294.20 | +28.1% |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=128] | 128 | 5261.77 | 5319.15 | -1.1% | 5772.51 | 5319.72 | +8.5% |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=256] | 1 | 2977.12 | 2686.86 | +10.8% | 3008.55 | 2690.56 | +11.8% |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=256] | 8 | 3205.84 | 2810.40 | +14.1% | 3270.12 | 2816.20 | +16.1% |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=256] | 16 | 3317.03 | 2916.91 | +13.7% | 3595.56 | 2926.00 | +22.9% |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=256] | 32 | 3740.77 | 3082.97 | +21.3% | 4154.38 | 3084.97 | +34.7% |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=256] | 64 | 4858.85 | 4575.03 | +6.2% | 5329.81 | 4575.84 | +16.5% |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=256] | 128 | 7459.42 | 7900.11 | -5.6% | 7547.58 | 7900.38 | -4.5% |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=512] | 1 | 2989.68 | 2713.92 | +10.2% | 3020.33 | 2714.01 | +11.3% |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=512] | 8 | 3388.62 | 2893.45 | +17.1% | 3541.99 | 2902.34 | +22.0% |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=512] | 16 | 3703.65 | 3097.21 | +19.6% | 4285.95 | 3104.03 | +38.1% |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=512] | 32 | 4657.87 | 4166.51 | +11.8% | 5458.62 | 4167.42 | +31.0% |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=512] | 64 | 7187.82 | 7171.20 | +0.2% | 7683.09 | 7171.25 | +7.1% |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=512] | 128 | 12297.58 | 13083.15 | -6.0% | 12297.58 | 13083.36 | -6.0% |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=128] | 1 | 5960.81 | 5350.77 | +11.4% | 6018.98 | 5354.64 | +12.4% |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=128] | 8 | 6255.37 | 5501.08 | +13.7% | 6346.63 | 5504.31 | +15.3% |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=128] | 16 | 6309.88 | 5537.17 | +14.0% | 6666.47 | 5555.46 | +20.0% |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=128] | 32 | 6721.14 | 5575.44 | +20.5% | 7263.91 | 5579.01 | +30.2% |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=128] | 64 | 7850.31 | 7168.80 | +9.5% | 8702.70 | 7169.33 | +21.4% |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=128] | 128 | 11039.93 | 11825.33 | -6.6% | 11605.94 | 11825.76 | -1.9% |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=256] | 1 | 5954.80 | 5334.46 | +11.6% | 6015.37 | 5337.36 | +12.7% |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=256] | 8 | 6345.96 | 5486.53 | +15.7% | 6492.77 | 5498.59 | +18.1% |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=256] | 16 | 6458.44 | 5579.10 | +15.8% | 7192.41 | 5587.22 | +28.7% |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=256] | 32 | 7181.73 | 6021.95 | +19.3% | 8287.11 | 6029.32 | +37.4% |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=256] | 64 | 9455.47 | 9392.27 | +0.7% | 10453.84 | 9392.82 | +11.3% |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=256] | 128 | 14521.09 | 16294.48 | -10.9% | 14521.09 | 16294.57 | -10.9% |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=512] | 1 | 5962.88 | 5439.21 | +9.6% | 6022.81 | 5448.10 | +10.5% |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=512] | 8 | 6580.90 | 5658.87 | +16.3% | 6956.87 | 5677.83 | +22.5% |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=512] | 16 | 7069.57 | 5804.39 | +21.8% | 8252.34 | 5835.89 | +41.4% |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=512] | 32 | 8698.93 | 8093.33 | +7.5% | 10153.13 | 8094.45 | +25.4% |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=512] | 64 | 13090.39 | 13875.61 | -5.7% | 13784.34 | 13875.79 | -0.7% |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=512] | 128 | 21967.03 | 25225.79 | -12.9% | 21967.03 | 25226.07 | -12.9% |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=128] | 1 | 11923.24 | 10764.94 | +10.8% | 12039.52 | 10791.40 | +11.6% |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=128] | 8 | 12567.08 | 11051.67 | +13.7% | 12871.61 | 11052.09 | +16.5% |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=128] | 16 | 12680.45 | 11114.49 | +14.1% | 14052.84 | 11122.24 | +26.3% |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=128] | 32 | 13840.38 | 12060.62 | +14.8% | 15850.86 | 12061.32 | +31.4% |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=128] | 64 | 17670.94 | 17765.55 | -0.5% | 19492.47 | 17766.08 | +9.7% |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=128] | 128 | 26460.45 | 30509.90 | -13.3% | 26460.45 | 30510.27 | -13.3% |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=256] | 1 | 11910.71 | 10924.41 | +9.0% | 12029.64 | 10926.22 | +10.1% |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=256] | 8 | 12702.81 | 11150.29 | +13.9% | 13209.20 | 11161.20 | +18.3% |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=256] | 16 | 13046.48 | 11236.70 | +16.1% | 14947.76 | 11242.64 | +33.0% |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=256] | 32 | 14900.30 | 13485.37 | +10.5% | 17435.25 | 13488.64 | +29.3% |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=256] | 64 | 20581.25 | 21880.05 | -5.9% | 22220.60 | 21880.54 | +1.6% |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=256] | 128 | 32549.14 | 38730.95 | -16.0% | 32549.14 | 38731.35 | -16.0% |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=512] | 1 | 11909.79 | 10747.06 | +10.8% | 12028.38 | 10750.32 | +11.9% |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=512] | 8 | 13048.61 | 11094.43 | +17.6% | 14126.56 | 11126.23 | +27.0% |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=512] | 16 | 14232.85 | 11580.08 | +22.9% | 16717.40 | 11590.65 | +44.2% |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=512] | 32 | 17871.77 | 17382.31 | +2.8% | 20264.71 | 17383.04 | +16.6% |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=512] | 64 | 26933.60 | 30130.85 | -10.6% | 27294.04 | 30132.83 | -9.4% |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=512] | 128 | 45238.46 | 55227.13 | -18.1% | 45238.46 | 55229.62 | -18.1% |
| facebook/opt-125m [max_new_tokens=128, seq_len=128] | 1 | 929.50 | 1033.07 | -10.0% | 957.93 | 1034.51 | -7.4% |
| facebook/opt-125m [max_new_tokens=128, seq_len=128] | 8 | 955.04 | 1059.54 | -9.9% | 1034.99 | 1059.65 | -2.3% |
| facebook/opt-125m [max_new_tokens=128, seq_len=128] | 16 | 978.53 | 1067.49 | -8.3% | 1014.74 | 1067.59 | -5.0% |
| facebook/opt-125m [max_new_tokens=128, seq_len=128] | 32 | 1057.54 | 1165.50 | -9.3% | 1198.44 | 1166.15 | +2.8% |
| facebook/opt-125m [max_new_tokens=128, seq_len=128] | 64 | 1312.35 | 1357.21 | -3.3% | 1430.40 | 1358.23 | +5.3% |
| facebook/opt-125m [max_new_tokens=128, seq_len=128] | 128 | 1980.84 | 1772.68 | +11.7% | 2231.81 | 1774.44 | +25.8% |
| facebook/opt-125m [max_new_tokens=128, seq_len=256] | 1 | 926.55 | 1038.44 | -10.8% | 949.15 | 1039.41 | -8.7% |
| facebook/opt-125m [max_new_tokens=128, seq_len=256] | 8 | 953.62 | 1078.23 | -11.6% | 1105.33 | 1081.48 | +2.2% |
| facebook/opt-125m [max_new_tokens=128, seq_len=256] | 16 | 1029.39 | 1105.79 | -6.9% | 1158.80 | 1106.67 | +4.7% |
| facebook/opt-125m [max_new_tokens=128, seq_len=256] | 32 | 1257.67 | 1320.94 | -4.8% | 1492.40 | 1321.64 | +12.9% |
| facebook/opt-125m [max_new_tokens=128, seq_len=256] | 64 | 1771.25 | 1658.18 | +6.8% | 1896.88 | 1663.34 | +14.0% |
| facebook/opt-125m [max_new_tokens=128, seq_len=256] | 128 | 2864.69 | 2394.61 | +19.6% | 3159.20 | 2394.73 | +31.9% |
| facebook/opt-125m [max_new_tokens=128, seq_len=512] | 1 | 926.09 | 1036.57 | -10.7% | 947.44 | 1042.32 | -9.1% |
| facebook/opt-125m [max_new_tokens=128, seq_len=512] | 8 | 1000.12 | 1105.28 | -9.5% | 1267.36 | 1107.54 | +14.4% |
| facebook/opt-125m [max_new_tokens=128, seq_len=512] | 16 | 1185.01 | 1267.95 | -6.5% | 1458.76 | 1272.05 | +14.7% |
| facebook/opt-125m [max_new_tokens=128, seq_len=512] | 32 | 1702.29 | 1643.28 | +3.6% | 2071.76 | 1644.19 | +26.0% |
| facebook/opt-125m [max_new_tokens=128, seq_len=512] | 64 | 2732.24 | 2288.79 | +19.4% | 2859.26 | 2289.38 | +24.9% |
| facebook/opt-125m [max_new_tokens=128, seq_len=512] | 128 | 4712.99 | 3668.18 | +28.5% | 5054.21 | 3673.05 | +37.6% |
| facebook/opt-125m [max_new_tokens=256, seq_len=128] | 1 | 1857.91 | 2086.81 | -11.0% | 1914.11 | 2095.67 | -8.7% |
| facebook/opt-125m [max_new_tokens=256, seq_len=128] | 8 | 1906.28 | 2151.16 | -11.4% | 2129.52 | 2153.42 | -1.1% |
| facebook/opt-125m [max_new_tokens=256, seq_len=128] | 16 | 1986.40 | 2171.59 | -8.5% | 2149.94 | 2177.72 | -1.3% |
| facebook/opt-125m [max_new_tokens=256, seq_len=128] | 32 | 2265.26 | 2459.58 | -7.9% | 2635.45 | 2459.62 | +7.1% |
| facebook/opt-125m [max_new_tokens=256, seq_len=128] | 64 | 2977.37 | 2929.72 | +1.6% | 3216.07 | 2930.91 | +9.7% |
| facebook/opt-125m [max_new_tokens=256, seq_len=128] | 128 | 4631.08 | 3953.70 | +17.1% | 5162.31 | 3958.07 | +30.4% |
| facebook/opt-125m [max_new_tokens=256, seq_len=256] | 1 | 1851.99 | 2069.49 | -10.5% | 1896.43 | 2072.59 | -8.5% |
| facebook/opt-125m [max_new_tokens=256, seq_len=256] | 8 | 1896.08 | 2135.89 | -11.2% | 2262.32 | 2140.25 | +5.7% |
| facebook/opt-125m [max_new_tokens=256, seq_len=256] | 16 | 2073.97 | 2241.62 | -7.5% | 2423.09 | 2244.20 | +8.0% |
| facebook/opt-125m [max_new_tokens=256, seq_len=256] | 32 | 2635.96 | 2695.32 | -2.2% | 3191.06 | 2698.85 | +18.2% |
| facebook/opt-125m [max_new_tokens=256, seq_len=256] | 64 | 3835.37 | 3419.61 | +12.2% | 4086.27 | 3427.68 | +19.2% |
| facebook/opt-125m [max_new_tokens=256, seq_len=256] | 128 | 6275.74 | 4981.42 | +26.0% | 6882.86 | 4993.20 | +37.8% |
| facebook/opt-125m [max_new_tokens=256, seq_len=512] | 1 | 1849.63 | 2059.26 | -10.2% | 1891.59 | 2059.97 | -8.2% |
| facebook/opt-125m [max_new_tokens=256, seq_len=512] | 8 | 2017.68 | 2169.47 | -7.0% | 2587.93 | 2173.48 | +19.1% |
| facebook/opt-125m [max_new_tokens=256, seq_len=512] | 16 | 2404.28 | 2505.14 | -4.0% | 2959.83 | 2505.85 | +18.1% |
| facebook/opt-125m [max_new_tokens=256, seq_len=512] | 32 | 3470.44 | 3232.13 | +7.4% | 4199.35 | 3232.16 | +29.9% |
| facebook/opt-125m [max_new_tokens=256, seq_len=512] | 64 | 5575.48 | 4505.45 | +23.7% | 5774.76 | 4510.24 | +28.0% |
| facebook/opt-125m [max_new_tokens=256, seq_len=512] | 128 | 9606.76 | 7192.22 | +33.6% | 10166.30 | 7194.18 | +41.3% |
| facebook/opt-125m [max_new_tokens=512, seq_len=128] | 1 | 3714.37 | 4186.43 | -11.3% | 3823.69 | 4186.55 | -8.7% |
| facebook/opt-125m [max_new_tokens=512, seq_len=128] | 8 | 3831.44 | 4265.63 | -10.2% | 4520.38 | 4271.82 | +5.8% |
| facebook/opt-125m [max_new_tokens=512, seq_len=128] | 16 | 4148.32 | 4501.00 | -7.8% | 4804.52 | 4504.76 | +6.7% |
| facebook/opt-125m [max_new_tokens=512, seq_len=128] | 32 | 5212.06 | 5329.06 | -2.2% | 6264.65 | 5341.23 | +17.3% |
| facebook/opt-125m [max_new_tokens=512, seq_len=128] | 64 | 7499.90 | 6709.22 | +11.8% | 7973.38 | 6716.74 | +18.7% |
| facebook/opt-125m [max_new_tokens=512, seq_len=128] | 128 | 12202.65 | 9642.71 | +26.5% | 13339.27 | 9650.27 | +38.2% |
| facebook/opt-125m [max_new_tokens=512, seq_len=256] | 1 | 3702.22 | 4184.82 | -11.5% | 3788.34 | 4185.97 | -9.5% |
| facebook/opt-125m [max_new_tokens=512, seq_len=256] | 8 | 3880.61 | 4321.27 | -10.2% | 4815.30 | 4328.38 | +11.2% |
| facebook/opt-125m [max_new_tokens=512, seq_len=256] | 16 | 4409.15 | 4711.22 | -6.4% | 5312.01 | 4718.20 | +12.6% |
| facebook/opt-125m [max_new_tokens=512, seq_len=256] | 32 | 5970.27 | 5811.26 | +2.7% | 7248.10 | 5811.98 | +24.7% |
| facebook/opt-125m [max_new_tokens=512, seq_len=256] | 64 | 9135.75 | 7676.42 | +19.0% | 9568.41 | 7687.34 | +24.5% |
| facebook/opt-125m [max_new_tokens=512, seq_len=256] | 128 | 15328.81 | 11644.44 | +31.6% | 16447.03 | 11658.22 | +41.1% |
| facebook/opt-125m [max_new_tokens=512, seq_len=512] | 1 | 3695.92 | 4159.46 | -11.1% | 3777.48 | 4159.63 | -9.2% |
| facebook/opt-125m [max_new_tokens=512, seq_len=512] | 8 | 4204.62 | 4467.34 | -5.9% | 5493.48 | 4471.94 | +22.8% |
| facebook/opt-125m [max_new_tokens=512, seq_len=512] | 16 | 5152.95 | 5187.60 | -0.7% | 6301.62 | 5207.53 | +21.0% |
| facebook/opt-125m [max_new_tokens=512, seq_len=512] | 32 | 7612.66 | 6816.48 | +11.7% | 9048.97 | 6825.28 | +32.6% |
| facebook/opt-125m [max_new_tokens=512, seq_len=512] | 64 | 12420.20 | 9695.97 | +28.1% | 12652.35 | 9700.18 | +30.4% |
| facebook/opt-125m [max_new_tokens=512, seq_len=512] | 128 | 21597.74 | 15857.04 | +36.2% | 22370.45 | 15857.28 | +41.1% |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=128] | 1 | 4148.72 | 4630.38 | -10.4% | 4171.83 | 4640.92 | -10.1% |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=128] | 8 | 4249.72 | 4882.39 | -13.0% | 4526.17 | 4896.00 | -7.6% |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=128] | 16 | 4320.03 | 4952.69 | -12.8% | 4884.51 | 4953.69 | -1.4% |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=128] | 32 | 5119.48 | 5094.28 | +0.5% | 6233.56 | 5110.82 | +22.0% |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=128] | 64 | 6658.98 | 6922.61 | -3.8% | 7841.53 | 6922.80 | +13.3% |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=256] | 1 | 8285.26 | 9145.93 | -9.4% | 8325.63 | 9173.81 | -9.2% |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=256] | 8 | 8536.03 | 9595.57 | -11.0% | 9544.25 | 9622.02 | -0.8% |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=256] | 16 | 8980.59 | 9714.01 | -7.6% | 10752.82 | 9716.04 | +10.7% |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=256] | 32 | 11683.16 | 10486.55 | +11.4% | 14467.95 | 10491.33 | +37.9% |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=256] | 64 | 16708.27 | 16151.61 | +3.4% | 19050.66 | 16211.70 | +17.5% |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=512] | 1 | 16559.79 | 18114.62 | -8.6% | 16634.55 | 18183.08 | -8.5% |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=512] | 8 | 17685.97 | 19107.28 | -7.4% | 21417.58 | 19117.69 | +12.0% |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=512] | 16 | 21100.86 | 19435.14 | +8.6% | 25813.08 | 19436.16 | +32.8% |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=512] | 32 | 30879.16 | 25700.85 | +20.1% | 36992.72 | 25708.57 | +43.9% |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=128] | 1 | 4144.86 | 4648.75 | -10.8% | 4174.24 | 4656.05 | -10.3% |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=128] | 8 | 4318.20 | 4937.89 | -12.5% | 4806.70 | 4941.05 | -2.7% |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=128] | 16 | 4504.01 | 5077.36 | -11.3% | 5509.90 | 5098.64 | +8.1% |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=128] | 32 | 5729.18 | 6265.35 | -8.6% | 7172.30 | 6266.86 | +14.4% |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=128] | 64 | 8318.84 | 10767.63 | -22.7% | 9414.61 | 10768.13 | -12.6% |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=256] | 1 | 8277.73 | 9002.53 | -8.1% | 8324.39 | 9002.85 | -7.5% |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=256] | 8 | 8634.34 | 9551.51 | -9.6% | 10108.93 | 9556.21 | +5.8% |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=256] | 16 | 9296.52 | 9685.89 | -4.0% | 11915.21 | 9696.68 | +22.9% |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=256] | 32 | 12924.98 | 13322.62 | -3.0% | 16041.19 | 13322.76 | +20.4% |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=512] | 1 | 16544.57 | 18341.46 | -9.8% | 16625.77 | 18344.54 | -9.4% |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=512] | 8 | 18047.29 | 19293.69 | -6.5% | 22559.65 | 19325.56 | +16.7% |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=512] | 16 | 22002.41 | 20779.54 | +5.9% | 28051.39 | 20801.67 | +34.9% |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=512] | 32 | 33387.36 | 31834.97 | +4.9% | 39836.88 | 31835.86 | +25.1% |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=128] | 1 | 4164.58 | 4576.64 | -9.0% | 4195.28 | 4579.24 | -8.4% |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=128] | 8 | 4499.61 | 5188.59 | -13.3% | 5595.30 | 5197.35 | +7.7% |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=128] | 16 | 5183.58 | 6158.73 | -15.8% | 6559.18 | 6161.19 | +6.5% |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=128] | 32 | 7625.12 | 10582.89 | -27.9% | 9074.58 | 10585.18 | -14.3% |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=256] | 1 | 8297.35 | 9074.90 | -8.6% | 8345.43 | 9094.84 | -8.2% |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=256] | 8 | 8890.19 | 9913.32 | -10.3% | 11496.79 | 9919.10 | +15.9% |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=256] | 16 | 10614.73 | 12077.88 | -12.1% | 13628.76 | 12078.91 | +12.8% |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=256] | 32 | 16040.47 | 20785.56 | -22.8% | 19103.53 | 20786.40 | -8.1% |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=512] | 1 | 16563.43 | 18231.60 | -9.1% | 16646.81 | 18261.94 | -8.8% |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=512] | 8 | 18902.24 | 19495.99 | -3.0% | 25148.89 | 19530.80 | +28.8% |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=512] | 16 | 24613.22 | 26123.12 | -5.8% | 31096.36 | 26134.40 | +19.0% |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=128] | 1 | 1929.61 | 2375.37 | -18.8% | 1989.28 | 2379.17 | -16.4% |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=128] | 8 | 2037.08 | 2535.01 | -19.6% | 2109.82 | 2538.62 | -16.9% |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=128] | 16 | 2027.04 | 2538.83 | -20.2% | 2088.50 | 2540.16 | -17.8% |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=128] | 32 | 2095.05 | 2563.27 | -18.3% | 2105.85 | 2569.83 | -18.1% |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=128] | 64 | 2134.68 | 2582.12 | -17.3% | 2145.17 | 2601.09 | -17.5% |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=128] | 128 | 2318.78 | 2645.18 | -12.3% | 2546.93 | 2649.25 | -3.9% |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=256] | 1 | 3850.57 | 4697.40 | -18.0% | 4017.50 | 4697.42 | -14.5% |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=256] | 8 | 4101.03 | 4995.90 | -17.9% | 4202.84 | 5013.32 | -16.2% |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=256] | 16 | 4091.06 | 5021.87 | -18.5% | 4165.89 | 5026.82 | -17.1% |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=256] | 32 | 4181.19 | 5044.40 | -17.1% | 4281.59 | 5084.87 | -15.8% |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=256] | 64 | 4367.82 | 5116.55 | -14.6% | 4428.88 | 5125.11 | -13.6% |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=256] | 128 | 5016.31 | 5153.28 | -2.7% | 5712.69 | 5154.23 | +10.8% |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=512] | 1 | 7692.87 | 9472.14 | -18.8% | 8074.39 | 9492.36 | -14.9% |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=512] | 8 | 8229.41 | 10091.12 | -18.4% | 8389.43 | 10093.94 | -16.9% |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=512] | 16 | 8260.47 | 10104.95 | -18.3% | 8336.28 | 10119.97 | -17.6% |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=512] | 32 | 8369.30 | 10186.76 | -17.8% | 9236.94 | 10191.83 | -9.4% |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=512] | 64 | 9632.03 | 10249.03 | -6.0% | 10136.09 | 10274.35 | -1.3% |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=512] | 128 | 12685.20 | 11072.70 | +14.6% | 14441.42 | 11081.52 | +30.3% |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=128] | 1 | 1922.68 | 2386.64 | -19.4% | 1981.54 | 2404.07 | -17.6% |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=128] | 8 | 2018.22 | 2567.89 | -21.4% | 2092.67 | 2575.95 | -18.8% |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=128] | 16 | 2027.53 | 2576.20 | -21.3% | 2093.49 | 2576.43 | -18.7% |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=128] | 32 | 2127.03 | 2615.72 | -18.7% | 2138.59 | 2616.61 | -18.3% |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=128] | 64 | 2213.36 | 2682.29 | -17.5% | 2284.44 | 2684.97 | -14.9% |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=128] | 128 | 2578.32 | 2843.94 | -9.3% | 2793.74 | 2846.54 | -1.9% |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=256] | 1 | 3829.17 | 4720.11 | -18.9% | 3993.61 | 4750.05 | -15.9% |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=256] | 8 | 4066.55 | 5063.94 | -19.7% | 4169.71 | 5073.71 | -17.8% |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=256] | 16 | 4077.61 | 5051.40 | -19.3% | 4156.62 | 5060.64 | -17.9% |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=256] | 32 | 4219.11 | 5107.71 | -17.4% | 4338.74 | 5115.06 | -15.2% |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=256] | 64 | 4457.07 | 5196.18 | -14.2% | 4706.00 | 5220.18 | -9.8% |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=256] | 128 | 5523.08 | 5519.56 | +0.1% | 6150.07 | 5544.47 | +10.9% |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=512] | 1 | 7642.34 | 9449.88 | -19.1% | 8018.02 | 9479.35 | -15.4% |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=512] | 8 | 8163.28 | 10039.27 | -18.7% | 8323.92 | 10065.48 | -17.3% |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=512] | 16 | 8220.24 | 10069.96 | -18.4% | 8299.97 | 10075.01 | -17.6% |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=512] | 32 | 8440.65 | 10203.44 | -17.3% | 9476.19 | 10215.40 | -7.2% |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=512] | 64 | 9883.95 | 10227.00 | -3.4% | 10756.81 | 10263.64 | +4.8% |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=512] | 128 | 13701.66 | 12537.17 | +9.3% | 15260.67 | 12560.35 | +21.5% |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=128] | 1 | 1920.75 | 2361.70 | -18.7% | 1978.56 | 2365.98 | -16.4% |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=128] | 8 | 2041.19 | 2553.86 | -20.1% | 2119.31 | 2558.98 | -17.2% |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=128] | 16 | 2121.33 | 2601.89 | -18.5% | 2144.46 | 2611.95 | -17.9% |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=128] | 32 | 2244.34 | 2719.43 | -17.5% | 2358.20 | 2721.69 | -13.4% |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=128] | 64 | 2437.33 | 2937.72 | -17.0% | 2585.83 | 2944.50 | -12.2% |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=128] | 128 | 3348.24 | 4187.52 | -20.0% | 3770.41 | 4188.51 | -10.0% |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=256] | 1 | 3824.83 | 4734.03 | -19.2% | 3987.31 | 4742.09 | -15.9% |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=256] | 8 | 4093.11 | 5116.52 | -20.0% | 4196.35 | 5123.95 | -18.1% |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=256] | 16 | 4171.23 | 5171.79 | -19.3% | 4226.89 | 5175.39 | -18.3% |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=256] | 32 | 4356.66 | 5303.99 | -17.9% | 4774.78 | 5313.72 | -10.1% |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=256] | 64 | 4771.90 | 5511.46 | -13.4% | 5195.36 | 5515.11 | -5.8% |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=256] | 128 | 6777.75 | 8069.05 | -16.0% | 7704.39 | 8072.16 | -4.6% |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=512] | 1 | 7630.36 | 9503.72 | -19.7% | 8001.92 | 9511.32 | -15.9% |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=512] | 8 | 8218.78 | 10135.51 | -18.9% | 8350.56 | 10169.02 | -17.9% |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=512] | 16 | 8313.71 | 10234.04 | -18.8% | 8526.89 | 10247.67 | -16.8% |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=512] | 32 | 8741.02 | 10385.06 | -15.8% | 10378.50 | 10387.47 | -0.1% |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=512] | 64 | 10607.31 | 10800.15 | -1.8% | 11631.86 | 10807.35 | +7.6% |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=512] | 128 | 15926.90 | 17411.94 | -8.5% | 17971.26 | 17412.46 | +3.2% |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=128] | 1 | 1017.65 | 1304.85 | -22.0% | 1038.23 | 1308.03 | -20.6% |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=128] | 8 | 1070.57 | 1387.90 | -22.9% | 1090.18 | 1391.86 | -21.7% |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=128] | 16 | 1067.23 | 1353.71 | -21.2% | 1081.52 | 1357.36 | -20.3% |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=128] | 32 | 1073.66 | 1372.01 | -21.7% | 1083.33 | 1373.06 | -21.1% |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=128] | 64 | 1089.30 | 1397.34 | -22.0% | 1098.26 | 1398.53 | -21.5% |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=128] | 128 | 1123.16 | 1412.41 | -20.5% | 1206.24 | 1414.54 | -14.7% |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=256] | 1 | 2029.64 | 2578.63 | -21.3% | 2077.64 | 2578.86 | -19.4% |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=256] | 8 | 2140.77 | 2743.86 | -22.0% | 2178.61 | 2760.54 | -21.1% |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=256] | 16 | 2134.75 | 2694.07 | -20.8% | 2159.09 | 2695.67 | -19.9% |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=256] | 32 | 2144.07 | 2710.44 | -20.9% | 2166.06 | 2733.74 | -20.8% |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=256] | 64 | 2198.57 | 2771.31 | -20.7% | 2240.17 | 2774.56 | -19.3% |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=256] | 128 | 2360.30 | 2801.31 | -15.7% | 2600.85 | 2810.92 | -7.5% |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=512] | 1 | 4054.47 | 5197.94 | -22.0% | 4158.30 | 5199.90 | -20.0% |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=512] | 8 | 4285.00 | 5535.97 | -22.6% | 4353.91 | 5543.24 | -21.5% |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=512] | 16 | 4277.34 | 5433.86 | -21.3% | 4333.48 | 5455.18 | -20.6% |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=512] | 32 | 4286.74 | 5471.96 | -21.7% | 4374.82 | 5473.15 | -20.1% |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=512] | 64 | 4610.25 | 5577.40 | -17.3% | 4918.47 | 5583.29 | -11.9% |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=512] | 128 | 5564.19 | 5606.70 | -0.8% | 6168.37 | 5621.68 | +9.7% |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=128] | 1 | 1016.70 | 1278.99 | -20.5% | 1037.80 | 1282.78 | -19.1% |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=128] | 8 | 1070.14 | 1360.90 | -21.4% | 1086.39 | 1361.66 | -20.2% |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=128] | 16 | 1069.85 | 1334.59 | -19.8% | 1077.63 | 1337.34 | -19.4% |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=128] | 32 | 1085.10 | 1349.48 | -19.6% | 1089.73 | 1360.62 | -19.9% |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=128] | 64 | 1105.24 | 1395.85 | -20.8% | 1120.44 | 1405.94 | -20.3% |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=128] | 128 | 1182.60 | 1437.68 | -17.7% | 1302.22 | 1437.95 | -9.4% |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=256] | 1 | 2028.18 | 2575.85 | -21.3% | 2077.15 | 2590.59 | -19.8% |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=256] | 8 | 2138.90 | 2746.08 | -22.1% | 2167.43 | 2749.02 | -21.2% |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=256] | 16 | 2138.93 | 2709.46 | -21.1% | 2145.45 | 2712.86 | -20.9% |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=256] | 32 | 2152.07 | 2735.73 | -21.3% | 2176.01 | 2736.70 | -20.5% |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=256] | 64 | 2213.20 | 2795.23 | -20.8% | 2285.48 | 2799.41 | -18.4% |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=256] | 128 | 2460.59 | 2850.63 | -13.7% | 2800.54 | 2851.77 | -1.8% |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=512] | 1 | 4054.86 | 5121.65 | -20.8% | 4156.43 | 5122.40 | -18.9% |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=512] | 8 | 4280.23 | 5434.05 | -21.2% | 4327.96 | 5435.96 | -20.4% |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=512] | 16 | 4274.23 | 5353.48 | -20.2% | 4277.57 | 5354.87 | -20.1% |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=512] | 32 | 4285.32 | 5396.22 | -20.6% | 4475.22 | 5412.58 | -17.3% |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=512] | 64 | 4664.46 | 5499.10 | -15.2% | 5060.33 | 5503.99 | -8.1% |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=512] | 128 | 5798.61 | 5603.55 | +3.5% | 6593.59 | 5603.89 | +17.7% |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=128] | 1 | 1016.52 | 1293.08 | -21.4% | 1037.05 | 1303.74 | -20.5% |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=128] | 8 | 1074.33 | 1389.10 | -22.7% | 1091.68 | 1391.79 | -21.6% |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=128] | 16 | 1088.61 | 1375.30 | -20.8% | 1095.33 | 1377.74 | -20.5% |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=128] | 32 | 1114.36 | 1411.96 | -21.1% | 1117.61 | 1413.08 | -20.9% |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=128] | 64 | 1187.65 | 1482.62 | -19.9% | 1265.92 | 1484.84 | -14.7% |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=128] | 128 | 1435.42 | 1615.67 | -11.2% | 1594.55 | 1617.29 | -1.4% |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=256] | 1 | 2027.81 | 2576.73 | -21.3% | 2075.14 | 2579.74 | -19.6% |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=256] | 8 | 2143.63 | 2745.55 | -21.9% | 2172.20 | 2747.95 | -21.0% |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=256] | 16 | 2155.14 | 2703.79 | -20.3% | 2169.60 | 2708.11 | -19.9% |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=256] | 32 | 2181.70 | 2757.62 | -20.9% | 2216.23 | 2761.98 | -19.8% |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=256] | 64 | 2342.94 | 2853.68 | -17.9% | 2582.50 | 2864.24 | -9.8% |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=256] | 128 | 2908.63 | 3043.53 | -4.4% | 3224.55 | 3054.44 | +5.6% |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=512] | 1 | 4052.91 | 5193.37 | -22.0% | 4151.96 | 5193.74 | -20.1% |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=512] | 8 | 4281.86 | 5522.22 | -22.5% | 4328.02 | 5529.38 | -21.7% |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=512] | 16 | 4289.39 | 5450.16 | -21.3% | 4373.01 | 5474.17 | -20.1% |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=512] | 32 | 4314.93 | 5510.05 | -21.7% | 4611.68 | 5518.10 | -16.4% |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=512] | 64 | 4914.35 | 5674.33 | -13.4% | 5620.14 | 5674.44 | -1.0% |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=512] | 128 | 6634.98 | 6411.81 | +3.5% | 7290.69 | 6414.00 | +13.7% |
| google/mobilenet_v2_1.0_224 [resolution=128] | 1 | — | 7.57 | — | — | 7.60 | — |
| google/mobilenet_v2_1.0_224 [resolution=128] | 8 | — | 7.39 | — | — | 7.41 | — |
| google/mobilenet_v2_1.0_224 [resolution=128] | 16 | — | 7.45 | — | — | 7.46 | — |
| google/mobilenet_v2_1.0_224 [resolution=128] | 32 | — | 7.53 | — | — | 7.57 | — |
| google/mobilenet_v2_1.0_224 [resolution=128] | 64 | — | 7.42 | — | — | 7.44 | — |
| google/mobilenet_v2_1.0_224 [resolution=128] | 128 | — | 13.56 | — | — | 13.56 | — |
| google/mobilenet_v2_1.0_224 [resolution=224] | 1 | — | 7.55 | — | — | 7.55 | — |
| google/mobilenet_v2_1.0_224 [resolution=224] | 8 | — | 7.61 | — | — | 7.67 | — |
| google/mobilenet_v2_1.0_224 [resolution=224] | 16 | — | 7.54 | — | — | 7.55 | — |
| google/mobilenet_v2_1.0_224 [resolution=224] | 32 | — | 10.06 | — | — | 10.06 | — |
| google/mobilenet_v2_1.0_224 [resolution=224] | 64 | — | 19.54 | — | — | 19.55 | — |
| google/mobilenet_v2_1.0_224 [resolution=224] | 128 | — | 38.57 | — | — | 38.59 | — |
| google/mobilenet_v2_1.0_224 [resolution=256] | 1 | — | 7.56 | — | — | 7.59 | — |
| google/mobilenet_v2_1.0_224 [resolution=256] | 8 | — | 7.46 | — | — | 7.51 | — |
| google/mobilenet_v2_1.0_224 [resolution=256] | 16 | — | 7.46 | — | — | 7.50 | — |
| google/mobilenet_v2_1.0_224 [resolution=256] | 32 | — | 12.63 | — | — | 12.64 | — |
| google/mobilenet_v2_1.0_224 [resolution=256] | 64 | — | 24.47 | — | — | 24.47 | — |
| google/mobilenet_v2_1.0_224 [resolution=256] | 128 | — | 48.15 | — | — | 48.16 | — |
| google/mobilenet_v2_1.0_224 [resolution=512] | 1 | — | 7.66 | — | — | 7.67 | — |
| google/mobilenet_v2_1.0_224 [resolution=512] | 8 | — | 12.45 | — | — | 12.46 | — |
| google/mobilenet_v2_1.0_224 [resolution=512] | 16 | — | 24.01 | — | — | 24.02 | — |
| google/mobilenet_v2_1.0_224 [resolution=512] | 32 | — | 46.94 | — | — | 46.95 | — |
| google/mobilenet_v2_1.0_224 [resolution=512] | 64 | — | 92.72 | — | — | 92.72 | — |
| google/mobilenet_v2_1.0_224 [resolution=512] | 128 | — | 183.98 | — | — | 184.00 | — |
| google/vit-large-patch16-224 | 1 | 11.73 | 10.46 | +12.1% | 13.08 | 10.47 | +24.8% |
| google/vit-large-patch16-224 | 8 | 26.75 | 25.06 | +6.7% | 29.81 | 25.08 | +18.9% |
| google/vit-large-patch16-224 | 16 | 45.93 | 44.18 | +3.9% | 51.19 | 44.19 | +15.9% |
| google/vit-large-patch16-224 | 32 | 85.17 | 82.95 | +2.7% | 94.93 | 82.96 | +14.4% |
| google/vit-large-patch16-224 | 64 | 164.62 | 153.99 | +6.9% | 183.49 | 154.05 | +19.1% |
| google/vit-large-patch16-224 | 128 | 320.26 | 306.20 | +4.6% | 356.97 | 306.32 | +16.5% |
| microsoft/resnet-18 [resolution=128] | 1 | 2.11 | 2.70 | -22.0% | 2.35 | 2.75 | -14.4% |
| microsoft/resnet-18 [resolution=128] | 8 | 2.11 | 2.87 | -26.5% | 2.35 | 3.09 | -23.9% |
| microsoft/resnet-18 [resolution=128] | 16 | 2.17 | 2.76 | -21.6% | 2.62 | 2.77 | -5.5% |
| microsoft/resnet-18 [resolution=128] | 32 | 3.02 | 2.87 | +5.1% | 3.80 | 2.91 | +30.6% |
| microsoft/resnet-18 [resolution=128] | 64 | 4.81 | 4.60 | +4.6% | 6.02 | 4.60 | +30.8% |
| microsoft/resnet-18 [resolution=128] | 128 | 8.56 | 8.42 | +1.7% | 10.52 | 8.44 | +24.7% |
| microsoft/resnet-18 [resolution=224] | 1 | 2.11 | 2.83 | -25.5% | 2.35 | 2.91 | -19.2% |
| microsoft/resnet-18 [resolution=224] | 8 | 2.62 | 2.82 | -7.1% | 3.30 | 2.82 | +17.1% |
| microsoft/resnet-18 [resolution=224] | 16 | 3.93 | 3.53 | +11.4% | 5.06 | 3.53 | +43.5% |
| microsoft/resnet-18 [resolution=224] | 32 | 6.98 | 6.54 | +6.6% | 8.44 | 6.55 | +28.9% |
| microsoft/resnet-18 [resolution=224] | 64 | 12.63 | 12.48 | +1.2% | 15.00 | 12.49 | +20.1% |
| microsoft/resnet-18 [resolution=224] | 128 | 23.81 | 23.70 | +0.5% | 28.42 | 23.71 | +19.9% |
| microsoft/resnet-18 [resolution=256] | 1 | 2.11 | 2.81 | -25.0% | 2.35 | 2.87 | -18.1% |
| microsoft/resnet-18 [resolution=256] | 8 | 3.04 | 2.75 | +10.6% | 3.81 | 2.77 | +37.5% |
| microsoft/resnet-18 [resolution=256] | 16 | 4.81 | 4.39 | +9.5% | 6.03 | 4.40 | +37.1% |
| microsoft/resnet-18 [resolution=256] | 32 | 8.55 | 8.45 | +1.2% | 10.57 | 8.47 | +24.7% |
| microsoft/resnet-18 [resolution=256] | 64 | 15.99 | 16.04 | -0.3% | 19.28 | 16.04 | +20.2% |
| microsoft/resnet-18 [resolution=256] | 128 | 30.38 | 30.79 | -1.3% | 36.87 | 30.80 | +19.7% |
| microsoft/resnet-18 [resolution=512] | 1 | 2.20 | 2.75 | -20.0% | 2.70 | 2.76 | -1.8% |
| microsoft/resnet-18 [resolution=512] | 8 | 8.62 | 8.21 | +5.0% | 10.57 | 8.21 | +28.7% |
| microsoft/resnet-18 [resolution=512] | 16 | 16.08 | 15.63 | +2.9% | 19.34 | 15.64 | +23.7% |
| microsoft/resnet-18 [resolution=512] | 32 | 30.46 | 30.51 | -0.2% | 37.12 | 30.53 | +21.6% |
| microsoft/resnet-18 [resolution=512] | 64 | 59.63 | 60.55 | -1.5% | 73.22 | 60.57 | +20.9% |
| microsoft/resnet-18 [resolution=512] | 128 | 118.23 | 119.88 | -1.4% | 145.82 | 119.90 | +21.6% |
| microsoft/resnet-50 [resolution=128] | 1 | 5.35 | 6.55 | -18.3% | 5.97 | 6.58 | -9.4% |
| microsoft/resnet-50 [resolution=128] | 8 | 5.35 | 6.44 | -16.9% | 5.97 | 6.67 | -10.5% |
| microsoft/resnet-50 [resolution=128] | 16 | 5.36 | 6.49 | -17.5% | 6.09 | 6.52 | -6.7% |
| microsoft/resnet-50 [resolution=128] | 32 | 7.14 | 6.90 | +3.4% | 8.73 | 6.90 | +26.5% |
| microsoft/resnet-50 [resolution=128] | 64 | 12.03 | 12.13 | -0.8% | 14.31 | 12.14 | +17.9% |
| microsoft/resnet-50 [resolution=128] | 128 | 22.10 | 23.32 | -5.2% | 25.21 | 23.33 | +8.0% |
| microsoft/resnet-50 [resolution=224] | 1 | 5.35 | 6.58 | -18.6% | 5.97 | 6.58 | -9.4% |
| microsoft/resnet-50 [resolution=224] | 8 | 6.12 | 6.46 | -5.3% | 7.60 | 6.49 | +17.1% |
| microsoft/resnet-50 [resolution=224] | 16 | 9.76 | 9.43 | +3.5% | 11.71 | 9.44 | +24.0% |
| microsoft/resnet-50 [resolution=224] | 32 | 17.56 | 17.78 | -1.3% | 20.12 | 17.78 | +13.1% |
| microsoft/resnet-50 [resolution=224] | 64 | 32.90 | 34.10 | -3.5% | 36.68 | 34.10 | +7.6% |
| microsoft/resnet-50 [resolution=224] | 128 | 63.09 | 65.87 | -4.2% | 70.47 | 65.87 | +7.0% |
| microsoft/resnet-50 [resolution=256] | 1 | 5.35 | 6.53 | -18.1% | 5.97 | 6.57 | -9.2% |
| microsoft/resnet-50 [resolution=256] | 8 | 7.17 | 6.44 | +11.2% | 8.73 | 6.50 | +34.4% |
| microsoft/resnet-50 [resolution=256] | 16 | 12.03 | 11.40 | +5.6% | 14.29 | 11.40 | +25.3% |
| microsoft/resnet-50 [resolution=256] | 32 | 22.06 | 22.08 | -0.1% | 25.22 | 22.08 | +14.2% |
| microsoft/resnet-50 [resolution=256] | 64 | 41.92 | 42.39 | -1.1% | 47.24 | 42.40 | +11.4% |
| microsoft/resnet-50 [resolution=256] | 128 | 81.50 | 82.49 | -1.2% | 91.89 | 82.49 | +11.4% |
| microsoft/resnet-50 [resolution=512] | 1 | 5.35 | 6.50 | -17.7% | 6.24 | 6.58 | -5.2% |
| microsoft/resnet-50 [resolution=512] | 8 | 22.19 | 21.89 | +1.4% | 25.21 | 21.90 | +15.1% |
| microsoft/resnet-50 [resolution=512] | 16 | 42.02 | 42.05 | -0.1% | 47.28 | 42.06 | +12.4% |
| microsoft/resnet-50 [resolution=512] | 32 | 81.52 | 82.32 | -1.0% | 92.06 | 82.32 | +11.8% |
| microsoft/resnet-50 [resolution=512] | 64 | 160.41 | 162.54 | -1.3% | 184.27 | 162.63 | +13.3% |
| microsoft/resnet-50 [resolution=512] | 128 | 318.12 | 320.95 | -0.9% | 370.34 | 320.96 | +15.4% |
| openai-community/gpt2 [max_new_tokens=128, seq_len=128] | 1 | 810.02 | 923.33 | -12.3% | 824.93 | 923.77 | -10.7% |
| openai-community/gpt2 [max_new_tokens=128, seq_len=128] | 8 | 853.69 | 932.27 | -8.4% | 860.46 | 934.11 | -7.9% |
| openai-community/gpt2 [max_new_tokens=128, seq_len=128] | 16 | 865.48 | 944.64 | -8.4% | 865.48 | 946.59 | -8.6% |
| openai-community/gpt2 [max_new_tokens=128, seq_len=128] | 32 | 909.20 | 985.66 | -7.8% | 951.88 | 992.55 | -4.1% |
| openai-community/gpt2 [max_new_tokens=128, seq_len=128] | 64 | 1106.20 | 1013.57 | +9.1% | 1128.10 | 1014.23 | +11.2% |
| openai-community/gpt2 [max_new_tokens=128, seq_len=128] | 128 | 1537.11 | 1451.76 | +5.9% | 1798.25 | 1451.87 | +23.9% |
| openai-community/gpt2 [max_new_tokens=128, seq_len=256] | 1 | 808.93 | 946.87 | -14.6% | 823.87 | 947.15 | -13.0% |
| openai-community/gpt2 [max_new_tokens=128, seq_len=256] | 8 | 857.52 | 951.95 | -9.9% | 866.49 | 954.68 | -9.2% |
| openai-community/gpt2 [max_new_tokens=128, seq_len=256] | 16 | 895.90 | 952.39 | -5.9% | 895.90 | 963.34 | -7.0% |
| openai-community/gpt2 [max_new_tokens=128, seq_len=256] | 32 | 1020.57 | 1026.57 | -0.6% | 1161.17 | 1027.47 | +13.0% |
| openai-community/gpt2 [max_new_tokens=128, seq_len=256] | 64 | 1496.28 | 1189.30 | +25.8% | 1562.22 | 1189.31 | +31.4% |
| openai-community/gpt2 [max_new_tokens=128, seq_len=256] | 128 | 2418.42 | 2166.34 | +11.6% | 2724.75 | 2167.09 | +25.7% |
| openai-community/gpt2 [max_new_tokens=128, seq_len=512] | 1 | 6.42 | 934.58 | — | 7.25 | 945.36 | — |
| openai-community/gpt2 [max_new_tokens=128, seq_len=512] | 8 | 29.82 | 983.64 | — | 33.24 | 989.91 | — |
| openai-community/gpt2 [max_new_tokens=128, seq_len=512] | 16 | 56.67 | 987.87 | — | 63.16 | 993.12 | — |
| openai-community/gpt2 [max_new_tokens=128, seq_len=512] | 32 | 108.84 | 1100.27 | — | 121.31 | 1100.31 | — |
| openai-community/gpt2 [max_new_tokens=128, seq_len=512] | 64 | 217.70 | 1907.96 | — | 242.66 | 1907.98 | — |
| openai-community/gpt2 [max_new_tokens=128, seq_len=512] | 128 | 435.04 | 3613.62 | — | 484.92 | 3613.76 | — |
| openai-community/gpt2 [max_new_tokens=256, seq_len=128] | 1 | 1619.35 | 1837.04 | -11.9% | 1649.26 | 1837.32 | -10.2% |
| openai-community/gpt2 [max_new_tokens=256, seq_len=128] | 8 | 1704.72 | 1838.23 | -7.3% | 1720.89 | 1838.77 | -6.4% |
| openai-community/gpt2 [max_new_tokens=256, seq_len=128] | 16 | 1740.59 | 1849.21 | -5.9% | 1740.59 | 1855.47 | -6.2% |
| openai-community/gpt2 [max_new_tokens=256, seq_len=128] | 32 | 1881.87 | 1928.37 | -2.4% | 2061.76 | 1936.45 | +6.5% |
| openai-community/gpt2 [max_new_tokens=256, seq_len=128] | 64 | 2503.09 | 2054.28 | +21.8% | 2587.14 | 2055.18 | +25.9% |
| openai-community/gpt2 [max_new_tokens=256, seq_len=128] | 128 | 3752.07 | 3356.22 | +11.8% | 4304.89 | 3356.63 | +28.3% |
| openai-community/gpt2 [max_new_tokens=256, seq_len=256] | 1 | 1617.06 | 1859.16 | -13.0% | 1647.00 | 1861.17 | -11.5% |
| openai-community/gpt2 [max_new_tokens=256, seq_len=256] | 8 | 1706.31 | 1861.26 | -8.3% | 1723.69 | 1865.36 | -7.6% |
| openai-community/gpt2 [max_new_tokens=256, seq_len=256] | 16 | 1785.34 | 1880.52 | -5.1% | 1785.34 | 1883.05 | -5.2% |
| openai-community/gpt2 [max_new_tokens=256, seq_len=256] | 32 | 2074.20 | 1975.20 | +5.0% | 2449.46 | 1980.31 | +23.7% |
| openai-community/gpt2 [max_new_tokens=256, seq_len=256] | 64 | 3223.64 | 2536.32 | +27.1% | 3394.54 | 2536.80 | +33.8% |
| openai-community/gpt2 [max_new_tokens=256, seq_len=256] | 128 | 5395.14 | 4655.87 | +15.9% | 6027.17 | 4656.29 | +29.4% |
| openai-community/gpt2 [max_new_tokens=256, seq_len=512] | 1 | 6.42 | 1863.70 | — | 7.25 | 1865.91 | — |
| openai-community/gpt2 [max_new_tokens=256, seq_len=512] | 8 | 29.82 | 1916.54 | — | 33.24 | 1921.56 | — |
| openai-community/gpt2 [max_new_tokens=256, seq_len=512] | 16 | 56.67 | 1912.67 | — | 63.16 | 1913.84 | — |
| openai-community/gpt2 [max_new_tokens=256, seq_len=512] | 32 | 108.84 | 2180.10 | — | 121.31 | 2182.57 | — |
| openai-community/gpt2 [max_new_tokens=256, seq_len=512] | 64 | 217.70 | 3841.98 | — | 242.66 | 3842.54 | — |
| openai-community/gpt2 [max_new_tokens=256, seq_len=512] | 128 | 435.04 | 7296.53 | — | 484.92 | 7297.17 | — |
| openai-community/gpt2 [max_new_tokens=512, seq_len=128] | 1 | 4.57 | 3641.42 | — | 5.09 | 3652.15 | — |
| openai-community/gpt2 [max_new_tokens=512, seq_len=128] | 8 | 9.34 | 3669.27 | — | 10.41 | 3673.82 | — |
| openai-community/gpt2 [max_new_tokens=512, seq_len=128] | 16 | 15.28 | 3671.81 | — | 17.03 | 3675.21 | — |
| openai-community/gpt2 [max_new_tokens=512, seq_len=128] | 32 | 28.46 | 3817.09 | — | 31.72 | 3824.86 | — |
| openai-community/gpt2 [max_new_tokens=512, seq_len=128] | 64 | 54.29 | 5041.66 | — | 60.51 | 5048.87 | — |
| openai-community/gpt2 [max_new_tokens=512, seq_len=128] | 128 | 104.23 | 8934.99 | — | 116.18 | 8935.79 | — |
| openai-community/gpt2 [max_new_tokens=512, seq_len=256] | 1 | 4.76 | 3689.71 | — | 5.67 | 3694.32 | — |
| openai-community/gpt2 [max_new_tokens=512, seq_len=256] | 8 | 15.48 | 3719.81 | — | 17.26 | 3737.50 | — |
| openai-community/gpt2 [max_new_tokens=512, seq_len=256] | 16 | 28.74 | 3714.12 | — | 32.03 | 3721.77 | — |
| openai-community/gpt2 [max_new_tokens=512, seq_len=256] | 32 | 54.59 | 4002.84 | — | 60.84 | 4010.48 | — |
| openai-community/gpt2 [max_new_tokens=512, seq_len=256] | 64 | 104.98 | 6113.63 | — | 117.01 | 6113.78 | — |
| openai-community/gpt2 [max_new_tokens=512, seq_len=256] | 128 | 208.55 | 11426.51 | — | 232.46 | 11427.35 | — |
| openai-community/gpt2 [max_new_tokens=512, seq_len=512] | 1 | 6.42 | 3697.10 | — | 7.25 | 3710.82 | — |
| openai-community/gpt2 [max_new_tokens=512, seq_len=512] | 8 | 29.82 | 3786.63 | — | 33.24 | 3789.14 | — |
| openai-community/gpt2 [max_new_tokens=512, seq_len=512] | 16 | 56.67 | 3741.34 | — | 63.16 | 3752.18 | — |
| openai-community/gpt2 [max_new_tokens=512, seq_len=512] | 32 | 108.84 | 4783.15 | — | 121.31 | 4785.17 | — |
| openai-community/gpt2 [max_new_tokens=512, seq_len=512] | 64 | 217.70 | 8593.32 | — | 242.66 | 8593.98 | — |
| openai-community/gpt2 [max_new_tokens=512, seq_len=512] | 128 | 435.04 | 16476.92 | — | 484.92 | 16477.92 | — |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=128] | 1 | 1232.02 | 1696.75 | -27.4% | 1246.83 | 1699.56 | -26.6% |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=128] | 8 | 1326.24 | 1721.74 | -23.0% | 1547.90 | 1723.75 | -10.2% |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=128] | 16 | 1399.28 | 1745.48 | -19.8% | 1449.37 | 1745.90 | -17.0% |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=128] | 32 | 1589.01 | 1846.63 | -14.0% | 1814.45 | 1856.06 | -2.2% |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=128] | 64 | 2201.72 | 2024.28 | +8.8% | 2468.72 | 2025.05 | +21.9% |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=128] | 128 | 3789.31 | 3570.06 | +6.1% | 4335.63 | 3570.54 | +21.4% |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=256] | 1 | 1229.55 | 1741.91 | -29.4% | 1240.79 | 1747.20 | -29.0% |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=256] | 8 | 1348.29 | 1759.82 | -23.4% | 1650.61 | 1763.87 | -6.4% |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=256] | 16 | 1525.83 | 1799.21 | -15.2% | 1713.05 | 1799.53 | -4.8% |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=256] | 32 | 2082.70 | 1946.21 | +7.0% | 2441.73 | 1951.41 | +25.1% |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=256] | 64 | 3417.41 | 2917.61 | +17.1% | 3690.16 | 2917.65 | +26.5% |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=256] | 128 | 6083.53 | 5458.13 | +11.5% | 6629.51 | 5458.30 | +21.5% |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=512] | 1 | 16.30 | 1724.58 | — | 18.17 | 1727.93 | — |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=512] | 8 | 85.48 | 1792.57 | — | 95.28 | 1794.54 | — |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=512] | 16 | 165.09 | 1884.73 | — | 184.02 | 1886.31 | — |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=512] | 32 | 324.45 | 2654.49 | — | 361.65 | 2655.16 | — |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=512] | 64 | 646.50 | 4808.18 | — | 720.62 | 4808.22 | — |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=128] | 1 | 2462.23 | 3386.65 | -27.3% | 2492.67 | 3392.18 | -26.5% |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=128] | 8 | 2653.26 | 3391.52 | -21.8% | 3177.16 | 3395.93 | -6.4% |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=128] | 16 | 2870.69 | 3420.87 | -16.1% | 3104.24 | 3428.80 | -9.5% |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=128] | 32 | 3554.25 | 3610.15 | -1.5% | 4134.24 | 3618.03 | +14.3% |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=128] | 64 | 5374.26 | 4609.21 | +16.6% | 5901.96 | 4613.28 | +27.9% |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=128] | 128 | 9380.17 | 8366.88 | +12.1% | 10440.82 | 8367.87 | +24.8% |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=256] | 1 | 2457.02 | 3472.19 | -29.2% | 2480.37 | 3477.94 | -28.7% |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=256] | 8 | 2676.52 | 3463.60 | -22.7% | 3365.46 | 3468.65 | -3.0% |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=256] | 16 | 3087.52 | 3507.98 | -12.0% | 3594.08 | 3510.06 | +2.4% |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=256] | 32 | 4469.51 | 3865.31 | +15.6% | 5314.88 | 3868.15 | +37.4% |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=256] | 64 | 7659.19 | 6276.14 | +22.0% | 8189.97 | 6278.70 | +30.4% |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=256] | 128 | 13675.13 | 11827.13 | +15.6% | 14710.85 | 11827.30 | +24.4% |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=512] | 1 | 16.30 | 3461.09 | — | 18.17 | 3466.38 | — |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=512] | 8 | 85.48 | 3514.20 | — | 95.28 | 3514.99 | — |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=512] | 16 | 165.09 | 3602.38 | — | 184.02 | 3604.86 | — |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=512] | 32 | 324.45 | 5370.09 | — | 361.65 | 5370.75 | — |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=512] | 64 | 646.50 | 9734.25 | — | 720.62 | 9734.49 | — |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=128] | 1 | 9.16 | 6943.68 | — | 10.21 | 6946.93 | — |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=128] | 8 | 24.69 | 6889.83 | — | 27.52 | 6923.51 | — |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=128] | 16 | 43.92 | 6927.61 | — | 48.96 | 6933.18 | — |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=128] | 32 | 82.51 | 7905.60 | — | 91.97 | 7919.80 | — |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=128] | 64 | 158.73 | 12129.15 | — | 176.93 | 12130.09 | — |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=128] | 128 | 311.59 | 22710.51 | — | 347.32 | 22711.62 | — |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=256] | 1 | 10.44 | 6857.82 | — | 11.96 | 6858.22 | — |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=256] | 8 | 44.09 | 6797.44 | — | 49.14 | 6825.77 | — |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=256] | 16 | 83.18 | 6889.50 | — | 92.72 | 6920.21 | — |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=256] | 32 | 159.68 | 8886.41 | — | 177.98 | 8894.32 | — |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=256] | 64 | 313.36 | 15336.91 | — | 349.28 | 15338.04 | — |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=256] | 128 | 623.32 | 29434.24 | — | 694.79 | 29436.55 | — |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=512] | 1 | 16.30 | 6836.33 | — | 18.17 | 6836.67 | — |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=512] | 8 | 85.48 | 6880.51 | — | 95.28 | 6888.43 | — |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=512] | 16 | 165.09 | 7474.87 | — | 184.02 | 7479.70 | — |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=512] | 32 | 324.45 | 11981.63 | — | 361.65 | 11982.19 | — |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=512] | 64 | 646.50 | 21947.43 | — | 720.62 | 21948.46 | — |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=128] | 1 | 2999.50 | 3230.27 | -7.1% | 3016.35 | 3231.97 | -6.7% |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=128] | 8 | 3223.38 | 3360.49 | -4.1% | 3247.19 | 3366.41 | -3.5% |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=128] | 16 | 3458.29 | 3405.57 | +1.5% | 3630.00 | 3408.54 | +6.5% |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=128] | 32 | 4078.27 | 3848.67 | +6.0% | 4184.10 | 3852.92 | +8.6% |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=128] | 64 | 6086.77 | 6151.95 | -1.1% | 6958.82 | 6151.98 | +13.1% |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=256] | 1 | 3000.25 | 3261.16 | -8.0% | 3017.25 | 3272.28 | -7.8% |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=256] | 8 | 3292.13 | 3420.42 | -3.8% | 3359.17 | 3422.46 | -1.8% |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=256] | 16 | 3913.08 | 3566.95 | +9.7% | 4470.80 | 3573.56 | +25.1% |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=256] | 32 | 5743.64 | 5220.08 | +10.0% | 6111.78 | 5220.31 | +17.1% |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=256] | 64 | 9725.06 | 9178.93 | +5.9% | 10516.91 | 9179.56 | +14.6% |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=512] | 1 | 56.37 | 3261.68 | — | 62.84 | 3263.84 | — |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=512] | 8 | 316.00 | 3586.96 | — | 352.23 | 3603.58 | — |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=512] | 16 | 630.21 | 5002.31 | — | 702.47 | 5002.43 | — |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=512] | 32 | 1265.17 | 8275.65 | — | 1410.22 | 8275.87 | — |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=128] | 1 | 5999.56 | 6519.78 | -8.0% | 6033.18 | 6519.79 | -7.5% |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=128] | 8 | 6438.90 | 6642.34 | -3.1% | 6516.85 | 6644.02 | -1.9% |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=128] | 16 | 7199.85 | 6727.50 | +7.0% | 7919.33 | 6728.30 | +17.7% |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=128] | 32 | 9462.13 | 8447.03 | +12.0% | 9911.69 | 8452.87 | +17.3% |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=128] | 64 | 15081.83 | 14099.28 | +7.0% | 16701.87 | 14099.50 | +18.5% |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=256] | 1 | 6000.73 | 6421.00 | -6.5% | 6034.54 | 6422.77 | -6.0% |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=256] | 8 | 6517.43 | 6632.86 | -1.7% | 6675.22 | 6638.96 | +0.5% |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=256] | 16 | 7996.72 | 7363.27 | +8.6% | 9487.31 | 7363.67 | +28.8% |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=256] | 32 | 12571.51 | 11039.11 | +13.9% | 13531.35 | 11039.14 | +22.6% |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=512] | 1 | 56.37 | 6431.19 | — | 62.84 | 6439.60 | — |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=512] | 8 | 316.00 | 6842.04 | — | 352.23 | 6849.49 | — |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=512] | 16 | 630.21 | 10005.51 | — | 702.47 | 10005.79 | — |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=512] | 32 | 1265.17 | 16543.88 | — | 1410.22 | 16544.06 | — |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=128] | 1 | 22.35 | 12962.58 | — | 26.90 | 12981.48 | — |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=128] | 8 | 87.90 | 13188.53 | — | 97.98 | 13237.49 | — |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=128] | 16 | 161.00 | 14845.96 | — | 179.45 | 14855.06 | — |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=128] | 32 | 309.90 | 21285.69 | — | 345.43 | 21289.86 | — |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=256] | 1 | 30.99 | 12867.25 | — | 37.76 | 12881.51 | — |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=256] | 8 | 161.17 | 13203.32 | — | 179.64 | 13222.96 | — |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=256] | 16 | 309.02 | 16697.23 | — | 344.45 | 16700.63 | — |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=256] | 32 | 618.63 | 26334.08 | — | 689.55 | 26334.26 | — |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=512] | 1 | 56.37 | 12842.85 | — | 62.84 | 12846.13 | — |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=512] | 8 | 316.00 | 14375.46 | — | 352.23 | 14379.27 | — |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=512] | 16 | 630.21 | 21845.87 | — | 702.47 | 21846.81 | — |

## 3. 구간별 비율 (predicted / measured)
| model | batch | h2d | compute | d2h | host_gap (실측) | sync_ms (예측) | 비율 | 비고 |
|---|---|---|---|---|---|---|---|---|
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=128] | 1 | 0.023 | — | 0.061 | 0.07 | — | — |  |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=128] | 8 | 0.030 | — | 0.076 | 0.08 | — | — |  |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=128] | 16 | 0.042 | — | 0.092 | 0.08 | — | — |  |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=128] | 32 | 0.060 | — | 0.132 | 0.08 | — | — |  |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=128] | 64 | 0.102 | — | 0.189 | 0.08 | — | — |  |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=128] | 128 | 0.182 | — | 0.353 | 0.07 | — | — |  |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=256] | 1 | 0.022 | — | 0.061 | 0.08 | — | — |  |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=256] | 8 | 0.036 | — | 0.076 | 0.09 | — | — |  |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=256] | 16 | 0.057 | — | 0.097 | 0.08 | — | — |  |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=256] | 32 | 0.097 | — | 0.135 | 0.09 | — | — |  |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=256] | 64 | 0.173 | — | 0.205 | 0.08 | — | — |  |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=256] | 128 | 0.317 | — | 0.340 | 0.09 | — | — |  |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=512] | 1 | 0.026 | — | 0.060 | 0.08 | — | — |  |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=512] | 8 | 0.059 | — | 0.066 | 0.09 | — | — |  |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=512] | 16 | 0.102 | — | 0.096 | 0.11 | — | — |  |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=512] | 32 | 0.181 | — | 0.120 | 0.09 | — | — |  |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=512] | 64 | 0.312 | — | 0.205 | 0.09 | — | — |  |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=512] | 128 | 0.475 | — | 0.347 | 0.12 | — | — |  |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=128] | 1 | 0.023 | — | 0.062 | 0.09 | — | — |  |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=128] | 8 | 0.032 | — | 0.097 | 0.09 | — | — |  |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=128] | 16 | 0.042 | — | 0.127 | 0.09 | — | — |  |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=128] | 32 | 0.062 | — | 0.180 | 0.09 | — | — |  |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=128] | 64 | 0.103 | — | 0.333 | 0.10 | — | — |  |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=128] | 128 | 0.190 | — | 0.555 | 0.10 | — | — |  |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=256] | 1 | 0.023 | — | 0.061 | 0.10 | — | — |  |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=256] | 8 | 0.043 | — | 0.074 | 0.09 | — | — |  |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=256] | 16 | 0.061 | — | 0.130 | 0.09 | — | — |  |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=256] | 32 | 0.101 | — | 0.197 | 0.11 | — | — |  |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=256] | 64 | 0.183 | — | 0.323 | 0.08 | — | — |  |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=256] | 128 | 0.332 | — | 0.552 | 0.13 | — | — |  |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=512] | 1 | 0.026 | — | 0.061 | 0.08 | — | — |  |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=512] | 8 | 0.064 | — | 0.092 | 0.10 | — | — |  |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=512] | 16 | 0.105 | — | 0.132 | 0.10 | — | — |  |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=512] | 32 | 0.172 | — | 0.200 | 0.08 | — | — |  |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=512] | 64 | 0.312 | — | 0.352 | 0.12 | — | — |  |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=512] | 128 | 0.478 | — | 0.540 | 0.17 | — | — |  |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=128] | 1 | 0.022 | — | 0.065 | 0.12 | — | — |  |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=128] | 8 | 0.031 | — | 0.137 | 0.12 | — | — |  |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=128] | 16 | 0.040 | — | 0.205 | 0.12 | — | — |  |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=128] | 32 | 0.061 | — | 0.355 | 0.13 | — | — |  |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=128] | 64 | 0.102 | — | 0.550 | 0.12 | — | — |  |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=128] | 128 | 0.177 | — | 0.699 | 0.18 | — | — |  |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=256] | 1 | 0.022 | — | 0.063 | 0.12 | — | — |  |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=256] | 8 | 0.039 | — | 0.131 | 0.12 | — | — |  |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=256] | 16 | 0.060 | — | 0.202 | 0.12 | — | — |  |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=256] | 32 | 0.101 | — | 0.351 | 0.09 | — | — |  |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=256] | 64 | 0.179 | — | 0.555 | 0.14 | — | — |  |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=256] | 128 | 0.313 | — | 0.692 | 0.22 | — | — |  |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=512] | 1 | 0.026 | — | 0.063 | 0.12 | — | — |  |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=512] | 8 | 0.061 | — | 0.127 | 0.12 | — | — |  |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=512] | 16 | 0.101 | — | 0.188 | 0.13 | — | — |  |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=512] | 32 | 0.179 | — | 0.356 | 0.12 | — | — |  |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=512] | 64 | 0.324 | — | 0.543 | 0.18 | — | — |  |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=512] | 128 | 0.481 | — | 0.702 | 0.30 | — | — |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=128] | 1 | 0.021 | — | 0.061 | 0.08 | — | — |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=128] | 8 | 0.030 | — | 0.077 | 0.07 | — | — |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=128] | 16 | 0.041 | — | 0.097 | 0.08 | — | — |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=128] | 32 | 0.061 | — | 0.140 | 0.08 | — | — |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=128] | 64 | 0.100 | — | 0.201 | 0.08 | — | — |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=128] | 128 | 0.179 | — | 0.333 | 0.08 | — | — |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=256] | 1 | 0.023 | — | 0.060 | 0.07 | — | — |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=256] | 8 | 0.040 | — | 0.079 | 0.08 | — | — |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=256] | 16 | 0.061 | — | 0.095 | 0.08 | — | — |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=256] | 32 | 0.099 | — | 0.132 | 0.08 | — | — |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=256] | 64 | 0.180 | — | 0.201 | 0.08 | — | — |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=256] | 128 | 0.319 | — | 0.338 | 0.10 | — | — |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=512] | 1 | 0.025 | — | 0.060 | 0.08 | — | — |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=512] | 8 | 0.062 | — | 0.075 | 0.08 | — | — |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=512] | 16 | 0.102 | — | 0.097 | 0.09 | — | — |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=512] | 32 | 0.193 | — | 0.128 | 0.08 | — | — |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=512] | 64 | 0.326 | — | 0.198 | 0.08 | — | — |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=512] | 128 | 0.482 | — | 0.340 | 0.12 | — | — |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=128] | 1 | 0.022 | — | 0.063 | 0.08 | — | — |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=128] | 8 | 0.030 | — | 0.098 | 0.09 | — | — |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=128] | 16 | 0.038 | — | 0.131 | 0.09 | — | — |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=128] | 32 | 0.060 | — | 0.213 | 0.10 | — | — |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=128] | 64 | 0.097 | — | 0.351 | 0.08 | — | — |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=128] | 128 | 0.182 | — | 0.546 | 0.10 | — | — |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=256] | 1 | 0.023 | — | 0.059 | 0.08 | — | — |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=256] | 8 | 0.040 | — | 0.097 | 0.10 | — | — |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=256] | 16 | 0.062 | — | 0.136 | 0.09 | — | — |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=256] | 32 | 0.100 | — | 0.202 | 0.09 | — | — |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=256] | 64 | 0.174 | — | 0.348 | 0.09 | — | — |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=256] | 128 | 0.319 | — | 0.552 | 0.13 | — | — |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=512] | 1 | 0.025 | — | 0.062 | 0.08 | — | — |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=512] | 8 | 0.062 | — | 0.097 | 0.10 | — | — |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=512] | 16 | 0.100 | — | 0.132 | 0.10 | — | — |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=512] | 32 | 0.180 | — | 0.201 | 0.09 | — | — |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=512] | 64 | 0.314 | — | 0.334 | 0.11 | — | — |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=512] | 128 | 0.482 | — | 0.549 | 0.17 | — | — |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=128] | 1 | 0.021 | — | 0.064 | 0.10 | — | — |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=128] | 8 | 0.030 | — | 0.129 | 0.11 | — | — |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=128] | 16 | 0.040 | — | 0.196 | 0.11 | — | — |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=128] | 32 | 0.060 | — | 0.353 | 0.11 | — | — |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=128] | 64 | 0.099 | — | 0.546 | 0.12 | — | — |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=128] | 128 | 0.183 | — | 0.688 | 0.18 | — | — |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=256] | 1 | 0.023 | — | 0.065 | 0.12 | — | — |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=256] | 8 | 0.041 | — | 0.130 | 0.11 | — | — |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=256] | 16 | 0.061 | — | 0.208 | 0.11 | — | — |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=256] | 32 | 0.101 | — | 0.333 | 0.09 | — | — |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=256] | 64 | 0.182 | — | 0.541 | 0.14 | — | — |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=256] | 128 | 0.320 | — | 0.702 | 0.22 | — | — |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=512] | 1 | 0.025 | — | 0.067 | 0.11 | — | — |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=512] | 8 | 0.062 | — | 0.135 | 0.11 | — | — |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=512] | 16 | 0.098 | — | 0.201 | 0.09 | — | — |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=512] | 32 | 0.182 | — | 0.343 | 0.12 | — | — |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=512] | 64 | 0.315 | — | 0.560 | 0.18 | — | — |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=512] | 128 | 0.477 | — | 0.699 | 0.29 | — | — |  |
| facebook/opt-125m [max_new_tokens=128, seq_len=128] | 1 | 0.021 | — | 0.061 | 0.07 | — | — |  |
| facebook/opt-125m [max_new_tokens=128, seq_len=128] | 8 | 0.031 | — | 0.079 | 0.07 | — | — |  |
| facebook/opt-125m [max_new_tokens=128, seq_len=128] | 16 | 0.042 | — | 0.096 | 0.07 | — | — |  |
| facebook/opt-125m [max_new_tokens=128, seq_len=128] | 32 | 0.062 | — | 0.130 | 0.07 | — | — |  |
| facebook/opt-125m [max_new_tokens=128, seq_len=128] | 64 | 0.101 | — | 0.210 | 0.07 | — | — |  |
| facebook/opt-125m [max_new_tokens=128, seq_len=128] | 128 | 0.177 | — | 0.354 | 0.08 | — | — |  |
| facebook/opt-125m [max_new_tokens=128, seq_len=256] | 1 | 0.023 | — | 0.060 | 0.07 | — | — |  |
| facebook/opt-125m [max_new_tokens=128, seq_len=256] | 8 | 0.041 | — | 0.077 | 0.08 | — | — |  |
| facebook/opt-125m [max_new_tokens=128, seq_len=256] | 16 | 0.060 | — | 0.095 | 0.07 | — | — |  |
| facebook/opt-125m [max_new_tokens=128, seq_len=256] | 32 | 0.105 | — | 0.135 | 0.07 | — | — |  |
| facebook/opt-125m [max_new_tokens=128, seq_len=256] | 64 | 0.181 | — | 0.209 | 0.08 | — | — |  |
| facebook/opt-125m [max_new_tokens=128, seq_len=256] | 128 | 0.320 | — | 0.345 | 0.08 | — | — |  |
| facebook/opt-125m [max_new_tokens=128, seq_len=512] | 1 | 0.027 | — | 0.061 | 0.08 | — | — |  |
| facebook/opt-125m [max_new_tokens=128, seq_len=512] | 8 | 0.061 | — | 0.079 | 0.07 | — | — |  |
| facebook/opt-125m [max_new_tokens=128, seq_len=512] | 16 | 0.102 | — | 0.083 | 0.08 | — | — |  |
| facebook/opt-125m [max_new_tokens=128, seq_len=512] | 32 | 0.186 | — | 0.128 | 0.07 | — | — |  |
| facebook/opt-125m [max_new_tokens=128, seq_len=512] | 64 | 0.320 | — | 0.219 | 0.08 | — | — |  |
| facebook/opt-125m [max_new_tokens=128, seq_len=512] | 128 | 0.474 | — | 0.369 | 0.09 | — | — |  |
| facebook/opt-125m [max_new_tokens=256, seq_len=128] | 1 | 0.021 | — | 0.061 | 0.08 | — | — |  |
| facebook/opt-125m [max_new_tokens=256, seq_len=128] | 8 | 0.031 | — | 0.099 | 0.08 | — | — |  |
| facebook/opt-125m [max_new_tokens=256, seq_len=128] | 16 | 0.041 | — | 0.132 | 0.08 | — | — |  |
| facebook/opt-125m [max_new_tokens=256, seq_len=128] | 32 | 0.060 | — | 0.211 | 0.08 | — | — |  |
| facebook/opt-125m [max_new_tokens=256, seq_len=128] | 64 | 0.102 | — | 0.369 | 0.08 | — | — |  |
| facebook/opt-125m [max_new_tokens=256, seq_len=128] | 128 | 0.184 | — | 0.563 | 0.08 | — | — |  |
| facebook/opt-125m [max_new_tokens=256, seq_len=256] | 1 | 0.023 | — | 0.061 | 0.07 | — | — |  |
| facebook/opt-125m [max_new_tokens=256, seq_len=256] | 8 | 0.041 | — | 0.093 | 0.08 | — | — |  |
| facebook/opt-125m [max_new_tokens=256, seq_len=256] | 16 | 0.060 | — | 0.132 | 0.08 | — | — |  |
| facebook/opt-125m [max_new_tokens=256, seq_len=256] | 32 | 0.102 | — | 0.209 | 0.08 | — | — |  |
| facebook/opt-125m [max_new_tokens=256, seq_len=256] | 64 | 0.183 | — | 0.352 | 0.08 | — | — |  |
| facebook/opt-125m [max_new_tokens=256, seq_len=256] | 128 | 0.319 | — | 0.570 | 0.08 | — | — |  |
| facebook/opt-125m [max_new_tokens=256, seq_len=512] | 1 | 0.026 | — | 0.061 | 0.07 | — | — |  |
| facebook/opt-125m [max_new_tokens=256, seq_len=512] | 8 | 0.061 | — | 0.076 | 0.08 | — | — |  |
| facebook/opt-125m [max_new_tokens=256, seq_len=512] | 16 | 0.100 | — | 0.136 | 0.08 | — | — |  |
| facebook/opt-125m [max_new_tokens=256, seq_len=512] | 32 | 0.181 | — | 0.198 | 0.08 | — | — |  |
| facebook/opt-125m [max_new_tokens=256, seq_len=512] | 64 | 0.323 | — | 0.367 | 0.09 | — | — |  |
| facebook/opt-125m [max_new_tokens=256, seq_len=512] | 128 | 0.487 | — | 0.560 | 0.10 | — | — |  |
| facebook/opt-125m [max_new_tokens=512, seq_len=128] | 1 | 0.021 | — | 0.049 | 0.09 | — | — |  |
| facebook/opt-125m [max_new_tokens=512, seq_len=128] | 8 | 0.030 | — | 0.127 | 0.08 | — | — |  |
| facebook/opt-125m [max_new_tokens=512, seq_len=128] | 16 | 0.040 | — | 0.199 | 0.09 | — | — |  |
| facebook/opt-125m [max_new_tokens=512, seq_len=128] | 32 | 0.060 | — | 0.356 | 0.09 | — | — |  |
| facebook/opt-125m [max_new_tokens=512, seq_len=128] | 64 | 0.100 | — | 0.561 | 0.09 | — | — |  |
| facebook/opt-125m [max_new_tokens=512, seq_len=128] | 128 | 0.178 | — | 0.721 | 0.10 | — | — |  |
| facebook/opt-125m [max_new_tokens=512, seq_len=256] | 1 | 0.023 | — | 0.066 | 0.09 | — | — |  |
| facebook/opt-125m [max_new_tokens=512, seq_len=256] | 8 | 0.040 | — | 0.133 | 0.08 | — | — |  |
| facebook/opt-125m [max_new_tokens=512, seq_len=256] | 16 | 0.061 | — | 0.208 | 0.08 | — | — |  |
| facebook/opt-125m [max_new_tokens=512, seq_len=256] | 32 | 0.100 | — | 0.354 | 0.10 | — | — |  |
| facebook/opt-125m [max_new_tokens=512, seq_len=256] | 64 | 0.181 | — | 0.576 | 0.09 | — | — |  |
| facebook/opt-125m [max_new_tokens=512, seq_len=256] | 128 | 0.318 | — | 0.712 | 0.11 | — | — |  |
| facebook/opt-125m [max_new_tokens=512, seq_len=512] | 1 | 0.025 | — | 0.065 | 0.08 | — | — |  |
| facebook/opt-125m [max_new_tokens=512, seq_len=512] | 8 | 0.061 | — | 0.115 | 0.09 | — | — |  |
| facebook/opt-125m [max_new_tokens=512, seq_len=512] | 16 | 0.102 | — | 0.195 | 0.09 | — | — |  |
| facebook/opt-125m [max_new_tokens=512, seq_len=512] | 32 | 0.187 | — | 0.358 | 0.09 | — | — |  |
| facebook/opt-125m [max_new_tokens=512, seq_len=512] | 64 | 0.320 | — | 0.525 | 0.11 | — | — |  |
| facebook/opt-125m [max_new_tokens=512, seq_len=512] | 128 | 0.478 | — | 0.702 | 0.09 | — | — |  |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=128] | 1 | 0.022 | — | 0.058 | 0.08 | — | — |  |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=128] | 8 | 0.031 | — | 0.073 | 0.09 | — | — |  |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=128] | 16 | 0.040 | — | 0.089 | 0.09 | — | — |  |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=128] | 32 | 0.061 | — | 0.126 | 0.09 | — | — |  |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=128] | 64 | 0.102 | — | 0.190 | 0.08 | — | — |  |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=256] | 1 | 0.021 | — | 0.059 | 0.10 | — | — |  |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=256] | 8 | 0.028 | — | 0.090 | 0.10 | — | — |  |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=256] | 16 | 0.040 | — | 0.115 | 0.10 | — | — |  |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=256] | 32 | 0.061 | — | 0.183 | 0.11 | — | — |  |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=256] | 64 | 0.105 | — | 0.292 | 0.09 | — | — |  |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=512] | 1 | 0.021 | — | 0.064 | 0.13 | — | — |  |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=512] | 8 | 0.030 | — | 0.117 | 0.13 | — | — |  |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=512] | 16 | 0.040 | — | 0.165 | 0.14 | — | — |  |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=512] | 32 | 0.060 | — | 0.327 | 0.13 | — | — |  |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=128] | 1 | 0.022 | — | 0.059 | 0.08 | — | — |  |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=128] | 8 | 0.039 | — | 0.075 | 0.09 | — | — |  |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=128] | 16 | 0.060 | — | 0.092 | 0.09 | — | — |  |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=128] | 32 | 0.097 | — | 0.127 | 0.08 | — | — |  |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=128] | 64 | 0.180 | — | 0.188 | 0.11 | — | — |  |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=256] | 1 | 0.023 | — | 0.061 | 0.10 | — | — |  |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=256] | 8 | 0.041 | — | 0.088 | 0.11 | — | — |  |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=256] | 16 | 0.059 | — | 0.128 | 0.11 | — | — |  |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=256] | 32 | 0.102 | — | 0.192 | 0.09 | — | — |  |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=512] | 1 | 0.023 | — | 0.064 | 0.11 | — | — |  |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=512] | 8 | 0.040 | — | 0.120 | 0.13 | — | — |  |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=512] | 16 | 0.061 | — | 0.185 | 0.12 | — | — |  |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=512] | 32 | 0.105 | — | 0.342 | 0.16 | — | — |  |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=128] | 1 | 0.025 | — | 0.061 | 0.08 | — | — |  |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=128] | 8 | 0.061 | — | 0.076 | 0.09 | — | — |  |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=128] | 16 | 0.100 | — | 0.089 | 0.08 | — | — |  |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=128] | 32 | 0.172 | — | 0.124 | 0.10 | — | — |  |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=256] | 1 | 0.025 | — | 0.061 | 0.11 | — | — |  |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=256] | 8 | 0.060 | — | 0.094 | 0.11 | — | — |  |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=256] | 16 | 0.102 | — | 0.124 | 0.08 | — | — |  |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=256] | 32 | 0.169 | — | 0.192 | 0.14 | — | — |  |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=512] | 1 | 0.026 | — | 0.065 | 0.13 | — | — |  |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=512] | 8 | 0.062 | — | 0.112 | 0.14 | — | — |  |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=512] | 16 | 0.102 | — | 0.191 | 0.15 | — | — |  |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=128] | 1 | 0.022 | — | 0.058 | 0.07 | — | — |  |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=128] | 8 | 0.031 | — | 0.078 | 0.08 | — | — |  |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=128] | 16 | 0.040 | — | 0.097 | 0.07 | — | — |  |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=128] | 32 | 0.062 | — | 0.132 | 0.08 | — | — |  |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=128] | 64 | 0.098 | — | 0.204 | 0.08 | — | — |  |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=128] | 128 | 0.180 | — | 0.361 | 0.08 | — | — |  |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=256] | 1 | 0.021 | — | 0.060 | 0.08 | — | — |  |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=256] | 8 | 0.031 | — | 0.097 | 0.08 | — | — |  |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=256] | 16 | 0.041 | — | 0.137 | 0.08 | — | — |  |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=256] | 32 | 0.063 | — | 0.198 | 0.08 | — | — |  |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=256] | 64 | 0.106 | — | 0.194 | 0.08 | — | — |  |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=256] | 128 | 0.188 | — | 0.567 | 0.08 | — | — |  |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=512] | 1 | 0.022 | — | 0.063 | 0.09 | — | — |  |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=512] | 8 | 0.031 | — | 0.127 | 0.09 | — | — |  |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=512] | 16 | 0.041 | — | 0.191 | 0.10 | — | — |  |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=512] | 32 | 0.061 | — | 0.319 | 0.10 | — | — |  |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=512] | 64 | 0.101 | — | 0.550 | 0.10 | — | — |  |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=512] | 128 | 0.186 | — | 0.690 | 0.10 | — | — |  |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=128] | 1 | 0.024 | — | 0.058 | 0.07 | — | — |  |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=128] | 8 | 0.041 | — | 0.076 | 0.08 | — | — |  |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=128] | 16 | 0.062 | — | 0.094 | 0.08 | — | — |  |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=128] | 32 | 0.101 | — | 0.125 | 0.08 | — | — |  |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=128] | 64 | 0.185 | — | 0.208 | 0.08 | — | — |  |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=128] | 128 | 0.315 | — | 0.346 | 0.08 | — | — |  |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=256] | 1 | 0.023 | — | 0.060 | 0.09 | — | — |  |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=256] | 8 | 0.040 | — | 0.093 | 0.09 | — | — |  |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=256] | 16 | 0.062 | — | 0.125 | 0.09 | — | — |  |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=256] | 32 | 0.103 | — | 0.203 | 0.09 | — | — |  |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=256] | 64 | 0.181 | — | 0.355 | 0.09 | — | — |  |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=256] | 128 | 0.319 | — | 0.540 | 0.09 | — | — |  |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=512] | 1 | 0.023 | — | 0.064 | 0.10 | — | — |  |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=512] | 8 | 0.041 | — | 0.121 | 0.09 | — | — |  |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=512] | 16 | 0.060 | — | 0.194 | 0.10 | — | — |  |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=512] | 32 | 0.099 | — | 0.343 | 0.10 | — | — |  |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=512] | 64 | 0.184 | — | 0.548 | 0.10 | — | — |  |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=512] | 128 | 0.318 | — | 0.682 | 0.11 | — | — |  |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=128] | 1 | 0.025 | — | 0.058 | 0.08 | — | — |  |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=128] | 8 | 0.063 | — | 0.077 | 0.08 | — | — |  |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=128] | 16 | 0.104 | — | 0.095 | 0.08 | — | — |  |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=128] | 32 | 0.183 | — | 0.131 | 0.08 | — | — |  |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=128] | 64 | 0.325 | — | 0.205 | 0.08 | — | — |  |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=128] | 128 | 0.482 | — | 0.344 | 0.09 | — | — |  |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=256] | 1 | 0.027 | — | 0.063 | 0.08 | — | — |  |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=256] | 8 | 0.061 | — | 0.095 | 0.08 | — | — |  |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=256] | 16 | 0.108 | — | 0.135 | 0.08 | — | — |  |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=256] | 32 | 0.190 | — | 0.211 | 0.09 | — | — |  |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=256] | 64 | 0.328 | — | 0.352 | 0.09 | — | — |  |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=256] | 128 | 0.487 | — | 0.555 | 0.09 | — | — |  |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=512] | 1 | 0.026 | — | 0.064 | 0.10 | — | — |  |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=512] | 8 | 0.063 | — | 0.127 | 0.10 | — | — |  |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=512] | 16 | 0.103 | — | 0.197 | 0.10 | — | — |  |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=512] | 32 | 0.191 | — | 0.322 | 0.10 | — | — |  |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=512] | 64 | 0.316 | — | 0.561 | 0.11 | — | — |  |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=512] | 128 | 0.479 | — | 0.685 | 0.11 | — | — |  |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=128] | 1 | 0.022 | — | 0.057 | 0.07 | — | — |  |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=128] | 8 | 0.029 | — | 0.075 | 0.07 | — | — |  |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=128] | 16 | 0.039 | — | 0.095 | 0.07 | — | — |  |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=128] | 32 | 0.061 | — | 0.131 | 0.08 | — | — |  |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=128] | 64 | 0.098 | — | 0.198 | 0.07 | — | — |  |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=128] | 128 | 0.181 | — | 0.348 | 0.07 | — | — |  |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=256] | 1 | 0.022 | — | 0.062 | 0.08 | — | — |  |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=256] | 8 | 0.030 | — | 0.091 | 0.08 | — | — |  |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=256] | 16 | 0.042 | — | 0.130 | 0.07 | — | — |  |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=256] | 32 | 0.061 | — | 0.199 | 0.08 | — | — |  |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=256] | 64 | 0.100 | — | 0.347 | 0.08 | — | — |  |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=256] | 128 | 0.176 | — | 0.506 | 0.08 | — | — |  |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=512] | 1 | 0.021 | — | 0.063 | 0.08 | — | — |  |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=512] | 8 | 0.030 | — | 0.128 | 0.08 | — | — |  |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=512] | 16 | 0.038 | — | 0.197 | 0.08 | — | — |  |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=512] | 32 | 0.059 | — | 0.341 | 0.08 | — | — |  |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=512] | 64 | 0.093 | — | 0.549 | 0.08 | — | — |  |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=512] | 128 | 0.173 | — | 0.705 | 0.08 | — | — |  |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=128] | 1 | 0.023 | — | 0.059 | 0.07 | — | — |  |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=128] | 8 | 0.039 | — | 0.079 | 0.08 | — | — |  |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=128] | 16 | 0.062 | — | 0.098 | 0.07 | — | — |  |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=128] | 32 | 0.102 | — | 0.135 | 0.07 | — | — |  |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=128] | 64 | 0.182 | — | 0.207 | 0.07 | — | — |  |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=128] | 128 | 0.317 | — | 0.360 | 0.07 | — | — |  |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=256] | 1 | 0.024 | — | 0.061 | 0.07 | — | — |  |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=256] | 8 | 0.041 | — | 0.094 | 0.08 | — | — |  |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=256] | 16 | 0.062 | — | 0.128 | 0.08 | — | — |  |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=256] | 32 | 0.105 | — | 0.183 | 0.08 | — | — |  |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=256] | 64 | 0.189 | — | 0.351 | 0.08 | — | — |  |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=256] | 128 | 0.317 | — | 0.574 | 0.07 | — | — |  |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=512] | 1 | 0.024 | — | 0.066 | 0.08 | — | — |  |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=512] | 8 | 0.035 | — | 0.129 | 0.08 | — | — |  |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=512] | 16 | 0.061 | — | 0.177 | 0.08 | — | — |  |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=512] | 32 | 0.106 | — | 0.338 | 0.08 | — | — |  |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=512] | 64 | 0.188 | — | 0.567 | 0.08 | — | — |  |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=512] | 128 | 0.317 | — | 0.701 | 0.08 | — | — |  |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=128] | 1 | 0.025 | — | 0.058 | 0.07 | — | — |  |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=128] | 8 | 0.061 | — | 0.076 | 0.08 | — | — |  |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=128] | 16 | 0.088 | — | 0.096 | 0.07 | — | — |  |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=128] | 32 | 0.175 | — | 0.133 | 0.07 | — | — |  |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=128] | 64 | 0.323 | — | 0.204 | 0.08 | — | — |  |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=128] | 128 | 0.481 | — | 0.366 | 0.08 | — | — |  |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=256] | 1 | 0.026 | — | 0.061 | 0.08 | — | — |  |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=256] | 8 | 0.065 | — | 0.087 | 0.08 | — | — |  |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=256] | 16 | 0.106 | — | 0.134 | 0.08 | — | — |  |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=256] | 32 | 0.189 | — | 0.210 | 0.08 | — | — |  |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=256] | 64 | 0.321 | — | 0.353 | 0.08 | — | — |  |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=256] | 128 | 0.469 | — | 0.555 | 0.07 | — | — |  |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=512] | 1 | 0.026 | — | 0.065 | 0.09 | — | — |  |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=512] | 8 | 0.061 | — | 0.122 | 0.08 | — | — |  |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=512] | 16 | 0.104 | — | 0.203 | 0.08 | — | — |  |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=512] | 32 | 0.181 | — | 0.331 | 0.09 | — | — |  |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=512] | 64 | 0.297 | — | 0.564 | 0.08 | — | — |  |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=512] | 128 | 0.477 | — | 0.681 | 0.08 | — | — |  |
| google/mobilenet_v2_1.0_224 [resolution=128] | 1 | — | — | — | 0.02 | — | — |  |
| google/mobilenet_v2_1.0_224 [resolution=128] | 8 | — | — | — | 0.02 | — | — |  |
| google/mobilenet_v2_1.0_224 [resolution=128] | 16 | — | — | — | 0.02 | — | — |  |
| google/mobilenet_v2_1.0_224 [resolution=128] | 32 | — | — | — | 0.02 | — | — |  |
| google/mobilenet_v2_1.0_224 [resolution=128] | 64 | — | — | — | 0.02 | — | — |  |
| google/mobilenet_v2_1.0_224 [resolution=128] | 128 | — | — | — | 0.02 | — | — |  |
| google/mobilenet_v2_1.0_224 [resolution=224] | 1 | — | — | — | 0.02 | — | — |  |
| google/mobilenet_v2_1.0_224 [resolution=224] | 8 | — | — | — | 0.02 | — | — |  |
| google/mobilenet_v2_1.0_224 [resolution=224] | 16 | — | — | — | 0.02 | — | — |  |
| google/mobilenet_v2_1.0_224 [resolution=224] | 32 | — | — | — | 0.02 | — | — |  |
| google/mobilenet_v2_1.0_224 [resolution=224] | 64 | — | — | — | 0.03 | — | — |  |
| google/mobilenet_v2_1.0_224 [resolution=224] | 128 | — | — | — | 0.03 | — | — |  |
| google/mobilenet_v2_1.0_224 [resolution=256] | 1 | — | — | — | 0.02 | — | — |  |
| google/mobilenet_v2_1.0_224 [resolution=256] | 8 | — | — | — | 0.02 | — | — |  |
| google/mobilenet_v2_1.0_224 [resolution=256] | 16 | — | — | — | 0.02 | — | — |  |
| google/mobilenet_v2_1.0_224 [resolution=256] | 32 | — | — | — | 0.03 | — | — |  |
| google/mobilenet_v2_1.0_224 [resolution=256] | 64 | — | — | — | 0.03 | — | — |  |
| google/mobilenet_v2_1.0_224 [resolution=256] | 128 | — | — | — | 0.03 | — | — |  |
| google/mobilenet_v2_1.0_224 [resolution=512] | 1 | — | — | — | 0.02 | — | — |  |
| google/mobilenet_v2_1.0_224 [resolution=512] | 8 | — | — | — | 0.02 | — | — |  |
| google/mobilenet_v2_1.0_224 [resolution=512] | 16 | — | — | — | 0.03 | — | — |  |
| google/mobilenet_v2_1.0_224 [resolution=512] | 32 | — | — | — | 0.03 | — | — |  |
| google/mobilenet_v2_1.0_224 [resolution=512] | 64 | — | — | — | 0.03 | — | — |  |
| google/mobilenet_v2_1.0_224 [resolution=512] | 128 | — | — | — | 0.03 | — | — |  |
| google/vit-large-patch16-224 | 1 | 0.599 | 1.130 | 0.044 | 0.02 | 0.01 | 0.205 | host_schedule_scale=2.319(vision_conv2d) |
| google/vit-large-patch16-224 | 8 | 0.882 | 1.070 | 0.452 | 0.03 | 0.01 | 0.185 | host_schedule_scale=2.319(vision_conv2d) |
| google/vit-large-patch16-224 | 16 | 0.934 | 1.041 | 0.674 | 0.03 | 0.01 | 0.175 | host_schedule_scale=2.319(vision_conv2d) |
| google/vit-large-patch16-224 | 32 | 0.965 | 1.028 | 0.618 | 0.03 | 0.01 | 0.170 | host_schedule_scale=2.319(vision_conv2d) |
| google/vit-large-patch16-224 | 64 | 0.980 | 1.070 | 0.715 | 0.03 | 0.01 | 0.152 | host_schedule_scale=2.319(vision_conv2d) |
| google/vit-large-patch16-224 | 128 | 0.990 | 1.047 | 0.808 | 0.03 | 0.01 | 0.151 | host_schedule_scale=2.319(vision_conv2d) |
| microsoft/resnet-18 [resolution=128] | 1 | 0.311 | 0.802 | 0.047 | 0.02 | 0.01 | 0.216 | host_schedule_scale=2.319(vision_conv2d) |
| microsoft/resnet-18 [resolution=128] | 8 | 0.778 | 0.738 | 0.308 | 0.02 | 0.01 | 0.274 | host_schedule_scale=2.319(vision_conv2d) |
| microsoft/resnet-18 [resolution=128] | 16 | 0.882 | 0.785 | 0.323 | 0.02 | 0.01 | 0.277 | host_schedule_scale=2.319(vision_conv2d) |
| microsoft/resnet-18 [resolution=128] | 32 | 0.932 | 1.069 | 0.456 | 0.02 | 0.01 | 0.280 | host_schedule_scale=2.319(vision_conv2d) |
| microsoft/resnet-18 [resolution=128] | 64 | 0.962 | 1.060 | 0.701 | 0.02 | 0.01 | 0.266 | host_schedule_scale=2.319(vision_conv2d) |
| microsoft/resnet-18 [resolution=128] | 128 | 0.982 | 1.025 | 0.923 | 0.02 | 0.01 | 0.254 | host_schedule_scale=2.319(vision_conv2d) |
| microsoft/resnet-18 [resolution=224] | 1 | 0.601 | 0.764 | 0.046 | 0.02 | 0.01 | 0.211 | host_schedule_scale=2.319(vision_conv2d) |
| microsoft/resnet-18 [resolution=224] | 8 | 0.913 | 0.957 | 0.068 | 0.03 | 0.01 | 0.192 | host_schedule_scale=2.319(vision_conv2d) |
| microsoft/resnet-18 [resolution=224] | 16 | 0.955 | 1.140 | 0.524 | 0.02 | 0.01 | 0.279 | host_schedule_scale=2.319(vision_conv2d) |
| microsoft/resnet-18 [resolution=224] | 32 | 0.971 | 1.083 | 0.526 | 0.02 | 0.01 | 0.213 | host_schedule_scale=2.319(vision_conv2d) |
| microsoft/resnet-18 [resolution=224] | 64 | 0.983 | 1.018 | 0.596 | 0.03 | 0.01 | 0.177 | host_schedule_scale=2.319(vision_conv2d) |
| microsoft/resnet-18 [resolution=224] | 128 | 0.990 | 1.008 | 0.782 | 0.03 | 0.01 | 0.181 | host_schedule_scale=2.319(vision_conv2d) |
| microsoft/resnet-18 [resolution=256] | 1 | 0.654 | 0.768 | 0.045 | 0.02 | 0.01 | 0.216 | host_schedule_scale=2.319(vision_conv2d) |
| microsoft/resnet-18 [resolution=256] | 8 | 0.931 | 1.153 | 0.067 | 0.02 | 0.01 | 0.215 | host_schedule_scale=2.319(vision_conv2d) |
| microsoft/resnet-18 [resolution=256] | 16 | 0.965 | 1.118 | 0.469 | 0.02 | 0.01 | 0.262 | host_schedule_scale=2.319(vision_conv2d) |
| microsoft/resnet-18 [resolution=256] | 32 | 0.977 | 1.020 | 0.455 | 0.03 | 0.01 | 0.196 | host_schedule_scale=2.319(vision_conv2d) |
| microsoft/resnet-18 [resolution=256] | 64 | 0.987 | 1.001 | 0.618 | 0.03 | 0.01 | 0.186 | host_schedule_scale=2.319(vision_conv2d) |
| microsoft/resnet-18 [resolution=256] | 128 | 0.991 | 0.987 | 0.835 | 0.03 | 0.01 | 0.170 | host_schedule_scale=2.319(vision_conv2d) |
| microsoft/resnet-18 [resolution=512] | 1 | 0.872 | 0.818 | 0.046 | 0.02 | 0.01 | 0.214 | host_schedule_scale=2.319(vision_conv2d) |
| microsoft/resnet-18 [resolution=512] | 8 | 0.977 | 1.064 | 0.277 | 0.02 | 0.01 | 0.205 | host_schedule_scale=2.319(vision_conv2d) |
| microsoft/resnet-18 [resolution=512] | 16 | 0.990 | 1.036 | 0.377 | 0.02 | 0.01 | 0.223 | host_schedule_scale=2.319(vision_conv2d) |
| microsoft/resnet-18 [resolution=512] | 32 | 0.993 | 1.000 | 0.605 | 0.03 | 0.01 | 0.172 | host_schedule_scale=2.319(vision_conv2d) |
| microsoft/resnet-18 [resolution=512] | 64 | 0.997 | 0.984 | 0.615 | 0.03 | 0.01 | 0.169 | host_schedule_scale=2.319(vision_conv2d) |
| microsoft/resnet-18 [resolution=512] | 128 | 0.998 | 0.985 | 0.701 | 0.03 | 0.01 | 0.153 | host_schedule_scale=2.319(vision_conv2d) |
| microsoft/resnet-50 [resolution=128] | 1 | 0.309 | 0.827 | 0.045 | 0.02 | 0.01 | 0.210 | host_schedule_scale=2.319(vision_conv2d) |
| microsoft/resnet-50 [resolution=128] | 8 | 0.778 | 0.840 | 0.068 | 0.02 | 0.01 | 0.222 | host_schedule_scale=2.319(vision_conv2d) |
| microsoft/resnet-50 [resolution=128] | 16 | 0.877 | 0.831 | 0.095 | 0.02 | 0.01 | 0.214 | host_schedule_scale=2.319(vision_conv2d) |
| microsoft/resnet-50 [resolution=128] | 32 | 0.932 | 1.042 | 0.627 | 0.02 | 0.01 | 0.270 | host_schedule_scale=2.319(vision_conv2d) |
| microsoft/resnet-50 [resolution=128] | 64 | 0.963 | 0.995 | 0.664 | 0.02 | 0.01 | 0.250 | host_schedule_scale=2.319(vision_conv2d) |
| microsoft/resnet-50 [resolution=128] | 128 | 0.975 | 0.948 | 0.748 | 0.03 | 0.01 | 0.183 | host_schedule_scale=2.319(vision_conv2d) |
| microsoft/resnet-50 [resolution=224] | 1 | 0.597 | 0.823 | 0.045 | 0.02 | 0.01 | 0.210 | host_schedule_scale=2.319(vision_conv2d) |
| microsoft/resnet-50 [resolution=224] | 8 | 0.914 | 0.957 | 0.068 | 0.02 | 0.01 | 0.209 | host_schedule_scale=2.319(vision_conv2d) |
| microsoft/resnet-50 [resolution=224] | 16 | 0.954 | 1.041 | 0.349 | 0.02 | 0.01 | 0.260 | host_schedule_scale=2.319(vision_conv2d) |
| microsoft/resnet-50 [resolution=224] | 32 | 0.968 | 0.990 | 0.656 | 0.03 | 0.01 | 0.188 | host_schedule_scale=2.319(vision_conv2d) |
| microsoft/resnet-50 [resolution=224] | 64 | 0.983 | 0.965 | 0.738 | 0.03 | 0.01 | 0.181 | host_schedule_scale=2.319(vision_conv2d) |
| microsoft/resnet-50 [resolution=224] | 128 | 0.991 | 0.957 | 0.872 | 0.03 | 0.01 | 0.172 | host_schedule_scale=2.319(vision_conv2d) |
| microsoft/resnet-50 [resolution=256] | 1 | 0.653 | 0.828 | 0.045 | 0.02 | 0.01 | 0.211 | host_schedule_scale=2.319(vision_conv2d) |
| microsoft/resnet-50 [resolution=256] | 8 | 0.931 | 1.132 | 0.067 | 0.03 | 0.01 | 0.197 | host_schedule_scale=2.319(vision_conv2d) |
| microsoft/resnet-50 [resolution=256] | 16 | 0.953 | 1.063 | 0.587 | 0.03 | 0.01 | 0.201 | host_schedule_scale=2.319(vision_conv2d) |
| microsoft/resnet-50 [resolution=256] | 32 | 0.975 | 1.001 | 0.704 | 0.03 | 0.01 | 0.185 | host_schedule_scale=2.319(vision_conv2d) |
| microsoft/resnet-50 [resolution=256] | 64 | 0.987 | 0.990 | 0.621 | 0.03 | 0.01 | 0.175 | host_schedule_scale=2.319(vision_conv2d) |
| microsoft/resnet-50 [resolution=256] | 128 | 0.993 | 0.988 | 0.851 | 0.03 | 0.01 | 0.155 | host_schedule_scale=2.319(vision_conv2d) |
| microsoft/resnet-50 [resolution=512] | 1 | 0.872 | 0.831 | 0.045 | 0.03 | 0.01 | 0.196 | host_schedule_scale=2.319(vision_conv2d) |
| microsoft/resnet-50 [resolution=512] | 8 | 0.976 | 1.017 | 0.379 | 0.03 | 0.01 | 0.192 | host_schedule_scale=2.319(vision_conv2d) |
| microsoft/resnet-50 [resolution=512] | 16 | 0.987 | 1.001 | 0.412 | 0.03 | 0.01 | 0.172 | host_schedule_scale=2.319(vision_conv2d) |
| microsoft/resnet-50 [resolution=512] | 32 | 0.993 | 0.991 | 0.692 | 0.03 | 0.01 | 0.164 | host_schedule_scale=2.319(vision_conv2d) |
| microsoft/resnet-50 [resolution=512] | 64 | 0.996 | 0.987 | 0.844 | 0.03 | 0.01 | 0.147 | host_schedule_scale=2.319(vision_conv2d) |
| microsoft/resnet-50 [resolution=512] | 128 | 0.998 | 0.991 | 0.839 | 0.04 | 0.01 | 0.143 | host_schedule_scale=2.319(vision_conv2d) |
| openai-community/gpt2 [max_new_tokens=128, seq_len=128] | 1 | 0.022 | — | 0.059 | 0.07 | — | — |  |
| openai-community/gpt2 [max_new_tokens=128, seq_len=128] | 8 | 0.030 | — | 0.078 | 0.07 | — | — |  |
| openai-community/gpt2 [max_new_tokens=128, seq_len=128] | 16 | 0.039 | — | 0.098 | 0.07 | — | — |  |
| openai-community/gpt2 [max_new_tokens=128, seq_len=128] | 32 | 0.063 | — | 0.130 | 0.07 | — | — |  |
| openai-community/gpt2 [max_new_tokens=128, seq_len=128] | 64 | 0.106 | — | 0.214 | 0.07 | — | — |  |
| openai-community/gpt2 [max_new_tokens=128, seq_len=128] | 128 | 0.186 | — | 0.333 | 0.08 | — | — |  |
| openai-community/gpt2 [max_new_tokens=128, seq_len=256] | 1 | 0.023 | — | 0.059 | 0.07 | — | — |  |
| openai-community/gpt2 [max_new_tokens=128, seq_len=256] | 8 | 0.042 | — | 0.074 | 0.07 | — | — |  |
| openai-community/gpt2 [max_new_tokens=128, seq_len=256] | 16 | 0.061 | — | 0.097 | 0.07 | — | — |  |
| openai-community/gpt2 [max_new_tokens=128, seq_len=256] | 32 | 0.102 | — | 0.139 | 0.08 | — | — |  |
| openai-community/gpt2 [max_new_tokens=128, seq_len=256] | 64 | 0.182 | — | 0.201 | 0.08 | — | — |  |
| openai-community/gpt2 [max_new_tokens=128, seq_len=256] | 128 | 0.321 | — | 0.341 | 0.08 | — | — |  |
| openai-community/gpt2 [max_new_tokens=128, seq_len=512] | 1 | — | — | — | 0.07 | 0.01 | 0.072 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2 [max_new_tokens=128, seq_len=512] | 8 | — | — | — | 0.07 | 0.01 | 0.074 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2 [max_new_tokens=128, seq_len=512] | 16 | — | — | — | 0.07 | 0.01 | 0.072 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2 [max_new_tokens=128, seq_len=512] | 32 | — | — | — | 0.07 | 0.01 | 0.070 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2 [max_new_tokens=128, seq_len=512] | 64 | — | — | — | 0.08 | 0.01 | 0.067 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2 [max_new_tokens=128, seq_len=512] | 128 | — | — | — | 0.09 | 0.01 | 0.059 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2 [max_new_tokens=256, seq_len=128] | 1 | 0.021 | — | 0.061 | 0.08 | — | — |  |
| openai-community/gpt2 [max_new_tokens=256, seq_len=128] | 8 | 0.031 | — | 0.093 | 0.08 | — | — |  |
| openai-community/gpt2 [max_new_tokens=256, seq_len=128] | 16 | 0.040 | — | 0.132 | 0.08 | — | — |  |
| openai-community/gpt2 [max_new_tokens=256, seq_len=128] | 32 | 0.058 | — | 0.205 | 0.08 | — | — |  |
| openai-community/gpt2 [max_new_tokens=256, seq_len=128] | 64 | 0.099 | — | 0.351 | 0.08 | — | — |  |
| openai-community/gpt2 [max_new_tokens=256, seq_len=128] | 128 | 0.183 | — | 0.554 | 0.08 | — | — |  |
| openai-community/gpt2 [max_new_tokens=256, seq_len=256] | 1 | 0.024 | — | 0.061 | 0.07 | — | — |  |
| openai-community/gpt2 [max_new_tokens=256, seq_len=256] | 8 | 0.039 | — | 0.093 | 0.07 | — | — |  |
| openai-community/gpt2 [max_new_tokens=256, seq_len=256] | 16 | 0.058 | — | 0.127 | 0.08 | — | — |  |
| openai-community/gpt2 [max_new_tokens=256, seq_len=256] | 32 | 0.100 | — | 0.206 | 0.08 | — | — |  |
| openai-community/gpt2 [max_new_tokens=256, seq_len=256] | 64 | 0.185 | — | 0.321 | 0.08 | — | — |  |
| openai-community/gpt2 [max_new_tokens=256, seq_len=256] | 128 | 0.315 | — | 0.540 | 0.08 | — | — |  |
| openai-community/gpt2 [max_new_tokens=256, seq_len=512] | 1 | — | — | — | 0.07 | 0.01 | 0.068 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2 [max_new_tokens=256, seq_len=512] | 8 | — | — | — | 0.07 | 0.01 | 0.068 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2 [max_new_tokens=256, seq_len=512] | 16 | — | — | — | 0.08 | 0.01 | 0.067 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2 [max_new_tokens=256, seq_len=512] | 32 | — | — | — | 0.07 | 0.01 | 0.069 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2 [max_new_tokens=256, seq_len=512] | 64 | — | — | — | 0.08 | 0.01 | 0.065 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2 [max_new_tokens=256, seq_len=512] | 128 | — | — | — | 0.08 | 0.01 | 0.062 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2 [max_new_tokens=512, seq_len=128] | 1 | — | — | — | 0.08 | 0.01 | 0.063 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2 [max_new_tokens=512, seq_len=128] | 8 | — | — | — | 0.08 | 0.01 | 0.063 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2 [max_new_tokens=512, seq_len=128] | 16 | — | — | — | 0.08 | 0.01 | 0.064 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2 [max_new_tokens=512, seq_len=128] | 32 | — | — | — | 0.08 | 0.01 | 0.064 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2 [max_new_tokens=512, seq_len=128] | 64 | — | — | — | 0.09 | 0.01 | 0.058 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2 [max_new_tokens=512, seq_len=128] | 128 | — | — | — | 0.07 | 0.01 | 0.071 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2 [max_new_tokens=512, seq_len=256] | 1 | — | — | — | 0.08 | 0.01 | 0.062 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2 [max_new_tokens=512, seq_len=256] | 8 | — | — | — | 0.08 | 0.01 | 0.060 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2 [max_new_tokens=512, seq_len=256] | 16 | — | — | — | 0.08 | 0.01 | 0.060 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2 [max_new_tokens=512, seq_len=256] | 32 | — | — | — | 0.08 | 0.01 | 0.061 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2 [max_new_tokens=512, seq_len=256] | 64 | — | — | — | 0.09 | 0.01 | 0.058 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2 [max_new_tokens=512, seq_len=256] | 128 | — | — | — | 0.09 | 0.01 | 0.056 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2 [max_new_tokens=512, seq_len=512] | 1 | — | — | — | 0.08 | 0.01 | 0.067 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2 [max_new_tokens=512, seq_len=512] | 8 | — | — | — | 0.09 | 0.01 | 0.054 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2 [max_new_tokens=512, seq_len=512] | 16 | — | — | — | 0.09 | 0.01 | 0.060 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2 [max_new_tokens=512, seq_len=512] | 32 | — | — | — | 0.10 | 0.01 | 0.053 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2 [max_new_tokens=512, seq_len=512] | 64 | — | — | — | 0.08 | 0.01 | 0.062 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2 [max_new_tokens=512, seq_len=512] | 128 | — | — | — | 0.12 | 0.01 | 0.042 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=128] | 1 | 0.023 | — | 0.060 | 0.07 | — | — |  |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=128] | 8 | 0.031 | — | 0.080 | 0.07 | — | — |  |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=128] | 16 | 0.041 | — | 0.093 | 0.08 | — | — |  |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=128] | 32 | 0.062 | — | 0.139 | 0.07 | — | — |  |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=128] | 64 | 0.097 | — | 0.203 | 0.08 | — | — |  |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=128] | 128 | 0.183 | — | 0.322 | 0.07 | — | — |  |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=256] | 1 | 0.024 | — | 0.056 | 0.07 | — | — |  |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=256] | 8 | 0.042 | — | 0.077 | 0.07 | — | — |  |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=256] | 16 | 0.063 | — | 0.095 | 0.07 | — | — |  |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=256] | 32 | 0.105 | — | 0.129 | 0.08 | — | — |  |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=256] | 64 | 0.188 | — | 0.178 | 0.07 | — | — |  |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=256] | 128 | 0.323 | — | 0.326 | 0.08 | — | — |  |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=512] | 1 | — | — | — | 0.07 | 0.01 | 0.068 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=512] | 8 | — | — | — | 0.08 | 0.01 | 0.062 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=512] | 16 | — | — | — | 0.08 | 0.01 | 0.068 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=512] | 32 | — | — | — | 0.08 | 0.01 | 0.064 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=512] | 64 | — | — | — | 0.08 | 0.01 | 0.067 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=128] | 1 | 0.021 | — | 0.060 | 0.08 | — | — |  |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=128] | 8 | 0.031 | — | 0.092 | 0.08 | — | — |  |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=128] | 16 | 0.042 | — | 0.126 | 0.08 | — | — |  |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=128] | 32 | 0.061 | — | 0.188 | 0.08 | — | — |  |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=128] | 64 | 0.103 | — | 0.319 | 0.09 | — | — |  |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=128] | 128 | 0.189 | — | 0.544 | 0.08 | — | — |  |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=256] | 1 | 0.023 | — | 0.062 | 0.08 | — | — |  |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=256] | 8 | 0.041 | — | 0.095 | 0.08 | — | — |  |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=256] | 16 | 0.061 | — | 0.135 | 0.08 | — | — |  |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=256] | 32 | 0.101 | — | 0.187 | 0.08 | — | — |  |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=256] | 64 | 0.183 | — | 0.258 | 0.08 | — | — |  |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=256] | 128 | 0.322 | — | 0.548 | 0.10 | — | — |  |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=512] | 1 | — | — | — | 0.08 | 0.01 | 0.064 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=512] | 8 | — | — | — | 0.08 | 0.01 | 0.062 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=512] | 16 | — | — | — | 0.09 | 0.01 | 0.059 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=512] | 32 | — | — | — | 0.08 | 0.01 | 0.066 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=512] | 64 | — | — | — | 0.11 | 0.01 | 0.048 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=128] | 1 | — | — | — | 0.10 | 0.01 | 0.052 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=128] | 8 | — | — | — | 0.09 | 0.01 | 0.054 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=128] | 16 | — | — | — | 0.10 | 0.01 | 0.053 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=128] | 32 | — | — | — | 0.10 | 0.01 | 0.049 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=128] | 64 | — | — | — | 0.09 | 0.01 | 0.055 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=128] | 128 | — | — | — | 0.14 | 0.01 | 0.036 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=256] | 1 | — | — | — | 0.09 | 0.01 | 0.055 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=256] | 8 | — | — | — | 0.09 | 0.01 | 0.054 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=256] | 16 | — | — | — | 0.10 | 0.01 | 0.052 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=256] | 32 | — | — | — | 0.08 | 0.01 | 0.062 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=256] | 64 | — | — | — | 0.12 | 0.01 | 0.043 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=256] | 128 | — | — | — | 0.17 | 0.01 | 0.029 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=512] | 1 | — | — | — | 0.08 | 0.01 | 0.061 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=512] | 8 | — | — | — | 0.10 | 0.01 | 0.053 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=512] | 16 | — | — | — | 0.10 | 0.01 | 0.051 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=512] | 32 | — | — | — | 0.10 | 0.01 | 0.050 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=512] | 64 | — | — | — | 0.15 | 0.01 | 0.034 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=128] | 1 | 0.022 | — | 0.057 | 0.08 | — | — |  |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=128] | 8 | 0.030 | — | 0.069 | 0.07 | — | — |  |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=128] | 16 | 0.039 | — | 0.093 | 0.08 | — | — |  |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=128] | 32 | 0.059 | — | 0.105 | 0.08 | — | — |  |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=128] | 64 | 0.101 | — | 0.188 | 0.09 | — | — |  |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=256] | 1 | 0.023 | — | 0.054 | 0.08 | — | — |  |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=256] | 8 | 0.041 | — | 0.073 | 0.07 | — | — |  |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=256] | 16 | 0.062 | — | 0.089 | 0.07 | — | — |  |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=256] | 32 | 0.093 | — | 0.124 | 0.08 | — | — |  |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=256] | 64 | 0.179 | — | 0.193 | 0.10 | — | — |  |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=512] | 1 | — | — | — | 0.07 | 0.01 | 0.070 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=512] | 8 | — | — | — | 0.09 | 0.01 | 0.059 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=512] | 16 | — | — | — | 0.08 | 0.01 | 0.066 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=512] | 32 | — | — | — | 0.09 | 0.01 | 0.055 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=128] | 1 | 0.022 | — | 0.059 | 0.09 | — | — |  |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=128] | 8 | 0.032 | — | 0.097 | 0.09 | — | — |  |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=128] | 16 | 0.040 | — | 0.115 | 0.10 | — | — |  |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=128] | 32 | 0.061 | — | 0.187 | 0.08 | — | — |  |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=128] | 64 | 0.101 | — | 0.330 | 0.11 | — | — |  |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=256] | 1 | 0.023 | — | 0.060 | 0.09 | — | — |  |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=256] | 8 | 0.041 | — | 0.087 | 0.09 | — | — |  |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=256] | 16 | 0.062 | — | 0.123 | 0.10 | — | — |  |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=256] | 32 | 0.104 | — | 0.168 | 0.10 | — | — |  |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=512] | 1 | — | — | — | 0.10 | 0.01 | 0.053 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=512] | 8 | — | — | — | 0.10 | 0.01 | 0.053 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=512] | 16 | — | — | — | 0.09 | 0.01 | 0.060 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=512] | 32 | — | — | — | 0.11 | 0.01 | 0.045 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=128] | 1 | — | — | — | 0.12 | 0.01 | 0.041 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=128] | 8 | — | — | — | 0.13 | 0.01 | 0.040 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=128] | 16 | — | — | — | 0.11 | 0.01 | 0.046 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=128] | 32 | — | — | — | 0.14 | 0.01 | 0.037 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=256] | 1 | — | — | — | 0.11 | 0.01 | 0.045 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=256] | 8 | — | — | — | 0.12 | 0.01 | 0.042 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=256] | 16 | — | — | — | 0.09 | 0.01 | 0.058 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=256] | 32 | — | — | — | 0.16 | 0.01 | 0.032 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=512] | 1 | — | — | — | 0.12 | 0.01 | 0.043 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=512] | 8 | — | — | — | 0.12 | 0.01 | 0.042 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=512] | 16 | — | — | — | 0.13 | 0.01 | 0.040 | host_schedule_scale=1.000(vision_conv2d) |

→ compute 열이 1.0에서 크게 벗어나면 host_schedule_scale 을 의심한다.
→ h2d/d2h 열이 벗어나면 bytes 정의 또는 대역폭 상수를 의심한다.
→ host_gap/sync_ms는 09부터 근사 대조가 가능하다 (04 트랩 D 갱신) — **MAPE에는 넣지 않는다**: host_gap엔 sync 반환 말고도 Python 루프 비용이 섞여 있어 정의가 정확히 같지 않다.

## 4. 정의 간 격차 (예측기에 대응값 없음)
| model | batch | A(단일) | B(버스트) | B_cold | C(지속) | pipelining_gain | throttle_ratio | throttle_ratio_cold | 예측기 오차 P/A−1 | 지속 하락 C/A |
|---|---|---|---|---|---|---|---|---|---|---|
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=128] | 1 | 0.28 | — | — | — | — | — | — | -6.9% | — |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=128] | 8 | 2.23 | — | — | — | — | — | — | -8.6% | — |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=128] | 16 | 4.40 | — | — | — | — | — | — | -8.9% | — |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=128] | 32 | 8.35 | — | — | — | — | — | — | -9.2% | — |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=128] | 64 | 15.57 | — | — | — | — | — | — | -13.5% | — |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=128] | 128 | 21.26 | — | — | — | — | — | — | -6.2% | — |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=256] | 1 | 0.29 | — | — | — | — | — | — | -7.3% | — |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=256] | 8 | 2.19 | — | — | — | — | — | — | -7.9% | — |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=256] | 16 | 4.24 | — | — | — | — | — | — | -8.2% | — |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=256] | 32 | 7.91 | 7.88 | — | 7.90 | 0.997 | 1.002 | — | -13.4% | 0.999 |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=256] | 64 | 12.37 | — | — | — | — | — | — | -13.3% | — |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=256] | 128 | 14.47 | — | — | — | — | — | — | +0.4% | — |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=512] | 1 | 0.28 | — | — | — | — | — | — | -6.8% | — |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=512] | 8 | 2.10 | — | — | — | — | — | — | -8.1% | — |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=512] | 16 | 3.99 | — | — | — | — | — | — | -10.4% | — |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=512] | 32 | 6.71 | — | — | — | — | — | — | -16.6% | — |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=512] | 64 | 8.00 | — | — | — | — | — | — | -6.1% | — |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=512] | 128 | 8.84 | — | — | — | — | — | — | +5.0% | — |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=128] | 1 | 0.14 | — | — | — | — | — | — | -7.9% | — |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=128] | 8 | 1.12 | — | — | — | — | — | — | -8.7% | — |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=128] | 16 | 2.24 | — | — | — | — | — | — | -9.4% | — |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=128] | 32 | 4.32 | — | — | — | — | — | — | -12.1% | — |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=128] | 64 | 7.63 | — | — | — | — | — | — | -14.1% | — |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=128] | 128 | 9.79 | — | — | — | — | — | — | -1.7% | — |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=256] | 1 | 0.14 | — | — | — | — | — | — | -6.1% | — |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=256] | 8 | 1.10 | — | — | — | — | — | — | -6.9% | — |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=256] | 16 | 2.18 | — | — | — | — | — | — | -8.2% | — |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=256] | 32 | 4.13 | — | — | — | — | — | — | -14.6% | — |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=256] | 64 | 6.15 | — | — | — | — | — | — | -11.1% | — |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=256] | 128 | 7.18 | — | — | — | — | — | — | +4.3% | — |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=512] | 1 | 0.14 | — | — | — | — | — | — | -7.0% | — |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=512] | 8 | 1.08 | — | — | — | — | — | — | -9.0% | — |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=512] | 16 | 2.11 | — | — | — | — | — | — | -12.2% | — |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=512] | 32 | 3.51 | — | — | — | — | — | — | -15.4% | — |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=512] | 64 | 4.22 | — | — | — | — | — | — | -3.2% | — |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=512] | 128 | 4.68 | — | — | — | — | — | — | +10.5% | — |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=128] | 1 | 0.07 | — | — | — | — | — | — | -6.9% | — |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=128] | 8 | 0.56 | — | — | — | — | — | — | -8.0% | — |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=128] | 16 | 1.12 | — | — | — | — | — | — | -8.9% | — |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=128] | 32 | 2.14 | — | — | — | — | — | — | -14.6% | — |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=128] | 64 | 3.23 | — | — | — | — | — | — | -9.7% | — |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=128] | 128 | 3.88 | — | — | — | — | — | — | +5.6% | — |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=256] | 1 | 0.07 | — | — | — | — | — | — | -6.3% | — |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=256] | 8 | 0.55 | — | — | — | — | — | — | -7.7% | — |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=256] | 16 | 1.10 | — | — | — | — | — | — | -9.5% | — |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=256] | 32 | 2.01 | — | — | — | — | — | — | -15.2% | — |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=256] | 64 | 2.69 | — | — | — | — | — | — | -6.1% | — |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=256] | 128 | 3.08 | — | — | — | — | — | — | +10.5% | — |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=512] | 1 | 0.07 | — | — | — | — | — | — | -7.8% | — |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=512] | 8 | 0.55 | — | — | — | — | — | — | -10.6% | — |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=512] | 16 | 1.08 | — | — | — | — | — | — | -15.4% | — |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=512] | 32 | 1.66 | — | — | — | — | — | — | -12.7% | — |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=512] | 64 | 1.98 | — | — | — | — | — | — | +0.7% | — |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=512] | 128 | 2.18 | — | — | — | — | — | — | +16.1% | — |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=128] | 1 | 0.38 | — | — | — | — | — | — | -11.5% | — |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=128] | 8 | 2.91 | — | — | — | — | — | — | -12.4% | — |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=128] | 16 | 5.72 | — | — | — | — | — | — | -12.2% | — |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=128] | 32 | 11.24 | — | — | — | — | — | — | -16.1% | — |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=128] | 64 | 19.43 | — | — | — | — | — | — | -14.0% | — |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=128] | 128 | 24.06 | — | — | — | — | — | — | +1.1% | — |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=256] | 1 | 0.37 | — | — | — | — | — | — | -9.7% | — |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=256] | 8 | 2.85 | — | — | — | — | — | — | -12.3% | — |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=256] | 16 | 5.49 | — | — | — | — | — | — | -12.1% | — |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=256] | 32 | 10.38 | 10.39 | — | 10.37 | 1.001 | 0.998 | — | -17.6% | 1.000 |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=256] | 64 | 13.99 | — | — | — | — | — | — | -5.8% | — |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=256] | 128 | 16.20 | — | — | — | — | — | — | +5.9% | — |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=512] | 1 | 0.37 | — | — | — | — | — | — | -9.2% | — |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=512] | 8 | 2.76 | — | — | — | — | — | — | -14.6% | — |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=512] | 16 | 5.17 | — | — | — | — | — | — | -16.4% | — |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=512] | 32 | 7.68 | — | — | — | — | — | — | -10.5% | — |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=512] | 64 | 8.92 | — | — | — | — | — | — | -0.2% | — |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=512] | 128 | 9.78 | — | — | — | — | — | — | +6.4% | — |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=128] | 1 | 0.19 | — | — | — | — | — | — | -10.2% | — |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=128] | 8 | 1.45 | — | — | — | — | — | — | -12.1% | — |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=128] | 16 | 2.89 | — | — | — | — | — | — | -12.2% | — |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=128] | 32 | 5.74 | — | — | — | — | — | — | -17.0% | — |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=128] | 64 | 8.93 | — | — | — | — | — | — | -8.7% | — |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=128] | 128 | 10.82 | — | — | — | — | — | — | +7.1% | — |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=256] | 1 | 0.19 | — | — | — | — | — | — | -10.4% | — |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=256] | 8 | 1.46 | — | — | — | — | — | — | -13.5% | — |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=256] | 16 | 2.87 | — | — | — | — | — | — | -13.6% | — |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=256] | 32 | 5.31 | — | — | — | — | — | — | -16.1% | — |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=256] | 64 | 6.81 | — | — | — | — | — | — | -0.7% | — |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=256] | 128 | 7.86 | — | — | — | — | — | — | +12.2% | — |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=512] | 1 | 0.18 | — | — | — | — | — | — | -8.8% | — |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=512] | 8 | 1.41 | — | — | — | — | — | — | -14.0% | — |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=512] | 16 | 2.76 | — | — | — | — | — | — | -17.9% | — |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=512] | 32 | 3.95 | — | — | — | — | — | — | -7.0% | — |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=512] | 64 | 4.61 | — | — | — | — | — | — | +6.0% | — |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=512] | 128 | 5.07 | — | — | — | — | — | — | +14.8% | — |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=128] | 1 | 0.09 | — | — | — | — | — | — | -9.7% | — |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=128] | 8 | 0.72 | — | — | — | — | — | — | -12.1% | — |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=128] | 16 | 1.44 | — | — | — | — | — | — | -12.3% | — |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=128] | 32 | 2.65 | — | — | — | — | — | — | -12.9% | — |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=128] | 64 | 3.60 | — | — | — | — | — | — | +0.5% | — |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=128] | 128 | 4.20 | — | — | — | — | — | — | +15.3% | — |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=256] | 1 | 0.09 | — | — | — | — | — | — | -8.3% | — |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=256] | 8 | 0.72 | — | — | — | — | — | — | -12.2% | — |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=256] | 16 | 1.42 | — | — | — | — | — | — | -13.9% | — |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=256] | 32 | 2.37 | — | — | — | — | — | — | -9.5% | — |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=256] | 64 | 2.93 | — | — | — | — | — | — | +6.3% | — |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=256] | 128 | 3.30 | — | — | — | — | — | — | +19.0% | — |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=512] | 1 | 0.09 | — | — | — | — | — | — | -9.8% | — |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=512] | 8 | 0.72 | — | — | — | — | — | — | -15.0% | — |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=512] | 16 | 1.38 | — | — | — | — | — | — | -18.6% | — |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=512] | 32 | 1.84 | — | — | — | — | — | — | -2.7% | — |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=512] | 64 | 2.12 | — | — | — | — | — | — | +11.9% | — |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=512] | 128 | 2.32 | — | — | — | — | — | — | +22.1% | — |
| facebook/opt-125m [max_new_tokens=128, seq_len=128] | 1 | 0.97 | — | — | — | — | — | — | +11.1% | — |
| facebook/opt-125m [max_new_tokens=128, seq_len=128] | 8 | 7.55 | — | — | — | — | — | — | +10.9% | — |
| facebook/opt-125m [max_new_tokens=128, seq_len=128] | 16 | 14.99 | — | — | — | — | — | — | +9.1% | — |
| facebook/opt-125m [max_new_tokens=128, seq_len=128] | 32 | 27.46 | — | — | — | — | — | — | +10.2% | — |
| facebook/opt-125m [max_new_tokens=128, seq_len=128] | 64 | 47.16 | — | — | — | — | — | — | +3.4% | — |
| facebook/opt-125m [max_new_tokens=128, seq_len=128] | 128 | 72.21 | — | — | — | — | — | — | -10.5% | — |
| facebook/opt-125m [max_new_tokens=128, seq_len=256] | 1 | 0.96 | — | — | — | — | — | — | +12.1% | — |
| facebook/opt-125m [max_new_tokens=128, seq_len=256] | 8 | 7.42 | — | — | — | — | — | — | +13.1% | — |
| facebook/opt-125m [max_new_tokens=128, seq_len=256] | 16 | 14.47 | — | — | — | — | — | — | +7.4% | — |
| facebook/opt-125m [max_new_tokens=128, seq_len=256] | 32 | 24.23 | 24.19 | — | 24.20 | 0.998 | 1.001 | — | +5.0% | 0.999 |
| facebook/opt-125m [max_new_tokens=128, seq_len=256] | 64 | 38.60 | — | — | — | — | — | — | -6.4% | — |
| facebook/opt-125m [max_new_tokens=128, seq_len=256] | 128 | 53.45 | — | — | — | — | — | — | -16.4% | — |
| facebook/opt-125m [max_new_tokens=128, seq_len=512] | 1 | 0.96 | — | — | — | — | — | — | +11.9% | — |
| facebook/opt-125m [max_new_tokens=128, seq_len=512] | 8 | 7.24 | — | — | — | — | — | — | +10.5% | — |
| facebook/opt-125m [max_new_tokens=128, seq_len=512] | 16 | 12.62 | — | — | — | — | — | — | +7.0% | — |
| facebook/opt-125m [max_new_tokens=128, seq_len=512] | 32 | 19.47 | — | — | — | — | — | — | -3.5% | — |
| facebook/opt-125m [max_new_tokens=128, seq_len=512] | 64 | 27.96 | — | — | — | — | — | — | -16.2% | — |
| facebook/opt-125m [max_new_tokens=128, seq_len=512] | 128 | 34.89 | — | — | — | — | — | — | -22.2% | — |
| facebook/opt-125m [max_new_tokens=256, seq_len=128] | 1 | 0.48 | — | — | — | — | — | — | +12.3% | — |
| facebook/opt-125m [max_new_tokens=256, seq_len=128] | 8 | 3.72 | — | — | — | — | — | — | +12.8% | — |
| facebook/opt-125m [max_new_tokens=256, seq_len=128] | 16 | 7.37 | — | — | — | — | — | — | +9.3% | — |
| facebook/opt-125m [max_new_tokens=256, seq_len=128] | 32 | 13.01 | — | — | — | — | — | — | +8.6% | — |
| facebook/opt-125m [max_new_tokens=256, seq_len=128] | 64 | 21.85 | — | — | — | — | — | — | -1.6% | — |
| facebook/opt-125m [max_new_tokens=256, seq_len=128] | 128 | 32.37 | — | — | — | — | — | — | -14.6% | — |
| facebook/opt-125m [max_new_tokens=256, seq_len=256] | 1 | 0.48 | — | — | — | — | — | — | +11.7% | — |
| facebook/opt-125m [max_new_tokens=256, seq_len=256] | 8 | 3.75 | — | — | — | — | — | — | +12.6% | — |
| facebook/opt-125m [max_new_tokens=256, seq_len=256] | 16 | 7.14 | — | — | — | — | — | — | +8.1% | — |
| facebook/opt-125m [max_new_tokens=256, seq_len=256] | 32 | 11.87 | — | — | — | — | — | — | +2.3% | — |
| facebook/opt-125m [max_new_tokens=256, seq_len=256] | 64 | 18.72 | — | — | — | — | — | — | -10.8% | — |
| facebook/opt-125m [max_new_tokens=256, seq_len=256] | 128 | 25.70 | — | — | — | — | — | — | -20.6% | — |
| facebook/opt-125m [max_new_tokens=256, seq_len=512] | 1 | 0.49 | — | — | — | — | — | — | +11.3% | — |
| facebook/opt-125m [max_new_tokens=256, seq_len=512] | 8 | 3.69 | — | — | — | — | — | — | +7.5% | — |
| facebook/opt-125m [max_new_tokens=256, seq_len=512] | 16 | 6.39 | — | — | — | — | — | — | +4.2% | — |
| facebook/opt-125m [max_new_tokens=256, seq_len=512] | 32 | 9.90 | — | — | — | — | — | — | -6.9% | — |
| facebook/opt-125m [max_new_tokens=256, seq_len=512] | 64 | 14.21 | — | — | — | — | — | — | -19.2% | — |
| facebook/opt-125m [max_new_tokens=256, seq_len=512] | 128 | 17.80 | — | — | — | — | — | — | -25.1% | — |
| facebook/opt-125m [max_new_tokens=512, seq_len=128] | 1 | 0.24 | — | — | — | — | — | — | +12.7% | — |
| facebook/opt-125m [max_new_tokens=512, seq_len=128] | 8 | 1.88 | — | — | — | — | — | — | +11.3% | — |
| facebook/opt-125m [max_new_tokens=512, seq_len=128] | 16 | 3.55 | — | — | — | — | — | — | +8.5% | — |
| facebook/opt-125m [max_new_tokens=512, seq_len=128] | 32 | 6.00 | — | — | — | — | — | — | +2.2% | — |
| facebook/opt-125m [max_new_tokens=512, seq_len=128] | 64 | 9.54 | — | — | — | — | — | — | -10.5% | — |
| facebook/opt-125m [max_new_tokens=512, seq_len=128] | 128 | 13.27 | — | — | — | — | — | — | -21.0% | — |
| facebook/opt-125m [max_new_tokens=512, seq_len=256] | 1 | 0.24 | — | — | — | — | — | — | +13.0% | — |
| facebook/opt-125m [max_new_tokens=512, seq_len=256] | 8 | 1.85 | — | — | — | — | — | — | +11.4% | — |
| facebook/opt-125m [max_new_tokens=512, seq_len=256] | 16 | 3.40 | — | — | — | — | — | — | +6.9% | — |
| facebook/opt-125m [max_new_tokens=512, seq_len=256] | 32 | 5.51 | — | — | — | — | — | — | -2.7% | — |
| facebook/opt-125m [max_new_tokens=512, seq_len=256] | 64 | 8.34 | — | — | — | — | — | — | -16.0% | — |
| facebook/opt-125m [max_new_tokens=512, seq_len=256] | 128 | 10.99 | — | — | — | — | — | — | -24.0% | — |
| facebook/opt-125m [max_new_tokens=512, seq_len=512] | 1 | 0.24 | — | — | — | — | — | — | +12.5% | — |
| facebook/opt-125m [max_new_tokens=512, seq_len=512] | 8 | 1.79 | — | — | — | — | — | — | +6.2% | — |
| facebook/opt-125m [max_new_tokens=512, seq_len=512] | 16 | 3.08 | — | — | — | — | — | — | +0.7% | — |
| facebook/opt-125m [max_new_tokens=512, seq_len=512] | 32 | 4.69 | — | — | — | — | — | — | -10.5% | — |
| facebook/opt-125m [max_new_tokens=512, seq_len=512] | 64 | 6.60 | — | — | — | — | — | — | -21.9% | — |
| facebook/opt-125m [max_new_tokens=512, seq_len=512] | 128 | 8.07 | — | — | — | — | — | — | -26.6% | — |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=128] | 1 | 0.22 | — | — | — | — | — | — | +11.6% | — |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=128] | 8 | 1.64 | — | — | — | — | — | — | +14.9% | — |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=128] | 16 | 3.23 | — | — | — | — | — | — | +14.6% | — |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=128] | 32 | 6.28 | — | — | — | — | — | — | -0.5% | — |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=128] | 64 | 9.25 | — | — | — | — | — | — | +4.0% | — |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=256] | 1 | 0.11 | — | — | — | — | — | — | +10.4% | — |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=256] | 8 | 0.83 | — | — | — | — | — | — | +12.4% | — |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=256] | 16 | 1.65 | — | — | — | — | — | — | +8.2% | — |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=256] | 32 | 3.05 | — | — | — | — | — | — | -10.2% | — |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=256] | 64 | 3.96 | — | — | — | — | — | — | -3.3% | — |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=512] | 1 | 0.06 | — | — | — | — | — | — | +9.4% | — |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=512] | 8 | 0.42 | — | — | — | — | — | — | +8.0% | — |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=512] | 16 | 0.82 | — | — | — | — | — | — | -7.9% | — |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=512] | 32 | 1.25 | — | — | — | — | — | — | -16.8% | — |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=128] | 1 | 0.22 | — | — | — | — | — | — | +12.2% | — |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=128] | 8 | 1.62 | — | — | — | — | — | — | +14.4% | — |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=128] | 16 | 3.15 | — | — | — | — | — | — | +12.7% | — |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=128] | 32 | 5.11 | 5.11 | — | 5.11 | 1.000 | 1.000 | — | +9.4% | 1.000 |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=128] | 64 | 5.94 | — | — | — | — | — | — | +29.4% | — |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=256] | 1 | 0.11 | — | — | — | — | — | — | +8.8% | — |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=256] | 8 | 0.84 | — | — | — | — | — | — | +10.6% | — |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=256] | 16 | 1.65 | — | — | — | — | — | — | +4.2% | — |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=256] | 32 | 2.40 | — | — | — | — | — | — | +3.1% | — |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=512] | 1 | 0.05 | — | — | — | — | — | — | +10.9% | — |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=512] | 8 | 0.41 | — | — | — | — | — | — | +6.9% | — |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=512] | 16 | 0.77 | — | — | — | — | — | — | -5.6% | — |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=512] | 32 | 1.01 | — | — | — | — | — | — | -4.6% | — |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=128] | 1 | 0.22 | — | — | — | — | — | — | +9.9% | — |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=128] | 8 | 1.54 | — | — | — | — | — | — | +15.3% | — |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=128] | 16 | 2.60 | — | — | — | — | — | — | +18.8% | — |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=128] | 32 | 3.02 | — | — | — | — | — | — | +38.8% | — |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=256] | 1 | 0.11 | — | — | — | — | — | — | +9.4% | — |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=256] | 8 | 0.81 | — | — | — | — | — | — | +11.5% | — |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=256] | 16 | 1.32 | — | — | — | — | — | — | +13.8% | — |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=256] | 32 | 1.54 | — | — | — | — | — | — | +29.6% | — |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=512] | 1 | 0.05 | — | — | — | — | — | — | +10.1% | — |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=512] | 8 | 0.41 | — | — | — | — | — | — | +3.1% | — |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=512] | 16 | 0.61 | — | — | — | — | — | — | +6.1% | — |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=128] | 1 | 0.42 | — | — | — | — | — | — | +23.1% | — |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=128] | 8 | 3.16 | — | — | — | — | — | — | +24.4% | — |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=128] | 16 | 6.30 | — | — | — | — | — | — | +25.2% | — |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=128] | 32 | 12.48 | — | — | — | — | — | — | +22.3% | — |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=128] | 64 | 24.79 | — | — | — | — | — | — | +21.0% | — |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=128] | 128 | 48.39 | — | — | — | — | — | — | +14.1% | — |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=256] | 1 | 0.21 | — | — | — | — | — | — | +22.0% | — |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=256] | 8 | 1.60 | — | — | — | — | — | — | +21.8% | — |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=256] | 16 | 3.19 | — | — | — | — | — | — | +22.8% | — |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=256] | 32 | 6.34 | — | — | — | — | — | — | +20.6% | — |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=256] | 64 | 12.51 | — | — | — | — | — | — | +17.1% | — |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=256] | 128 | 24.84 | — | — | — | — | — | — | +2.7% | — |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=512] | 1 | 0.11 | — | — | — | — | — | — | +23.1% | — |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=512] | 8 | 0.79 | — | — | — | — | — | — | +22.6% | — |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=512] | 16 | 1.58 | — | — | — | — | — | — | +22.3% | — |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=512] | 32 | 3.14 | — | — | — | — | — | — | +21.7% | — |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=512] | 64 | 6.24 | — | — | — | — | — | — | +6.4% | — |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=512] | 128 | 11.56 | — | — | — | — | — | — | -12.7% | — |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=128] | 1 | 0.42 | — | — | — | — | — | — | +24.1% | — |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=128] | 8 | 3.12 | — | — | — | — | — | — | +27.2% | — |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=128] | 16 | 6.21 | — | — | — | — | — | — | +27.1% | — |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=128] | 32 | 12.23 | 12.24 | — | 12.24 | 1.001 | 0.999 | — | +23.0% | 1.000 |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=128] | 64 | 23.86 | — | — | — | — | — | — | +21.2% | — |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=128] | 128 | 45.01 | — | — | — | — | — | — | +10.3% | — |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=256] | 1 | 0.21 | — | — | — | — | — | — | +23.3% | — |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=256] | 8 | 1.58 | — | — | — | — | — | — | +24.5% | — |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=256] | 16 | 3.17 | — | — | — | — | — | — | +23.9% | — |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=256] | 32 | 6.27 | — | — | — | — | — | — | +21.1% | — |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=256] | 64 | 12.32 | — | — | — | — | — | — | +16.6% | — |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=256] | 128 | 23.19 | — | — | — | — | — | — | -0.1% | — |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=512] | 1 | 0.11 | — | — | — | — | — | — | +23.7% | — |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=512] | 8 | 0.80 | — | — | — | — | — | — | +23.0% | — |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=512] | 16 | 1.59 | — | — | — | — | — | — | +22.5% | — |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=512] | 32 | 3.14 | — | — | — | — | — | — | +20.9% | — |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=512] | 64 | 6.26 | — | — | — | — | — | — | +3.5% | — |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=512] | 128 | 10.21 | — | — | — | — | — | — | -8.5% | — |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=128] | 1 | 0.42 | — | — | — | — | — | — | +23.0% | — |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=128] | 8 | 3.13 | — | — | — | — | — | — | +25.1% | — |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=128] | 16 | 6.15 | — | — | — | — | — | — | +22.7% | — |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=128] | 32 | 11.77 | — | — | — | — | — | — | +21.2% | — |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=128] | 64 | 21.79 | — | — | — | — | — | — | +20.5% | — |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=128] | 128 | 30.57 | — | — | — | — | — | — | +25.1% | — |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=256] | 1 | 0.21 | — | — | — | — | — | — | +23.8% | — |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=256] | 8 | 1.56 | — | — | — | — | — | — | +25.0% | — |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=256] | 16 | 3.09 | — | — | — | — | — | — | +24.0% | — |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=256] | 32 | 6.03 | — | — | — | — | — | — | +21.7% | — |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=256] | 64 | 11.61 | — | — | — | — | — | — | +15.5% | — |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=256] | 128 | 15.86 | — | — | — | — | — | — | +19.1% | — |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=512] | 1 | 0.11 | — | — | — | — | — | — | +24.6% | — |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=512] | 8 | 0.79 | — | — | — | — | — | — | +23.3% | — |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=512] | 16 | 1.56 | — | — | — | — | — | — | +23.1% | — |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=512] | 32 | 3.08 | — | — | — | — | — | — | +18.8% | — |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=512] | 64 | 5.93 | — | — | — | — | — | — | +1.8% | — |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=512] | 128 | 7.35 | — | — | — | — | — | — | +9.3% | — |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=128] | 1 | 0.77 | — | — | — | — | — | — | +28.2% | — |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=128] | 8 | 5.76 | — | — | — | — | — | — | +29.6% | — |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=128] | 16 | 11.82 | — | — | — | — | — | — | +26.8% | — |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=128] | 32 | 23.32 | — | — | — | — | — | — | +27.8% | — |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=128] | 64 | 45.80 | — | — | — | — | — | — | +28.3% | — |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=128] | 128 | 90.62 | — | — | — | — | — | — | +25.8% | — |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=256] | 1 | 0.39 | — | — | — | — | — | — | +27.0% | — |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=256] | 8 | 2.92 | — | — | — | — | — | — | +28.2% | — |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=256] | 16 | 5.94 | — | — | — | — | — | — | +26.2% | — |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=256] | 32 | 11.81 | — | — | — | — | — | — | +26.4% | — |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=256] | 64 | 23.09 | — | — | — | — | — | — | +26.1% | — |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=256] | 128 | 45.69 | — | — | — | — | — | — | +18.7% | — |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=512] | 1 | 0.19 | — | — | — | — | — | — | +28.2% | — |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=512] | 8 | 1.45 | — | — | — | — | — | — | +29.2% | — |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=512] | 16 | 2.94 | — | — | — | — | — | — | +27.0% | — |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=512] | 32 | 5.85 | — | — | — | — | — | — | +27.6% | — |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=512] | 64 | 11.47 | — | — | — | — | — | — | +21.0% | — |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=512] | 128 | 22.83 | — | — | — | — | — | — | +0.8% | — |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=128] | 1 | 0.78 | — | — | — | — | — | — | +25.8% | — |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=128] | 8 | 5.88 | — | — | — | — | — | — | +27.2% | — |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=128] | 16 | 11.99 | — | — | — | — | — | — | +24.7% | — |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=128] | 32 | 23.71 | 23.58 | — | 23.63 | 0.994 | 1.002 | — | +24.4% | 0.997 |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=128] | 64 | 45.85 | — | — | — | — | — | — | +26.3% | — |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=128] | 128 | 89.03 | — | — | — | — | — | — | +21.6% | — |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=256] | 1 | 0.39 | — | — | — | — | — | — | +27.0% | — |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=256] | 8 | 2.91 | — | — | — | — | — | — | +28.4% | — |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=256] | 16 | 5.91 | — | — | — | — | — | — | +26.7% | — |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=256] | 32 | 11.70 | — | — | — | — | — | — | +27.1% | — |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=256] | 64 | 22.90 | — | — | — | — | — | — | +26.3% | — |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=256] | 128 | 44.90 | — | — | — | — | — | — | +15.9% | — |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=512] | 1 | 0.20 | — | — | — | — | — | — | +26.3% | — |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=512] | 8 | 1.47 | — | — | — | — | — | — | +27.0% | — |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=512] | 16 | 2.99 | — | — | — | — | — | — | +25.2% | — |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=512] | 32 | 5.93 | — | — | — | — | — | — | +25.9% | — |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=512] | 64 | 11.64 | — | — | — | — | — | — | +17.9% | — |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=512] | 128 | 22.84 | — | — | — | — | — | — | -3.4% | — |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=128] | 1 | 0.77 | — | — | — | — | — | — | +27.2% | — |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=128] | 8 | 5.76 | — | — | — | — | — | — | +29.3% | — |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=128] | 16 | 11.63 | — | — | — | — | — | — | +26.3% | — |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=128] | 32 | 22.66 | — | — | — | — | — | — | +26.7% | — |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=128] | 64 | 43.17 | — | — | — | — | — | — | +24.8% | — |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=128] | 128 | 79.22 | — | — | — | — | — | — | +12.6% | — |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=256] | 1 | 0.39 | — | — | — | — | — | — | +27.1% | — |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=256] | 8 | 2.91 | — | — | — | — | — | — | +28.1% | — |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=256] | 16 | 5.92 | — | — | — | — | — | — | +25.5% | — |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=256] | 32 | 11.60 | — | — | — | — | — | — | +26.4% | — |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=256] | 64 | 22.43 | — | — | — | — | — | — | +21.8% | — |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=256] | 128 | 42.06 | — | — | — | — | — | — | +4.6% | — |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=512] | 1 | 0.19 | — | — | — | — | — | — | +28.1% | — |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=512] | 8 | 1.45 | — | — | — | — | — | — | +29.0% | — |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=512] | 16 | 2.94 | — | — | — | — | — | — | +27.1% | — |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=512] | 32 | 5.81 | — | — | — | — | — | — | +27.7% | — |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=512] | 64 | 11.28 | — | — | — | — | — | — | +15.5% | — |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=512] | 128 | 19.96 | — | — | — | — | — | — | -3.4% | — |
| google/mobilenet_v2_1.0_224 [resolution=128] | 1 | 132.07 | — | — | — | — | — | — | — | — |
| google/mobilenet_v2_1.0_224 [resolution=128] | 8 | 1083.10 | — | — | — | — | — | — | — | — |
| google/mobilenet_v2_1.0_224 [resolution=128] | 16 | 2146.63 | — | — | — | — | — | — | — | — |
| google/mobilenet_v2_1.0_224 [resolution=128] | 32 | 4248.57 | — | — | — | — | — | — | — | — |
| google/mobilenet_v2_1.0_224 [resolution=128] | 64 | 8630.45 | — | — | — | — | — | — | — | — |
| google/mobilenet_v2_1.0_224 [resolution=128] | 128 | 9439.76 | — | — | — | — | — | — | — | — |
| google/mobilenet_v2_1.0_224 [resolution=224] | 1 | 132.43 | — | — | — | — | — | — | — | — |
| google/mobilenet_v2_1.0_224 [resolution=224] | 8 | 1050.78 | — | — | — | — | — | — | — | — |
| google/mobilenet_v2_1.0_224 [resolution=224] | 16 | 2122.55 | — | — | — | — | — | — | — | — |
| google/mobilenet_v2_1.0_224 [resolution=224] | 32 | 3180.10 | 3190.54 | — | 3190.74 | 1.003 | 1.000 | — | — | 1.003 |
| google/mobilenet_v2_1.0_224 [resolution=224] | 64 | 3274.56 | — | — | — | — | — | — | — | — |
| google/mobilenet_v2_1.0_224 [resolution=224] | 128 | 3318.25 | — | — | — | — | — | — | — | — |
| google/mobilenet_v2_1.0_224 [resolution=256] | 1 | 132.30 | — | — | — | — | — | — | — | — |
| google/mobilenet_v2_1.0_224 [resolution=256] | 8 | 1071.83 | — | — | — | — | — | — | — | — |
| google/mobilenet_v2_1.0_224 [resolution=256] | 16 | 2144.43 | — | — | — | — | — | — | — | — |
| google/mobilenet_v2_1.0_224 [resolution=256] | 32 | 2532.98 | — | — | — | — | — | — | — | — |
| google/mobilenet_v2_1.0_224 [resolution=256] | 64 | 2615.75 | — | — | — | — | — | — | — | — |
| google/mobilenet_v2_1.0_224 [resolution=256] | 128 | 2658.18 | — | — | — | — | — | — | — | — |
| google/mobilenet_v2_1.0_224 [resolution=512] | 1 | 130.50 | — | — | — | — | — | — | — | — |
| google/mobilenet_v2_1.0_224 [resolution=512] | 8 | 642.75 | — | — | — | — | — | — | — | — |
| google/mobilenet_v2_1.0_224 [resolution=512] | 16 | 666.35 | — | — | — | — | — | — | — | — |
| google/mobilenet_v2_1.0_224 [resolution=512] | 32 | 681.66 | — | — | — | — | — | — | — | — |
| google/mobilenet_v2_1.0_224 [resolution=512] | 64 | 690.24 | — | — | — | — | — | — | — | — |
| google/mobilenet_v2_1.0_224 [resolution=512] | 128 | 695.74 | — | — | — | — | — | — | — | — |
| google/vit-large-patch16-224 | 1 | 95.56 | — | — | — | — | — | — | -10.8% | — |
| google/vit-large-patch16-224 | 8 | 319.20 | — | — | — | — | — | — | -6.3% | — |
| google/vit-large-patch16-224 | 16 | 362.13 | — | — | — | — | — | — | -3.8% | — |
| google/vit-large-patch16-224 | 32 | 385.77 | 386.05 | — | 386.02 | 1.001 | 1.000 | — | -2.6% | 1.001 |
| google/vit-large-patch16-224 | 64 | 415.61 | — | — | — | — | — | — | -6.5% | — |
| google/vit-large-patch16-224 | 128 | 418.03 | — | — | — | — | — | — | -4.4% | — |
| microsoft/resnet-18 [resolution=128] | 1 | 370.05 | — | — | — | — | — | — | +28.2% | — |
| microsoft/resnet-18 [resolution=128] | 8 | 2790.58 | — | — | — | — | — | — | +36.1% | — |
| microsoft/resnet-18 [resolution=128] | 16 | 5791.94 | — | — | — | — | — | — | +27.5% | — |
| microsoft/resnet-18 [resolution=128] | 32 | 11146.99 | — | — | — | — | — | — | -4.8% | — |
| microsoft/resnet-18 [resolution=128] | 64 | 13914.07 | — | — | — | — | — | — | -4.4% | — |
| microsoft/resnet-18 [resolution=128] | 128 | 15207.61 | — | — | — | — | — | — | -1.7% | — |
| microsoft/resnet-18 [resolution=224] | 1 | 353.64 | — | — | — | — | — | — | +34.2% | — |
| microsoft/resnet-18 [resolution=224] | 8 | 2841.65 | — | — | — | — | — | — | +7.7% | — |
| microsoft/resnet-18 [resolution=224] | 16 | 4537.97 | — | — | — | — | — | — | -10.2% | — |
| microsoft/resnet-18 [resolution=224] | 32 | 4890.89 | 4927.49 | — | 4928.73 | 1.007 | 1.000 | — | -6.2% | 1.008 |
| microsoft/resnet-18 [resolution=224] | 64 | 5128.32 | — | — | — | — | — | — | -1.2% | — |
| microsoft/resnet-18 [resolution=224] | 128 | 5400.13 | — | — | — | — | — | — | -0.5% | — |
| microsoft/resnet-18 [resolution=256] | 1 | 355.84 | — | — | — | — | — | — | +33.4% | — |
| microsoft/resnet-18 [resolution=256] | 8 | 2913.54 | — | — | — | — | — | — | -9.6% | — |
| microsoft/resnet-18 [resolution=256] | 16 | 3643.34 | — | — | — | — | — | — | -8.7% | — |
| microsoft/resnet-18 [resolution=256] | 32 | 3787.82 | — | — | — | — | — | — | -1.2% | — |
| microsoft/resnet-18 [resolution=256] | 64 | 3990.49 | — | — | — | — | — | — | +0.3% | — |
| microsoft/resnet-18 [resolution=256] | 128 | 4156.84 | — | — | — | — | — | — | +1.4% | — |
| microsoft/resnet-18 [resolution=512] | 1 | 363.65 | — | — | — | — | — | — | +25.1% | — |
| microsoft/resnet-18 [resolution=512] | 8 | 974.25 | — | — | — | — | — | — | -4.8% | — |
| microsoft/resnet-18 [resolution=512] | 16 | 1023.68 | — | — | — | — | — | — | -2.8% | — |
| microsoft/resnet-18 [resolution=512] | 32 | 1048.71 | — | — | — | — | — | — | +0.2% | — |
| microsoft/resnet-18 [resolution=512] | 64 | 1056.99 | — | — | — | — | — | — | +1.5% | — |
| microsoft/resnet-18 [resolution=512] | 128 | 1067.70 | — | — | — | — | — | — | +1.4% | — |
| microsoft/resnet-50 [resolution=128] | 1 | 152.63 | — | — | — | — | — | — | +22.4% | — |
| microsoft/resnet-50 [resolution=128] | 8 | 1241.68 | — | — | — | — | — | — | +20.3% | — |
| microsoft/resnet-50 [resolution=128] | 16 | 2463.43 | — | — | — | — | — | — | +21.3% | — |
| microsoft/resnet-50 [resolution=128] | 32 | 4636.93 | — | — | — | — | — | — | -3.3% | — |
| microsoft/resnet-50 [resolution=128] | 64 | 5275.62 | — | — | — | — | — | — | +0.8% | — |
| microsoft/resnet-50 [resolution=128] | 128 | 5489.86 | — | — | — | — | — | — | +5.5% | — |
| microsoft/resnet-50 [resolution=224] | 1 | 152.09 | — | — | — | — | — | — | +22.8% | — |
| microsoft/resnet-50 [resolution=224] | 8 | 1237.47 | — | — | — | — | — | — | +5.6% | — |
| microsoft/resnet-50 [resolution=224] | 16 | 1697.10 | — | — | — | — | — | — | -3.4% | — |
| microsoft/resnet-50 [resolution=224] | 32 | 1799.37 | 1804.32 | — | 1804.26 | 1.003 | 1.000 | — | +1.3% | 1.003 |
| microsoft/resnet-50 [resolution=224] | 64 | 1876.93 | — | — | — | — | — | — | +3.6% | — |
| microsoft/resnet-50 [resolution=224] | 128 | 1943.17 | — | — | — | — | — | — | +4.4% | — |
| microsoft/resnet-50 [resolution=256] | 1 | 153.10 | — | — | — | — | — | — | +22.0% | — |
| microsoft/resnet-50 [resolution=256] | 8 | 1241.34 | — | — | — | — | — | — | -10.1% | — |
| microsoft/resnet-50 [resolution=256] | 16 | 1404.06 | — | — | — | — | — | — | -5.3% | — |
| microsoft/resnet-50 [resolution=256] | 32 | 1449.19 | — | — | — | — | — | — | +0.1% | — |
| microsoft/resnet-50 [resolution=256] | 64 | 1509.92 | — | — | — | — | — | — | +1.1% | — |
| microsoft/resnet-50 [resolution=256] | 128 | 1551.74 | — | — | — | — | — | — | +1.2% | — |
| microsoft/resnet-50 [resolution=512] | 1 | 153.81 | — | — | — | — | — | — | +21.5% | — |
| microsoft/resnet-50 [resolution=512] | 8 | 365.51 | — | — | — | — | — | — | -1.4% | — |
| microsoft/resnet-50 [resolution=512] | 16 | 380.48 | — | — | — | — | — | — | +0.1% | — |
| microsoft/resnet-50 [resolution=512] | 32 | 388.74 | — | — | — | — | — | — | +1.0% | — |
| microsoft/resnet-50 [resolution=512] | 64 | 393.74 | — | — | — | — | — | — | +1.3% | — |
| microsoft/resnet-50 [resolution=512] | 128 | 398.81 | — | — | — | — | — | — | +0.9% | — |
| openai-community/gpt2 [max_new_tokens=128, seq_len=128] | 1 | 1.08 | — | — | — | — | — | — | +14.0% | — |
| openai-community/gpt2 [max_new_tokens=128, seq_len=128] | 8 | 8.58 | — | — | — | — | — | — | +9.2% | — |
| openai-community/gpt2 [max_new_tokens=128, seq_len=128] | 16 | 16.94 | — | — | — | — | — | — | +9.1% | — |
| openai-community/gpt2 [max_new_tokens=128, seq_len=128] | 32 | 32.47 | — | — | — | — | — | — | +8.4% | — |
| openai-community/gpt2 [max_new_tokens=128, seq_len=128] | 64 | 63.14 | — | — | — | — | — | — | -8.4% | — |
| openai-community/gpt2 [max_new_tokens=128, seq_len=128] | 128 | 88.17 | — | — | — | — | — | — | -5.6% | — |
| openai-community/gpt2 [max_new_tokens=128, seq_len=256] | 1 | 1.06 | — | — | — | — | — | — | +17.1% | — |
| openai-community/gpt2 [max_new_tokens=128, seq_len=256] | 8 | 8.40 | — | — | — | — | — | — | +11.0% | — |
| openai-community/gpt2 [max_new_tokens=128, seq_len=256] | 16 | 16.80 | — | — | — | — | — | — | +6.3% | — |
| openai-community/gpt2 [max_new_tokens=128, seq_len=256] | 32 | 31.17 | 31.44 | — | 31.41 | 1.008 | 0.999 | — | +0.6% | 1.008 |
| openai-community/gpt2 [max_new_tokens=128, seq_len=256] | 64 | 53.81 | — | — | — | — | — | — | -20.5% | — |
| openai-community/gpt2 [max_new_tokens=128, seq_len=256] | 128 | 59.09 | — | — | — | — | — | — | -10.4% | — |
| openai-community/gpt2 [max_new_tokens=128, seq_len=512] | 1 | 1.07 | — | — | — | — | — | — | — | — |
| openai-community/gpt2 [max_new_tokens=128, seq_len=512] | 8 | 8.13 | — | — | — | — | — | — | — | — |
| openai-community/gpt2 [max_new_tokens=128, seq_len=512] | 16 | 16.20 | — | — | — | — | — | — | — | — |
| openai-community/gpt2 [max_new_tokens=128, seq_len=512] | 32 | 29.08 | — | — | — | — | — | — | — | — |
| openai-community/gpt2 [max_new_tokens=128, seq_len=512] | 64 | 33.54 | — | — | — | — | — | — | — | — |
| openai-community/gpt2 [max_new_tokens=128, seq_len=512] | 128 | 35.42 | — | — | — | — | — | — | — | — |
| openai-community/gpt2 [max_new_tokens=256, seq_len=128] | 1 | 0.54 | — | — | — | — | — | — | +13.4% | — |
| openai-community/gpt2 [max_new_tokens=256, seq_len=128] | 8 | 4.35 | — | — | — | — | — | — | +7.8% | — |
| openai-community/gpt2 [max_new_tokens=256, seq_len=128] | 16 | 8.65 | — | — | — | — | — | — | +6.2% | — |
| openai-community/gpt2 [max_new_tokens=256, seq_len=128] | 32 | 16.59 | — | — | — | — | — | — | +2.5% | — |
| openai-community/gpt2 [max_new_tokens=256, seq_len=128] | 64 | 31.15 | — | — | — | — | — | — | -17.9% | — |
| openai-community/gpt2 [max_new_tokens=256, seq_len=128] | 128 | 38.14 | — | — | — | — | — | — | -10.5% | — |
| openai-community/gpt2 [max_new_tokens=256, seq_len=256] | 1 | 0.54 | — | — | — | — | — | — | +15.0% | — |
| openai-community/gpt2 [max_new_tokens=256, seq_len=256] | 8 | 4.30 | — | — | — | — | — | — | +9.1% | — |
| openai-community/gpt2 [max_new_tokens=256, seq_len=256] | 16 | 8.51 | — | — | — | — | — | — | +5.3% | — |
| openai-community/gpt2 [max_new_tokens=256, seq_len=256] | 32 | 16.20 | — | — | — | — | — | — | -4.8% | — |
| openai-community/gpt2 [max_new_tokens=256, seq_len=256] | 64 | 25.23 | — | — | — | — | — | — | -21.3% | — |
| openai-community/gpt2 [max_new_tokens=256, seq_len=256] | 128 | 27.49 | — | — | — | — | — | — | -13.7% | — |
| openai-community/gpt2 [max_new_tokens=256, seq_len=512] | 1 | 0.54 | — | — | — | — | — | — | — | — |
| openai-community/gpt2 [max_new_tokens=256, seq_len=512] | 8 | 4.17 | — | — | — | — | — | — | — | — |
| openai-community/gpt2 [max_new_tokens=256, seq_len=512] | 16 | 8.37 | — | — | — | — | — | — | — | — |
| openai-community/gpt2 [max_new_tokens=256, seq_len=512] | 32 | 14.68 | — | — | — | — | — | — | — | — |
| openai-community/gpt2 [max_new_tokens=256, seq_len=512] | 64 | 16.66 | — | — | — | — | — | — | — | — |
| openai-community/gpt2 [max_new_tokens=256, seq_len=512] | 128 | 17.54 | — | — | — | — | — | — | — | — |
| openai-community/gpt2 [max_new_tokens=512, seq_len=128] | 1 | 0.27 | — | — | — | — | — | — | — | — |
| openai-community/gpt2 [max_new_tokens=512, seq_len=128] | 8 | 2.18 | — | — | — | — | — | — | — | — |
| openai-community/gpt2 [max_new_tokens=512, seq_len=128] | 16 | 4.36 | — | — | — | — | — | — | — | — |
| openai-community/gpt2 [max_new_tokens=512, seq_len=128] | 32 | 8.38 | — | — | — | — | — | — | — | — |
| openai-community/gpt2 [max_new_tokens=512, seq_len=128] | 64 | 12.69 | — | — | — | — | — | — | — | — |
| openai-community/gpt2 [max_new_tokens=512, seq_len=128] | 128 | 14.33 | — | — | — | — | — | — | — | — |
| openai-community/gpt2 [max_new_tokens=512, seq_len=256] | 1 | 0.27 | — | — | — | — | — | — | — | — |
| openai-community/gpt2 [max_new_tokens=512, seq_len=256] | 8 | 2.15 | — | — | — | — | — | — | — | — |
| openai-community/gpt2 [max_new_tokens=512, seq_len=256] | 16 | 4.31 | — | — | — | — | — | — | — | — |
| openai-community/gpt2 [max_new_tokens=512, seq_len=256] | 32 | 7.99 | — | — | — | — | — | — | — | — |
| openai-community/gpt2 [max_new_tokens=512, seq_len=256] | 64 | 10.47 | — | — | — | — | — | — | — | — |
| openai-community/gpt2 [max_new_tokens=512, seq_len=256] | 128 | 11.20 | — | — | — | — | — | — | — | — |
| openai-community/gpt2 [max_new_tokens=512, seq_len=512] | 1 | 0.27 | — | — | — | — | — | — | — | — |
| openai-community/gpt2 [max_new_tokens=512, seq_len=512] | 8 | 2.11 | — | — | — | — | — | — | — | — |
| openai-community/gpt2 [max_new_tokens=512, seq_len=512] | 16 | 4.28 | — | — | — | — | — | — | — | — |
| openai-community/gpt2 [max_new_tokens=512, seq_len=512] | 32 | 6.69 | — | — | — | — | — | — | — | — |
| openai-community/gpt2 [max_new_tokens=512, seq_len=512] | 64 | 7.45 | — | — | — | — | — | — | — | — |
| openai-community/gpt2 [max_new_tokens=512, seq_len=512] | 128 | 7.77 | — | — | — | — | — | — | — | — |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=128] | 1 | 0.59 | — | — | — | — | — | — | +37.7% | — |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=128] | 8 | 4.65 | — | — | — | — | — | — | +29.8% | — |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=128] | 16 | 9.17 | — | — | — | — | — | — | +24.7% | — |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=128] | 32 | 17.33 | — | — | — | — | — | — | +16.2% | — |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=128] | 64 | 31.62 | — | — | — | — | — | — | -8.1% | — |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=128] | 128 | 35.85 | — | — | — | — | — | — | -5.8% | — |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=256] | 1 | 0.57 | — | — | — | — | — | — | +41.7% | — |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=256] | 8 | 4.55 | — | — | — | — | — | — | +30.5% | — |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=256] | 16 | 8.89 | — | — | — | — | — | — | +17.9% | — |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=256] | 32 | 16.44 | 16.45 | — | 16.41 | 1.000 | 0.998 | — | -6.6% | 0.998 |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=256] | 64 | 21.94 | — | — | — | — | — | — | -14.6% | — |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=256] | 128 | 23.45 | — | — | — | — | — | — | -10.3% | — |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=512] | 1 | 0.58 | — | — | — | — | — | — | — | — |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=512] | 8 | 4.46 | — | — | — | — | — | — | — | — |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=512] | 16 | 8.49 | — | — | — | — | — | — | — | — |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=512] | 32 | 12.06 | — | — | — | — | — | — | — | — |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=512] | 64 | 13.31 | — | — | — | — | — | — | — | — |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=128] | 1 | 0.30 | — | — | — | — | — | — | +37.5% | — |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=128] | 8 | 2.36 | — | — | — | — | — | — | +27.8% | — |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=128] | 16 | 4.68 | — | — | — | — | — | — | +19.2% | — |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=128] | 32 | 8.86 | — | — | — | — | — | — | +1.6% | — |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=128] | 64 | 13.89 | — | — | — | — | — | — | -14.2% | — |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=128] | 128 | 15.30 | — | — | — | — | — | — | -10.8% | — |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=256] | 1 | 0.29 | — | — | — | — | — | — | +41.3% | — |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=256] | 8 | 2.31 | — | — | — | — | — | — | +29.4% | — |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=256] | 16 | 4.56 | — | — | — | — | — | — | +13.6% | — |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=256] | 32 | 8.28 | — | — | — | — | — | — | -13.5% | — |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=256] | 64 | 10.20 | — | — | — | — | — | — | -18.1% | — |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=256] | 128 | 10.82 | — | — | — | — | — | — | -13.5% | — |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=512] | 1 | 0.29 | — | — | — | — | — | — | — | — |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=512] | 8 | 2.28 | — | — | — | — | — | — | — | — |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=512] | 16 | 4.44 | — | — | — | — | — | — | — | — |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=512] | 32 | 5.96 | — | — | — | — | — | — | — | — |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=512] | 64 | 6.57 | — | — | — | — | — | — | — | — |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=128] | 1 | 0.14 | — | — | — | — | — | — | — | — |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=128] | 8 | 1.16 | — | — | — | — | — | — | — | — |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=128] | 16 | 2.31 | — | — | — | — | — | — | — | — |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=128] | 32 | 4.05 | — | — | — | — | — | — | — | — |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=128] | 64 | 5.28 | — | — | — | — | — | — | — | — |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=128] | 128 | 5.64 | — | — | — | — | — | — | — | — |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=256] | 1 | 0.15 | — | — | — | — | — | — | — | — |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=256] | 8 | 1.18 | — | — | — | — | — | — | — | — |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=256] | 16 | 2.32 | — | — | — | — | — | — | — | — |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=256] | 32 | 3.60 | — | — | — | — | — | — | — | — |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=256] | 64 | 4.17 | — | — | — | — | — | — | — | — |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=256] | 128 | 4.35 | — | — | — | — | — | — | — | — |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=512] | 1 | 0.15 | — | — | — | — | — | — | — | — |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=512] | 8 | 1.16 | — | — | — | — | — | — | — | — |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=512] | 16 | 2.14 | — | — | — | — | — | — | — | — |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=512] | 32 | 2.67 | — | — | — | — | — | — | — | — |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=512] | 64 | 2.92 | — | — | — | — | — | — | — | — |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=128] | 1 | 0.31 | — | — | — | — | — | — | +7.7% | — |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=128] | 8 | 2.38 | — | — | — | — | — | — | +4.3% | — |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=128] | 16 | 4.70 | — | — | — | — | — | — | -1.5% | — |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=128] | 32 | 8.31 | — | — | — | — | — | — | -5.6% | — |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=128] | 64 | 10.40 | — | — | — | — | — | — | +1.1% | — |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=256] | 1 | 0.31 | — | — | — | — | — | — | +8.7% | — |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=256] | 8 | 2.34 | — | — | — | — | — | — | +3.9% | — |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=256] | 16 | 4.49 | — | — | — | — | — | — | -8.8% | — |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=256] | 32 | 6.13 | 6.13 | — | 6.13 | 1.000 | 1.000 | — | -9.1% | 1.000 |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=256] | 64 | 6.97 | — | — | — | — | — | — | -5.6% | — |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=512] | 1 | 0.31 | — | — | — | — | — | — | — | — |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=512] | 8 | 2.23 | — | — | — | — | — | — | — | — |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=512] | 16 | 3.20 | — | — | — | — | — | — | — | — |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=512] | 32 | 3.87 | — | — | — | — | — | — | — | — |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=128] | 1 | 0.15 | — | — | — | — | — | — | +8.7% | — |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=128] | 8 | 1.20 | — | — | — | — | — | — | +3.2% | — |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=128] | 16 | 2.38 | — | — | — | — | — | — | -6.6% | — |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=128] | 32 | 3.79 | — | — | — | — | — | — | -10.7% | — |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=128] | 64 | 4.54 | — | — | — | — | — | — | -6.5% | — |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=256] | 1 | 0.16 | — | — | — | — | — | — | +7.0% | — |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=256] | 8 | 1.21 | — | — | — | — | — | — | +1.8% | — |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=256] | 16 | 2.17 | — | — | — | — | — | — | -7.9% | — |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=256] | 32 | 2.90 | — | — | — | — | — | — | -12.2% | — |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=512] | 1 | 0.16 | — | — | — | — | — | — | — | — |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=512] | 8 | 1.17 | — | — | — | — | — | — | — | — |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=512] | 16 | 1.60 | — | — | — | — | — | — | — | — |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=512] | 32 | 1.93 | — | — | — | — | — | — | — | — |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=128] | 1 | 0.08 | — | — | — | — | — | — | — | — |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=128] | 8 | 0.61 | — | — | — | — | — | — | — | — |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=128] | 16 | 1.08 | — | — | — | — | — | — | — | — |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=128] | 32 | 1.50 | — | — | — | — | — | — | — | — |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=256] | 1 | 0.08 | — | — | — | — | — | — | — | — |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=256] | 8 | 0.61 | — | — | — | — | — | — | — | — |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=256] | 16 | 0.96 | — | — | — | — | — | — | — | — |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=256] | 32 | 1.22 | — | — | — | — | — | — | — | — |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=512] | 1 | 0.08 | — | — | — | — | — | — | — | — |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=512] | 8 | 0.56 | — | — | — | — | — | — | — | — |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=512] | 16 | 0.73 | — | — | — | — | — | — | — | — |

→ A→B 가 파이프라이닝 이득, B→C 가 스로틀링.
→ 제품의 처리량을 현실화하려면 이 두 계수가 필요하다.

## 5. 관찰 (해석 아님)
- bytes 불일치가 있었던 조건: 없음
- 예측기 warnings 원문:
  - Qwen/Qwen2-1.5B batch=1: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - Qwen/Qwen2-1.5B batch=8: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - Qwen/Qwen2-1.5B batch=16: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - Qwen/Qwen2-1.5B batch=32: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - Qwen/Qwen2-1.5B batch=64: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - Qwen/Qwen2-1.5B batch=128: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - Qwen/Qwen2-1.5B batch=1: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - Qwen/Qwen2-1.5B batch=8: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - Qwen/Qwen2-1.5B batch=16: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - Qwen/Qwen2-1.5B batch=32: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - Qwen/Qwen2-1.5B batch=64: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - Qwen/Qwen2-1.5B batch=128: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - Qwen/Qwen2-1.5B batch=1: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - Qwen/Qwen2-1.5B batch=8: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - Qwen/Qwen2-1.5B batch=16: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - Qwen/Qwen2-1.5B batch=32: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - Qwen/Qwen2-1.5B batch=64: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - Qwen/Qwen2-1.5B batch=128: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - Qwen/Qwen2-1.5B batch=1: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - Qwen/Qwen2-1.5B batch=8: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - Qwen/Qwen2-1.5B batch=16: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - Qwen/Qwen2-1.5B batch=32: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - Qwen/Qwen2-1.5B batch=64: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - Qwen/Qwen2-1.5B batch=128: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - Qwen/Qwen2-1.5B batch=1: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - Qwen/Qwen2-1.5B batch=8: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - Qwen/Qwen2-1.5B batch=16: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - Qwen/Qwen2-1.5B batch=32: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - Qwen/Qwen2-1.5B batch=64: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - Qwen/Qwen2-1.5B batch=128: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - Qwen/Qwen2-1.5B batch=1: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - Qwen/Qwen2-1.5B batch=8: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - Qwen/Qwen2-1.5B batch=16: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - Qwen/Qwen2-1.5B batch=32: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - Qwen/Qwen2-1.5B batch=64: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - Qwen/Qwen2-1.5B batch=128: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - Qwen/Qwen2-1.5B batch=1: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - Qwen/Qwen2-1.5B batch=8: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - Qwen/Qwen2-1.5B batch=16: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - Qwen/Qwen2-1.5B batch=32: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - Qwen/Qwen2-1.5B batch=64: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - Qwen/Qwen2-1.5B batch=128: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - Qwen/Qwen2-1.5B batch=1: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - Qwen/Qwen2-1.5B batch=8: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - Qwen/Qwen2-1.5B batch=16: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - Qwen/Qwen2-1.5B batch=32: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - Qwen/Qwen2-1.5B batch=64: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - Qwen/Qwen2-1.5B batch=128: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - Qwen/Qwen2-1.5B batch=1: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - Qwen/Qwen2-1.5B batch=8: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - Qwen/Qwen2-1.5B batch=16: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - Qwen/Qwen2-1.5B batch=32: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - Qwen/Qwen2-1.5B batch=64: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - Qwen/Qwen2-1.5B batch=128: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=1: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=8: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=16: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=32: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=64: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=128: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=1: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=8: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=16: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=32: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=64: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=128: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=1: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=8: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=16: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=32: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=64: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=128: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=1: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=8: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=16: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=32: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=64: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=128: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=1: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=8: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=16: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=32: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=64: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=128: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=1: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=8: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=16: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=32: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=64: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=128: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=1: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=8: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=16: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=32: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=64: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=128: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=1: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=8: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=16: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=32: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=64: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=128: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=1: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=8: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=16: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=32: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=64: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=128: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - facebook/opt-125m batch=1: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - facebook/opt-125m batch=8: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - facebook/opt-125m batch=16: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - facebook/opt-125m batch=32: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - facebook/opt-125m batch=64: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - facebook/opt-125m batch=128: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - facebook/opt-125m batch=1: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - facebook/opt-125m batch=8: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - facebook/opt-125m batch=16: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - facebook/opt-125m batch=32: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - facebook/opt-125m batch=64: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - facebook/opt-125m batch=128: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - facebook/opt-125m batch=1: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - facebook/opt-125m batch=8: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - facebook/opt-125m batch=16: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - facebook/opt-125m batch=32: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - facebook/opt-125m batch=64: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - facebook/opt-125m batch=128: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - facebook/opt-125m batch=1: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - facebook/opt-125m batch=8: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - facebook/opt-125m batch=16: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - facebook/opt-125m batch=32: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - facebook/opt-125m batch=64: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - facebook/opt-125m batch=128: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - facebook/opt-125m batch=1: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - facebook/opt-125m batch=8: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - facebook/opt-125m batch=16: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - facebook/opt-125m batch=32: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - facebook/opt-125m batch=64: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - facebook/opt-125m batch=128: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - facebook/opt-125m batch=1: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - facebook/opt-125m batch=8: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - facebook/opt-125m batch=16: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - facebook/opt-125m batch=32: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - facebook/opt-125m batch=64: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - facebook/opt-125m batch=128: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - facebook/opt-125m batch=1: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - facebook/opt-125m batch=8: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - facebook/opt-125m batch=16: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - facebook/opt-125m batch=32: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - facebook/opt-125m batch=64: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - facebook/opt-125m batch=128: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - facebook/opt-125m batch=1: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - facebook/opt-125m batch=8: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - facebook/opt-125m batch=16: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - facebook/opt-125m batch=32: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - facebook/opt-125m batch=64: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - facebook/opt-125m batch=128: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - facebook/opt-125m batch=1: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - facebook/opt-125m batch=8: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - facebook/opt-125m batch=16: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - facebook/opt-125m batch=32: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - facebook/opt-125m batch=64: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - facebook/opt-125m batch=128: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - google-t5/t5-3b batch=1: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - google-t5/t5-3b batch=8: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - google-t5/t5-3b batch=16: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - google-t5/t5-3b batch=32: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - google-t5/t5-3b batch=64: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - google-t5/t5-3b batch=1: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - google-t5/t5-3b batch=8: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - google-t5/t5-3b batch=16: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - google-t5/t5-3b batch=32: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - google-t5/t5-3b batch=64: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - google-t5/t5-3b batch=1: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - google-t5/t5-3b batch=8: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - google-t5/t5-3b batch=16: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - google-t5/t5-3b batch=32: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - google-t5/t5-3b batch=1: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - google-t5/t5-3b batch=8: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - google-t5/t5-3b batch=16: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - google-t5/t5-3b batch=32: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - google-t5/t5-3b batch=64: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - google-t5/t5-3b batch=1: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - google-t5/t5-3b batch=8: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - google-t5/t5-3b batch=16: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - google-t5/t5-3b batch=32: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - google-t5/t5-3b batch=1: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - google-t5/t5-3b batch=8: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - google-t5/t5-3b batch=16: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - google-t5/t5-3b batch=32: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - google-t5/t5-3b batch=1: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - google-t5/t5-3b batch=8: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - google-t5/t5-3b batch=16: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - google-t5/t5-3b batch=32: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - google-t5/t5-3b batch=1: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - google-t5/t5-3b batch=8: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - google-t5/t5-3b batch=16: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - google-t5/t5-3b batch=32: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - google-t5/t5-3b batch=1: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - google-t5/t5-3b batch=8: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - google-t5/t5-3b batch=16: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - google-t5/t5-base batch=1: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - google-t5/t5-base batch=8: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - google-t5/t5-base batch=16: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - google-t5/t5-base batch=32: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - google-t5/t5-base batch=64: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - google-t5/t5-base batch=128: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - google-t5/t5-base batch=1: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - google-t5/t5-base batch=8: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - google-t5/t5-base batch=16: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - google-t5/t5-base batch=32: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - google-t5/t5-base batch=64: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - google-t5/t5-base batch=128: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - google-t5/t5-base batch=1: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - google-t5/t5-base batch=8: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - google-t5/t5-base batch=16: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - google-t5/t5-base batch=32: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - google-t5/t5-base batch=64: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - google-t5/t5-base batch=128: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - google-t5/t5-base batch=1: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - google-t5/t5-base batch=8: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - google-t5/t5-base batch=16: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - google-t5/t5-base batch=32: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - google-t5/t5-base batch=64: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - google-t5/t5-base batch=128: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - google-t5/t5-base batch=1: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - google-t5/t5-base batch=8: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - google-t5/t5-base batch=16: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - google-t5/t5-base batch=32: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - google-t5/t5-base batch=64: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - google-t5/t5-base batch=128: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - google-t5/t5-base batch=1: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - google-t5/t5-base batch=8: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - google-t5/t5-base batch=16: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - google-t5/t5-base batch=32: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - google-t5/t5-base batch=64: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - google-t5/t5-base batch=128: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - google-t5/t5-base batch=1: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - google-t5/t5-base batch=8: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - google-t5/t5-base batch=16: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - google-t5/t5-base batch=32: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - google-t5/t5-base batch=64: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - google-t5/t5-base batch=128: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - google-t5/t5-base batch=1: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - google-t5/t5-base batch=8: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - google-t5/t5-base batch=16: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - google-t5/t5-base batch=32: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - google-t5/t5-base batch=64: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - google-t5/t5-base batch=128: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - google-t5/t5-base batch=1: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - google-t5/t5-base batch=8: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - google-t5/t5-base batch=16: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - google-t5/t5-base batch=32: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - google-t5/t5-base batch=64: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - google-t5/t5-base batch=128: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - google-t5/t5-small batch=1: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - google-t5/t5-small batch=8: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - google-t5/t5-small batch=16: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - google-t5/t5-small batch=32: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - google-t5/t5-small batch=64: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - google-t5/t5-small batch=128: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - google-t5/t5-small batch=1: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - google-t5/t5-small batch=8: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - google-t5/t5-small batch=16: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - google-t5/t5-small batch=32: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - google-t5/t5-small batch=64: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - google-t5/t5-small batch=128: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - google-t5/t5-small batch=1: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - google-t5/t5-small batch=8: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - google-t5/t5-small batch=16: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - google-t5/t5-small batch=32: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - google-t5/t5-small batch=64: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - google-t5/t5-small batch=128: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - google-t5/t5-small batch=1: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - google-t5/t5-small batch=8: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - google-t5/t5-small batch=16: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - google-t5/t5-small batch=32: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - google-t5/t5-small batch=64: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - google-t5/t5-small batch=128: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - google-t5/t5-small batch=1: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - google-t5/t5-small batch=8: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - google-t5/t5-small batch=16: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - google-t5/t5-small batch=32: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - google-t5/t5-small batch=64: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - google-t5/t5-small batch=128: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - google-t5/t5-small batch=1: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - google-t5/t5-small batch=8: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - google-t5/t5-small batch=16: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - google-t5/t5-small batch=32: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - google-t5/t5-small batch=64: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - google-t5/t5-small batch=128: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - google-t5/t5-small batch=1: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - google-t5/t5-small batch=8: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - google-t5/t5-small batch=16: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - google-t5/t5-small batch=32: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - google-t5/t5-small batch=64: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - google-t5/t5-small batch=128: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - google-t5/t5-small batch=1: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - google-t5/t5-small batch=8: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - google-t5/t5-small batch=16: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - google-t5/t5-small batch=32: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - google-t5/t5-small batch=64: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - google-t5/t5-small batch=128: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - google-t5/t5-small batch=1: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - google-t5/t5-small batch=8: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - google-t5/t5-small batch=16: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - google-t5/t5-small batch=32: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - google-t5/t5-small batch=64: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - google-t5/t5-small batch=128: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - microsoft/resnet-18 batch=1: resolution differs from the validated value 224
  - microsoft/resnet-18 batch=8: resolution differs from the validated value 224
  - microsoft/resnet-18 batch=16: resolution differs from the validated value 224
  - microsoft/resnet-18 batch=32: resolution differs from the validated value 224
  - microsoft/resnet-18 batch=64: resolution differs from the validated value 224
  - microsoft/resnet-18 batch=128: resolution differs from the validated value 224
  - microsoft/resnet-18 batch=1: resolution differs from the validated value 224
  - microsoft/resnet-18 batch=8: resolution differs from the validated value 224
  - microsoft/resnet-18 batch=16: resolution differs from the validated value 224
  - microsoft/resnet-18 batch=32: resolution differs from the validated value 224
  - microsoft/resnet-18 batch=64: resolution differs from the validated value 224
  - microsoft/resnet-18 batch=128: resolution differs from the validated value 224
  - microsoft/resnet-18 batch=1: resolution differs from the validated value 224
  - microsoft/resnet-18 batch=8: resolution differs from the validated value 224
  - microsoft/resnet-18 batch=16: resolution differs from the validated value 224
  - microsoft/resnet-18 batch=32: resolution differs from the validated value 224
  - microsoft/resnet-18 batch=64: resolution differs from the validated value 224
  - microsoft/resnet-18 batch=128: resolution differs from the validated value 224
  - microsoft/resnet-50 batch=1: resolution differs from the validated value 224
  - microsoft/resnet-50 batch=8: resolution differs from the validated value 224
  - microsoft/resnet-50 batch=16: resolution differs from the validated value 224
  - microsoft/resnet-50 batch=32: resolution differs from the validated value 224
  - microsoft/resnet-50 batch=64: resolution differs from the validated value 224
  - microsoft/resnet-50 batch=128: resolution differs from the validated value 224
  - microsoft/resnet-50 batch=1: resolution differs from the validated value 224
  - microsoft/resnet-50 batch=8: resolution differs from the validated value 224
  - microsoft/resnet-50 batch=16: resolution differs from the validated value 224
  - microsoft/resnet-50 batch=32: resolution differs from the validated value 224
  - microsoft/resnet-50 batch=64: resolution differs from the validated value 224
  - microsoft/resnet-50 batch=128: resolution differs from the validated value 224
  - microsoft/resnet-50 batch=1: resolution differs from the validated value 224
  - microsoft/resnet-50 batch=8: resolution differs from the validated value 224
  - microsoft/resnet-50 batch=16: resolution differs from the validated value 224
  - microsoft/resnet-50 batch=32: resolution differs from the validated value 224
  - microsoft/resnet-50 batch=64: resolution differs from the validated value 224
  - microsoft/resnet-50 batch=128: resolution differs from the validated value 224
  - openai-community/gpt2 batch=1: Generate prediction succeeded, but this architecture has not been validated against measured runtime.
  - openai-community/gpt2 batch=1: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - openai-community/gpt2 batch=8: Generate prediction succeeded, but this architecture has not been validated against measured runtime.
  - openai-community/gpt2 batch=8: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - openai-community/gpt2 batch=16: Generate prediction succeeded, but this architecture has not been validated against measured runtime.
  - openai-community/gpt2 batch=16: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - openai-community/gpt2 batch=32: Generate prediction succeeded, but this architecture has not been validated against measured runtime.
  - openai-community/gpt2 batch=32: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - openai-community/gpt2 batch=64: Generate prediction succeeded, but this architecture has not been validated against measured runtime.
  - openai-community/gpt2 batch=64: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - openai-community/gpt2 batch=128: Generate prediction succeeded, but this architecture has not been validated against measured runtime.
  - openai-community/gpt2 batch=128: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - openai-community/gpt2 batch=1: Generate prediction succeeded, but this architecture has not been validated against measured runtime.
  - openai-community/gpt2 batch=1: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - openai-community/gpt2 batch=8: Generate prediction succeeded, but this architecture has not been validated against measured runtime.
  - openai-community/gpt2 batch=8: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - openai-community/gpt2 batch=16: Generate prediction succeeded, but this architecture has not been validated against measured runtime.
  - openai-community/gpt2 batch=16: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - openai-community/gpt2 batch=32: Generate prediction succeeded, but this architecture has not been validated against measured runtime.
  - openai-community/gpt2 batch=32: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - openai-community/gpt2 batch=64: Generate prediction succeeded, but this architecture has not been validated against measured runtime.
  - openai-community/gpt2 batch=64: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - openai-community/gpt2 batch=128: Generate prediction succeeded, but this architecture has not been validated against measured runtime.
  - openai-community/gpt2 batch=128: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - openai-community/gpt2 batch=1: Generate graph extraction failed; only Prefill latency is predicted (Decode and max_new_tokens are not reflected).
  - openai-community/gpt2 batch=1: decoder_llm predicts prompt processing plus an LM head over only the final hidden-state position; autoregressive decode repetition is not included
  - openai-community/gpt2 batch=8: Generate graph extraction failed; only Prefill latency is predicted (Decode and max_new_tokens are not reflected).
  - openai-community/gpt2 batch=8: decoder_llm predicts prompt processing plus an LM head over only the final hidden-state position; autoregressive decode repetition is not included
  - openai-community/gpt2 batch=16: Generate graph extraction failed; only Prefill latency is predicted (Decode and max_new_tokens are not reflected).
  - openai-community/gpt2 batch=16: decoder_llm predicts prompt processing plus an LM head over only the final hidden-state position; autoregressive decode repetition is not included
  - openai-community/gpt2 batch=32: Generate graph extraction failed; only Prefill latency is predicted (Decode and max_new_tokens are not reflected).
  - openai-community/gpt2 batch=32: decoder_llm predicts prompt processing plus an LM head over only the final hidden-state position; autoregressive decode repetition is not included
  - openai-community/gpt2 batch=64: Generate graph extraction failed; only Prefill latency is predicted (Decode and max_new_tokens are not reflected).
  - openai-community/gpt2 batch=64: decoder_llm predicts prompt processing plus an LM head over only the final hidden-state position; autoregressive decode repetition is not included
  - openai-community/gpt2 batch=128: Generate graph extraction failed; only Prefill latency is predicted (Decode and max_new_tokens are not reflected).
  - openai-community/gpt2 batch=128: decoder_llm predicts prompt processing plus an LM head over only the final hidden-state position; autoregressive decode repetition is not included
  - openai-community/gpt2 batch=1: Generate prediction succeeded, but this architecture has not been validated against measured runtime.
  - openai-community/gpt2 batch=1: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - openai-community/gpt2 batch=8: Generate prediction succeeded, but this architecture has not been validated against measured runtime.
  - openai-community/gpt2 batch=8: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - openai-community/gpt2 batch=16: Generate prediction succeeded, but this architecture has not been validated against measured runtime.
  - openai-community/gpt2 batch=16: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - openai-community/gpt2 batch=32: Generate prediction succeeded, but this architecture has not been validated against measured runtime.
  - openai-community/gpt2 batch=32: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - openai-community/gpt2 batch=64: Generate prediction succeeded, but this architecture has not been validated against measured runtime.
  - openai-community/gpt2 batch=64: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - openai-community/gpt2 batch=128: Generate prediction succeeded, but this architecture has not been validated against measured runtime.
  - openai-community/gpt2 batch=128: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - openai-community/gpt2 batch=1: Generate prediction succeeded, but this architecture has not been validated against measured runtime.
  - openai-community/gpt2 batch=1: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - openai-community/gpt2 batch=8: Generate prediction succeeded, but this architecture has not been validated against measured runtime.
  - openai-community/gpt2 batch=8: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - openai-community/gpt2 batch=16: Generate prediction succeeded, but this architecture has not been validated against measured runtime.
  - openai-community/gpt2 batch=16: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - openai-community/gpt2 batch=32: Generate prediction succeeded, but this architecture has not been validated against measured runtime.
  - openai-community/gpt2 batch=32: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - openai-community/gpt2 batch=64: Generate prediction succeeded, but this architecture has not been validated against measured runtime.
  - openai-community/gpt2 batch=64: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - openai-community/gpt2 batch=128: Generate prediction succeeded, but this architecture has not been validated against measured runtime.
  - openai-community/gpt2 batch=128: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - openai-community/gpt2 batch=1: Generate graph extraction failed; only Prefill latency is predicted (Decode and max_new_tokens are not reflected).
  - openai-community/gpt2 batch=1: decoder_llm predicts prompt processing plus an LM head over only the final hidden-state position; autoregressive decode repetition is not included
  - openai-community/gpt2 batch=8: Generate graph extraction failed; only Prefill latency is predicted (Decode and max_new_tokens are not reflected).
  - openai-community/gpt2 batch=8: decoder_llm predicts prompt processing plus an LM head over only the final hidden-state position; autoregressive decode repetition is not included
  - openai-community/gpt2 batch=16: Generate graph extraction failed; only Prefill latency is predicted (Decode and max_new_tokens are not reflected).
  - openai-community/gpt2 batch=16: decoder_llm predicts prompt processing plus an LM head over only the final hidden-state position; autoregressive decode repetition is not included
  - openai-community/gpt2 batch=32: Generate graph extraction failed; only Prefill latency is predicted (Decode and max_new_tokens are not reflected).
  - openai-community/gpt2 batch=32: decoder_llm predicts prompt processing plus an LM head over only the final hidden-state position; autoregressive decode repetition is not included
  - openai-community/gpt2 batch=64: Generate graph extraction failed; only Prefill latency is predicted (Decode and max_new_tokens are not reflected).
  - openai-community/gpt2 batch=64: decoder_llm predicts prompt processing plus an LM head over only the final hidden-state position; autoregressive decode repetition is not included
  - openai-community/gpt2 batch=128: Generate graph extraction failed; only Prefill latency is predicted (Decode and max_new_tokens are not reflected).
  - openai-community/gpt2 batch=128: decoder_llm predicts prompt processing plus an LM head over only the final hidden-state position; autoregressive decode repetition is not included
  - openai-community/gpt2 batch=1: Generate graph extraction failed; only Prefill latency is predicted (Decode and max_new_tokens are not reflected).
  - openai-community/gpt2 batch=1: decoder_llm predicts prompt processing plus an LM head over only the final hidden-state position; autoregressive decode repetition is not included
  - openai-community/gpt2 batch=8: Generate graph extraction failed; only Prefill latency is predicted (Decode and max_new_tokens are not reflected).
  - openai-community/gpt2 batch=8: decoder_llm predicts prompt processing plus an LM head over only the final hidden-state position; autoregressive decode repetition is not included
  - openai-community/gpt2 batch=16: Generate graph extraction failed; only Prefill latency is predicted (Decode and max_new_tokens are not reflected).
  - openai-community/gpt2 batch=16: decoder_llm predicts prompt processing plus an LM head over only the final hidden-state position; autoregressive decode repetition is not included
  - openai-community/gpt2 batch=32: Generate graph extraction failed; only Prefill latency is predicted (Decode and max_new_tokens are not reflected).
  - openai-community/gpt2 batch=32: decoder_llm predicts prompt processing plus an LM head over only the final hidden-state position; autoregressive decode repetition is not included
  - openai-community/gpt2 batch=64: Generate graph extraction failed; only Prefill latency is predicted (Decode and max_new_tokens are not reflected).
  - openai-community/gpt2 batch=64: decoder_llm predicts prompt processing plus an LM head over only the final hidden-state position; autoregressive decode repetition is not included
  - openai-community/gpt2 batch=128: Generate graph extraction failed; only Prefill latency is predicted (Decode and max_new_tokens are not reflected).
  - openai-community/gpt2 batch=128: decoder_llm predicts prompt processing plus an LM head over only the final hidden-state position; autoregressive decode repetition is not included
  - openai-community/gpt2 batch=1: Generate graph extraction failed; only Prefill latency is predicted (Decode and max_new_tokens are not reflected).
  - openai-community/gpt2 batch=1: decoder_llm predicts prompt processing plus an LM head over only the final hidden-state position; autoregressive decode repetition is not included
  - openai-community/gpt2 batch=8: Generate graph extraction failed; only Prefill latency is predicted (Decode and max_new_tokens are not reflected).
  - openai-community/gpt2 batch=8: decoder_llm predicts prompt processing plus an LM head over only the final hidden-state position; autoregressive decode repetition is not included
  - openai-community/gpt2 batch=16: Generate graph extraction failed; only Prefill latency is predicted (Decode and max_new_tokens are not reflected).
  - openai-community/gpt2 batch=16: decoder_llm predicts prompt processing plus an LM head over only the final hidden-state position; autoregressive decode repetition is not included
  - openai-community/gpt2 batch=32: Generate graph extraction failed; only Prefill latency is predicted (Decode and max_new_tokens are not reflected).
  - openai-community/gpt2 batch=32: decoder_llm predicts prompt processing plus an LM head over only the final hidden-state position; autoregressive decode repetition is not included
  - openai-community/gpt2 batch=64: Generate graph extraction failed; only Prefill latency is predicted (Decode and max_new_tokens are not reflected).
  - openai-community/gpt2 batch=64: decoder_llm predicts prompt processing plus an LM head over only the final hidden-state position; autoregressive decode repetition is not included
  - openai-community/gpt2 batch=128: Generate graph extraction failed; only Prefill latency is predicted (Decode and max_new_tokens are not reflected).
  - openai-community/gpt2 batch=128: decoder_llm predicts prompt processing plus an LM head over only the final hidden-state position; autoregressive decode repetition is not included
  - openai-community/gpt2 batch=1: Generate graph extraction failed; only Prefill latency is predicted (Decode and max_new_tokens are not reflected).
  - openai-community/gpt2 batch=1: decoder_llm predicts prompt processing plus an LM head over only the final hidden-state position; autoregressive decode repetition is not included
  - openai-community/gpt2 batch=8: Generate graph extraction failed; only Prefill latency is predicted (Decode and max_new_tokens are not reflected).
  - openai-community/gpt2 batch=8: decoder_llm predicts prompt processing plus an LM head over only the final hidden-state position; autoregressive decode repetition is not included
  - openai-community/gpt2 batch=16: Generate graph extraction failed; only Prefill latency is predicted (Decode and max_new_tokens are not reflected).
  - openai-community/gpt2 batch=16: decoder_llm predicts prompt processing plus an LM head over only the final hidden-state position; autoregressive decode repetition is not included
  - openai-community/gpt2 batch=32: Generate graph extraction failed; only Prefill latency is predicted (Decode and max_new_tokens are not reflected).
  - openai-community/gpt2 batch=32: decoder_llm predicts prompt processing plus an LM head over only the final hidden-state position; autoregressive decode repetition is not included
  - openai-community/gpt2 batch=64: Generate graph extraction failed; only Prefill latency is predicted (Decode and max_new_tokens are not reflected).
  - openai-community/gpt2 batch=64: decoder_llm predicts prompt processing plus an LM head over only the final hidden-state position; autoregressive decode repetition is not included
  - openai-community/gpt2 batch=128: Generate graph extraction failed; only Prefill latency is predicted (Decode and max_new_tokens are not reflected).
  - openai-community/gpt2 batch=128: decoder_llm predicts prompt processing plus an LM head over only the final hidden-state position; autoregressive decode repetition is not included
  - openai-community/gpt2-medium batch=1: Generate prediction succeeded, but this architecture has not been validated against measured runtime.
  - openai-community/gpt2-medium batch=1: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - openai-community/gpt2-medium batch=8: Generate prediction succeeded, but this architecture has not been validated against measured runtime.
  - openai-community/gpt2-medium batch=8: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - openai-community/gpt2-medium batch=16: Generate prediction succeeded, but this architecture has not been validated against measured runtime.
  - openai-community/gpt2-medium batch=16: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - openai-community/gpt2-medium batch=32: Generate prediction succeeded, but this architecture has not been validated against measured runtime.
  - openai-community/gpt2-medium batch=32: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - openai-community/gpt2-medium batch=64: Generate prediction succeeded, but this architecture has not been validated against measured runtime.
  - openai-community/gpt2-medium batch=64: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - openai-community/gpt2-medium batch=128: Generate prediction succeeded, but this architecture has not been validated against measured runtime.
  - openai-community/gpt2-medium batch=128: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - openai-community/gpt2-medium batch=1: Generate prediction succeeded, but this architecture has not been validated against measured runtime.
  - openai-community/gpt2-medium batch=1: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - openai-community/gpt2-medium batch=8: Generate prediction succeeded, but this architecture has not been validated against measured runtime.
  - openai-community/gpt2-medium batch=8: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - openai-community/gpt2-medium batch=16: Generate prediction succeeded, but this architecture has not been validated against measured runtime.
  - openai-community/gpt2-medium batch=16: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - openai-community/gpt2-medium batch=32: Generate prediction succeeded, but this architecture has not been validated against measured runtime.
  - openai-community/gpt2-medium batch=32: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - openai-community/gpt2-medium batch=64: Generate prediction succeeded, but this architecture has not been validated against measured runtime.
  - openai-community/gpt2-medium batch=64: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - openai-community/gpt2-medium batch=128: Generate prediction succeeded, but this architecture has not been validated against measured runtime.
  - openai-community/gpt2-medium batch=128: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - openai-community/gpt2-medium batch=1: Generate graph extraction failed; only Prefill latency is predicted (Decode and max_new_tokens are not reflected).
  - openai-community/gpt2-medium batch=1: decoder_llm predicts prompt processing plus an LM head over only the final hidden-state position; autoregressive decode repetition is not included
  - openai-community/gpt2-medium batch=8: Generate graph extraction failed; only Prefill latency is predicted (Decode and max_new_tokens are not reflected).
  - openai-community/gpt2-medium batch=8: decoder_llm predicts prompt processing plus an LM head over only the final hidden-state position; autoregressive decode repetition is not included
  - openai-community/gpt2-medium batch=16: Generate graph extraction failed; only Prefill latency is predicted (Decode and max_new_tokens are not reflected).
  - openai-community/gpt2-medium batch=16: decoder_llm predicts prompt processing plus an LM head over only the final hidden-state position; autoregressive decode repetition is not included
  - openai-community/gpt2-medium batch=32: Generate graph extraction failed; only Prefill latency is predicted (Decode and max_new_tokens are not reflected).
  - openai-community/gpt2-medium batch=32: decoder_llm predicts prompt processing plus an LM head over only the final hidden-state position; autoregressive decode repetition is not included
  - openai-community/gpt2-medium batch=64: Generate graph extraction failed; only Prefill latency is predicted (Decode and max_new_tokens are not reflected).
  - openai-community/gpt2-medium batch=64: decoder_llm predicts prompt processing plus an LM head over only the final hidden-state position; autoregressive decode repetition is not included
  - openai-community/gpt2-medium batch=1: Generate prediction succeeded, but this architecture has not been validated against measured runtime.
  - openai-community/gpt2-medium batch=1: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - openai-community/gpt2-medium batch=8: Generate prediction succeeded, but this architecture has not been validated against measured runtime.
  - openai-community/gpt2-medium batch=8: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - openai-community/gpt2-medium batch=16: Generate prediction succeeded, but this architecture has not been validated against measured runtime.
  - openai-community/gpt2-medium batch=16: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - openai-community/gpt2-medium batch=32: Generate prediction succeeded, but this architecture has not been validated against measured runtime.
  - openai-community/gpt2-medium batch=32: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - openai-community/gpt2-medium batch=64: Generate prediction succeeded, but this architecture has not been validated against measured runtime.
  - openai-community/gpt2-medium batch=64: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - openai-community/gpt2-medium batch=128: Generate prediction succeeded, but this architecture has not been validated against measured runtime.
  - openai-community/gpt2-medium batch=128: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - openai-community/gpt2-medium batch=1: Generate prediction succeeded, but this architecture has not been validated against measured runtime.
  - openai-community/gpt2-medium batch=1: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - openai-community/gpt2-medium batch=8: Generate prediction succeeded, but this architecture has not been validated against measured runtime.
  - openai-community/gpt2-medium batch=8: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - openai-community/gpt2-medium batch=16: Generate prediction succeeded, but this architecture has not been validated against measured runtime.
  - openai-community/gpt2-medium batch=16: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - openai-community/gpt2-medium batch=32: Generate prediction succeeded, but this architecture has not been validated against measured runtime.
  - openai-community/gpt2-medium batch=32: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - openai-community/gpt2-medium batch=64: Generate prediction succeeded, but this architecture has not been validated against measured runtime.
  - openai-community/gpt2-medium batch=64: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - openai-community/gpt2-medium batch=128: Generate prediction succeeded, but this architecture has not been validated against measured runtime.
  - openai-community/gpt2-medium batch=128: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - openai-community/gpt2-medium batch=1: Generate graph extraction failed; only Prefill latency is predicted (Decode and max_new_tokens are not reflected).
  - openai-community/gpt2-medium batch=1: decoder_llm predicts prompt processing plus an LM head over only the final hidden-state position; autoregressive decode repetition is not included
  - openai-community/gpt2-medium batch=8: Generate graph extraction failed; only Prefill latency is predicted (Decode and max_new_tokens are not reflected).
  - openai-community/gpt2-medium batch=8: decoder_llm predicts prompt processing plus an LM head over only the final hidden-state position; autoregressive decode repetition is not included
  - openai-community/gpt2-medium batch=16: Generate graph extraction failed; only Prefill latency is predicted (Decode and max_new_tokens are not reflected).
  - openai-community/gpt2-medium batch=16: decoder_llm predicts prompt processing plus an LM head over only the final hidden-state position; autoregressive decode repetition is not included
  - openai-community/gpt2-medium batch=32: Generate graph extraction failed; only Prefill latency is predicted (Decode and max_new_tokens are not reflected).
  - openai-community/gpt2-medium batch=32: decoder_llm predicts prompt processing plus an LM head over only the final hidden-state position; autoregressive decode repetition is not included
  - openai-community/gpt2-medium batch=64: Generate graph extraction failed; only Prefill latency is predicted (Decode and max_new_tokens are not reflected).
  - openai-community/gpt2-medium batch=64: decoder_llm predicts prompt processing plus an LM head over only the final hidden-state position; autoregressive decode repetition is not included
  - openai-community/gpt2-medium batch=1: Generate graph extraction failed; only Prefill latency is predicted (Decode and max_new_tokens are not reflected).
  - openai-community/gpt2-medium batch=1: decoder_llm predicts prompt processing plus an LM head over only the final hidden-state position; autoregressive decode repetition is not included
  - openai-community/gpt2-medium batch=8: Generate graph extraction failed; only Prefill latency is predicted (Decode and max_new_tokens are not reflected).
  - openai-community/gpt2-medium batch=8: decoder_llm predicts prompt processing plus an LM head over only the final hidden-state position; autoregressive decode repetition is not included
  - openai-community/gpt2-medium batch=16: Generate graph extraction failed; only Prefill latency is predicted (Decode and max_new_tokens are not reflected).
  - openai-community/gpt2-medium batch=16: decoder_llm predicts prompt processing plus an LM head over only the final hidden-state position; autoregressive decode repetition is not included
  - openai-community/gpt2-medium batch=32: Generate graph extraction failed; only Prefill latency is predicted (Decode and max_new_tokens are not reflected).
  - openai-community/gpt2-medium batch=32: decoder_llm predicts prompt processing plus an LM head over only the final hidden-state position; autoregressive decode repetition is not included
  - openai-community/gpt2-medium batch=64: Generate graph extraction failed; only Prefill latency is predicted (Decode and max_new_tokens are not reflected).
  - openai-community/gpt2-medium batch=64: decoder_llm predicts prompt processing plus an LM head over only the final hidden-state position; autoregressive decode repetition is not included
  - openai-community/gpt2-medium batch=128: Generate graph extraction failed; only Prefill latency is predicted (Decode and max_new_tokens are not reflected).
  - openai-community/gpt2-medium batch=128: decoder_llm predicts prompt processing plus an LM head over only the final hidden-state position; autoregressive decode repetition is not included
  - openai-community/gpt2-medium batch=1: Generate graph extraction failed; only Prefill latency is predicted (Decode and max_new_tokens are not reflected).
  - openai-community/gpt2-medium batch=1: decoder_llm predicts prompt processing plus an LM head over only the final hidden-state position; autoregressive decode repetition is not included
  - openai-community/gpt2-medium batch=8: Generate graph extraction failed; only Prefill latency is predicted (Decode and max_new_tokens are not reflected).
  - openai-community/gpt2-medium batch=8: decoder_llm predicts prompt processing plus an LM head over only the final hidden-state position; autoregressive decode repetition is not included
  - openai-community/gpt2-medium batch=16: Generate graph extraction failed; only Prefill latency is predicted (Decode and max_new_tokens are not reflected).
  - openai-community/gpt2-medium batch=16: decoder_llm predicts prompt processing plus an LM head over only the final hidden-state position; autoregressive decode repetition is not included
  - openai-community/gpt2-medium batch=32: Generate graph extraction failed; only Prefill latency is predicted (Decode and max_new_tokens are not reflected).
  - openai-community/gpt2-medium batch=32: decoder_llm predicts prompt processing plus an LM head over only the final hidden-state position; autoregressive decode repetition is not included
  - openai-community/gpt2-medium batch=64: Generate graph extraction failed; only Prefill latency is predicted (Decode and max_new_tokens are not reflected).
  - openai-community/gpt2-medium batch=64: decoder_llm predicts prompt processing plus an LM head over only the final hidden-state position; autoregressive decode repetition is not included
  - openai-community/gpt2-medium batch=128: Generate graph extraction failed; only Prefill latency is predicted (Decode and max_new_tokens are not reflected).
  - openai-community/gpt2-medium batch=128: decoder_llm predicts prompt processing plus an LM head over only the final hidden-state position; autoregressive decode repetition is not included
  - openai-community/gpt2-medium batch=1: Generate graph extraction failed; only Prefill latency is predicted (Decode and max_new_tokens are not reflected).
  - openai-community/gpt2-medium batch=1: decoder_llm predicts prompt processing plus an LM head over only the final hidden-state position; autoregressive decode repetition is not included
  - openai-community/gpt2-medium batch=8: Generate graph extraction failed; only Prefill latency is predicted (Decode and max_new_tokens are not reflected).
  - openai-community/gpt2-medium batch=8: decoder_llm predicts prompt processing plus an LM head over only the final hidden-state position; autoregressive decode repetition is not included
  - openai-community/gpt2-medium batch=16: Generate graph extraction failed; only Prefill latency is predicted (Decode and max_new_tokens are not reflected).
  - openai-community/gpt2-medium batch=16: decoder_llm predicts prompt processing plus an LM head over only the final hidden-state position; autoregressive decode repetition is not included
  - openai-community/gpt2-medium batch=32: Generate graph extraction failed; only Prefill latency is predicted (Decode and max_new_tokens are not reflected).
  - openai-community/gpt2-medium batch=32: decoder_llm predicts prompt processing plus an LM head over only the final hidden-state position; autoregressive decode repetition is not included
  - openai-community/gpt2-medium batch=64: Generate graph extraction failed; only Prefill latency is predicted (Decode and max_new_tokens are not reflected).
  - openai-community/gpt2-medium batch=64: decoder_llm predicts prompt processing plus an LM head over only the final hidden-state position; autoregressive decode repetition is not included
  - openai-community/gpt2-xl batch=1: Generate prediction succeeded, but this architecture has not been validated against measured runtime.
  - openai-community/gpt2-xl batch=1: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - openai-community/gpt2-xl batch=8: Generate prediction succeeded, but this architecture has not been validated against measured runtime.
  - openai-community/gpt2-xl batch=8: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - openai-community/gpt2-xl batch=16: Generate prediction succeeded, but this architecture has not been validated against measured runtime.
  - openai-community/gpt2-xl batch=16: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - openai-community/gpt2-xl batch=32: Generate prediction succeeded, but this architecture has not been validated against measured runtime.
  - openai-community/gpt2-xl batch=32: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - openai-community/gpt2-xl batch=64: Generate prediction succeeded, but this architecture has not been validated against measured runtime.
  - openai-community/gpt2-xl batch=64: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - openai-community/gpt2-xl batch=1: Generate prediction succeeded, but this architecture has not been validated against measured runtime.
  - openai-community/gpt2-xl batch=1: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - openai-community/gpt2-xl batch=8: Generate prediction succeeded, but this architecture has not been validated against measured runtime.
  - openai-community/gpt2-xl batch=8: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - openai-community/gpt2-xl batch=16: Generate prediction succeeded, but this architecture has not been validated against measured runtime.
  - openai-community/gpt2-xl batch=16: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - openai-community/gpt2-xl batch=32: Generate prediction succeeded, but this architecture has not been validated against measured runtime.
  - openai-community/gpt2-xl batch=32: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - openai-community/gpt2-xl batch=64: Generate prediction succeeded, but this architecture has not been validated against measured runtime.
  - openai-community/gpt2-xl batch=64: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - openai-community/gpt2-xl batch=1: Generate graph extraction failed; only Prefill latency is predicted (Decode and max_new_tokens are not reflected).
  - openai-community/gpt2-xl batch=1: decoder_llm predicts prompt processing plus an LM head over only the final hidden-state position; autoregressive decode repetition is not included
  - openai-community/gpt2-xl batch=8: Generate graph extraction failed; only Prefill latency is predicted (Decode and max_new_tokens are not reflected).
  - openai-community/gpt2-xl batch=8: decoder_llm predicts prompt processing plus an LM head over only the final hidden-state position; autoregressive decode repetition is not included
  - openai-community/gpt2-xl batch=16: Generate graph extraction failed; only Prefill latency is predicted (Decode and max_new_tokens are not reflected).
  - openai-community/gpt2-xl batch=16: decoder_llm predicts prompt processing plus an LM head over only the final hidden-state position; autoregressive decode repetition is not included
  - openai-community/gpt2-xl batch=32: Generate graph extraction failed; only Prefill latency is predicted (Decode and max_new_tokens are not reflected).
  - openai-community/gpt2-xl batch=32: decoder_llm predicts prompt processing plus an LM head over only the final hidden-state position; autoregressive decode repetition is not included
  - openai-community/gpt2-xl batch=1: Generate prediction succeeded, but this architecture has not been validated against measured runtime.
  - openai-community/gpt2-xl batch=1: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - openai-community/gpt2-xl batch=8: Generate prediction succeeded, but this architecture has not been validated against measured runtime.
  - openai-community/gpt2-xl batch=8: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - openai-community/gpt2-xl batch=16: Generate prediction succeeded, but this architecture has not been validated against measured runtime.
  - openai-community/gpt2-xl batch=16: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - openai-community/gpt2-xl batch=32: Generate prediction succeeded, but this architecture has not been validated against measured runtime.
  - openai-community/gpt2-xl batch=32: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - openai-community/gpt2-xl batch=64: Generate prediction succeeded, but this architecture has not been validated against measured runtime.
  - openai-community/gpt2-xl batch=64: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - openai-community/gpt2-xl batch=1: Generate prediction succeeded, but this architecture has not been validated against measured runtime.
  - openai-community/gpt2-xl batch=1: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - openai-community/gpt2-xl batch=8: Generate prediction succeeded, but this architecture has not been validated against measured runtime.
  - openai-community/gpt2-xl batch=8: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - openai-community/gpt2-xl batch=16: Generate prediction succeeded, but this architecture has not been validated against measured runtime.
  - openai-community/gpt2-xl batch=16: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - openai-community/gpt2-xl batch=32: Generate prediction succeeded, but this architecture has not been validated against measured runtime.
  - openai-community/gpt2-xl batch=32: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - openai-community/gpt2-xl batch=1: Generate graph extraction failed; only Prefill latency is predicted (Decode and max_new_tokens are not reflected).
  - openai-community/gpt2-xl batch=1: decoder_llm predicts prompt processing plus an LM head over only the final hidden-state position; autoregressive decode repetition is not included
  - openai-community/gpt2-xl batch=8: Generate graph extraction failed; only Prefill latency is predicted (Decode and max_new_tokens are not reflected).
  - openai-community/gpt2-xl batch=8: decoder_llm predicts prompt processing plus an LM head over only the final hidden-state position; autoregressive decode repetition is not included
  - openai-community/gpt2-xl batch=16: Generate graph extraction failed; only Prefill latency is predicted (Decode and max_new_tokens are not reflected).
  - openai-community/gpt2-xl batch=16: decoder_llm predicts prompt processing plus an LM head over only the final hidden-state position; autoregressive decode repetition is not included
  - openai-community/gpt2-xl batch=32: Generate graph extraction failed; only Prefill latency is predicted (Decode and max_new_tokens are not reflected).
  - openai-community/gpt2-xl batch=32: decoder_llm predicts prompt processing plus an LM head over only the final hidden-state position; autoregressive decode repetition is not included
  - openai-community/gpt2-xl batch=1: Generate graph extraction failed; only Prefill latency is predicted (Decode and max_new_tokens are not reflected).
  - openai-community/gpt2-xl batch=1: decoder_llm predicts prompt processing plus an LM head over only the final hidden-state position; autoregressive decode repetition is not included
  - openai-community/gpt2-xl batch=8: Generate graph extraction failed; only Prefill latency is predicted (Decode and max_new_tokens are not reflected).
  - openai-community/gpt2-xl batch=8: decoder_llm predicts prompt processing plus an LM head over only the final hidden-state position; autoregressive decode repetition is not included
  - openai-community/gpt2-xl batch=16: Generate graph extraction failed; only Prefill latency is predicted (Decode and max_new_tokens are not reflected).
  - openai-community/gpt2-xl batch=16: decoder_llm predicts prompt processing plus an LM head over only the final hidden-state position; autoregressive decode repetition is not included
  - openai-community/gpt2-xl batch=32: Generate graph extraction failed; only Prefill latency is predicted (Decode and max_new_tokens are not reflected).
  - openai-community/gpt2-xl batch=32: decoder_llm predicts prompt processing plus an LM head over only the final hidden-state position; autoregressive decode repetition is not included
  - openai-community/gpt2-xl batch=1: Generate graph extraction failed; only Prefill latency is predicted (Decode and max_new_tokens are not reflected).
  - openai-community/gpt2-xl batch=1: decoder_llm predicts prompt processing plus an LM head over only the final hidden-state position; autoregressive decode repetition is not included
  - openai-community/gpt2-xl batch=8: Generate graph extraction failed; only Prefill latency is predicted (Decode and max_new_tokens are not reflected).
  - openai-community/gpt2-xl batch=8: decoder_llm predicts prompt processing plus an LM head over only the final hidden-state position; autoregressive decode repetition is not included
  - openai-community/gpt2-xl batch=16: Generate graph extraction failed; only Prefill latency is predicted (Decode and max_new_tokens are not reflected).
  - openai-community/gpt2-xl batch=16: decoder_llm predicts prompt processing plus an LM head over only the final hidden-state position; autoregressive decode repetition is not included
  - openai-community/gpt2-xl batch=32: Generate graph extraction failed; only Prefill latency is predicted (Decode and max_new_tokens are not reflected).
  - openai-community/gpt2-xl batch=32: decoder_llm predicts prompt processing plus an LM head over only the final hidden-state position; autoregressive decode repetition is not included
  - openai-community/gpt2-xl batch=1: Generate graph extraction failed; only Prefill latency is predicted (Decode and max_new_tokens are not reflected).
  - openai-community/gpt2-xl batch=1: decoder_llm predicts prompt processing plus an LM head over only the final hidden-state position; autoregressive decode repetition is not included
  - openai-community/gpt2-xl batch=8: Generate graph extraction failed; only Prefill latency is predicted (Decode and max_new_tokens are not reflected).
  - openai-community/gpt2-xl batch=8: decoder_llm predicts prompt processing plus an LM head over only the final hidden-state position; autoregressive decode repetition is not included
  - openai-community/gpt2-xl batch=16: Generate graph extraction failed; only Prefill latency is predicted (Decode and max_new_tokens are not reflected).
  - openai-community/gpt2-xl batch=16: decoder_llm predicts prompt processing plus an LM head over only the final hidden-state position; autoregressive decode repetition is not included
- 실측 warnings 원문:
  - Qwen/Qwen2-1.5B batch=1: burn_in_shared_with_previous_run
  - Qwen/Qwen2-1.5B batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - Qwen/Qwen2-1.5B batch=8: burn_in_shared_with_previous_run
  - Qwen/Qwen2-1.5B batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - Qwen/Qwen2-1.5B batch=16: burn_in_shared_with_previous_run
  - Qwen/Qwen2-1.5B batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - Qwen/Qwen2-1.5B batch=32: burn_in_shared_with_previous_run
  - Qwen/Qwen2-1.5B batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - Qwen/Qwen2-1.5B batch=64: burn_in_shared_with_previous_run
  - Qwen/Qwen2-1.5B batch=64: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - Qwen/Qwen2-1.5B batch=128: burn_in_shared_with_previous_run
  - Qwen/Qwen2-1.5B batch=128: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - Qwen/Qwen2-1.5B batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - Qwen/Qwen2-1.5B batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - Qwen/Qwen2-1.5B batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - Qwen/Qwen2-1.5B batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - Qwen/Qwen2-1.5B batch=64: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - Qwen/Qwen2-1.5B batch=128: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - Qwen/Qwen2-1.5B batch=1: burn_in_shared_with_previous_run
  - Qwen/Qwen2-1.5B batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - Qwen/Qwen2-1.5B batch=8: burn_in_shared_with_previous_run
  - Qwen/Qwen2-1.5B batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - Qwen/Qwen2-1.5B batch=16: burn_in_shared_with_previous_run
  - Qwen/Qwen2-1.5B batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - Qwen/Qwen2-1.5B batch=32: burn_in_shared_with_previous_run
  - Qwen/Qwen2-1.5B batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - Qwen/Qwen2-1.5B batch=64: burn_in_shared_with_previous_run
  - Qwen/Qwen2-1.5B batch=64: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - Qwen/Qwen2-1.5B batch=128: burn_in_shared_with_previous_run
  - Qwen/Qwen2-1.5B batch=128: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - Qwen/Qwen2-1.5B batch=1: burn_in_shared_with_previous_run
  - Qwen/Qwen2-1.5B batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - Qwen/Qwen2-1.5B batch=8: burn_in_shared_with_previous_run
  - Qwen/Qwen2-1.5B batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - Qwen/Qwen2-1.5B batch=16: burn_in_shared_with_previous_run
  - Qwen/Qwen2-1.5B batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - Qwen/Qwen2-1.5B batch=32: burn_in_shared_with_previous_run
  - Qwen/Qwen2-1.5B batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - Qwen/Qwen2-1.5B batch=64: burn_in_shared_with_previous_run
  - Qwen/Qwen2-1.5B batch=64: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - Qwen/Qwen2-1.5B batch=128: burn_in_shared_with_previous_run
  - Qwen/Qwen2-1.5B batch=128: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - Qwen/Qwen2-1.5B batch=1: burn_in_shared_with_previous_run
  - Qwen/Qwen2-1.5B batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - Qwen/Qwen2-1.5B batch=8: burn_in_shared_with_previous_run
  - Qwen/Qwen2-1.5B batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - Qwen/Qwen2-1.5B batch=16: burn_in_shared_with_previous_run
  - Qwen/Qwen2-1.5B batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - Qwen/Qwen2-1.5B batch=32: burn_in_shared_with_previous_run
  - Qwen/Qwen2-1.5B batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - Qwen/Qwen2-1.5B batch=64: burn_in_shared_with_previous_run
  - Qwen/Qwen2-1.5B batch=64: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - Qwen/Qwen2-1.5B batch=128: burn_in_shared_with_previous_run
  - Qwen/Qwen2-1.5B batch=128: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - Qwen/Qwen2-1.5B batch=1: burn_in_shared_with_previous_run
  - Qwen/Qwen2-1.5B batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - Qwen/Qwen2-1.5B batch=8: burn_in_shared_with_previous_run
  - Qwen/Qwen2-1.5B batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - Qwen/Qwen2-1.5B batch=16: burn_in_shared_with_previous_run
  - Qwen/Qwen2-1.5B batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - Qwen/Qwen2-1.5B batch=32: burn_in_shared_with_previous_run
  - Qwen/Qwen2-1.5B batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - Qwen/Qwen2-1.5B batch=64: burn_in_shared_with_previous_run
  - Qwen/Qwen2-1.5B batch=64: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - Qwen/Qwen2-1.5B batch=128: burn_in_shared_with_previous_run
  - Qwen/Qwen2-1.5B batch=128: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - Qwen/Qwen2-1.5B batch=1: burn_in_shared_with_previous_run
  - Qwen/Qwen2-1.5B batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - Qwen/Qwen2-1.5B batch=8: burn_in_shared_with_previous_run
  - Qwen/Qwen2-1.5B batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - Qwen/Qwen2-1.5B batch=16: burn_in_shared_with_previous_run
  - Qwen/Qwen2-1.5B batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - Qwen/Qwen2-1.5B batch=32: burn_in_shared_with_previous_run
  - Qwen/Qwen2-1.5B batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - Qwen/Qwen2-1.5B batch=64: burn_in_shared_with_previous_run
  - Qwen/Qwen2-1.5B batch=64: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - Qwen/Qwen2-1.5B batch=128: burn_in_shared_with_previous_run
  - Qwen/Qwen2-1.5B batch=128: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - Qwen/Qwen2-1.5B batch=1: burn_in_shared_with_previous_run
  - Qwen/Qwen2-1.5B batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - Qwen/Qwen2-1.5B batch=8: burn_in_shared_with_previous_run
  - Qwen/Qwen2-1.5B batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - Qwen/Qwen2-1.5B batch=16: burn_in_shared_with_previous_run
  - Qwen/Qwen2-1.5B batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - Qwen/Qwen2-1.5B batch=32: burn_in_shared_with_previous_run
  - Qwen/Qwen2-1.5B batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - Qwen/Qwen2-1.5B batch=64: burn_in_shared_with_previous_run
  - Qwen/Qwen2-1.5B batch=64: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - Qwen/Qwen2-1.5B batch=128: burn_in_shared_with_previous_run
  - Qwen/Qwen2-1.5B batch=128: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - Qwen/Qwen2-1.5B batch=1: burn_in_shared_with_previous_run
  - Qwen/Qwen2-1.5B batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - Qwen/Qwen2-1.5B batch=8: burn_in_shared_with_previous_run
  - Qwen/Qwen2-1.5B batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - Qwen/Qwen2-1.5B batch=16: burn_in_shared_with_previous_run
  - Qwen/Qwen2-1.5B batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - Qwen/Qwen2-1.5B batch=32: burn_in_shared_with_previous_run
  - Qwen/Qwen2-1.5B batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - Qwen/Qwen2-1.5B batch=64: burn_in_shared_with_previous_run
  - Qwen/Qwen2-1.5B batch=64: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - Qwen/Qwen2-1.5B batch=128: burn_in_shared_with_previous_run
  - Qwen/Qwen2-1.5B batch=128: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=1: burn_in_shared_with_previous_run
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=8: burn_in_shared_with_previous_run
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=16: burn_in_shared_with_previous_run
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=32: burn_in_shared_with_previous_run
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=64: burn_in_shared_with_previous_run
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=64: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=128: burn_in_shared_with_previous_run
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=128: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=64: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=128: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=1: burn_in_shared_with_previous_run
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=8: burn_in_shared_with_previous_run
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=16: burn_in_shared_with_previous_run
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=32: burn_in_shared_with_previous_run
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=64: burn_in_shared_with_previous_run
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=64: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=128: burn_in_shared_with_previous_run
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=128: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=1: burn_in_shared_with_previous_run
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=8: burn_in_shared_with_previous_run
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=16: burn_in_shared_with_previous_run
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=32: burn_in_shared_with_previous_run
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=64: burn_in_shared_with_previous_run
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=64: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=128: burn_in_shared_with_previous_run
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=128: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=1: burn_in_shared_with_previous_run
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=8: burn_in_shared_with_previous_run
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=16: burn_in_shared_with_previous_run
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=32: burn_in_shared_with_previous_run
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=64: burn_in_shared_with_previous_run
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=64: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=128: burn_in_shared_with_previous_run
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=128: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=1: burn_in_shared_with_previous_run
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=8: burn_in_shared_with_previous_run
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=16: burn_in_shared_with_previous_run
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=32: burn_in_shared_with_previous_run
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=64: burn_in_shared_with_previous_run
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=64: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=128: burn_in_shared_with_previous_run
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=128: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=1: burn_in_shared_with_previous_run
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=8: burn_in_shared_with_previous_run
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=16: burn_in_shared_with_previous_run
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=32: burn_in_shared_with_previous_run
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=64: burn_in_shared_with_previous_run
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=64: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=128: burn_in_shared_with_previous_run
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=128: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=1: burn_in_shared_with_previous_run
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=8: burn_in_shared_with_previous_run
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=16: burn_in_shared_with_previous_run
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=32: burn_in_shared_with_previous_run
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=64: burn_in_shared_with_previous_run
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=64: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=128: burn_in_shared_with_previous_run
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=128: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=1: burn_in_shared_with_previous_run
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=8: burn_in_shared_with_previous_run
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=16: burn_in_shared_with_previous_run
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=32: burn_in_shared_with_previous_run
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=64: burn_in_shared_with_previous_run
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=64: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=128: burn_in_shared_with_previous_run
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=128: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - facebook/opt-125m batch=1: burn_in_shared_with_previous_run
  - facebook/opt-125m batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - facebook/opt-125m batch=8: burn_in_shared_with_previous_run
  - facebook/opt-125m batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - facebook/opt-125m batch=16: burn_in_shared_with_previous_run
  - facebook/opt-125m batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - facebook/opt-125m batch=32: burn_in_shared_with_previous_run
  - facebook/opt-125m batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - facebook/opt-125m batch=64: burn_in_shared_with_previous_run
  - facebook/opt-125m batch=64: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - facebook/opt-125m batch=128: burn_in_shared_with_previous_run
  - facebook/opt-125m batch=128: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - facebook/opt-125m batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - facebook/opt-125m batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - facebook/opt-125m batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - facebook/opt-125m batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - facebook/opt-125m batch=64: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - facebook/opt-125m batch=128: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - facebook/opt-125m batch=1: burn_in_shared_with_previous_run
  - facebook/opt-125m batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - facebook/opt-125m batch=8: burn_in_shared_with_previous_run
  - facebook/opt-125m batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - facebook/opt-125m batch=16: burn_in_shared_with_previous_run
  - facebook/opt-125m batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - facebook/opt-125m batch=32: burn_in_shared_with_previous_run
  - facebook/opt-125m batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - facebook/opt-125m batch=64: burn_in_shared_with_previous_run
  - facebook/opt-125m batch=64: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - facebook/opt-125m batch=128: burn_in_shared_with_previous_run
  - facebook/opt-125m batch=128: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - facebook/opt-125m batch=1: burn_in_shared_with_previous_run
  - facebook/opt-125m batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - facebook/opt-125m batch=8: burn_in_shared_with_previous_run
  - facebook/opt-125m batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - facebook/opt-125m batch=16: burn_in_shared_with_previous_run
  - facebook/opt-125m batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - facebook/opt-125m batch=32: burn_in_shared_with_previous_run
  - facebook/opt-125m batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - facebook/opt-125m batch=64: burn_in_shared_with_previous_run
  - facebook/opt-125m batch=64: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - facebook/opt-125m batch=128: burn_in_shared_with_previous_run
  - facebook/opt-125m batch=128: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - facebook/opt-125m batch=1: burn_in_shared_with_previous_run
  - facebook/opt-125m batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - facebook/opt-125m batch=8: burn_in_shared_with_previous_run
  - facebook/opt-125m batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - facebook/opt-125m batch=16: burn_in_shared_with_previous_run
  - facebook/opt-125m batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - facebook/opt-125m batch=32: burn_in_shared_with_previous_run
  - facebook/opt-125m batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - facebook/opt-125m batch=64: burn_in_shared_with_previous_run
  - facebook/opt-125m batch=64: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - facebook/opt-125m batch=128: burn_in_shared_with_previous_run
  - facebook/opt-125m batch=128: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - facebook/opt-125m batch=1: burn_in_shared_with_previous_run
  - facebook/opt-125m batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - facebook/opt-125m batch=8: burn_in_shared_with_previous_run
  - facebook/opt-125m batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - facebook/opt-125m batch=16: burn_in_shared_with_previous_run
  - facebook/opt-125m batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - facebook/opt-125m batch=32: burn_in_shared_with_previous_run
  - facebook/opt-125m batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - facebook/opt-125m batch=64: burn_in_shared_with_previous_run
  - facebook/opt-125m batch=64: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - facebook/opt-125m batch=128: burn_in_shared_with_previous_run
  - facebook/opt-125m batch=128: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - facebook/opt-125m batch=1: burn_in_shared_with_previous_run
  - facebook/opt-125m batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - facebook/opt-125m batch=8: burn_in_shared_with_previous_run
  - facebook/opt-125m batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - facebook/opt-125m batch=16: burn_in_shared_with_previous_run
  - facebook/opt-125m batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - facebook/opt-125m batch=32: burn_in_shared_with_previous_run
  - facebook/opt-125m batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - facebook/opt-125m batch=64: burn_in_shared_with_previous_run
  - facebook/opt-125m batch=64: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - facebook/opt-125m batch=128: burn_in_shared_with_previous_run
  - facebook/opt-125m batch=128: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - facebook/opt-125m batch=1: burn_in_shared_with_previous_run
  - facebook/opt-125m batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - facebook/opt-125m batch=8: burn_in_shared_with_previous_run
  - facebook/opt-125m batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - facebook/opt-125m batch=16: burn_in_shared_with_previous_run
  - facebook/opt-125m batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - facebook/opt-125m batch=32: burn_in_shared_with_previous_run
  - facebook/opt-125m batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - facebook/opt-125m batch=64: burn_in_shared_with_previous_run
  - facebook/opt-125m batch=64: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - facebook/opt-125m batch=128: burn_in_shared_with_previous_run
  - facebook/opt-125m batch=128: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - facebook/opt-125m batch=1: burn_in_shared_with_previous_run
  - facebook/opt-125m batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - facebook/opt-125m batch=8: burn_in_shared_with_previous_run
  - facebook/opt-125m batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - facebook/opt-125m batch=16: burn_in_shared_with_previous_run
  - facebook/opt-125m batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - facebook/opt-125m batch=32: burn_in_shared_with_previous_run
  - facebook/opt-125m batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - facebook/opt-125m batch=64: burn_in_shared_with_previous_run
  - facebook/opt-125m batch=64: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - facebook/opt-125m batch=128: burn_in_shared_with_previous_run
  - facebook/opt-125m batch=128: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-3b batch=1: burn_in_shared_with_previous_run
  - google-t5/t5-3b batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-3b batch=8: burn_in_shared_with_previous_run
  - google-t5/t5-3b batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-3b batch=16: burn_in_shared_with_previous_run
  - google-t5/t5-3b batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-3b batch=32: burn_in_shared_with_previous_run
  - google-t5/t5-3b batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-3b batch=64: burn_in_shared_with_previous_run
  - google-t5/t5-3b batch=64: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-3b batch=1: burn_in_shared_with_previous_run
  - google-t5/t5-3b batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-3b batch=8: burn_in_shared_with_previous_run
  - google-t5/t5-3b batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-3b batch=16: burn_in_shared_with_previous_run
  - google-t5/t5-3b batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-3b batch=32: burn_in_shared_with_previous_run
  - google-t5/t5-3b batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-3b batch=64: burn_in_shared_with_previous_run
  - google-t5/t5-3b batch=64: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-3b batch=1: burn_in_shared_with_previous_run
  - google-t5/t5-3b batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-3b batch=8: burn_in_shared_with_previous_run
  - google-t5/t5-3b batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-3b batch=16: burn_in_shared_with_previous_run
  - google-t5/t5-3b batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-3b batch=32: burn_in_shared_with_previous_run
  - google-t5/t5-3b batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-3b batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-3b batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-3b batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-3b batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-3b batch=64: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-3b batch=1: burn_in_shared_with_previous_run
  - google-t5/t5-3b batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-3b batch=8: burn_in_shared_with_previous_run
  - google-t5/t5-3b batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-3b batch=16: burn_in_shared_with_previous_run
  - google-t5/t5-3b batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-3b batch=32: burn_in_shared_with_previous_run
  - google-t5/t5-3b batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-3b batch=1: burn_in_shared_with_previous_run
  - google-t5/t5-3b batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-3b batch=8: burn_in_shared_with_previous_run
  - google-t5/t5-3b batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-3b batch=16: burn_in_shared_with_previous_run
  - google-t5/t5-3b batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-3b batch=32: burn_in_shared_with_previous_run
  - google-t5/t5-3b batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-3b batch=1: burn_in_shared_with_previous_run
  - google-t5/t5-3b batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-3b batch=8: burn_in_shared_with_previous_run
  - google-t5/t5-3b batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-3b batch=16: burn_in_shared_with_previous_run
  - google-t5/t5-3b batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-3b batch=32: burn_in_shared_with_previous_run
  - google-t5/t5-3b batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-3b batch=1: burn_in_shared_with_previous_run
  - google-t5/t5-3b batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-3b batch=8: burn_in_shared_with_previous_run
  - google-t5/t5-3b batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-3b batch=16: burn_in_shared_with_previous_run
  - google-t5/t5-3b batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-3b batch=32: burn_in_shared_with_previous_run
  - google-t5/t5-3b batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-3b batch=1: burn_in_shared_with_previous_run
  - google-t5/t5-3b batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-3b batch=8: burn_in_shared_with_previous_run
  - google-t5/t5-3b batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-3b batch=16: burn_in_shared_with_previous_run
  - google-t5/t5-3b batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-base batch=1: burn_in_shared_with_previous_run
  - google-t5/t5-base batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-base batch=8: burn_in_shared_with_previous_run
  - google-t5/t5-base batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-base batch=16: burn_in_shared_with_previous_run
  - google-t5/t5-base batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-base batch=32: burn_in_shared_with_previous_run
  - google-t5/t5-base batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-base batch=64: burn_in_shared_with_previous_run
  - google-t5/t5-base batch=64: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-base batch=128: burn_in_shared_with_previous_run
  - google-t5/t5-base batch=128: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-base batch=1: burn_in_shared_with_previous_run
  - google-t5/t5-base batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-base batch=8: burn_in_shared_with_previous_run
  - google-t5/t5-base batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-base batch=16: burn_in_shared_with_previous_run
  - google-t5/t5-base batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-base batch=32: burn_in_shared_with_previous_run
  - google-t5/t5-base batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-base batch=64: burn_in_shared_with_previous_run
  - google-t5/t5-base batch=64: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-base batch=128: burn_in_shared_with_previous_run
  - google-t5/t5-base batch=128: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-base batch=1: burn_in_shared_with_previous_run
  - google-t5/t5-base batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-base batch=8: burn_in_shared_with_previous_run
  - google-t5/t5-base batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-base batch=16: burn_in_shared_with_previous_run
  - google-t5/t5-base batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-base batch=32: burn_in_shared_with_previous_run
  - google-t5/t5-base batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-base batch=64: burn_in_shared_with_previous_run
  - google-t5/t5-base batch=64: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-base batch=128: burn_in_shared_with_previous_run
  - google-t5/t5-base batch=128: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-base batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-base batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-base batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-base batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-base batch=64: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-base batch=128: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-base batch=1: burn_in_shared_with_previous_run
  - google-t5/t5-base batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-base batch=8: burn_in_shared_with_previous_run
  - google-t5/t5-base batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-base batch=16: burn_in_shared_with_previous_run
  - google-t5/t5-base batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-base batch=32: burn_in_shared_with_previous_run
  - google-t5/t5-base batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-base batch=64: burn_in_shared_with_previous_run
  - google-t5/t5-base batch=64: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-base batch=128: burn_in_shared_with_previous_run
  - google-t5/t5-base batch=128: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-base batch=1: burn_in_shared_with_previous_run
  - google-t5/t5-base batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-base batch=8: burn_in_shared_with_previous_run
  - google-t5/t5-base batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-base batch=16: burn_in_shared_with_previous_run
  - google-t5/t5-base batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-base batch=32: burn_in_shared_with_previous_run
  - google-t5/t5-base batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-base batch=64: burn_in_shared_with_previous_run
  - google-t5/t5-base batch=64: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-base batch=128: burn_in_shared_with_previous_run
  - google-t5/t5-base batch=128: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-base batch=1: burn_in_shared_with_previous_run
  - google-t5/t5-base batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-base batch=8: burn_in_shared_with_previous_run
  - google-t5/t5-base batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-base batch=16: burn_in_shared_with_previous_run
  - google-t5/t5-base batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-base batch=32: burn_in_shared_with_previous_run
  - google-t5/t5-base batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-base batch=64: burn_in_shared_with_previous_run
  - google-t5/t5-base batch=64: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-base batch=128: burn_in_shared_with_previous_run
  - google-t5/t5-base batch=128: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-base batch=1: burn_in_shared_with_previous_run
  - google-t5/t5-base batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-base batch=8: burn_in_shared_with_previous_run
  - google-t5/t5-base batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-base batch=16: burn_in_shared_with_previous_run
  - google-t5/t5-base batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-base batch=32: burn_in_shared_with_previous_run
  - google-t5/t5-base batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-base batch=64: burn_in_shared_with_previous_run
  - google-t5/t5-base batch=64: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-base batch=128: burn_in_shared_with_previous_run
  - google-t5/t5-base batch=128: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-base batch=1: burn_in_shared_with_previous_run
  - google-t5/t5-base batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-base batch=8: burn_in_shared_with_previous_run
  - google-t5/t5-base batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-base batch=16: burn_in_shared_with_previous_run
  - google-t5/t5-base batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-base batch=32: burn_in_shared_with_previous_run
  - google-t5/t5-base batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-base batch=64: burn_in_shared_with_previous_run
  - google-t5/t5-base batch=64: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-base batch=128: burn_in_shared_with_previous_run
  - google-t5/t5-base batch=128: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-small batch=1: burn_in_shared_with_previous_run
  - google-t5/t5-small batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-small batch=8: burn_in_shared_with_previous_run
  - google-t5/t5-small batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-small batch=16: burn_in_shared_with_previous_run
  - google-t5/t5-small batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-small batch=32: burn_in_shared_with_previous_run
  - google-t5/t5-small batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-small batch=64: burn_in_shared_with_previous_run
  - google-t5/t5-small batch=64: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-small batch=128: burn_in_shared_with_previous_run
  - google-t5/t5-small batch=128: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-small batch=1: burn_in_shared_with_previous_run
  - google-t5/t5-small batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-small batch=8: burn_in_shared_with_previous_run
  - google-t5/t5-small batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-small batch=16: burn_in_shared_with_previous_run
  - google-t5/t5-small batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-small batch=32: burn_in_shared_with_previous_run
  - google-t5/t5-small batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-small batch=64: burn_in_shared_with_previous_run
  - google-t5/t5-small batch=64: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-small batch=128: burn_in_shared_with_previous_run
  - google-t5/t5-small batch=128: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-small batch=1: burn_in_shared_with_previous_run
  - google-t5/t5-small batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-small batch=8: burn_in_shared_with_previous_run
  - google-t5/t5-small batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-small batch=16: burn_in_shared_with_previous_run
  - google-t5/t5-small batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-small batch=32: burn_in_shared_with_previous_run
  - google-t5/t5-small batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-small batch=64: burn_in_shared_with_previous_run
  - google-t5/t5-small batch=64: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-small batch=128: burn_in_shared_with_previous_run
  - google-t5/t5-small batch=128: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-small batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-small batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-small batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-small batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-small batch=64: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-small batch=128: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-small batch=1: burn_in_shared_with_previous_run
  - google-t5/t5-small batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-small batch=8: burn_in_shared_with_previous_run
  - google-t5/t5-small batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-small batch=16: burn_in_shared_with_previous_run
  - google-t5/t5-small batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-small batch=32: burn_in_shared_with_previous_run
  - google-t5/t5-small batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-small batch=64: burn_in_shared_with_previous_run
  - google-t5/t5-small batch=64: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-small batch=128: burn_in_shared_with_previous_run
  - google-t5/t5-small batch=128: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-small batch=1: burn_in_shared_with_previous_run
  - google-t5/t5-small batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-small batch=8: burn_in_shared_with_previous_run
  - google-t5/t5-small batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-small batch=16: burn_in_shared_with_previous_run
  - google-t5/t5-small batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-small batch=32: burn_in_shared_with_previous_run
  - google-t5/t5-small batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-small batch=64: burn_in_shared_with_previous_run
  - google-t5/t5-small batch=64: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-small batch=128: burn_in_shared_with_previous_run
  - google-t5/t5-small batch=128: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-small batch=1: burn_in_shared_with_previous_run
  - google-t5/t5-small batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-small batch=8: burn_in_shared_with_previous_run
  - google-t5/t5-small batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-small batch=16: burn_in_shared_with_previous_run
  - google-t5/t5-small batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-small batch=32: burn_in_shared_with_previous_run
  - google-t5/t5-small batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-small batch=64: burn_in_shared_with_previous_run
  - google-t5/t5-small batch=64: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-small batch=128: burn_in_shared_with_previous_run
  - google-t5/t5-small batch=128: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-small batch=1: burn_in_shared_with_previous_run
  - google-t5/t5-small batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-small batch=8: burn_in_shared_with_previous_run
  - google-t5/t5-small batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-small batch=16: burn_in_shared_with_previous_run
  - google-t5/t5-small batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-small batch=32: burn_in_shared_with_previous_run
  - google-t5/t5-small batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-small batch=64: burn_in_shared_with_previous_run
  - google-t5/t5-small batch=64: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-small batch=128: burn_in_shared_with_previous_run
  - google-t5/t5-small batch=128: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-small batch=1: burn_in_shared_with_previous_run
  - google-t5/t5-small batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-small batch=8: burn_in_shared_with_previous_run
  - google-t5/t5-small batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-small batch=16: burn_in_shared_with_previous_run
  - google-t5/t5-small batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-small batch=32: burn_in_shared_with_previous_run
  - google-t5/t5-small batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-small batch=64: burn_in_shared_with_previous_run
  - google-t5/t5-small batch=64: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-small batch=128: burn_in_shared_with_previous_run
  - google-t5/t5-small batch=128: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google/mobilenet_v2_1.0_224 batch=1: burn_in_shared_with_previous_run
  - google/mobilenet_v2_1.0_224 batch=1: resolution differs from the validated value 224
  - google/mobilenet_v2_1.0_224 batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable
  - google/mobilenet_v2_1.0_224 batch=8: burn_in_shared_with_previous_run
  - google/mobilenet_v2_1.0_224 batch=8: resolution differs from the validated value 224
  - google/mobilenet_v2_1.0_224 batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable
  - google/mobilenet_v2_1.0_224 batch=16: burn_in_shared_with_previous_run
  - google/mobilenet_v2_1.0_224 batch=16: resolution differs from the validated value 224
  - google/mobilenet_v2_1.0_224 batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable
  - google/mobilenet_v2_1.0_224 batch=32: burn_in_shared_with_previous_run
  - google/mobilenet_v2_1.0_224 batch=32: resolution differs from the validated value 224
  - google/mobilenet_v2_1.0_224 batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable
  - google/mobilenet_v2_1.0_224 batch=64: burn_in_shared_with_previous_run
  - google/mobilenet_v2_1.0_224 batch=64: resolution differs from the validated value 224
  - google/mobilenet_v2_1.0_224 batch=64: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable
  - google/mobilenet_v2_1.0_224 batch=128: burn_in_shared_with_previous_run
  - google/mobilenet_v2_1.0_224 batch=128: resolution differs from the validated value 224
  - google/mobilenet_v2_1.0_224 batch=128: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable
  - google/mobilenet_v2_1.0_224 batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable
  - google/mobilenet_v2_1.0_224 batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable
  - google/mobilenet_v2_1.0_224 batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable
  - google/mobilenet_v2_1.0_224 batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable
  - google/mobilenet_v2_1.0_224 batch=64: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable
  - google/mobilenet_v2_1.0_224 batch=128: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable
  - google/mobilenet_v2_1.0_224 batch=1: burn_in_shared_with_previous_run
  - google/mobilenet_v2_1.0_224 batch=1: resolution differs from the validated value 224
  - google/mobilenet_v2_1.0_224 batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable
  - google/mobilenet_v2_1.0_224 batch=8: burn_in_shared_with_previous_run
  - google/mobilenet_v2_1.0_224 batch=8: resolution differs from the validated value 224
  - google/mobilenet_v2_1.0_224 batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable
  - google/mobilenet_v2_1.0_224 batch=16: burn_in_shared_with_previous_run
  - google/mobilenet_v2_1.0_224 batch=16: resolution differs from the validated value 224
  - google/mobilenet_v2_1.0_224 batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable
  - google/mobilenet_v2_1.0_224 batch=32: burn_in_shared_with_previous_run
  - google/mobilenet_v2_1.0_224 batch=32: resolution differs from the validated value 224
  - google/mobilenet_v2_1.0_224 batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable
  - google/mobilenet_v2_1.0_224 batch=64: burn_in_shared_with_previous_run
  - google/mobilenet_v2_1.0_224 batch=64: resolution differs from the validated value 224
  - google/mobilenet_v2_1.0_224 batch=64: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable
  - google/mobilenet_v2_1.0_224 batch=128: burn_in_shared_with_previous_run
  - google/mobilenet_v2_1.0_224 batch=128: resolution differs from the validated value 224
  - google/mobilenet_v2_1.0_224 batch=128: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable
  - google/mobilenet_v2_1.0_224 batch=1: burn_in_shared_with_previous_run
  - google/mobilenet_v2_1.0_224 batch=1: resolution differs from the validated value 224
  - google/mobilenet_v2_1.0_224 batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable
  - google/mobilenet_v2_1.0_224 batch=8: burn_in_shared_with_previous_run
  - google/mobilenet_v2_1.0_224 batch=8: resolution differs from the validated value 224
  - google/mobilenet_v2_1.0_224 batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable
  - google/mobilenet_v2_1.0_224 batch=16: burn_in_shared_with_previous_run
  - google/mobilenet_v2_1.0_224 batch=16: resolution differs from the validated value 224
  - google/mobilenet_v2_1.0_224 batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable
  - google/mobilenet_v2_1.0_224 batch=32: burn_in_shared_with_previous_run
  - google/mobilenet_v2_1.0_224 batch=32: resolution differs from the validated value 224
  - google/mobilenet_v2_1.0_224 batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable
  - google/mobilenet_v2_1.0_224 batch=64: burn_in_shared_with_previous_run
  - google/mobilenet_v2_1.0_224 batch=64: resolution differs from the validated value 224
  - google/mobilenet_v2_1.0_224 batch=64: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable
  - google/mobilenet_v2_1.0_224 batch=128: burn_in_shared_with_previous_run
  - google/mobilenet_v2_1.0_224 batch=128: resolution differs from the validated value 224
  - google/mobilenet_v2_1.0_224 batch=128: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable
  - google/vit-large-patch16-224 batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable
  - google/vit-large-patch16-224 batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable
  - google/vit-large-patch16-224 batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable
  - google/vit-large-patch16-224 batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable
  - google/vit-large-patch16-224 batch=64: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable
  - google/vit-large-patch16-224 batch=128: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable
  - microsoft/resnet-18 batch=1: burn_in_shared_with_previous_run
  - microsoft/resnet-18 batch=1: resolution differs from the validated value 224
  - microsoft/resnet-18 batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable
  - microsoft/resnet-18 batch=8: burn_in_shared_with_previous_run
  - microsoft/resnet-18 batch=8: resolution differs from the validated value 224
  - microsoft/resnet-18 batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable
  - microsoft/resnet-18 batch=16: burn_in_shared_with_previous_run
  - microsoft/resnet-18 batch=16: resolution differs from the validated value 224
  - microsoft/resnet-18 batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable
  - microsoft/resnet-18 batch=32: burn_in_shared_with_previous_run
  - microsoft/resnet-18 batch=32: resolution differs from the validated value 224
  - microsoft/resnet-18 batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable
  - microsoft/resnet-18 batch=64: burn_in_shared_with_previous_run
  - microsoft/resnet-18 batch=64: resolution differs from the validated value 224
  - microsoft/resnet-18 batch=64: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable
  - microsoft/resnet-18 batch=128: burn_in_shared_with_previous_run
  - microsoft/resnet-18 batch=128: resolution differs from the validated value 224
  - microsoft/resnet-18 batch=128: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable
  - microsoft/resnet-18 batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable
  - microsoft/resnet-18 batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable
  - microsoft/resnet-18 batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable
  - microsoft/resnet-18 batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable
  - microsoft/resnet-18 batch=64: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable
  - microsoft/resnet-18 batch=128: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable
  - microsoft/resnet-18 batch=1: burn_in_shared_with_previous_run
  - microsoft/resnet-18 batch=1: resolution differs from the validated value 224
  - microsoft/resnet-18 batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable
  - microsoft/resnet-18 batch=8: burn_in_shared_with_previous_run
  - microsoft/resnet-18 batch=8: resolution differs from the validated value 224
  - microsoft/resnet-18 batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable
  - microsoft/resnet-18 batch=16: burn_in_shared_with_previous_run
  - microsoft/resnet-18 batch=16: resolution differs from the validated value 224
  - microsoft/resnet-18 batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable
  - microsoft/resnet-18 batch=32: burn_in_shared_with_previous_run
  - microsoft/resnet-18 batch=32: resolution differs from the validated value 224
  - microsoft/resnet-18 batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable
  - microsoft/resnet-18 batch=64: burn_in_shared_with_previous_run
  - microsoft/resnet-18 batch=64: resolution differs from the validated value 224
  - microsoft/resnet-18 batch=64: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable
  - microsoft/resnet-18 batch=128: burn_in_shared_with_previous_run
  - microsoft/resnet-18 batch=128: resolution differs from the validated value 224
  - microsoft/resnet-18 batch=128: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable
  - microsoft/resnet-18 batch=1: burn_in_shared_with_previous_run
  - microsoft/resnet-18 batch=1: resolution differs from the validated value 224
  - microsoft/resnet-18 batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable
  - microsoft/resnet-18 batch=8: burn_in_shared_with_previous_run
  - microsoft/resnet-18 batch=8: resolution differs from the validated value 224
  - microsoft/resnet-18 batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable
  - microsoft/resnet-18 batch=16: burn_in_shared_with_previous_run
  - microsoft/resnet-18 batch=16: resolution differs from the validated value 224
  - microsoft/resnet-18 batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable
  - microsoft/resnet-18 batch=32: burn_in_shared_with_previous_run
  - microsoft/resnet-18 batch=32: resolution differs from the validated value 224
  - microsoft/resnet-18 batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable
  - microsoft/resnet-18 batch=64: burn_in_shared_with_previous_run
  - microsoft/resnet-18 batch=64: resolution differs from the validated value 224
  - microsoft/resnet-18 batch=64: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable
  - microsoft/resnet-18 batch=128: burn_in_shared_with_previous_run
  - microsoft/resnet-18 batch=128: resolution differs from the validated value 224
  - microsoft/resnet-18 batch=128: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable
  - microsoft/resnet-50 batch=1: burn_in_shared_with_previous_run
  - microsoft/resnet-50 batch=1: resolution differs from the validated value 224
  - microsoft/resnet-50 batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable
  - microsoft/resnet-50 batch=8: burn_in_shared_with_previous_run
  - microsoft/resnet-50 batch=8: resolution differs from the validated value 224
  - microsoft/resnet-50 batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable
  - microsoft/resnet-50 batch=16: burn_in_shared_with_previous_run
  - microsoft/resnet-50 batch=16: resolution differs from the validated value 224
  - microsoft/resnet-50 batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable
  - microsoft/resnet-50 batch=32: burn_in_shared_with_previous_run
  - microsoft/resnet-50 batch=32: resolution differs from the validated value 224
  - microsoft/resnet-50 batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable
  - microsoft/resnet-50 batch=64: burn_in_shared_with_previous_run
  - microsoft/resnet-50 batch=64: resolution differs from the validated value 224
  - microsoft/resnet-50 batch=64: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable
  - microsoft/resnet-50 batch=128: burn_in_shared_with_previous_run
  - microsoft/resnet-50 batch=128: resolution differs from the validated value 224
  - microsoft/resnet-50 batch=128: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable
  - microsoft/resnet-50 batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable
  - microsoft/resnet-50 batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable
  - microsoft/resnet-50 batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable
  - microsoft/resnet-50 batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable
  - microsoft/resnet-50 batch=64: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable
  - microsoft/resnet-50 batch=128: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable
  - microsoft/resnet-50 batch=1: burn_in_shared_with_previous_run
  - microsoft/resnet-50 batch=1: resolution differs from the validated value 224
  - microsoft/resnet-50 batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable
  - microsoft/resnet-50 batch=8: burn_in_shared_with_previous_run
  - microsoft/resnet-50 batch=8: resolution differs from the validated value 224
  - microsoft/resnet-50 batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable
  - microsoft/resnet-50 batch=16: burn_in_shared_with_previous_run
  - microsoft/resnet-50 batch=16: resolution differs from the validated value 224
  - microsoft/resnet-50 batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable
  - microsoft/resnet-50 batch=32: burn_in_shared_with_previous_run
  - microsoft/resnet-50 batch=32: resolution differs from the validated value 224
  - microsoft/resnet-50 batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable
  - microsoft/resnet-50 batch=64: burn_in_shared_with_previous_run
  - microsoft/resnet-50 batch=64: resolution differs from the validated value 224
  - microsoft/resnet-50 batch=64: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable
  - microsoft/resnet-50 batch=128: burn_in_shared_with_previous_run
  - microsoft/resnet-50 batch=128: resolution differs from the validated value 224
  - microsoft/resnet-50 batch=128: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable
  - microsoft/resnet-50 batch=1: burn_in_shared_with_previous_run
  - microsoft/resnet-50 batch=1: resolution differs from the validated value 224
  - microsoft/resnet-50 batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable
  - microsoft/resnet-50 batch=8: burn_in_shared_with_previous_run
  - microsoft/resnet-50 batch=8: resolution differs from the validated value 224
  - microsoft/resnet-50 batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable
  - microsoft/resnet-50 batch=16: burn_in_shared_with_previous_run
  - microsoft/resnet-50 batch=16: resolution differs from the validated value 224
  - microsoft/resnet-50 batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable
  - microsoft/resnet-50 batch=32: burn_in_shared_with_previous_run
  - microsoft/resnet-50 batch=32: resolution differs from the validated value 224
  - microsoft/resnet-50 batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable
  - microsoft/resnet-50 batch=64: burn_in_shared_with_previous_run
  - microsoft/resnet-50 batch=64: resolution differs from the validated value 224
  - microsoft/resnet-50 batch=64: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable
  - microsoft/resnet-50 batch=128: burn_in_shared_with_previous_run
  - microsoft/resnet-50 batch=128: resolution differs from the validated value 224
  - microsoft/resnet-50 batch=128: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable
  - openai-community/gpt2 batch=1: burn_in_shared_with_previous_run
  - openai-community/gpt2 batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2 batch=8: burn_in_shared_with_previous_run
  - openai-community/gpt2 batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2 batch=16: burn_in_shared_with_previous_run
  - openai-community/gpt2 batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2 batch=32: burn_in_shared_with_previous_run
  - openai-community/gpt2 batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2 batch=64: burn_in_shared_with_previous_run
  - openai-community/gpt2 batch=64: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2 batch=128: burn_in_shared_with_previous_run
  - openai-community/gpt2 batch=128: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2 batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2 batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2 batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2 batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2 batch=64: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2 batch=128: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2 batch=1: burn_in_shared_with_previous_run
  - openai-community/gpt2 batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2 batch=8: burn_in_shared_with_previous_run
  - openai-community/gpt2 batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2 batch=16: burn_in_shared_with_previous_run
  - openai-community/gpt2 batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2 batch=32: burn_in_shared_with_previous_run
  - openai-community/gpt2 batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2 batch=64: burn_in_shared_with_previous_run
  - openai-community/gpt2 batch=64: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2 batch=128: burn_in_shared_with_previous_run
  - openai-community/gpt2 batch=128: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2 batch=1: burn_in_shared_with_previous_run
  - openai-community/gpt2 batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2 batch=8: burn_in_shared_with_previous_run
  - openai-community/gpt2 batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2 batch=16: burn_in_shared_with_previous_run
  - openai-community/gpt2 batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2 batch=32: burn_in_shared_with_previous_run
  - openai-community/gpt2 batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2 batch=64: burn_in_shared_with_previous_run
  - openai-community/gpt2 batch=64: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2 batch=128: burn_in_shared_with_previous_run
  - openai-community/gpt2 batch=128: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2 batch=1: burn_in_shared_with_previous_run
  - openai-community/gpt2 batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2 batch=8: burn_in_shared_with_previous_run
  - openai-community/gpt2 batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2 batch=16: burn_in_shared_with_previous_run
  - openai-community/gpt2 batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2 batch=32: burn_in_shared_with_previous_run
  - openai-community/gpt2 batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2 batch=64: burn_in_shared_with_previous_run
  - openai-community/gpt2 batch=64: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2 batch=128: burn_in_shared_with_previous_run
  - openai-community/gpt2 batch=128: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2 batch=1: burn_in_shared_with_previous_run
  - openai-community/gpt2 batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2 batch=8: burn_in_shared_with_previous_run
  - openai-community/gpt2 batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2 batch=16: burn_in_shared_with_previous_run
  - openai-community/gpt2 batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2 batch=32: burn_in_shared_with_previous_run
  - openai-community/gpt2 batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2 batch=64: burn_in_shared_with_previous_run
  - openai-community/gpt2 batch=64: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2 batch=128: burn_in_shared_with_previous_run
  - openai-community/gpt2 batch=128: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2 batch=1: burn_in_shared_with_previous_run
  - openai-community/gpt2 batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2 batch=8: burn_in_shared_with_previous_run
  - openai-community/gpt2 batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2 batch=16: burn_in_shared_with_previous_run
  - openai-community/gpt2 batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2 batch=32: burn_in_shared_with_previous_run
  - openai-community/gpt2 batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2 batch=64: burn_in_shared_with_previous_run
  - openai-community/gpt2 batch=64: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2 batch=128: burn_in_shared_with_previous_run
  - openai-community/gpt2 batch=128: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2 batch=1: burn_in_shared_with_previous_run
  - openai-community/gpt2 batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2 batch=8: burn_in_shared_with_previous_run
  - openai-community/gpt2 batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2 batch=16: burn_in_shared_with_previous_run
  - openai-community/gpt2 batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2 batch=32: burn_in_shared_with_previous_run
  - openai-community/gpt2 batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2 batch=64: burn_in_shared_with_previous_run
  - openai-community/gpt2 batch=64: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2 batch=128: burn_in_shared_with_previous_run
  - openai-community/gpt2 batch=128: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2 batch=1: burn_in_shared_with_previous_run
  - openai-community/gpt2 batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2 batch=8: burn_in_shared_with_previous_run
  - openai-community/gpt2 batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2 batch=16: burn_in_shared_with_previous_run
  - openai-community/gpt2 batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2 batch=32: burn_in_shared_with_previous_run
  - openai-community/gpt2 batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2 batch=64: burn_in_shared_with_previous_run
  - openai-community/gpt2 batch=64: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2 batch=128: burn_in_shared_with_previous_run
  - openai-community/gpt2 batch=128: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-medium batch=1: burn_in_shared_with_previous_run
  - openai-community/gpt2-medium batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-medium batch=8: burn_in_shared_with_previous_run
  - openai-community/gpt2-medium batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-medium batch=16: burn_in_shared_with_previous_run
  - openai-community/gpt2-medium batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-medium batch=32: burn_in_shared_with_previous_run
  - openai-community/gpt2-medium batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-medium batch=64: burn_in_shared_with_previous_run
  - openai-community/gpt2-medium batch=64: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-medium batch=128: burn_in_shared_with_previous_run
  - openai-community/gpt2-medium batch=128: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-medium batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-medium batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-medium batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-medium batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-medium batch=64: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-medium batch=128: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-medium batch=1: burn_in_shared_with_previous_run
  - openai-community/gpt2-medium batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-medium batch=8: burn_in_shared_with_previous_run
  - openai-community/gpt2-medium batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-medium batch=16: burn_in_shared_with_previous_run
  - openai-community/gpt2-medium batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-medium batch=32: burn_in_shared_with_previous_run
  - openai-community/gpt2-medium batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-medium batch=64: burn_in_shared_with_previous_run
  - openai-community/gpt2-medium batch=64: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-medium batch=1: burn_in_shared_with_previous_run
  - openai-community/gpt2-medium batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-medium batch=8: burn_in_shared_with_previous_run
  - openai-community/gpt2-medium batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-medium batch=16: burn_in_shared_with_previous_run
  - openai-community/gpt2-medium batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-medium batch=32: burn_in_shared_with_previous_run
  - openai-community/gpt2-medium batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-medium batch=64: burn_in_shared_with_previous_run
  - openai-community/gpt2-medium batch=64: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-medium batch=128: burn_in_shared_with_previous_run
  - openai-community/gpt2-medium batch=128: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-medium batch=1: burn_in_shared_with_previous_run
  - openai-community/gpt2-medium batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-medium batch=8: burn_in_shared_with_previous_run
  - openai-community/gpt2-medium batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-medium batch=16: burn_in_shared_with_previous_run
  - openai-community/gpt2-medium batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-medium batch=32: burn_in_shared_with_previous_run
  - openai-community/gpt2-medium batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-medium batch=64: burn_in_shared_with_previous_run
  - openai-community/gpt2-medium batch=64: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-medium batch=128: burn_in_shared_with_previous_run
  - openai-community/gpt2-medium batch=128: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-medium batch=1: burn_in_shared_with_previous_run
  - openai-community/gpt2-medium batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-medium batch=8: burn_in_shared_with_previous_run
  - openai-community/gpt2-medium batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-medium batch=16: burn_in_shared_with_previous_run
  - openai-community/gpt2-medium batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-medium batch=32: burn_in_shared_with_previous_run
  - openai-community/gpt2-medium batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-medium batch=64: burn_in_shared_with_previous_run
  - openai-community/gpt2-medium batch=64: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-medium batch=1: burn_in_shared_with_previous_run
  - openai-community/gpt2-medium batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-medium batch=8: burn_in_shared_with_previous_run
  - openai-community/gpt2-medium batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-medium batch=16: burn_in_shared_with_previous_run
  - openai-community/gpt2-medium batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-medium batch=32: burn_in_shared_with_previous_run
  - openai-community/gpt2-medium batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-medium batch=64: burn_in_shared_with_previous_run
  - openai-community/gpt2-medium batch=64: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-medium batch=128: burn_in_shared_with_previous_run
  - openai-community/gpt2-medium batch=128: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-medium batch=1: burn_in_shared_with_previous_run
  - openai-community/gpt2-medium batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-medium batch=8: burn_in_shared_with_previous_run
  - openai-community/gpt2-medium batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-medium batch=16: burn_in_shared_with_previous_run
  - openai-community/gpt2-medium batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-medium batch=32: burn_in_shared_with_previous_run
  - openai-community/gpt2-medium batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-medium batch=64: burn_in_shared_with_previous_run
  - openai-community/gpt2-medium batch=64: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-medium batch=128: burn_in_shared_with_previous_run
  - openai-community/gpt2-medium batch=128: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-medium batch=1: burn_in_shared_with_previous_run
  - openai-community/gpt2-medium batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-medium batch=8: burn_in_shared_with_previous_run
  - openai-community/gpt2-medium batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-medium batch=16: burn_in_shared_with_previous_run
  - openai-community/gpt2-medium batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-medium batch=32: burn_in_shared_with_previous_run
  - openai-community/gpt2-medium batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-medium batch=64: burn_in_shared_with_previous_run
  - openai-community/gpt2-medium batch=64: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-xl batch=1: burn_in_shared_with_previous_run
  - openai-community/gpt2-xl batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-xl batch=8: burn_in_shared_with_previous_run
  - openai-community/gpt2-xl batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-xl batch=16: burn_in_shared_with_previous_run
  - openai-community/gpt2-xl batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-xl batch=32: burn_in_shared_with_previous_run
  - openai-community/gpt2-xl batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-xl batch=64: burn_in_shared_with_previous_run
  - openai-community/gpt2-xl batch=64: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-xl batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-xl batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-xl batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-xl batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-xl batch=64: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-xl batch=1: burn_in_shared_with_previous_run
  - openai-community/gpt2-xl batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-xl batch=8: burn_in_shared_with_previous_run
  - openai-community/gpt2-xl batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-xl batch=16: burn_in_shared_with_previous_run
  - openai-community/gpt2-xl batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-xl batch=32: burn_in_shared_with_previous_run
  - openai-community/gpt2-xl batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-xl batch=1: burn_in_shared_with_previous_run
  - openai-community/gpt2-xl batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-xl batch=8: burn_in_shared_with_previous_run
  - openai-community/gpt2-xl batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-xl batch=16: burn_in_shared_with_previous_run
  - openai-community/gpt2-xl batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-xl batch=32: burn_in_shared_with_previous_run
  - openai-community/gpt2-xl batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-xl batch=64: burn_in_shared_with_previous_run
  - openai-community/gpt2-xl batch=64: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-xl batch=1: burn_in_shared_with_previous_run
  - openai-community/gpt2-xl batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-xl batch=8: burn_in_shared_with_previous_run
  - openai-community/gpt2-xl batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-xl batch=16: burn_in_shared_with_previous_run
  - openai-community/gpt2-xl batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-xl batch=32: burn_in_shared_with_previous_run
  - openai-community/gpt2-xl batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-xl batch=1: burn_in_shared_with_previous_run
  - openai-community/gpt2-xl batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-xl batch=8: burn_in_shared_with_previous_run
  - openai-community/gpt2-xl batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-xl batch=16: burn_in_shared_with_previous_run
  - openai-community/gpt2-xl batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-xl batch=32: burn_in_shared_with_previous_run
  - openai-community/gpt2-xl batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-xl batch=1: burn_in_shared_with_previous_run
  - openai-community/gpt2-xl batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-xl batch=8: burn_in_shared_with_previous_run
  - openai-community/gpt2-xl batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-xl batch=16: burn_in_shared_with_previous_run
  - openai-community/gpt2-xl batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-xl batch=32: burn_in_shared_with_previous_run
  - openai-community/gpt2-xl batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-xl batch=1: burn_in_shared_with_previous_run
  - openai-community/gpt2-xl batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-xl batch=8: burn_in_shared_with_previous_run
  - openai-community/gpt2-xl batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-xl batch=16: burn_in_shared_with_previous_run
  - openai-community/gpt2-xl batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-xl batch=32: burn_in_shared_with_previous_run
  - openai-community/gpt2-xl batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-xl batch=1: burn_in_shared_with_previous_run
  - openai-community/gpt2-xl batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-xl batch=8: burn_in_shared_with_previous_run
  - openai-community/gpt2-xl batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-xl batch=16: burn_in_shared_with_previous_run
  - openai-community/gpt2-xl batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
- OOM이 난 배치: 없음
- 예측 실패한 배치: ['google/mobilenet_v2_1.0_224 batch=1 (NotImplementedError: Model MobileNetV2ForImageClassification is not supported yet, supported models: AlbertForMaskedLM, AlbertForMultipleChoice, AlbertForPreTraining, AlbertForQuestionAnswering, AlbertForSequenceClassification, AlbertForTokenClassification, AlbertModel, AltCLIPModel, AltCLIPTextModel, AltCLIPVisionModel, BartForCausalLM, BartForConditionalGeneration, BartForQuestionAnswering, BartForSequenceClassification, BartModel, BertForMaskedLM, BertForMultipleChoice, BertForNextSentencePrediction, BertForPreTraining, BertForQuestionAnswering, BertForSequenceClassification, BertForTokenClassification, BertLMHeadModel, BertModel, BlenderbotForCausalLM, BlenderbotForConditionalGeneration, BlenderbotModel, BlenderbotSmallForCausalLM, BlenderbotSmallForConditionalGeneration, BlenderbotSmallModel, BloomForCausalLM, BloomForQuestionAnswering, BloomForSequenceClassification, BloomForTokenClassification, BloomModel, CLIPForImageClassification, CLIPModel, CLIPTextModel, CLIPTextModelWithProjection, CLIPVisionModel, CLIPVisionModelWithProjection, CohereForCausalLM, CohereModel, ConvNextBackbone, ConvNextForImageClassification, ConvNextModel, DebertaForMaskedLM, DebertaForQuestionAnswering, DebertaForSequenceClassification, DebertaForTokenClassification, DebertaModel, DebertaV2ForMaskedLM, DebertaV2ForMultipleChoice, DebertaV2ForQuestionAnswering, DebertaV2ForSequenceClassification, DebertaV2ForTokenClassification, DebertaV2Model, Dinov2Backbone, Dinov2ForImageClassification, Dinov2Model, DistilBertForMaskedLM, DistilBertForMultipleChoice, DistilBertForQuestionAnswering, DistilBertForSequenceClassification, DistilBertForTokenClassification, DistilBertModel, DonutSwinModel, ElectraForCausalLM, ElectraForMaskedLM, ElectraForMultipleChoice, ElectraForPreTraining, ElectraForQuestionAnswering, ElectraForSequenceClassification, ElectraForTokenClassification, ElectraModel, GPT2DoubleHeadsModel, GPT2ForQuestionAnswering, GPT2ForSequenceClassification, GPT2ForTokenClassification, GPT2LMHeadModel, GPT2Model, GPTJForCausalLM, GPTJForQuestionAnswering, GPTJForSequenceClassification, GPTJModel, GPTNeoForCausalLM, GPTNeoForQuestionAnswering, GPTNeoForSequenceClassification, GPTNeoForTokenClassification, GPTNeoModel, GitVisionModel, HieraBackbone, HieraForImageClassification, HieraForPreTraining, HieraModel, HubertForCTC, HubertForSequenceClassification, HubertModel, LayoutLMForMaskedLM, LayoutLMForQuestionAnswering, LayoutLMForSequenceClassification, LayoutLMForTokenClassification, LayoutLMModel, LlamaForCausalLM, LlamaForQuestionAnswering, LlamaForSequenceClassification, LlamaForTokenClassification, LlamaModel, LxmertForPreTraining, LxmertForQuestionAnswering, LxmertModel, M2M100ForConditionalGeneration, M2M100Model, MBartForCausalLM, MBartForConditionalGeneration, MBartForQuestionAnswering, MBartForSequenceClassification, MBartModel, MT5ForConditionalGeneration, MT5ForQuestionAnswering, MT5ForSequenceClassification, MT5ForTokenClassification, MT5Model, MarianForCausalLM, MarianMTModel, MarianModel, MegatronBertForCausalLM, MegatronBertForMaskedLM, MegatronBertForMultipleChoice, MegatronBertForNextSentencePrediction, MegatronBertForPreTraining, MegatronBertForQuestionAnswering, MegatronBertForSequenceClassification, MegatronBertForTokenClassification, MegatronBertModel, MistralForCausalLM, MistralForSequenceClassification, MistralForTokenClassification, MistralModel, MixtralForCausalLM, MixtralForSequenceClassification, MixtralForTokenClassification, MixtralModel, MobileBertForMaskedLM, MobileBertForMultipleChoice, MobileBertForNextSentencePrediction, MobileBertForPreTraining, MobileBertForQuestionAnswering, MobileBertForSequenceClassification, MobileBertForTokenClassification, MobileBertModel, NezhaForMaskedLM, NezhaForMultipleChoice, NezhaForNextSentencePrediction, NezhaForPreTraining, NezhaForQuestionAnswering, NezhaForSequenceClassification, NezhaForTokenClassification, NezhaModel, OPTForCausalLM, OPTForQuestionAnswering, OPTForSequenceClassification, OPTModel, PLBartForCausalLM, PLBartForConditionalGeneration, PLBartForSequenceClassification, PLBartModel, PeftModelForCausalLM, PeftModelForSeq2SeqLM, PegasusForCausalLM, PegasusForConditionalGeneration, PegasusModel, Qwen2ForCausalLM, Qwen2ForSequenceClassification, Qwen2ForTokenClassification, Qwen2Model, Qwen2MoeForCausalLM, Qwen2MoeForSequenceClassification, Qwen2MoeForTokenClassification, Qwen2MoeModel, ResNetBackbone, ResNetForImageClassification, ResNetModel, RobertaForCausalLM, RobertaForMaskedLM, RobertaForMultipleChoice, RobertaForQuestionAnswering, RobertaForSequenceClassification, RobertaForTokenClassification, RobertaModel, SegformerForImageClassification, SegformerForSemanticSegmentation, SegformerModel, Speech2Text2Decoder, Speech2Text2ForCausalLM, Speech2TextForConditionalGeneration, Speech2TextModel, SwinBackbone, SwinForImageClassification, SwinForMaskedImageModeling, SwinModel, T5ForConditionalGeneration, T5ForQuestionAnswering, T5ForSequenceClassification, T5ForTokenClassification, T5Model, TrOCRDecoder, TrOCRForCausalLM, ViTForImageClassification, ViTForMaskedImageModeling, ViTModel, Wav2Vec2ForCTC, Wav2Vec2ForMaskedLM, Wav2Vec2ForPreTraining, Wav2Vec2ForSequenceClassification, Wav2Vec2Model, XGLMForCausalLM, XGLMModel)', 'google/mobilenet_v2_1.0_224 batch=8 (NotImplementedError: Model MobileNetV2ForImageClassification is not supported yet, supported models: AlbertForMaskedLM, AlbertForMultipleChoice, AlbertForPreTraining, AlbertForQuestionAnswering, AlbertForSequenceClassification, AlbertForTokenClassification, AlbertModel, AltCLIPModel, AltCLIPTextModel, AltCLIPVisionModel, BartForCausalLM, BartForConditionalGeneration, BartForQuestionAnswering, BartForSequenceClassification, BartModel, BertForMaskedLM, BertForMultipleChoice, BertForNextSentencePrediction, BertForPreTraining, BertForQuestionAnswering, BertForSequenceClassification, BertForTokenClassification, BertLMHeadModel, BertModel, BlenderbotForCausalLM, BlenderbotForConditionalGeneration, BlenderbotModel, BlenderbotSmallForCausalLM, BlenderbotSmallForConditionalGeneration, BlenderbotSmallModel, BloomForCausalLM, BloomForQuestionAnswering, BloomForSequenceClassification, BloomForTokenClassification, BloomModel, CLIPForImageClassification, CLIPModel, CLIPTextModel, CLIPTextModelWithProjection, CLIPVisionModel, CLIPVisionModelWithProjection, CohereForCausalLM, CohereModel, ConvNextBackbone, ConvNextForImageClassification, ConvNextModel, DebertaForMaskedLM, DebertaForQuestionAnswering, DebertaForSequenceClassification, DebertaForTokenClassification, DebertaModel, DebertaV2ForMaskedLM, DebertaV2ForMultipleChoice, DebertaV2ForQuestionAnswering, DebertaV2ForSequenceClassification, DebertaV2ForTokenClassification, DebertaV2Model, Dinov2Backbone, Dinov2ForImageClassification, Dinov2Model, DistilBertForMaskedLM, DistilBertForMultipleChoice, DistilBertForQuestionAnswering, DistilBertForSequenceClassification, DistilBertForTokenClassification, DistilBertModel, DonutSwinModel, ElectraForCausalLM, ElectraForMaskedLM, ElectraForMultipleChoice, ElectraForPreTraining, ElectraForQuestionAnswering, ElectraForSequenceClassification, ElectraForTokenClassification, ElectraModel, GPT2DoubleHeadsModel, GPT2ForQuestionAnswering, GPT2ForSequenceClassification, GPT2ForTokenClassification, GPT2LMHeadModel, GPT2Model, GPTJForCausalLM, GPTJForQuestionAnswering, GPTJForSequenceClassification, GPTJModel, GPTNeoForCausalLM, GPTNeoForQuestionAnswering, GPTNeoForSequenceClassification, GPTNeoForTokenClassification, GPTNeoModel, GitVisionModel, HieraBackbone, HieraForImageClassification, HieraForPreTraining, HieraModel, HubertForCTC, HubertForSequenceClassification, HubertModel, LayoutLMForMaskedLM, LayoutLMForQuestionAnswering, LayoutLMForSequenceClassification, LayoutLMForTokenClassification, LayoutLMModel, LlamaForCausalLM, LlamaForQuestionAnswering, LlamaForSequenceClassification, LlamaForTokenClassification, LlamaModel, LxmertForPreTraining, LxmertForQuestionAnswering, LxmertModel, M2M100ForConditionalGeneration, M2M100Model, MBartForCausalLM, MBartForConditionalGeneration, MBartForQuestionAnswering, MBartForSequenceClassification, MBartModel, MT5ForConditionalGeneration, MT5ForQuestionAnswering, MT5ForSequenceClassification, MT5ForTokenClassification, MT5Model, MarianForCausalLM, MarianMTModel, MarianModel, MegatronBertForCausalLM, MegatronBertForMaskedLM, MegatronBertForMultipleChoice, MegatronBertForNextSentencePrediction, MegatronBertForPreTraining, MegatronBertForQuestionAnswering, MegatronBertForSequenceClassification, MegatronBertForTokenClassification, MegatronBertModel, MistralForCausalLM, MistralForSequenceClassification, MistralForTokenClassification, MistralModel, MixtralForCausalLM, MixtralForSequenceClassification, MixtralForTokenClassification, MixtralModel, MobileBertForMaskedLM, MobileBertForMultipleChoice, MobileBertForNextSentencePrediction, MobileBertForPreTraining, MobileBertForQuestionAnswering, MobileBertForSequenceClassification, MobileBertForTokenClassification, MobileBertModel, NezhaForMaskedLM, NezhaForMultipleChoice, NezhaForNextSentencePrediction, NezhaForPreTraining, NezhaForQuestionAnswering, NezhaForSequenceClassification, NezhaForTokenClassification, NezhaModel, OPTForCausalLM, OPTForQuestionAnswering, OPTForSequenceClassification, OPTModel, PLBartForCausalLM, PLBartForConditionalGeneration, PLBartForSequenceClassification, PLBartModel, PeftModelForCausalLM, PeftModelForSeq2SeqLM, PegasusForCausalLM, PegasusForConditionalGeneration, PegasusModel, Qwen2ForCausalLM, Qwen2ForSequenceClassification, Qwen2ForTokenClassification, Qwen2Model, Qwen2MoeForCausalLM, Qwen2MoeForSequenceClassification, Qwen2MoeForTokenClassification, Qwen2MoeModel, ResNetBackbone, ResNetForImageClassification, ResNetModel, RobertaForCausalLM, RobertaForMaskedLM, RobertaForMultipleChoice, RobertaForQuestionAnswering, RobertaForSequenceClassification, RobertaForTokenClassification, RobertaModel, SegformerForImageClassification, SegformerForSemanticSegmentation, SegformerModel, Speech2Text2Decoder, Speech2Text2ForCausalLM, Speech2TextForConditionalGeneration, Speech2TextModel, SwinBackbone, SwinForImageClassification, SwinForMaskedImageModeling, SwinModel, T5ForConditionalGeneration, T5ForQuestionAnswering, T5ForSequenceClassification, T5ForTokenClassification, T5Model, TrOCRDecoder, TrOCRForCausalLM, ViTForImageClassification, ViTForMaskedImageModeling, ViTModel, Wav2Vec2ForCTC, Wav2Vec2ForMaskedLM, Wav2Vec2ForPreTraining, Wav2Vec2ForSequenceClassification, Wav2Vec2Model, XGLMForCausalLM, XGLMModel)', 'google/mobilenet_v2_1.0_224 batch=16 (NotImplementedError: Model MobileNetV2ForImageClassification is not supported yet, supported models: AlbertForMaskedLM, AlbertForMultipleChoice, AlbertForPreTraining, AlbertForQuestionAnswering, AlbertForSequenceClassification, AlbertForTokenClassification, AlbertModel, AltCLIPModel, AltCLIPTextModel, AltCLIPVisionModel, BartForCausalLM, BartForConditionalGeneration, BartForQuestionAnswering, BartForSequenceClassification, BartModel, BertForMaskedLM, BertForMultipleChoice, BertForNextSentencePrediction, BertForPreTraining, BertForQuestionAnswering, BertForSequenceClassification, BertForTokenClassification, BertLMHeadModel, BertModel, BlenderbotForCausalLM, BlenderbotForConditionalGeneration, BlenderbotModel, BlenderbotSmallForCausalLM, BlenderbotSmallForConditionalGeneration, BlenderbotSmallModel, BloomForCausalLM, BloomForQuestionAnswering, BloomForSequenceClassification, BloomForTokenClassification, BloomModel, CLIPForImageClassification, CLIPModel, CLIPTextModel, CLIPTextModelWithProjection, CLIPVisionModel, CLIPVisionModelWithProjection, CohereForCausalLM, CohereModel, ConvNextBackbone, ConvNextForImageClassification, ConvNextModel, DebertaForMaskedLM, DebertaForQuestionAnswering, DebertaForSequenceClassification, DebertaForTokenClassification, DebertaModel, DebertaV2ForMaskedLM, DebertaV2ForMultipleChoice, DebertaV2ForQuestionAnswering, DebertaV2ForSequenceClassification, DebertaV2ForTokenClassification, DebertaV2Model, Dinov2Backbone, Dinov2ForImageClassification, Dinov2Model, DistilBertForMaskedLM, DistilBertForMultipleChoice, DistilBertForQuestionAnswering, DistilBertForSequenceClassification, DistilBertForTokenClassification, DistilBertModel, DonutSwinModel, ElectraForCausalLM, ElectraForMaskedLM, ElectraForMultipleChoice, ElectraForPreTraining, ElectraForQuestionAnswering, ElectraForSequenceClassification, ElectraForTokenClassification, ElectraModel, GPT2DoubleHeadsModel, GPT2ForQuestionAnswering, GPT2ForSequenceClassification, GPT2ForTokenClassification, GPT2LMHeadModel, GPT2Model, GPTJForCausalLM, GPTJForQuestionAnswering, GPTJForSequenceClassification, GPTJModel, GPTNeoForCausalLM, GPTNeoForQuestionAnswering, GPTNeoForSequenceClassification, GPTNeoForTokenClassification, GPTNeoModel, GitVisionModel, HieraBackbone, HieraForImageClassification, HieraForPreTraining, HieraModel, HubertForCTC, HubertForSequenceClassification, HubertModel, LayoutLMForMaskedLM, LayoutLMForQuestionAnswering, LayoutLMForSequenceClassification, LayoutLMForTokenClassification, LayoutLMModel, LlamaForCausalLM, LlamaForQuestionAnswering, LlamaForSequenceClassification, LlamaForTokenClassification, LlamaModel, LxmertForPreTraining, LxmertForQuestionAnswering, LxmertModel, M2M100ForConditionalGeneration, M2M100Model, MBartForCausalLM, MBartForConditionalGeneration, MBartForQuestionAnswering, MBartForSequenceClassification, MBartModel, MT5ForConditionalGeneration, MT5ForQuestionAnswering, MT5ForSequenceClassification, MT5ForTokenClassification, MT5Model, MarianForCausalLM, MarianMTModel, MarianModel, MegatronBertForCausalLM, MegatronBertForMaskedLM, MegatronBertForMultipleChoice, MegatronBertForNextSentencePrediction, MegatronBertForPreTraining, MegatronBertForQuestionAnswering, MegatronBertForSequenceClassification, MegatronBertForTokenClassification, MegatronBertModel, MistralForCausalLM, MistralForSequenceClassification, MistralForTokenClassification, MistralModel, MixtralForCausalLM, MixtralForSequenceClassification, MixtralForTokenClassification, MixtralModel, MobileBertForMaskedLM, MobileBertForMultipleChoice, MobileBertForNextSentencePrediction, MobileBertForPreTraining, MobileBertForQuestionAnswering, MobileBertForSequenceClassification, MobileBertForTokenClassification, MobileBertModel, NezhaForMaskedLM, NezhaForMultipleChoice, NezhaForNextSentencePrediction, NezhaForPreTraining, NezhaForQuestionAnswering, NezhaForSequenceClassification, NezhaForTokenClassification, NezhaModel, OPTForCausalLM, OPTForQuestionAnswering, OPTForSequenceClassification, OPTModel, PLBartForCausalLM, PLBartForConditionalGeneration, PLBartForSequenceClassification, PLBartModel, PeftModelForCausalLM, PeftModelForSeq2SeqLM, PegasusForCausalLM, PegasusForConditionalGeneration, PegasusModel, Qwen2ForCausalLM, Qwen2ForSequenceClassification, Qwen2ForTokenClassification, Qwen2Model, Qwen2MoeForCausalLM, Qwen2MoeForSequenceClassification, Qwen2MoeForTokenClassification, Qwen2MoeModel, ResNetBackbone, ResNetForImageClassification, ResNetModel, RobertaForCausalLM, RobertaForMaskedLM, RobertaForMultipleChoice, RobertaForQuestionAnswering, RobertaForSequenceClassification, RobertaForTokenClassification, RobertaModel, SegformerForImageClassification, SegformerForSemanticSegmentation, SegformerModel, Speech2Text2Decoder, Speech2Text2ForCausalLM, Speech2TextForConditionalGeneration, Speech2TextModel, SwinBackbone, SwinForImageClassification, SwinForMaskedImageModeling, SwinModel, T5ForConditionalGeneration, T5ForQuestionAnswering, T5ForSequenceClassification, T5ForTokenClassification, T5Model, TrOCRDecoder, TrOCRForCausalLM, ViTForImageClassification, ViTForMaskedImageModeling, ViTModel, Wav2Vec2ForCTC, Wav2Vec2ForMaskedLM, Wav2Vec2ForPreTraining, Wav2Vec2ForSequenceClassification, Wav2Vec2Model, XGLMForCausalLM, XGLMModel)', 'google/mobilenet_v2_1.0_224 batch=32 (NotImplementedError: Model MobileNetV2ForImageClassification is not supported yet, supported models: AlbertForMaskedLM, AlbertForMultipleChoice, AlbertForPreTraining, AlbertForQuestionAnswering, AlbertForSequenceClassification, AlbertForTokenClassification, AlbertModel, AltCLIPModel, AltCLIPTextModel, AltCLIPVisionModel, BartForCausalLM, BartForConditionalGeneration, BartForQuestionAnswering, BartForSequenceClassification, BartModel, BertForMaskedLM, BertForMultipleChoice, BertForNextSentencePrediction, BertForPreTraining, BertForQuestionAnswering, BertForSequenceClassification, BertForTokenClassification, BertLMHeadModel, BertModel, BlenderbotForCausalLM, BlenderbotForConditionalGeneration, BlenderbotModel, BlenderbotSmallForCausalLM, BlenderbotSmallForConditionalGeneration, BlenderbotSmallModel, BloomForCausalLM, BloomForQuestionAnswering, BloomForSequenceClassification, BloomForTokenClassification, BloomModel, CLIPForImageClassification, CLIPModel, CLIPTextModel, CLIPTextModelWithProjection, CLIPVisionModel, CLIPVisionModelWithProjection, CohereForCausalLM, CohereModel, ConvNextBackbone, ConvNextForImageClassification, ConvNextModel, DebertaForMaskedLM, DebertaForQuestionAnswering, DebertaForSequenceClassification, DebertaForTokenClassification, DebertaModel, DebertaV2ForMaskedLM, DebertaV2ForMultipleChoice, DebertaV2ForQuestionAnswering, DebertaV2ForSequenceClassification, DebertaV2ForTokenClassification, DebertaV2Model, Dinov2Backbone, Dinov2ForImageClassification, Dinov2Model, DistilBertForMaskedLM, DistilBertForMultipleChoice, DistilBertForQuestionAnswering, DistilBertForSequenceClassification, DistilBertForTokenClassification, DistilBertModel, DonutSwinModel, ElectraForCausalLM, ElectraForMaskedLM, ElectraForMultipleChoice, ElectraForPreTraining, ElectraForQuestionAnswering, ElectraForSequenceClassification, ElectraForTokenClassification, ElectraModel, GPT2DoubleHeadsModel, GPT2ForQuestionAnswering, GPT2ForSequenceClassification, GPT2ForTokenClassification, GPT2LMHeadModel, GPT2Model, GPTJForCausalLM, GPTJForQuestionAnswering, GPTJForSequenceClassification, GPTJModel, GPTNeoForCausalLM, GPTNeoForQuestionAnswering, GPTNeoForSequenceClassification, GPTNeoForTokenClassification, GPTNeoModel, GitVisionModel, HieraBackbone, HieraForImageClassification, HieraForPreTraining, HieraModel, HubertForCTC, HubertForSequenceClassification, HubertModel, LayoutLMForMaskedLM, LayoutLMForQuestionAnswering, LayoutLMForSequenceClassification, LayoutLMForTokenClassification, LayoutLMModel, LlamaForCausalLM, LlamaForQuestionAnswering, LlamaForSequenceClassification, LlamaForTokenClassification, LlamaModel, LxmertForPreTraining, LxmertForQuestionAnswering, LxmertModel, M2M100ForConditionalGeneration, M2M100Model, MBartForCausalLM, MBartForConditionalGeneration, MBartForQuestionAnswering, MBartForSequenceClassification, MBartModel, MT5ForConditionalGeneration, MT5ForQuestionAnswering, MT5ForSequenceClassification, MT5ForTokenClassification, MT5Model, MarianForCausalLM, MarianMTModel, MarianModel, MegatronBertForCausalLM, MegatronBertForMaskedLM, MegatronBertForMultipleChoice, MegatronBertForNextSentencePrediction, MegatronBertForPreTraining, MegatronBertForQuestionAnswering, MegatronBertForSequenceClassification, MegatronBertForTokenClassification, MegatronBertModel, MistralForCausalLM, MistralForSequenceClassification, MistralForTokenClassification, MistralModel, MixtralForCausalLM, MixtralForSequenceClassification, MixtralForTokenClassification, MixtralModel, MobileBertForMaskedLM, MobileBertForMultipleChoice, MobileBertForNextSentencePrediction, MobileBertForPreTraining, MobileBertForQuestionAnswering, MobileBertForSequenceClassification, MobileBertForTokenClassification, MobileBertModel, NezhaForMaskedLM, NezhaForMultipleChoice, NezhaForNextSentencePrediction, NezhaForPreTraining, NezhaForQuestionAnswering, NezhaForSequenceClassification, NezhaForTokenClassification, NezhaModel, OPTForCausalLM, OPTForQuestionAnswering, OPTForSequenceClassification, OPTModel, PLBartForCausalLM, PLBartForConditionalGeneration, PLBartForSequenceClassification, PLBartModel, PeftModelForCausalLM, PeftModelForSeq2SeqLM, PegasusForCausalLM, PegasusForConditionalGeneration, PegasusModel, Qwen2ForCausalLM, Qwen2ForSequenceClassification, Qwen2ForTokenClassification, Qwen2Model, Qwen2MoeForCausalLM, Qwen2MoeForSequenceClassification, Qwen2MoeForTokenClassification, Qwen2MoeModel, ResNetBackbone, ResNetForImageClassification, ResNetModel, RobertaForCausalLM, RobertaForMaskedLM, RobertaForMultipleChoice, RobertaForQuestionAnswering, RobertaForSequenceClassification, RobertaForTokenClassification, RobertaModel, SegformerForImageClassification, SegformerForSemanticSegmentation, SegformerModel, Speech2Text2Decoder, Speech2Text2ForCausalLM, Speech2TextForConditionalGeneration, Speech2TextModel, SwinBackbone, SwinForImageClassification, SwinForMaskedImageModeling, SwinModel, T5ForConditionalGeneration, T5ForQuestionAnswering, T5ForSequenceClassification, T5ForTokenClassification, T5Model, TrOCRDecoder, TrOCRForCausalLM, ViTForImageClassification, ViTForMaskedImageModeling, ViTModel, Wav2Vec2ForCTC, Wav2Vec2ForMaskedLM, Wav2Vec2ForPreTraining, Wav2Vec2ForSequenceClassification, Wav2Vec2Model, XGLMForCausalLM, XGLMModel)', 'google/mobilenet_v2_1.0_224 batch=64 (NotImplementedError: Model MobileNetV2ForImageClassification is not supported yet, supported models: AlbertForMaskedLM, AlbertForMultipleChoice, AlbertForPreTraining, AlbertForQuestionAnswering, AlbertForSequenceClassification, AlbertForTokenClassification, AlbertModel, AltCLIPModel, AltCLIPTextModel, AltCLIPVisionModel, BartForCausalLM, BartForConditionalGeneration, BartForQuestionAnswering, BartForSequenceClassification, BartModel, BertForMaskedLM, BertForMultipleChoice, BertForNextSentencePrediction, BertForPreTraining, BertForQuestionAnswering, BertForSequenceClassification, BertForTokenClassification, BertLMHeadModel, BertModel, BlenderbotForCausalLM, BlenderbotForConditionalGeneration, BlenderbotModel, BlenderbotSmallForCausalLM, BlenderbotSmallForConditionalGeneration, BlenderbotSmallModel, BloomForCausalLM, BloomForQuestionAnswering, BloomForSequenceClassification, BloomForTokenClassification, BloomModel, CLIPForImageClassification, CLIPModel, CLIPTextModel, CLIPTextModelWithProjection, CLIPVisionModel, CLIPVisionModelWithProjection, CohereForCausalLM, CohereModel, ConvNextBackbone, ConvNextForImageClassification, ConvNextModel, DebertaForMaskedLM, DebertaForQuestionAnswering, DebertaForSequenceClassification, DebertaForTokenClassification, DebertaModel, DebertaV2ForMaskedLM, DebertaV2ForMultipleChoice, DebertaV2ForQuestionAnswering, DebertaV2ForSequenceClassification, DebertaV2ForTokenClassification, DebertaV2Model, Dinov2Backbone, Dinov2ForImageClassification, Dinov2Model, DistilBertForMaskedLM, DistilBertForMultipleChoice, DistilBertForQuestionAnswering, DistilBertForSequenceClassification, DistilBertForTokenClassification, DistilBertModel, DonutSwinModel, ElectraForCausalLM, ElectraForMaskedLM, ElectraForMultipleChoice, ElectraForPreTraining, ElectraForQuestionAnswering, ElectraForSequenceClassification, ElectraForTokenClassification, ElectraModel, GPT2DoubleHeadsModel, GPT2ForQuestionAnswering, GPT2ForSequenceClassification, GPT2ForTokenClassification, GPT2LMHeadModel, GPT2Model, GPTJForCausalLM, GPTJForQuestionAnswering, GPTJForSequenceClassification, GPTJModel, GPTNeoForCausalLM, GPTNeoForQuestionAnswering, GPTNeoForSequenceClassification, GPTNeoForTokenClassification, GPTNeoModel, GitVisionModel, HieraBackbone, HieraForImageClassification, HieraForPreTraining, HieraModel, HubertForCTC, HubertForSequenceClassification, HubertModel, LayoutLMForMaskedLM, LayoutLMForQuestionAnswering, LayoutLMForSequenceClassification, LayoutLMForTokenClassification, LayoutLMModel, LlamaForCausalLM, LlamaForQuestionAnswering, LlamaForSequenceClassification, LlamaForTokenClassification, LlamaModel, LxmertForPreTraining, LxmertForQuestionAnswering, LxmertModel, M2M100ForConditionalGeneration, M2M100Model, MBartForCausalLM, MBartForConditionalGeneration, MBartForQuestionAnswering, MBartForSequenceClassification, MBartModel, MT5ForConditionalGeneration, MT5ForQuestionAnswering, MT5ForSequenceClassification, MT5ForTokenClassification, MT5Model, MarianForCausalLM, MarianMTModel, MarianModel, MegatronBertForCausalLM, MegatronBertForMaskedLM, MegatronBertForMultipleChoice, MegatronBertForNextSentencePrediction, MegatronBertForPreTraining, MegatronBertForQuestionAnswering, MegatronBertForSequenceClassification, MegatronBertForTokenClassification, MegatronBertModel, MistralForCausalLM, MistralForSequenceClassification, MistralForTokenClassification, MistralModel, MixtralForCausalLM, MixtralForSequenceClassification, MixtralForTokenClassification, MixtralModel, MobileBertForMaskedLM, MobileBertForMultipleChoice, MobileBertForNextSentencePrediction, MobileBertForPreTraining, MobileBertForQuestionAnswering, MobileBertForSequenceClassification, MobileBertForTokenClassification, MobileBertModel, NezhaForMaskedLM, NezhaForMultipleChoice, NezhaForNextSentencePrediction, NezhaForPreTraining, NezhaForQuestionAnswering, NezhaForSequenceClassification, NezhaForTokenClassification, NezhaModel, OPTForCausalLM, OPTForQuestionAnswering, OPTForSequenceClassification, OPTModel, PLBartForCausalLM, PLBartForConditionalGeneration, PLBartForSequenceClassification, PLBartModel, PeftModelForCausalLM, PeftModelForSeq2SeqLM, PegasusForCausalLM, PegasusForConditionalGeneration, PegasusModel, Qwen2ForCausalLM, Qwen2ForSequenceClassification, Qwen2ForTokenClassification, Qwen2Model, Qwen2MoeForCausalLM, Qwen2MoeForSequenceClassification, Qwen2MoeForTokenClassification, Qwen2MoeModel, ResNetBackbone, ResNetForImageClassification, ResNetModel, RobertaForCausalLM, RobertaForMaskedLM, RobertaForMultipleChoice, RobertaForQuestionAnswering, RobertaForSequenceClassification, RobertaForTokenClassification, RobertaModel, SegformerForImageClassification, SegformerForSemanticSegmentation, SegformerModel, Speech2Text2Decoder, Speech2Text2ForCausalLM, Speech2TextForConditionalGeneration, Speech2TextModel, SwinBackbone, SwinForImageClassification, SwinForMaskedImageModeling, SwinModel, T5ForConditionalGeneration, T5ForQuestionAnswering, T5ForSequenceClassification, T5ForTokenClassification, T5Model, TrOCRDecoder, TrOCRForCausalLM, ViTForImageClassification, ViTForMaskedImageModeling, ViTModel, Wav2Vec2ForCTC, Wav2Vec2ForMaskedLM, Wav2Vec2ForPreTraining, Wav2Vec2ForSequenceClassification, Wav2Vec2Model, XGLMForCausalLM, XGLMModel)', 'google/mobilenet_v2_1.0_224 batch=128 (NotImplementedError: Model MobileNetV2ForImageClassification is not supported yet, supported models: AlbertForMaskedLM, AlbertForMultipleChoice, AlbertForPreTraining, AlbertForQuestionAnswering, AlbertForSequenceClassification, AlbertForTokenClassification, AlbertModel, AltCLIPModel, AltCLIPTextModel, AltCLIPVisionModel, BartForCausalLM, BartForConditionalGeneration, BartForQuestionAnswering, BartForSequenceClassification, BartModel, BertForMaskedLM, BertForMultipleChoice, BertForNextSentencePrediction, BertForPreTraining, BertForQuestionAnswering, BertForSequenceClassification, BertForTokenClassification, BertLMHeadModel, BertModel, BlenderbotForCausalLM, BlenderbotForConditionalGeneration, BlenderbotModel, BlenderbotSmallForCausalLM, BlenderbotSmallForConditionalGeneration, BlenderbotSmallModel, BloomForCausalLM, BloomForQuestionAnswering, BloomForSequenceClassification, BloomForTokenClassification, BloomModel, CLIPForImageClassification, CLIPModel, CLIPTextModel, CLIPTextModelWithProjection, CLIPVisionModel, CLIPVisionModelWithProjection, CohereForCausalLM, CohereModel, ConvNextBackbone, ConvNextForImageClassification, ConvNextModel, DebertaForMaskedLM, DebertaForQuestionAnswering, DebertaForSequenceClassification, DebertaForTokenClassification, DebertaModel, DebertaV2ForMaskedLM, DebertaV2ForMultipleChoice, DebertaV2ForQuestionAnswering, DebertaV2ForSequenceClassification, DebertaV2ForTokenClassification, DebertaV2Model, Dinov2Backbone, Dinov2ForImageClassification, Dinov2Model, DistilBertForMaskedLM, DistilBertForMultipleChoice, DistilBertForQuestionAnswering, DistilBertForSequenceClassification, DistilBertForTokenClassification, DistilBertModel, DonutSwinModel, ElectraForCausalLM, ElectraForMaskedLM, ElectraForMultipleChoice, ElectraForPreTraining, ElectraForQuestionAnswering, ElectraForSequenceClassification, ElectraForTokenClassification, ElectraModel, GPT2DoubleHeadsModel, GPT2ForQuestionAnswering, GPT2ForSequenceClassification, GPT2ForTokenClassification, GPT2LMHeadModel, GPT2Model, GPTJForCausalLM, GPTJForQuestionAnswering, GPTJForSequenceClassification, GPTJModel, GPTNeoForCausalLM, GPTNeoForQuestionAnswering, GPTNeoForSequenceClassification, GPTNeoForTokenClassification, GPTNeoModel, GitVisionModel, HieraBackbone, HieraForImageClassification, HieraForPreTraining, HieraModel, HubertForCTC, HubertForSequenceClassification, HubertModel, LayoutLMForMaskedLM, LayoutLMForQuestionAnswering, LayoutLMForSequenceClassification, LayoutLMForTokenClassification, LayoutLMModel, LlamaForCausalLM, LlamaForQuestionAnswering, LlamaForSequenceClassification, LlamaForTokenClassification, LlamaModel, LxmertForPreTraining, LxmertForQuestionAnswering, LxmertModel, M2M100ForConditionalGeneration, M2M100Model, MBartForCausalLM, MBartForConditionalGeneration, MBartForQuestionAnswering, MBartForSequenceClassification, MBartModel, MT5ForConditionalGeneration, MT5ForQuestionAnswering, MT5ForSequenceClassification, MT5ForTokenClassification, MT5Model, MarianForCausalLM, MarianMTModel, MarianModel, MegatronBertForCausalLM, MegatronBertForMaskedLM, MegatronBertForMultipleChoice, MegatronBertForNextSentencePrediction, MegatronBertForPreTraining, MegatronBertForQuestionAnswering, MegatronBertForSequenceClassification, MegatronBertForTokenClassification, MegatronBertModel, MistralForCausalLM, MistralForSequenceClassification, MistralForTokenClassification, MistralModel, MixtralForCausalLM, MixtralForSequenceClassification, MixtralForTokenClassification, MixtralModel, MobileBertForMaskedLM, MobileBertForMultipleChoice, MobileBertForNextSentencePrediction, MobileBertForPreTraining, MobileBertForQuestionAnswering, MobileBertForSequenceClassification, MobileBertForTokenClassification, MobileBertModel, NezhaForMaskedLM, NezhaForMultipleChoice, NezhaForNextSentencePrediction, NezhaForPreTraining, NezhaForQuestionAnswering, NezhaForSequenceClassification, NezhaForTokenClassification, NezhaModel, OPTForCausalLM, OPTForQuestionAnswering, OPTForSequenceClassification, OPTModel, PLBartForCausalLM, PLBartForConditionalGeneration, PLBartForSequenceClassification, PLBartModel, PeftModelForCausalLM, PeftModelForSeq2SeqLM, PegasusForCausalLM, PegasusForConditionalGeneration, PegasusModel, Qwen2ForCausalLM, Qwen2ForSequenceClassification, Qwen2ForTokenClassification, Qwen2Model, Qwen2MoeForCausalLM, Qwen2MoeForSequenceClassification, Qwen2MoeForTokenClassification, Qwen2MoeModel, ResNetBackbone, ResNetForImageClassification, ResNetModel, RobertaForCausalLM, RobertaForMaskedLM, RobertaForMultipleChoice, RobertaForQuestionAnswering, RobertaForSequenceClassification, RobertaForTokenClassification, RobertaModel, SegformerForImageClassification, SegformerForSemanticSegmentation, SegformerModel, Speech2Text2Decoder, Speech2Text2ForCausalLM, Speech2TextForConditionalGeneration, Speech2TextModel, SwinBackbone, SwinForImageClassification, SwinForMaskedImageModeling, SwinModel, T5ForConditionalGeneration, T5ForQuestionAnswering, T5ForSequenceClassification, T5ForTokenClassification, T5Model, TrOCRDecoder, TrOCRForCausalLM, ViTForImageClassification, ViTForMaskedImageModeling, ViTModel, Wav2Vec2ForCTC, Wav2Vec2ForMaskedLM, Wav2Vec2ForPreTraining, Wav2Vec2ForSequenceClassification, Wav2Vec2Model, XGLMForCausalLM, XGLMModel)', 'google/mobilenet_v2_1.0_224 batch=1 (NotImplementedError: Model MobileNetV2ForImageClassification is not supported yet, supported models: AlbertForMaskedLM, AlbertForMultipleChoice, AlbertForPreTraining, AlbertForQuestionAnswering, AlbertForSequenceClassification, AlbertForTokenClassification, AlbertModel, AltCLIPModel, AltCLIPTextModel, AltCLIPVisionModel, BartForCausalLM, BartForConditionalGeneration, BartForQuestionAnswering, BartForSequenceClassification, BartModel, BertForMaskedLM, BertForMultipleChoice, BertForNextSentencePrediction, BertForPreTraining, BertForQuestionAnswering, BertForSequenceClassification, BertForTokenClassification, BertLMHeadModel, BertModel, BlenderbotForCausalLM, BlenderbotForConditionalGeneration, BlenderbotModel, BlenderbotSmallForCausalLM, BlenderbotSmallForConditionalGeneration, BlenderbotSmallModel, BloomForCausalLM, BloomForQuestionAnswering, BloomForSequenceClassification, BloomForTokenClassification, BloomModel, CLIPForImageClassification, CLIPModel, CLIPTextModel, CLIPTextModelWithProjection, CLIPVisionModel, CLIPVisionModelWithProjection, CohereForCausalLM, CohereModel, ConvNextBackbone, ConvNextForImageClassification, ConvNextModel, DebertaForMaskedLM, DebertaForQuestionAnswering, DebertaForSequenceClassification, DebertaForTokenClassification, DebertaModel, DebertaV2ForMaskedLM, DebertaV2ForMultipleChoice, DebertaV2ForQuestionAnswering, DebertaV2ForSequenceClassification, DebertaV2ForTokenClassification, DebertaV2Model, Dinov2Backbone, Dinov2ForImageClassification, Dinov2Model, DistilBertForMaskedLM, DistilBertForMultipleChoice, DistilBertForQuestionAnswering, DistilBertForSequenceClassification, DistilBertForTokenClassification, DistilBertModel, DonutSwinModel, ElectraForCausalLM, ElectraForMaskedLM, ElectraForMultipleChoice, ElectraForPreTraining, ElectraForQuestionAnswering, ElectraForSequenceClassification, ElectraForTokenClassification, ElectraModel, GPT2DoubleHeadsModel, GPT2ForQuestionAnswering, GPT2ForSequenceClassification, GPT2ForTokenClassification, GPT2LMHeadModel, GPT2Model, GPTJForCausalLM, GPTJForQuestionAnswering, GPTJForSequenceClassification, GPTJModel, GPTNeoForCausalLM, GPTNeoForQuestionAnswering, GPTNeoForSequenceClassification, GPTNeoForTokenClassification, GPTNeoModel, GitVisionModel, HieraBackbone, HieraForImageClassification, HieraForPreTraining, HieraModel, HubertForCTC, HubertForSequenceClassification, HubertModel, LayoutLMForMaskedLM, LayoutLMForQuestionAnswering, LayoutLMForSequenceClassification, LayoutLMForTokenClassification, LayoutLMModel, LlamaForCausalLM, LlamaForQuestionAnswering, LlamaForSequenceClassification, LlamaForTokenClassification, LlamaModel, LxmertForPreTraining, LxmertForQuestionAnswering, LxmertModel, M2M100ForConditionalGeneration, M2M100Model, MBartForCausalLM, MBartForConditionalGeneration, MBartForQuestionAnswering, MBartForSequenceClassification, MBartModel, MT5ForConditionalGeneration, MT5ForQuestionAnswering, MT5ForSequenceClassification, MT5ForTokenClassification, MT5Model, MarianForCausalLM, MarianMTModel, MarianModel, MegatronBertForCausalLM, MegatronBertForMaskedLM, MegatronBertForMultipleChoice, MegatronBertForNextSentencePrediction, MegatronBertForPreTraining, MegatronBertForQuestionAnswering, MegatronBertForSequenceClassification, MegatronBertForTokenClassification, MegatronBertModel, MistralForCausalLM, MistralForSequenceClassification, MistralForTokenClassification, MistralModel, MixtralForCausalLM, MixtralForSequenceClassification, MixtralForTokenClassification, MixtralModel, MobileBertForMaskedLM, MobileBertForMultipleChoice, MobileBertForNextSentencePrediction, MobileBertForPreTraining, MobileBertForQuestionAnswering, MobileBertForSequenceClassification, MobileBertForTokenClassification, MobileBertModel, NezhaForMaskedLM, NezhaForMultipleChoice, NezhaForNextSentencePrediction, NezhaForPreTraining, NezhaForQuestionAnswering, NezhaForSequenceClassification, NezhaForTokenClassification, NezhaModel, OPTForCausalLM, OPTForQuestionAnswering, OPTForSequenceClassification, OPTModel, PLBartForCausalLM, PLBartForConditionalGeneration, PLBartForSequenceClassification, PLBartModel, PeftModelForCausalLM, PeftModelForSeq2SeqLM, PegasusForCausalLM, PegasusForConditionalGeneration, PegasusModel, Qwen2ForCausalLM, Qwen2ForSequenceClassification, Qwen2ForTokenClassification, Qwen2Model, Qwen2MoeForCausalLM, Qwen2MoeForSequenceClassification, Qwen2MoeForTokenClassification, Qwen2MoeModel, ResNetBackbone, ResNetForImageClassification, ResNetModel, RobertaForCausalLM, RobertaForMaskedLM, RobertaForMultipleChoice, RobertaForQuestionAnswering, RobertaForSequenceClassification, RobertaForTokenClassification, RobertaModel, SegformerForImageClassification, SegformerForSemanticSegmentation, SegformerModel, Speech2Text2Decoder, Speech2Text2ForCausalLM, Speech2TextForConditionalGeneration, Speech2TextModel, SwinBackbone, SwinForImageClassification, SwinForMaskedImageModeling, SwinModel, T5ForConditionalGeneration, T5ForQuestionAnswering, T5ForSequenceClassification, T5ForTokenClassification, T5Model, TrOCRDecoder, TrOCRForCausalLM, ViTForImageClassification, ViTForMaskedImageModeling, ViTModel, Wav2Vec2ForCTC, Wav2Vec2ForMaskedLM, Wav2Vec2ForPreTraining, Wav2Vec2ForSequenceClassification, Wav2Vec2Model, XGLMForCausalLM, XGLMModel)', 'google/mobilenet_v2_1.0_224 batch=8 (NotImplementedError: Model MobileNetV2ForImageClassification is not supported yet, supported models: AlbertForMaskedLM, AlbertForMultipleChoice, AlbertForPreTraining, AlbertForQuestionAnswering, AlbertForSequenceClassification, AlbertForTokenClassification, AlbertModel, AltCLIPModel, AltCLIPTextModel, AltCLIPVisionModel, BartForCausalLM, BartForConditionalGeneration, BartForQuestionAnswering, BartForSequenceClassification, BartModel, BertForMaskedLM, BertForMultipleChoice, BertForNextSentencePrediction, BertForPreTraining, BertForQuestionAnswering, BertForSequenceClassification, BertForTokenClassification, BertLMHeadModel, BertModel, BlenderbotForCausalLM, BlenderbotForConditionalGeneration, BlenderbotModel, BlenderbotSmallForCausalLM, BlenderbotSmallForConditionalGeneration, BlenderbotSmallModel, BloomForCausalLM, BloomForQuestionAnswering, BloomForSequenceClassification, BloomForTokenClassification, BloomModel, CLIPForImageClassification, CLIPModel, CLIPTextModel, CLIPTextModelWithProjection, CLIPVisionModel, CLIPVisionModelWithProjection, CohereForCausalLM, CohereModel, ConvNextBackbone, ConvNextForImageClassification, ConvNextModel, DebertaForMaskedLM, DebertaForQuestionAnswering, DebertaForSequenceClassification, DebertaForTokenClassification, DebertaModel, DebertaV2ForMaskedLM, DebertaV2ForMultipleChoice, DebertaV2ForQuestionAnswering, DebertaV2ForSequenceClassification, DebertaV2ForTokenClassification, DebertaV2Model, Dinov2Backbone, Dinov2ForImageClassification, Dinov2Model, DistilBertForMaskedLM, DistilBertForMultipleChoice, DistilBertForQuestionAnswering, DistilBertForSequenceClassification, DistilBertForTokenClassification, DistilBertModel, DonutSwinModel, ElectraForCausalLM, ElectraForMaskedLM, ElectraForMultipleChoice, ElectraForPreTraining, ElectraForQuestionAnswering, ElectraForSequenceClassification, ElectraForTokenClassification, ElectraModel, GPT2DoubleHeadsModel, GPT2ForQuestionAnswering, GPT2ForSequenceClassification, GPT2ForTokenClassification, GPT2LMHeadModel, GPT2Model, GPTJForCausalLM, GPTJForQuestionAnswering, GPTJForSequenceClassification, GPTJModel, GPTNeoForCausalLM, GPTNeoForQuestionAnswering, GPTNeoForSequenceClassification, GPTNeoForTokenClassification, GPTNeoModel, GitVisionModel, HieraBackbone, HieraForImageClassification, HieraForPreTraining, HieraModel, HubertForCTC, HubertForSequenceClassification, HubertModel, LayoutLMForMaskedLM, LayoutLMForQuestionAnswering, LayoutLMForSequenceClassification, LayoutLMForTokenClassification, LayoutLMModel, LlamaForCausalLM, LlamaForQuestionAnswering, LlamaForSequenceClassification, LlamaForTokenClassification, LlamaModel, LxmertForPreTraining, LxmertForQuestionAnswering, LxmertModel, M2M100ForConditionalGeneration, M2M100Model, MBartForCausalLM, MBartForConditionalGeneration, MBartForQuestionAnswering, MBartForSequenceClassification, MBartModel, MT5ForConditionalGeneration, MT5ForQuestionAnswering, MT5ForSequenceClassification, MT5ForTokenClassification, MT5Model, MarianForCausalLM, MarianMTModel, MarianModel, MegatronBertForCausalLM, MegatronBertForMaskedLM, MegatronBertForMultipleChoice, MegatronBertForNextSentencePrediction, MegatronBertForPreTraining, MegatronBertForQuestionAnswering, MegatronBertForSequenceClassification, MegatronBertForTokenClassification, MegatronBertModel, MistralForCausalLM, MistralForSequenceClassification, MistralForTokenClassification, MistralModel, MixtralForCausalLM, MixtralForSequenceClassification, MixtralForTokenClassification, MixtralModel, MobileBertForMaskedLM, MobileBertForMultipleChoice, MobileBertForNextSentencePrediction, MobileBertForPreTraining, MobileBertForQuestionAnswering, MobileBertForSequenceClassification, MobileBertForTokenClassification, MobileBertModel, NezhaForMaskedLM, NezhaForMultipleChoice, NezhaForNextSentencePrediction, NezhaForPreTraining, NezhaForQuestionAnswering, NezhaForSequenceClassification, NezhaForTokenClassification, NezhaModel, OPTForCausalLM, OPTForQuestionAnswering, OPTForSequenceClassification, OPTModel, PLBartForCausalLM, PLBartForConditionalGeneration, PLBartForSequenceClassification, PLBartModel, PeftModelForCausalLM, PeftModelForSeq2SeqLM, PegasusForCausalLM, PegasusForConditionalGeneration, PegasusModel, Qwen2ForCausalLM, Qwen2ForSequenceClassification, Qwen2ForTokenClassification, Qwen2Model, Qwen2MoeForCausalLM, Qwen2MoeForSequenceClassification, Qwen2MoeForTokenClassification, Qwen2MoeModel, ResNetBackbone, ResNetForImageClassification, ResNetModel, RobertaForCausalLM, RobertaForMaskedLM, RobertaForMultipleChoice, RobertaForQuestionAnswering, RobertaForSequenceClassification, RobertaForTokenClassification, RobertaModel, SegformerForImageClassification, SegformerForSemanticSegmentation, SegformerModel, Speech2Text2Decoder, Speech2Text2ForCausalLM, Speech2TextForConditionalGeneration, Speech2TextModel, SwinBackbone, SwinForImageClassification, SwinForMaskedImageModeling, SwinModel, T5ForConditionalGeneration, T5ForQuestionAnswering, T5ForSequenceClassification, T5ForTokenClassification, T5Model, TrOCRDecoder, TrOCRForCausalLM, ViTForImageClassification, ViTForMaskedImageModeling, ViTModel, Wav2Vec2ForCTC, Wav2Vec2ForMaskedLM, Wav2Vec2ForPreTraining, Wav2Vec2ForSequenceClassification, Wav2Vec2Model, XGLMForCausalLM, XGLMModel)', 'google/mobilenet_v2_1.0_224 batch=16 (NotImplementedError: Model MobileNetV2ForImageClassification is not supported yet, supported models: AlbertForMaskedLM, AlbertForMultipleChoice, AlbertForPreTraining, AlbertForQuestionAnswering, AlbertForSequenceClassification, AlbertForTokenClassification, AlbertModel, AltCLIPModel, AltCLIPTextModel, AltCLIPVisionModel, BartForCausalLM, BartForConditionalGeneration, BartForQuestionAnswering, BartForSequenceClassification, BartModel, BertForMaskedLM, BertForMultipleChoice, BertForNextSentencePrediction, BertForPreTraining, BertForQuestionAnswering, BertForSequenceClassification, BertForTokenClassification, BertLMHeadModel, BertModel, BlenderbotForCausalLM, BlenderbotForConditionalGeneration, BlenderbotModel, BlenderbotSmallForCausalLM, BlenderbotSmallForConditionalGeneration, BlenderbotSmallModel, BloomForCausalLM, BloomForQuestionAnswering, BloomForSequenceClassification, BloomForTokenClassification, BloomModel, CLIPForImageClassification, CLIPModel, CLIPTextModel, CLIPTextModelWithProjection, CLIPVisionModel, CLIPVisionModelWithProjection, CohereForCausalLM, CohereModel, ConvNextBackbone, ConvNextForImageClassification, ConvNextModel, DebertaForMaskedLM, DebertaForQuestionAnswering, DebertaForSequenceClassification, DebertaForTokenClassification, DebertaModel, DebertaV2ForMaskedLM, DebertaV2ForMultipleChoice, DebertaV2ForQuestionAnswering, DebertaV2ForSequenceClassification, DebertaV2ForTokenClassification, DebertaV2Model, Dinov2Backbone, Dinov2ForImageClassification, Dinov2Model, DistilBertForMaskedLM, DistilBertForMultipleChoice, DistilBertForQuestionAnswering, DistilBertForSequenceClassification, DistilBertForTokenClassification, DistilBertModel, DonutSwinModel, ElectraForCausalLM, ElectraForMaskedLM, ElectraForMultipleChoice, ElectraForPreTraining, ElectraForQuestionAnswering, ElectraForSequenceClassification, ElectraForTokenClassification, ElectraModel, GPT2DoubleHeadsModel, GPT2ForQuestionAnswering, GPT2ForSequenceClassification, GPT2ForTokenClassification, GPT2LMHeadModel, GPT2Model, GPTJForCausalLM, GPTJForQuestionAnswering, GPTJForSequenceClassification, GPTJModel, GPTNeoForCausalLM, GPTNeoForQuestionAnswering, GPTNeoForSequenceClassification, GPTNeoForTokenClassification, GPTNeoModel, GitVisionModel, HieraBackbone, HieraForImageClassification, HieraForPreTraining, HieraModel, HubertForCTC, HubertForSequenceClassification, HubertModel, LayoutLMForMaskedLM, LayoutLMForQuestionAnswering, LayoutLMForSequenceClassification, LayoutLMForTokenClassification, LayoutLMModel, LlamaForCausalLM, LlamaForQuestionAnswering, LlamaForSequenceClassification, LlamaForTokenClassification, LlamaModel, LxmertForPreTraining, LxmertForQuestionAnswering, LxmertModel, M2M100ForConditionalGeneration, M2M100Model, MBartForCausalLM, MBartForConditionalGeneration, MBartForQuestionAnswering, MBartForSequenceClassification, MBartModel, MT5ForConditionalGeneration, MT5ForQuestionAnswering, MT5ForSequenceClassification, MT5ForTokenClassification, MT5Model, MarianForCausalLM, MarianMTModel, MarianModel, MegatronBertForCausalLM, MegatronBertForMaskedLM, MegatronBertForMultipleChoice, MegatronBertForNextSentencePrediction, MegatronBertForPreTraining, MegatronBertForQuestionAnswering, MegatronBertForSequenceClassification, MegatronBertForTokenClassification, MegatronBertModel, MistralForCausalLM, MistralForSequenceClassification, MistralForTokenClassification, MistralModel, MixtralForCausalLM, MixtralForSequenceClassification, MixtralForTokenClassification, MixtralModel, MobileBertForMaskedLM, MobileBertForMultipleChoice, MobileBertForNextSentencePrediction, MobileBertForPreTraining, MobileBertForQuestionAnswering, MobileBertForSequenceClassification, MobileBertForTokenClassification, MobileBertModel, NezhaForMaskedLM, NezhaForMultipleChoice, NezhaForNextSentencePrediction, NezhaForPreTraining, NezhaForQuestionAnswering, NezhaForSequenceClassification, NezhaForTokenClassification, NezhaModel, OPTForCausalLM, OPTForQuestionAnswering, OPTForSequenceClassification, OPTModel, PLBartForCausalLM, PLBartForConditionalGeneration, PLBartForSequenceClassification, PLBartModel, PeftModelForCausalLM, PeftModelForSeq2SeqLM, PegasusForCausalLM, PegasusForConditionalGeneration, PegasusModel, Qwen2ForCausalLM, Qwen2ForSequenceClassification, Qwen2ForTokenClassification, Qwen2Model, Qwen2MoeForCausalLM, Qwen2MoeForSequenceClassification, Qwen2MoeForTokenClassification, Qwen2MoeModel, ResNetBackbone, ResNetForImageClassification, ResNetModel, RobertaForCausalLM, RobertaForMaskedLM, RobertaForMultipleChoice, RobertaForQuestionAnswering, RobertaForSequenceClassification, RobertaForTokenClassification, RobertaModel, SegformerForImageClassification, SegformerForSemanticSegmentation, SegformerModel, Speech2Text2Decoder, Speech2Text2ForCausalLM, Speech2TextForConditionalGeneration, Speech2TextModel, SwinBackbone, SwinForImageClassification, SwinForMaskedImageModeling, SwinModel, T5ForConditionalGeneration, T5ForQuestionAnswering, T5ForSequenceClassification, T5ForTokenClassification, T5Model, TrOCRDecoder, TrOCRForCausalLM, ViTForImageClassification, ViTForMaskedImageModeling, ViTModel, Wav2Vec2ForCTC, Wav2Vec2ForMaskedLM, Wav2Vec2ForPreTraining, Wav2Vec2ForSequenceClassification, Wav2Vec2Model, XGLMForCausalLM, XGLMModel)', 'google/mobilenet_v2_1.0_224 batch=32 (NotImplementedError: Model MobileNetV2ForImageClassification is not supported yet, supported models: AlbertForMaskedLM, AlbertForMultipleChoice, AlbertForPreTraining, AlbertForQuestionAnswering, AlbertForSequenceClassification, AlbertForTokenClassification, AlbertModel, AltCLIPModel, AltCLIPTextModel, AltCLIPVisionModel, BartForCausalLM, BartForConditionalGeneration, BartForQuestionAnswering, BartForSequenceClassification, BartModel, BertForMaskedLM, BertForMultipleChoice, BertForNextSentencePrediction, BertForPreTraining, BertForQuestionAnswering, BertForSequenceClassification, BertForTokenClassification, BertLMHeadModel, BertModel, BlenderbotForCausalLM, BlenderbotForConditionalGeneration, BlenderbotModel, BlenderbotSmallForCausalLM, BlenderbotSmallForConditionalGeneration, BlenderbotSmallModel, BloomForCausalLM, BloomForQuestionAnswering, BloomForSequenceClassification, BloomForTokenClassification, BloomModel, CLIPForImageClassification, CLIPModel, CLIPTextModel, CLIPTextModelWithProjection, CLIPVisionModel, CLIPVisionModelWithProjection, CohereForCausalLM, CohereModel, ConvNextBackbone, ConvNextForImageClassification, ConvNextModel, DebertaForMaskedLM, DebertaForQuestionAnswering, DebertaForSequenceClassification, DebertaForTokenClassification, DebertaModel, DebertaV2ForMaskedLM, DebertaV2ForMultipleChoice, DebertaV2ForQuestionAnswering, DebertaV2ForSequenceClassification, DebertaV2ForTokenClassification, DebertaV2Model, Dinov2Backbone, Dinov2ForImageClassification, Dinov2Model, DistilBertForMaskedLM, DistilBertForMultipleChoice, DistilBertForQuestionAnswering, DistilBertForSequenceClassification, DistilBertForTokenClassification, DistilBertModel, DonutSwinModel, ElectraForCausalLM, ElectraForMaskedLM, ElectraForMultipleChoice, ElectraForPreTraining, ElectraForQuestionAnswering, ElectraForSequenceClassification, ElectraForTokenClassification, ElectraModel, GPT2DoubleHeadsModel, GPT2ForQuestionAnswering, GPT2ForSequenceClassification, GPT2ForTokenClassification, GPT2LMHeadModel, GPT2Model, GPTJForCausalLM, GPTJForQuestionAnswering, GPTJForSequenceClassification, GPTJModel, GPTNeoForCausalLM, GPTNeoForQuestionAnswering, GPTNeoForSequenceClassification, GPTNeoForTokenClassification, GPTNeoModel, GitVisionModel, HieraBackbone, HieraForImageClassification, HieraForPreTraining, HieraModel, HubertForCTC, HubertForSequenceClassification, HubertModel, LayoutLMForMaskedLM, LayoutLMForQuestionAnswering, LayoutLMForSequenceClassification, LayoutLMForTokenClassification, LayoutLMModel, LlamaForCausalLM, LlamaForQuestionAnswering, LlamaForSequenceClassification, LlamaForTokenClassification, LlamaModel, LxmertForPreTraining, LxmertForQuestionAnswering, LxmertModel, M2M100ForConditionalGeneration, M2M100Model, MBartForCausalLM, MBartForConditionalGeneration, MBartForQuestionAnswering, MBartForSequenceClassification, MBartModel, MT5ForConditionalGeneration, MT5ForQuestionAnswering, MT5ForSequenceClassification, MT5ForTokenClassification, MT5Model, MarianForCausalLM, MarianMTModel, MarianModel, MegatronBertForCausalLM, MegatronBertForMaskedLM, MegatronBertForMultipleChoice, MegatronBertForNextSentencePrediction, MegatronBertForPreTraining, MegatronBertForQuestionAnswering, MegatronBertForSequenceClassification, MegatronBertForTokenClassification, MegatronBertModel, MistralForCausalLM, MistralForSequenceClassification, MistralForTokenClassification, MistralModel, MixtralForCausalLM, MixtralForSequenceClassification, MixtralForTokenClassification, MixtralModel, MobileBertForMaskedLM, MobileBertForMultipleChoice, MobileBertForNextSentencePrediction, MobileBertForPreTraining, MobileBertForQuestionAnswering, MobileBertForSequenceClassification, MobileBertForTokenClassification, MobileBertModel, NezhaForMaskedLM, NezhaForMultipleChoice, NezhaForNextSentencePrediction, NezhaForPreTraining, NezhaForQuestionAnswering, NezhaForSequenceClassification, NezhaForTokenClassification, NezhaModel, OPTForCausalLM, OPTForQuestionAnswering, OPTForSequenceClassification, OPTModel, PLBartForCausalLM, PLBartForConditionalGeneration, PLBartForSequenceClassification, PLBartModel, PeftModelForCausalLM, PeftModelForSeq2SeqLM, PegasusForCausalLM, PegasusForConditionalGeneration, PegasusModel, Qwen2ForCausalLM, Qwen2ForSequenceClassification, Qwen2ForTokenClassification, Qwen2Model, Qwen2MoeForCausalLM, Qwen2MoeForSequenceClassification, Qwen2MoeForTokenClassification, Qwen2MoeModel, ResNetBackbone, ResNetForImageClassification, ResNetModel, RobertaForCausalLM, RobertaForMaskedLM, RobertaForMultipleChoice, RobertaForQuestionAnswering, RobertaForSequenceClassification, RobertaForTokenClassification, RobertaModel, SegformerForImageClassification, SegformerForSemanticSegmentation, SegformerModel, Speech2Text2Decoder, Speech2Text2ForCausalLM, Speech2TextForConditionalGeneration, Speech2TextModel, SwinBackbone, SwinForImageClassification, SwinForMaskedImageModeling, SwinModel, T5ForConditionalGeneration, T5ForQuestionAnswering, T5ForSequenceClassification, T5ForTokenClassification, T5Model, TrOCRDecoder, TrOCRForCausalLM, ViTForImageClassification, ViTForMaskedImageModeling, ViTModel, Wav2Vec2ForCTC, Wav2Vec2ForMaskedLM, Wav2Vec2ForPreTraining, Wav2Vec2ForSequenceClassification, Wav2Vec2Model, XGLMForCausalLM, XGLMModel)', 'google/mobilenet_v2_1.0_224 batch=64 (NotImplementedError: Model MobileNetV2ForImageClassification is not supported yet, supported models: AlbertForMaskedLM, AlbertForMultipleChoice, AlbertForPreTraining, AlbertForQuestionAnswering, AlbertForSequenceClassification, AlbertForTokenClassification, AlbertModel, AltCLIPModel, AltCLIPTextModel, AltCLIPVisionModel, BartForCausalLM, BartForConditionalGeneration, BartForQuestionAnswering, BartForSequenceClassification, BartModel, BertForMaskedLM, BertForMultipleChoice, BertForNextSentencePrediction, BertForPreTraining, BertForQuestionAnswering, BertForSequenceClassification, BertForTokenClassification, BertLMHeadModel, BertModel, BlenderbotForCausalLM, BlenderbotForConditionalGeneration, BlenderbotModel, BlenderbotSmallForCausalLM, BlenderbotSmallForConditionalGeneration, BlenderbotSmallModel, BloomForCausalLM, BloomForQuestionAnswering, BloomForSequenceClassification, BloomForTokenClassification, BloomModel, CLIPForImageClassification, CLIPModel, CLIPTextModel, CLIPTextModelWithProjection, CLIPVisionModel, CLIPVisionModelWithProjection, CohereForCausalLM, CohereModel, ConvNextBackbone, ConvNextForImageClassification, ConvNextModel, DebertaForMaskedLM, DebertaForQuestionAnswering, DebertaForSequenceClassification, DebertaForTokenClassification, DebertaModel, DebertaV2ForMaskedLM, DebertaV2ForMultipleChoice, DebertaV2ForQuestionAnswering, DebertaV2ForSequenceClassification, DebertaV2ForTokenClassification, DebertaV2Model, Dinov2Backbone, Dinov2ForImageClassification, Dinov2Model, DistilBertForMaskedLM, DistilBertForMultipleChoice, DistilBertForQuestionAnswering, DistilBertForSequenceClassification, DistilBertForTokenClassification, DistilBertModel, DonutSwinModel, ElectraForCausalLM, ElectraForMaskedLM, ElectraForMultipleChoice, ElectraForPreTraining, ElectraForQuestionAnswering, ElectraForSequenceClassification, ElectraForTokenClassification, ElectraModel, GPT2DoubleHeadsModel, GPT2ForQuestionAnswering, GPT2ForSequenceClassification, GPT2ForTokenClassification, GPT2LMHeadModel, GPT2Model, GPTJForCausalLM, GPTJForQuestionAnswering, GPTJForSequenceClassification, GPTJModel, GPTNeoForCausalLM, GPTNeoForQuestionAnswering, GPTNeoForSequenceClassification, GPTNeoForTokenClassification, GPTNeoModel, GitVisionModel, HieraBackbone, HieraForImageClassification, HieraForPreTraining, HieraModel, HubertForCTC, HubertForSequenceClassification, HubertModel, LayoutLMForMaskedLM, LayoutLMForQuestionAnswering, LayoutLMForSequenceClassification, LayoutLMForTokenClassification, LayoutLMModel, LlamaForCausalLM, LlamaForQuestionAnswering, LlamaForSequenceClassification, LlamaForTokenClassification, LlamaModel, LxmertForPreTraining, LxmertForQuestionAnswering, LxmertModel, M2M100ForConditionalGeneration, M2M100Model, MBartForCausalLM, MBartForConditionalGeneration, MBartForQuestionAnswering, MBartForSequenceClassification, MBartModel, MT5ForConditionalGeneration, MT5ForQuestionAnswering, MT5ForSequenceClassification, MT5ForTokenClassification, MT5Model, MarianForCausalLM, MarianMTModel, MarianModel, MegatronBertForCausalLM, MegatronBertForMaskedLM, MegatronBertForMultipleChoice, MegatronBertForNextSentencePrediction, MegatronBertForPreTraining, MegatronBertForQuestionAnswering, MegatronBertForSequenceClassification, MegatronBertForTokenClassification, MegatronBertModel, MistralForCausalLM, MistralForSequenceClassification, MistralForTokenClassification, MistralModel, MixtralForCausalLM, MixtralForSequenceClassification, MixtralForTokenClassification, MixtralModel, MobileBertForMaskedLM, MobileBertForMultipleChoice, MobileBertForNextSentencePrediction, MobileBertForPreTraining, MobileBertForQuestionAnswering, MobileBertForSequenceClassification, MobileBertForTokenClassification, MobileBertModel, NezhaForMaskedLM, NezhaForMultipleChoice, NezhaForNextSentencePrediction, NezhaForPreTraining, NezhaForQuestionAnswering, NezhaForSequenceClassification, NezhaForTokenClassification, NezhaModel, OPTForCausalLM, OPTForQuestionAnswering, OPTForSequenceClassification, OPTModel, PLBartForCausalLM, PLBartForConditionalGeneration, PLBartForSequenceClassification, PLBartModel, PeftModelForCausalLM, PeftModelForSeq2SeqLM, PegasusForCausalLM, PegasusForConditionalGeneration, PegasusModel, Qwen2ForCausalLM, Qwen2ForSequenceClassification, Qwen2ForTokenClassification, Qwen2Model, Qwen2MoeForCausalLM, Qwen2MoeForSequenceClassification, Qwen2MoeForTokenClassification, Qwen2MoeModel, ResNetBackbone, ResNetForImageClassification, ResNetModel, RobertaForCausalLM, RobertaForMaskedLM, RobertaForMultipleChoice, RobertaForQuestionAnswering, RobertaForSequenceClassification, RobertaForTokenClassification, RobertaModel, SegformerForImageClassification, SegformerForSemanticSegmentation, SegformerModel, Speech2Text2Decoder, Speech2Text2ForCausalLM, Speech2TextForConditionalGeneration, Speech2TextModel, SwinBackbone, SwinForImageClassification, SwinForMaskedImageModeling, SwinModel, T5ForConditionalGeneration, T5ForQuestionAnswering, T5ForSequenceClassification, T5ForTokenClassification, T5Model, TrOCRDecoder, TrOCRForCausalLM, ViTForImageClassification, ViTForMaskedImageModeling, ViTModel, Wav2Vec2ForCTC, Wav2Vec2ForMaskedLM, Wav2Vec2ForPreTraining, Wav2Vec2ForSequenceClassification, Wav2Vec2Model, XGLMForCausalLM, XGLMModel)', 'google/mobilenet_v2_1.0_224 batch=128 (NotImplementedError: Model MobileNetV2ForImageClassification is not supported yet, supported models: AlbertForMaskedLM, AlbertForMultipleChoice, AlbertForPreTraining, AlbertForQuestionAnswering, AlbertForSequenceClassification, AlbertForTokenClassification, AlbertModel, AltCLIPModel, AltCLIPTextModel, AltCLIPVisionModel, BartForCausalLM, BartForConditionalGeneration, BartForQuestionAnswering, BartForSequenceClassification, BartModel, BertForMaskedLM, BertForMultipleChoice, BertForNextSentencePrediction, BertForPreTraining, BertForQuestionAnswering, BertForSequenceClassification, BertForTokenClassification, BertLMHeadModel, BertModel, BlenderbotForCausalLM, BlenderbotForConditionalGeneration, BlenderbotModel, BlenderbotSmallForCausalLM, BlenderbotSmallForConditionalGeneration, BlenderbotSmallModel, BloomForCausalLM, BloomForQuestionAnswering, BloomForSequenceClassification, BloomForTokenClassification, BloomModel, CLIPForImageClassification, CLIPModel, CLIPTextModel, CLIPTextModelWithProjection, CLIPVisionModel, CLIPVisionModelWithProjection, CohereForCausalLM, CohereModel, ConvNextBackbone, ConvNextForImageClassification, ConvNextModel, DebertaForMaskedLM, DebertaForQuestionAnswering, DebertaForSequenceClassification, DebertaForTokenClassification, DebertaModel, DebertaV2ForMaskedLM, DebertaV2ForMultipleChoice, DebertaV2ForQuestionAnswering, DebertaV2ForSequenceClassification, DebertaV2ForTokenClassification, DebertaV2Model, Dinov2Backbone, Dinov2ForImageClassification, Dinov2Model, DistilBertForMaskedLM, DistilBertForMultipleChoice, DistilBertForQuestionAnswering, DistilBertForSequenceClassification, DistilBertForTokenClassification, DistilBertModel, DonutSwinModel, ElectraForCausalLM, ElectraForMaskedLM, ElectraForMultipleChoice, ElectraForPreTraining, ElectraForQuestionAnswering, ElectraForSequenceClassification, ElectraForTokenClassification, ElectraModel, GPT2DoubleHeadsModel, GPT2ForQuestionAnswering, GPT2ForSequenceClassification, GPT2ForTokenClassification, GPT2LMHeadModel, GPT2Model, GPTJForCausalLM, GPTJForQuestionAnswering, GPTJForSequenceClassification, GPTJModel, GPTNeoForCausalLM, GPTNeoForQuestionAnswering, GPTNeoForSequenceClassification, GPTNeoForTokenClassification, GPTNeoModel, GitVisionModel, HieraBackbone, HieraForImageClassification, HieraForPreTraining, HieraModel, HubertForCTC, HubertForSequenceClassification, HubertModel, LayoutLMForMaskedLM, LayoutLMForQuestionAnswering, LayoutLMForSequenceClassification, LayoutLMForTokenClassification, LayoutLMModel, LlamaForCausalLM, LlamaForQuestionAnswering, LlamaForSequenceClassification, LlamaForTokenClassification, LlamaModel, LxmertForPreTraining, LxmertForQuestionAnswering, LxmertModel, M2M100ForConditionalGeneration, M2M100Model, MBartForCausalLM, MBartForConditionalGeneration, MBartForQuestionAnswering, MBartForSequenceClassification, MBartModel, MT5ForConditionalGeneration, MT5ForQuestionAnswering, MT5ForSequenceClassification, MT5ForTokenClassification, MT5Model, MarianForCausalLM, MarianMTModel, MarianModel, MegatronBertForCausalLM, MegatronBertForMaskedLM, MegatronBertForMultipleChoice, MegatronBertForNextSentencePrediction, MegatronBertForPreTraining, MegatronBertForQuestionAnswering, MegatronBertForSequenceClassification, MegatronBertForTokenClassification, MegatronBertModel, MistralForCausalLM, MistralForSequenceClassification, MistralForTokenClassification, MistralModel, MixtralForCausalLM, MixtralForSequenceClassification, MixtralForTokenClassification, MixtralModel, MobileBertForMaskedLM, MobileBertForMultipleChoice, MobileBertForNextSentencePrediction, MobileBertForPreTraining, MobileBertForQuestionAnswering, MobileBertForSequenceClassification, MobileBertForTokenClassification, MobileBertModel, NezhaForMaskedLM, NezhaForMultipleChoice, NezhaForNextSentencePrediction, NezhaForPreTraining, NezhaForQuestionAnswering, NezhaForSequenceClassification, NezhaForTokenClassification, NezhaModel, OPTForCausalLM, OPTForQuestionAnswering, OPTForSequenceClassification, OPTModel, PLBartForCausalLM, PLBartForConditionalGeneration, PLBartForSequenceClassification, PLBartModel, PeftModelForCausalLM, PeftModelForSeq2SeqLM, PegasusForCausalLM, PegasusForConditionalGeneration, PegasusModel, Qwen2ForCausalLM, Qwen2ForSequenceClassification, Qwen2ForTokenClassification, Qwen2Model, Qwen2MoeForCausalLM, Qwen2MoeForSequenceClassification, Qwen2MoeForTokenClassification, Qwen2MoeModel, ResNetBackbone, ResNetForImageClassification, ResNetModel, RobertaForCausalLM, RobertaForMaskedLM, RobertaForMultipleChoice, RobertaForQuestionAnswering, RobertaForSequenceClassification, RobertaForTokenClassification, RobertaModel, SegformerForImageClassification, SegformerForSemanticSegmentation, SegformerModel, Speech2Text2Decoder, Speech2Text2ForCausalLM, Speech2TextForConditionalGeneration, Speech2TextModel, SwinBackbone, SwinForImageClassification, SwinForMaskedImageModeling, SwinModel, T5ForConditionalGeneration, T5ForQuestionAnswering, T5ForSequenceClassification, T5ForTokenClassification, T5Model, TrOCRDecoder, TrOCRForCausalLM, ViTForImageClassification, ViTForMaskedImageModeling, ViTModel, Wav2Vec2ForCTC, Wav2Vec2ForMaskedLM, Wav2Vec2ForPreTraining, Wav2Vec2ForSequenceClassification, Wav2Vec2Model, XGLMForCausalLM, XGLMModel)', 'google/mobilenet_v2_1.0_224 batch=1 (NotImplementedError: Model MobileNetV2ForImageClassification is not supported yet, supported models: AlbertForMaskedLM, AlbertForMultipleChoice, AlbertForPreTraining, AlbertForQuestionAnswering, AlbertForSequenceClassification, AlbertForTokenClassification, AlbertModel, AltCLIPModel, AltCLIPTextModel, AltCLIPVisionModel, BartForCausalLM, BartForConditionalGeneration, BartForQuestionAnswering, BartForSequenceClassification, BartModel, BertForMaskedLM, BertForMultipleChoice, BertForNextSentencePrediction, BertForPreTraining, BertForQuestionAnswering, BertForSequenceClassification, BertForTokenClassification, BertLMHeadModel, BertModel, BlenderbotForCausalLM, BlenderbotForConditionalGeneration, BlenderbotModel, BlenderbotSmallForCausalLM, BlenderbotSmallForConditionalGeneration, BlenderbotSmallModel, BloomForCausalLM, BloomForQuestionAnswering, BloomForSequenceClassification, BloomForTokenClassification, BloomModel, CLIPForImageClassification, CLIPModel, CLIPTextModel, CLIPTextModelWithProjection, CLIPVisionModel, CLIPVisionModelWithProjection, CohereForCausalLM, CohereModel, ConvNextBackbone, ConvNextForImageClassification, ConvNextModel, DebertaForMaskedLM, DebertaForQuestionAnswering, DebertaForSequenceClassification, DebertaForTokenClassification, DebertaModel, DebertaV2ForMaskedLM, DebertaV2ForMultipleChoice, DebertaV2ForQuestionAnswering, DebertaV2ForSequenceClassification, DebertaV2ForTokenClassification, DebertaV2Model, Dinov2Backbone, Dinov2ForImageClassification, Dinov2Model, DistilBertForMaskedLM, DistilBertForMultipleChoice, DistilBertForQuestionAnswering, DistilBertForSequenceClassification, DistilBertForTokenClassification, DistilBertModel, DonutSwinModel, ElectraForCausalLM, ElectraForMaskedLM, ElectraForMultipleChoice, ElectraForPreTraining, ElectraForQuestionAnswering, ElectraForSequenceClassification, ElectraForTokenClassification, ElectraModel, GPT2DoubleHeadsModel, GPT2ForQuestionAnswering, GPT2ForSequenceClassification, GPT2ForTokenClassification, GPT2LMHeadModel, GPT2Model, GPTJForCausalLM, GPTJForQuestionAnswering, GPTJForSequenceClassification, GPTJModel, GPTNeoForCausalLM, GPTNeoForQuestionAnswering, GPTNeoForSequenceClassification, GPTNeoForTokenClassification, GPTNeoModel, GitVisionModel, HieraBackbone, HieraForImageClassification, HieraForPreTraining, HieraModel, HubertForCTC, HubertForSequenceClassification, HubertModel, LayoutLMForMaskedLM, LayoutLMForQuestionAnswering, LayoutLMForSequenceClassification, LayoutLMForTokenClassification, LayoutLMModel, LlamaForCausalLM, LlamaForQuestionAnswering, LlamaForSequenceClassification, LlamaForTokenClassification, LlamaModel, LxmertForPreTraining, LxmertForQuestionAnswering, LxmertModel, M2M100ForConditionalGeneration, M2M100Model, MBartForCausalLM, MBartForConditionalGeneration, MBartForQuestionAnswering, MBartForSequenceClassification, MBartModel, MT5ForConditionalGeneration, MT5ForQuestionAnswering, MT5ForSequenceClassification, MT5ForTokenClassification, MT5Model, MarianForCausalLM, MarianMTModel, MarianModel, MegatronBertForCausalLM, MegatronBertForMaskedLM, MegatronBertForMultipleChoice, MegatronBertForNextSentencePrediction, MegatronBertForPreTraining, MegatronBertForQuestionAnswering, MegatronBertForSequenceClassification, MegatronBertForTokenClassification, MegatronBertModel, MistralForCausalLM, MistralForSequenceClassification, MistralForTokenClassification, MistralModel, MixtralForCausalLM, MixtralForSequenceClassification, MixtralForTokenClassification, MixtralModel, MobileBertForMaskedLM, MobileBertForMultipleChoice, MobileBertForNextSentencePrediction, MobileBertForPreTraining, MobileBertForQuestionAnswering, MobileBertForSequenceClassification, MobileBertForTokenClassification, MobileBertModel, NezhaForMaskedLM, NezhaForMultipleChoice, NezhaForNextSentencePrediction, NezhaForPreTraining, NezhaForQuestionAnswering, NezhaForSequenceClassification, NezhaForTokenClassification, NezhaModel, OPTForCausalLM, OPTForQuestionAnswering, OPTForSequenceClassification, OPTModel, PLBartForCausalLM, PLBartForConditionalGeneration, PLBartForSequenceClassification, PLBartModel, PeftModelForCausalLM, PeftModelForSeq2SeqLM, PegasusForCausalLM, PegasusForConditionalGeneration, PegasusModel, Qwen2ForCausalLM, Qwen2ForSequenceClassification, Qwen2ForTokenClassification, Qwen2Model, Qwen2MoeForCausalLM, Qwen2MoeForSequenceClassification, Qwen2MoeForTokenClassification, Qwen2MoeModel, ResNetBackbone, ResNetForImageClassification, ResNetModel, RobertaForCausalLM, RobertaForMaskedLM, RobertaForMultipleChoice, RobertaForQuestionAnswering, RobertaForSequenceClassification, RobertaForTokenClassification, RobertaModel, SegformerForImageClassification, SegformerForSemanticSegmentation, SegformerModel, Speech2Text2Decoder, Speech2Text2ForCausalLM, Speech2TextForConditionalGeneration, Speech2TextModel, SwinBackbone, SwinForImageClassification, SwinForMaskedImageModeling, SwinModel, T5ForConditionalGeneration, T5ForQuestionAnswering, T5ForSequenceClassification, T5ForTokenClassification, T5Model, TrOCRDecoder, TrOCRForCausalLM, ViTForImageClassification, ViTForMaskedImageModeling, ViTModel, Wav2Vec2ForCTC, Wav2Vec2ForMaskedLM, Wav2Vec2ForPreTraining, Wav2Vec2ForSequenceClassification, Wav2Vec2Model, XGLMForCausalLM, XGLMModel)', 'google/mobilenet_v2_1.0_224 batch=8 (NotImplementedError: Model MobileNetV2ForImageClassification is not supported yet, supported models: AlbertForMaskedLM, AlbertForMultipleChoice, AlbertForPreTraining, AlbertForQuestionAnswering, AlbertForSequenceClassification, AlbertForTokenClassification, AlbertModel, AltCLIPModel, AltCLIPTextModel, AltCLIPVisionModel, BartForCausalLM, BartForConditionalGeneration, BartForQuestionAnswering, BartForSequenceClassification, BartModel, BertForMaskedLM, BertForMultipleChoice, BertForNextSentencePrediction, BertForPreTraining, BertForQuestionAnswering, BertForSequenceClassification, BertForTokenClassification, BertLMHeadModel, BertModel, BlenderbotForCausalLM, BlenderbotForConditionalGeneration, BlenderbotModel, BlenderbotSmallForCausalLM, BlenderbotSmallForConditionalGeneration, BlenderbotSmallModel, BloomForCausalLM, BloomForQuestionAnswering, BloomForSequenceClassification, BloomForTokenClassification, BloomModel, CLIPForImageClassification, CLIPModel, CLIPTextModel, CLIPTextModelWithProjection, CLIPVisionModel, CLIPVisionModelWithProjection, CohereForCausalLM, CohereModel, ConvNextBackbone, ConvNextForImageClassification, ConvNextModel, DebertaForMaskedLM, DebertaForQuestionAnswering, DebertaForSequenceClassification, DebertaForTokenClassification, DebertaModel, DebertaV2ForMaskedLM, DebertaV2ForMultipleChoice, DebertaV2ForQuestionAnswering, DebertaV2ForSequenceClassification, DebertaV2ForTokenClassification, DebertaV2Model, Dinov2Backbone, Dinov2ForImageClassification, Dinov2Model, DistilBertForMaskedLM, DistilBertForMultipleChoice, DistilBertForQuestionAnswering, DistilBertForSequenceClassification, DistilBertForTokenClassification, DistilBertModel, DonutSwinModel, ElectraForCausalLM, ElectraForMaskedLM, ElectraForMultipleChoice, ElectraForPreTraining, ElectraForQuestionAnswering, ElectraForSequenceClassification, ElectraForTokenClassification, ElectraModel, GPT2DoubleHeadsModel, GPT2ForQuestionAnswering, GPT2ForSequenceClassification, GPT2ForTokenClassification, GPT2LMHeadModel, GPT2Model, GPTJForCausalLM, GPTJForQuestionAnswering, GPTJForSequenceClassification, GPTJModel, GPTNeoForCausalLM, GPTNeoForQuestionAnswering, GPTNeoForSequenceClassification, GPTNeoForTokenClassification, GPTNeoModel, GitVisionModel, HieraBackbone, HieraForImageClassification, HieraForPreTraining, HieraModel, HubertForCTC, HubertForSequenceClassification, HubertModel, LayoutLMForMaskedLM, LayoutLMForQuestionAnswering, LayoutLMForSequenceClassification, LayoutLMForTokenClassification, LayoutLMModel, LlamaForCausalLM, LlamaForQuestionAnswering, LlamaForSequenceClassification, LlamaForTokenClassification, LlamaModel, LxmertForPreTraining, LxmertForQuestionAnswering, LxmertModel, M2M100ForConditionalGeneration, M2M100Model, MBartForCausalLM, MBartForConditionalGeneration, MBartForQuestionAnswering, MBartForSequenceClassification, MBartModel, MT5ForConditionalGeneration, MT5ForQuestionAnswering, MT5ForSequenceClassification, MT5ForTokenClassification, MT5Model, MarianForCausalLM, MarianMTModel, MarianModel, MegatronBertForCausalLM, MegatronBertForMaskedLM, MegatronBertForMultipleChoice, MegatronBertForNextSentencePrediction, MegatronBertForPreTraining, MegatronBertForQuestionAnswering, MegatronBertForSequenceClassification, MegatronBertForTokenClassification, MegatronBertModel, MistralForCausalLM, MistralForSequenceClassification, MistralForTokenClassification, MistralModel, MixtralForCausalLM, MixtralForSequenceClassification, MixtralForTokenClassification, MixtralModel, MobileBertForMaskedLM, MobileBertForMultipleChoice, MobileBertForNextSentencePrediction, MobileBertForPreTraining, MobileBertForQuestionAnswering, MobileBertForSequenceClassification, MobileBertForTokenClassification, MobileBertModel, NezhaForMaskedLM, NezhaForMultipleChoice, NezhaForNextSentencePrediction, NezhaForPreTraining, NezhaForQuestionAnswering, NezhaForSequenceClassification, NezhaForTokenClassification, NezhaModel, OPTForCausalLM, OPTForQuestionAnswering, OPTForSequenceClassification, OPTModel, PLBartForCausalLM, PLBartForConditionalGeneration, PLBartForSequenceClassification, PLBartModel, PeftModelForCausalLM, PeftModelForSeq2SeqLM, PegasusForCausalLM, PegasusForConditionalGeneration, PegasusModel, Qwen2ForCausalLM, Qwen2ForSequenceClassification, Qwen2ForTokenClassification, Qwen2Model, Qwen2MoeForCausalLM, Qwen2MoeForSequenceClassification, Qwen2MoeForTokenClassification, Qwen2MoeModel, ResNetBackbone, ResNetForImageClassification, ResNetModel, RobertaForCausalLM, RobertaForMaskedLM, RobertaForMultipleChoice, RobertaForQuestionAnswering, RobertaForSequenceClassification, RobertaForTokenClassification, RobertaModel, SegformerForImageClassification, SegformerForSemanticSegmentation, SegformerModel, Speech2Text2Decoder, Speech2Text2ForCausalLM, Speech2TextForConditionalGeneration, Speech2TextModel, SwinBackbone, SwinForImageClassification, SwinForMaskedImageModeling, SwinModel, T5ForConditionalGeneration, T5ForQuestionAnswering, T5ForSequenceClassification, T5ForTokenClassification, T5Model, TrOCRDecoder, TrOCRForCausalLM, ViTForImageClassification, ViTForMaskedImageModeling, ViTModel, Wav2Vec2ForCTC, Wav2Vec2ForMaskedLM, Wav2Vec2ForPreTraining, Wav2Vec2ForSequenceClassification, Wav2Vec2Model, XGLMForCausalLM, XGLMModel)', 'google/mobilenet_v2_1.0_224 batch=16 (NotImplementedError: Model MobileNetV2ForImageClassification is not supported yet, supported models: AlbertForMaskedLM, AlbertForMultipleChoice, AlbertForPreTraining, AlbertForQuestionAnswering, AlbertForSequenceClassification, AlbertForTokenClassification, AlbertModel, AltCLIPModel, AltCLIPTextModel, AltCLIPVisionModel, BartForCausalLM, BartForConditionalGeneration, BartForQuestionAnswering, BartForSequenceClassification, BartModel, BertForMaskedLM, BertForMultipleChoice, BertForNextSentencePrediction, BertForPreTraining, BertForQuestionAnswering, BertForSequenceClassification, BertForTokenClassification, BertLMHeadModel, BertModel, BlenderbotForCausalLM, BlenderbotForConditionalGeneration, BlenderbotModel, BlenderbotSmallForCausalLM, BlenderbotSmallForConditionalGeneration, BlenderbotSmallModel, BloomForCausalLM, BloomForQuestionAnswering, BloomForSequenceClassification, BloomForTokenClassification, BloomModel, CLIPForImageClassification, CLIPModel, CLIPTextModel, CLIPTextModelWithProjection, CLIPVisionModel, CLIPVisionModelWithProjection, CohereForCausalLM, CohereModel, ConvNextBackbone, ConvNextForImageClassification, ConvNextModel, DebertaForMaskedLM, DebertaForQuestionAnswering, DebertaForSequenceClassification, DebertaForTokenClassification, DebertaModel, DebertaV2ForMaskedLM, DebertaV2ForMultipleChoice, DebertaV2ForQuestionAnswering, DebertaV2ForSequenceClassification, DebertaV2ForTokenClassification, DebertaV2Model, Dinov2Backbone, Dinov2ForImageClassification, Dinov2Model, DistilBertForMaskedLM, DistilBertForMultipleChoice, DistilBertForQuestionAnswering, DistilBertForSequenceClassification, DistilBertForTokenClassification, DistilBertModel, DonutSwinModel, ElectraForCausalLM, ElectraForMaskedLM, ElectraForMultipleChoice, ElectraForPreTraining, ElectraForQuestionAnswering, ElectraForSequenceClassification, ElectraForTokenClassification, ElectraModel, GPT2DoubleHeadsModel, GPT2ForQuestionAnswering, GPT2ForSequenceClassification, GPT2ForTokenClassification, GPT2LMHeadModel, GPT2Model, GPTJForCausalLM, GPTJForQuestionAnswering, GPTJForSequenceClassification, GPTJModel, GPTNeoForCausalLM, GPTNeoForQuestionAnswering, GPTNeoForSequenceClassification, GPTNeoForTokenClassification, GPTNeoModel, GitVisionModel, HieraBackbone, HieraForImageClassification, HieraForPreTraining, HieraModel, HubertForCTC, HubertForSequenceClassification, HubertModel, LayoutLMForMaskedLM, LayoutLMForQuestionAnswering, LayoutLMForSequenceClassification, LayoutLMForTokenClassification, LayoutLMModel, LlamaForCausalLM, LlamaForQuestionAnswering, LlamaForSequenceClassification, LlamaForTokenClassification, LlamaModel, LxmertForPreTraining, LxmertForQuestionAnswering, LxmertModel, M2M100ForConditionalGeneration, M2M100Model, MBartForCausalLM, MBartForConditionalGeneration, MBartForQuestionAnswering, MBartForSequenceClassification, MBartModel, MT5ForConditionalGeneration, MT5ForQuestionAnswering, MT5ForSequenceClassification, MT5ForTokenClassification, MT5Model, MarianForCausalLM, MarianMTModel, MarianModel, MegatronBertForCausalLM, MegatronBertForMaskedLM, MegatronBertForMultipleChoice, MegatronBertForNextSentencePrediction, MegatronBertForPreTraining, MegatronBertForQuestionAnswering, MegatronBertForSequenceClassification, MegatronBertForTokenClassification, MegatronBertModel, MistralForCausalLM, MistralForSequenceClassification, MistralForTokenClassification, MistralModel, MixtralForCausalLM, MixtralForSequenceClassification, MixtralForTokenClassification, MixtralModel, MobileBertForMaskedLM, MobileBertForMultipleChoice, MobileBertForNextSentencePrediction, MobileBertForPreTraining, MobileBertForQuestionAnswering, MobileBertForSequenceClassification, MobileBertForTokenClassification, MobileBertModel, NezhaForMaskedLM, NezhaForMultipleChoice, NezhaForNextSentencePrediction, NezhaForPreTraining, NezhaForQuestionAnswering, NezhaForSequenceClassification, NezhaForTokenClassification, NezhaModel, OPTForCausalLM, OPTForQuestionAnswering, OPTForSequenceClassification, OPTModel, PLBartForCausalLM, PLBartForConditionalGeneration, PLBartForSequenceClassification, PLBartModel, PeftModelForCausalLM, PeftModelForSeq2SeqLM, PegasusForCausalLM, PegasusForConditionalGeneration, PegasusModel, Qwen2ForCausalLM, Qwen2ForSequenceClassification, Qwen2ForTokenClassification, Qwen2Model, Qwen2MoeForCausalLM, Qwen2MoeForSequenceClassification, Qwen2MoeForTokenClassification, Qwen2MoeModel, ResNetBackbone, ResNetForImageClassification, ResNetModel, RobertaForCausalLM, RobertaForMaskedLM, RobertaForMultipleChoice, RobertaForQuestionAnswering, RobertaForSequenceClassification, RobertaForTokenClassification, RobertaModel, SegformerForImageClassification, SegformerForSemanticSegmentation, SegformerModel, Speech2Text2Decoder, Speech2Text2ForCausalLM, Speech2TextForConditionalGeneration, Speech2TextModel, SwinBackbone, SwinForImageClassification, SwinForMaskedImageModeling, SwinModel, T5ForConditionalGeneration, T5ForQuestionAnswering, T5ForSequenceClassification, T5ForTokenClassification, T5Model, TrOCRDecoder, TrOCRForCausalLM, ViTForImageClassification, ViTForMaskedImageModeling, ViTModel, Wav2Vec2ForCTC, Wav2Vec2ForMaskedLM, Wav2Vec2ForPreTraining, Wav2Vec2ForSequenceClassification, Wav2Vec2Model, XGLMForCausalLM, XGLMModel)', 'google/mobilenet_v2_1.0_224 batch=32 (NotImplementedError: Model MobileNetV2ForImageClassification is not supported yet, supported models: AlbertForMaskedLM, AlbertForMultipleChoice, AlbertForPreTraining, AlbertForQuestionAnswering, AlbertForSequenceClassification, AlbertForTokenClassification, AlbertModel, AltCLIPModel, AltCLIPTextModel, AltCLIPVisionModel, BartForCausalLM, BartForConditionalGeneration, BartForQuestionAnswering, BartForSequenceClassification, BartModel, BertForMaskedLM, BertForMultipleChoice, BertForNextSentencePrediction, BertForPreTraining, BertForQuestionAnswering, BertForSequenceClassification, BertForTokenClassification, BertLMHeadModel, BertModel, BlenderbotForCausalLM, BlenderbotForConditionalGeneration, BlenderbotModel, BlenderbotSmallForCausalLM, BlenderbotSmallForConditionalGeneration, BlenderbotSmallModel, BloomForCausalLM, BloomForQuestionAnswering, BloomForSequenceClassification, BloomForTokenClassification, BloomModel, CLIPForImageClassification, CLIPModel, CLIPTextModel, CLIPTextModelWithProjection, CLIPVisionModel, CLIPVisionModelWithProjection, CohereForCausalLM, CohereModel, ConvNextBackbone, ConvNextForImageClassification, ConvNextModel, DebertaForMaskedLM, DebertaForQuestionAnswering, DebertaForSequenceClassification, DebertaForTokenClassification, DebertaModel, DebertaV2ForMaskedLM, DebertaV2ForMultipleChoice, DebertaV2ForQuestionAnswering, DebertaV2ForSequenceClassification, DebertaV2ForTokenClassification, DebertaV2Model, Dinov2Backbone, Dinov2ForImageClassification, Dinov2Model, DistilBertForMaskedLM, DistilBertForMultipleChoice, DistilBertForQuestionAnswering, DistilBertForSequenceClassification, DistilBertForTokenClassification, DistilBertModel, DonutSwinModel, ElectraForCausalLM, ElectraForMaskedLM, ElectraForMultipleChoice, ElectraForPreTraining, ElectraForQuestionAnswering, ElectraForSequenceClassification, ElectraForTokenClassification, ElectraModel, GPT2DoubleHeadsModel, GPT2ForQuestionAnswering, GPT2ForSequenceClassification, GPT2ForTokenClassification, GPT2LMHeadModel, GPT2Model, GPTJForCausalLM, GPTJForQuestionAnswering, GPTJForSequenceClassification, GPTJModel, GPTNeoForCausalLM, GPTNeoForQuestionAnswering, GPTNeoForSequenceClassification, GPTNeoForTokenClassification, GPTNeoModel, GitVisionModel, HieraBackbone, HieraForImageClassification, HieraForPreTraining, HieraModel, HubertForCTC, HubertForSequenceClassification, HubertModel, LayoutLMForMaskedLM, LayoutLMForQuestionAnswering, LayoutLMForSequenceClassification, LayoutLMForTokenClassification, LayoutLMModel, LlamaForCausalLM, LlamaForQuestionAnswering, LlamaForSequenceClassification, LlamaForTokenClassification, LlamaModel, LxmertForPreTraining, LxmertForQuestionAnswering, LxmertModel, M2M100ForConditionalGeneration, M2M100Model, MBartForCausalLM, MBartForConditionalGeneration, MBartForQuestionAnswering, MBartForSequenceClassification, MBartModel, MT5ForConditionalGeneration, MT5ForQuestionAnswering, MT5ForSequenceClassification, MT5ForTokenClassification, MT5Model, MarianForCausalLM, MarianMTModel, MarianModel, MegatronBertForCausalLM, MegatronBertForMaskedLM, MegatronBertForMultipleChoice, MegatronBertForNextSentencePrediction, MegatronBertForPreTraining, MegatronBertForQuestionAnswering, MegatronBertForSequenceClassification, MegatronBertForTokenClassification, MegatronBertModel, MistralForCausalLM, MistralForSequenceClassification, MistralForTokenClassification, MistralModel, MixtralForCausalLM, MixtralForSequenceClassification, MixtralForTokenClassification, MixtralModel, MobileBertForMaskedLM, MobileBertForMultipleChoice, MobileBertForNextSentencePrediction, MobileBertForPreTraining, MobileBertForQuestionAnswering, MobileBertForSequenceClassification, MobileBertForTokenClassification, MobileBertModel, NezhaForMaskedLM, NezhaForMultipleChoice, NezhaForNextSentencePrediction, NezhaForPreTraining, NezhaForQuestionAnswering, NezhaForSequenceClassification, NezhaForTokenClassification, NezhaModel, OPTForCausalLM, OPTForQuestionAnswering, OPTForSequenceClassification, OPTModel, PLBartForCausalLM, PLBartForConditionalGeneration, PLBartForSequenceClassification, PLBartModel, PeftModelForCausalLM, PeftModelForSeq2SeqLM, PegasusForCausalLM, PegasusForConditionalGeneration, PegasusModel, Qwen2ForCausalLM, Qwen2ForSequenceClassification, Qwen2ForTokenClassification, Qwen2Model, Qwen2MoeForCausalLM, Qwen2MoeForSequenceClassification, Qwen2MoeForTokenClassification, Qwen2MoeModel, ResNetBackbone, ResNetForImageClassification, ResNetModel, RobertaForCausalLM, RobertaForMaskedLM, RobertaForMultipleChoice, RobertaForQuestionAnswering, RobertaForSequenceClassification, RobertaForTokenClassification, RobertaModel, SegformerForImageClassification, SegformerForSemanticSegmentation, SegformerModel, Speech2Text2Decoder, Speech2Text2ForCausalLM, Speech2TextForConditionalGeneration, Speech2TextModel, SwinBackbone, SwinForImageClassification, SwinForMaskedImageModeling, SwinModel, T5ForConditionalGeneration, T5ForQuestionAnswering, T5ForSequenceClassification, T5ForTokenClassification, T5Model, TrOCRDecoder, TrOCRForCausalLM, ViTForImageClassification, ViTForMaskedImageModeling, ViTModel, Wav2Vec2ForCTC, Wav2Vec2ForMaskedLM, Wav2Vec2ForPreTraining, Wav2Vec2ForSequenceClassification, Wav2Vec2Model, XGLMForCausalLM, XGLMModel)', 'google/mobilenet_v2_1.0_224 batch=64 (NotImplementedError: Model MobileNetV2ForImageClassification is not supported yet, supported models: AlbertForMaskedLM, AlbertForMultipleChoice, AlbertForPreTraining, AlbertForQuestionAnswering, AlbertForSequenceClassification, AlbertForTokenClassification, AlbertModel, AltCLIPModel, AltCLIPTextModel, AltCLIPVisionModel, BartForCausalLM, BartForConditionalGeneration, BartForQuestionAnswering, BartForSequenceClassification, BartModel, BertForMaskedLM, BertForMultipleChoice, BertForNextSentencePrediction, BertForPreTraining, BertForQuestionAnswering, BertForSequenceClassification, BertForTokenClassification, BertLMHeadModel, BertModel, BlenderbotForCausalLM, BlenderbotForConditionalGeneration, BlenderbotModel, BlenderbotSmallForCausalLM, BlenderbotSmallForConditionalGeneration, BlenderbotSmallModel, BloomForCausalLM, BloomForQuestionAnswering, BloomForSequenceClassification, BloomForTokenClassification, BloomModel, CLIPForImageClassification, CLIPModel, CLIPTextModel, CLIPTextModelWithProjection, CLIPVisionModel, CLIPVisionModelWithProjection, CohereForCausalLM, CohereModel, ConvNextBackbone, ConvNextForImageClassification, ConvNextModel, DebertaForMaskedLM, DebertaForQuestionAnswering, DebertaForSequenceClassification, DebertaForTokenClassification, DebertaModel, DebertaV2ForMaskedLM, DebertaV2ForMultipleChoice, DebertaV2ForQuestionAnswering, DebertaV2ForSequenceClassification, DebertaV2ForTokenClassification, DebertaV2Model, Dinov2Backbone, Dinov2ForImageClassification, Dinov2Model, DistilBertForMaskedLM, DistilBertForMultipleChoice, DistilBertForQuestionAnswering, DistilBertForSequenceClassification, DistilBertForTokenClassification, DistilBertModel, DonutSwinModel, ElectraForCausalLM, ElectraForMaskedLM, ElectraForMultipleChoice, ElectraForPreTraining, ElectraForQuestionAnswering, ElectraForSequenceClassification, ElectraForTokenClassification, ElectraModel, GPT2DoubleHeadsModel, GPT2ForQuestionAnswering, GPT2ForSequenceClassification, GPT2ForTokenClassification, GPT2LMHeadModel, GPT2Model, GPTJForCausalLM, GPTJForQuestionAnswering, GPTJForSequenceClassification, GPTJModel, GPTNeoForCausalLM, GPTNeoForQuestionAnswering, GPTNeoForSequenceClassification, GPTNeoForTokenClassification, GPTNeoModel, GitVisionModel, HieraBackbone, HieraForImageClassification, HieraForPreTraining, HieraModel, HubertForCTC, HubertForSequenceClassification, HubertModel, LayoutLMForMaskedLM, LayoutLMForQuestionAnswering, LayoutLMForSequenceClassification, LayoutLMForTokenClassification, LayoutLMModel, LlamaForCausalLM, LlamaForQuestionAnswering, LlamaForSequenceClassification, LlamaForTokenClassification, LlamaModel, LxmertForPreTraining, LxmertForQuestionAnswering, LxmertModel, M2M100ForConditionalGeneration, M2M100Model, MBartForCausalLM, MBartForConditionalGeneration, MBartForQuestionAnswering, MBartForSequenceClassification, MBartModel, MT5ForConditionalGeneration, MT5ForQuestionAnswering, MT5ForSequenceClassification, MT5ForTokenClassification, MT5Model, MarianForCausalLM, MarianMTModel, MarianModel, MegatronBertForCausalLM, MegatronBertForMaskedLM, MegatronBertForMultipleChoice, MegatronBertForNextSentencePrediction, MegatronBertForPreTraining, MegatronBertForQuestionAnswering, MegatronBertForSequenceClassification, MegatronBertForTokenClassification, MegatronBertModel, MistralForCausalLM, MistralForSequenceClassification, MistralForTokenClassification, MistralModel, MixtralForCausalLM, MixtralForSequenceClassification, MixtralForTokenClassification, MixtralModel, MobileBertForMaskedLM, MobileBertForMultipleChoice, MobileBertForNextSentencePrediction, MobileBertForPreTraining, MobileBertForQuestionAnswering, MobileBertForSequenceClassification, MobileBertForTokenClassification, MobileBertModel, NezhaForMaskedLM, NezhaForMultipleChoice, NezhaForNextSentencePrediction, NezhaForPreTraining, NezhaForQuestionAnswering, NezhaForSequenceClassification, NezhaForTokenClassification, NezhaModel, OPTForCausalLM, OPTForQuestionAnswering, OPTForSequenceClassification, OPTModel, PLBartForCausalLM, PLBartForConditionalGeneration, PLBartForSequenceClassification, PLBartModel, PeftModelForCausalLM, PeftModelForSeq2SeqLM, PegasusForCausalLM, PegasusForConditionalGeneration, PegasusModel, Qwen2ForCausalLM, Qwen2ForSequenceClassification, Qwen2ForTokenClassification, Qwen2Model, Qwen2MoeForCausalLM, Qwen2MoeForSequenceClassification, Qwen2MoeForTokenClassification, Qwen2MoeModel, ResNetBackbone, ResNetForImageClassification, ResNetModel, RobertaForCausalLM, RobertaForMaskedLM, RobertaForMultipleChoice, RobertaForQuestionAnswering, RobertaForSequenceClassification, RobertaForTokenClassification, RobertaModel, SegformerForImageClassification, SegformerForSemanticSegmentation, SegformerModel, Speech2Text2Decoder, Speech2Text2ForCausalLM, Speech2TextForConditionalGeneration, Speech2TextModel, SwinBackbone, SwinForImageClassification, SwinForMaskedImageModeling, SwinModel, T5ForConditionalGeneration, T5ForQuestionAnswering, T5ForSequenceClassification, T5ForTokenClassification, T5Model, TrOCRDecoder, TrOCRForCausalLM, ViTForImageClassification, ViTForMaskedImageModeling, ViTModel, Wav2Vec2ForCTC, Wav2Vec2ForMaskedLM, Wav2Vec2ForPreTraining, Wav2Vec2ForSequenceClassification, Wav2Vec2Model, XGLMForCausalLM, XGLMModel)', 'google/mobilenet_v2_1.0_224 batch=128 (NotImplementedError: Model MobileNetV2ForImageClassification is not supported yet, supported models: AlbertForMaskedLM, AlbertForMultipleChoice, AlbertForPreTraining, AlbertForQuestionAnswering, AlbertForSequenceClassification, AlbertForTokenClassification, AlbertModel, AltCLIPModel, AltCLIPTextModel, AltCLIPVisionModel, BartForCausalLM, BartForConditionalGeneration, BartForQuestionAnswering, BartForSequenceClassification, BartModel, BertForMaskedLM, BertForMultipleChoice, BertForNextSentencePrediction, BertForPreTraining, BertForQuestionAnswering, BertForSequenceClassification, BertForTokenClassification, BertLMHeadModel, BertModel, BlenderbotForCausalLM, BlenderbotForConditionalGeneration, BlenderbotModel, BlenderbotSmallForCausalLM, BlenderbotSmallForConditionalGeneration, BlenderbotSmallModel, BloomForCausalLM, BloomForQuestionAnswering, BloomForSequenceClassification, BloomForTokenClassification, BloomModel, CLIPForImageClassification, CLIPModel, CLIPTextModel, CLIPTextModelWithProjection, CLIPVisionModel, CLIPVisionModelWithProjection, CohereForCausalLM, CohereModel, ConvNextBackbone, ConvNextForImageClassification, ConvNextModel, DebertaForMaskedLM, DebertaForQuestionAnswering, DebertaForSequenceClassification, DebertaForTokenClassification, DebertaModel, DebertaV2ForMaskedLM, DebertaV2ForMultipleChoice, DebertaV2ForQuestionAnswering, DebertaV2ForSequenceClassification, DebertaV2ForTokenClassification, DebertaV2Model, Dinov2Backbone, Dinov2ForImageClassification, Dinov2Model, DistilBertForMaskedLM, DistilBertForMultipleChoice, DistilBertForQuestionAnswering, DistilBertForSequenceClassification, DistilBertForTokenClassification, DistilBertModel, DonutSwinModel, ElectraForCausalLM, ElectraForMaskedLM, ElectraForMultipleChoice, ElectraForPreTraining, ElectraForQuestionAnswering, ElectraForSequenceClassification, ElectraForTokenClassification, ElectraModel, GPT2DoubleHeadsModel, GPT2ForQuestionAnswering, GPT2ForSequenceClassification, GPT2ForTokenClassification, GPT2LMHeadModel, GPT2Model, GPTJForCausalLM, GPTJForQuestionAnswering, GPTJForSequenceClassification, GPTJModel, GPTNeoForCausalLM, GPTNeoForQuestionAnswering, GPTNeoForSequenceClassification, GPTNeoForTokenClassification, GPTNeoModel, GitVisionModel, HieraBackbone, HieraForImageClassification, HieraForPreTraining, HieraModel, HubertForCTC, HubertForSequenceClassification, HubertModel, LayoutLMForMaskedLM, LayoutLMForQuestionAnswering, LayoutLMForSequenceClassification, LayoutLMForTokenClassification, LayoutLMModel, LlamaForCausalLM, LlamaForQuestionAnswering, LlamaForSequenceClassification, LlamaForTokenClassification, LlamaModel, LxmertForPreTraining, LxmertForQuestionAnswering, LxmertModel, M2M100ForConditionalGeneration, M2M100Model, MBartForCausalLM, MBartForConditionalGeneration, MBartForQuestionAnswering, MBartForSequenceClassification, MBartModel, MT5ForConditionalGeneration, MT5ForQuestionAnswering, MT5ForSequenceClassification, MT5ForTokenClassification, MT5Model, MarianForCausalLM, MarianMTModel, MarianModel, MegatronBertForCausalLM, MegatronBertForMaskedLM, MegatronBertForMultipleChoice, MegatronBertForNextSentencePrediction, MegatronBertForPreTraining, MegatronBertForQuestionAnswering, MegatronBertForSequenceClassification, MegatronBertForTokenClassification, MegatronBertModel, MistralForCausalLM, MistralForSequenceClassification, MistralForTokenClassification, MistralModel, MixtralForCausalLM, MixtralForSequenceClassification, MixtralForTokenClassification, MixtralModel, MobileBertForMaskedLM, MobileBertForMultipleChoice, MobileBertForNextSentencePrediction, MobileBertForPreTraining, MobileBertForQuestionAnswering, MobileBertForSequenceClassification, MobileBertForTokenClassification, MobileBertModel, NezhaForMaskedLM, NezhaForMultipleChoice, NezhaForNextSentencePrediction, NezhaForPreTraining, NezhaForQuestionAnswering, NezhaForSequenceClassification, NezhaForTokenClassification, NezhaModel, OPTForCausalLM, OPTForQuestionAnswering, OPTForSequenceClassification, OPTModel, PLBartForCausalLM, PLBartForConditionalGeneration, PLBartForSequenceClassification, PLBartModel, PeftModelForCausalLM, PeftModelForSeq2SeqLM, PegasusForCausalLM, PegasusForConditionalGeneration, PegasusModel, Qwen2ForCausalLM, Qwen2ForSequenceClassification, Qwen2ForTokenClassification, Qwen2Model, Qwen2MoeForCausalLM, Qwen2MoeForSequenceClassification, Qwen2MoeForTokenClassification, Qwen2MoeModel, ResNetBackbone, ResNetForImageClassification, ResNetModel, RobertaForCausalLM, RobertaForMaskedLM, RobertaForMultipleChoice, RobertaForQuestionAnswering, RobertaForSequenceClassification, RobertaForTokenClassification, RobertaModel, SegformerForImageClassification, SegformerForSemanticSegmentation, SegformerModel, Speech2Text2Decoder, Speech2Text2ForCausalLM, Speech2TextForConditionalGeneration, Speech2TextModel, SwinBackbone, SwinForImageClassification, SwinForMaskedImageModeling, SwinModel, T5ForConditionalGeneration, T5ForQuestionAnswering, T5ForSequenceClassification, T5ForTokenClassification, T5Model, TrOCRDecoder, TrOCRForCausalLM, ViTForImageClassification, ViTForMaskedImageModeling, ViTModel, Wav2Vec2ForCTC, Wav2Vec2ForMaskedLM, Wav2Vec2ForPreTraining, Wav2Vec2ForSequenceClassification, Wav2Vec2Model, XGLMForCausalLM, XGLMModel)', 'google/mobilenet_v2_1.0_224 batch=1 (NotImplementedError: Model MobileNetV2ForImageClassification is not supported yet, supported models: AlbertForMaskedLM, AlbertForMultipleChoice, AlbertForPreTraining, AlbertForQuestionAnswering, AlbertForSequenceClassification, AlbertForTokenClassification, AlbertModel, AltCLIPModel, AltCLIPTextModel, AltCLIPVisionModel, BartForCausalLM, BartForConditionalGeneration, BartForQuestionAnswering, BartForSequenceClassification, BartModel, BertForMaskedLM, BertForMultipleChoice, BertForNextSentencePrediction, BertForPreTraining, BertForQuestionAnswering, BertForSequenceClassification, BertForTokenClassification, BertLMHeadModel, BertModel, BlenderbotForCausalLM, BlenderbotForConditionalGeneration, BlenderbotModel, BlenderbotSmallForCausalLM, BlenderbotSmallForConditionalGeneration, BlenderbotSmallModel, BloomForCausalLM, BloomForQuestionAnswering, BloomForSequenceClassification, BloomForTokenClassification, BloomModel, CLIPForImageClassification, CLIPModel, CLIPTextModel, CLIPTextModelWithProjection, CLIPVisionModel, CLIPVisionModelWithProjection, CohereForCausalLM, CohereModel, ConvNextBackbone, ConvNextForImageClassification, ConvNextModel, DebertaForMaskedLM, DebertaForQuestionAnswering, DebertaForSequenceClassification, DebertaForTokenClassification, DebertaModel, DebertaV2ForMaskedLM, DebertaV2ForMultipleChoice, DebertaV2ForQuestionAnswering, DebertaV2ForSequenceClassification, DebertaV2ForTokenClassification, DebertaV2Model, Dinov2Backbone, Dinov2ForImageClassification, Dinov2Model, DistilBertForMaskedLM, DistilBertForMultipleChoice, DistilBertForQuestionAnswering, DistilBertForSequenceClassification, DistilBertForTokenClassification, DistilBertModel, DonutSwinModel, ElectraForCausalLM, ElectraForMaskedLM, ElectraForMultipleChoice, ElectraForPreTraining, ElectraForQuestionAnswering, ElectraForSequenceClassification, ElectraForTokenClassification, ElectraModel, GPT2DoubleHeadsModel, GPT2ForQuestionAnswering, GPT2ForSequenceClassification, GPT2ForTokenClassification, GPT2LMHeadModel, GPT2Model, GPTJForCausalLM, GPTJForQuestionAnswering, GPTJForSequenceClassification, GPTJModel, GPTNeoForCausalLM, GPTNeoForQuestionAnswering, GPTNeoForSequenceClassification, GPTNeoForTokenClassification, GPTNeoModel, GitVisionModel, HieraBackbone, HieraForImageClassification, HieraForPreTraining, HieraModel, HubertForCTC, HubertForSequenceClassification, HubertModel, LayoutLMForMaskedLM, LayoutLMForQuestionAnswering, LayoutLMForSequenceClassification, LayoutLMForTokenClassification, LayoutLMModel, LlamaForCausalLM, LlamaForQuestionAnswering, LlamaForSequenceClassification, LlamaForTokenClassification, LlamaModel, LxmertForPreTraining, LxmertForQuestionAnswering, LxmertModel, M2M100ForConditionalGeneration, M2M100Model, MBartForCausalLM, MBartForConditionalGeneration, MBartForQuestionAnswering, MBartForSequenceClassification, MBartModel, MT5ForConditionalGeneration, MT5ForQuestionAnswering, MT5ForSequenceClassification, MT5ForTokenClassification, MT5Model, MarianForCausalLM, MarianMTModel, MarianModel, MegatronBertForCausalLM, MegatronBertForMaskedLM, MegatronBertForMultipleChoice, MegatronBertForNextSentencePrediction, MegatronBertForPreTraining, MegatronBertForQuestionAnswering, MegatronBertForSequenceClassification, MegatronBertForTokenClassification, MegatronBertModel, MistralForCausalLM, MistralForSequenceClassification, MistralForTokenClassification, MistralModel, MixtralForCausalLM, MixtralForSequenceClassification, MixtralForTokenClassification, MixtralModel, MobileBertForMaskedLM, MobileBertForMultipleChoice, MobileBertForNextSentencePrediction, MobileBertForPreTraining, MobileBertForQuestionAnswering, MobileBertForSequenceClassification, MobileBertForTokenClassification, MobileBertModel, NezhaForMaskedLM, NezhaForMultipleChoice, NezhaForNextSentencePrediction, NezhaForPreTraining, NezhaForQuestionAnswering, NezhaForSequenceClassification, NezhaForTokenClassification, NezhaModel, OPTForCausalLM, OPTForQuestionAnswering, OPTForSequenceClassification, OPTModel, PLBartForCausalLM, PLBartForConditionalGeneration, PLBartForSequenceClassification, PLBartModel, PeftModelForCausalLM, PeftModelForSeq2SeqLM, PegasusForCausalLM, PegasusForConditionalGeneration, PegasusModel, Qwen2ForCausalLM, Qwen2ForSequenceClassification, Qwen2ForTokenClassification, Qwen2Model, Qwen2MoeForCausalLM, Qwen2MoeForSequenceClassification, Qwen2MoeForTokenClassification, Qwen2MoeModel, ResNetBackbone, ResNetForImageClassification, ResNetModel, RobertaForCausalLM, RobertaForMaskedLM, RobertaForMultipleChoice, RobertaForQuestionAnswering, RobertaForSequenceClassification, RobertaForTokenClassification, RobertaModel, SegformerForImageClassification, SegformerForSemanticSegmentation, SegformerModel, Speech2Text2Decoder, Speech2Text2ForCausalLM, Speech2TextForConditionalGeneration, Speech2TextModel, SwinBackbone, SwinForImageClassification, SwinForMaskedImageModeling, SwinModel, T5ForConditionalGeneration, T5ForQuestionAnswering, T5ForSequenceClassification, T5ForTokenClassification, T5Model, TrOCRDecoder, TrOCRForCausalLM, ViTForImageClassification, ViTForMaskedImageModeling, ViTModel, Wav2Vec2ForCTC, Wav2Vec2ForMaskedLM, Wav2Vec2ForPreTraining, Wav2Vec2ForSequenceClassification, Wav2Vec2Model, XGLMForCausalLM, XGLMModel)', 'google/mobilenet_v2_1.0_224 batch=8 (NotImplementedError: Model MobileNetV2ForImageClassification is not supported yet, supported models: AlbertForMaskedLM, AlbertForMultipleChoice, AlbertForPreTraining, AlbertForQuestionAnswering, AlbertForSequenceClassification, AlbertForTokenClassification, AlbertModel, AltCLIPModel, AltCLIPTextModel, AltCLIPVisionModel, BartForCausalLM, BartForConditionalGeneration, BartForQuestionAnswering, BartForSequenceClassification, BartModel, BertForMaskedLM, BertForMultipleChoice, BertForNextSentencePrediction, BertForPreTraining, BertForQuestionAnswering, BertForSequenceClassification, BertForTokenClassification, BertLMHeadModel, BertModel, BlenderbotForCausalLM, BlenderbotForConditionalGeneration, BlenderbotModel, BlenderbotSmallForCausalLM, BlenderbotSmallForConditionalGeneration, BlenderbotSmallModel, BloomForCausalLM, BloomForQuestionAnswering, BloomForSequenceClassification, BloomForTokenClassification, BloomModel, CLIPForImageClassification, CLIPModel, CLIPTextModel, CLIPTextModelWithProjection, CLIPVisionModel, CLIPVisionModelWithProjection, CohereForCausalLM, CohereModel, ConvNextBackbone, ConvNextForImageClassification, ConvNextModel, DebertaForMaskedLM, DebertaForQuestionAnswering, DebertaForSequenceClassification, DebertaForTokenClassification, DebertaModel, DebertaV2ForMaskedLM, DebertaV2ForMultipleChoice, DebertaV2ForQuestionAnswering, DebertaV2ForSequenceClassification, DebertaV2ForTokenClassification, DebertaV2Model, Dinov2Backbone, Dinov2ForImageClassification, Dinov2Model, DistilBertForMaskedLM, DistilBertForMultipleChoice, DistilBertForQuestionAnswering, DistilBertForSequenceClassification, DistilBertForTokenClassification, DistilBertModel, DonutSwinModel, ElectraForCausalLM, ElectraForMaskedLM, ElectraForMultipleChoice, ElectraForPreTraining, ElectraForQuestionAnswering, ElectraForSequenceClassification, ElectraForTokenClassification, ElectraModel, GPT2DoubleHeadsModel, GPT2ForQuestionAnswering, GPT2ForSequenceClassification, GPT2ForTokenClassification, GPT2LMHeadModel, GPT2Model, GPTJForCausalLM, GPTJForQuestionAnswering, GPTJForSequenceClassification, GPTJModel, GPTNeoForCausalLM, GPTNeoForQuestionAnswering, GPTNeoForSequenceClassification, GPTNeoForTokenClassification, GPTNeoModel, GitVisionModel, HieraBackbone, HieraForImageClassification, HieraForPreTraining, HieraModel, HubertForCTC, HubertForSequenceClassification, HubertModel, LayoutLMForMaskedLM, LayoutLMForQuestionAnswering, LayoutLMForSequenceClassification, LayoutLMForTokenClassification, LayoutLMModel, LlamaForCausalLM, LlamaForQuestionAnswering, LlamaForSequenceClassification, LlamaForTokenClassification, LlamaModel, LxmertForPreTraining, LxmertForQuestionAnswering, LxmertModel, M2M100ForConditionalGeneration, M2M100Model, MBartForCausalLM, MBartForConditionalGeneration, MBartForQuestionAnswering, MBartForSequenceClassification, MBartModel, MT5ForConditionalGeneration, MT5ForQuestionAnswering, MT5ForSequenceClassification, MT5ForTokenClassification, MT5Model, MarianForCausalLM, MarianMTModel, MarianModel, MegatronBertForCausalLM, MegatronBertForMaskedLM, MegatronBertForMultipleChoice, MegatronBertForNextSentencePrediction, MegatronBertForPreTraining, MegatronBertForQuestionAnswering, MegatronBertForSequenceClassification, MegatronBertForTokenClassification, MegatronBertModel, MistralForCausalLM, MistralForSequenceClassification, MistralForTokenClassification, MistralModel, MixtralForCausalLM, MixtralForSequenceClassification, MixtralForTokenClassification, MixtralModel, MobileBertForMaskedLM, MobileBertForMultipleChoice, MobileBertForNextSentencePrediction, MobileBertForPreTraining, MobileBertForQuestionAnswering, MobileBertForSequenceClassification, MobileBertForTokenClassification, MobileBertModel, NezhaForMaskedLM, NezhaForMultipleChoice, NezhaForNextSentencePrediction, NezhaForPreTraining, NezhaForQuestionAnswering, NezhaForSequenceClassification, NezhaForTokenClassification, NezhaModel, OPTForCausalLM, OPTForQuestionAnswering, OPTForSequenceClassification, OPTModel, PLBartForCausalLM, PLBartForConditionalGeneration, PLBartForSequenceClassification, PLBartModel, PeftModelForCausalLM, PeftModelForSeq2SeqLM, PegasusForCausalLM, PegasusForConditionalGeneration, PegasusModel, Qwen2ForCausalLM, Qwen2ForSequenceClassification, Qwen2ForTokenClassification, Qwen2Model, Qwen2MoeForCausalLM, Qwen2MoeForSequenceClassification, Qwen2MoeForTokenClassification, Qwen2MoeModel, ResNetBackbone, ResNetForImageClassification, ResNetModel, RobertaForCausalLM, RobertaForMaskedLM, RobertaForMultipleChoice, RobertaForQuestionAnswering, RobertaForSequenceClassification, RobertaForTokenClassification, RobertaModel, SegformerForImageClassification, SegformerForSemanticSegmentation, SegformerModel, Speech2Text2Decoder, Speech2Text2ForCausalLM, Speech2TextForConditionalGeneration, Speech2TextModel, SwinBackbone, SwinForImageClassification, SwinForMaskedImageModeling, SwinModel, T5ForConditionalGeneration, T5ForQuestionAnswering, T5ForSequenceClassification, T5ForTokenClassification, T5Model, TrOCRDecoder, TrOCRForCausalLM, ViTForImageClassification, ViTForMaskedImageModeling, ViTModel, Wav2Vec2ForCTC, Wav2Vec2ForMaskedLM, Wav2Vec2ForPreTraining, Wav2Vec2ForSequenceClassification, Wav2Vec2Model, XGLMForCausalLM, XGLMModel)', 'google/mobilenet_v2_1.0_224 batch=16 (NotImplementedError: Model MobileNetV2ForImageClassification is not supported yet, supported models: AlbertForMaskedLM, AlbertForMultipleChoice, AlbertForPreTraining, AlbertForQuestionAnswering, AlbertForSequenceClassification, AlbertForTokenClassification, AlbertModel, AltCLIPModel, AltCLIPTextModel, AltCLIPVisionModel, BartForCausalLM, BartForConditionalGeneration, BartForQuestionAnswering, BartForSequenceClassification, BartModel, BertForMaskedLM, BertForMultipleChoice, BertForNextSentencePrediction, BertForPreTraining, BertForQuestionAnswering, BertForSequenceClassification, BertForTokenClassification, BertLMHeadModel, BertModel, BlenderbotForCausalLM, BlenderbotForConditionalGeneration, BlenderbotModel, BlenderbotSmallForCausalLM, BlenderbotSmallForConditionalGeneration, BlenderbotSmallModel, BloomForCausalLM, BloomForQuestionAnswering, BloomForSequenceClassification, BloomForTokenClassification, BloomModel, CLIPForImageClassification, CLIPModel, CLIPTextModel, CLIPTextModelWithProjection, CLIPVisionModel, CLIPVisionModelWithProjection, CohereForCausalLM, CohereModel, ConvNextBackbone, ConvNextForImageClassification, ConvNextModel, DebertaForMaskedLM, DebertaForQuestionAnswering, DebertaForSequenceClassification, DebertaForTokenClassification, DebertaModel, DebertaV2ForMaskedLM, DebertaV2ForMultipleChoice, DebertaV2ForQuestionAnswering, DebertaV2ForSequenceClassification, DebertaV2ForTokenClassification, DebertaV2Model, Dinov2Backbone, Dinov2ForImageClassification, Dinov2Model, DistilBertForMaskedLM, DistilBertForMultipleChoice, DistilBertForQuestionAnswering, DistilBertForSequenceClassification, DistilBertForTokenClassification, DistilBertModel, DonutSwinModel, ElectraForCausalLM, ElectraForMaskedLM, ElectraForMultipleChoice, ElectraForPreTraining, ElectraForQuestionAnswering, ElectraForSequenceClassification, ElectraForTokenClassification, ElectraModel, GPT2DoubleHeadsModel, GPT2ForQuestionAnswering, GPT2ForSequenceClassification, GPT2ForTokenClassification, GPT2LMHeadModel, GPT2Model, GPTJForCausalLM, GPTJForQuestionAnswering, GPTJForSequenceClassification, GPTJModel, GPTNeoForCausalLM, GPTNeoForQuestionAnswering, GPTNeoForSequenceClassification, GPTNeoForTokenClassification, GPTNeoModel, GitVisionModel, HieraBackbone, HieraForImageClassification, HieraForPreTraining, HieraModel, HubertForCTC, HubertForSequenceClassification, HubertModel, LayoutLMForMaskedLM, LayoutLMForQuestionAnswering, LayoutLMForSequenceClassification, LayoutLMForTokenClassification, LayoutLMModel, LlamaForCausalLM, LlamaForQuestionAnswering, LlamaForSequenceClassification, LlamaForTokenClassification, LlamaModel, LxmertForPreTraining, LxmertForQuestionAnswering, LxmertModel, M2M100ForConditionalGeneration, M2M100Model, MBartForCausalLM, MBartForConditionalGeneration, MBartForQuestionAnswering, MBartForSequenceClassification, MBartModel, MT5ForConditionalGeneration, MT5ForQuestionAnswering, MT5ForSequenceClassification, MT5ForTokenClassification, MT5Model, MarianForCausalLM, MarianMTModel, MarianModel, MegatronBertForCausalLM, MegatronBertForMaskedLM, MegatronBertForMultipleChoice, MegatronBertForNextSentencePrediction, MegatronBertForPreTraining, MegatronBertForQuestionAnswering, MegatronBertForSequenceClassification, MegatronBertForTokenClassification, MegatronBertModel, MistralForCausalLM, MistralForSequenceClassification, MistralForTokenClassification, MistralModel, MixtralForCausalLM, MixtralForSequenceClassification, MixtralForTokenClassification, MixtralModel, MobileBertForMaskedLM, MobileBertForMultipleChoice, MobileBertForNextSentencePrediction, MobileBertForPreTraining, MobileBertForQuestionAnswering, MobileBertForSequenceClassification, MobileBertForTokenClassification, MobileBertModel, NezhaForMaskedLM, NezhaForMultipleChoice, NezhaForNextSentencePrediction, NezhaForPreTraining, NezhaForQuestionAnswering, NezhaForSequenceClassification, NezhaForTokenClassification, NezhaModel, OPTForCausalLM, OPTForQuestionAnswering, OPTForSequenceClassification, OPTModel, PLBartForCausalLM, PLBartForConditionalGeneration, PLBartForSequenceClassification, PLBartModel, PeftModelForCausalLM, PeftModelForSeq2SeqLM, PegasusForCausalLM, PegasusForConditionalGeneration, PegasusModel, Qwen2ForCausalLM, Qwen2ForSequenceClassification, Qwen2ForTokenClassification, Qwen2Model, Qwen2MoeForCausalLM, Qwen2MoeForSequenceClassification, Qwen2MoeForTokenClassification, Qwen2MoeModel, ResNetBackbone, ResNetForImageClassification, ResNetModel, RobertaForCausalLM, RobertaForMaskedLM, RobertaForMultipleChoice, RobertaForQuestionAnswering, RobertaForSequenceClassification, RobertaForTokenClassification, RobertaModel, SegformerForImageClassification, SegformerForSemanticSegmentation, SegformerModel, Speech2Text2Decoder, Speech2Text2ForCausalLM, Speech2TextForConditionalGeneration, Speech2TextModel, SwinBackbone, SwinForImageClassification, SwinForMaskedImageModeling, SwinModel, T5ForConditionalGeneration, T5ForQuestionAnswering, T5ForSequenceClassification, T5ForTokenClassification, T5Model, TrOCRDecoder, TrOCRForCausalLM, ViTForImageClassification, ViTForMaskedImageModeling, ViTModel, Wav2Vec2ForCTC, Wav2Vec2ForMaskedLM, Wav2Vec2ForPreTraining, Wav2Vec2ForSequenceClassification, Wav2Vec2Model, XGLMForCausalLM, XGLMModel)', 'google/mobilenet_v2_1.0_224 batch=32 (NotImplementedError: Model MobileNetV2ForImageClassification is not supported yet, supported models: AlbertForMaskedLM, AlbertForMultipleChoice, AlbertForPreTraining, AlbertForQuestionAnswering, AlbertForSequenceClassification, AlbertForTokenClassification, AlbertModel, AltCLIPModel, AltCLIPTextModel, AltCLIPVisionModel, BartForCausalLM, BartForConditionalGeneration, BartForQuestionAnswering, BartForSequenceClassification, BartModel, BertForMaskedLM, BertForMultipleChoice, BertForNextSentencePrediction, BertForPreTraining, BertForQuestionAnswering, BertForSequenceClassification, BertForTokenClassification, BertLMHeadModel, BertModel, BlenderbotForCausalLM, BlenderbotForConditionalGeneration, BlenderbotModel, BlenderbotSmallForCausalLM, BlenderbotSmallForConditionalGeneration, BlenderbotSmallModel, BloomForCausalLM, BloomForQuestionAnswering, BloomForSequenceClassification, BloomForTokenClassification, BloomModel, CLIPForImageClassification, CLIPModel, CLIPTextModel, CLIPTextModelWithProjection, CLIPVisionModel, CLIPVisionModelWithProjection, CohereForCausalLM, CohereModel, ConvNextBackbone, ConvNextForImageClassification, ConvNextModel, DebertaForMaskedLM, DebertaForQuestionAnswering, DebertaForSequenceClassification, DebertaForTokenClassification, DebertaModel, DebertaV2ForMaskedLM, DebertaV2ForMultipleChoice, DebertaV2ForQuestionAnswering, DebertaV2ForSequenceClassification, DebertaV2ForTokenClassification, DebertaV2Model, Dinov2Backbone, Dinov2ForImageClassification, Dinov2Model, DistilBertForMaskedLM, DistilBertForMultipleChoice, DistilBertForQuestionAnswering, DistilBertForSequenceClassification, DistilBertForTokenClassification, DistilBertModel, DonutSwinModel, ElectraForCausalLM, ElectraForMaskedLM, ElectraForMultipleChoice, ElectraForPreTraining, ElectraForQuestionAnswering, ElectraForSequenceClassification, ElectraForTokenClassification, ElectraModel, GPT2DoubleHeadsModel, GPT2ForQuestionAnswering, GPT2ForSequenceClassification, GPT2ForTokenClassification, GPT2LMHeadModel, GPT2Model, GPTJForCausalLM, GPTJForQuestionAnswering, GPTJForSequenceClassification, GPTJModel, GPTNeoForCausalLM, GPTNeoForQuestionAnswering, GPTNeoForSequenceClassification, GPTNeoForTokenClassification, GPTNeoModel, GitVisionModel, HieraBackbone, HieraForImageClassification, HieraForPreTraining, HieraModel, HubertForCTC, HubertForSequenceClassification, HubertModel, LayoutLMForMaskedLM, LayoutLMForQuestionAnswering, LayoutLMForSequenceClassification, LayoutLMForTokenClassification, LayoutLMModel, LlamaForCausalLM, LlamaForQuestionAnswering, LlamaForSequenceClassification, LlamaForTokenClassification, LlamaModel, LxmertForPreTraining, LxmertForQuestionAnswering, LxmertModel, M2M100ForConditionalGeneration, M2M100Model, MBartForCausalLM, MBartForConditionalGeneration, MBartForQuestionAnswering, MBartForSequenceClassification, MBartModel, MT5ForConditionalGeneration, MT5ForQuestionAnswering, MT5ForSequenceClassification, MT5ForTokenClassification, MT5Model, MarianForCausalLM, MarianMTModel, MarianModel, MegatronBertForCausalLM, MegatronBertForMaskedLM, MegatronBertForMultipleChoice, MegatronBertForNextSentencePrediction, MegatronBertForPreTraining, MegatronBertForQuestionAnswering, MegatronBertForSequenceClassification, MegatronBertForTokenClassification, MegatronBertModel, MistralForCausalLM, MistralForSequenceClassification, MistralForTokenClassification, MistralModel, MixtralForCausalLM, MixtralForSequenceClassification, MixtralForTokenClassification, MixtralModel, MobileBertForMaskedLM, MobileBertForMultipleChoice, MobileBertForNextSentencePrediction, MobileBertForPreTraining, MobileBertForQuestionAnswering, MobileBertForSequenceClassification, MobileBertForTokenClassification, MobileBertModel, NezhaForMaskedLM, NezhaForMultipleChoice, NezhaForNextSentencePrediction, NezhaForPreTraining, NezhaForQuestionAnswering, NezhaForSequenceClassification, NezhaForTokenClassification, NezhaModel, OPTForCausalLM, OPTForQuestionAnswering, OPTForSequenceClassification, OPTModel, PLBartForCausalLM, PLBartForConditionalGeneration, PLBartForSequenceClassification, PLBartModel, PeftModelForCausalLM, PeftModelForSeq2SeqLM, PegasusForCausalLM, PegasusForConditionalGeneration, PegasusModel, Qwen2ForCausalLM, Qwen2ForSequenceClassification, Qwen2ForTokenClassification, Qwen2Model, Qwen2MoeForCausalLM, Qwen2MoeForSequenceClassification, Qwen2MoeForTokenClassification, Qwen2MoeModel, ResNetBackbone, ResNetForImageClassification, ResNetModel, RobertaForCausalLM, RobertaForMaskedLM, RobertaForMultipleChoice, RobertaForQuestionAnswering, RobertaForSequenceClassification, RobertaForTokenClassification, RobertaModel, SegformerForImageClassification, SegformerForSemanticSegmentation, SegformerModel, Speech2Text2Decoder, Speech2Text2ForCausalLM, Speech2TextForConditionalGeneration, Speech2TextModel, SwinBackbone, SwinForImageClassification, SwinForMaskedImageModeling, SwinModel, T5ForConditionalGeneration, T5ForQuestionAnswering, T5ForSequenceClassification, T5ForTokenClassification, T5Model, TrOCRDecoder, TrOCRForCausalLM, ViTForImageClassification, ViTForMaskedImageModeling, ViTModel, Wav2Vec2ForCTC, Wav2Vec2ForMaskedLM, Wav2Vec2ForPreTraining, Wav2Vec2ForSequenceClassification, Wav2Vec2Model, XGLMForCausalLM, XGLMModel)', 'google/mobilenet_v2_1.0_224 batch=64 (NotImplementedError: Model MobileNetV2ForImageClassification is not supported yet, supported models: AlbertForMaskedLM, AlbertForMultipleChoice, AlbertForPreTraining, AlbertForQuestionAnswering, AlbertForSequenceClassification, AlbertForTokenClassification, AlbertModel, AltCLIPModel, AltCLIPTextModel, AltCLIPVisionModel, BartForCausalLM, BartForConditionalGeneration, BartForQuestionAnswering, BartForSequenceClassification, BartModel, BertForMaskedLM, BertForMultipleChoice, BertForNextSentencePrediction, BertForPreTraining, BertForQuestionAnswering, BertForSequenceClassification, BertForTokenClassification, BertLMHeadModel, BertModel, BlenderbotForCausalLM, BlenderbotForConditionalGeneration, BlenderbotModel, BlenderbotSmallForCausalLM, BlenderbotSmallForConditionalGeneration, BlenderbotSmallModel, BloomForCausalLM, BloomForQuestionAnswering, BloomForSequenceClassification, BloomForTokenClassification, BloomModel, CLIPForImageClassification, CLIPModel, CLIPTextModel, CLIPTextModelWithProjection, CLIPVisionModel, CLIPVisionModelWithProjection, CohereForCausalLM, CohereModel, ConvNextBackbone, ConvNextForImageClassification, ConvNextModel, DebertaForMaskedLM, DebertaForQuestionAnswering, DebertaForSequenceClassification, DebertaForTokenClassification, DebertaModel, DebertaV2ForMaskedLM, DebertaV2ForMultipleChoice, DebertaV2ForQuestionAnswering, DebertaV2ForSequenceClassification, DebertaV2ForTokenClassification, DebertaV2Model, Dinov2Backbone, Dinov2ForImageClassification, Dinov2Model, DistilBertForMaskedLM, DistilBertForMultipleChoice, DistilBertForQuestionAnswering, DistilBertForSequenceClassification, DistilBertForTokenClassification, DistilBertModel, DonutSwinModel, ElectraForCausalLM, ElectraForMaskedLM, ElectraForMultipleChoice, ElectraForPreTraining, ElectraForQuestionAnswering, ElectraForSequenceClassification, ElectraForTokenClassification, ElectraModel, GPT2DoubleHeadsModel, GPT2ForQuestionAnswering, GPT2ForSequenceClassification, GPT2ForTokenClassification, GPT2LMHeadModel, GPT2Model, GPTJForCausalLM, GPTJForQuestionAnswering, GPTJForSequenceClassification, GPTJModel, GPTNeoForCausalLM, GPTNeoForQuestionAnswering, GPTNeoForSequenceClassification, GPTNeoForTokenClassification, GPTNeoModel, GitVisionModel, HieraBackbone, HieraForImageClassification, HieraForPreTraining, HieraModel, HubertForCTC, HubertForSequenceClassification, HubertModel, LayoutLMForMaskedLM, LayoutLMForQuestionAnswering, LayoutLMForSequenceClassification, LayoutLMForTokenClassification, LayoutLMModel, LlamaForCausalLM, LlamaForQuestionAnswering, LlamaForSequenceClassification, LlamaForTokenClassification, LlamaModel, LxmertForPreTraining, LxmertForQuestionAnswering, LxmertModel, M2M100ForConditionalGeneration, M2M100Model, MBartForCausalLM, MBartForConditionalGeneration, MBartForQuestionAnswering, MBartForSequenceClassification, MBartModel, MT5ForConditionalGeneration, MT5ForQuestionAnswering, MT5ForSequenceClassification, MT5ForTokenClassification, MT5Model, MarianForCausalLM, MarianMTModel, MarianModel, MegatronBertForCausalLM, MegatronBertForMaskedLM, MegatronBertForMultipleChoice, MegatronBertForNextSentencePrediction, MegatronBertForPreTraining, MegatronBertForQuestionAnswering, MegatronBertForSequenceClassification, MegatronBertForTokenClassification, MegatronBertModel, MistralForCausalLM, MistralForSequenceClassification, MistralForTokenClassification, MistralModel, MixtralForCausalLM, MixtralForSequenceClassification, MixtralForTokenClassification, MixtralModel, MobileBertForMaskedLM, MobileBertForMultipleChoice, MobileBertForNextSentencePrediction, MobileBertForPreTraining, MobileBertForQuestionAnswering, MobileBertForSequenceClassification, MobileBertForTokenClassification, MobileBertModel, NezhaForMaskedLM, NezhaForMultipleChoice, NezhaForNextSentencePrediction, NezhaForPreTraining, NezhaForQuestionAnswering, NezhaForSequenceClassification, NezhaForTokenClassification, NezhaModel, OPTForCausalLM, OPTForQuestionAnswering, OPTForSequenceClassification, OPTModel, PLBartForCausalLM, PLBartForConditionalGeneration, PLBartForSequenceClassification, PLBartModel, PeftModelForCausalLM, PeftModelForSeq2SeqLM, PegasusForCausalLM, PegasusForConditionalGeneration, PegasusModel, Qwen2ForCausalLM, Qwen2ForSequenceClassification, Qwen2ForTokenClassification, Qwen2Model, Qwen2MoeForCausalLM, Qwen2MoeForSequenceClassification, Qwen2MoeForTokenClassification, Qwen2MoeModel, ResNetBackbone, ResNetForImageClassification, ResNetModel, RobertaForCausalLM, RobertaForMaskedLM, RobertaForMultipleChoice, RobertaForQuestionAnswering, RobertaForSequenceClassification, RobertaForTokenClassification, RobertaModel, SegformerForImageClassification, SegformerForSemanticSegmentation, SegformerModel, Speech2Text2Decoder, Speech2Text2ForCausalLM, Speech2TextForConditionalGeneration, Speech2TextModel, SwinBackbone, SwinForImageClassification, SwinForMaskedImageModeling, SwinModel, T5ForConditionalGeneration, T5ForQuestionAnswering, T5ForSequenceClassification, T5ForTokenClassification, T5Model, TrOCRDecoder, TrOCRForCausalLM, ViTForImageClassification, ViTForMaskedImageModeling, ViTModel, Wav2Vec2ForCTC, Wav2Vec2ForMaskedLM, Wav2Vec2ForPreTraining, Wav2Vec2ForSequenceClassification, Wav2Vec2Model, XGLMForCausalLM, XGLMModel)', 'google/mobilenet_v2_1.0_224 batch=128 (NotImplementedError: Model MobileNetV2ForImageClassification is not supported yet, supported models: AlbertForMaskedLM, AlbertForMultipleChoice, AlbertForPreTraining, AlbertForQuestionAnswering, AlbertForSequenceClassification, AlbertForTokenClassification, AlbertModel, AltCLIPModel, AltCLIPTextModel, AltCLIPVisionModel, BartForCausalLM, BartForConditionalGeneration, BartForQuestionAnswering, BartForSequenceClassification, BartModel, BertForMaskedLM, BertForMultipleChoice, BertForNextSentencePrediction, BertForPreTraining, BertForQuestionAnswering, BertForSequenceClassification, BertForTokenClassification, BertLMHeadModel, BertModel, BlenderbotForCausalLM, BlenderbotForConditionalGeneration, BlenderbotModel, BlenderbotSmallForCausalLM, BlenderbotSmallForConditionalGeneration, BlenderbotSmallModel, BloomForCausalLM, BloomForQuestionAnswering, BloomForSequenceClassification, BloomForTokenClassification, BloomModel, CLIPForImageClassification, CLIPModel, CLIPTextModel, CLIPTextModelWithProjection, CLIPVisionModel, CLIPVisionModelWithProjection, CohereForCausalLM, CohereModel, ConvNextBackbone, ConvNextForImageClassification, ConvNextModel, DebertaForMaskedLM, DebertaForQuestionAnswering, DebertaForSequenceClassification, DebertaForTokenClassification, DebertaModel, DebertaV2ForMaskedLM, DebertaV2ForMultipleChoice, DebertaV2ForQuestionAnswering, DebertaV2ForSequenceClassification, DebertaV2ForTokenClassification, DebertaV2Model, Dinov2Backbone, Dinov2ForImageClassification, Dinov2Model, DistilBertForMaskedLM, DistilBertForMultipleChoice, DistilBertForQuestionAnswering, DistilBertForSequenceClassification, DistilBertForTokenClassification, DistilBertModel, DonutSwinModel, ElectraForCausalLM, ElectraForMaskedLM, ElectraForMultipleChoice, ElectraForPreTraining, ElectraForQuestionAnswering, ElectraForSequenceClassification, ElectraForTokenClassification, ElectraModel, GPT2DoubleHeadsModel, GPT2ForQuestionAnswering, GPT2ForSequenceClassification, GPT2ForTokenClassification, GPT2LMHeadModel, GPT2Model, GPTJForCausalLM, GPTJForQuestionAnswering, GPTJForSequenceClassification, GPTJModel, GPTNeoForCausalLM, GPTNeoForQuestionAnswering, GPTNeoForSequenceClassification, GPTNeoForTokenClassification, GPTNeoModel, GitVisionModel, HieraBackbone, HieraForImageClassification, HieraForPreTraining, HieraModel, HubertForCTC, HubertForSequenceClassification, HubertModel, LayoutLMForMaskedLM, LayoutLMForQuestionAnswering, LayoutLMForSequenceClassification, LayoutLMForTokenClassification, LayoutLMModel, LlamaForCausalLM, LlamaForQuestionAnswering, LlamaForSequenceClassification, LlamaForTokenClassification, LlamaModel, LxmertForPreTraining, LxmertForQuestionAnswering, LxmertModel, M2M100ForConditionalGeneration, M2M100Model, MBartForCausalLM, MBartForConditionalGeneration, MBartForQuestionAnswering, MBartForSequenceClassification, MBartModel, MT5ForConditionalGeneration, MT5ForQuestionAnswering, MT5ForSequenceClassification, MT5ForTokenClassification, MT5Model, MarianForCausalLM, MarianMTModel, MarianModel, MegatronBertForCausalLM, MegatronBertForMaskedLM, MegatronBertForMultipleChoice, MegatronBertForNextSentencePrediction, MegatronBertForPreTraining, MegatronBertForQuestionAnswering, MegatronBertForSequenceClassification, MegatronBertForTokenClassification, MegatronBertModel, MistralForCausalLM, MistralForSequenceClassification, MistralForTokenClassification, MistralModel, MixtralForCausalLM, MixtralForSequenceClassification, MixtralForTokenClassification, MixtralModel, MobileBertForMaskedLM, MobileBertForMultipleChoice, MobileBertForNextSentencePrediction, MobileBertForPreTraining, MobileBertForQuestionAnswering, MobileBertForSequenceClassification, MobileBertForTokenClassification, MobileBertModel, NezhaForMaskedLM, NezhaForMultipleChoice, NezhaForNextSentencePrediction, NezhaForPreTraining, NezhaForQuestionAnswering, NezhaForSequenceClassification, NezhaForTokenClassification, NezhaModel, OPTForCausalLM, OPTForQuestionAnswering, OPTForSequenceClassification, OPTModel, PLBartForCausalLM, PLBartForConditionalGeneration, PLBartForSequenceClassification, PLBartModel, PeftModelForCausalLM, PeftModelForSeq2SeqLM, PegasusForCausalLM, PegasusForConditionalGeneration, PegasusModel, Qwen2ForCausalLM, Qwen2ForSequenceClassification, Qwen2ForTokenClassification, Qwen2Model, Qwen2MoeForCausalLM, Qwen2MoeForSequenceClassification, Qwen2MoeForTokenClassification, Qwen2MoeModel, ResNetBackbone, ResNetForImageClassification, ResNetModel, RobertaForCausalLM, RobertaForMaskedLM, RobertaForMultipleChoice, RobertaForQuestionAnswering, RobertaForSequenceClassification, RobertaForTokenClassification, RobertaModel, SegformerForImageClassification, SegformerForSemanticSegmentation, SegformerModel, Speech2Text2Decoder, Speech2Text2ForCausalLM, Speech2TextForConditionalGeneration, Speech2TextModel, SwinBackbone, SwinForImageClassification, SwinForMaskedImageModeling, SwinModel, T5ForConditionalGeneration, T5ForQuestionAnswering, T5ForSequenceClassification, T5ForTokenClassification, T5Model, TrOCRDecoder, TrOCRForCausalLM, ViTForImageClassification, ViTForMaskedImageModeling, ViTModel, Wav2Vec2ForCTC, Wav2Vec2ForMaskedLM, Wav2Vec2ForPreTraining, Wav2Vec2ForSequenceClassification, Wav2Vec2Model, XGLMForCausalLM, XGLMModel)']

## 6. 2라운드 대조 (schema v7)

오차 = (예측 − 실측) ÷ 실측. 처리량 오차는 **측정 기준(`measured_basis`)** 에 따른다: `single` = 2라운드 그 외 조건(A, 측정 5회 중앙값), `steady` = C 를 잰 대표 조건. 2라운드의 처리량 오차는 single 기준이다 — 1라운드에서 C/A ≈ 1 을 확인했기 때문 (대표 조건 C/A 는 `analyze` 의 `representative_ca.md`). p90 오차는 기록만 하고 요약 판정에 쓰지 않는다 (예측기가 `p90_status=diagnostic_uncalibrated` 로 표시).
지연은 배치 하나의 처리 시간이다. 요청이 대기열에서 기다리는 시간은 포함하지 않는다.

### 6.1 generate — 요청 지연·prefill·decode 상세

| model | batch | 기준 | 예측 지연 | 실측 지연 | 지연 오차 | prefill 예측/실측 | prefill 오차 | decode 예측/실측 | decode 오차 | TPOT 오차 | 처리량 오차 | 비고 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=128] | 1 | single | 3777.3 | 3515.9 | +7.4% | 27.8/27.5 | +1.1% | 3749.5/3488.0 | +7.5% | +7.5% | -6.9% |  |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=128] | 8 | single | 3921.4 | 3584.2 | +9.4% | 73.2/70.9 | +3.2% | 3848.2/3512.9 | +9.5% | +9.5% | -8.6% |  |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=128] | 16 | single | 3989.0 | 3634.7 | +9.7% | 127.9/123.3 | +3.7% | 3861.1/3511.0 | +10.0% | +10.0% | -8.9% |  |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=128] | 32 | single | 4216.8 | 3830.8 | +10.1% | 247.7/251.0 | -1.3% | 3969.1/3579.4 | +10.9% | +10.9% | -9.2% |  |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=128] | 64 | single | 4749.7 | 4109.6 | +15.6% | 490.6/475.3 | +3.2% | 4259.1/3633.9 | +17.2% | +17.2% | -13.5% |  |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=128] | 128 | single | 6421.5 | 6021.0 | +6.7% | 960.5/930.0 | +3.3% | 5460.9/5090.7 | +7.3% | +7.3% | -6.2% |  |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=256] | 1 | single | 3780.8 | 3503.8 | +7.9% | 29.8/28.1 | +5.9% | 3751.0/3475.3 | +7.9% | +7.9% | -7.3% |  |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=256] | 8 | single | 3973.7 | 3661.0 | +8.5% | 130.7/123.6 | +5.8% | 3842.9/3536.9 | +8.6% | +8.6% | -7.9% |  |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=256] | 16 | single | 4109.7 | 3772.0 | +9.0% | 253.3/251.6 | +0.6% | 3856.4/3520.0 | +9.6% | +9.6% | -8.2% |  |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=256] | 32 | steady | 4674.2 | 4048.0 | +15.5% | 507.7/476.4 | +6.6% | 4166.5/3571.0 | +16.7% | +16.7% | -13.4% |  |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=256] | 64 | single | 5968.7 | 5173.0 | +15.4% | 995.0/932.3 | +6.7% | 4973.6/4240.3 | +17.3% | +17.3% | -13.3% |  |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=256] | 128 | single | 8811.3 | 8848.4 | -0.4% | 1973.8/1841.7 | +7.2% | 6837.4/7006.4 | -2.4% | -2.4% | +0.4% |  |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=512] | 1 | single | 3805.1 | 3546.2 | +7.3% | 45.6/38.3 | +19.0% | 3759.5/3507.5 | +7.2% | +7.2% | -6.8% |  |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=512] | 8 | single | 4143.6 | 3809.8 | +8.8% | 268.5/252.4 | +6.4% | 3875.0/3557.0 | +8.9% | +8.9% | -8.1% |  |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=512] | 16 | single | 4478.7 | 4012.8 | +11.6% | 538.2/477.1 | +12.8% | 3940.5/3534.7 | +11.5% | +11.5% | -10.4% |  |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=512] | 32 | single | 5718.0 | 4767.1 | +19.9% | 1065.6/932.2 | +14.3% | 4652.4/3834.5 | +21.3% | +21.3% | -16.6% |  |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=512] | 64 | single | 8519.0 | 7998.0 | +6.5% | 2114.5/1842.1 | +14.8% | 6404.4/6155.5 | +4.0% | +4.0% | -6.1% |  |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=512] | 128 | single | 13782.7 | 14476.7 | -4.8% | 4220.3/3649.4 | +15.6% | 9562.4/10826.7 | -11.7% | -11.7% | +5.0% |  |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=128] | 1 | single | 7561.5 | 6965.0 | +8.6% | 27.8/27.2 | +2.3% | 7533.7/6937.5 | +8.6% | +8.6% | -7.9% |  |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=128] | 8 | single | 7798.5 | 7119.1 | +9.5% | 73.2/71.0 | +3.0% | 7725.3/7047.7 | +9.6% | +9.6% | -8.7% |  |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=128] | 16 | single | 7879.8 | 7140.3 | +10.4% | 127.9/123.5 | +3.6% | 7751.9/7016.4 | +10.5% | +10.5% | -9.4% |  |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=128] | 32 | single | 8417.2 | 7402.5 | +13.7% | 247.7/251.3 | -1.4% | 8169.5/7150.8 | +14.2% | +14.2% | -12.1% |  |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=128] | 64 | single | 9761.6 | 8384.1 | +16.4% | 490.6/475.6 | +3.2% | 9271.0/7908.0 | +17.2% | +17.2% | -14.1% |  |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=128] | 128 | single | 13307.3 | 13078.2 | +1.8% | 960.5/929.9 | +3.3% | 12346.7/12147.8 | +1.6% | +1.6% | -1.7% |  |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=256] | 1 | single | 7566.4 | 7104.0 | +6.5% | 29.8/28.2 | +5.7% | 7536.6/7075.8 | +6.5% | +6.5% | -6.1% |  |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=256] | 8 | single | 7845.3 | 7303.1 | +7.4% | 130.7/123.8 | +5.6% | 7714.5/7178.9 | +7.5% | +7.5% | -6.9% |  |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=256] | 16 | single | 7995.6 | 7343.8 | +8.9% | 253.3/251.8 | +0.6% | 7742.3/7091.6 | +9.2% | +9.2% | -8.2% |  |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=256] | 32 | single | 9074.7 | 7751.9 | +17.1% | 507.7/476.6 | +6.5% | 8567.0/7274.7 | +17.8% | +17.8% | -14.6% |  |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=256] | 64 | single | 11701.9 | 10403.0 | +12.5% | 995.0/932.1 | +6.8% | 10706.8/9470.5 | +13.1% | +13.1% | -11.1% |  |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=256] | 128 | single | 17084.4 | 17816.5 | -4.1% | 1973.8/1843.0 | +7.1% | 15110.5/15973.2 | -5.4% | -5.4% | +4.3% |  |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=512] | 1 | single | 7596.0 | 7066.7 | +7.5% | 45.6/38.4 | +18.7% | 7550.4/7027.9 | +7.4% | +7.4% | -7.0% |  |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=512] | 8 | single | 8119.2 | 7391.3 | +9.8% | 268.5/252.5 | +6.3% | 7850.7/7138.4 | +10.0% | +10.0% | -9.0% |  |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=512] | 16 | single | 8624.6 | 7575.0 | +13.9% | 538.2/477.3 | +12.8% | 8086.4/7097.3 | +13.9% | +13.9% | -12.2% |  |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=512] | 32 | single | 10781.6 | 9122.6 | +18.2% | 1065.6/932.5 | +14.3% | 9716.0/8189.7 | +18.6% | +18.6% | -15.4% |  |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=512] | 64 | single | 15685.1 | 15177.0 | +3.3% | 2114.5/1842.1 | +14.8% | 13570.5/13334.4 | +1.8% | +1.8% | -3.2% |  |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=512] | 128 | single | 24745.3 | 27355.6 | -9.5% | 4220.3/3649.7 | +15.6% | 20525.0/23705.3 | -13.4% | -13.4% | +10.5% |  |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=128] | 1 | single | 15144.1 | 14093.6 | +7.5% | 27.8/27.9 | -0.3% | 15116.2/14065.3 | +7.5% | +7.5% | -6.9% |  |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=128] | 8 | single | 15583.3 | 14341.4 | +8.7% | 73.2/71.3 | +2.6% | 15510.2/14269.6 | +8.7% | +8.7% | -8.0% |  |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=128] | 16 | single | 15744.5 | 14345.4 | +9.8% | 127.9/123.7 | +3.4% | 15616.6/14221.3 | +9.8% | +9.8% | -8.9% |  |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=128] | 32 | single | 17506.0 | 14945.0 | +17.1% | 247.7/251.6 | -1.5% | 17258.3/14692.9 | +17.5% | +17.5% | -14.6% |  |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=128] | 64 | single | 21947.5 | 19821.2 | +10.7% | 490.6/475.9 | +3.1% | 21456.9/19344.9 | +10.9% | +10.9% | -9.7% |  |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=128] | 128 | single | 31212.9 | 32950.1 | -5.3% | 960.5/930.3 | +3.3% | 30252.3/32019.3 | -5.5% | -5.5% | +5.6% |  |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=256] | 1 | single | 15146.4 | 14187.8 | +6.8% | 29.8/28.7 | +3.9% | 15116.6/14158.7 | +6.8% | +6.8% | -6.3% |  |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=256] | 8 | single | 15726.2 | 14518.2 | +8.3% | 130.7/124.0 | +5.5% | 15595.5/14393.7 | +8.3% | +8.3% | -7.7% |  |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=256] | 16 | single | 16112.3 | 14579.8 | +10.5% | 253.3/252.1 | +0.5% | 15859.0/14327.3 | +10.7% | +10.7% | -9.5% |  |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=256] | 32 | single | 18825.9 | 15957.6 | +18.0% | 507.7/476.7 | +6.5% | 18318.2/15480.5 | +18.3% | +18.3% | -15.2% |  |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=256] | 64 | single | 25320.1 | 23786.9 | +6.4% | 995.0/932.0 | +6.8% | 24325.0/22854.4 | +6.4% | +6.4% | -6.1% |  |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=256] | 128 | single | 37679.5 | 41625.3 | -9.5% | 1973.8/1841.8 | +7.2% | 35705.5/39782.9 | -10.2% | -10.2% | +10.5% |  |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=512] | 1 | single | 15183.1 | 14001.5 | +8.4% | 45.6/38.6 | +17.9% | 15137.5/13962.4 | +8.4% | +8.4% | -7.8% |  |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=512] | 8 | single | 16281.7 | 14560.5 | +11.8% | 268.5/252.8 | +6.2% | 16013.2/14307.2 | +11.9% | +11.9% | -10.6% |  |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=512] | 16 | single | 17441.3 | 14749.2 | +18.3% | 538.2/477.4 | +12.7% | 16903.1/14271.4 | +18.4% | +18.4% | -15.4% |  |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=512] | 32 | single | 22037.0 | 19229.2 | +14.6% | 1065.6/932.5 | +14.3% | 20971.4/18296.2 | +14.6% | +14.6% | -12.7% |  |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=512] | 64 | single | 32159.6 | 32372.8 | -0.7% | 2114.5/1842.3 | +14.8% | 30045.0/30530.1 | -1.6% | -1.6% | +0.7% |  |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=512] | 128 | single | 50660.9 | 58795.9 | -13.8% | 4220.3/3649.8 | +15.6% | 46440.6/55145.4 | -15.8% | -15.8% | +16.1% |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=128] | 1 | single | 2980.0 | 2636.9 | +13.0% | 22.9/21.5 | +6.2% | 2957.2/2614.7 | +13.1% | +13.1% | -11.5% |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=128] | 8 | single | 3133.2 | 2744.7 | +14.2% | 56.6/55.7 | +1.7% | 3076.5/2688.5 | +14.4% | +14.4% | -12.4% |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=128] | 16 | single | 3185.5 | 2798.3 | +13.8% | 106.0/101.0 | +4.9% | 3079.5/2696.8 | +14.2% | +14.2% | -12.2% |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=128] | 32 | single | 3393.8 | 2847.9 | +19.2% | 205.3/192.2 | +6.8% | 3188.4/2655.2 | +20.1% | +20.1% | -16.1% |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=128] | 64 | single | 3828.1 | 3294.0 | +16.2% | 405.8/376.5 | +7.8% | 3422.3/2917.1 | +17.3% | +17.3% | -14.0% |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=128] | 128 | single | 5261.8 | 5319.1 | -1.1% | 797.4/723.8 | +10.2% | 4464.4/4594.9 | -2.8% | -2.8% | +1.1% |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=256] | 1 | single | 2977.1 | 2686.9 | +10.8% | 22.9/21.5 | +6.4% | 2954.2/2664.9 | +10.9% | +10.9% | -9.7% |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=256] | 8 | single | 3205.8 | 2810.4 | +14.1% | 111.3/101.4 | +9.8% | 3094.5/2708.4 | +14.3% | +14.3% | -12.3% |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=256] | 16 | single | 3317.0 | 2916.9 | +13.7% | 220.4/193.1 | +14.2% | 3096.6/2723.4 | +13.7% | +13.7% | -12.1% |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=256] | 32 | steady | 3740.8 | 3083.0 | +21.3% | 440.7/377.8 | +16.7% | 3300.1/2704.8 | +22.0% | +22.0% | -17.6% |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=256] | 64 | single | 4858.8 | 4575.0 | +6.2% | 867.6/726.3 | +19.4% | 3991.2/3848.3 | +3.7% | +3.7% | -5.8% |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=256] | 128 | single | 7459.4 | 7900.1 | -5.6% | 1721.5/1435.5 | +19.9% | 5737.9/6464.3 | -11.2% | -11.2% | +5.9% |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=512] | 1 | single | 2989.7 | 2713.9 | +10.2% | 39.9/33.5 | +18.9% | 2949.8/2679.9 | +10.1% | +10.1% | -9.2% |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=512] | 8 | single | 3388.6 | 2893.4 | +17.1% | 248.7/194.5 | +27.9% | 3140.0/2698.5 | +16.4% | +16.4% | -14.6% |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=512] | 16 | single | 3703.6 | 3097.2 | +19.6% | 506.1/380.2 | +33.1% | 3197.5/2716.5 | +17.7% | +17.7% | -16.4% |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=512] | 32 | single | 4657.9 | 4166.5 | +11.8% | 1007.7/730.8 | +37.9% | 3650.2/3435.2 | +6.3% | +6.3% | -10.5% |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=512] | 64 | single | 7187.8 | 7171.2 | +0.2% | 2002.7/1444.4 | +38.7% | 5185.0/5726.5 | -9.5% | -9.5% | -0.2% |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=512] | 128 | single | 12297.6 | 13083.1 | -6.0% | 3999.1/2871.2 | +39.3% | 8298.4/10211.6 | -18.7% | -18.7% | +6.4% |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=128] | 1 | single | 5960.8 | 5350.8 | +11.4% | 22.9/21.8 | +4.8% | 5937.9/5328.2 | +11.4% | +11.4% | -10.2% |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=128] | 8 | single | 6255.4 | 5501.1 | +13.7% | 56.6/55.9 | +1.3% | 6198.7/5444.8 | +13.8% | +13.8% | -12.1% |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=128] | 16 | single | 6309.9 | 5537.2 | +14.0% | 106.0/101.1 | +4.8% | 6203.9/5435.6 | +14.1% | +14.1% | -12.2% |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=128] | 32 | single | 6721.1 | 5575.4 | +20.5% | 205.3/192.3 | +6.8% | 6515.8/5382.7 | +21.1% | +21.1% | -17.0% |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=128] | 64 | single | 7850.3 | 7168.8 | +9.5% | 405.8/376.6 | +7.7% | 7444.5/6791.7 | +9.6% | +9.6% | -8.7% |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=128] | 128 | single | 11039.9 | 11825.3 | -6.6% | 797.4/724.0 | +10.1% | 10242.5/11100.9 | -7.7% | -7.7% | +7.1% |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=256] | 1 | single | 5954.8 | 5334.5 | +11.6% | 22.9/21.7 | +5.6% | 5931.9/5312.1 | +11.7% | +11.7% | -10.4% |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=256] | 8 | single | 6346.0 | 5486.5 | +15.7% | 111.3/101.6 | +9.6% | 6234.6/5384.4 | +15.8% | +15.8% | -13.5% |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=256] | 16 | single | 6458.4 | 5579.1 | +15.8% | 220.4/193.2 | +14.1% | 6238.0/5385.4 | +15.8% | +15.8% | -13.6% |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=256] | 32 | single | 7181.7 | 6022.0 | +19.3% | 440.7/377.9 | +16.6% | 6741.0/5643.6 | +19.4% | +19.4% | -16.1% |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=256] | 64 | single | 9455.5 | 9392.3 | +0.7% | 867.6/726.6 | +19.4% | 8587.8/8665.3 | -0.9% | -0.9% | -0.7% |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=256] | 128 | single | 14521.1 | 16294.5 | -10.9% | 1721.5/1435.7 | +19.9% | 12799.5/14858.2 | -13.9% | -13.9% | +12.2% |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=512] | 1 | single | 5962.9 | 5439.2 | +9.6% | 39.9/33.7 | +18.5% | 5923.0/5405.1 | +9.6% | +9.6% | -8.8% |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=512] | 8 | single | 6580.9 | 5658.9 | +16.3% | 248.7/194.5 | +27.9% | 6332.2/5463.9 | +15.9% | +15.9% | -14.0% |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=512] | 16 | single | 7069.6 | 5804.4 | +21.8% | 506.1/380.4 | +33.0% | 6563.4/5423.5 | +21.0% | +21.0% | -17.9% |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=512] | 32 | single | 8698.9 | 8093.3 | +7.5% | 1007.7/731.0 | +37.9% | 7691.2/7361.8 | +4.5% | +4.5% | -7.0% |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=512] | 64 | single | 13090.4 | 13875.6 | -5.7% | 2002.7/1444.6 | +38.6% | 11087.6/12430.6 | -10.8% | -10.8% | +6.0% |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=512] | 128 | single | 21967.0 | 25225.8 | -12.9% | 3999.1/2871.3 | +39.3% | 17967.8/22353.7 | -19.6% | -19.6% | +14.8% |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=128] | 1 | single | 11923.2 | 10764.9 | +10.8% | 22.9/22.3 | +2.8% | 11900.4/10742.2 | +10.8% | +10.8% | -9.7% |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=128] | 8 | single | 12567.1 | 11051.7 | +13.7% | 56.6/56.2 | +0.8% | 12510.4/10994.9 | +13.8% | +13.8% | -12.1% |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=128] | 16 | single | 12680.4 | 11114.5 | +14.1% | 106.0/101.4 | +4.5% | 12574.4/11012.5 | +14.2% | +14.2% | -12.3% |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=128] | 32 | single | 13840.4 | 12060.6 | +14.8% | 205.3/192.6 | +6.6% | 13635.0/11867.5 | +14.9% | +14.9% | -12.9% |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=128] | 64 | single | 17670.9 | 17765.5 | -0.5% | 405.8/376.8 | +7.7% | 17265.1/17388.3 | -0.7% | -0.7% | +0.5% |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=128] | 128 | single | 26460.4 | 30509.9 | -13.3% | 797.4/724.4 | +10.1% | 25663.0/29785.1 | -13.8% | -13.8% | +15.3% |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=256] | 1 | single | 11910.7 | 10924.4 | +9.0% | 22.9/22.3 | +2.7% | 11887.8/10901.7 | +9.0% | +9.0% | -8.3% |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=256] | 8 | single | 12702.8 | 11150.3 | +13.9% | 111.3/101.8 | +9.4% | 12591.4/11048.0 | +14.0% | +14.0% | -12.2% |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=256] | 16 | single | 13046.5 | 11236.7 | +16.1% | 220.4/193.4 | +14.0% | 12826.1/11042.8 | +16.1% | +16.1% | -13.9% |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=256] | 32 | single | 14900.3 | 13485.4 | +10.5% | 440.7/378.2 | +16.5% | 14459.6/13106.7 | +10.3% | +10.3% | -9.5% |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=256] | 64 | single | 20581.2 | 21880.1 | -5.9% | 867.6/726.9 | +19.4% | 19713.6/21152.7 | -6.8% | -6.8% | +6.3% |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=256] | 128 | single | 32549.1 | 38731.0 | -16.0% | 1721.5/1436.3 | +19.9% | 30827.6/37293.9 | -17.3% | -17.3% | +19.0% |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=512] | 1 | single | 11909.8 | 10747.1 | +10.8% | 39.9/33.9 | +17.5% | 11869.9/10712.5 | +10.8% | +10.8% | -9.8% |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=512] | 8 | single | 13048.6 | 11094.4 | +17.6% | 248.7/194.7 | +27.7% | 12799.9/10899.3 | +17.4% | +17.4% | -15.0% |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=512] | 16 | single | 14232.9 | 11580.1 | +22.9% | 506.1/380.5 | +33.0% | 13726.7/11199.2 | +22.6% | +22.6% | -18.6% |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=512] | 32 | single | 17871.8 | 17382.3 | +2.8% | 1007.7/731.3 | +37.8% | 16864.1/16650.6 | +1.3% | +1.3% | -2.7% |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=512] | 64 | single | 26933.6 | 30130.8 | -10.6% | 2002.7/1444.8 | +38.6% | 24930.8/28685.6 | -13.1% | -13.1% | +11.9% |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=512] | 128 | single | 45238.5 | 55227.1 | -18.1% | 3999.1/2871.7 | +39.3% | 41239.2/52354.8 | -21.2% | -21.2% | +22.1% |  |
| facebook/opt-125m [max_new_tokens=128, seq_len=128] | 1 | single | 929.5 | 1033.1 | -10.0% | 8.2/10.9 | -24.5% | 921.3/1021.7 | -9.8% | -9.8% | +11.1% |  |
| facebook/opt-125m [max_new_tokens=128, seq_len=128] | 8 | single | 955.0 | 1059.5 | -9.9% | 10.5/12.5 | -15.5% | 944.5/1046.6 | -9.8% | -9.8% | +10.9% |  |
| facebook/opt-125m [max_new_tokens=128, seq_len=128] | 16 | single | 978.5 | 1067.5 | -8.3% | 16.2/19.0 | -14.7% | 962.4/1048.1 | -8.2% | -8.2% | +9.1% |  |
| facebook/opt-125m [max_new_tokens=128, seq_len=128] | 32 | single | 1057.5 | 1165.5 | -9.3% | 29.5/31.2 | -5.5% | 1028.0/1133.7 | -9.3% | -9.3% | +10.2% |  |
| facebook/opt-125m [max_new_tokens=128, seq_len=128] | 64 | single | 1312.3 | 1357.2 | -3.3% | 55.4/59.0 | -6.2% | 1257.0/1297.8 | -3.1% | -3.1% | +3.4% |  |
| facebook/opt-125m [max_new_tokens=128, seq_len=128] | 128 | single | 1980.8 | 1772.7 | +11.7% | 103.8/110.0 | -5.7% | 1877.0/1662.2 | +12.9% | +12.9% | -10.5% |  |
| facebook/opt-125m [max_new_tokens=128, seq_len=256] | 1 | single | 926.5 | 1038.4 | -10.8% | 8.2/10.7 | -23.3% | 918.4/1027.4 | -10.6% | -10.6% | +12.1% |  |
| facebook/opt-125m [max_new_tokens=128, seq_len=256] | 8 | single | 953.6 | 1078.2 | -11.6% | 18.1/21.0 | -13.8% | 935.5/1056.7 | -11.5% | -11.5% | +13.1% |  |
| facebook/opt-125m [max_new_tokens=128, seq_len=256] | 16 | single | 1029.4 | 1105.8 | -6.9% | 33.2/35.1 | -5.5% | 996.2/1070.2 | -6.9% | -6.9% | +7.4% |  |
| facebook/opt-125m [max_new_tokens=128, seq_len=256] | 32 | steady | 1257.7 | 1320.9 | -4.8% | 62.5/66.7 | -6.3% | 1195.1/1253.7 | -4.7% | -4.7% | +5.0% |  |
| facebook/opt-125m [max_new_tokens=128, seq_len=256] | 64 | single | 1771.2 | 1658.2 | +6.8% | 118.2/125.0 | -5.5% | 1653.0/1532.7 | +7.9% | +7.9% | -6.4% |  |
| facebook/opt-125m [max_new_tokens=128, seq_len=256] | 128 | single | 2864.7 | 2394.6 | +19.6% | 232.7/248.7 | -6.4% | 2631.9/2145.2 | +22.7% | +22.7% | -16.4% |  |
| facebook/opt-125m [max_new_tokens=128, seq_len=512] | 1 | single | 926.1 | 1036.6 | -10.7% | 9.5/11.1 | -14.7% | 916.6/1024.9 | -10.6% | -10.6% | +11.9% |  |
| facebook/opt-125m [max_new_tokens=128, seq_len=512] | 8 | single | 1000.1 | 1105.3 | -9.5% | 40.5/42.9 | -5.7% | 959.6/1061.9 | -9.6% | -9.6% | +10.5% |  |
| facebook/opt-125m [max_new_tokens=128, seq_len=512] | 16 | single | 1185.0 | 1267.9 | -6.5% | 77.4/82.2 | -5.8% | 1107.6/1185.2 | -6.6% | -6.6% | +7.0% |  |
| facebook/opt-125m [max_new_tokens=128, seq_len=512] | 32 | single | 1702.3 | 1643.3 | +3.6% | 147.6/156.2 | -5.5% | 1554.7/1486.6 | +4.6% | +4.6% | -3.5% |  |
| facebook/opt-125m [max_new_tokens=128, seq_len=512] | 64 | single | 2732.2 | 2288.8 | +19.4% | 292.7/310.8 | -5.8% | 2439.4/1977.5 | +23.4% | +23.4% | -16.2% |  |
| facebook/opt-125m [max_new_tokens=128, seq_len=512] | 128 | single | 4713.0 | 3668.2 | +28.5% | 583.2/615.0 | -5.2% | 4129.6/3052.5 | +35.3% | +35.3% | -22.2% |  |
| facebook/opt-125m [max_new_tokens=256, seq_len=128] | 1 | single | 1857.9 | 2086.8 | -11.0% | 8.2/11.0 | -25.1% | 1849.7/2075.2 | -10.9% | -10.9% | +12.3% |  |
| facebook/opt-125m [max_new_tokens=256, seq_len=128] | 8 | single | 1906.3 | 2151.2 | -11.4% | 10.5/12.6 | -16.6% | 1895.7/2138.1 | -11.3% | -11.3% | +12.8% |  |
| facebook/opt-125m [max_new_tokens=256, seq_len=128] | 16 | single | 1986.4 | 2171.6 | -8.5% | 16.2/19.1 | -15.2% | 1970.2/2152.1 | -8.4% | -8.4% | +9.3% |  |
| facebook/opt-125m [max_new_tokens=256, seq_len=128] | 32 | single | 2265.3 | 2459.6 | -7.9% | 29.5/31.4 | -5.9% | 2235.7/2427.7 | -7.9% | -7.9% | +8.6% |  |
| facebook/opt-125m [max_new_tokens=256, seq_len=128] | 64 | single | 2977.4 | 2929.7 | +1.6% | 55.4/59.1 | -6.4% | 2922.0/2870.2 | +1.8% | +1.8% | -1.6% |  |
| facebook/opt-125m [max_new_tokens=256, seq_len=128] | 128 | single | 4631.1 | 3953.7 | +17.1% | 103.8/110.0 | -5.6% | 4527.3/3843.4 | +17.8% | +17.8% | -14.6% |  |
| facebook/opt-125m [max_new_tokens=256, seq_len=256] | 1 | single | 1852.0 | 2069.5 | -10.5% | 8.2/10.7 | -23.8% | 1843.8/2058.3 | -10.4% | -10.4% | +11.7% |  |
| facebook/opt-125m [max_new_tokens=256, seq_len=256] | 8 | single | 1896.1 | 2135.9 | -11.2% | 18.1/21.1 | -14.4% | 1878.0/2114.1 | -11.2% | -11.2% | +12.6% |  |
| facebook/opt-125m [max_new_tokens=256, seq_len=256] | 16 | single | 2074.0 | 2241.6 | -7.5% | 33.2/35.3 | -5.8% | 2040.7/2205.8 | -7.5% | -7.5% | +8.1% |  |
| facebook/opt-125m [max_new_tokens=256, seq_len=256] | 32 | single | 2636.0 | 2695.3 | -2.2% | 62.5/66.7 | -6.3% | 2573.4/2628.2 | -2.1% | -2.1% | +2.3% |  |
| facebook/opt-125m [max_new_tokens=256, seq_len=256] | 64 | single | 3835.4 | 3419.6 | +12.2% | 118.2/125.2 | -5.6% | 3717.1/3293.9 | +12.8% | +12.8% | -10.8% |  |
| facebook/opt-125m [max_new_tokens=256, seq_len=256] | 128 | single | 6275.7 | 4981.4 | +26.0% | 232.7/248.9 | -6.5% | 6042.9/4732.1 | +27.7% | +27.7% | -20.6% |  |
| facebook/opt-125m [max_new_tokens=256, seq_len=512] | 1 | single | 1849.6 | 2059.3 | -10.2% | 9.5/11.3 | -15.8% | 1840.1/2047.6 | -10.1% | -10.1% | +11.3% |  |
| facebook/opt-125m [max_new_tokens=256, seq_len=512] | 8 | single | 2017.7 | 2169.5 | -7.0% | 40.5/43.0 | -5.8% | 1977.2/2126.0 | -7.0% | -7.0% | +7.5% |  |
| facebook/opt-125m [max_new_tokens=256, seq_len=512] | 16 | single | 2404.3 | 2505.1 | -4.0% | 77.4/82.3 | -6.0% | 2326.9/2422.4 | -3.9% | -3.9% | +4.2% |  |
| facebook/opt-125m [max_new_tokens=256, seq_len=512] | 32 | single | 3470.4 | 3232.1 | +7.4% | 147.6/156.4 | -5.6% | 3322.9/3075.3 | +8.1% | +8.1% | -6.9% |  |
| facebook/opt-125m [max_new_tokens=256, seq_len=512] | 64 | single | 5575.5 | 4505.5 | +23.7% | 292.7/311.0 | -5.9% | 5282.7/4193.5 | +26.0% | +26.0% | -19.2% |  |
| facebook/opt-125m [max_new_tokens=256, seq_len=512] | 128 | single | 9606.8 | 7192.2 | +33.6% | 583.2/615.1 | -5.2% | 9023.4/6576.7 | +37.2% | +37.2% | -25.1% |  |
| facebook/opt-125m [max_new_tokens=512, seq_len=128] | 1 | single | 3714.4 | 4186.4 | -11.3% | 8.2/11.4 | -27.8% | 3706.1/4174.7 | -11.2% | -11.2% | +12.7% |  |
| facebook/opt-125m [max_new_tokens=512, seq_len=128] | 8 | single | 3831.4 | 4265.6 | -10.2% | 10.5/12.9 | -18.2% | 3820.9/4252.3 | -10.1% | -10.1% | +11.3% |  |
| facebook/opt-125m [max_new_tokens=512, seq_len=128] | 16 | single | 4148.3 | 4501.0 | -7.8% | 16.2/19.4 | -16.5% | 4132.1/4481.1 | -7.8% | -7.8% | +8.5% |  |
| facebook/opt-125m [max_new_tokens=512, seq_len=128] | 32 | single | 5212.1 | 5329.1 | -2.2% | 29.5/31.7 | -6.8% | 5182.5/5296.9 | -2.2% | -2.2% | +2.2% |  |
| facebook/opt-125m [max_new_tokens=512, seq_len=128] | 64 | single | 7499.9 | 6709.2 | +11.8% | 55.4/59.4 | -6.9% | 7444.5/6649.3 | +12.0% | +12.0% | -10.5% |  |
| facebook/opt-125m [max_new_tokens=512, seq_len=128] | 128 | single | 12202.6 | 9642.7 | +26.5% | 103.8/110.3 | -5.9% | 12098.8/9531.9 | +26.9% | +26.9% | -21.0% |  |
| facebook/opt-125m [max_new_tokens=512, seq_len=256] | 1 | single | 3702.2 | 4184.8 | -11.5% | 8.2/11.1 | -26.5% | 3694.0/4173.2 | -11.5% | -11.5% | +13.0% |  |
| facebook/opt-125m [max_new_tokens=512, seq_len=256] | 8 | single | 3880.6 | 4321.3 | -10.2% | 18.1/21.3 | -15.0% | 3862.5/4299.5 | -10.2% | -10.2% | +11.4% |  |
| facebook/opt-125m [max_new_tokens=512, seq_len=256] | 16 | single | 4409.2 | 4711.2 | -6.4% | 33.2/35.5 | -6.3% | 4375.9/4675.2 | -6.4% | -6.4% | +6.9% |  |
| facebook/opt-125m [max_new_tokens=512, seq_len=256] | 32 | single | 5970.3 | 5811.3 | +2.7% | 62.5/66.9 | -6.6% | 5907.7/5743.9 | +2.9% | +2.9% | -2.7% |  |
| facebook/opt-125m [max_new_tokens=512, seq_len=256] | 64 | single | 9135.7 | 7676.4 | +19.0% | 118.2/125.4 | -5.7% | 9017.5/7550.5 | +19.4% | +19.4% | -16.0% |  |
| facebook/opt-125m [max_new_tokens=512, seq_len=256] | 128 | single | 15328.8 | 11644.4 | +31.6% | 232.7/249.1 | -6.6% | 15096.0/11394.8 | +32.5% | +32.5% | -24.0% |  |
| facebook/opt-125m [max_new_tokens=512, seq_len=512] | 1 | single | 3695.9 | 4159.5 | -11.1% | 9.5/11.5 | -17.3% | 3686.4/4147.3 | -11.1% | -11.1% | +12.5% |  |
| facebook/opt-125m [max_new_tokens=512, seq_len=512] | 8 | single | 4204.6 | 4467.3 | -5.9% | 40.5/43.2 | -6.3% | 4164.1/4423.4 | -5.9% | -5.9% | +6.2% |  |
| facebook/opt-125m [max_new_tokens=512, seq_len=512] | 16 | single | 5153.0 | 5187.6 | -0.7% | 77.4/82.5 | -6.1% | 5075.5/5104.7 | -0.6% | -0.6% | +0.7% |  |
| facebook/opt-125m [max_new_tokens=512, seq_len=512] | 32 | single | 7612.7 | 6816.5 | +11.7% | 147.6/156.5 | -5.7% | 7465.1/6659.2 | +12.1% | +12.1% | -10.5% |  |
| facebook/opt-125m [max_new_tokens=512, seq_len=512] | 64 | single | 12420.2 | 9696.0 | +28.1% | 292.7/311.2 | -5.9% | 12127.4/9384.2 | +29.2% | +29.2% | -21.9% |  |
| facebook/opt-125m [max_new_tokens=512, seq_len=512] | 128 | single | 21597.7 | 15857.0 | +36.2% | 583.2/615.4 | -5.2% | 21014.4/15241.2 | +37.9% | +37.9% | -26.6% |  |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=128] | 1 | single | 4148.7 | 4630.4 | -10.4% | 44.7/62.1 | -27.9% | 4104.0/4568.4 | -10.2% | -10.2% | +11.6% |  |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=128] | 8 | single | 4249.7 | 4882.4 | -13.0% | 90.0/92.8 | -3.0% | 4159.7/4789.0 | -13.1% | -13.1% | +14.9% |  |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=128] | 16 | single | 4320.0 | 4952.7 | -12.8% | 152.6/160.5 | -4.9% | 4167.5/4791.6 | -13.0% | -13.0% | +14.6% |  |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=128] | 32 | single | 5119.5 | 5094.3 | +0.5% | 282.0/290.8 | -3.0% | 4837.4/4802.9 | +0.7% | +0.7% | -0.5% |  |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=128] | 64 | single | 6659.0 | 6922.6 | -3.8% | 527.4/571.1 | -7.7% | 6131.6/6350.8 | -3.5% | -3.5% | +4.0% |  |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=256] | 1 | single | 8285.3 | 9145.9 | -9.4% | 44.7/61.6 | -27.4% | 8240.5/9084.1 | -9.3% | -9.3% | +10.4% |  |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=256] | 8 | single | 8536.0 | 9595.6 | -11.0% | 90.0/92.9 | -3.2% | 8446.0/9502.0 | -11.1% | -11.1% | +12.4% |  |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=256] | 16 | single | 8980.6 | 9714.0 | -7.6% | 152.6/160.5 | -5.0% | 8828.0/9552.9 | -7.6% | -7.6% | +8.2% |  |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=256] | 32 | single | 11683.2 | 10486.5 | +11.4% | 282.0/290.8 | -3.0% | 11401.1/10195.2 | +11.8% | +11.8% | -10.2% |  |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=256] | 64 | single | 16708.3 | 16151.6 | +3.4% | 527.4/571.4 | -7.7% | 16180.9/15579.8 | +3.9% | +3.9% | -3.3% |  |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=512] | 1 | single | 16559.8 | 18114.6 | -8.6% | 44.7/61.7 | -27.5% | 16515.0/18053.0 | -8.5% | -8.5% | +9.4% |  |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=512] | 8 | single | 17686.0 | 19107.3 | -7.4% | 90.0/93.2 | -3.4% | 17596.0/19013.4 | -7.5% | -7.5% | +8.0% |  |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=512] | 16 | single | 21100.9 | 19435.1 | +8.6% | 152.6/160.8 | -5.1% | 20948.3/19273.7 | +8.7% | +8.7% | -7.9% |  |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=512] | 32 | single | 30879.2 | 25700.9 | +20.1% | 282.0/291.1 | -3.1% | 30597.1/25409.2 | +20.4% | +20.4% | -16.8% |  |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=128] | 1 | single | 4144.9 | 4648.7 | -10.8% | 44.7/61.1 | -26.8% | 4100.1/4587.1 | -10.6% | -10.6% | +12.2% |  |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=128] | 8 | single | 4318.2 | 4937.9 | -12.5% | 162.2/174.9 | -7.2% | 4156.0/4762.5 | -12.7% | -12.7% | +14.4% |  |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=128] | 16 | single | 4504.0 | 5077.4 | -11.3% | 300.8/319.6 | -5.9% | 4203.2/4757.1 | -11.6% | -11.6% | +12.7% |  |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=128] | 32 | steady | 5729.2 | 6265.4 | -8.6% | 570.9/628.9 | -9.2% | 5158.3/5635.8 | -8.5% | -8.5% | +9.4% |  |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=128] | 64 | single | 8318.8 | 10767.6 | -22.7% | 1109.0/1218.8 | -9.0% | 7209.8/9548.3 | -24.5% | -24.5% | +29.4% |  |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=256] | 1 | single | 8277.7 | 9002.5 | -8.1% | 44.7/61.4 | -27.2% | 8233.0/8940.6 | -7.9% | -7.9% | +8.8% |  |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=256] | 8 | single | 8634.3 | 9551.5 | -9.6% | 162.2/175.1 | -7.4% | 8472.1/9375.8 | -9.6% | -9.6% | +10.6% |  |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=256] | 16 | single | 9296.5 | 9685.9 | -4.0% | 300.8/319.9 | -6.0% | 8995.7/9365.5 | -3.9% | -3.9% | +4.2% |  |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=256] | 32 | single | 12925.0 | 13322.6 | -3.0% | 570.9/629.3 | -9.3% | 12354.1/12692.9 | -2.7% | -2.7% | +3.1% |  |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=512] | 1 | single | 16544.6 | 18341.5 | -9.8% | 44.7/62.4 | -28.4% | 16499.8/18278.7 | -9.7% | -9.7% | +10.9% |  |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=512] | 8 | single | 18047.3 | 19293.7 | -6.5% | 162.2/175.5 | -7.5% | 17885.1/19117.5 | -6.4% | -6.4% | +6.9% |  |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=512] | 16 | single | 22002.4 | 20779.5 | +5.9% | 300.8/320.1 | -6.0% | 21701.6/20458.9 | +6.1% | +6.1% | -5.6% |  |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=512] | 32 | single | 33387.4 | 31835.0 | +4.9% | 570.9/629.5 | -9.3% | 32816.4/31204.9 | +5.2% | +5.2% | -4.6% |  |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=128] | 1 | single | 4164.6 | 4576.6 | -9.0% | 64.4/73.4 | -12.2% | 4100.1/4503.1 | -8.9% | -8.9% | +9.9% |  |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=128] | 8 | single | 4499.6 | 5188.6 | -13.3% | 344.7/470.7 | -26.8% | 4154.9/4717.4 | -11.9% | -11.9% | +15.3% |  |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=128] | 16 | single | 5183.6 | 6158.7 | -15.8% | 659.2/931.4 | -29.2% | 4524.4/5226.7 | -13.4% | -13.4% | +18.8% |  |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=128] | 32 | single | 7625.1 | 10582.9 | -27.9% | 1290.2/1825.0 | -29.3% | 6334.9/8757.4 | -27.7% | -27.7% | +38.8% |  |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=256] | 1 | single | 8297.4 | 9074.9 | -8.6% | 64.4/73.4 | -12.3% | 8232.9/9000.9 | -8.5% | -8.5% | +9.4% |  |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=256] | 8 | single | 8890.2 | 9913.3 | -10.3% | 344.7/470.8 | -26.8% | 8545.5/9441.6 | -9.5% | -9.5% | +11.5% |  |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=256] | 16 | single | 10614.7 | 12077.9 | -12.1% | 659.2/931.4 | -29.2% | 9955.6/11146.0 | -10.7% | -10.7% | +13.8% |  |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=256] | 32 | single | 16040.5 | 20785.6 | -22.8% | 1290.2/1824.9 | -29.3% | 14750.3/18960.0 | -22.2% | -22.2% | +29.6% |  |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=512] | 1 | single | 16563.4 | 18231.6 | -9.1% | 64.4/73.9 | -12.8% | 16499.0/18157.1 | -9.1% | -9.1% | +10.1% |  |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=512] | 8 | single | 18902.2 | 19496.0 | -3.0% | 344.7/471.0 | -26.8% | 18557.6/19024.4 | -2.5% | -2.5% | +3.1% |  |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=512] | 16 | single | 24613.2 | 26123.1 | -5.8% | 659.2/931.9 | -29.3% | 23954.0/25190.6 | -4.9% | -4.9% | +6.1% |  |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=128] | 1 | single | 1929.6 | 2375.4 | -18.8% | 29.1/32.6 | -10.9% | 1900.5/2342.3 | -18.9% | -18.9% | +23.1% |  |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=128] | 8 | single | 2037.1 | 2535.0 | -19.6% | 29.8/34.4 | -13.5% | 2007.3/2500.1 | -19.7% | -19.7% | +24.4% |  |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=128] | 16 | single | 2027.0 | 2538.8 | -20.2% | 29.9/34.3 | -12.8% | 1997.1/2504.0 | -20.2% | -20.2% | +25.2% |  |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=128] | 32 | single | 2095.0 | 2563.3 | -18.3% | 40.7/39.6 | +2.6% | 2054.4/2523.1 | -18.6% | -18.6% | +22.3% |  |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=128] | 64 | single | 2134.7 | 2582.1 | -17.3% | 70.5/74.1 | -4.8% | 2064.2/2507.5 | -17.7% | -17.7% | +21.0% |  |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=128] | 128 | single | 2318.8 | 2645.2 | -12.3% | 124.9/129.1 | -3.3% | 2193.9/2515.6 | -12.8% | -12.8% | +14.1% |  |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=256] | 1 | single | 3850.6 | 4697.4 | -18.0% | 29.1/33.0 | -11.8% | 3821.5/4664.0 | -18.1% | -18.1% | +22.0% |  |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=256] | 8 | single | 4101.0 | 4995.9 | -17.9% | 29.8/34.3 | -13.2% | 4071.3/4961.1 | -17.9% | -17.9% | +21.8% |  |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=256] | 16 | single | 4091.1 | 5021.9 | -18.5% | 29.9/34.5 | -13.2% | 4061.1/4987.1 | -18.6% | -18.6% | +22.8% |  |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=256] | 32 | single | 4181.2 | 5044.4 | -17.1% | 40.7/39.8 | +2.1% | 4140.5/5004.1 | -17.3% | -17.3% | +20.6% |  |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=256] | 64 | single | 4367.8 | 5116.5 | -14.6% | 70.5/74.2 | -5.0% | 4297.3/5041.8 | -14.8% | -14.8% | +17.1% |  |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=256] | 128 | single | 5016.3 | 5153.3 | -2.7% | 124.9/129.2 | -3.4% | 4891.4/5023.6 | -2.6% | -2.6% | +2.7% |  |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=512] | 1 | single | 7692.9 | 9472.1 | -18.8% | 29.1/33.6 | -13.4% | 7663.8/9438.0 | -18.8% | -18.8% | +23.1% |  |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=512] | 8 | single | 8229.4 | 10091.1 | -18.4% | 29.8/34.6 | -14.0% | 8199.6/10055.9 | -18.5% | -18.5% | +22.6% |  |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=512] | 16 | single | 8260.5 | 10105.0 | -18.3% | 29.9/34.9 | -14.3% | 8230.5/10069.4 | -18.3% | -18.3% | +22.3% |  |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=512] | 32 | single | 8369.3 | 10186.8 | -17.8% | 40.7/40.1 | +1.3% | 8328.6/10146.1 | -17.9% | -17.9% | +21.7% |  |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=512] | 64 | single | 9632.0 | 10249.0 | -6.0% | 70.5/74.6 | -5.5% | 9561.5/10173.5 | -6.0% | -6.0% | +6.4% |  |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=512] | 128 | single | 12685.2 | 11072.7 | +14.6% | 124.9/129.5 | -3.6% | 12560.3/10942.7 | +14.8% | +14.8% | -12.7% |  |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=128] | 1 | single | 1922.7 | 2386.6 | -19.4% | 29.0/32.4 | -10.6% | 1893.7/2353.8 | -19.5% | -19.5% | +24.1% |  |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=128] | 8 | single | 2018.2 | 2567.9 | -21.4% | 29.7/34.3 | -13.4% | 1988.5/2533.0 | -21.5% | -21.5% | +27.2% |  |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=128] | 16 | single | 2027.5 | 2576.2 | -21.3% | 43.8/44.7 | -2.0% | 1983.7/2531.0 | -21.6% | -21.6% | +27.1% |  |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=128] | 32 | steady | 2127.0 | 2615.7 | -18.7% | 78.5/83.7 | -6.1% | 2048.5/2531.5 | -19.1% | -19.1% | +23.0% |  |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=128] | 64 | single | 2213.4 | 2682.3 | -17.5% | 140.1/147.9 | -5.3% | 2073.2/2533.8 | -18.2% | -18.2% | +21.2% |  |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=128] | 128 | single | 2578.3 | 2843.9 | -9.3% | 270.3/290.3 | -6.9% | 2308.0/2553.1 | -9.6% | -9.6% | +10.3% |  |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=256] | 1 | single | 3829.2 | 4720.1 | -18.9% | 29.0/32.4 | -10.4% | 3800.2/4687.1 | -18.9% | -18.9% | +23.3% |  |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=256] | 8 | single | 4066.5 | 5063.9 | -19.7% | 29.7/34.4 | -13.5% | 4036.8/5028.8 | -19.7% | -19.7% | +24.5% |  |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=256] | 16 | single | 4077.6 | 5051.4 | -19.3% | 43.8/44.9 | -2.3% | 4033.8/5006.1 | -19.4% | -19.4% | +23.9% |  |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=256] | 32 | single | 4219.1 | 5107.7 | -17.4% | 78.5/83.8 | -6.3% | 4140.6/5023.4 | -17.6% | -17.6% | +21.1% |  |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=256] | 64 | single | 4457.1 | 5196.2 | -14.2% | 140.1/148.1 | -5.4% | 4316.9/5047.6 | -14.5% | -14.5% | +16.6% |  |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=256] | 128 | single | 5523.1 | 5519.6 | +0.1% | 270.3/290.5 | -6.9% | 5252.7/5228.6 | +0.5% | +0.5% | -0.1% |  |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=512] | 1 | single | 7642.3 | 9449.9 | -19.1% | 29.0/32.8 | -11.5% | 7613.3/9416.5 | -19.1% | -19.1% | +23.7% |  |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=512] | 8 | single | 8163.3 | 10039.3 | -18.7% | 29.7/34.5 | -13.7% | 8133.5/10004.3 | -18.7% | -18.7% | +23.0% |  |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=512] | 16 | single | 8220.2 | 10070.0 | -18.4% | 43.8/45.1 | -2.9% | 8176.4/10024.3 | -18.4% | -18.4% | +22.5% |  |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=512] | 32 | single | 8440.6 | 10203.4 | -17.3% | 78.5/84.1 | -6.6% | 8362.1/10118.9 | -17.4% | -17.4% | +20.9% |  |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=512] | 64 | single | 9884.0 | 10227.0 | -3.4% | 140.1/148.3 | -5.5% | 9743.8/10078.1 | -3.3% | -3.3% | +3.5% |  |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=512] | 128 | single | 13701.7 | 12537.2 | +9.3% | 270.3/290.8 | -7.0% | 13431.3/12245.4 | +9.7% | +9.7% | -8.5% |  |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=128] | 1 | single | 1920.7 | 2361.7 | -18.7% | 29.2/32.9 | -11.5% | 1891.6/2328.5 | -18.8% | -18.8% | +23.0% |  |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=128] | 8 | single | 2041.2 | 2553.9 | -20.1% | 52.4/60.4 | -13.3% | 1988.8/2492.8 | -20.2% | -20.2% | +25.1% |  |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=128] | 16 | single | 2121.3 | 2601.9 | -18.5% | 94.6/116.2 | -18.6% | 2026.7/2485.0 | -18.4% | -18.4% | +22.7% |  |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=128] | 32 | single | 2244.3 | 2719.4 | -17.5% | 173.7/213.6 | -18.7% | 2070.6/2505.4 | -17.4% | -17.4% | +21.2% |  |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=128] | 64 | single | 2437.3 | 2937.7 | -17.0% | 337.9/421.7 | -19.9% | 2099.4/2515.5 | -16.5% | -16.5% | +20.5% |  |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=128] | 128 | single | 3348.2 | 4187.5 | -20.0% | 667.2/827.5 | -19.4% | 2681.0/3359.5 | -20.2% | -20.2% | +25.1% |  |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=256] | 1 | single | 3824.8 | 4734.0 | -19.2% | 29.2/33.0 | -11.6% | 3795.7/4701.4 | -19.3% | -19.3% | +23.8% |  |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=256] | 8 | single | 4093.1 | 5116.5 | -20.0% | 52.4/60.5 | -13.5% | 4040.7/5055.4 | -20.1% | -20.1% | +25.0% |  |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=256] | 16 | single | 4171.2 | 5171.8 | -19.3% | 94.6/116.3 | -18.6% | 4076.6/5055.0 | -19.4% | -19.4% | +24.0% |  |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=256] | 32 | single | 4356.7 | 5304.0 | -17.9% | 173.7/213.6 | -18.7% | 4182.9/5089.9 | -17.8% | -17.8% | +21.7% |  |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=256] | 64 | single | 4771.9 | 5511.5 | -13.4% | 337.9/421.9 | -19.9% | 4433.9/5089.1 | -12.9% | -12.9% | +15.5% |  |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=256] | 128 | single | 6777.8 | 8069.1 | -16.0% | 667.2/827.5 | -19.4% | 6110.5/7241.4 | -15.6% | -15.6% | +19.1% |  |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=512] | 1 | single | 7630.4 | 9503.7 | -19.7% | 29.2/33.0 | -11.8% | 7601.2/9470.2 | -19.7% | -19.7% | +24.6% |  |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=512] | 8 | single | 8218.8 | 10135.5 | -18.9% | 52.4/60.7 | -13.8% | 8166.4/10074.1 | -18.9% | -18.9% | +23.3% |  |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=512] | 16 | single | 8313.7 | 10234.0 | -18.8% | 94.6/116.7 | -19.0% | 8219.1/10116.8 | -18.8% | -18.8% | +23.1% |  |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=512] | 32 | single | 8741.0 | 10385.1 | -15.8% | 173.7/213.9 | -18.8% | 8567.3/10170.6 | -15.8% | -15.8% | +18.8% |  |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=512] | 64 | single | 10607.3 | 10800.1 | -1.8% | 337.9/422.3 | -20.0% | 10269.3/10377.4 | -1.0% | -1.0% | +1.8% |  |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=512] | 128 | single | 15926.9 | 17411.9 | -8.5% | 667.2/827.7 | -19.4% | 15259.6/16583.7 | -8.0% | -8.0% | +9.3% |  |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=128] | 1 | single | 1017.7 | 1304.8 | -22.0% | 13.7/18.6 | -26.4% | 1003.9/1285.8 | -21.9% | -21.9% | +28.2% |  |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=128] | 8 | single | 1070.6 | 1387.9 | -22.9% | 14.2/19.3 | -26.4% | 1056.4/1368.1 | -22.8% | -22.8% | +29.6% |  |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=128] | 16 | single | 1067.2 | 1353.7 | -21.2% | 14.3/19.1 | -25.0% | 1052.9/1334.1 | -21.1% | -21.1% | +26.8% |  |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=128] | 32 | single | 1073.7 | 1372.0 | -21.7% | 14.7/19.2 | -23.6% | 1058.9/1352.4 | -21.7% | -21.7% | +27.8% |  |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=128] | 64 | single | 1089.3 | 1397.3 | -22.0% | 22.5/22.9 | -1.8% | 1066.8/1373.9 | -22.4% | -22.4% | +28.3% |  |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=128] | 128 | single | 1123.2 | 1412.4 | -20.5% | 38.8/40.8 | -4.9% | 1084.3/1371.0 | -20.9% | -20.9% | +25.8% |  |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=256] | 1 | single | 2029.6 | 2578.6 | -21.3% | 13.7/18.7 | -26.5% | 2015.9/2559.5 | -21.2% | -21.2% | +27.0% |  |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=256] | 8 | single | 2140.8 | 2743.9 | -22.0% | 14.2/19.3 | -26.5% | 2126.6/2724.1 | -21.9% | -21.9% | +28.2% |  |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=256] | 16 | single | 2134.7 | 2694.1 | -20.8% | 14.3/19.3 | -25.8% | 2120.4/2674.2 | -20.7% | -20.7% | +26.2% |  |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=256] | 32 | single | 2144.1 | 2710.4 | -20.9% | 14.7/19.2 | -23.4% | 2129.4/2691.0 | -20.9% | -20.9% | +26.4% |  |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=256] | 64 | single | 2198.6 | 2771.3 | -20.7% | 22.5/23.0 | -2.3% | 2176.1/2747.8 | -20.8% | -20.8% | +26.1% |  |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=256] | 128 | single | 2360.3 | 2801.3 | -15.7% | 38.8/40.9 | -5.0% | 2321.4/2759.9 | -15.9% | -15.9% | +18.7% |  |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=512] | 1 | single | 4054.5 | 5197.9 | -22.0% | 13.7/18.8 | -26.9% | 4040.7/5178.7 | -22.0% | -22.0% | +28.2% |  |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=512] | 8 | single | 4285.0 | 5536.0 | -22.6% | 14.2/19.7 | -28.0% | 4270.8/5515.8 | -22.6% | -22.6% | +29.2% |  |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=512] | 16 | single | 4277.3 | 5433.9 | -21.3% | 14.3/19.8 | -27.6% | 4263.0/5413.4 | -21.3% | -21.3% | +27.0% |  |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=512] | 32 | single | 4286.7 | 5472.0 | -21.7% | 14.7/19.7 | -25.3% | 4272.0/5451.8 | -21.6% | -21.6% | +27.6% |  |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=512] | 64 | single | 4610.2 | 5577.4 | -17.3% | 22.5/23.3 | -3.5% | 4587.7/5553.6 | -17.4% | -17.4% | +21.0% |  |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=512] | 128 | single | 5564.2 | 5606.7 | -0.8% | 38.8/41.2 | -5.7% | 5525.3/5565.1 | -0.7% | -0.7% | +0.8% |  |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=128] | 1 | single | 1016.7 | 1279.0 | -20.5% | 13.6/18.3 | -25.4% | 1003.0/1260.3 | -20.4% | -20.4% | +25.8% |  |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=128] | 8 | single | 1070.1 | 1360.9 | -21.4% | 14.5/19.1 | -24.3% | 1055.7/1341.4 | -21.3% | -21.3% | +27.2% |  |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=128] | 16 | single | 1069.8 | 1334.6 | -19.8% | 15.6/18.8 | -16.9% | 1054.3/1315.4 | -19.9% | -19.9% | +24.7% |  |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=128] | 32 | steady | 1085.1 | 1349.5 | -19.6% | 25.0/26.0 | -3.5% | 1060.0/1323.1 | -19.9% | -19.9% | +24.4% |  |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=128] | 64 | single | 1105.2 | 1395.8 | -20.8% | 43.9/46.8 | -6.2% | 1061.3/1348.6 | -21.3% | -21.3% | +26.3% |  |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=128] | 128 | single | 1182.6 | 1437.7 | -17.7% | 82.5/89.5 | -7.8% | 1100.0/1347.7 | -18.4% | -18.4% | +21.6% |  |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=256] | 1 | single | 2028.2 | 2575.9 | -21.3% | 13.6/18.8 | -27.4% | 2014.5/2557.5 | -21.2% | -21.2% | +27.0% |  |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=256] | 8 | single | 2138.9 | 2746.1 | -22.1% | 14.5/19.6 | -26.3% | 2124.4/2726.6 | -22.1% | -22.1% | +28.4% |  |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=256] | 16 | single | 2138.9 | 2709.5 | -21.1% | 15.6/19.2 | -18.7% | 2123.3/2689.8 | -21.1% | -21.1% | +26.7% |  |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=256] | 32 | single | 2152.1 | 2735.7 | -21.3% | 25.0/26.1 | -4.0% | 2127.0/2709.1 | -21.5% | -21.5% | +27.1% |  |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=256] | 64 | single | 2213.2 | 2795.2 | -20.8% | 43.9/46.9 | -6.3% | 2169.2/2747.9 | -21.1% | -21.1% | +26.3% |  |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=256] | 128 | single | 2460.6 | 2850.6 | -13.7% | 82.5/89.6 | -7.8% | 2378.0/2760.5 | -13.9% | -13.9% | +15.9% |  |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=512] | 1 | single | 4054.9 | 5121.7 | -20.8% | 13.6/18.8 | -27.2% | 4041.2/5102.5 | -20.8% | -20.8% | +26.3% |  |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=512] | 8 | single | 4280.2 | 5434.0 | -21.2% | 14.5/19.6 | -26.0% | 4265.7/5414.0 | -21.2% | -21.2% | +27.0% |  |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=512] | 16 | single | 4274.2 | 5353.5 | -20.2% | 15.6/19.2 | -18.8% | 4258.6/5333.7 | -20.2% | -20.2% | +25.2% |  |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=512] | 32 | single | 4285.3 | 5396.2 | -20.6% | 25.0/26.3 | -4.9% | 4260.3/5369.4 | -20.7% | -20.7% | +25.9% |  |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=512] | 64 | single | 4664.5 | 5499.1 | -15.2% | 43.9/47.1 | -6.8% | 4620.5/5451.4 | -15.2% | -15.2% | +17.9% |  |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=512] | 128 | single | 5798.6 | 5603.6 | +3.5% | 82.5/89.9 | -8.2% | 5716.0/5513.3 | +3.7% | +3.7% | -3.4% |  |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=128] | 1 | single | 1016.5 | 1293.1 | -21.4% | 13.5/18.6 | -27.7% | 1003.0/1274.1 | -21.3% | -21.3% | +27.2% |  |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=128] | 8 | single | 1074.3 | 1389.1 | -22.7% | 18.1/19.5 | -7.3% | 1056.3/1369.2 | -22.9% | -22.9% | +29.3% |  |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=128] | 16 | single | 1088.6 | 1375.3 | -20.8% | 30.7/33.8 | -9.0% | 1057.9/1341.1 | -21.1% | -21.1% | +26.3% |  |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=128] | 32 | single | 1114.4 | 1412.0 | -21.1% | 55.0/62.4 | -11.9% | 1059.4/1349.0 | -21.5% | -21.5% | +26.7% |  |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=128] | 64 | single | 1187.7 | 1482.6 | -19.9% | 104.8/120.5 | -13.0% | 1082.8/1361.6 | -20.5% | -20.5% | +24.8% |  |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=128] | 128 | single | 1435.4 | 1615.7 | -11.2% | 203.9/233.9 | -12.8% | 1231.5/1381.5 | -10.9% | -10.9% | +12.6% |  |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=256] | 1 | single | 2027.8 | 2576.7 | -21.3% | 13.5/18.1 | -25.7% | 2014.3/2558.4 | -21.3% | -21.3% | +27.1% |  |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=256] | 8 | single | 2143.6 | 2745.6 | -21.9% | 18.1/19.6 | -7.9% | 2125.6/2725.5 | -22.0% | -22.0% | +28.1% |  |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=256] | 16 | single | 2155.1 | 2703.8 | -20.3% | 30.7/33.9 | -9.3% | 2124.4/2669.4 | -20.4% | -20.4% | +25.5% |  |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=256] | 32 | single | 2181.7 | 2757.6 | -20.9% | 55.0/62.5 | -12.0% | 2126.7/2694.8 | -21.1% | -21.1% | +26.4% |  |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=256] | 64 | single | 2342.9 | 2853.7 | -17.9% | 104.8/120.4 | -13.0% | 2238.1/2732.8 | -18.1% | -18.1% | +21.8% |  |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=256] | 128 | single | 2908.6 | 3043.5 | -4.4% | 203.9/233.9 | -12.8% | 2704.7/2809.3 | -3.7% | -3.7% | +4.6% |  |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=512] | 1 | single | 4052.9 | 5193.4 | -22.0% | 13.5/19.1 | -29.4% | 4039.4/5174.0 | -21.9% | -21.9% | +28.1% |  |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=512] | 8 | single | 4281.9 | 5522.2 | -22.5% | 18.1/19.9 | -9.1% | 4263.8/5501.8 | -22.5% | -22.5% | +29.0% |  |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=512] | 16 | single | 4289.4 | 5450.2 | -21.3% | 30.7/34.2 | -10.1% | 4258.6/5415.6 | -21.4% | -21.4% | +27.1% |  |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=512] | 32 | single | 4314.9 | 5510.0 | -21.7% | 55.0/62.7 | -12.3% | 4259.9/5446.9 | -21.8% | -21.8% | +27.7% |  |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=512] | 64 | single | 4914.3 | 5674.3 | -13.4% | 104.8/120.9 | -13.3% | 4809.5/5552.9 | -13.4% | -13.4% | +15.5% |  |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=512] | 128 | single | 6635.0 | 6411.8 | +3.5% | 203.9/234.2 | -12.9% | 6431.0/6177.2 | +4.1% | +4.1% | -3.4% |  |
| openai-community/gpt2 [max_new_tokens=128, seq_len=128] | 1 | single | 810.0 | 923.3 | -12.3% | 6.8/8.7 | -21.0% | 803.2/914.2 | -12.1% | -12.1% | +14.0% | ⚠예측기 미검증 구조 |
| openai-community/gpt2 [max_new_tokens=128, seq_len=128] | 8 | single | 853.7 | 932.3 | -8.4% | 8.9/12.3 | -28.1% | 844.8/919.5 | -8.1% | -8.1% | +9.2% | ⚠예측기 미검증 구조 |
| openai-community/gpt2 [max_new_tokens=128, seq_len=128] | 16 | single | 865.5 | 944.6 | -8.4% | 12.6/21.3 | -40.7% | 852.9/922.9 | -7.6% | -7.6% | +9.1% | ⚠예측기 미검증 구조 |
| openai-community/gpt2 [max_new_tokens=128, seq_len=128] | 32 | single | 909.2 | 985.7 | -7.8% | 24.3/37.3 | -34.7% | 884.8/947.9 | -6.7% | -6.7% | +8.4% | ⚠예측기 미검증 구조 |
| openai-community/gpt2 [max_new_tokens=128, seq_len=128] | 64 | single | 1106.2 | 1013.6 | +9.1% | 47.0/71.4 | -34.1% | 1059.1/941.5 | +12.5% | +12.5% | -8.4% | ⚠예측기 미검증 구조 |
| openai-community/gpt2 [max_new_tokens=128, seq_len=128] | 128 | single | 1537.1 | 1451.8 | +5.9% | 92.3/138.3 | -33.2% | 1444.7/1313.1 | +10.0% | +10.0% | -5.6% | ⚠예측기 미검증 구조 |
| openai-community/gpt2 [max_new_tokens=128, seq_len=256] | 1 | single | 808.9 | 946.9 | -14.6% | 6.9/8.7 | -20.2% | 802.0/937.8 | -14.5% | -14.5% | +17.1% | ⚠예측기 미검증 구조 |
| openai-community/gpt2 [max_new_tokens=128, seq_len=256] | 8 | single | 857.5 | 952.0 | -9.9% | 14.8/21.4 | -30.8% | 842.7/930.1 | -9.4% | -9.4% | +11.0% | ⚠예측기 미검증 구조 |
| openai-community/gpt2 [max_new_tokens=128, seq_len=256] | 16 | single | 895.9 | 952.4 | -5.9% | 28.7/37.5 | -23.4% | 867.2/914.4 | -5.2% | -5.2% | +6.3% | ⚠예측기 미검증 구조 |
| openai-community/gpt2 [max_new_tokens=128, seq_len=256] | 32 | steady | 1020.6 | 1026.6 | -0.6% | 55.7/71.7 | -22.3% | 964.8/954.4 | +1.1% | +1.1% | +0.6% | ⚠예측기 미검증 구조 |
| openai-community/gpt2 [max_new_tokens=128, seq_len=256] | 64 | single | 1496.3 | 1189.3 | +25.8% | 109.6/138.7 | -21.0% | 1386.6/1050.3 | +32.0% | +32.0% | -20.5% | ⚠예측기 미검증 구조 |
| openai-community/gpt2 [max_new_tokens=128, seq_len=256] | 128 | single | 2418.4 | 2166.3 | +11.6% | 217.8/275.9 | -21.1% | 2200.6/1890.0 | +16.4% | +16.4% | -10.4% | ⚠예측기 미검증 구조 |
| openai-community/gpt2 [max_new_tokens=128, seq_len=512] | 1 | single | 6.4 | 934.6 | — | —/9.0 | — | —/924.9 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2 [max_new_tokens=128, seq_len=512] | 8 | single | 29.8 | 983.6 | — | —/37.8 | — | —/945.4 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2 [max_new_tokens=128, seq_len=512] | 16 | single | 56.7 | 987.9 | — | —/72.1 | — | —/915.3 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2 [max_new_tokens=128, seq_len=512] | 32 | single | 108.8 | 1100.3 | — | —/139.6 | — | —/960.3 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2 [max_new_tokens=128, seq_len=512] | 64 | single | 217.7 | 1908.0 | — | —/277.7 | — | —/1629.7 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2 [max_new_tokens=128, seq_len=512] | 128 | single | 435.0 | 3613.6 | — | —/549.4 | — | —/3063.8 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2 [max_new_tokens=256, seq_len=128] | 1 | single | 1619.3 | 1837.0 | -11.9% | 6.8/8.7 | -21.5% | 1612.5/1827.9 | -11.8% | -11.8% | +13.4% | ⚠예측기 미검증 구조 |
| openai-community/gpt2 [max_new_tokens=256, seq_len=128] | 8 | single | 1704.7 | 1838.2 | -7.3% | 8.9/12.5 | -29.0% | 1695.8/1825.2 | -7.1% | -7.1% | +7.8% | ⚠예측기 미검증 구조 |
| openai-community/gpt2 [max_new_tokens=256, seq_len=128] | 16 | single | 1740.6 | 1849.2 | -5.9% | 12.6/21.5 | -41.3% | 1728.0/1827.3 | -5.4% | -5.4% | +6.2% | ⚠예측기 미검증 구조 |
| openai-community/gpt2 [max_new_tokens=256, seq_len=128] | 32 | single | 1881.9 | 1928.4 | -2.4% | 24.3/37.5 | -35.1% | 1857.5/1890.5 | -1.7% | -1.7% | +2.5% | ⚠예측기 미검증 구조 |
| openai-community/gpt2 [max_new_tokens=256, seq_len=128] | 64 | single | 2503.1 | 2054.3 | +21.8% | 47.0/71.6 | -34.3% | 2456.0/1982.3 | +23.9% | +23.9% | -17.9% | ⚠예측기 미검증 구조 |
| openai-community/gpt2 [max_new_tokens=256, seq_len=128] | 128 | single | 3752.1 | 3356.2 | +11.8% | 92.3/138.5 | -33.3% | 3659.7/3217.3 | +13.7% | +13.7% | -10.5% | ⚠예측기 미검증 구조 |
| openai-community/gpt2 [max_new_tokens=256, seq_len=256] | 1 | single | 1617.1 | 1859.2 | -13.0% | 6.9/8.6 | -19.5% | 1610.1/1850.1 | -13.0% | -13.0% | +15.0% | ⚠예측기 미검증 구조 |
| openai-community/gpt2 [max_new_tokens=256, seq_len=256] | 8 | single | 1706.3 | 1861.3 | -8.3% | 14.8/21.6 | -31.3% | 1691.5/1839.1 | -8.0% | -8.0% | +9.1% | ⚠예측기 미검증 구조 |
| openai-community/gpt2 [max_new_tokens=256, seq_len=256] | 16 | single | 1785.3 | 1880.5 | -5.1% | 28.7/37.6 | -23.6% | 1756.6/1842.4 | -4.7% | -4.7% | +5.3% | ⚠예측기 미검증 구조 |
| openai-community/gpt2 [max_new_tokens=256, seq_len=256] | 32 | single | 2074.2 | 1975.2 | +5.0% | 55.7/71.8 | -22.4% | 2018.4/1902.8 | +6.1% | +6.1% | -4.8% | ⚠예측기 미검증 구조 |
| openai-community/gpt2 [max_new_tokens=256, seq_len=256] | 64 | single | 3223.6 | 2536.3 | +27.1% | 109.6/138.8 | -21.1% | 3114.0/2397.2 | +29.9% | +29.9% | -21.3% | ⚠예측기 미검증 구조 |
| openai-community/gpt2 [max_new_tokens=256, seq_len=256] | 128 | single | 5395.1 | 4655.9 | +15.9% | 217.8/276.1 | -21.1% | 5177.3/4379.3 | +18.2% | +18.2% | -13.7% | ⚠예측기 미검증 구조 |
| openai-community/gpt2 [max_new_tokens=256, seq_len=512] | 1 | single | 6.4 | 1863.7 | — | —/9.3 | — | —/1854.0 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2 [max_new_tokens=256, seq_len=512] | 8 | single | 29.8 | 1916.5 | — | —/37.9 | — | —/1878.2 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2 [max_new_tokens=256, seq_len=512] | 16 | single | 56.7 | 1912.7 | — | —/72.4 | — | —/1840.0 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2 [max_new_tokens=256, seq_len=512] | 32 | single | 108.8 | 2180.1 | — | —/139.7 | — | —/2040.0 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2 [max_new_tokens=256, seq_len=512] | 64 | single | 217.7 | 3842.0 | — | —/277.8 | — | —/3563.8 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2 [max_new_tokens=256, seq_len=512] | 128 | single | 435.0 | 7296.5 | — | —/549.3 | — | —/6746.8 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2 [max_new_tokens=512, seq_len=128] | 1 | single | 4.6 | 3641.4 | — | —/8.9 | — | —/3632.1 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2 [max_new_tokens=512, seq_len=128] | 8 | single | 9.3 | 3669.3 | — | —/12.7 | — | —/3656.1 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2 [max_new_tokens=512, seq_len=128] | 16 | single | 15.3 | 3671.8 | — | —/21.7 | — | —/3649.6 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2 [max_new_tokens=512, seq_len=128] | 32 | single | 28.5 | 3817.1 | — | —/37.6 | — | —/3779.1 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2 [max_new_tokens=512, seq_len=128] | 64 | single | 54.3 | 5041.7 | — | —/71.5 | — | —/4969.8 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2 [max_new_tokens=512, seq_len=128] | 128 | single | 104.2 | 8935.0 | — | —/138.9 | — | —/8795.7 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2 [max_new_tokens=512, seq_len=256] | 1 | single | 4.8 | 3689.7 | — | —/8.9 | — | —/3680.4 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2 [max_new_tokens=512, seq_len=256] | 8 | single | 15.5 | 3719.8 | — | —/21.8 | — | —/3697.6 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2 [max_new_tokens=512, seq_len=256] | 16 | single | 28.7 | 3714.1 | — | —/37.8 | — | —/3675.9 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2 [max_new_tokens=512, seq_len=256] | 32 | single | 54.6 | 4002.8 | — | —/72.1 | — | —/3930.6 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2 [max_new_tokens=512, seq_len=256] | 64 | single | 105.0 | 6113.6 | — | —/139.0 | — | —/5974.1 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2 [max_new_tokens=512, seq_len=256] | 128 | single | 208.6 | 11426.5 | — | —/276.3 | — | —/11149.6 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2 [max_new_tokens=512, seq_len=512] | 1 | single | 6.4 | 3697.1 | — | —/9.5 | — | —/3687.2 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2 [max_new_tokens=512, seq_len=512] | 8 | single | 29.8 | 3786.6 | — | —/38.2 | — | —/3748.0 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2 [max_new_tokens=512, seq_len=512] | 16 | single | 56.7 | 3741.3 | — | —/72.6 | — | —/3668.1 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2 [max_new_tokens=512, seq_len=512] | 32 | single | 108.8 | 4783.1 | — | —/139.9 | — | —/4642.5 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2 [max_new_tokens=512, seq_len=512] | 64 | single | 217.7 | 8593.3 | — | —/278.1 | — | —/8314.8 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2 [max_new_tokens=512, seq_len=512] | 128 | single | 435.0 | 16476.9 | — | —/549.5 | — | —/15926.9 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=128] | 1 | single | 1232.0 | 1696.7 | -27.4% | 10.3/14.1 | -26.7% | 1221.7/1682.2 | -27.4% | -27.4% | +37.7% | ⚠예측기 미검증 구조 |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=128] | 8 | single | 1326.2 | 1721.7 | -23.0% | 15.7/27.5 | -42.9% | 1310.6/1693.7 | -22.6% | -22.6% | +29.8% | ⚠예측기 미검증 구조 |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=128] | 16 | single | 1399.3 | 1745.5 | -19.8% | 29.5/49.6 | -40.5% | 1369.8/1695.4 | -19.2% | -19.2% | +24.7% | ⚠예측기 미검증 구조 |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=128] | 32 | single | 1589.0 | 1846.6 | -14.0% | 56.7/92.8 | -38.9% | 1532.3/1753.2 | -12.6% | -12.6% | +16.2% | ⚠예측기 미검증 구조 |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=128] | 64 | single | 2201.7 | 2024.3 | +8.8% | 110.7/181.1 | -38.9% | 2091.0/1842.8 | +13.5% | +13.5% | -8.1% | ⚠예측기 미검증 구조 |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=128] | 128 | single | 3789.3 | 3570.1 | +6.1% | 219.5/345.1 | -36.4% | 3569.8/3224.6 | +10.7% | +10.7% | -5.8% | ⚠예측기 미검증 구조 |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=256] | 1 | single | 1229.6 | 1741.9 | -29.4% | 10.6/14.6 | -27.7% | 1219.0/1726.8 | -29.4% | -29.4% | +41.7% | ⚠예측기 미검증 구조 |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=256] | 8 | single | 1348.3 | 1759.8 | -23.4% | 35.4/49.9 | -29.1% | 1312.9/1709.3 | -23.2% | -23.2% | +30.5% | ⚠예측기 미검증 구조 |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=256] | 16 | single | 1525.8 | 1799.2 | -15.2% | 68.3/93.2 | -26.8% | 1457.6/1705.5 | -14.5% | -14.5% | +17.9% | ⚠예측기 미검증 구조 |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=256] | 32 | steady | 2082.7 | 1946.2 | +7.0% | 133.9/182.0 | -26.5% | 1948.8/1763.8 | +10.5% | +10.5% | -6.6% | ⚠예측기 미검증 구조 |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=256] | 64 | single | 3417.4 | 2917.6 | +17.1% | 265.5/346.7 | -23.4% | 3151.9/2570.4 | +22.6% | +22.6% | -14.6% | ⚠예측기 미검증 구조 |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=256] | 128 | single | 6083.5 | 5458.1 | +11.5% | 528.6/691.6 | -23.6% | 5554.9/4766.1 | +16.5% | +16.5% | -10.3% | ⚠예측기 미검증 구조 |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=512] | 1 | single | 16.3 | 1724.6 | — | —/15.3 | — | —/1708.8 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=512] | 8 | single | 85.5 | 1792.6 | — | —/94.2 | — | —/1697.9 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=512] | 16 | single | 165.1 | 1884.7 | — | —/183.4 | — | —/1700.8 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=512] | 32 | single | 324.5 | 2654.5 | — | —/349.4 | — | —/2304.6 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=512] | 64 | single | 646.5 | 4808.2 | — | —/696.8 | — | —/4110.9 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=128] | 1 | single | 2462.2 | 3386.6 | -27.3% | 10.3/14.2 | -27.3% | 2451.9/3372.0 | -27.3% | -27.3% | +37.5% | ⚠예측기 미검증 구조 |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=128] | 8 | single | 2653.3 | 3391.5 | -21.8% | 15.7/27.6 | -43.1% | 2637.6/3363.4 | -21.6% | -21.6% | +27.8% | ⚠예측기 미검증 구조 |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=128] | 16 | single | 2870.7 | 3420.9 | -16.1% | 29.5/49.7 | -40.6% | 2841.2/3370.7 | -15.7% | -15.7% | +19.2% | ⚠예측기 미검증 구조 |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=128] | 32 | single | 3554.3 | 3610.2 | -1.5% | 56.7/92.9 | -39.0% | 3497.6/3516.7 | -0.5% | -0.5% | +1.6% | ⚠예측기 미검증 구조 |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=128] | 64 | single | 5374.3 | 4609.2 | +16.6% | 110.7/181.2 | -38.9% | 5263.5/4427.6 | +18.9% | +18.9% | -14.2% | ⚠예측기 미검증 구조 |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=128] | 128 | single | 9380.2 | 8366.9 | +12.1% | 219.5/345.3 | -36.4% | 9160.6/8021.2 | +14.2% | +14.2% | -10.8% | ⚠예측기 미검증 구조 |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=256] | 1 | single | 2457.0 | 3472.2 | -29.2% | 10.6/14.9 | -29.0% | 2446.5/3456.9 | -29.2% | -29.2% | +41.3% | ⚠예측기 미검증 구조 |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=256] | 8 | single | 2676.5 | 3463.6 | -22.7% | 35.4/50.0 | -29.2% | 2641.1/3413.1 | -22.6% | -22.6% | +29.4% | ⚠예측기 미검증 구조 |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=256] | 16 | single | 3087.5 | 3508.0 | -12.0% | 68.3/93.4 | -26.9% | 3019.2/3414.1 | -11.6% | -11.6% | +13.6% | ⚠예측기 미검증 구조 |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=256] | 32 | single | 4469.5 | 3865.3 | +15.6% | 133.9/182.1 | -26.5% | 4335.6/3682.8 | +17.7% | +17.7% | -13.5% | ⚠예측기 미검증 구조 |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=256] | 64 | single | 7659.2 | 6276.1 | +22.0% | 265.5/346.7 | -23.4% | 7393.6/5928.9 | +24.7% | +24.7% | -18.1% | ⚠예측기 미검증 구조 |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=256] | 128 | single | 13675.1 | 11827.1 | +15.6% | 528.6/691.6 | -23.6% | 13146.5/11135.0 | +18.1% | +18.1% | -13.5% | ⚠예측기 미검증 구조 |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=512] | 1 | single | 16.3 | 3461.1 | — | —/15.4 | — | —/3445.3 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=512] | 8 | single | 85.5 | 3514.2 | — | —/94.2 | — | —/3419.4 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=512] | 16 | single | 165.1 | 3602.4 | — | —/183.5 | — | —/3418.4 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=512] | 32 | single | 324.5 | 5370.1 | — | —/349.5 | — | —/5020.3 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=512] | 64 | single | 646.5 | 9734.3 | — | —/697.0 | — | —/9036.9 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=128] | 1 | single | 9.2 | 6943.7 | — | —/14.8 | — | —/6928.2 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=128] | 8 | single | 24.7 | 6889.8 | — | —/27.8 | — | —/6861.5 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=128] | 16 | single | 43.9 | 6927.6 | — | —/50.0 | — | —/6877.2 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=128] | 32 | single | 82.5 | 7905.6 | — | —/93.4 | — | —/7811.8 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=128] | 64 | single | 158.7 | 12129.1 | — | —/181.7 | — | —/11947.0 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=128] | 128 | single | 311.6 | 22710.5 | — | —/346.1 | — | —/22363.9 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=256] | 1 | single | 10.4 | 6857.8 | — | —/15.1 | — | —/6842.3 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=256] | 8 | single | 44.1 | 6797.4 | — | —/50.3 | — | —/6746.6 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=256] | 16 | single | 83.2 | 6889.5 | — | —/93.6 | — | —/6795.4 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=256] | 32 | single | 159.7 | 8886.4 | — | —/182.3 | — | —/8703.7 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=256] | 64 | single | 313.4 | 15336.9 | — | —/346.7 | — | —/14989.7 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=256] | 128 | single | 623.3 | 29434.2 | — | —/691.9 | — | —/28741.7 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=512] | 1 | single | 16.3 | 6836.3 | — | —/15.5 | — | —/6820.4 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=512] | 8 | single | 85.5 | 6880.5 | — | —/94.4 | — | —/6785.5 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=512] | 16 | single | 165.1 | 7474.9 | — | —/183.7 | — | —/7290.7 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=512] | 32 | single | 324.5 | 11981.6 | — | —/349.7 | — | —/11631.4 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=512] | 64 | single | 646.5 | 21947.4 | — | —/697.1 | — | —/21249.8 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=128] | 1 | single | 2999.5 | 3230.3 | -7.1% | 23.3/26.2 | -11.0% | 2976.2/3203.5 | -7.1% | -7.1% | +7.7% | ⚠예측기 미검증 구조 |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=128] | 8 | single | 3223.4 | 3360.5 | -4.1% | 43.5/98.0 | -55.6% | 3179.9/3261.9 | -2.5% | -2.5% | +4.3% | ⚠예측기 미검증 구조 |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=128] | 16 | single | 3458.3 | 3405.6 | +1.5% | 84.1/181.9 | -53.8% | 3374.2/3223.1 | +4.7% | +4.7% | -1.5% | ⚠예측기 미검증 구조 |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=128] | 32 | single | 4078.3 | 3848.7 | +6.0% | 163.7/336.3 | -51.3% | 3914.6/3511.8 | +11.5% | +11.5% | -5.6% | ⚠예측기 미검증 구조 |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=128] | 64 | single | 6086.8 | 6152.0 | -1.1% | 324.3/644.5 | -49.7% | 5762.4/5506.9 | +4.6% | +4.6% | +1.1% | ⚠예측기 미검증 구조 |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=256] | 1 | single | 3000.2 | 3261.2 | -8.0% | 23.6/27.5 | -14.3% | 2976.7/3233.1 | -7.9% | -7.9% | +8.7% | ⚠예측기 미검증 구조 |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=256] | 8 | single | 3292.1 | 3420.4 | -3.8% | 102.4/182.9 | -44.0% | 3189.7/3236.9 | -1.5% | -1.5% | +3.9% | ⚠예측기 미검증 구조 |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=256] | 16 | single | 3913.1 | 3566.9 | +9.7% | 199.7/337.5 | -40.8% | 3713.4/3228.9 | +15.0% | +15.0% | -8.8% | ⚠예측기 미검증 구조 |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=256] | 32 | steady | 5743.6 | 5220.1 | +10.0% | 396.5/646.9 | -38.7% | 5347.1/4572.7 | +16.9% | +16.9% | -9.1% | ⚠예측기 미검증 구조 |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=256] | 64 | single | 9725.1 | 9178.9 | +5.9% | 787.8/1282.3 | -38.6% | 8937.2/7896.1 | +13.2% | +13.2% | -5.6% | ⚠예측기 미검증 구조 |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=512] | 1 | single | 56.4 | 3261.7 | — | —/53.0 | — | —/3208.2 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=512] | 8 | single | 316.0 | 3587.0 | — | —/340.3 | — | —/3246.1 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=512] | 16 | single | 630.2 | 5002.3 | — | —/651.6 | — | —/4350.1 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=512] | 32 | single | 1265.2 | 8275.6 | — | —/1291.2 | — | —/6983.7 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=128] | 1 | single | 5999.6 | 6519.8 | -8.0% | 23.3/26.0 | -10.2% | 5976.2/6492.8 | -8.0% | -8.0% | +8.7% | ⚠예측기 미검증 구조 |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=128] | 8 | single | 6438.9 | 6642.3 | -3.1% | 43.5/98.1 | -55.7% | 6395.4/6543.7 | -2.3% | -2.3% | +3.2% | ⚠예측기 미검증 구조 |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=128] | 16 | single | 7199.9 | 6727.5 | +7.0% | 84.1/182.1 | -53.8% | 7115.7/6544.7 | +8.7% | +8.7% | -6.6% | ⚠예측기 미검증 구조 |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=128] | 32 | single | 9462.1 | 8447.0 | +12.0% | 163.7/336.3 | -51.3% | 9298.4/8110.2 | +14.7% | +14.7% | -10.7% | ⚠예측기 미검증 구조 |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=128] | 64 | single | 15081.8 | 14099.3 | +7.0% | 324.3/644.4 | -49.7% | 14757.5/13454.4 | +9.7% | +9.7% | -6.5% | ⚠예측기 미검증 구조 |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=256] | 1 | single | 6000.7 | 6421.0 | -6.5% | 23.6/27.5 | -14.2% | 5977.2/6392.9 | -6.5% | -6.5% | +7.0% | ⚠예측기 미검증 구조 |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=256] | 8 | single | 6517.4 | 6632.9 | -1.7% | 102.4/183.0 | -44.0% | 6415.0/6449.2 | -0.5% | -0.5% | +1.8% | ⚠예측기 미검증 구조 |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=256] | 16 | single | 7996.7 | 7363.3 | +8.6% | 199.7/337.6 | -40.9% | 7797.0/7024.9 | +11.0% | +11.0% | -7.9% | ⚠예측기 미검증 구조 |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=256] | 32 | single | 12571.5 | 11039.1 | +13.9% | 396.5/647.0 | -38.7% | 12174.9/10391.2 | +17.2% | +17.2% | -12.2% | ⚠예측기 미검증 구조 |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=512] | 1 | single | 56.4 | 6431.2 | — | —/53.2 | — | —/6377.4 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=512] | 8 | single | 316.0 | 6842.0 | — | —/340.3 | — | —/6501.3 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=512] | 16 | single | 630.2 | 10005.5 | — | —/651.9 | — | —/9353.1 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=512] | 32 | single | 1265.2 | 16543.9 | — | —/1291.0 | — | —/15252.0 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=128] | 1 | single | 22.3 | 12962.6 | — | —/26.7 | — | —/12935.3 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=128] | 8 | single | 87.9 | 13188.5 | — | —/98.2 | — | —/13089.6 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=128] | 16 | single | 161.0 | 14846.0 | — | —/182.3 | — | —/14663.1 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=128] | 32 | single | 309.9 | 21285.7 | — | —/336.5 | — | —/20948.6 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=256] | 1 | single | 31.0 | 12867.3 | — | —/27.6 | — | —/12838.9 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=256] | 8 | single | 161.2 | 13203.3 | — | —/183.3 | — | —/13019.5 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=256] | 16 | single | 309.0 | 16697.2 | — | —/337.7 | — | —/16359.0 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=256] | 32 | single | 618.6 | 26334.1 | — | —/647.2 | — | —/25686.3 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=512] | 1 | single | 56.4 | 12842.9 | — | —/53.3 | — | —/12788.9 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=512] | 8 | single | 316.0 | 14375.5 | — | —/340.7 | — | —/14034.1 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=512] | 16 | single | 630.2 | 21845.9 | — | —/652.1 | — | —/21193.2 | — | — | — | 제외: prefill_fallback |

### 6.2 generate — 모델별 평균 절대오차 (범위), 배치 1 과 배치 8 이상

| model | 구분 | n | 요청 지연 | prefill | decode(토큰당 TPOT) |
|---|---|---|---|---|---|
| Qwen/Qwen2-1.5B | 배치 1 | 9 | 7.5% (6.5~8.6) | 8.3% (0.3~19.0) | 7.5% (6.5~8.6) |
| Qwen/Qwen2-1.5B | 배치 ≥ 8 | 45 | 10.5% (0.4~19.9) | 7.0% (0.5~15.6) | 11.1% (1.6~21.3) |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 | 배치 1 | 9 | 10.8% (9.0~13.0) | 9.2% (2.7~18.9) | 10.8% (9.0~13.1) |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 | 배치 ≥ 8 | 45 | 12.5% (0.2~22.9) | 19.1% (0.8~39.3) | 13.4% (0.7~22.6) |
| facebook/opt-125m | 배치 1 | 9 | 10.8% (10.0~11.5) | 22.1% (14.7~27.8) | 10.7% (9.8~11.5) |
| facebook/opt-125m | 배치 ≥ 8 | 45 | 12.3% (0.7~36.2) | 7.9% (5.2~18.2) | 13.0% (0.6~37.9) |
| google-t5/t5-3b | 배치 1 | 9 | 9.3% (8.1~10.8) | 22.5% (12.2~28.4) | 9.2% (7.9~10.6) |
| google-t5/t5-3b | 배치 ≥ 8 | 29 | 10.3% (0.5~27.9) | 12.2% (3.0~29.3) | 10.2% (0.7~27.7) |
| google-t5/t5-base | 배치 1 | 9 | 19.0% (18.0~19.7) | 11.5% (10.4~13.4) | 19.0% (18.1~19.7) |
| google-t5/t5-base | 배치 ≥ 8 | 45 | 15.6% (0.1~21.4) | 10.8% (1.3~20.0) | 15.7% (0.5~21.6) |
| google-t5/t5-small | 배치 1 | 9 | 21.4% (20.5~22.0) | 27.0% (25.4~29.4) | 21.3% (20.4~22.0) |
| google-t5/t5-small | 배치 ≥ 8 | 45 | 18.5% (0.8~22.9) | 13.5% (1.8~28.0) | 18.6% (0.7~22.9) |
| openai-community/gpt2 | 배치 1 | 4 | 12.9% (11.9~14.6) | 20.5% (19.5~21.5) | 12.8% (11.8~14.5) |
| openai-community/gpt2 | 배치 ≥ 8 | 20 | 10.2% (0.6~27.1) | 29.1% (21.0~41.3) | 11.4% (1.1~32.0) |
| openai-community/gpt2-medium | 배치 1 | 4 | 28.3% (27.3~29.4) | 27.7% (26.7~29.0) | 28.3% (27.3~29.4) |
| openai-community/gpt2-medium | 배치 ≥ 8 | 20 | 15.1% (1.5~23.4) | 32.7% (23.4~43.1) | 16.6% (0.5~24.7) |
| openai-community/gpt2-xl | 배치 1 | 4 | 7.4% (6.5~8.0) | 12.4% (10.2~14.3) | 7.4% (6.5~8.0) |
| openai-community/gpt2-xl | 배치 ≥ 8 | 15 | 6.4% (1.1~13.9) | 47.1% (38.6~55.7) | 8.9% (0.5~17.2) |

### 6.3 오차가 어디서 나나 — prefill vs decode (부호 있는 오차의 중앙값)

| model | n | prefill 오차 중앙값 | decode 오차 중앙값 | 더 큰 쪽 |
|---|---|---|---|---|
| Qwen/Qwen2-1.5B | 54 | +6.1% | +9.1% | decode |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 | 54 | +15.3% | +11.1% | prefill |
| facebook/opt-125m | 54 | -6.3% | -5.3% | prefill |
| google-t5/t5-3b | 38 | -9.3% | -8.7% | prefill |
| google-t5/t5-base | 54 | -11.7% | -18.3% | decode |
| google-t5/t5-small | 54 | -13.0% | -21.1% | decode |
| openai-community/gpt2 | 24 | -25.8% | -4.9% | prefill |
| openai-community/gpt2-medium | 24 | -29.1% | -12.1% | prefill |
| openai-community/gpt2-xl | 19 | -44.0% | +4.7% | prefill |

→ 예측기 담당에게 넘길 근거다. 부호가 +면 예측이 실측보다 크다 (과대 예측).

### 6.4 이미지 — 해상도별 처리량 오차 (예측 vs A)

| model | 해상도 | n | 평균 절대오차 (범위) | 비고 |
|---|---|---|---|---|
| microsoft/resnet-18 | 128 | 6 | 17.1% (1.7~36.1) | 224 외 해상도는 예측기 미검증 구간 (예측기는 경고만 낸다) |
| microsoft/resnet-18 | 224 | 6 | 10.0% (0.5~34.2) |  |
| microsoft/resnet-18 | 256 | 6 | 9.1% (0.3~33.4) | 224 외 해상도는 예측기 미검증 구간 (예측기는 경고만 낸다) |
| microsoft/resnet-18 | 512 | 6 | 6.0% (0.2~25.1) | 224 외 해상도는 예측기 미검증 구간 (예측기는 경고만 낸다) |
| microsoft/resnet-50 | 128 | 6 | 12.3% (0.8~22.4) | 224 외 해상도는 예측기 미검증 구간 (예측기는 경고만 낸다) |
| microsoft/resnet-50 | 224 | 6 | 6.9% (1.3~22.8) |  |
| microsoft/resnet-50 | 256 | 6 | 6.6% (0.1~22.0) | 224 외 해상도는 예측기 미검증 구간 (예측기는 경고만 낸다) |
| microsoft/resnet-50 | 512 | 6 | 4.3% (0.1~21.5) | 224 외 해상도는 예측기 미검증 구간 (예측기는 경고만 낸다) |

### 6.5 대조에서 제외한 행

- google/mobilenet_v2_1.0_224 [resolution=128] b1: 예측 error
- google/mobilenet_v2_1.0_224 [resolution=128] b8: 예측 error
- google/mobilenet_v2_1.0_224 [resolution=128] b16: 예측 error
- google/mobilenet_v2_1.0_224 [resolution=128] b32: 예측 error
- google/mobilenet_v2_1.0_224 [resolution=128] b64: 예측 error
- google/mobilenet_v2_1.0_224 [resolution=128] b128: 예측 error
- google/mobilenet_v2_1.0_224 [resolution=224] b1: 예측 error
- google/mobilenet_v2_1.0_224 [resolution=224] b8: 예측 error
- google/mobilenet_v2_1.0_224 [resolution=224] b16: 예측 error
- google/mobilenet_v2_1.0_224 [resolution=224] b32: 예측 error
- google/mobilenet_v2_1.0_224 [resolution=224] b64: 예측 error
- google/mobilenet_v2_1.0_224 [resolution=224] b128: 예측 error
- google/mobilenet_v2_1.0_224 [resolution=256] b1: 예측 error
- google/mobilenet_v2_1.0_224 [resolution=256] b8: 예측 error
- google/mobilenet_v2_1.0_224 [resolution=256] b16: 예측 error
- google/mobilenet_v2_1.0_224 [resolution=256] b32: 예측 error
- google/mobilenet_v2_1.0_224 [resolution=256] b64: 예측 error
- google/mobilenet_v2_1.0_224 [resolution=256] b128: 예측 error
- google/mobilenet_v2_1.0_224 [resolution=512] b1: 예측 error
- google/mobilenet_v2_1.0_224 [resolution=512] b8: 예측 error
- google/mobilenet_v2_1.0_224 [resolution=512] b16: 예측 error
- google/mobilenet_v2_1.0_224 [resolution=512] b32: 예측 error
- google/mobilenet_v2_1.0_224 [resolution=512] b64: 예측 error
- google/mobilenet_v2_1.0_224 [resolution=512] b128: 예측 error
- openai-community/gpt2 [max_new_tokens=128, seq_len=512] b1: prefill_fallback
- openai-community/gpt2 [max_new_tokens=128, seq_len=512] b8: prefill_fallback
- openai-community/gpt2 [max_new_tokens=128, seq_len=512] b16: prefill_fallback
- openai-community/gpt2 [max_new_tokens=128, seq_len=512] b32: prefill_fallback
- openai-community/gpt2 [max_new_tokens=128, seq_len=512] b64: prefill_fallback
- openai-community/gpt2 [max_new_tokens=128, seq_len=512] b128: prefill_fallback
- openai-community/gpt2 [max_new_tokens=256, seq_len=512] b1: prefill_fallback
- openai-community/gpt2 [max_new_tokens=256, seq_len=512] b8: prefill_fallback
- openai-community/gpt2 [max_new_tokens=256, seq_len=512] b16: prefill_fallback
- openai-community/gpt2 [max_new_tokens=256, seq_len=512] b32: prefill_fallback
- openai-community/gpt2 [max_new_tokens=256, seq_len=512] b64: prefill_fallback
- openai-community/gpt2 [max_new_tokens=256, seq_len=512] b128: prefill_fallback
- openai-community/gpt2 [max_new_tokens=512, seq_len=128] b1: prefill_fallback
- openai-community/gpt2 [max_new_tokens=512, seq_len=128] b8: prefill_fallback
- openai-community/gpt2 [max_new_tokens=512, seq_len=128] b16: prefill_fallback
- openai-community/gpt2 [max_new_tokens=512, seq_len=128] b32: prefill_fallback
- openai-community/gpt2 [max_new_tokens=512, seq_len=128] b64: prefill_fallback
- openai-community/gpt2 [max_new_tokens=512, seq_len=128] b128: prefill_fallback
- openai-community/gpt2 [max_new_tokens=512, seq_len=256] b1: prefill_fallback
- openai-community/gpt2 [max_new_tokens=512, seq_len=256] b8: prefill_fallback
- openai-community/gpt2 [max_new_tokens=512, seq_len=256] b16: prefill_fallback
- openai-community/gpt2 [max_new_tokens=512, seq_len=256] b32: prefill_fallback
- openai-community/gpt2 [max_new_tokens=512, seq_len=256] b64: prefill_fallback
- openai-community/gpt2 [max_new_tokens=512, seq_len=256] b128: prefill_fallback
- openai-community/gpt2 [max_new_tokens=512, seq_len=512] b1: prefill_fallback
- openai-community/gpt2 [max_new_tokens=512, seq_len=512] b8: prefill_fallback
- openai-community/gpt2 [max_new_tokens=512, seq_len=512] b16: prefill_fallback
- openai-community/gpt2 [max_new_tokens=512, seq_len=512] b32: prefill_fallback
- openai-community/gpt2 [max_new_tokens=512, seq_len=512] b64: prefill_fallback
- openai-community/gpt2 [max_new_tokens=512, seq_len=512] b128: prefill_fallback
- openai-community/gpt2-medium [max_new_tokens=128, seq_len=512] b1: prefill_fallback
- openai-community/gpt2-medium [max_new_tokens=128, seq_len=512] b8: prefill_fallback
- openai-community/gpt2-medium [max_new_tokens=128, seq_len=512] b16: prefill_fallback
- openai-community/gpt2-medium [max_new_tokens=128, seq_len=512] b32: prefill_fallback
- openai-community/gpt2-medium [max_new_tokens=128, seq_len=512] b64: prefill_fallback
- openai-community/gpt2-medium [max_new_tokens=256, seq_len=512] b1: prefill_fallback
- openai-community/gpt2-medium [max_new_tokens=256, seq_len=512] b8: prefill_fallback
- openai-community/gpt2-medium [max_new_tokens=256, seq_len=512] b16: prefill_fallback
- openai-community/gpt2-medium [max_new_tokens=256, seq_len=512] b32: prefill_fallback
- openai-community/gpt2-medium [max_new_tokens=256, seq_len=512] b64: prefill_fallback
- openai-community/gpt2-medium [max_new_tokens=512, seq_len=128] b1: prefill_fallback
- openai-community/gpt2-medium [max_new_tokens=512, seq_len=128] b8: prefill_fallback
- openai-community/gpt2-medium [max_new_tokens=512, seq_len=128] b16: prefill_fallback
- openai-community/gpt2-medium [max_new_tokens=512, seq_len=128] b32: prefill_fallback
- openai-community/gpt2-medium [max_new_tokens=512, seq_len=128] b64: prefill_fallback
- openai-community/gpt2-medium [max_new_tokens=512, seq_len=128] b128: prefill_fallback
- openai-community/gpt2-medium [max_new_tokens=512, seq_len=256] b1: prefill_fallback
- openai-community/gpt2-medium [max_new_tokens=512, seq_len=256] b8: prefill_fallback
- openai-community/gpt2-medium [max_new_tokens=512, seq_len=256] b16: prefill_fallback
- openai-community/gpt2-medium [max_new_tokens=512, seq_len=256] b32: prefill_fallback
- openai-community/gpt2-medium [max_new_tokens=512, seq_len=256] b64: prefill_fallback
- openai-community/gpt2-medium [max_new_tokens=512, seq_len=256] b128: prefill_fallback
- openai-community/gpt2-medium [max_new_tokens=512, seq_len=512] b1: prefill_fallback
- openai-community/gpt2-medium [max_new_tokens=512, seq_len=512] b8: prefill_fallback
- openai-community/gpt2-medium [max_new_tokens=512, seq_len=512] b16: prefill_fallback
- openai-community/gpt2-medium [max_new_tokens=512, seq_len=512] b32: prefill_fallback
- openai-community/gpt2-medium [max_new_tokens=512, seq_len=512] b64: prefill_fallback
- openai-community/gpt2-xl [max_new_tokens=128, seq_len=512] b1: prefill_fallback
- openai-community/gpt2-xl [max_new_tokens=128, seq_len=512] b8: prefill_fallback
- openai-community/gpt2-xl [max_new_tokens=128, seq_len=512] b16: prefill_fallback
- openai-community/gpt2-xl [max_new_tokens=128, seq_len=512] b32: prefill_fallback
- openai-community/gpt2-xl [max_new_tokens=256, seq_len=512] b1: prefill_fallback
- openai-community/gpt2-xl [max_new_tokens=256, seq_len=512] b8: prefill_fallback
- openai-community/gpt2-xl [max_new_tokens=256, seq_len=512] b16: prefill_fallback
- openai-community/gpt2-xl [max_new_tokens=256, seq_len=512] b32: prefill_fallback
- openai-community/gpt2-xl [max_new_tokens=512, seq_len=128] b1: prefill_fallback
- openai-community/gpt2-xl [max_new_tokens=512, seq_len=128] b8: prefill_fallback
- openai-community/gpt2-xl [max_new_tokens=512, seq_len=128] b16: prefill_fallback
- openai-community/gpt2-xl [max_new_tokens=512, seq_len=128] b32: prefill_fallback
- openai-community/gpt2-xl [max_new_tokens=512, seq_len=256] b1: prefill_fallback
- openai-community/gpt2-xl [max_new_tokens=512, seq_len=256] b8: prefill_fallback
- openai-community/gpt2-xl [max_new_tokens=512, seq_len=256] b16: prefill_fallback
- openai-community/gpt2-xl [max_new_tokens=512, seq_len=256] b32: prefill_fallback
- openai-community/gpt2-xl [max_new_tokens=512, seq_len=512] b1: prefill_fallback
- openai-community/gpt2-xl [max_new_tokens=512, seq_len=512] b8: prefill_fallback
- openai-community/gpt2-xl [max_new_tokens=512, seq_len=512] b16: prefill_fallback
- 실측 `oom` 행 21개 (대조 대상 아님): google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=128] b128, google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=256] b128, google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=512] b64, google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=128] b128, google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=256] b64, google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=512] b64, google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=128] b64, google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=256] b64, google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=512] b32, openai-community/gpt2-medium [max_new_tokens=128, seq_len=512] b128, openai-community/gpt2-medium [max_new_tokens=256, seq_len=512] b128, openai-community/gpt2-medium [max_new_tokens=512, seq_len=512] b128, openai-community/gpt2-xl [max_new_tokens=128, seq_len=128] b128, openai-community/gpt2-xl [max_new_tokens=128, seq_len=256] b128, openai-community/gpt2-xl [max_new_tokens=128, seq_len=512] b64, openai-community/gpt2-xl [max_new_tokens=256, seq_len=128] b128, openai-community/gpt2-xl [max_new_tokens=256, seq_len=256] b64, openai-community/gpt2-xl [max_new_tokens=256, seq_len=512] b64, openai-community/gpt2-xl [max_new_tokens=512, seq_len=128] b64, openai-community/gpt2-xl [max_new_tokens=512, seq_len=256] b64 …
- 실측 `skipped_oom` 행 14개 (대조 대상 아님): google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=512] b128, google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=256] b128, google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=512] b128, google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=128] b128, google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=256] b128, google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=512] b64, google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=512] b128, openai-community/gpt2-xl [max_new_tokens=128, seq_len=512] b128, openai-community/gpt2-xl [max_new_tokens=256, seq_len=256] b128, openai-community/gpt2-xl [max_new_tokens=256, seq_len=512] b128, openai-community/gpt2-xl [max_new_tokens=512, seq_len=128] b128, openai-community/gpt2-xl [max_new_tokens=512, seq_len=256] b128, openai-community/gpt2-xl [max_new_tokens=512, seq_len=512] b64, openai-community/gpt2-xl [max_new_tokens=512, seq_len=512] b128

