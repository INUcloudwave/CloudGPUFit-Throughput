# 예측 처리량 vs 실측 처리량 — 예측 타깃 g6.xlarge (NVIDIA L4) / 실측 g6.xlarge (NVIDIA L4)

> 처리량 정의: 초당 처리 건수(rps) = batch ÷ 1회 forward 벽시계 시간 (H2D·D2H 포함).  
> 한 건 = 입력 1개 (이미지 1장 / 128토큰 문장 1개 / 오디오 2초). 토큰/초가 아니며, 디코딩(generate)은 포함하지 않는다.  
> 오차율 = |예측 − 실측| ÷ 실측. 실측 = 평형 지속 처리량 C (thermal_mode=warm, 평형 판정 통과).  
> 오차율은 예측기 출력과 실제 인스턴스 실측의 차이이며, 예측기 내부 ML 모델의 학습 오차가 아니다.

측정: 2026-11-15T15:32:15.521338+00:00, torch 2.6.0+cu124, driver 595.112.07
실측 행 529개 (ok 529 / oom 0 / error 0 / dry_run 0), 예측 성공 505개
중복으로 버린 실측 행: 0

## 1. 처리량 ★
| model | batch | n | 예측 P | A 중앙값 | C 중앙값 | C 평균 ± 표준편차 | C CV | P/C | 오차율(%) | 평형 판정 |
|---|---|---|---|---|---|---|---|---|---|---|
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=128] | 1 | 1 | 0.28 | 0.32 | — | — | - | — | — | - |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=128] | 8 | 1 | 1.87 | 2.48 | — | — | - | — | — | - |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=128] | 16 | 1 | 3.89 | 4.81 | — | — | - | — | — | - |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=128] | 32 | 1 | 6.73 | 8.28 | — | — | - | — | — | - |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=128] | 64 | 1 | 10.66 | 10.69 | — | — | - | — | — | - |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=128] | 128 | 1 | 14.60 | 12.57 | — | — | - | — | — | - |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=256] | 1 | 1 | 0.28 | 0.32 | — | — | - | — | — | - |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=256] | 8 | 1 | 1.82 | 2.38 | — | — | - | — | — | - |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=256] | 16 | 1 | 3.53 | 4.53 | — | — | - | — | — | - |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=256] | 32 | 1 | 5.60 | 6.26 | 6.39 | 6.39 ± - | - | 0.877 | 12.3 | 통과 (연장 3) |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=256] | 64 | 1 | 8.01 | 7.30 | — | — | - | — | — | - |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=256] | 128 | 1 | 9.86 | 8.38 | — | — | - | — | — | - |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=512] | 1 | 1 | 0.28 | 0.32 | — | — | - | — | — | - |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=512] | 8 | 1 | 1.69 | 2.30 | — | — | - | — | — | - |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=512] | 16 | 1 | 2.88 | 3.45 | — | — | - | — | — | - |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=512] | 32 | 1 | 4.12 | 4.04 | — | — | - | — | — | - |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=512] | 64 | 1 | 5.29 | 4.57 | — | — | - | — | — | - |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=512] | 128 | 1 | 5.79 | 4.98 | — | — | - | — | — | - |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=128] | 1 | 1 | 0.14 | 0.16 | — | — | - | — | — | - |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=128] | 8 | 1 | 0.93 | 1.27 | — | — | - | — | — | - |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=128] | 16 | 1 | 1.91 | 2.46 | — | — | - | — | — | - |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=128] | 32 | 1 | 3.27 | 3.81 | — | — | - | — | — | - |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=128] | 64 | 1 | 5.11 | 4.82 | — | — | - | — | — | - |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=128] | 128 | 1 | 6.82 | 5.54 | — | — | - | — | — | - |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=256] | 1 | 1 | 0.14 | 0.16 | — | — | - | — | — | - |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=256] | 8 | 1 | 0.92 | 1.22 | — | — | - | — | — | - |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=256] | 16 | 1 | 1.77 | 2.24 | — | — | - | — | — | - |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=256] | 32 | 1 | 2.84 | 2.98 | — | — | - | — | — | - |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=256] | 64 | 1 | 4.08 | 3.50 | — | — | - | — | — | - |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=256] | 128 | 1 | 5.00 | 3.98 | — | — | - | — | — | - |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=512] | 1 | 1 | 0.14 | 0.16 | — | — | - | — | — | - |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=512] | 8 | 1 | 0.86 | 1.20 | — | — | - | — | — | - |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=512] | 16 | 1 | 1.50 | 1.74 | — | — | - | — | — | - |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=512] | 32 | 1 | 2.19 | 2.04 | — | — | - | — | — | - |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=512] | 64 | 1 | 2.90 | 2.34 | — | — | - | — | — | - |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=512] | 128 | 1 | 3.27 | 2.53 | — | — | - | — | — | - |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=128] | 1 | 1 | 0.07 | 0.08 | — | — | - | — | — | - |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=128] | 8 | 1 | 0.46 | 0.62 | — | — | - | — | — | - |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=128] | 16 | 1 | 0.91 | 1.12 | — | — | - | — | — | - |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=128] | 32 | 1 | 1.49 | 1.55 | — | — | - | — | — | - |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=128] | 64 | 1 | 2.20 | 1.85 | — | — | - | — | — | - |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=128] | 128 | 1 | 2.76 | 2.11 | — | — | - | — | — | - |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=256] | 1 | 1 | 0.07 | 0.08 | — | — | - | — | — | - |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=256] | 8 | 1 | 0.45 | 0.63 | — | — | - | — | — | - |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=256] | 16 | 1 | 0.84 | 1.02 | — | — | - | — | — | - |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=256] | 32 | 1 | 1.32 | 1.27 | — | — | - | — | — | - |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=256] | 64 | 1 | 1.86 | 1.49 | — | — | - | — | — | - |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=256] | 128 | 1 | 2.22 | 1.64 | — | — | - | — | — | - |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=512] | 1 | 1 | 0.07 | 0.08 | — | — | - | — | — | - |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=512] | 8 | 1 | 0.43 | 0.58 | — | — | - | — | — | - |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=512] | 16 | 1 | 0.73 | 0.80 | — | — | - | — | — | - |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=512] | 32 | 1 | 1.05 | 0.94 | — | — | - | — | — | - |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=512] | 64 | 1 | 1.41 | 1.07 | — | — | - | — | — | - |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=512] | 128 | 1 | 1.61 | 1.14 | — | — | - | — | — | - |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=128] | 1 | 1 | 0.36 | 0.43 | — | — | - | — | — | - |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=128] | 8 | 1 | 2.79 | 3.26 | — | — | - | — | — | - |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=128] | 16 | 1 | 5.39 | 6.42 | — | — | - | — | — | - |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=128] | 32 | 1 | 9.75 | 10.05 | — | — | - | — | — | - |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=128] | 64 | 1 | 14.91 | 12.67 | — | — | - | — | — | - |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=128] | 128 | 1 | 17.82 | 14.27 | — | — | - | — | — | - |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=256] | 1 | 1 | 0.36 | 0.43 | — | — | - | — | — | - |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=256] | 8 | 1 | 2.66 | 3.21 | — | — | - | — | — | - |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=256] | 16 | 1 | 4.98 | 5.77 | — | — | - | — | — | - |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=256] | 32 | 1 | 7.98 | 7.21 | 7.22 | 7.22 ± - | - | 1.106 | 10.6 | 통과 |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=256] | 64 | 1 | 10.69 | 8.53 | — | — | - | — | — | - |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=256] | 128 | 1 | 11.67 | 9.21 | — | — | - | — | — | - |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=512] | 1 | 1 | 0.36 | 0.43 | — | — | - | — | — | - |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=512] | 8 | 1 | 2.34 | 3.02 | — | — | - | — | — | - |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=512] | 16 | 1 | 4.07 | 3.94 | — | — | - | — | — | - |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=512] | 32 | 1 | 5.59 | 4.60 | — | — | - | — | — | - |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=512] | 64 | 1 | 6.53 | 5.15 | — | — | - | — | — | - |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=512] | 128 | 1 | 6.52 | 5.38 | — | — | - | — | — | - |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=128] | 1 | 1 | 0.18 | 0.22 | — | — | - | — | — | - |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=128] | 8 | 1 | 1.38 | 1.68 | — | — | - | — | — | - |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=128] | 16 | 1 | 2.71 | 3.18 | — | — | - | — | — | - |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=128] | 32 | 1 | 4.81 | 4.47 | — | — | - | — | — | - |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=128] | 64 | 1 | 7.15 | 5.51 | — | — | - | — | — | - |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=128] | 128 | 1 | 8.26 | 5.97 | — | — | - | — | — | - |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=256] | 1 | 1 | 0.18 | 0.21 | — | — | - | — | — | - |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=256] | 8 | 1 | 1.34 | 1.64 | — | — | - | — | — | - |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=256] | 16 | 1 | 2.58 | 2.76 | — | — | - | — | — | - |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=256] | 32 | 1 | 4.15 | 3.39 | — | — | - | — | — | - |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=256] | 64 | 1 | 5.51 | 4.00 | — | — | - | — | — | - |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=256] | 128 | 1 | 5.93 | 4.23 | — | — | - | — | — | - |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=512] | 1 | 1 | 0.18 | 0.21 | — | — | - | — | — | - |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=512] | 8 | 1 | 1.20 | 1.52 | — | — | - | — | — | - |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=512] | 16 | 1 | 2.19 | 1.95 | — | — | - | — | — | - |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=512] | 32 | 1 | 3.09 | 2.29 | — | — | - | — | — | - |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=512] | 64 | 1 | 3.69 | 2.53 | — | — | - | — | — | - |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=512] | 128 | 1 | 3.72 | 2.61 | — | — | - | — | — | - |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=128] | 1 | 1 | 0.09 | 0.11 | — | — | - | — | — | - |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=128] | 8 | 1 | 0.68 | 0.83 | — | — | - | — | — | - |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=128] | 16 | 1 | 1.33 | 1.37 | — | — | - | — | — | - |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=128] | 32 | 1 | 2.21 | 1.76 | — | — | - | — | — | - |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=128] | 64 | 1 | 3.03 | 2.10 | — | — | - | — | — | - |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=128] | 128 | 1 | 3.29 | 2.22 | — | — | - | — | — | - |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=256] | 1 | 1 | 0.09 | 0.11 | — | — | - | — | — | - |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=256] | 8 | 1 | 0.65 | 0.80 | — | — | - | — | — | - |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=256] | 16 | 1 | 1.26 | 1.18 | — | — | - | — | — | - |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=256] | 32 | 1 | 1.94 | 1.43 | — | — | - | — | — | - |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=256] | 64 | 1 | 2.49 | 1.62 | — | — | - | — | — | - |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=256] | 128 | 1 | 2.61 | 1.66 | — | — | - | — | — | - |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=512] | 1 | 1 | 0.09 | 0.11 | — | — | - | — | — | - |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=512] | 8 | 1 | 0.59 | 0.71 | — | — | - | — | — | - |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=512] | 16 | 1 | 1.08 | 0.89 | — | — | - | — | — | - |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=512] | 32 | 1 | 1.51 | 1.04 | — | — | - | — | — | - |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=512] | 64 | 1 | 1.81 | 1.12 | — | — | - | — | — | - |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=512] | 128 | 1 | 1.83 | 1.16 | — | — | - | — | — | - |
| facebook/opt-125m [max_new_tokens=128, seq_len=128] | 1 | 1 | 1.15 | 1.09 | — | — | - | — | — | - |
| facebook/opt-125m [max_new_tokens=128, seq_len=128] | 8 | 1 | 9.01 | 8.44 | — | — | - | — | — | - |
| facebook/opt-125m [max_new_tokens=128, seq_len=128] | 16 | 1 | 17.50 | 16.55 | — | — | - | — | — | - |
| facebook/opt-125m [max_new_tokens=128, seq_len=128] | 32 | 1 | 30.15 | 28.52 | — | — | - | — | — | - |
| facebook/opt-125m [max_new_tokens=128, seq_len=128] | 64 | 1 | 45.52 | 42.44 | — | — | - | — | — | - |
| facebook/opt-125m [max_new_tokens=128, seq_len=128] | 128 | 1 | 47.37 | 54.97 | — | — | - | — | — | - |
| facebook/opt-125m [max_new_tokens=128, seq_len=256] | 1 | 1 | 1.14 | 1.07 | — | — | - | — | — | - |
| facebook/opt-125m [max_new_tokens=128, seq_len=256] | 8 | 1 | 8.96 | 8.36 | — | — | - | — | — | - |
| facebook/opt-125m [max_new_tokens=128, seq_len=256] | 16 | 1 | 16.44 | 14.90 | — | — | - | — | — | - |
| facebook/opt-125m [max_new_tokens=128, seq_len=256] | 32 | 1 | 22.39 | 22.41 | 22.49 | 22.49 ± - | - | 0.996 | 0.4 | 통과 (연장 1) |
| facebook/opt-125m [max_new_tokens=128, seq_len=256] | 64 | 1 | 28.34 | 30.88 | — | — | - | — | — | - |
| facebook/opt-125m [max_new_tokens=128, seq_len=256] | 128 | 1 | 29.81 | 36.41 | — | — | - | — | — | - |
| facebook/opt-125m [max_new_tokens=128, seq_len=512] | 1 | 1 | 1.14 | 1.09 | — | — | - | — | — | - |
| facebook/opt-125m [max_new_tokens=128, seq_len=512] | 8 | 1 | 8.18 | 7.62 | — | — | - | — | — | - |
| facebook/opt-125m [max_new_tokens=128, seq_len=512] | 16 | 1 | 13.27 | 11.68 | — | — | - | — | — | - |
| facebook/opt-125m [max_new_tokens=128, seq_len=512] | 32 | 1 | 14.35 | 16.05 | — | — | - | — | — | - |
| facebook/opt-125m [max_new_tokens=128, seq_len=512] | 64 | 1 | 15.97 | 19.21 | — | — | - | — | — | - |
| facebook/opt-125m [max_new_tokens=128, seq_len=512] | 128 | 1 | 16.75 | 20.45 | — | — | - | — | — | - |
| facebook/opt-125m [max_new_tokens=256, seq_len=128] | 1 | 1 | 0.57 | 0.55 | — | — | - | — | — | - |
| facebook/opt-125m [max_new_tokens=256, seq_len=128] | 8 | 1 | 4.51 | 4.24 | — | — | - | — | — | - |
| facebook/opt-125m [max_new_tokens=256, seq_len=128] | 16 | 1 | 8.59 | 7.97 | — | — | - | — | — | - |
| facebook/opt-125m [max_new_tokens=256, seq_len=128] | 32 | 1 | 13.20 | 12.93 | — | — | - | — | — | - |
| facebook/opt-125m [max_new_tokens=256, seq_len=128] | 64 | 1 | 18.20 | 18.74 | — | — | - | — | — | - |
| facebook/opt-125m [max_new_tokens=256, seq_len=128] | 128 | 1 | 19.16 | 23.26 | — | — | - | — | — | - |
| facebook/opt-125m [max_new_tokens=256, seq_len=256] | 1 | 1 | 0.57 | 0.55 | — | — | - | — | — | - |
| facebook/opt-125m [max_new_tokens=256, seq_len=256] | 8 | 1 | 4.49 | 4.19 | — | — | - | — | — | - |
| facebook/opt-125m [max_new_tokens=256, seq_len=256] | 16 | 1 | 8.16 | 7.22 | — | — | - | — | — | - |
| facebook/opt-125m [max_new_tokens=256, seq_len=256] | 32 | 1 | 10.28 | 10.84 | — | — | - | — | — | - |
| facebook/opt-125m [max_new_tokens=256, seq_len=256] | 64 | 1 | 12.49 | 14.58 | — | — | - | — | — | - |
| facebook/opt-125m [max_new_tokens=256, seq_len=256] | 128 | 1 | 13.24 | 16.54 | — | — | - | — | — | - |
| facebook/opt-125m [max_new_tokens=256, seq_len=512] | 1 | 1 | 0.57 | 0.53 | — | — | - | — | — | - |
| facebook/opt-125m [max_new_tokens=256, seq_len=512] | 8 | 1 | 4.00 | 3.70 | — | — | - | — | — | - |
| facebook/opt-125m [max_new_tokens=256, seq_len=512] | 16 | 1 | 6.34 | 5.75 | — | — | - | — | — | - |
| facebook/opt-125m [max_new_tokens=256, seq_len=512] | 32 | 1 | 6.91 | 7.99 | — | — | - | — | — | - |
| facebook/opt-125m [max_new_tokens=256, seq_len=512] | 64 | 1 | 7.74 | 9.62 | — | — | - | — | — | - |
| facebook/opt-125m [max_new_tokens=256, seq_len=512] | 128 | 1 | 8.16 | 10.18 | — | — | - | — | — | - |
| facebook/opt-125m [max_new_tokens=512, seq_len=128] | 1 | 1 | 0.29 | 0.27 | — | — | - | — | — | - |
| facebook/opt-125m [max_new_tokens=512, seq_len=128] | 8 | 1 | 2.23 | 2.04 | — | — | - | — | — | - |
| facebook/opt-125m [max_new_tokens=512, seq_len=128] | 16 | 1 | 4.04 | 3.58 | — | — | - | — | — | - |
| facebook/opt-125m [max_new_tokens=512, seq_len=128] | 32 | 1 | 5.22 | 5.49 | — | — | - | — | — | - |
| facebook/opt-125m [max_new_tokens=512, seq_len=128] | 64 | 1 | 6.42 | 7.42 | — | — | - | — | — | - |
| facebook/opt-125m [max_new_tokens=512, seq_len=128] | 128 | 1 | 6.81 | 8.60 | — | — | - | — | — | - |
| facebook/opt-125m [max_new_tokens=512, seq_len=256] | 1 | 1 | 0.29 | 0.27 | — | — | - | — | — | - |
| facebook/opt-125m [max_new_tokens=512, seq_len=256] | 8 | 1 | 2.14 | 2.01 | — | — | - | — | — | - |
| facebook/opt-125m [max_new_tokens=512, seq_len=256] | 16 | 1 | 3.65 | 3.30 | — | — | - | — | — | - |
| facebook/opt-125m [max_new_tokens=512, seq_len=256] | 32 | 1 | 4.24 | 4.77 | — | — | - | — | — | - |
| facebook/opt-125m [max_new_tokens=512, seq_len=256] | 64 | 1 | 4.94 | 6.03 | — | — | - | — | — | - |
| facebook/opt-125m [max_new_tokens=512, seq_len=256] | 128 | 1 | 5.24 | 6.61 | — | — | - | — | — | - |
| facebook/opt-125m [max_new_tokens=512, seq_len=512] | 1 | 1 | 0.28 | 0.27 | — | — | - | — | — | - |
| facebook/opt-125m [max_new_tokens=512, seq_len=512] | 8 | 1 | 1.85 | 1.80 | — | — | - | — | — | - |
| facebook/opt-125m [max_new_tokens=512, seq_len=512] | 16 | 1 | 2.77 | 2.71 | — | — | - | — | — | - |
| facebook/opt-125m [max_new_tokens=512, seq_len=512] | 32 | 1 | 3.03 | 3.67 | — | — | - | — | — | - |
| facebook/opt-125m [max_new_tokens=512, seq_len=512] | 64 | 1 | 3.40 | 4.27 | — | — | - | — | — | - |
| facebook/opt-125m [max_new_tokens=512, seq_len=512] | 128 | 1 | 3.59 | 4.49 | — | — | - | — | — | - |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=128] | 1 | 1 | 0.27 | 0.25 | — | — | - | — | — | - |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=128] | 8 | 1 | 1.68 | 1.89 | — | — | - | — | — | - |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=128] | 16 | 1 | 3.43 | 3.64 | — | — | - | — | — | - |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=128] | 32 | 1 | 4.90 | 4.57 | — | — | - | — | — | - |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=128] | 64 | 1 | 6.32 | 5.06 | — | — | - | — | — | - |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=256] | 1 | 1 | 0.13 | 0.13 | — | — | - | — | — | - |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=256] | 8 | 1 | 0.78 | 0.95 | — | — | - | — | — | - |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=256] | 16 | 1 | 1.50 | 1.62 | — | — | - | — | — | - |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=256] | 32 | 1 | 1.97 | 1.93 | — | — | - | — | — | - |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=256] | 64 | 1 | 2.40 | 2.11 | — | — | - | — | — | - |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=512] | 1 | 1 | 0.07 | 0.06 | — | — | - | — | — | - |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=512] | 8 | 1 | 0.33 | 0.44 | — | — | - | — | — | - |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=512] | 16 | 1 | 0.55 | 0.63 | — | — | - | — | — | - |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=512] | 32 | 1 | 0.69 | 0.72 | — | — | - | — | — | - |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=128] | 1 | 1 | 0.27 | 0.25 | — | — | - | — | — | - |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=128] | 8 | 1 | 1.57 | 1.85 | — | — | - | — | — | - |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=128] | 16 | 1 | 3.06 | 2.57 | — | — | - | — | — | - |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=128] | 32 | 1 | 4.05 | 2.84 | 2.83 | 2.83 ± - | - | 1.429 | 42.9 | 통과 |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=128] | 64 | 1 | 4.99 | 3.11 | — | — | - | — | — | - |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=256] | 1 | 1 | 0.13 | 0.12 | — | — | - | — | — | - |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=256] | 8 | 1 | 0.74 | 0.91 | — | — | - | — | — | - |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=256] | 16 | 1 | 1.38 | 1.19 | — | — | - | — | — | - |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=256] | 32 | 1 | 1.73 | 1.30 | — | — | - | — | — | - |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=512] | 1 | 1 | 0.07 | 0.06 | — | — | - | — | — | - |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=512] | 8 | 1 | 0.31 | 0.41 | — | — | - | — | — | - |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=512] | 16 | 1 | 0.52 | 0.49 | — | — | - | — | — | - |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=512] | 32 | 1 | 0.64 | 0.53 | — | — | - | — | — | - |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=128] | 1 | 1 | 0.27 | 0.25 | — | — | - | — | — | - |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=128] | 8 | 1 | 1.35 | 1.35 | — | — | - | — | — | - |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=128] | 16 | 1 | 2.35 | 1.54 | — | — | - | — | — | - |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=128] | 32 | 1 | 2.95 | 1.68 | — | — | - | — | — | - |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=256] | 1 | 1 | 0.13 | 0.12 | — | — | - | — | — | - |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=256] | 8 | 1 | 0.66 | 0.68 | — | — | - | — | — | - |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=256] | 16 | 1 | 1.13 | 0.76 | — | — | - | — | — | - |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=256] | 32 | 1 | 1.38 | 0.82 | — | — | - | — | — | - |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=512] | 1 | 1 | 0.07 | 0.06 | — | — | - | — | — | - |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=512] | 8 | 1 | 0.29 | 0.31 | — | — | - | — | — | - |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=512] | 16 | 1 | 0.46 | 0.34 | — | — | - | — | — | - |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=128] | 1 | 1 | 0.60 | 0.49 | — | — | - | — | — | - |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=128] | 8 | 1 | 4.34 | 3.78 | — | — | - | — | — | - |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=128] | 16 | 1 | 8.62 | 7.44 | — | — | - | — | — | - |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=128] | 32 | 1 | 17.15 | 14.95 | — | — | - | — | — | - |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=128] | 64 | 1 | 32.42 | 29.39 | — | — | - | — | — | - |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=128] | 128 | 1 | 50.91 | 53.47 | — | — | - | — | — | - |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=256] | 1 | 1 | 0.30 | 0.24 | — | — | - | — | — | - |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=256] | 8 | 1 | 2.17 | 1.82 | — | — | - | — | — | - |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=256] | 16 | 1 | 4.29 | 3.62 | — | — | - | — | — | - |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=256] | 32 | 1 | 8.39 | 7.25 | — | — | - | — | — | - |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=256] | 64 | 1 | 15.03 | 14.30 | — | — | - | — | — | - |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=256] | 128 | 1 | 21.61 | 22.67 | — | — | - | — | — | - |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=512] | 1 | 1 | 0.15 | 0.12 | — | — | - | — | — | - |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=512] | 8 | 1 | 1.09 | 0.92 | — | — | - | — | — | - |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=512] | 16 | 1 | 2.11 | 1.84 | — | — | - | — | — | - |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=512] | 32 | 1 | 3.86 | 3.65 | — | — | - | — | — | - |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=512] | 64 | 1 | 5.97 | 6.63 | — | — | - | — | — | - |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=512] | 128 | 1 | 7.56 | 8.28 | — | — | - | — | — | - |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=128] | 1 | 1 | 0.60 | 0.48 | — | — | - | — | — | - |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=128] | 8 | 1 | 4.36 | 3.64 | — | — | - | — | — | - |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=128] | 16 | 1 | 8.58 | 7.24 | — | — | - | — | — | - |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=128] | 32 | 1 | 16.15 | 13.98 | 14.07 | 14.07 ± - | - | 1.148 | 14.8 | 통과 |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=128] | 64 | 1 | 29.56 | 26.70 | — | — | - | — | — | - |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=128] | 128 | 1 | 43.57 | 32.44 | — | — | - | — | — | - |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=256] | 1 | 1 | 0.30 | 0.24 | — | — | - | — | — | - |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=256] | 8 | 1 | 2.18 | 1.82 | — | — | - | — | — | - |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=256] | 16 | 1 | 4.29 | 3.65 | — | — | - | — | — | - |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=256] | 32 | 1 | 7.96 | 7.16 | — | — | - | — | — | - |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=256] | 64 | 1 | 14.34 | 13.60 | — | — | - | — | — | - |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=256] | 128 | 1 | 19.15 | 14.86 | — | — | - | — | — | - |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=512] | 1 | 1 | 0.15 | 0.12 | — | — | - | — | — | - |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=512] | 8 | 1 | 1.09 | 0.91 | — | — | - | — | — | - |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=512] | 16 | 1 | 2.11 | 1.81 | — | — | - | — | — | - |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=512] | 32 | 1 | 3.72 | 3.61 | — | — | - | — | — | - |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=512] | 64 | 1 | 5.76 | 5.79 | — | — | - | — | — | - |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=512] | 128 | 1 | 6.97 | 6.03 | — | — | - | — | — | - |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=128] | 1 | 1 | 0.60 | 0.48 | — | — | - | — | — | - |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=128] | 8 | 1 | 4.26 | 3.63 | — | — | - | — | — | - |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=128] | 16 | 1 | 8.20 | 6.96 | — | — | - | — | — | - |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=128] | 32 | 1 | 14.36 | 12.91 | — | — | - | — | — | - |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=128] | 64 | 1 | 24.90 | 17.17 | — | — | - | — | — | - |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=128] | 128 | 1 | 28.91 | 17.73 | — | — | - | — | — | - |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=256] | 1 | 1 | 0.30 | 0.24 | — | — | - | — | — | - |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=256] | 8 | 1 | 2.16 | 1.79 | — | — | - | — | — | - |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=256] | 16 | 1 | 4.20 | 3.53 | — | — | - | — | — | - |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=256] | 32 | 1 | 7.44 | 6.83 | — | — | - | — | — | - |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=256] | 64 | 1 | 12.80 | 8.73 | — | — | - | — | — | - |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=256] | 128 | 1 | 14.31 | 8.89 | — | — | - | — | — | - |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=512] | 1 | 1 | 0.15 | 0.12 | — | — | - | — | — | - |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=512] | 8 | 1 | 1.09 | 0.92 | — | — | - | — | — | - |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=512] | 16 | 1 | 2.09 | 1.83 | — | — | - | — | — | - |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=512] | 32 | 1 | 3.50 | 3.50 | — | — | - | — | — | - |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=512] | 64 | 1 | 5.25 | 3.90 | — | — | - | — | — | - |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=512] | 128 | 1 | 5.77 | 3.98 | — | — | - | — | — | - |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=128] | 1 | 1 | 1.06 | 0.88 | — | — | - | — | — | - |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=128] | 8 | 1 | 8.29 | 6.75 | — | — | - | — | — | - |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=128] | 16 | 1 | 16.61 | 13.53 | — | — | - | — | — | - |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=128] | 32 | 1 | 33.17 | 27.16 | — | — | - | — | — | - |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=128] | 64 | 1 | 65.38 | 53.98 | — | — | - | — | — | - |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=128] | 128 | 1 | 124.29 | 106.22 | — | — | - | — | — | - |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=256] | 1 | 1 | 0.53 | 0.44 | — | — | - | — | — | - |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=256] | 8 | 1 | 4.16 | 3.35 | — | — | - | — | — | - |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=256] | 16 | 1 | 8.33 | 6.74 | — | — | - | — | — | - |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=256] | 32 | 1 | 16.59 | 13.32 | — | — | - | — | — | - |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=256] | 64 | 1 | 30.90 | 26.69 | — | — | - | — | — | - |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=256] | 128 | 1 | 55.76 | 51.99 | — | — | - | — | — | - |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=512] | 1 | 1 | 0.27 | 0.22 | — | — | - | — | — | - |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=512] | 8 | 1 | 2.08 | 1.68 | — | — | - | — | — | - |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=512] | 16 | 1 | 4.17 | 3.33 | — | — | - | — | — | - |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=512] | 32 | 1 | 8.20 | 6.65 | — | — | - | — | — | - |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=512] | 64 | 1 | 12.78 | 13.26 | — | — | - | — | — | - |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=512] | 128 | 1 | 20.06 | 21.68 | — | — | - | — | — | - |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=128] | 1 | 1 | 1.06 | 0.88 | — | — | - | — | — | - |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=128] | 8 | 1 | 8.28 | 6.68 | — | — | - | — | — | - |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=128] | 16 | 1 | 16.60 | 13.44 | — | — | - | — | — | - |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=128] | 32 | 1 | 32.61 | 26.57 | 26.62 | 26.62 ± - | - | 1.225 | 22.5 | 통과 |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=128] | 64 | 1 | 61.81 | 51.38 | — | — | - | — | — | - |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=128] | 128 | 1 | 98.12 | 93.09 | — | — | - | — | — | - |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=256] | 1 | 1 | 0.53 | 0.44 | — | — | - | — | — | - |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=256] | 8 | 1 | 4.15 | 3.30 | — | — | - | — | — | - |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=256] | 16 | 1 | 8.33 | 6.67 | — | — | - | — | — | - |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=256] | 32 | 1 | 16.39 | 13.17 | — | — | - | — | — | - |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=256] | 64 | 1 | 29.68 | 26.16 | — | — | - | — | — | - |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=256] | 128 | 1 | 44.06 | 43.59 | — | — | - | — | — | - |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=512] | 1 | 1 | 0.26 | 0.22 | — | — | - | — | — | - |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=512] | 8 | 1 | 2.08 | 1.72 | — | — | - | — | — | - |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=512] | 16 | 1 | 4.16 | 3.38 | — | — | - | — | — | - |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=512] | 32 | 1 | 8.08 | 6.74 | — | — | - | — | — | - |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=512] | 64 | 1 | 12.42 | 13.00 | — | — | - | — | — | - |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=512] | 128 | 1 | 17.34 | 17.72 | — | — | - | — | — | - |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=128] | 1 | 1 | 1.06 | 0.88 | — | — | - | — | — | - |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=128] | 8 | 1 | 8.22 | 6.72 | — | — | - | — | — | - |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=128] | 16 | 1 | 16.14 | 13.20 | — | — | - | — | — | - |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=128] | 32 | 1 | 30.84 | 25.35 | — | — | - | — | — | - |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=128] | 64 | 1 | 48.94 | 46.21 | — | — | - | — | — | - |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=128] | 128 | 1 | 72.10 | 53.24 | — | — | - | — | — | - |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=256] | 1 | 1 | 0.53 | 0.45 | — | — | - | — | — | - |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=256] | 8 | 1 | 4.14 | 3.37 | — | — | - | — | — | - |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=256] | 16 | 1 | 8.21 | 6.81 | — | — | - | — | — | - |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=256] | 32 | 1 | 15.61 | 13.18 | — | — | - | — | — | - |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=256] | 64 | 1 | 23.93 | 25.12 | — | — | - | — | — | - |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=256] | 128 | 1 | 37.06 | 26.75 | — | — | - | — | — | - |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=512] | 1 | 1 | 0.26 | 0.22 | — | — | - | — | — | - |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=512] | 8 | 1 | 2.07 | 1.66 | — | — | - | — | — | - |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=512] | 16 | 1 | 4.13 | 3.30 | — | — | - | — | — | - |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=512] | 32 | 1 | 7.31 | 6.54 | — | — | - | — | — | - |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=512] | 64 | 1 | 10.65 | 11.42 | — | — | - | — | — | - |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=512] | 128 | 1 | 15.38 | 11.90 | — | — | - | — | — | - |
| google/mobilenet_v2_1.0_224 [resolution=128] | 1 | 1 | — | 149.11 | — | — | - | — | — | - |
| google/mobilenet_v2_1.0_224 [resolution=128] | 8 | 1 | — | 1188.96 | — | — | - | — | — | - |
| google/mobilenet_v2_1.0_224 [resolution=128] | 16 | 1 | — | 2366.44 | — | — | - | — | — | - |
| google/mobilenet_v2_1.0_224 [resolution=128] | 32 | 1 | — | 4704.04 | — | — | - | — | — | - |
| google/mobilenet_v2_1.0_224 [resolution=128] | 64 | 1 | — | 9378.28 | — | — | - | — | — | - |
| google/mobilenet_v2_1.0_224 [resolution=128] | 128 | 1 | — | 7558.19 | — | — | - | — | — | - |
| google/mobilenet_v2_1.0_224 [resolution=224] | 1 | 1 | — | 144.41 | — | — | - | — | — | - |
| google/mobilenet_v2_1.0_224 [resolution=224] | 8 | 1 | — | 1172.12 | — | — | - | — | — | - |
| google/mobilenet_v2_1.0_224 [resolution=224] | 16 | 1 | — | 2327.64 | — | — | - | — | — | - |
| google/mobilenet_v2_1.0_224 [resolution=224] | 32 | 1 | — | 2895.88 | 2914.07 | 2914.07 ± - | - | — | — | 통과 |
| google/mobilenet_v2_1.0_224 [resolution=224] | 64 | 1 | — | 2446.36 | — | — | - | — | — | - |
| google/mobilenet_v2_1.0_224 [resolution=224] | 128 | 1 | — | 2147.49 | — | — | - | — | — | - |
| google/mobilenet_v2_1.0_224 [resolution=256] | 1 | 1 | — | 147.35 | — | — | - | — | — | - |
| google/mobilenet_v2_1.0_224 [resolution=256] | 8 | 1 | — | 1177.12 | — | — | - | — | — | - |
| google/mobilenet_v2_1.0_224 [resolution=256] | 16 | 1 | — | 2404.82 | — | — | - | — | — | - |
| google/mobilenet_v2_1.0_224 [resolution=256] | 32 | 1 | — | 2088.08 | — | — | - | — | — | - |
| google/mobilenet_v2_1.0_224 [resolution=256] | 64 | 1 | — | 1850.42 | — | — | - | — | — | - |
| google/mobilenet_v2_1.0_224 [resolution=256] | 128 | 1 | — | 1588.13 | — | — | - | — | — | - |
| google/mobilenet_v2_1.0_224 [resolution=512] | 1 | 1 | — | 146.99 | — | — | - | — | — | - |
| google/mobilenet_v2_1.0_224 [resolution=512] | 8 | 1 | — | 538.61 | — | — | - | — | — | - |
| google/mobilenet_v2_1.0_224 [resolution=512] | 16 | 1 | — | 475.94 | — | — | - | — | — | - |
| google/mobilenet_v2_1.0_224 [resolution=512] | 32 | 1 | — | 407.52 | — | — | - | — | — | - |
| google/mobilenet_v2_1.0_224 [resolution=512] | 64 | 1 | — | 376.74 | — | — | - | — | — | - |
| google/mobilenet_v2_1.0_224 [resolution=512] | 128 | 1 | — | 369.69 | — | — | - | — | — | - |
| google/vit-large-patch16-224 | 1 | 1 | 94.50 | 107.00 | — | — | - | — | — | - |
| google/vit-large-patch16-224 | 8 | 1 | 312.34 | 284.94 | — | — | - | — | — | - |
| google/vit-large-patch16-224 | 16 | 1 | 307.85 | 282.84 | — | — | - | — | — | - |
| google/vit-large-patch16-224 | 32 | 1 | 311.53 | 273.97 | 271.74 | 271.74 ± - | - | 1.146 | 14.6 | 통과 |
| google/vit-large-patch16-224 | 64 | 1 | 294.06 | 267.69 | — | — | - | — | — | - |
| google/vit-large-patch16-224 | 128 | 1 | 283.41 | 263.02 | — | — | - | — | — | - |
| microsoft/resnet-18 [resolution=128] | 1 | 1 | 563.75 | 401.45 | — | — | - | — | — | - |
| microsoft/resnet-18 [resolution=128] | 8 | 1 | 4510.34 | 3186.01 | — | — | - | — | — | - |
| microsoft/resnet-18 [resolution=128] | 16 | 1 | 9024.20 | 6384.45 | — | — | - | — | — | - |
| microsoft/resnet-18 [resolution=128] | 32 | 1 | 15047.16 | 13057.08 | — | — | - | — | — | - |
| microsoft/resnet-18 [resolution=128] | 64 | 1 | 15891.45 | 13372.02 | — | — | - | — | — | - |
| microsoft/resnet-18 [resolution=128] | 128 | 1 | 13843.56 | 13442.98 | — | — | - | — | — | - |
| microsoft/resnet-18 [resolution=224] | 1 | 1 | 563.30 | 398.58 | — | — | - | — | — | - |
| microsoft/resnet-18 [resolution=224] | 8 | 1 | 4372.59 | 3221.27 | — | — | - | — | — | - |
| microsoft/resnet-18 [resolution=224] | 16 | 1 | 5233.90 | 4836.67 | — | — | - | — | — | - |
| microsoft/resnet-18 [resolution=224] | 32 | 1 | 5187.47 | 4493.94 | 4578.58 | 4578.58 ± - | - | 1.133 | 13.3 | 통과 |
| microsoft/resnet-18 [resolution=224] | 64 | 1 | 4603.30 | 4443.14 | — | — | - | — | — | - |
| microsoft/resnet-18 [resolution=224] | 128 | 1 | 4073.08 | 3865.27 | — | — | - | — | — | - |
| microsoft/resnet-18 [resolution=256] | 1 | 1 | 563.53 | 405.21 | — | — | - | — | — | - |
| microsoft/resnet-18 [resolution=256] | 8 | 1 | 3794.32 | 3237.36 | — | — | - | — | — | - |
| microsoft/resnet-18 [resolution=256] | 16 | 1 | 4035.75 | 3525.96 | — | — | - | — | — | - |
| microsoft/resnet-18 [resolution=256] | 32 | 1 | 3668.06 | 3433.07 | — | — | - | — | — | - |
| microsoft/resnet-18 [resolution=256] | 64 | 1 | 3304.84 | 3047.64 | — | — | - | — | — | - |
| microsoft/resnet-18 [resolution=256] | 128 | 1 | 3015.47 | 2889.01 | — | — | - | — | — | - |
| microsoft/resnet-18 [resolution=512] | 1 | 1 | 563.62 | 403.51 | — | — | - | — | — | - |
| microsoft/resnet-18 [resolution=512] | 8 | 1 | 924.48 | 887.55 | — | — | - | — | — | - |
| microsoft/resnet-18 [resolution=512] | 16 | 1 | 832.60 | 800.67 | — | — | - | — | — | - |
| microsoft/resnet-18 [resolution=512] | 32 | 1 | 761.03 | 723.12 | — | — | - | — | — | - |
| microsoft/resnet-18 [resolution=512] | 64 | 1 | 723.18 | 700.72 | — | — | - | — | — | - |
| microsoft/resnet-18 [resolution=512] | 128 | 1 | 694.99 | 688.27 | — | — | - | — | — | - |
| microsoft/resnet-50 [resolution=128] | 1 | 1 | 221.62 | 167.73 | — | — | - | — | — | - |
| microsoft/resnet-50 [resolution=128] | 8 | 1 | 1772.58 | 1379.72 | — | — | - | — | — | - |
| microsoft/resnet-50 [resolution=128] | 16 | 1 | 3546.10 | 2764.39 | — | — | - | — | — | - |
| microsoft/resnet-50 [resolution=128] | 32 | 1 | 6104.02 | 4729.99 | — | — | - | — | — | - |
| microsoft/resnet-50 [resolution=128] | 64 | 1 | 5497.14 | 4527.14 | — | — | - | — | — | - |
| microsoft/resnet-50 [resolution=128] | 128 | 1 | 4555.00 | 4019.07 | — | — | - | — | — | - |
| microsoft/resnet-50 [resolution=224] | 1 | 1 | 221.42 | 169.91 | — | — | - | — | — | - |
| microsoft/resnet-50 [resolution=224] | 8 | 1 | 1772.58 | 1398.88 | — | — | - | — | — | - |
| microsoft/resnet-50 [resolution=224] | 16 | 1 | 1986.49 | 1697.59 | — | — | - | — | — | - |
| microsoft/resnet-50 [resolution=224] | 32 | 1 | 1655.27 | 1448.20 | 1450.67 | 1450.67 ± - | - | 1.141 | 14.1 | 통과 |
| microsoft/resnet-50 [resolution=224] | 64 | 1 | 1425.22 | 1336.98 | — | — | - | — | — | - |
| microsoft/resnet-50 [resolution=224] | 128 | 1 | 1291.96 | 1213.65 | — | — | - | — | — | - |
| microsoft/resnet-50 [resolution=256] | 1 | 1 | 221.47 | 173.75 | — | — | - | — | — | - |
| microsoft/resnet-50 [resolution=256] | 8 | 1 | 1568.96 | 1341.68 | — | — | - | — | — | - |
| microsoft/resnet-50 [resolution=256] | 16 | 1 | 1422.72 | 1235.19 | — | — | - | — | — | - |
| microsoft/resnet-50 [resolution=256] | 32 | 1 | 1164.65 | 1069.21 | — | — | - | — | — | - |
| microsoft/resnet-50 [resolution=256] | 64 | 1 | 1031.58 | 978.63 | — | — | - | — | — | - |
| microsoft/resnet-50 [resolution=256] | 128 | 1 | 969.55 | 922.31 | — | — | - | — | — | - |
| microsoft/resnet-50 [resolution=512] | 1 | 1 | 221.47 | 181.21 | — | — | - | — | — | - |
| microsoft/resnet-50 [resolution=512] | 8 | 1 | 296.42 | 274.06 | — | — | - | — | — | - |
| microsoft/resnet-50 [resolution=512] | 16 | 1 | 260.87 | 247.98 | — | — | - | — | — | - |
| microsoft/resnet-50 [resolution=512] | 32 | 1 | 243.76 | 233.16 | — | — | - | — | — | - |
| microsoft/resnet-50 [resolution=512] | 64 | 1 | 235.37 | 228.70 | — | — | - | — | — | - |
| microsoft/resnet-50 [resolution=512] | 128 | 1 | 231.67 | 228.42 | — | — | - | — | — | - |
| openai-community/gpt2 [max_new_tokens=128, seq_len=128] | 1 | 1 | 1.31 | 1.29 | — | — | - | — | — | - |
| openai-community/gpt2 [max_new_tokens=128, seq_len=128] | 8 | 1 | 10.31 | 9.83 | — | — | - | — | — | - |
| openai-community/gpt2 [max_new_tokens=128, seq_len=128] | 16 | 1 | 20.49 | 19.47 | — | — | - | — | — | - |
| openai-community/gpt2 [max_new_tokens=128, seq_len=128] | 32 | 1 | 34.79 | 37.90 | — | — | - | — | — | - |
| openai-community/gpt2 [max_new_tokens=128, seq_len=128] | 64 | 1 | 53.53 | 48.79 | — | — | - | — | — | - |
| openai-community/gpt2 [max_new_tokens=128, seq_len=128] | 128 | 1 | 54.64 | 50.22 | — | — | - | — | — | - |
| openai-community/gpt2 [max_new_tokens=128, seq_len=256] | 1 | 1 | 1.31 | 1.27 | — | — | - | — | — | - |
| openai-community/gpt2 [max_new_tokens=128, seq_len=256] | 8 | 1 | 10.24 | 9.59 | — | — | - | — | — | - |
| openai-community/gpt2 [max_new_tokens=128, seq_len=256] | 16 | 1 | 19.74 | 18.88 | — | — | - | — | — | - |
| openai-community/gpt2 [max_new_tokens=128, seq_len=256] | 32 | 1 | 25.84 | 29.28 | 29.25 | 29.25 ± - | - | 0.884 | 11.6 | 통과 |
| openai-community/gpt2 [max_new_tokens=128, seq_len=256] | 64 | 1 | 31.60 | 30.56 | — | — | - | — | — | - |
| openai-community/gpt2 [max_new_tokens=128, seq_len=256] | 128 | 1 | 32.26 | 31.54 | — | — | - | — | — | - |
| openai-community/gpt2 [max_new_tokens=128, seq_len=512] | 1 | 1 | 152.53 | 1.28 | — | — | - | — | — | - |
| openai-community/gpt2 [max_new_tokens=128, seq_len=512] | 8 | 1 | 212.07 | 9.61 | — | — | - | — | — | - |
| openai-community/gpt2 [max_new_tokens=128, seq_len=512] | 16 | 1 | 192.89 | 15.92 | — | — | - | — | — | - |
| openai-community/gpt2 [max_new_tokens=128, seq_len=512] | 32 | 1 | 184.76 | 16.91 | — | — | - | — | — | - |
| openai-community/gpt2 [max_new_tokens=128, seq_len=512] | 64 | 1 | 176.63 | 17.67 | — | — | - | — | — | - |
| openai-community/gpt2 [max_new_tokens=128, seq_len=512] | 128 | 1 | 166.83 | 18.19 | — | — | - | — | — | - |
| openai-community/gpt2 [max_new_tokens=256, seq_len=128] | 1 | 1 | 0.66 | 0.64 | — | — | - | — | — | - |
| openai-community/gpt2 [max_new_tokens=256, seq_len=128] | 8 | 1 | 5.15 | 4.98 | — | — | - | — | — | - |
| openai-community/gpt2 [max_new_tokens=256, seq_len=128] | 16 | 1 | 10.25 | 9.87 | — | — | - | — | — | - |
| openai-community/gpt2 [max_new_tokens=256, seq_len=128] | 32 | 1 | 15.44 | 17.46 | — | — | - | — | — | - |
| openai-community/gpt2 [max_new_tokens=256, seq_len=128] | 64 | 1 | 21.07 | 20.28 | — | — | - | — | — | - |
| openai-community/gpt2 [max_new_tokens=256, seq_len=128] | 128 | 1 | 21.57 | 21.20 | — | — | - | — | — | - |
| openai-community/gpt2 [max_new_tokens=256, seq_len=256] | 1 | 1 | 0.65 | 0.64 | — | — | - | — | — | - |
| openai-community/gpt2 [max_new_tokens=256, seq_len=256] | 8 | 1 | 5.13 | 4.94 | — | — | - | — | — | - |
| openai-community/gpt2 [max_new_tokens=256, seq_len=256] | 16 | 1 | 10.02 | 9.77 | — | — | - | — | — | - |
| openai-community/gpt2 [max_new_tokens=256, seq_len=256] | 32 | 1 | 12.10 | 13.32 | — | — | - | — | — | - |
| openai-community/gpt2 [max_new_tokens=256, seq_len=256] | 64 | 1 | 13.99 | 13.68 | — | — | - | — | — | - |
| openai-community/gpt2 [max_new_tokens=256, seq_len=256] | 128 | 1 | 14.29 | 14.21 | — | — | - | — | — | - |
| openai-community/gpt2 [max_new_tokens=256, seq_len=512] | 1 | 1 | 152.53 | 0.65 | — | — | - | — | — | - |
| openai-community/gpt2 [max_new_tokens=256, seq_len=512] | 8 | 1 | 212.07 | 4.92 | — | — | - | — | — | - |
| openai-community/gpt2 [max_new_tokens=256, seq_len=512] | 16 | 1 | 192.89 | 7.78 | — | — | - | — | — | - |
| openai-community/gpt2 [max_new_tokens=256, seq_len=512] | 32 | 1 | 184.76 | 8.33 | — | — | - | — | — | - |
| openai-community/gpt2 [max_new_tokens=256, seq_len=512] | 64 | 1 | 176.63 | 8.72 | — | — | - | — | — | - |
| openai-community/gpt2 [max_new_tokens=256, seq_len=512] | 128 | 1 | 166.83 | 8.78 | — | — | - | — | — | - |
| openai-community/gpt2 [max_new_tokens=512, seq_len=128] | 1 | 1 | 182.63 | 0.32 | — | — | - | — | — | - |
| openai-community/gpt2 [max_new_tokens=512, seq_len=128] | 8 | 1 | 1010.59 | 2.47 | — | — | - | — | — | - |
| openai-community/gpt2 [max_new_tokens=512, seq_len=128] | 16 | 1 | 1132.19 | 4.81 | — | — | - | — | — | - |
| openai-community/gpt2 [max_new_tokens=512, seq_len=128] | 32 | 1 | 919.70 | 6.61 | — | — | - | — | — | - |
| openai-community/gpt2 [max_new_tokens=512, seq_len=128] | 64 | 1 | 809.73 | 7.12 | — | — | - | — | — | - |
| openai-community/gpt2 [max_new_tokens=512, seq_len=128] | 128 | 1 | 777.84 | 7.40 | — | — | - | — | — | - |
| openai-community/gpt2 [max_new_tokens=512, seq_len=256] | 1 | 1 | 172.92 | 0.33 | — | — | - | — | — | - |
| openai-community/gpt2 [max_new_tokens=512, seq_len=256] | 8 | 1 | 547.25 | 2.53 | — | — | - | — | — | - |
| openai-community/gpt2 [max_new_tokens=512, seq_len=256] | 16 | 1 | 439.94 | 4.48 | — | — | - | — | — | - |
| openai-community/gpt2 [max_new_tokens=512, seq_len=256] | 32 | 1 | 398.16 | 5.22 | — | — | - | — | — | - |
| openai-community/gpt2 [max_new_tokens=512, seq_len=256] | 64 | 1 | 383.81 | 5.45 | — | — | - | — | — | - |
| openai-community/gpt2 [max_new_tokens=512, seq_len=256] | 128 | 1 | 369.34 | 5.62 | — | — | - | — | — | - |
| openai-community/gpt2 [max_new_tokens=512, seq_len=512] | 1 | 1 | 152.53 | 0.32 | — | — | - | — | — | - |
| openai-community/gpt2 [max_new_tokens=512, seq_len=512] | 8 | 1 | 212.07 | 2.47 | — | — | - | — | — | - |
| openai-community/gpt2 [max_new_tokens=512, seq_len=512] | 16 | 1 | 192.89 | 3.40 | — | — | - | — | — | - |
| openai-community/gpt2 [max_new_tokens=512, seq_len=512] | 32 | 1 | 184.76 | 3.57 | — | — | - | — | — | - |
| openai-community/gpt2 [max_new_tokens=512, seq_len=512] | 64 | 1 | 176.63 | 3.73 | — | — | - | — | — | - |
| openai-community/gpt2 [max_new_tokens=512, seq_len=512] | 128 | 1 | 166.83 | 3.83 | — | — | - | — | — | - |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=128] | 1 | 1 | 0.93 | 0.70 | — | — | - | — | — | - |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=128] | 8 | 1 | 7.17 | 5.34 | — | — | - | — | — | - |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=128] | 16 | 1 | 12.72 | 10.52 | — | — | - | — | — | - |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=128] | 32 | 1 | 18.44 | 16.97 | — | — | - | — | — | - |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=128] | 64 | 1 | 23.51 | 18.84 | — | — | - | — | — | - |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=128] | 128 | 1 | 20.59 | 19.73 | — | — | - | — | — | - |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=256] | 1 | 1 | 0.92 | 0.69 | — | — | - | — | — | - |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=256] | 8 | 1 | 6.83 | 5.24 | — | — | - | — | — | - |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=256] | 16 | 1 | 10.80 | 9.52 | — | — | - | — | — | - |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=256] | 32 | 1 | 11.28 | 11.14 | 11.29 | 11.29 ± - | - | 1.000 | 0.0 | 통과 (연장 1) |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=256] | 64 | 1 | 12.70 | 11.70 | — | — | - | — | — | - |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=256] | 128 | 1 | 12.31 | 12.30 | — | — | - | — | — | - |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=512] | 1 | 1 | 72.93 | 0.70 | — | — | - | — | — | - |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=512] | 8 | 1 | 66.75 | 5.01 | — | — | - | — | — | - |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=512] | 16 | 1 | 62.83 | 6.15 | — | — | - | — | — | - |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=512] | 32 | 1 | 60.12 | 6.49 | — | — | - | — | — | - |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=512] | 64 | 1 | 59.26 | 6.84 | — | — | - | — | — | - |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=128] | 1 | 1 | 0.46 | 0.34 | — | — | - | — | — | - |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=128] | 8 | 1 | 3.53 | 2.68 | — | — | - | — | — | - |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=128] | 16 | 1 | 6.07 | 5.19 | — | — | - | — | — | - |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=128] | 32 | 1 | 7.37 | 7.10 | — | — | - | — | — | - |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=128] | 64 | 1 | 8.79 | 7.77 | — | — | - | — | — | - |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=128] | 128 | 1 | 8.18 | 8.07 | — | — | - | — | — | - |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=256] | 1 | 1 | 0.46 | 0.35 | — | — | - | — | — | - |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=256] | 8 | 1 | 3.39 | 2.71 | — | — | - | — | — | - |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=256] | 16 | 1 | 5.33 | 4.43 | — | — | - | — | — | - |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=256] | 32 | 1 | 5.01 | 5.01 | — | — | - | — | — | - |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=256] | 64 | 1 | 5.51 | 5.31 | — | — | - | — | — | - |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=256] | 128 | 1 | 5.46 | 5.51 | — | — | - | — | — | - |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=512] | 1 | 1 | 72.93 | 0.35 | — | — | - | — | — | - |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=512] | 8 | 1 | 66.75 | 2.46 | — | — | - | — | — | - |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=512] | 16 | 1 | 62.83 | 2.94 | — | — | - | — | — | - |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=512] | 32 | 1 | 60.12 | 3.13 | — | — | - | — | — | - |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=512] | 64 | 1 | 59.26 | 3.29 | — | — | - | — | — | - |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=128] | 1 | 1 | 105.84 | 0.18 | — | — | - | — | — | - |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=128] | 8 | 1 | 370.63 | 1.37 | — | — | - | — | — | - |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=128] | 16 | 1 | 340.87 | 2.16 | — | — | - | — | — | - |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=128] | 32 | 1 | 280.22 | 2.58 | — | — | - | — | — | - |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=128] | 64 | 1 | 260.46 | 2.77 | — | — | - | — | — | - |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=128] | 128 | 1 | 254.02 | 2.85 | — | — | - | — | — | - |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=256] | 1 | 1 | 94.62 | 0.18 | — | — | - | — | — | - |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=256] | 8 | 1 | 166.10 | 1.31 | — | — | - | — | — | - |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=256] | 16 | 1 | 137.75 | 1.82 | — | — | - | — | — | - |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=256] | 32 | 1 | 129.08 | 1.99 | — | — | - | — | — | - |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=256] | 64 | 1 | 125.43 | 2.11 | — | — | - | — | — | - |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=256] | 128 | 1 | 122.48 | 2.17 | — | — | - | — | — | - |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=512] | 1 | 1 | 72.93 | 0.17 | — | — | - | — | — | - |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=512] | 8 | 1 | 66.75 | 1.11 | — | — | - | — | — | - |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=512] | 16 | 1 | 62.83 | 1.27 | — | — | - | — | — | - |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=512] | 32 | 1 | 60.12 | 1.37 | — | — | - | — | — | - |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=512] | 64 | 1 | 59.26 | 1.43 | — | — | - | — | — | - |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=128] | 1 | 1 | 0.46 | 0.35 | — | — | - | — | — | - |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=128] | 8 | 1 | 3.62 | 2.53 | — | — | - | — | — | - |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=128] | 16 | 1 | 5.50 | 3.78 | — | — | - | — | — | - |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=128] | 32 | 1 | 8.17 | 4.92 | — | — | - | — | — | - |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=128] | 64 | 1 | 6.88 | 5.79 | — | — | - | — | — | - |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=256] | 1 | 1 | 0.47 | 0.35 | — | — | - | — | — | - |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=256] | 8 | 1 | 3.32 | 2.07 | — | — | - | — | — | - |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=256] | 16 | 1 | 3.56 | 2.81 | — | — | - | — | — | - |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=256] | 32 | 1 | 4.29 | 3.33 | 3.32 | 3.32 ± - | - | 1.290 | 29.0 | 통과 |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=256] | 64 | 1 | 4.02 | 3.71 | — | — | - | — | — | - |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=512] | 1 | 1 | 19.47 | 0.36 | — | — | - | — | — | - |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=512] | 8 | 1 | 17.21 | 1.50 | — | — | - | — | — | - |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=512] | 16 | 1 | 16.56 | 1.80 | — | — | - | — | — | - |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=512] | 32 | 1 | 16.00 | 2.02 | — | — | - | — | — | - |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=128] | 1 | 1 | 0.23 | 0.18 | — | — | - | — | — | - |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=128] | 8 | 1 | 1.78 | 1.17 | — | — | - | — | — | - |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=128] | 16 | 1 | 2.26 | 1.68 | — | — | - | — | — | - |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=128] | 32 | 1 | 3.00 | 2.11 | — | — | - | — | — | - |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=128] | 64 | 1 | 2.70 | 2.42 | — | — | - | — | — | - |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=256] | 1 | 1 | 0.23 | 0.18 | — | — | - | — | — | - |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=256] | 8 | 1 | 1.67 | 0.98 | — | — | - | — | — | - |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=256] | 16 | 1 | 1.60 | 1.31 | — | — | - | — | — | - |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=256] | 32 | 1 | 1.85 | 1.53 | — | — | - | — | — | - |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=512] | 1 | 1 | 19.47 | 0.18 | — | — | - | — | — | - |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=512] | 8 | 1 | 17.21 | 0.74 | — | — | - | — | — | - |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=512] | 16 | 1 | 16.56 | 0.88 | — | — | - | — | — | - |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=512] | 32 | 1 | 16.00 | 0.98 | — | — | - | — | — | - |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=128] | 1 | 1 | 36.47 | 0.09 | — | — | - | — | — | - |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=128] | 8 | 1 | 91.96 | 0.50 | — | — | - | — | — | - |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=128] | 16 | 1 | 77.77 | 0.67 | — | — | - | — | — | - |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=128] | 32 | 1 | 71.54 | 0.79 | — | — | - | — | — | - |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=256] | 1 | 1 | 29.28 | 0.09 | — | — | - | — | — | - |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=256] | 8 | 1 | 38.24 | 0.43 | — | — | - | — | — | - |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=256] | 16 | 1 | 35.37 | 0.54 | — | — | - | — | — | - |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=256] | 32 | 1 | 34.16 | 0.62 | — | — | - | — | — | - |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=512] | 1 | 1 | 19.47 | 0.09 | — | — | - | — | — | - |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=512] | 8 | 1 | 17.21 | 0.34 | — | — | - | — | — | - |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=512] | 16 | 1 | 16.56 | 0.39 | — | — | - | — | — | - |

요약 [Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=128]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +15.3% / MPE -10.0% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=256]]: 오차율(|P−C|/C) 평균 ± 표준편차 12.3% ± - (n=1 조건)
      예측 vs A → MAPE +15.8% / MPE -6.6% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 -12.3% 낮다
요약 [Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=512]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +14.9% / MPE -3.5% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=128]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +17.7% / MPE -8.0% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=256]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +17.5% / MPE -3.3% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=512]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +19.3% / MPE +0.7% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=128]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +18.5% / MPE -1.9% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=256]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +20.3% / MPE +0.8% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=512]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +21.9% / MPE +6.5% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=128]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +15.6% / MPE -1.4% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=256]]: 오차율(|P−C|/C) 평균 ± 표준편차 10.6% ± - (n=1 조건)
      예측 vs A → MAPE +18.4% / MPE +2.5% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 +10.6% 높다
요약 [TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=512]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +18.7% / MPE +5.7% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=128]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +20.9% / MPE +4.4% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=256]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +23.7% / MPE +9.8% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=512]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +28.7% / MPE +16.5% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=128]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +26.1% / MPE +13.3% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=256]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +31.2% / MPE +19.8% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=512]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +37.1% / MPE +25.5% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [facebook/opt-125m [max_new_tokens=128, seq_len=128]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +7.4% / MPE +2.8% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [facebook/opt-125m [max_new_tokens=128, seq_len=256]]: 오차율(|P−C|/C) 평균 ± 표준편차 0.4% ± - (n=1 조건)
      예측 vs A → MAPE +8.4% / MPE -0.4% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 -0.4% 낮다
요약 [facebook/opt-125m [max_new_tokens=128, seq_len=512]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +11.9% / MPE -3.3% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [facebook/opt-125m [max_new_tokens=256, seq_len=128]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +6.9% / MPE +0.1% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [facebook/opt-125m [max_new_tokens=256, seq_len=256]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +10.6% / MPE -2.5% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [facebook/opt-125m [max_new_tokens=256, seq_len=512]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +13.2% / MPE -4.5% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [facebook/opt-125m [max_new_tokens=512, seq_len=128]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +11.3% / MPE -1.7% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [facebook/opt-125m [max_new_tokens=512, seq_len=256]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +11.9% / MPE -4.8% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [facebook/opt-125m [max_new_tokens=512, seq_len=512]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +11.5% / MPE -7.8% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=128]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +11.0% / MPE +4.3% (n=5/5)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=256]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +9.2% / MPE -1.1% (n=5/5)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=512]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +11.4% / MPE -9.5% (n=4/4)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=128]]: 오차율(|P−C|/C) 평균 ± 표준편차 42.9% ± - (n=1 조건)
      예측 vs A → MAPE +28.8% / MPE +22.9% (n=5/5)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 +42.9% 높다
요약 [google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=256]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +19.1% / MPE +9.8% (n=4/4)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=512]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +13.5% / MPE +2.3% (n=4/4)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=128]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +34.2% / MPE +34.1% (n=4/4)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=256]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +32.2% / MPE +30.4% (n=4/4)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=512]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +16.3% / MPE +11.6% (n=3/3)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [google-t5/t5-base [encoder_seq_len=128, max_new_tokens=128]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +13.9% / MPE +12.3% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [google-t5/t5-base [encoder_seq_len=128, max_new_tokens=256]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +14.8% / MPE +13.3% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [google-t5/t5-base [encoder_seq_len=128, max_new_tokens=512]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +13.5% / MPE +7.3% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [google-t5/t5-base [encoder_seq_len=256, max_new_tokens=128]]: 오차율(|P−C|/C) 평균 ± 표준편차 14.8% ± - (n=1 조건)
      예측 vs A → MAPE +20.9% / MPE +20.9% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 +14.8% 높다
요약 [google-t5/t5-base [encoder_seq_len=256, max_new_tokens=256]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +17.7% / MPE +17.7% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [google-t5/t5-base [encoder_seq_len=256, max_new_tokens=512]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +13.6% / MPE +13.4% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [google-t5/t5-base [encoder_seq_len=512, max_new_tokens=128]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +30.1% / MPE +30.1% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [google-t5/t5-base [encoder_seq_len=512, max_new_tokens=256]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +30.5% / MPE +30.5% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [google-t5/t5-base [encoder_seq_len=512, max_new_tokens=512]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +22.5% / MPE +22.5% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [google-t5/t5-small [encoder_seq_len=128, max_new_tokens=128]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +21.0% / MPE +21.0% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [google-t5/t5-small [encoder_seq_len=128, max_new_tokens=256]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +19.6% / MPE +19.6% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [google-t5/t5-small [encoder_seq_len=128, max_new_tokens=512]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +17.5% / MPE +13.8% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [google-t5/t5-small [encoder_seq_len=256, max_new_tokens=128]]: 오차율(|P−C|/C) 평균 ± 표준편차 22.5% ± - (n=1 조건)
      예측 vs A → MAPE +19.3% / MPE +19.3% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 +22.5% 높다
요약 [google-t5/t5-small [encoder_seq_len=256, max_new_tokens=256]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +18.4% / MPE +18.4% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [google-t5/t5-small [encoder_seq_len=256, max_new_tokens=512]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +15.0% / MPE +12.7% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [google-t5/t5-small [encoder_seq_len=512, max_new_tokens=128]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +21.2% / MPE +21.2% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [google-t5/t5-small [encoder_seq_len=512, max_new_tokens=256]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +20.6% / MPE +19.0% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [google-t5/t5-small [encoder_seq_len=512, max_new_tokens=512]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +19.9% / MPE +17.6% (n=6/6)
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
요약 [google/vit-large-patch16-224]: 오차율(|P−C|/C) 평균 ± 표준편차 14.6% ± - (n=1 조건)
      예측 vs A → MAPE +10.2% / MPE +6.3% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 +14.6% 높다
요약 [microsoft/resnet-18 [resolution=128]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +26.7% / MPE +26.7% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [microsoft/resnet-18 [resolution=224]]: 오차율(|P−C|/C) 평균 ± 표준편차 13.3% ± - (n=1 조건)
      예측 vs A → MAPE +18.3% / MPE +18.3% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 +13.3% 높다
요약 [microsoft/resnet-18 [resolution=256]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +15.1% / MPE +15.1% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [microsoft/resnet-18 [resolution=512]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +9.5% / MPE +9.5% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [microsoft/resnet-50 [resolution=128]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +25.4% / MPE +25.4% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [microsoft/resnet-50 [resolution=224]]: 오차율(|P−C|/C) 평균 ± 표준편차 14.1% ± - (n=1 조건)
      예측 vs A → MAPE +16.9% / MPE +16.9% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 +14.1% 높다
요약 [microsoft/resnet-50 [resolution=256]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +13.2% / MPE +13.2% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [microsoft/resnet-50 [resolution=512]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +7.4% / MPE +7.4% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [openai-community/gpt2 [max_new_tokens=128, seq_len=128]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +6.5% / MPE +3.8% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [openai-community/gpt2 [max_new_tokens=128, seq_len=256]]: 오차율(|P−C|/C) 평균 ± 표준편차 11.6% ± - (n=1 조건)
      예측 vs A → MAPE +5.4% / MPE +1.4% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 -11.6% 낮다
요약 [openai-community/gpt2 [max_new_tokens=128, seq_len=512]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE — / MPE — (n=0/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [openai-community/gpt2 [max_new_tokens=256, seq_len=128]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +4.5% / MPE +0.7% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [openai-community/gpt2 [max_new_tokens=256, seq_len=256]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +3.5% / MPE +0.5% (n=6/6)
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
      예측 vs A → MAPE +20.8% / MPE +20.8% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [openai-community/gpt2-medium [max_new_tokens=128, seq_len=256]]: 오차율(|P−C|/C) 평균 ± 표준편차 0.0% ± - (n=1 조건)
      예측 vs A → MAPE +14.4% / MPE +14.4% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 -0.0% 낮다
요약 [openai-community/gpt2-medium [max_new_tokens=128, seq_len=512]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE — / MPE — (n=0/5)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [openai-community/gpt2-medium [max_new_tokens=256, seq_len=128]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +16.9% / MPE +16.9% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [openai-community/gpt2-medium [max_new_tokens=256, seq_len=256]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +13.9% / MPE +13.5% (n=6/6)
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
      예측 vs A → MAPE +41.2% / MPE +41.2% (n=5/5)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [openai-community/gpt2-xl [max_new_tokens=128, seq_len=256]]: 오차율(|P−C|/C) 평균 ± 표준편차 29.0% ± - (n=1 조건)
      예측 vs A → MAPE +31.3% / MPE +31.3% (n=5/5)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 +29.0% 높다
요약 [openai-community/gpt2-xl [max_new_tokens=128, seq_len=512]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE — / MPE — (n=0/4)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [openai-community/gpt2-xl [max_new_tokens=256, seq_len=128]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +34.1% / MPE +34.1% (n=5/5)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [openai-community/gpt2-xl [max_new_tokens=256, seq_len=256]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +36.6% / MPE +36.6% (n=4/4)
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
요약 [전체]: 오차율(|P−C|/C) 평균 ± 표준편차 15.5% ± 11.7% (n=12 조건)
      예측 vs A → MAPE +18.0% / MPE +10.9% (n=429/529)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 +11.5% 높다

→ "예측 vs A" 가 유도식의 정확도.
→ "예측 vs C" 가 제품 사용자가 실제로 겪는 괴리.

## 2. 지연시간 (처리량 오차의 원인 진단)
| model | batch | pred_median | meas_median | err% | pred_p90 | meas_p90 | err% |
|---|---|---|---|---|---|---|---|
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=128] | 1 | 3551.23 | 3093.18 | +14.8% | 4258.35 | 3099.83 | +37.4% |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=128] | 8 | 4288.66 | 3228.47 | +32.8% | 5456.88 | 3237.82 | +68.5% |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=128] | 16 | 4112.89 | 3326.80 | +23.6% | 6089.00 | 3333.18 | +82.7% |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=128] | 32 | 4757.58 | 3866.12 | +23.1% | 6621.22 | 3869.48 | +71.1% |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=128] | 64 | 6005.64 | 5984.64 | +0.4% | 8812.69 | 6005.60 | +46.7% |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=128] | 128 | 8769.22 | 10182.68 | -13.9% | 11000.97 | 10213.92 | +7.7% |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=256] | 1 | 3547.09 | 3169.93 | +11.9% | 4287.66 | 3173.84 | +35.1% |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=256] | 8 | 4400.99 | 3354.43 | +31.2% | 5688.64 | 3380.62 | +68.3% |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=256] | 16 | 4534.11 | 3529.72 | +28.5% | 6823.30 | 3538.24 | +92.8% |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=256] | 32 | 5716.38 | 5110.07 | +11.9% | 7913.90 | 5112.24 | +54.8% |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=256] | 64 | 7990.35 | 8761.60 | -8.8% | 11572.95 | 8796.63 | +31.6% |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=256] | 128 | 12975.36 | 15271.40 | -15.0% | 14790.48 | 15318.19 | -3.4% |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=512] | 1 | 3545.11 | 3130.15 | +13.3% | 4351.92 | 3139.11 | +38.6% |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=512] | 8 | 4745.90 | 3473.69 | +36.6% | 6287.91 | 3478.86 | +80.7% |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=512] | 16 | 5559.14 | 4635.34 | +19.9% | 8403.46 | 4641.48 | +81.1% |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=512] | 32 | 7767.69 | 7929.31 | -2.0% | 10506.83 | 7938.66 | +32.4% |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=512] | 64 | 12099.22 | 13993.82 | -13.5% | 16891.70 | 14004.93 | +20.6% |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=512] | 128 | 22092.01 | 25712.58 | -14.1% | 22698.08 | 25810.13 | -12.1% |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=128] | 1 | 7090.81 | 6072.24 | +16.8% | 8542.28 | 6114.46 | +39.7% |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=128] | 8 | 8574.72 | 6323.75 | +35.6% | 11032.57 | 6387.90 | +72.7% |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=128] | 16 | 8359.23 | 6508.91 | +28.4% | 12615.00 | 6545.98 | +92.7% |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=128] | 32 | 9771.82 | 8390.21 | +16.5% | 13840.50 | 8423.08 | +64.3% |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=128] | 64 | 12519.78 | 13283.67 | -5.8% | 18929.53 | 13308.54 | +42.2% |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=128] | 128 | 18758.12 | 23086.86 | -18.7% | 22844.93 | 23103.91 | -1.1% |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=256] | 1 | 7077.62 | 6221.64 | +13.8% | 8598.62 | 6237.58 | +37.9% |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=256] | 8 | 8727.07 | 6553.71 | +33.2% | 11420.77 | 6575.10 | +73.7% |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=256] | 16 | 9029.24 | 7137.15 | +26.5% | 13894.27 | 7142.50 | +94.5% |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=256] | 32 | 11253.93 | 10738.40 | +4.8% | 16009.29 | 10742.29 | +49.0% |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=256] | 64 | 15674.30 | 18310.58 | -14.4% | 23647.80 | 18320.38 | +29.1% |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=256] | 128 | 25592.92 | 32182.66 | -20.5% | 28877.84 | 32205.57 | -10.3% |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=512] | 1 | 7080.48 | 6117.05 | +15.7% | 8722.72 | 6148.59 | +41.9% |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=512] | 8 | 9297.91 | 6671.07 | +39.4% | 12510.29 | 6674.40 | +87.4% |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=512] | 16 | 10681.94 | 9218.83 | +15.9% | 16661.43 | 9224.08 | +80.6% |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=512] | 32 | 14637.83 | 15687.12 | -6.7% | 20192.07 | 15688.16 | +28.7% |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=512] | 64 | 22056.05 | 27323.12 | -19.3% | 31892.54 | 27400.05 | +16.4% |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=512] | 128 | 39164.97 | 50518.45 | -22.5% | 40945.66 | 50737.65 | -19.3% |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=128] | 1 | 14150.37 | 12431.81 | +13.8% | 17193.16 | 12489.22 | +37.7% |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=128] | 8 | 17314.81 | 12890.08 | +34.3% | 22711.50 | 12931.88 | +75.6% |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=128] | 16 | 17640.99 | 14226.51 | +24.0% | 27333.79 | 14287.13 | +91.3% |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=128] | 32 | 21464.08 | 20593.57 | +4.2% | 30854.14 | 20714.35 | +49.0% |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=128] | 64 | 29035.63 | 34506.86 | -15.9% | 44712.42 | 34524.21 | +29.5% |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=128] | 128 | 46358.81 | 60773.88 | -23.7% | 53155.93 | 60782.63 | -12.5% |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=256] | 1 | 14141.99 | 12158.63 | +16.3% | 17309.31 | 12244.20 | +41.4% |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=256] | 8 | 17693.06 | 12797.99 | +38.2% | 23589.93 | 12831.06 | +83.9% |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=256] | 16 | 18938.65 | 15753.17 | +20.2% | 29800.04 | 15767.93 | +89.0% |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=256] | 32 | 24278.75 | 25131.67 | -3.4% | 34612.76 | 25144.71 | +37.7% |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=256] | 64 | 34463.00 | 43059.69 | -20.0% | 52356.66 | 43062.61 | +21.6% |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=256] | 128 | 57648.98 | 77870.50 | -26.0% | 63349.02 | 77947.29 | -18.7% |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=512] | 1 | 14170.27 | 12568.49 | +12.7% | 17557.02 | 12594.71 | +39.4% |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=512] | 8 | 18816.06 | 13850.77 | +35.8% | 25781.89 | 13860.18 | +86.0% |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=512] | 16 | 21936.14 | 20047.22 | +9.4% | 35007.92 | 20057.52 | +74.5% |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=512] | 32 | 30524.46 | 34170.38 | -10.7% | 41863.61 | 34173.79 | +22.5% |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=512] | 64 | 45344.58 | 59774.22 | -24.1% | 65772.61 | 59787.81 | +10.0% |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=512] | 128 | 79580.37 | 112645.70 | -29.4% | 83512.68 | 113045.39 | -26.1% |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=128] | 1 | 2801.27 | 2325.14 | +20.5% | 3023.57 | 2338.19 | +29.3% |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=128] | 8 | 2872.36 | 2450.36 | +17.2% | 3721.39 | 2453.96 | +51.6% |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=128] | 16 | 2966.63 | 2491.05 | +19.1% | 4201.63 | 2497.93 | +68.2% |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=128] | 32 | 3283.66 | 3183.80 | +3.1% | 4859.62 | 3188.15 | +52.4% |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=128] | 64 | 4292.40 | 5052.88 | -15.1% | 6211.98 | 5060.10 | +22.8% |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=128] | 128 | 7182.94 | 8970.86 | -19.9% | 9095.43 | 8999.66 | +1.1% |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=256] | 1 | 2793.06 | 2322.20 | +20.3% | 3048.23 | 2328.85 | +30.9% |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=256] | 8 | 3008.48 | 2490.56 | +20.8% | 4171.14 | 2495.39 | +67.2% |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=256] | 16 | 3210.99 | 2774.82 | +15.7% | 4846.49 | 2777.74 | +74.5% |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=256] | 32 | 4008.61 | 4438.53 | -9.7% | 6132.50 | 4441.72 | +38.1% |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=256] | 64 | 5988.08 | 7504.91 | -20.2% | 8389.69 | 7509.44 | +11.7% |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=256] | 128 | 10967.53 | 13898.72 | -21.1% | 12442.50 | 14022.34 | -11.3% |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=512] | 1 | 2807.85 | 2341.02 | +19.9% | 3110.75 | 2344.63 | +32.7% |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=512] | 8 | 3422.42 | 2653.25 | +29.0% | 5115.70 | 2658.00 | +92.5% |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=512] | 16 | 3929.44 | 4065.47 | -3.3% | 6252.87 | 4069.12 | +53.7% |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=512] | 32 | 5720.89 | 6955.94 | -17.8% | 8714.74 | 6956.62 | +25.3% |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=512] | 64 | 9804.32 | 12435.28 | -21.2% | 12917.70 | 12446.46 | +3.8% |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=512] | 128 | 19625.46 | 23802.35 | -17.5% | 20137.39 | 24317.76 | -17.2% |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=128] | 1 | 5605.27 | 4619.66 | +21.3% | 6069.39 | 4696.70 | +29.2% |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=128] | 8 | 5777.34 | 4773.74 | +21.0% | 7781.98 | 4791.94 | +62.4% |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=128] | 16 | 5904.83 | 5037.91 | +17.2% | 8766.79 | 5050.01 | +73.6% |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=128] | 32 | 6651.94 | 7159.01 | -7.1% | 10358.02 | 7166.14 | +44.5% |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=128] | 64 | 8956.38 | 11618.45 | -22.9% | 13288.30 | 11621.45 | +14.3% |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=128] | 128 | 15489.83 | 21440.38 | -27.8% | 18869.18 | 21523.48 | -12.3% |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=256] | 1 | 5586.00 | 4658.97 | +19.9% | 6116.60 | 4691.30 | +30.4% |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=256] | 8 | 5973.64 | 4872.67 | +22.6% | 8597.88 | 4890.53 | +75.8% |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=256] | 16 | 6203.37 | 5801.46 | +6.9% | 9860.60 | 5818.91 | +69.5% |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=256] | 32 | 7704.73 | 9433.58 | -18.3% | 12516.47 | 9437.86 | +32.6% |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=256] | 64 | 11605.25 | 15991.16 | -27.4% | 16901.51 | 15992.73 | +5.7% |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=256] | 128 | 21581.73 | 30286.79 | -28.7% | 24073.77 | 30917.30 | -22.1% |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=512] | 1 | 5601.84 | 4689.07 | +19.5% | 6242.18 | 4700.65 | +32.8% |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=512] | 8 | 6643.96 | 5279.85 | +25.8% | 10202.06 | 5293.74 | +92.7% |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=512] | 16 | 7313.08 | 8207.60 | -10.9% | 12240.44 | 8210.03 | +49.1% |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=512] | 32 | 10359.12 | 13947.91 | -25.7% | 16471.82 | 13952.48 | +18.1% |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=512] | 64 | 17358.32 | 25309.29 | -31.4% | 23641.35 | 25340.48 | -6.7% |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=512] | 128 | 34374.19 | 49116.18 | -30.0% | 36140.86 | 50340.23 | -28.2% |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=128] | 1 | 11220.47 | 9297.41 | +20.7% | 12236.25 | 9307.35 | +31.5% |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=128] | 8 | 11817.34 | 9619.79 | +22.8% | 16978.93 | 9670.02 | +75.6% |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=128] | 16 | 12042.22 | 11715.77 | +2.8% | 19270.04 | 11721.47 | +64.4% |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=128] | 32 | 14471.72 | 18170.83 | -20.4% | 23882.21 | 18179.00 | +31.4% |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=128] | 64 | 21153.95 | 30451.76 | -30.5% | 31531.34 | 30606.44 | +3.0% |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=128] | 128 | 38868.05 | 57783.45 | -32.7% | 44204.91 | 58430.19 | -24.3% |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=256] | 1 | 11174.05 | 9390.22 | +19.0% | 12345.08 | 9455.81 | +30.6% |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=256] | 8 | 12267.59 | 10016.06 | +22.5% | 18453.44 | 10073.02 | +83.2% |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=256] | 16 | 12729.21 | 13576.55 | -6.2% | 21336.21 | 13605.34 | +56.8% |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=256] | 32 | 16463.78 | 22455.90 | -26.7% | 27412.66 | 22468.00 | +22.0% |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=256] | 64 | 25739.61 | 39465.75 | -34.8% | 37356.28 | 39538.95 | -5.5% |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=256] | 128 | 49094.44 | 76968.88 | -36.2% | 53781.65 | 77220.18 | -30.4% |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=512] | 1 | 11188.61 | 9170.26 | +22.0% | 12608.13 | 9185.78 | +37.3% |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=512] | 8 | 13534.44 | 11282.90 | +20.0% | 21326.18 | 11290.30 | +88.9% |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=512] | 16 | 14804.67 | 18060.67 | -18.0% | 25714.15 | 18070.37 | +42.3% |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=512] | 32 | 21187.88 | 30855.81 | -31.3% | 33839.78 | 30886.90 | +9.6% |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=512] | 64 | 35387.25 | 57312.12 | -38.3% | 48066.19 | 57674.04 | -16.7% |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=512] | 128 | 69825.80 | 110485.77 | -36.8% | 75044.98 | 113721.62 | -34.0% |
| facebook/opt-125m [max_new_tokens=128, seq_len=128] | 1 | 871.80 | 917.79 | -5.0% | 951.93 | 921.34 | +3.3% |
| facebook/opt-125m [max_new_tokens=128, seq_len=128] | 8 | 887.50 | 947.48 | -6.3% | 1219.07 | 950.32 | +28.3% |
| facebook/opt-125m [max_new_tokens=128, seq_len=128] | 16 | 914.49 | 966.54 | -5.4% | 1327.47 | 968.66 | +37.0% |
| facebook/opt-125m [max_new_tokens=128, seq_len=128] | 32 | 1061.53 | 1122.09 | -5.4% | 1458.06 | 1123.36 | +29.8% |
| facebook/opt-125m [max_new_tokens=128, seq_len=128] | 64 | 1406.04 | 1508.01 | -6.8% | 2174.62 | 1510.48 | +44.0% |
| facebook/opt-125m [max_new_tokens=128, seq_len=128] | 128 | 2702.14 | 2328.73 | +16.0% | 3404.16 | 2334.77 | +45.8% |
| facebook/opt-125m [max_new_tokens=128, seq_len=256] | 1 | 874.82 | 931.43 | -6.1% | 956.47 | 935.37 | +2.3% |
| facebook/opt-125m [max_new_tokens=128, seq_len=256] | 8 | 893.28 | 956.98 | -6.7% | 1237.02 | 959.83 | +28.9% |
| facebook/opt-125m [max_new_tokens=128, seq_len=256] | 16 | 972.98 | 1074.07 | -9.4% | 1474.76 | 1081.10 | +36.4% |
| facebook/opt-125m [max_new_tokens=128, seq_len=256] | 32 | 1429.16 | 1427.64 | +0.1% | 1952.60 | 1429.11 | +36.6% |
| facebook/opt-125m [max_new_tokens=128, seq_len=256] | 64 | 2258.69 | 2072.51 | +9.0% | 3285.47 | 2080.87 | +57.9% |
| facebook/opt-125m [max_new_tokens=128, seq_len=256] | 128 | 4293.78 | 3515.97 | +22.1% | 5225.46 | 3519.02 | +48.5% |
| facebook/opt-125m [max_new_tokens=128, seq_len=512] | 1 | 879.57 | 921.15 | -4.5% | 976.79 | 928.70 | +5.2% |
| facebook/opt-125m [max_new_tokens=128, seq_len=512] | 8 | 977.73 | 1049.85 | -6.9% | 1358.69 | 1053.54 | +29.0% |
| facebook/opt-125m [max_new_tokens=128, seq_len=512] | 16 | 1205.50 | 1370.41 | -12.0% | 1880.85 | 1374.87 | +36.8% |
| facebook/opt-125m [max_new_tokens=128, seq_len=512] | 32 | 2230.35 | 1994.05 | +11.9% | 2991.63 | 1995.25 | +49.9% |
| facebook/opt-125m [max_new_tokens=128, seq_len=512] | 64 | 4007.49 | 3331.05 | +20.3% | 5478.56 | 3337.96 | +64.1% |
| facebook/opt-125m [max_new_tokens=128, seq_len=512] | 128 | 7641.44 | 6260.39 | +22.1% | 8875.60 | 6261.80 | +41.7% |
| facebook/opt-125m [max_new_tokens=256, seq_len=128] | 1 | 1745.45 | 1827.54 | -4.5% | 1906.78 | 1836.95 | +3.8% |
| facebook/opt-125m [max_new_tokens=256, seq_len=128] | 8 | 1772.39 | 1887.22 | -6.1% | 2449.02 | 1908.46 | +28.3% |
| facebook/opt-125m [max_new_tokens=256, seq_len=128] | 16 | 1862.22 | 2008.77 | -7.3% | 2778.00 | 2026.38 | +37.1% |
| facebook/opt-125m [max_new_tokens=256, seq_len=128] | 32 | 2424.32 | 2474.21 | -2.0% | 3343.44 | 2491.93 | +34.2% |
| facebook/opt-125m [max_new_tokens=256, seq_len=128] | 64 | 3517.20 | 3415.26 | +3.0% | 5315.83 | 3424.31 | +55.2% |
| facebook/opt-125m [max_new_tokens=256, seq_len=128] | 128 | 6682.27 | 5503.71 | +21.4% | 8311.56 | 5506.26 | +50.9% |
| facebook/opt-125m [max_new_tokens=256, seq_len=256] | 1 | 1751.44 | 1824.63 | -4.0% | 1915.71 | 1831.27 | +4.6% |
| facebook/opt-125m [max_new_tokens=256, seq_len=256] | 8 | 1780.88 | 1907.54 | -6.6% | 2480.40 | 1915.02 | +29.5% |
| facebook/opt-125m [max_new_tokens=256, seq_len=256] | 16 | 1961.16 | 2214.94 | -11.5% | 3053.45 | 2218.55 | +37.6% |
| facebook/opt-125m [max_new_tokens=256, seq_len=256] | 32 | 3111.92 | 2952.41 | +5.4% | 4284.04 | 2963.55 | +44.6% |
| facebook/opt-125m [max_new_tokens=256, seq_len=256] | 64 | 5122.61 | 4390.81 | +16.7% | 7441.50 | 4402.45 | +69.0% |
| facebook/opt-125m [max_new_tokens=256, seq_len=256] | 128 | 9670.21 | 7738.10 | +25.0% | 11753.78 | 7743.56 | +51.8% |
| facebook/opt-125m [max_new_tokens=256, seq_len=512] | 1 | 1757.51 | 1895.34 | -7.3% | 1974.18 | 1903.62 | +3.7% |
| facebook/opt-125m [max_new_tokens=256, seq_len=512] | 8 | 2001.98 | 2159.93 | -7.3% | 2805.86 | 2161.30 | +29.8% |
| facebook/opt-125m [max_new_tokens=256, seq_len=512] | 16 | 2523.14 | 2783.60 | -9.4% | 3955.00 | 2787.58 | +41.9% |
| facebook/opt-125m [max_new_tokens=256, seq_len=512] | 32 | 4631.27 | 4002.68 | +15.7% | 6255.96 | 4013.86 | +55.9% |
| facebook/opt-125m [max_new_tokens=256, seq_len=512] | 64 | 8266.19 | 6652.59 | +24.3% | 11301.58 | 6654.73 | +69.8% |
| facebook/opt-125m [max_new_tokens=256, seq_len=512] | 128 | 15680.08 | 12568.13 | +24.8% | 18172.47 | 12607.72 | +44.1% |
| facebook/opt-125m [max_new_tokens=512, seq_len=128] | 1 | 3499.02 | 3734.93 | -6.3% | 3837.48 | 3738.88 | +2.6% |
| facebook/opt-125m [max_new_tokens=512, seq_len=128] | 8 | 3591.05 | 3923.07 | -8.5% | 5006.82 | 3934.34 | +27.3% |
| facebook/opt-125m [max_new_tokens=512, seq_len=128] | 16 | 3959.57 | 4467.02 | -11.4% | 6142.10 | 4473.25 | +37.3% |
| facebook/opt-125m [max_new_tokens=512, seq_len=128] | 32 | 6135.53 | 5832.94 | +5.2% | 8465.75 | 5853.21 | +44.6% |
| facebook/opt-125m [max_new_tokens=512, seq_len=128] | 64 | 9961.40 | 8624.96 | +15.5% | 14523.79 | 8641.20 | +68.1% |
| facebook/opt-125m [max_new_tokens=512, seq_len=128] | 128 | 18788.73 | 14878.03 | +26.3% | 22833.90 | 14947.52 | +52.8% |
| facebook/opt-125m [max_new_tokens=512, seq_len=256] | 1 | 3507.24 | 3655.26 | -4.0% | 3886.05 | 3696.32 | +5.1% |
| facebook/opt-125m [max_new_tokens=512, seq_len=256] | 8 | 3738.12 | 3975.67 | -6.0% | 5242.24 | 3996.81 | +31.2% |
| facebook/opt-125m [max_new_tokens=512, seq_len=256] | 16 | 4388.78 | 4850.00 | -9.5% | 6912.93 | 4891.63 | +41.3% |
| facebook/opt-125m [max_new_tokens=512, seq_len=256] | 32 | 7541.22 | 6701.74 | +12.5% | 10339.20 | 6708.62 | +54.1% |
| facebook/opt-125m [max_new_tokens=512, seq_len=256] | 64 | 12961.60 | 10616.91 | +22.1% | 18316.37 | 10619.94 | +72.5% |
| facebook/opt-125m [max_new_tokens=512, seq_len=256] | 128 | 24438.80 | 19354.71 | +26.3% | 29044.58 | 19362.83 | +50.0% |
| facebook/opt-125m [max_new_tokens=512, seq_len=512] | 1 | 3513.42 | 3711.17 | -5.3% | 4042.03 | 3752.21 | +7.7% |
| facebook/opt-125m [max_new_tokens=512, seq_len=512] | 8 | 4324.04 | 4451.63 | -2.9% | 6097.69 | 4458.98 | +36.8% |
| facebook/opt-125m [max_new_tokens=512, seq_len=512] | 16 | 5781.08 | 5912.50 | -2.2% | 8969.77 | 5934.54 | +51.1% |
| facebook/opt-125m [max_new_tokens=512, seq_len=512] | 32 | 10550.67 | 8713.24 | +21.1% | 14205.05 | 8716.64 | +63.0% |
| facebook/opt-125m [max_new_tokens=512, seq_len=512] | 64 | 18818.86 | 14981.10 | +25.6% | 25261.05 | 14983.44 | +68.6% |
| facebook/opt-125m [max_new_tokens=512, seq_len=512] | 128 | 35683.41 | 28503.86 | +25.2% | 40674.87 | 28522.05 | +42.6% |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=128] | 1 | 3730.58 | 3952.05 | -5.6% | 4470.40 | 3971.78 | +12.6% |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=128] | 8 | 4763.73 | 4232.49 | +12.6% | 6344.72 | 4240.92 | +49.6% |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=128] | 16 | 4662.63 | 4399.40 | +6.0% | 7264.82 | 4408.53 | +64.8% |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=128] | 32 | 6534.18 | 7007.64 | -6.8% | 9402.56 | 7014.55 | +34.0% |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=128] | 64 | 10126.63 | 12651.91 | -20.0% | 14040.03 | 12655.53 | +10.9% |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=256] | 1 | 7582.53 | 7891.77 | -3.9% | 9282.89 | 7907.01 | +17.4% |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=256] | 8 | 10269.45 | 8410.32 | +22.1% | 13924.68 | 8413.20 | +65.5% |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=256] | 16 | 10695.24 | 9877.53 | +8.3% | 16739.92 | 9888.51 | +69.3% |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=256] | 32 | 16204.41 | 16588.66 | -2.3% | 23171.98 | 16593.71 | +39.6% |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=256] | 64 | 26661.45 | 30326.47 | -12.1% | 35714.93 | 30360.75 | +17.6% |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=512] | 1 | 15224.64 | 15816.78 | -3.7% | 18936.38 | 15851.76 | +19.5% |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=512] | 8 | 24459.42 | 18180.42 | +34.5% | 33035.80 | 18232.15 | +81.2% |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=512] | 16 | 28947.19 | 25460.60 | +13.7% | 43919.85 | 25473.27 | +72.4% |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=512] | 32 | 46272.69 | 44428.22 | +4.2% | 64830.47 | 44439.30 | +45.9% |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=128] | 1 | 3695.67 | 3961.58 | -6.7% | 4650.81 | 3970.39 | +17.1% |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=128] | 8 | 5083.61 | 4323.97 | +17.6% | 7351.71 | 4342.88 | +69.3% |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=128] | 16 | 5233.58 | 6224.36 | -15.9% | 8215.52 | 6228.02 | +31.9% |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=128] | 32 | 7904.08 | 11277.32 | -29.9% | 12056.12 | 11280.90 | +6.9% |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=128] | 64 | 12818.48 | 20560.09 | -37.7% | 18114.80 | 20568.70 | -11.9% |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=256] | 1 | 7487.42 | 8103.26 | -7.6% | 9639.61 | 8109.20 | +18.9% |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=256] | 8 | 10797.08 | 8782.54 | +22.9% | 15826.42 | 8818.67 | +79.5% |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=256] | 16 | 11607.97 | 13473.54 | -13.8% | 18411.13 | 13506.80 | +36.3% |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=256] | 32 | 18485.16 | 24693.99 | -25.1% | 28025.15 | 24714.05 | +13.4% |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=512] | 1 | 15009.11 | 15892.86 | -5.6% | 19646.69 | 15901.15 | +23.6% |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=512] | 8 | 25403.52 | 19707.69 | +28.9% | 36727.70 | 19774.41 | +85.7% |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=512] | 16 | 30543.93 | 32543.87 | -6.1% | 47032.72 | 32563.07 | +44.4% |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=512] | 32 | 50375.57 | 60079.50 | -16.2% | 74083.46 | 60111.30 | +23.2% |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=128] | 1 | 3693.97 | 4024.84 | -8.2% | 4500.90 | 4042.09 | +11.4% |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=128] | 8 | 5920.97 | 5907.30 | +0.2% | 8156.37 | 5918.90 | +37.8% |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=128] | 16 | 6817.69 | 10372.80 | -34.3% | 10906.31 | 10376.16 | +5.1% |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=128] | 32 | 10860.72 | 19057.77 | -43.0% | 16427.14 | 19065.26 | -13.8% |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=256] | 1 | 7443.97 | 8094.47 | -8.0% | 9320.78 | 8124.59 | +14.7% |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=256] | 8 | 12187.58 | 11767.09 | +3.6% | 17150.74 | 11780.51 | +45.6% |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=256] | 16 | 14179.01 | 21093.34 | -32.8% | 23207.39 | 21102.83 | +10.0% |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=256] | 32 | 23189.83 | 38890.95 | -40.4% | 35568.28 | 38909.48 | -8.6% |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=512] | 1 | 14882.11 | 15956.92 | -6.7% | 18995.43 | 15969.81 | +18.9% |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=512] | 8 | 27907.51 | 25950.11 | +7.5% | 39097.73 | 26037.92 | +50.2% |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=512] | 16 | 35096.04 | 47282.65 | -25.8% | 56046.30 | 47304.79 | +18.5% |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=128] | 1 | 1666.08 | 2050.32 | -18.7% | 1794.11 | 2062.16 | -13.0% |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=128] | 8 | 1845.25 | 2116.79 | -12.8% | 1876.78 | 2139.91 | -12.3% |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=128] | 16 | 1855.56 | 2150.80 | -13.7% | 2041.76 | 2151.64 | -5.1% |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=128] | 32 | 1865.79 | 2140.80 | -12.8% | 1986.01 | 2152.06 | -7.7% |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=128] | 64 | 1973.83 | 2177.66 | -9.4% | 2476.62 | 2206.40 | +12.2% |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=128] | 128 | 2514.35 | 2393.64 | +5.0% | 3184.82 | 2399.14 | +32.7% |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=256] | 1 | 3347.54 | 4194.49 | -20.2% | 3674.78 | 4208.60 | -12.7% |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=256] | 8 | 3684.41 | 4407.36 | -16.4% | 3744.83 | 4419.72 | -15.3% |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=256] | 16 | 3726.34 | 4418.50 | -15.7% | 4286.15 | 4424.13 | -3.1% |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=256] | 32 | 3814.56 | 4414.18 | -13.6% | 4253.64 | 4434.96 | -4.1% |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=256] | 64 | 4258.23 | 4475.92 | -4.9% | 5756.55 | 4502.66 | +27.8% |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=256] | 128 | 5924.48 | 5646.11 | +4.9% | 7793.07 | 5660.41 | +37.7% |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=512] | 1 | 6715.29 | 8291.18 | -19.0% | 7441.36 | 8302.47 | -10.4% |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=512] | 8 | 7367.19 | 8740.71 | -15.7% | 7501.57 | 8754.56 | -14.3% |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=512] | 16 | 7587.62 | 8696.82 | -12.8% | 9149.53 | 8718.12 | +4.9% |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=512] | 32 | 8298.25 | 8757.46 | -5.2% | 10148.93 | 8783.28 | +15.5% |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=512] | 64 | 10725.49 | 9656.91 | +11.1% | 15365.24 | 9670.95 | +58.9% |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=512] | 128 | 16933.60 | 15465.47 | +9.5% | 21879.75 | 15481.04 | +41.3% |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=128] | 1 | 1659.10 | 2105.19 | -21.2% | 1807.92 | 2110.10 | -14.3% |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=128] | 8 | 1836.90 | 2200.69 | -16.5% | 1914.62 | 2209.69 | -13.4% |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=128] | 16 | 1865.58 | 2208.61 | -15.5% | 2036.26 | 2228.25 | -8.6% |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=128] | 32 | 1981.01 | 2288.20 | -13.4% | 2198.36 | 2294.52 | -4.2% |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=128] | 64 | 2165.04 | 2397.10 | -9.7% | 3035.60 | 2415.16 | +25.7% |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=128] | 128 | 2937.87 | 3946.09 | -25.6% | 4013.23 | 3953.22 | +1.5% |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=256] | 1 | 3333.54 | 4106.22 | -18.8% | 3681.58 | 4150.12 | -11.3% |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=256] | 8 | 3666.81 | 4394.82 | -16.6% | 3879.55 | 4405.02 | -11.9% |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=256] | 16 | 3726.27 | 4384.36 | -15.0% | 4235.34 | 4414.37 | -4.1% |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=256] | 32 | 4021.66 | 4471.22 | -10.1% | 4720.82 | 4481.07 | +5.4% |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=256] | 64 | 4463.57 | 4705.03 | -5.1% | 6741.60 | 4714.85 | +43.0% |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=256] | 128 | 6683.79 | 8615.58 | -22.4% | 9195.25 | 8635.84 | +6.5% |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=512] | 1 | 6687.19 | 8407.97 | -20.5% | 7443.77 | 8479.09 | -12.2% |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=512] | 8 | 7331.34 | 8807.64 | -16.8% | 7939.55 | 8880.52 | -10.6% |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=512] | 16 | 7566.24 | 8831.35 | -14.3% | 9008.62 | 8869.35 | +1.6% |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=512] | 32 | 8611.16 | 8872.70 | -2.9% | 11122.25 | 8889.97 | +25.1% |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=512] | 64 | 11111.09 | 11045.49 | +0.6% | 17202.74 | 11071.44 | +55.4% |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=512] | 128 | 18364.71 | 21225.34 | -13.5% | 24429.74 | 21270.70 | +14.9% |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=128] | 1 | 1659.27 | 2086.55 | -20.5% | 1809.18 | 2093.69 | -13.6% |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=128] | 8 | 1877.30 | 2204.31 | -14.8% | 1914.52 | 2227.71 | -14.1% |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=128] | 16 | 1950.35 | 2299.64 | -15.2% | 2248.13 | 2307.16 | -2.6% |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=128] | 32 | 2227.86 | 2477.75 | -10.1% | 2735.10 | 2481.20 | +10.2% |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=128] | 64 | 2569.85 | 3726.48 | -31.0% | 4073.10 | 3733.16 | +9.1% |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=128] | 128 | 4427.72 | 7221.19 | -38.7% | 5627.53 | 7226.48 | -22.1% |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=256] | 1 | 3333.74 | 4225.04 | -21.1% | 3682.87 | 4233.81 | -13.0% |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=256] | 8 | 3707.31 | 4476.80 | -17.2% | 3796.87 | 4484.49 | -15.3% |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=256] | 16 | 3811.41 | 4533.02 | -15.9% | 4664.33 | 4545.58 | +2.6% |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=256] | 32 | 4298.80 | 4685.59 | -8.3% | 5616.63 | 4695.06 | +19.6% |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=256] | 64 | 4999.39 | 7333.02 | -31.8% | 8462.84 | 7354.04 | +15.1% |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=256] | 128 | 8946.99 | 14400.43 | -37.9% | 11721.83 | 14441.96 | -18.8% |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=512] | 1 | 6687.15 | 8200.82 | -18.5% | 7444.78 | 8250.82 | -9.8% |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=512] | 8 | 7372.06 | 8691.06 | -15.2% | 7691.17 | 8732.39 | -11.9% |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=512] | 16 | 7651.81 | 8761.94 | -12.7% | 9872.30 | 8781.68 | +12.4% |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=512] | 32 | 9131.32 | 9139.67 | -0.1% | 12736.65 | 9163.71 | +39.0% |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=512] | 64 | 12181.02 | 16413.36 | -25.8% | 20291.91 | 16446.94 | +23.4% |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=512] | 128 | 22174.74 | 32169.33 | -31.1% | 28781.25 | 32229.27 | -10.7% |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=128] | 1 | 942.94 | 1130.71 | -16.6% | 975.52 | 1141.46 | -14.5% |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=128] | 8 | 964.46 | 1184.67 | -18.6% | 981.97 | 1189.41 | -17.4% |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=128] | 16 | 963.22 | 1182.76 | -18.6% | 981.21 | 1187.97 | -17.4% |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=128] | 32 | 964.73 | 1178.17 | -18.1% | 1127.44 | 1189.02 | -5.2% |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=128] | 64 | 978.84 | 1185.63 | -17.4% | 1147.25 | 1191.16 | -3.7% |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=128] | 128 | 1029.87 | 1205.03 | -14.5% | 1483.21 | 1210.77 | +22.5% |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=256] | 1 | 1880.87 | 2295.08 | -18.0% | 1946.04 | 2304.39 | -15.6% |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=256] | 8 | 1924.14 | 2390.56 | -19.5% | 1958.66 | 2393.60 | -18.2% |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=256] | 16 | 1919.97 | 2375.41 | -19.2% | 2008.43 | 2394.86 | -16.1% |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=256] | 32 | 1928.41 | 2402.23 | -19.7% | 2429.95 | 2407.08 | +0.9% |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=256] | 64 | 2071.36 | 2397.74 | -13.6% | 2569.51 | 2404.07 | +6.9% |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=256] | 128 | 2295.52 | 2462.10 | -6.8% | 3391.73 | 2472.79 | +37.2% |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=512] | 1 | 3764.82 | 4578.61 | -17.8% | 3895.17 | 4584.44 | -15.0% |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=512] | 8 | 3849.12 | 4770.24 | -19.3% | 3917.72 | 4799.37 | -18.4% |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=512] | 16 | 3841.42 | 4800.30 | -20.0% | 4365.30 | 4821.77 | -9.5% |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=512] | 32 | 3901.57 | 4812.40 | -18.9% | 5216.94 | 4820.47 | +8.2% |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=512] | 64 | 5008.24 | 4827.12 | +3.8% | 6261.61 | 4829.58 | +29.7% |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=512] | 128 | 6382.43 | 5903.98 | +8.1% | 9166.53 | 5908.55 | +55.1% |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=128] | 1 | 942.94 | 1131.33 | -16.7% | 975.53 | 1143.93 | -14.7% |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=128] | 8 | 965.75 | 1197.03 | -19.3% | 983.44 | 1200.73 | -18.1% |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=128] | 16 | 964.10 | 1190.25 | -19.0% | 996.38 | 1196.75 | -16.7% |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=128] | 32 | 981.28 | 1204.54 | -18.5% | 1152.54 | 1205.26 | -4.4% |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=128] | 64 | 1035.41 | 1245.59 | -16.9% | 1394.82 | 1247.81 | +11.8% |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=128] | 128 | 1304.57 | 1375.02 | -5.1% | 1692.10 | 1375.60 | +23.0% |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=256] | 1 | 1882.23 | 2278.87 | -17.4% | 1947.41 | 2279.98 | -14.6% |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=256] | 8 | 1925.43 | 2421.52 | -20.5% | 1960.38 | 2426.44 | -19.2% |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=256] | 16 | 1920.84 | 2397.52 | -19.9% | 2046.78 | 2421.96 | -15.5% |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=256] | 32 | 1952.56 | 2430.00 | -19.6% | 2470.48 | 2436.03 | +1.4% |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=256] | 64 | 2156.14 | 2446.89 | -11.9% | 2935.00 | 2468.30 | +18.9% |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=256] | 128 | 2904.95 | 2936.64 | -1.1% | 3782.89 | 2938.37 | +28.7% |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=512] | 1 | 3777.11 | 4501.20 | -16.1% | 3907.46 | 4503.90 | -13.2% |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=512] | 8 | 3850.41 | 4657.43 | -17.3% | 3921.42 | 4696.65 | -16.5% |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=512] | 16 | 3842.23 | 4726.86 | -18.7% | 4422.22 | 4736.12 | -6.6% |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=512] | 32 | 3959.22 | 4748.49 | -16.6% | 5362.68 | 4757.52 | +12.7% |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=512] | 64 | 5153.31 | 4922.22 | +4.7% | 6970.07 | 4938.20 | +41.1% |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=512] | 128 | 7383.85 | 7223.85 | +2.2% | 9914.91 | 7231.60 | +37.1% |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=128] | 1 | 942.85 | 1130.62 | -16.6% | 975.44 | 1136.73 | -14.2% |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=128] | 8 | 973.60 | 1189.82 | -18.2% | 992.08 | 1191.82 | -16.8% |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=128] | 16 | 991.26 | 1211.67 | -18.2% | 1025.18 | 1216.31 | -15.7% |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=128] | 32 | 1037.64 | 1262.47 | -17.8% | 1395.49 | 1269.94 | +9.9% |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=128] | 64 | 1307.69 | 1384.94 | -5.6% | 1612.33 | 1390.19 | +16.0% |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=128] | 128 | 1775.39 | 2404.28 | -26.2% | 2423.61 | 2405.57 | +0.7% |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=256] | 1 | 1882.14 | 2224.97 | -15.4% | 1947.32 | 2245.67 | -13.3% |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=256] | 8 | 1933.36 | 2372.91 | -18.5% | 1969.16 | 2393.55 | -17.7% |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=256] | 16 | 1949.03 | 2350.73 | -17.1% | 2078.00 | 2374.58 | -12.5% |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=256] | 32 | 2049.36 | 2428.75 | -15.6% | 2799.05 | 2447.55 | +14.4% |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=256] | 64 | 2674.42 | 2547.28 | +5.0% | 3313.35 | 2561.26 | +29.4% |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=256] | 128 | 3454.07 | 4785.64 | -27.8% | 5006.95 | 4793.59 | +4.5% |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=512] | 1 | 3777.02 | 4569.84 | -17.3% | 3907.37 | 4607.62 | -15.2% |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=512] | 8 | 3859.03 | 4833.29 | -20.2% | 3931.01 | 4854.14 | -19.0% |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=512] | 16 | 3871.33 | 4852.99 | -20.2% | 4455.49 | 4858.14 | -8.3% |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=512] | 32 | 4377.47 | 4894.18 | -10.6% | 5991.87 | 4910.26 | +22.0% |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=512] | 64 | 6010.09 | 5602.96 | +7.3% | 7669.92 | 5609.06 | +36.7% |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=512] | 128 | 8324.65 | 10759.78 | -22.6% | 12124.07 | 10779.09 | +12.5% |
| google/mobilenet_v2_1.0_224 [resolution=128] | 1 | — | 6.71 | — | — | 6.72 | — |
| google/mobilenet_v2_1.0_224 [resolution=128] | 8 | — | 6.73 | — | — | 6.76 | — |
| google/mobilenet_v2_1.0_224 [resolution=128] | 16 | — | 6.76 | — | — | 6.78 | — |
| google/mobilenet_v2_1.0_224 [resolution=128] | 32 | — | 6.80 | — | — | 6.85 | — |
| google/mobilenet_v2_1.0_224 [resolution=128] | 64 | — | 6.82 | — | — | 6.98 | — |
| google/mobilenet_v2_1.0_224 [resolution=128] | 128 | — | 16.94 | — | — | 16.99 | — |
| google/mobilenet_v2_1.0_224 [resolution=224] | 1 | — | 6.92 | — | — | 6.98 | — |
| google/mobilenet_v2_1.0_224 [resolution=224] | 8 | — | 6.83 | — | — | 6.88 | — |
| google/mobilenet_v2_1.0_224 [resolution=224] | 16 | — | 6.87 | — | — | 6.90 | — |
| google/mobilenet_v2_1.0_224 [resolution=224] | 32 | — | 11.05 | — | — | 11.12 | — |
| google/mobilenet_v2_1.0_224 [resolution=224] | 64 | — | 26.16 | — | — | 26.25 | — |
| google/mobilenet_v2_1.0_224 [resolution=224] | 128 | — | 59.60 | — | — | 59.70 | — |
| google/mobilenet_v2_1.0_224 [resolution=256] | 1 | — | 6.79 | — | — | 6.81 | — |
| google/mobilenet_v2_1.0_224 [resolution=256] | 8 | — | 6.80 | — | — | 6.85 | — |
| google/mobilenet_v2_1.0_224 [resolution=256] | 16 | — | 6.65 | — | — | 6.67 | — |
| google/mobilenet_v2_1.0_224 [resolution=256] | 32 | — | 15.33 | — | — | 15.35 | — |
| google/mobilenet_v2_1.0_224 [resolution=256] | 64 | — | 34.59 | — | — | 34.70 | — |
| google/mobilenet_v2_1.0_224 [resolution=256] | 128 | — | 80.60 | — | — | 80.69 | — |
| google/mobilenet_v2_1.0_224 [resolution=512] | 1 | — | 6.80 | — | — | 6.84 | — |
| google/mobilenet_v2_1.0_224 [resolution=512] | 8 | — | 14.85 | — | — | 14.92 | — |
| google/mobilenet_v2_1.0_224 [resolution=512] | 16 | — | 33.62 | — | — | 33.63 | — |
| google/mobilenet_v2_1.0_224 [resolution=512] | 32 | — | 78.52 | — | — | 78.83 | — |
| google/mobilenet_v2_1.0_224 [resolution=512] | 64 | — | 169.88 | — | — | 169.91 | — |
| google/mobilenet_v2_1.0_224 [resolution=512] | 128 | — | 346.24 | — | — | 346.50 | — |
| google/vit-large-patch16-224 | 1 | 10.58 | 9.35 | +13.2% | 13.20 | 9.37 | +40.8% |
| google/vit-large-patch16-224 | 8 | 25.61 | 28.08 | -8.8% | 31.94 | 28.30 | +12.9% |
| google/vit-large-patch16-224 | 16 | 51.97 | 56.57 | -8.1% | 64.82 | 56.77 | +14.2% |
| google/vit-large-patch16-224 | 32 | 102.72 | 116.80 | -12.1% | 128.10 | 117.71 | +8.8% |
| google/vit-large-patch16-224 | 64 | 217.64 | 239.08 | -9.0% | 271.42 | 239.65 | +13.3% |
| google/vit-large-patch16-224 | 128 | 451.64 | 486.65 | -7.2% | 563.24 | 495.26 | +13.7% |
| microsoft/resnet-18 [resolution=128] | 1 | 1.77 | 2.49 | -28.8% | 2.21 | 2.52 | -12.3% |
| microsoft/resnet-18 [resolution=128] | 8 | 1.77 | 2.51 | -29.4% | 2.21 | 2.61 | -15.1% |
| microsoft/resnet-18 [resolution=128] | 16 | 1.77 | 2.51 | -29.3% | 2.21 | 2.51 | -11.9% |
| microsoft/resnet-18 [resolution=128] | 32 | 2.13 | 2.45 | -13.2% | 3.02 | 2.46 | +22.8% |
| microsoft/resnet-18 [resolution=128] | 64 | 4.03 | 4.79 | -15.9% | 5.68 | 4.79 | +18.4% |
| microsoft/resnet-18 [resolution=128] | 128 | 9.25 | 9.52 | -2.9% | 12.71 | 9.57 | +32.7% |
| microsoft/resnet-18 [resolution=224] | 1 | 1.78 | 2.51 | -29.2% | 2.21 | 2.59 | -14.4% |
| microsoft/resnet-18 [resolution=224] | 8 | 1.83 | 2.48 | -26.3% | 2.51 | 2.52 | -0.4% |
| microsoft/resnet-18 [resolution=224] | 16 | 3.06 | 3.31 | -7.6% | 4.33 | 3.32 | +30.6% |
| microsoft/resnet-18 [resolution=224] | 32 | 6.17 | 7.12 | -13.4% | 8.52 | 7.17 | +18.8% |
| microsoft/resnet-18 [resolution=224] | 64 | 13.90 | 14.40 | -3.5% | 18.83 | 14.52 | +29.7% |
| microsoft/resnet-18 [resolution=224] | 128 | 31.43 | 33.12 | -5.1% | 41.90 | 33.36 | +25.6% |
| microsoft/resnet-18 [resolution=256] | 1 | 1.77 | 2.47 | -28.1% | 2.21 | 2.50 | -11.6% |
| microsoft/resnet-18 [resolution=256] | 8 | 2.11 | 2.47 | -14.7% | 2.95 | 2.48 | +18.8% |
| microsoft/resnet-18 [resolution=256] | 16 | 3.96 | 4.54 | -12.6% | 5.53 | 4.55 | +21.5% |
| microsoft/resnet-18 [resolution=256] | 32 | 8.72 | 9.32 | -6.4% | 11.48 | 9.34 | +22.8% |
| microsoft/resnet-18 [resolution=256] | 64 | 19.37 | 21.00 | -7.8% | 24.77 | 21.12 | +17.3% |
| microsoft/resnet-18 [resolution=256] | 128 | 42.45 | 44.31 | -4.2% | 55.16 | 44.45 | +24.1% |
| microsoft/resnet-18 [resolution=512] | 1 | 1.77 | 2.48 | -28.4% | 2.21 | 2.51 | -11.8% |
| microsoft/resnet-18 [resolution=512] | 8 | 8.65 | 9.01 | -4.0% | 11.28 | 9.11 | +23.8% |
| microsoft/resnet-18 [resolution=512] | 16 | 19.22 | 19.98 | -3.8% | 24.50 | 20.00 | +22.5% |
| microsoft/resnet-18 [resolution=512] | 32 | 42.05 | 44.25 | -5.0% | 52.54 | 44.56 | +17.9% |
| microsoft/resnet-18 [resolution=512] | 64 | 88.50 | 91.33 | -3.1% | 110.37 | 91.63 | +20.4% |
| microsoft/resnet-18 [resolution=512] | 128 | 184.18 | 185.97 | -1.0% | 229.69 | 186.49 | +23.2% |
| microsoft/resnet-50 [resolution=128] | 1 | 4.51 | 5.96 | -24.3% | 5.63 | 5.98 | -6.0% |
| microsoft/resnet-50 [resolution=128] | 8 | 4.51 | 5.80 | -22.2% | 5.63 | 5.93 | -5.1% |
| microsoft/resnet-50 [resolution=128] | 16 | 4.51 | 5.79 | -22.0% | 5.63 | 5.82 | -3.3% |
| microsoft/resnet-50 [resolution=128] | 32 | 5.24 | 6.77 | -22.5% | 8.08 | 6.83 | +18.3% |
| microsoft/resnet-50 [resolution=128] | 64 | 11.64 | 14.14 | -17.6% | 16.46 | 14.23 | +15.6% |
| microsoft/resnet-50 [resolution=128] | 128 | 28.10 | 31.85 | -11.8% | 38.37 | 32.20 | +19.2% |
| microsoft/resnet-50 [resolution=224] | 1 | 4.52 | 5.89 | -23.3% | 5.63 | 5.92 | -4.9% |
| microsoft/resnet-50 [resolution=224] | 8 | 4.51 | 5.72 | -21.1% | 6.43 | 5.85 | +9.9% |
| microsoft/resnet-50 [resolution=224] | 16 | 8.05 | 9.43 | -14.5% | 11.96 | 9.46 | +26.4% |
| microsoft/resnet-50 [resolution=224] | 32 | 19.33 | 22.10 | -12.5% | 26.63 | 22.20 | +20.0% |
| microsoft/resnet-50 [resolution=224] | 64 | 44.91 | 47.87 | -6.2% | 59.70 | 47.93 | +24.6% |
| microsoft/resnet-50 [resolution=224] | 128 | 99.07 | 105.47 | -6.1% | 129.98 | 105.96 | +22.7% |
| microsoft/resnet-50 [resolution=256] | 1 | 4.52 | 5.76 | -21.5% | 5.63 | 5.80 | -2.8% |
| microsoft/resnet-50 [resolution=256] | 8 | 5.10 | 5.96 | -14.5% | 7.80 | 6.04 | +29.1% |
| microsoft/resnet-50 [resolution=256] | 16 | 11.25 | 12.95 | -13.2% | 15.98 | 13.08 | +22.2% |
| microsoft/resnet-50 [resolution=256] | 32 | 27.48 | 29.93 | -8.2% | 36.31 | 30.00 | +21.0% |
| microsoft/resnet-50 [resolution=256] | 64 | 62.04 | 65.40 | -5.1% | 79.53 | 65.61 | +21.2% |
| microsoft/resnet-50 [resolution=256] | 128 | 132.02 | 138.78 | -4.9% | 171.62 | 138.93 | +23.5% |
| microsoft/resnet-50 [resolution=512] | 1 | 4.52 | 5.52 | -18.2% | 5.63 | 5.54 | +1.6% |
| microsoft/resnet-50 [resolution=512] | 8 | 26.99 | 29.19 | -7.5% | 35.97 | 29.37 | +22.5% |
| microsoft/resnet-50 [resolution=512] | 16 | 61.33 | 64.52 | -4.9% | 78.91 | 64.88 | +21.6% |
| microsoft/resnet-50 [resolution=512] | 32 | 131.28 | 137.25 | -4.3% | 166.94 | 137.67 | +21.3% |
| microsoft/resnet-50 [resolution=512] | 64 | 271.91 | 279.84 | -2.8% | 341.63 | 280.22 | +21.9% |
| microsoft/resnet-50 [resolution=512] | 128 | 552.51 | 560.36 | -1.4% | 702.34 | 560.83 | +25.2% |
| openai-community/gpt2 [max_new_tokens=128, seq_len=128] | 1 | 760.73 | 778.06 | -2.2% | 837.33 | 781.41 | +7.2% |
| openai-community/gpt2 [max_new_tokens=128, seq_len=128] | 8 | 776.11 | 813.85 | -4.6% | 826.30 | 820.14 | +0.8% |
| openai-community/gpt2 [max_new_tokens=128, seq_len=128] | 16 | 780.70 | 821.83 | -5.0% | 892.58 | 829.08 | +7.7% |
| openai-community/gpt2 [max_new_tokens=128, seq_len=128] | 32 | 919.93 | 844.26 | +9.0% | 1062.22 | 845.55 | +25.6% |
| openai-community/gpt2 [max_new_tokens=128, seq_len=128] | 64 | 1195.67 | 1311.76 | -8.9% | 1721.47 | 1312.95 | +31.1% |
| openai-community/gpt2 [max_new_tokens=128, seq_len=128] | 128 | 2342.81 | 2548.55 | -8.1% | 2991.03 | 2553.10 | +17.2% |
| openai-community/gpt2 [max_new_tokens=128, seq_len=256] | 1 | 762.87 | 788.99 | -3.3% | 839.56 | 792.60 | +5.9% |
| openai-community/gpt2 [max_new_tokens=128, seq_len=256] | 8 | 781.35 | 833.90 | -6.3% | 835.70 | 837.40 | -0.2% |
| openai-community/gpt2 [max_new_tokens=128, seq_len=256] | 16 | 810.44 | 847.51 | -4.4% | 1051.72 | 858.37 | +22.5% |
| openai-community/gpt2 [max_new_tokens=128, seq_len=256] | 32 | 1238.16 | 1092.93 | +13.3% | 1552.81 | 1094.71 | +41.8% |
| openai-community/gpt2 [max_new_tokens=128, seq_len=256] | 64 | 2025.46 | 2093.93 | -3.3% | 2855.87 | 2096.03 | +36.3% |
| openai-community/gpt2 [max_new_tokens=128, seq_len=256] | 128 | 3967.39 | 4058.69 | -2.2% | 4842.28 | 4062.01 | +19.2% |
| openai-community/gpt2 [max_new_tokens=128, seq_len=512] | 1 | 6.56 | 784.22 | — | 8.47 | 787.77 | — |
| openai-community/gpt2 [max_new_tokens=128, seq_len=512] | 8 | 37.72 | 832.80 | — | 47.04 | 842.07 | — |
| openai-community/gpt2 [max_new_tokens=128, seq_len=512] | 16 | 82.95 | 1005.15 | — | 103.44 | 1007.37 | — |
| openai-community/gpt2 [max_new_tokens=128, seq_len=512] | 32 | 173.20 | 1892.69 | — | 216.00 | 1897.64 | — |
| openai-community/gpt2 [max_new_tokens=128, seq_len=512] | 64 | 362.34 | 3622.00 | — | 451.87 | 3632.96 | — |
| openai-community/gpt2 [max_new_tokens=128, seq_len=512] | 128 | 767.26 | 7037.92 | — | 956.85 | 7043.02 | — |
| openai-community/gpt2 [max_new_tokens=256, seq_len=128] | 1 | 1522.99 | 1563.93 | -2.6% | 1676.21 | 1568.75 | +6.9% |
| openai-community/gpt2 [max_new_tokens=256, seq_len=128] | 8 | 1552.22 | 1606.95 | -3.4% | 1655.67 | 1616.26 | +2.4% |
| openai-community/gpt2 [max_new_tokens=256, seq_len=128] | 16 | 1561.29 | 1621.05 | -3.7% | 1908.87 | 1621.60 | +17.7% |
| openai-community/gpt2 [max_new_tokens=256, seq_len=128] | 32 | 2072.04 | 1832.71 | +13.1% | 2525.77 | 1843.02 | +37.0% |
| openai-community/gpt2 [max_new_tokens=256, seq_len=128] | 64 | 3037.15 | 3156.48 | -3.8% | 4393.79 | 3165.70 | +38.8% |
| openai-community/gpt2 [max_new_tokens=256, seq_len=128] | 128 | 5933.44 | 6036.93 | -1.7% | 7453.88 | 6042.32 | +23.4% |
| openai-community/gpt2 [max_new_tokens=256, seq_len=256] | 1 | 1527.15 | 1568.09 | -2.6% | 1680.47 | 1572.34 | +6.9% |
| openai-community/gpt2 [max_new_tokens=256, seq_len=256] | 8 | 1559.37 | 1618.79 | -3.7% | 1670.07 | 1621.24 | +3.0% |
| openai-community/gpt2 [max_new_tokens=256, seq_len=256] | 16 | 1596.08 | 1638.09 | -2.6% | 2197.10 | 1645.77 | +33.5% |
| openai-community/gpt2 [max_new_tokens=256, seq_len=256] | 32 | 2644.30 | 2401.67 | +10.1% | 3445.89 | 2405.32 | +43.3% |
| openai-community/gpt2 [max_new_tokens=256, seq_len=256] | 64 | 4575.22 | 4676.99 | -2.2% | 6545.43 | 4680.99 | +39.8% |
| openai-community/gpt2 [max_new_tokens=256, seq_len=256] | 128 | 8955.61 | 9008.00 | -0.6% | 10928.70 | 9038.83 | +20.9% |
| openai-community/gpt2 [max_new_tokens=256, seq_len=512] | 1 | 6.56 | 1537.97 | — | 8.47 | 1554.35 | — |
| openai-community/gpt2 [max_new_tokens=256, seq_len=512] | 8 | 37.72 | 1627.23 | — | 47.04 | 1637.74 | — |
| openai-community/gpt2 [max_new_tokens=256, seq_len=512] | 16 | 82.95 | 2055.77 | — | 103.44 | 2064.20 | — |
| openai-community/gpt2 [max_new_tokens=256, seq_len=512] | 32 | 173.20 | 3843.66 | — | 216.00 | 3857.10 | — |
| openai-community/gpt2 [max_new_tokens=256, seq_len=512] | 64 | 362.34 | 7343.15 | — | 451.87 | 7380.98 | — |
| openai-community/gpt2 [max_new_tokens=256, seq_len=512] | 128 | 767.26 | 14580.36 | — | 956.85 | 14621.25 | — |
| openai-community/gpt2 [max_new_tokens=512, seq_len=128] | 1 | 5.48 | 3143.25 | — | 7.10 | 3160.40 | — |
| openai-community/gpt2 [max_new_tokens=512, seq_len=128] | 8 | 7.92 | 3234.92 | — | 10.50 | 3240.33 | — |
| openai-community/gpt2 [max_new_tokens=512, seq_len=128] | 16 | 14.13 | 3324.27 | — | 18.99 | 3345.84 | — |
| openai-community/gpt2 [max_new_tokens=512, seq_len=128] | 32 | 34.79 | 4844.33 | — | 44.13 | 4849.76 | — |
| openai-community/gpt2 [max_new_tokens=512, seq_len=128] | 64 | 79.04 | 8983.30 | — | 98.57 | 8989.52 | — |
| openai-community/gpt2 [max_new_tokens=512, seq_len=128] | 128 | 164.56 | 17304.76 | — | 205.22 | 17321.95 | — |
| openai-community/gpt2 [max_new_tokens=512, seq_len=256] | 1 | 5.78 | 3057.80 | — | 7.28 | 3089.80 | — |
| openai-community/gpt2 [max_new_tokens=512, seq_len=256] | 8 | 14.62 | 3159.44 | — | 19.28 | 3172.56 | — |
| openai-community/gpt2 [max_new_tokens=512, seq_len=256] | 16 | 36.37 | 3572.90 | — | 45.36 | 3587.05 | — |
| openai-community/gpt2 [max_new_tokens=512, seq_len=256] | 32 | 80.37 | 6128.63 | — | 100.23 | 6130.26 | — |
| openai-community/gpt2 [max_new_tokens=512, seq_len=256] | 64 | 166.75 | 11745.86 | — | 207.96 | 11756.16 | — |
| openai-community/gpt2 [max_new_tokens=512, seq_len=256] | 128 | 346.57 | 22782.22 | — | 432.20 | 22786.00 | — |
| openai-community/gpt2 [max_new_tokens=512, seq_len=512] | 1 | 6.56 | 3123.33 | — | 8.47 | 3128.50 | — |
| openai-community/gpt2 [max_new_tokens=512, seq_len=512] | 8 | 37.72 | 3241.91 | — | 47.04 | 3244.56 | — |
| openai-community/gpt2 [max_new_tokens=512, seq_len=512] | 16 | 82.95 | 4706.64 | — | 103.44 | 4709.76 | — |
| openai-community/gpt2 [max_new_tokens=512, seq_len=512] | 32 | 173.20 | 8968.98 | — | 216.00 | 8988.77 | — |
| openai-community/gpt2 [max_new_tokens=512, seq_len=512] | 64 | 362.34 | 17169.34 | — | 451.87 | 17212.86 | — |
| openai-community/gpt2 [max_new_tokens=512, seq_len=512] | 128 | 767.26 | 33452.19 | — | 956.85 | 33485.08 | — |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=128] | 1 | 1080.90 | 1423.96 | -24.1% | 1184.62 | 1433.01 | -17.3% |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=128] | 8 | 1116.32 | 1497.59 | -25.5% | 1520.81 | 1500.40 | +1.4% |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=128] | 16 | 1257.81 | 1520.33 | -17.3% | 1863.74 | 1521.94 | +22.5% |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=128] | 32 | 1735.14 | 1885.66 | -8.0% | 2313.52 | 1887.28 | +22.6% |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=128] | 64 | 2721.79 | 3397.44 | -19.9% | 4043.77 | 3400.67 | +18.9% |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=128] | 128 | 6216.67 | 6488.45 | -4.2% | 7736.75 | 6490.88 | +19.2% |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=256] | 1 | 1082.77 | 1441.30 | -24.9% | 1198.49 | 1456.28 | -17.7% |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=256] | 8 | 1171.89 | 1525.69 | -23.2% | 1633.57 | 1544.65 | +5.8% |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=256] | 16 | 1482.11 | 1680.28 | -11.8% | 2464.94 | 1683.97 | +46.4% |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=256] | 32 | 2835.74 | 2871.39 | -1.2% | 3744.97 | 2875.18 | +30.3% |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=256] | 64 | 5038.76 | 5471.84 | -7.9% | 6943.19 | 5478.83 | +26.7% |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=256] | 128 | 10395.48 | 10402.84 | -0.1% | 12556.09 | 10440.49 | +20.3% |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=512] | 1 | 13.71 | 1434.09 | — | 17.24 | 1446.22 | — |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=512] | 8 | 119.84 | 1597.50 | — | 149.46 | 1600.82 | — |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=512] | 16 | 254.66 | 2602.61 | — | 317.59 | 2605.45 | — |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=512] | 32 | 532.31 | 4932.92 | — | 663.85 | 4937.57 | — |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=512] | 64 | 1079.99 | 9362.04 | — | 1346.85 | 9370.57 | — |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=128] | 1 | 2162.46 | 2910.97 | -25.7% | 2381.49 | 2914.36 | -18.3% |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=128] | 8 | 2266.58 | 2982.97 | -24.0% | 3130.29 | 2995.14 | +4.5% |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=128] | 16 | 2637.65 | 3084.42 | -14.5% | 4225.23 | 3102.29 | +36.2% |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=128] | 32 | 4342.73 | 4508.31 | -3.7% | 5827.73 | 4514.66 | +29.1% |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=128] | 64 | 7278.92 | 8236.88 | -11.6% | 10513.03 | 8283.96 | +26.9% |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=128] | 128 | 15651.55 | 15863.73 | -1.3% | 19331.22 | 15877.55 | +21.8% |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=256] | 1 | 2166.08 | 2881.34 | -24.8% | 2408.95 | 2901.11 | -17.0% |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=256] | 8 | 2361.03 | 2949.30 | -19.9% | 3333.78 | 2965.40 | +12.4% |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=256] | 16 | 3000.17 | 3613.02 | -17.0% | 5342.27 | 3617.87 | +47.7% |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=256] | 32 | 6385.02 | 6384.32 | +0.0% | 8533.62 | 6394.37 | +33.5% |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=256] | 64 | 11616.86 | 12062.39 | -3.7% | 16023.25 | 12064.55 | +32.8% |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=256] | 128 | 23434.93 | 23222.46 | +0.9% | 28394.24 | 23225.84 | +22.3% |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=512] | 1 | 13.71 | 2824.68 | — | 17.24 | 2828.06 | — |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=512] | 8 | 119.84 | 3251.93 | — | 149.46 | 3257.68 | — |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=512] | 16 | 254.66 | 5435.94 | — | 317.59 | 5436.47 | — |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=512] | 32 | 532.31 | 10235.01 | — | 663.85 | 10238.41 | — |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=512] | 64 | 1079.99 | 19433.09 | — | 1346.85 | 19460.18 | — |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=128] | 1 | 9.45 | 5585.98 | — | 11.78 | 5683.02 | — |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=128] | 8 | 21.58 | 5825.45 | — | 28.59 | 5886.95 | — |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=128] | 16 | 46.94 | 7399.75 | — | 60.66 | 7400.57 | — |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=128] | 32 | 114.20 | 12405.65 | — | 142.41 | 12432.74 | — |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=128] | 64 | 245.72 | 23064.58 | — | 306.43 | 23218.34 | — |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=128] | 128 | 503.90 | 44945.35 | — | 628.41 | 44954.58 | — |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=256] | 1 | 10.57 | 5700.12 | — | 13.18 | 5711.29 | — |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=256] | 8 | 48.16 | 6091.55 | — | 61.40 | 6110.97 | — |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=256] | 16 | 116.15 | 8800.23 | — | 144.85 | 8804.49 | — |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=256] | 32 | 247.91 | 16120.83 | — | 309.16 | 16129.61 | — |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=256] | 64 | 510.23 | 30388.05 | — | 636.31 | 30406.86 | — |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=256] | 128 | 1045.04 | 58949.71 | — | 1303.27 | 58963.30 | — |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=512] | 1 | 13.71 | 5771.34 | — | 17.24 | 5800.44 | — |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=512] | 8 | 119.84 | 7175.51 | — | 149.46 | 7184.60 | — |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=512] | 16 | 254.66 | 12552.11 | — | 317.59 | 12562.61 | — |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=512] | 32 | 532.31 | 23420.00 | — | 663.85 | 23439.17 | — |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=512] | 64 | 1079.99 | 44678.16 | — | 1346.85 | 44700.11 | — |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=128] | 1 | 2152.84 | 2857.64 | -24.7% | 2294.63 | 2881.20 | -20.4% |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=128] | 8 | 2208.99 | 3165.72 | -30.2% | 3403.37 | 3170.06 | +7.4% |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=128] | 16 | 2907.83 | 4228.48 | -31.2% | 3875.83 | 4229.99 | -8.4% |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=128] | 32 | 3917.50 | 6500.09 | -39.7% | 6792.78 | 6502.13 | +4.5% |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=128] | 64 | 9300.11 | 11047.95 | -15.8% | 12097.24 | 11053.21 | +9.4% |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=256] | 1 | 2143.79 | 2838.49 | -24.5% | 2285.69 | 2842.53 | -19.6% |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=256] | 8 | 2412.03 | 3866.78 | -37.6% | 4113.30 | 3867.59 | +6.4% |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=256] | 16 | 4492.86 | 5693.24 | -21.1% | 6087.95 | 5697.66 | +6.9% |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=256] | 32 | 7460.80 | 9620.01 | -22.4% | 11379.53 | 9629.89 | +18.2% |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=256] | 64 | 15922.06 | 17244.24 | -7.7% | 19731.98 | 17250.87 | +14.4% |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=512] | 1 | 51.37 | 2790.32 | — | 64.07 | 2801.58 | — |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=512] | 8 | 464.91 | 5319.76 | — | 579.79 | 5326.66 | — |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=512] | 16 | 966.02 | 8871.10 | — | 1204.72 | 8874.59 | — |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=512] | 32 | 2000.52 | 15836.55 | — | 2494.85 | 15853.60 | — |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=128] | 1 | 4307.10 | 5596.37 | -23.0% | 4590.63 | 5641.21 | -18.6% |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=128] | 8 | 4496.52 | 6837.49 | -34.2% | 7373.97 | 6839.71 | +7.8% |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=128] | 16 | 7068.58 | 9499.46 | -25.6% | 9621.19 | 9501.85 | +1.3% |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=128] | 32 | 10656.95 | 15174.02 | -29.8% | 17463.36 | 15182.85 | +15.0% |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=128] | 64 | 23745.66 | 26484.53 | -10.3% | 30376.05 | 26495.03 | +14.6% |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=256] | 1 | 4288.75 | 5697.81 | -24.7% | 4572.39 | 5714.76 | -20.0% |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=256] | 8 | 4787.64 | 8144.37 | -41.2% | 8667.54 | 8147.49 | +6.4% |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=256] | 16 | 9996.52 | 12208.24 | -18.1% | 13808.77 | 12242.53 | +12.8% |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=256] | 32 | 17274.69 | 20972.95 | -17.6% | 26185.38 | 20986.90 | +24.8% |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=512] | 1 | 51.37 | 5606.16 | — | 64.07 | 5676.42 | — |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=512] | 8 | 464.91 | 10863.40 | — | 579.79 | 10866.44 | — |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=512] | 16 | 966.02 | 18130.51 | — | 1204.72 | 18135.81 | — |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=512] | 32 | 2000.52 | 32554.12 | — | 2494.85 | 32557.17 | — |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=128] | 1 | 27.42 | 11002.18 | — | 37.05 | 11035.50 | — |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=128] | 8 | 86.99 | 16049.46 | — | 114.28 | 16053.63 | — |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=128] | 16 | 205.74 | 23975.48 | — | 259.80 | 23980.11 | — |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=128] | 32 | 447.32 | 40643.44 | — | 557.85 | 40650.78 | — |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=256] | 1 | 34.15 | 11252.66 | — | 42.59 | 11369.48 | — |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=256] | 8 | 209.19 | 18584.80 | — | 261.91 | 18589.51 | — |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=256] | 16 | 452.38 | 29406.54 | — | 564.16 | 29425.53 | — |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=256] | 32 | 936.74 | 51772.43 | — | 1168.20 | 51779.76 | — |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=512] | 1 | 51.37 | 11222.53 | — | 64.07 | 11233.23 | — |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=512] | 8 | 464.91 | 23830.21 | — | 579.79 | 23853.56 | — |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=512] | 16 | 966.02 | 40646.50 | — | 1204.72 | 40661.13 | — |

## 3. 구간별 비율 (predicted / measured)
| model | batch | h2d | compute | d2h | host_gap (실측) | sync_ms (예측) | 비율 | 비고 |
|---|---|---|---|---|---|---|---|---|
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=128] | 1 | 0.032 | — | 0.044 | 0.04 | — | — |  |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=128] | 8 | 0.048 | — | 0.062 | 0.05 | — | — |  |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=128] | 16 | 0.072 | — | 0.082 | 0.04 | — | — |  |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=128] | 32 | 0.096 | — | 0.112 | 0.04 | — | — |  |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=128] | 64 | 0.189 | — | 0.181 | 0.04 | — | — |  |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=128] | 128 | 0.352 | — | 0.327 | 0.04 | — | — |  |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=256] | 1 | 0.038 | — | 0.047 | 0.04 | — | — |  |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=256] | 8 | 0.057 | — | 0.061 | 0.05 | — | — |  |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=256] | 16 | 0.115 | — | 0.079 | 0.03 | — | — |  |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=256] | 32 | 0.197 | — | 0.111 | 0.03 | — | — |  |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=256] | 64 | 0.343 | — | 0.182 | 0.03 | — | — |  |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=256] | 128 | 0.562 | — | 0.321 | 0.04 | — | — |  |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=512] | 1 | 0.034 | — | 0.045 | 0.05 | — | — |  |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=512] | 8 | 0.117 | — | 0.061 | 0.03 | — | — |  |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=512] | 16 | 0.197 | — | 0.080 | 0.03 | — | — |  |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=512] | 32 | 0.361 | — | 0.115 | 0.03 | — | — |  |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=512] | 64 | 0.561 | — | 0.179 | 0.02 | — | — |  |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=512] | 128 | 0.710 | — | 0.307 | 0.02 | — | — |  |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=128] | 1 | 0.037 | — | 0.049 | 0.03 | — | — |  |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=128] | 8 | 0.055 | — | 0.086 | 0.03 | — | — |  |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=128] | 16 | 0.069 | — | 0.112 | 0.04 | — | — |  |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=128] | 32 | 0.115 | — | 0.186 | 0.03 | — | — |  |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=128] | 64 | 0.199 | — | 0.332 | 0.05 | — | — |  |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=128] | 128 | 0.348 | — | 0.518 | -0.00 | — | — |  |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=256] | 1 | 0.039 | — | 0.048 | 0.04 | — | — |  |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=256] | 8 | 0.075 | — | 0.082 | 0.03 | — | — |  |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=256] | 16 | 0.117 | — | 0.116 | 0.03 | — | — |  |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=256] | 32 | 0.198 | — | 0.173 | 0.02 | — | — |  |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=256] | 64 | 0.359 | — | 0.323 | 0.01 | — | — |  |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=256] | 128 | 0.549 | — | 0.544 | -0.00 | — | — |  |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=512] | 1 | 0.043 | — | 0.047 | 0.03 | — | — |  |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=512] | 8 | 0.099 | — | 0.076 | 0.04 | — | — |  |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=512] | 16 | 0.196 | — | 0.108 | 0.03 | — | — |  |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=512] | 32 | 0.365 | — | 0.178 | 0.02 | — | — |  |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=512] | 64 | 0.545 | — | 0.319 | 0.02 | — | — |  |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=512] | 128 | 0.701 | — | 0.516 | -0.02 | — | — |  |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=128] | 1 | 0.035 | — | 0.049 | 0.04 | — | — |  |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=128] | 8 | 0.044 | — | 0.116 | 0.04 | — | — |  |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=128] | 16 | 0.071 | — | 0.181 | 0.03 | — | — |  |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=128] | 32 | 0.115 | — | 0.318 | 0.03 | — | — |  |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=128] | 64 | 0.195 | — | 0.540 | -0.01 | — | — |  |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=128] | 128 | 0.353 | — | 0.673 | -0.04 | — | — |  |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=256] | 1 | 0.039 | — | 0.053 | 0.02 | — | — |  |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=256] | 8 | 0.072 | — | 0.117 | 0.02 | — | — |  |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=256] | 16 | 0.111 | — | 0.183 | 0.02 | — | — |  |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=256] | 32 | 0.196 | — | 0.326 | 0.01 | — | — |  |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=256] | 64 | 0.362 | — | 0.537 | -0.02 | — | — |  |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=256] | 128 | 0.551 | — | 0.685 | -0.07 | — | — |  |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=512] | 1 | 0.043 | — | 0.050 | 0.02 | — | — |  |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=512] | 8 | 0.109 | — | 0.113 | 0.02 | — | — |  |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=512] | 16 | 0.191 | — | 0.181 | 0.01 | — | — |  |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=512] | 32 | 0.345 | — | 0.310 | 0.00 | — | — |  |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=512] | 64 | 0.535 | — | 0.502 | -0.03 | — | — |  |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=512] | 128 | 0.702 | — | 0.666 | -0.10 | — | — |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=128] | 1 | 0.037 | — | 0.047 | 0.04 | — | — |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=128] | 8 | 0.038 | — | 0.064 | 0.05 | — | — |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=128] | 16 | 0.071 | — | 0.084 | 0.05 | — | — |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=128] | 32 | 0.086 | — | 0.112 | 0.05 | — | — |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=128] | 64 | 0.192 | — | 0.181 | 0.03 | — | — |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=128] | 128 | 0.351 | — | 0.315 | 0.03 | — | — |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=256] | 1 | 0.038 | — | 0.047 | 0.04 | — | — |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=256] | 8 | 0.073 | — | 0.065 | 0.03 | — | — |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=256] | 16 | 0.113 | — | 0.082 | 0.03 | — | — |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=256] | 32 | 0.164 | — | 0.117 | 0.04 | — | — |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=256] | 64 | 0.361 | — | 0.176 | 0.03 | — | — |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=256] | 128 | 0.552 | — | 0.325 | 0.03 | — | — |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=512] | 1 | 0.038 | — | 0.047 | 0.04 | — | — |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=512] | 8 | 0.086 | — | 0.064 | 0.05 | — | — |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=512] | 16 | 0.149 | — | 0.077 | 0.05 | — | — |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=512] | 32 | 0.297 | — | 0.111 | 0.04 | — | — |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=512] | 64 | 0.560 | — | 0.177 | 0.02 | — | — |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=512] | 128 | 0.711 | — | 0.299 | 0.04 | — | — |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=128] | 1 | 0.028 | — | 0.048 | 0.05 | — | — |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=128] | 8 | 0.054 | — | 0.086 | 0.04 | — | — |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=128] | 16 | 0.073 | — | 0.119 | 0.03 | — | — |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=128] | 32 | 0.091 | — | 0.187 | 0.03 | — | — |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=128] | 64 | 0.198 | — | 0.324 | 0.03 | — | — |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=128] | 128 | 0.370 | — | 0.540 | 0.01 | — | — |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=256] | 1 | 0.037 | — | 0.048 | 0.03 | — | — |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=256] | 8 | 0.074 | — | 0.084 | 0.03 | — | — |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=256] | 16 | 0.113 | — | 0.114 | 0.03 | — | — |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=256] | 32 | 0.193 | — | 0.186 | 0.03 | — | — |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=256] | 64 | 0.355 | — | 0.323 | 0.02 | — | — |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=256] | 128 | 0.549 | — | 0.534 | 0.00 | — | — |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=512] | 1 | 0.042 | — | 0.049 | 0.03 | — | — |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=512] | 8 | 0.098 | — | 0.078 | 0.03 | — | — |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=512] | 16 | 0.190 | — | 0.112 | 0.03 | — | — |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=512] | 32 | 0.348 | — | 0.178 | 0.02 | — | — |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=512] | 64 | 0.552 | — | 0.315 | 0.01 | — | — |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=512] | 128 | 0.708 | — | 0.517 | -0.00 | — | — |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=128] | 1 | 0.036 | — | 0.051 | 0.03 | — | — |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=128] | 8 | 0.053 | — | 0.119 | 0.03 | — | — |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=128] | 16 | 0.070 | — | 0.186 | 0.02 | — | — |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=128] | 32 | 0.092 | — | 0.326 | 0.02 | — | — |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=128] | 64 | 0.194 | — | 0.535 | 0.02 | — | — |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=128] | 128 | 0.349 | — | 0.666 | -0.02 | — | — |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=256] | 1 | 0.037 | — | 0.052 | 0.04 | — | — |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=256] | 8 | 0.070 | — | 0.113 | 0.04 | — | — |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=256] | 16 | 0.113 | — | 0.182 | 0.02 | — | — |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=256] | 32 | 0.188 | — | 0.305 | 0.01 | — | — |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=256] | 64 | 0.355 | — | 0.517 | -0.01 | — | — |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=256] | 128 | 0.551 | — | 0.682 | -0.07 | — | — |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=512] | 1 | 0.043 | — | 0.053 | 0.03 | — | — |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=512] | 8 | 0.115 | — | 0.114 | 0.02 | — | — |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=512] | 16 | 0.182 | — | 0.189 | 0.01 | — | — |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=512] | 32 | 0.356 | — | 0.320 | 0.00 | — | — |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=512] | 64 | 0.560 | — | 0.547 | -0.03 | — | — |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=512] | 128 | 0.704 | — | 0.674 | -0.07 | — | — |  |
| facebook/opt-125m [max_new_tokens=128, seq_len=128] | 1 | 0.032 | — | 0.048 | 0.05 | — | — |  |
| facebook/opt-125m [max_new_tokens=128, seq_len=128] | 8 | 0.040 | — | 0.066 | 0.05 | — | — |  |
| facebook/opt-125m [max_new_tokens=128, seq_len=128] | 16 | 0.072 | — | 0.084 | 0.04 | — | — |  |
| facebook/opt-125m [max_new_tokens=128, seq_len=128] | 32 | 0.112 | — | 0.112 | 0.04 | — | — |  |
| facebook/opt-125m [max_new_tokens=128, seq_len=128] | 64 | 0.202 | — | 0.199 | 0.04 | — | — |  |
| facebook/opt-125m [max_new_tokens=128, seq_len=128] | 128 | 0.347 | — | 0.339 | 0.04 | — | — |  |
| facebook/opt-125m [max_new_tokens=128, seq_len=256] | 1 | 0.031 | — | 0.046 | 0.05 | — | — |  |
| facebook/opt-125m [max_new_tokens=128, seq_len=256] | 8 | 0.076 | — | 0.067 | 0.04 | — | — |  |
| facebook/opt-125m [max_new_tokens=128, seq_len=256] | 16 | 0.093 | — | 0.086 | 0.04 | — | — |  |
| facebook/opt-125m [max_new_tokens=128, seq_len=256] | 32 | 0.148 | — | 0.116 | 0.05 | — | — |  |
| facebook/opt-125m [max_new_tokens=128, seq_len=256] | 64 | 0.261 | — | 0.199 | 0.05 | — | — |  |
| facebook/opt-125m [max_new_tokens=128, seq_len=256] | 128 | 0.572 | — | 0.336 | 0.04 | — | — |  |
| facebook/opt-125m [max_new_tokens=128, seq_len=512] | 1 | 0.032 | — | 0.048 | 0.05 | — | — |  |
| facebook/opt-125m [max_new_tokens=128, seq_len=512] | 8 | 0.117 | — | 0.066 | 0.04 | — | — |  |
| facebook/opt-125m [max_new_tokens=128, seq_len=512] | 16 | 0.148 | — | 0.088 | 0.05 | — | — |  |
| facebook/opt-125m [max_new_tokens=128, seq_len=512] | 32 | 0.373 | — | 0.126 | 0.04 | — | — |  |
| facebook/opt-125m [max_new_tokens=128, seq_len=512] | 64 | 0.572 | — | 0.203 | 0.03 | — | — |  |
| facebook/opt-125m [max_new_tokens=128, seq_len=512] | 128 | 0.717 | — | 0.353 | 0.04 | — | — |  |
| facebook/opt-125m [max_new_tokens=256, seq_len=128] | 1 | 0.038 | — | 0.050 | 0.04 | — | — |  |
| facebook/opt-125m [max_new_tokens=256, seq_len=128] | 8 | 0.056 | — | 0.088 | 0.04 | — | — |  |
| facebook/opt-125m [max_new_tokens=256, seq_len=128] | 16 | 0.074 | — | 0.126 | 0.04 | — | — |  |
| facebook/opt-125m [max_new_tokens=256, seq_len=128] | 32 | 0.108 | — | 0.187 | 0.04 | — | — |  |
| facebook/opt-125m [max_new_tokens=256, seq_len=128] | 64 | 0.192 | — | 0.346 | 0.03 | — | — |  |
| facebook/opt-125m [max_new_tokens=256, seq_len=128] | 128 | 0.369 | — | 0.546 | 0.03 | — | — |  |
| facebook/opt-125m [max_new_tokens=256, seq_len=256] | 1 | 0.041 | — | 0.049 | 0.04 | — | — |  |
| facebook/opt-125m [max_new_tokens=256, seq_len=256] | 8 | 0.056 | — | 0.087 | 0.05 | — | — |  |
| facebook/opt-125m [max_new_tokens=256, seq_len=256] | 16 | 0.104 | — | 0.125 | 0.04 | — | — |  |
| facebook/opt-125m [max_new_tokens=256, seq_len=256] | 32 | 0.173 | — | 0.206 | 0.05 | — | — |  |
| facebook/opt-125m [max_new_tokens=256, seq_len=256] | 64 | 0.367 | — | 0.359 | 0.04 | — | — |  |
| facebook/opt-125m [max_new_tokens=256, seq_len=256] | 128 | 0.566 | — | 0.558 | 0.02 | — | — |  |
| facebook/opt-125m [max_new_tokens=256, seq_len=512] | 1 | 0.044 | — | 0.048 | 0.04 | — | — |  |
| facebook/opt-125m [max_new_tokens=256, seq_len=512] | 8 | 0.114 | — | 0.085 | 0.04 | — | — |  |
| facebook/opt-125m [max_new_tokens=256, seq_len=512] | 16 | 0.197 | — | 0.119 | 0.04 | — | — |  |
| facebook/opt-125m [max_new_tokens=256, seq_len=512] | 32 | 0.359 | — | 0.187 | 0.04 | — | — |  |
| facebook/opt-125m [max_new_tokens=256, seq_len=512] | 64 | 0.457 | — | 0.345 | 0.05 | — | — |  |
| facebook/opt-125m [max_new_tokens=256, seq_len=512] | 128 | 0.714 | — | 0.541 | 0.03 | — | — |  |
| facebook/opt-125m [max_new_tokens=512, seq_len=128] | 1 | 0.037 | — | 0.050 | 0.04 | — | — |  |
| facebook/opt-125m [max_new_tokens=512, seq_len=128] | 8 | 0.055 | — | 0.110 | 0.04 | — | — |  |
| facebook/opt-125m [max_new_tokens=512, seq_len=128] | 16 | 0.073 | — | 0.199 | 0.04 | — | — |  |
| facebook/opt-125m [max_new_tokens=512, seq_len=128] | 32 | 0.114 | — | 0.318 | 0.04 | — | — |  |
| facebook/opt-125m [max_new_tokens=512, seq_len=128] | 64 | 0.160 | — | 0.556 | 0.05 | — | — |  |
| facebook/opt-125m [max_new_tokens=512, seq_len=128] | 128 | 0.348 | — | 0.688 | 0.03 | — | — |  |
| facebook/opt-125m [max_new_tokens=512, seq_len=256] | 1 | 0.040 | — | 0.047 | 0.04 | — | — |  |
| facebook/opt-125m [max_new_tokens=512, seq_len=256] | 8 | 0.073 | — | 0.122 | 0.04 | — | — |  |
| facebook/opt-125m [max_new_tokens=512, seq_len=256] | 16 | 0.117 | — | 0.195 | 0.03 | — | — |  |
| facebook/opt-125m [max_new_tokens=512, seq_len=256] | 32 | 0.199 | — | 0.356 | 0.03 | — | — |  |
| facebook/opt-125m [max_new_tokens=512, seq_len=256] | 64 | 0.362 | — | 0.568 | 0.02 | — | — |  |
| facebook/opt-125m [max_new_tokens=512, seq_len=256] | 128 | 0.554 | — | 0.691 | 0.01 | — | — |  |
| facebook/opt-125m [max_new_tokens=512, seq_len=512] | 1 | 0.043 | — | 0.050 | 0.04 | — | — |  |
| facebook/opt-125m [max_new_tokens=512, seq_len=512] | 8 | 0.117 | — | 0.126 | 0.03 | — | — |  |
| facebook/opt-125m [max_new_tokens=512, seq_len=512] | 16 | 0.198 | — | 0.197 | 0.04 | — | — |  |
| facebook/opt-125m [max_new_tokens=512, seq_len=512] | 32 | 0.366 | — | 0.273 | 0.03 | — | — |  |
| facebook/opt-125m [max_new_tokens=512, seq_len=512] | 64 | 0.565 | — | 0.495 | 0.01 | — | — |  |
| facebook/opt-125m [max_new_tokens=512, seq_len=512] | 128 | 0.715 | — | 0.705 | -0.00 | — | — |  |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=128] | 1 | 0.036 | — | 0.046 | 0.04 | — | — |  |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=128] | 8 | 0.055 | — | 0.063 | 0.04 | — | — |  |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=128] | 16 | 0.074 | — | 0.079 | 0.04 | — | — |  |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=128] | 32 | 0.116 | — | 0.108 | 0.03 | — | — |  |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=128] | 64 | 0.194 | — | 0.180 | 0.03 | — | — |  |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=256] | 1 | 0.029 | — | 0.046 | 0.05 | — | — |  |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=256] | 8 | 0.040 | — | 0.081 | 0.05 | — | — |  |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=256] | 16 | 0.073 | — | 0.104 | 0.03 | — | — |  |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=256] | 32 | 0.110 | — | 0.173 | 0.03 | — | — |  |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=256] | 64 | 0.156 | — | 0.290 | 0.01 | — | — |  |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=512] | 1 | 0.035 | — | 0.050 | 0.03 | — | — |  |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=512] | 8 | 0.050 | — | 0.110 | 0.03 | — | — |  |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=512] | 16 | 0.065 | — | 0.168 | 0.02 | — | — |  |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=512] | 32 | 0.105 | — | 0.289 | -0.01 | — | — |  |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=128] | 1 | 0.037 | — | 0.046 | 0.04 | — | — |  |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=128] | 8 | 0.072 | — | 0.064 | 0.04 | — | — |  |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=128] | 16 | 0.113 | — | 0.080 | 0.03 | — | — |  |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=128] | 32 | 0.192 | — | 0.115 | 0.03 | — | — |  |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=128] | 64 | 0.353 | — | 0.177 | 0.02 | — | — |  |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=256] | 1 | 0.038 | — | 0.046 | 0.04 | — | — |  |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=256] | 8 | 0.071 | — | 0.079 | 0.03 | — | — |  |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=256] | 16 | 0.110 | — | 0.107 | 0.03 | — | — |  |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=256] | 32 | 0.182 | — | 0.175 | 0.01 | — | — |  |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=512] | 1 | 0.038 | — | 0.053 | 0.03 | — | — |  |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=512] | 8 | 0.063 | — | 0.105 | 0.03 | — | — |  |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=512] | 16 | 0.106 | — | 0.166 | 0.00 | — | — |  |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=512] | 32 | 0.177 | — | 0.297 | -0.03 | — | — |  |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=128] | 1 | 0.034 | — | 0.045 | 0.04 | — | — |  |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=128] | 8 | 0.086 | — | 0.060 | 0.04 | — | — |  |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=128] | 16 | 0.180 | — | 0.068 | 0.03 | — | — |  |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=128] | 32 | 0.352 | — | 0.106 | 0.02 | — | — |  |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=256] | 1 | 0.041 | — | 0.046 | 0.03 | — | — |  |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=256] | 8 | 0.087 | — | 0.072 | 0.03 | — | — |  |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=256] | 16 | 0.168 | — | 0.106 | 0.02 | — | — |  |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=256] | 32 | 0.339 | — | 0.166 | -0.00 | — | — |  |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=512] | 1 | 0.042 | — | 0.051 | 0.03 | — | — |  |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=512] | 8 | 0.112 | — | 0.107 | 0.02 | — | — |  |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=512] | 16 | 0.193 | — | 0.174 | -0.01 | — | — |  |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=128] | 1 | 0.038 | — | 0.046 | 0.04 | — | — |  |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=128] | 8 | 0.044 | — | 0.066 | 0.04 | — | — |  |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=128] | 16 | 0.057 | — | 0.085 | 0.05 | — | — |  |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=128] | 32 | 0.088 | — | 0.124 | 0.05 | — | — |  |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=128] | 64 | 0.207 | — | 0.205 | 0.04 | — | — |  |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=128] | 128 | 0.276 | — | 0.344 | 0.05 | — | — |  |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=256] | 1 | 0.036 | — | 0.048 | 0.04 | — | — |  |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=256] | 8 | 0.044 | — | 0.083 | 0.05 | — | — |  |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=256] | 16 | 0.052 | — | 0.121 | 0.06 | — | — |  |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=256] | 32 | 0.106 | — | 0.193 | 0.04 | — | — |  |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=256] | 64 | 0.169 | — | 0.343 | 0.05 | — | — |  |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=256] | 128 | 0.341 | — | 0.547 | 0.04 | — | — |  |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=512] | 1 | 0.036 | — | 0.052 | 0.04 | — | — |  |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=512] | 8 | 0.053 | — | 0.114 | 0.04 | — | — |  |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=512] | 16 | 0.075 | — | 0.189 | 0.04 | — | — |  |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=512] | 32 | 0.103 | — | 0.324 | 0.04 | — | — |  |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=512] | 64 | 0.188 | — | 0.543 | 0.04 | — | — |  |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=512] | 128 | 0.356 | — | 0.686 | 0.03 | — | — |  |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=128] | 1 | 0.028 | — | 0.046 | 0.05 | — | — |  |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=128] | 8 | 0.061 | — | 0.063 | 0.05 | — | — |  |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=128] | 16 | 0.112 | — | 0.084 | 0.04 | — | — |  |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=128] | 32 | 0.177 | — | 0.115 | 0.04 | — | — |  |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=128] | 64 | 0.367 | — | 0.200 | 0.04 | — | — |  |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=128] | 128 | 0.451 | — | 0.332 | 0.05 | — | — |  |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=256] | 1 | 0.039 | — | 0.048 | 0.04 | — | — |  |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=256] | 8 | 0.072 | — | 0.082 | 0.04 | — | — |  |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=256] | 16 | 0.097 | — | 0.120 | 0.04 | — | — |  |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=256] | 32 | 0.196 | — | 0.194 | 0.04 | — | — |  |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=256] | 64 | 0.358 | — | 0.319 | 0.04 | — | — |  |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=256] | 128 | 0.570 | — | 0.546 | 0.03 | — | — |  |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=512] | 1 | 0.038 | — | 0.051 | 0.04 | — | — |  |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=512] | 8 | 0.071 | — | 0.117 | 0.04 | — | — |  |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=512] | 16 | 0.108 | — | 0.181 | 0.04 | — | — |  |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=512] | 32 | 0.193 | — | 0.333 | 0.04 | — | — |  |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=512] | 64 | 0.318 | — | 0.538 | 0.04 | — | — |  |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=512] | 128 | 0.549 | — | 0.694 | 0.02 | — | — |  |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=128] | 1 | 0.041 | — | 0.046 | 0.04 | — | — |  |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=128] | 8 | 0.118 | — | 0.067 | 0.04 | — | — |  |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=128] | 16 | 0.151 | — | 0.084 | 0.05 | — | — |  |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=128] | 32 | 0.265 | — | 0.121 | 0.05 | — | — |  |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=128] | 64 | 0.486 | — | 0.182 | 0.05 | — | — |  |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=128] | 128 | 0.710 | — | 0.316 | 0.04 | — | — |  |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=256] | 1 | 0.044 | — | 0.048 | 0.04 | — | — |  |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=256] | 8 | 0.114 | — | 0.082 | 0.04 | — | — |  |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=256] | 16 | 0.146 | — | 0.122 | 0.05 | — | — |  |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=256] | 32 | 0.288 | — | 0.189 | 0.04 | — | — |  |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=256] | 64 | 0.562 | — | 0.323 | 0.04 | — | — |  |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=256] | 128 | 0.719 | — | 0.535 | 0.03 | — | — |  |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=512] | 1 | 0.044 | — | 0.054 | 0.04 | — | — |  |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=512] | 8 | 0.116 | — | 0.115 | 0.04 | — | — |  |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=512] | 16 | 0.200 | — | 0.197 | 0.04 | — | — |  |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=512] | 32 | 0.362 | — | 0.326 | 0.04 | — | — |  |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=512] | 64 | 0.561 | — | 0.533 | 0.03 | — | — |  |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=512] | 128 | 0.705 | — | 0.682 | 0.01 | — | — |  |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=128] | 1 | 0.031 | — | 0.047 | 0.05 | — | — |  |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=128] | 8 | 0.049 | — | 0.065 | 0.04 | — | — |  |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=128] | 16 | 0.074 | — | 0.083 | 0.04 | — | — |  |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=128] | 32 | 0.108 | — | 0.125 | 0.04 | — | — |  |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=128] | 64 | 0.157 | — | 0.196 | 0.05 | — | — |  |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=128] | 128 | 0.378 | — | 0.348 | 0.04 | — | — |  |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=256] | 1 | 0.038 | — | 0.050 | 0.04 | — | — |  |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=256] | 8 | 0.049 | — | 0.080 | 0.04 | — | — |  |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=256] | 16 | 0.074 | — | 0.123 | 0.04 | — | — |  |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=256] | 32 | 0.079 | — | 0.196 | 0.05 | — | — |  |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=256] | 64 | 0.143 | — | 0.354 | 0.05 | — | — |  |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=256] | 128 | 0.253 | — | 0.559 | 0.05 | — | — |  |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=512] | 1 | 0.035 | — | 0.051 | 0.04 | — | — |  |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=512] | 8 | 0.053 | — | 0.122 | 0.04 | — | — |  |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=512] | 16 | 0.072 | — | 0.191 | 0.04 | — | — |  |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=512] | 32 | 0.111 | — | 0.338 | 0.04 | — | — |  |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=512] | 64 | 0.136 | — | 0.575 | 0.05 | — | — |  |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=512] | 128 | 0.292 | — | 0.704 | 0.04 | — | — |  |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=128] | 1 | 0.030 | — | 0.047 | 0.05 | — | — |  |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=128] | 8 | 0.059 | — | 0.064 | 0.05 | — | — |  |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=128] | 16 | 0.091 | — | 0.086 | 0.05 | — | — |  |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=128] | 32 | 0.149 | — | 0.120 | 0.05 | — | — |  |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=128] | 64 | 0.269 | — | 0.204 | 0.05 | — | — |  |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=128] | 128 | 0.457 | — | 0.346 | 0.05 | — | — |  |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=256] | 1 | 0.029 | — | 0.049 | 0.05 | — | — |  |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=256] | 8 | 0.075 | — | 0.084 | 0.04 | — | — |  |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=256] | 16 | 0.106 | — | 0.121 | 0.04 | — | — |  |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=256] | 32 | 0.197 | — | 0.195 | 0.04 | — | — |  |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=256] | 64 | 0.301 | — | 0.342 | 0.04 | — | — |  |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=256] | 128 | 0.569 | — | 0.559 | 0.04 | — | — |  |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=512] | 1 | 0.037 | — | 0.052 | 0.04 | — | — |  |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=512] | 8 | 0.077 | — | 0.120 | 0.04 | — | — |  |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=512] | 16 | 0.088 | — | 0.200 | 0.04 | — | — |  |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=512] | 32 | 0.195 | — | 0.351 | 0.04 | — | — |  |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=512] | 64 | 0.355 | — | 0.557 | 0.03 | — | — |  |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=512] | 128 | 0.567 | — | 0.700 | 0.03 | — | — |  |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=128] | 1 | 0.035 | — | 0.046 | 0.05 | — | — |  |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=128] | 8 | 0.087 | — | 0.064 | 0.05 | — | — |  |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=128] | 16 | 0.192 | — | 0.085 | 0.04 | — | — |  |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=128] | 32 | 0.359 | — | 0.125 | 0.04 | — | — |  |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=128] | 64 | 0.451 | — | 0.201 | 0.05 | — | — |  |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=128] | 128 | 0.636 | — | 0.340 | 0.05 | — | — |  |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=256] | 1 | 0.043 | — | 0.050 | 0.04 | — | — |  |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=256] | 8 | 0.117 | — | 0.085 | 0.04 | — | — |  |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=256] | 16 | 0.176 | — | 0.125 | 0.04 | — | — |  |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=256] | 32 | 0.379 | — | 0.200 | 0.04 | — | — |  |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=256] | 64 | 0.452 | — | 0.347 | 0.05 | — | — |  |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=256] | 128 | 0.722 | — | 0.555 | 0.03 | — | — |  |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=512] | 1 | 0.037 | — | 0.054 | 0.04 | — | — |  |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=512] | 8 | 0.112 | — | 0.118 | 0.04 | — | — |  |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=512] | 16 | 0.140 | — | 0.191 | 0.05 | — | — |  |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=512] | 32 | 0.361 | — | 0.349 | 0.04 | — | — |  |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=512] | 64 | 0.563 | — | 0.555 | 0.04 | — | — |  |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=512] | 128 | 0.706 | — | 0.693 | 0.03 | — | — |  |
| google/mobilenet_v2_1.0_224 [resolution=128] | 1 | — | — | — | 0.02 | — | — |  |
| google/mobilenet_v2_1.0_224 [resolution=128] | 8 | — | — | — | 0.02 | — | — |  |
| google/mobilenet_v2_1.0_224 [resolution=128] | 16 | — | — | — | 0.02 | — | — |  |
| google/mobilenet_v2_1.0_224 [resolution=128] | 32 | — | — | — | 0.02 | — | — |  |
| google/mobilenet_v2_1.0_224 [resolution=128] | 64 | — | — | — | 0.02 | — | — |  |
| google/mobilenet_v2_1.0_224 [resolution=128] | 128 | — | — | — | 0.03 | — | — |  |
| google/mobilenet_v2_1.0_224 [resolution=224] | 1 | — | — | — | 0.02 | — | — |  |
| google/mobilenet_v2_1.0_224 [resolution=224] | 8 | — | — | — | 0.02 | — | — |  |
| google/mobilenet_v2_1.0_224 [resolution=224] | 16 | — | — | — | 0.02 | — | — |  |
| google/mobilenet_v2_1.0_224 [resolution=224] | 32 | — | — | — | 0.03 | — | — |  |
| google/mobilenet_v2_1.0_224 [resolution=224] | 64 | — | — | — | 0.03 | — | — |  |
| google/mobilenet_v2_1.0_224 [resolution=224] | 128 | — | — | — | 0.03 | — | — |  |
| google/mobilenet_v2_1.0_224 [resolution=256] | 1 | — | — | — | 0.02 | — | — |  |
| google/mobilenet_v2_1.0_224 [resolution=256] | 8 | — | — | — | 0.02 | — | — |  |
| google/mobilenet_v2_1.0_224 [resolution=256] | 16 | — | — | — | 0.02 | — | — |  |
| google/mobilenet_v2_1.0_224 [resolution=256] | 32 | — | — | — | 0.03 | — | — |  |
| google/mobilenet_v2_1.0_224 [resolution=256] | 64 | — | — | — | 0.03 | — | — |  |
| google/mobilenet_v2_1.0_224 [resolution=256] | 128 | — | — | — | 0.02 | — | — |  |
| google/mobilenet_v2_1.0_224 [resolution=512] | 1 | — | — | — | 0.02 | — | — |  |
| google/mobilenet_v2_1.0_224 [resolution=512] | 8 | — | — | — | 0.02 | — | — |  |
| google/mobilenet_v2_1.0_224 [resolution=512] | 16 | — | — | — | 0.03 | — | — |  |
| google/mobilenet_v2_1.0_224 [resolution=512] | 32 | — | — | — | 0.03 | — | — |  |
| google/mobilenet_v2_1.0_224 [resolution=512] | 64 | — | — | — | 0.03 | — | — |  |
| google/mobilenet_v2_1.0_224 [resolution=512] | 128 | — | — | — | 0.04 | — | — |  |
| google/vit-large-patch16-224 | 1 | 0.594 | 1.143 | 0.034 | 0.02 | 0.00 | 0.162 | host_schedule_scale=2.400(vision_conv2d) |
| google/vit-large-patch16-224 | 8 | 0.880 | 0.914 | 0.356 | 0.03 | 0.00 | 0.137 | host_schedule_scale=2.400(vision_conv2d) |
| google/vit-large-patch16-224 | 16 | 0.933 | 0.919 | 0.396 | 0.03 | 0.00 | 0.137 | host_schedule_scale=2.400(vision_conv2d) |
| google/vit-large-patch16-224 | 32 | 0.965 | 0.879 | 0.507 | 0.03 | 0.00 | 0.129 | host_schedule_scale=2.400(vision_conv2d) |
| google/vit-large-patch16-224 | 64 | 0.980 | 0.910 | 0.687 | 0.03 | 0.00 | 0.117 | host_schedule_scale=2.400(vision_conv2d) |
| google/vit-large-patch16-224 | 128 | 0.989 | 0.928 | 0.746 | 0.04 | 0.00 | 0.105 | host_schedule_scale=2.400(vision_conv2d) |
| microsoft/resnet-18 [resolution=128] | 1 | 0.300 | 0.735 | 0.037 | 0.02 | 0.00 | 0.173 | host_schedule_scale=2.400(vision_conv2d) |
| microsoft/resnet-18 [resolution=128] | 8 | 0.803 | 0.721 | 0.060 | 0.02 | 0.00 | 0.180 | host_schedule_scale=2.400(vision_conv2d) |
| microsoft/resnet-18 [resolution=128] | 16 | 0.881 | 0.714 | 0.087 | 0.02 | 0.00 | 0.169 | host_schedule_scale=2.400(vision_conv2d) |
| microsoft/resnet-18 [resolution=128] | 32 | 0.933 | 0.883 | 0.141 | 0.02 | 0.00 | 0.173 | host_schedule_scale=2.400(vision_conv2d) |
| microsoft/resnet-18 [resolution=128] | 64 | 0.963 | 0.831 | 0.650 | 0.02 | 0.00 | 0.215 | host_schedule_scale=2.400(vision_conv2d) |
| microsoft/resnet-18 [resolution=128] | 128 | 0.979 | 0.973 | 0.814 | 0.02 | 0.00 | 0.175 | host_schedule_scale=2.400(vision_conv2d) |
| microsoft/resnet-18 [resolution=224] | 1 | 0.618 | 0.727 | 0.037 | 0.02 | 0.00 | 0.171 | host_schedule_scale=2.400(vision_conv2d) |
| microsoft/resnet-18 [resolution=224] | 8 | 0.916 | 0.740 | 0.060 | 0.02 | 0.00 | 0.178 | host_schedule_scale=2.400(vision_conv2d) |
| microsoft/resnet-18 [resolution=224] | 16 | 0.944 | 0.929 | 0.336 | 0.02 | 0.00 | 0.178 | host_schedule_scale=2.400(vision_conv2d) |
| microsoft/resnet-18 [resolution=224] | 32 | 0.975 | 0.856 | 0.419 | 0.02 | 0.00 | 0.210 | host_schedule_scale=2.400(vision_conv2d) |
| microsoft/resnet-18 [resolution=224] | 64 | 0.983 | 0.965 | 0.701 | 0.03 | 0.00 | 0.150 | host_schedule_scale=2.400(vision_conv2d) |
| microsoft/resnet-18 [resolution=224] | 128 | 0.991 | 0.946 | 0.885 | 0.03 | 0.00 | 0.141 | host_schedule_scale=2.400(vision_conv2d) |
| microsoft/resnet-18 [resolution=256] | 1 | 0.679 | 0.737 | 0.036 | 0.02 | 0.00 | 0.167 | host_schedule_scale=2.400(vision_conv2d) |
| microsoft/resnet-18 [resolution=256] | 8 | 0.936 | 0.867 | 0.060 | 0.02 | 0.00 | 0.175 | host_schedule_scale=2.400(vision_conv2d) |
| microsoft/resnet-18 [resolution=256] | 16 | 0.963 | 0.866 | 0.457 | 0.02 | 0.00 | 0.208 | host_schedule_scale=2.400(vision_conv2d) |
| microsoft/resnet-18 [resolution=256] | 32 | 0.976 | 0.934 | 0.568 | 0.03 | 0.00 | 0.149 | host_schedule_scale=2.400(vision_conv2d) |
| microsoft/resnet-18 [resolution=256] | 64 | 0.987 | 0.917 | 0.582 | 0.03 | 0.00 | 0.143 | host_schedule_scale=2.400(vision_conv2d) |
| microsoft/resnet-18 [resolution=256] | 128 | 0.993 | 0.955 | 0.851 | 0.03 | 0.00 | 0.141 | host_schedule_scale=2.400(vision_conv2d) |
| microsoft/resnet-18 [resolution=512] | 1 | 0.881 | 0.725 | 0.036 | 0.02 | 0.00 | 0.171 | host_schedule_scale=2.400(vision_conv2d) |
| microsoft/resnet-18 [resolution=512] | 8 | 0.976 | 0.961 | 0.286 | 0.02 | 0.00 | 0.159 | host_schedule_scale=2.400(vision_conv2d) |
| microsoft/resnet-18 [resolution=512] | 16 | 0.987 | 0.960 | 0.336 | 0.03 | 0.00 | 0.150 | host_schedule_scale=2.400(vision_conv2d) |
| microsoft/resnet-18 [resolution=512] | 32 | 0.993 | 0.947 | 0.483 | 0.03 | 0.00 | 0.153 | host_schedule_scale=2.400(vision_conv2d) |
| microsoft/resnet-18 [resolution=512] | 64 | 0.997 | 0.967 | 0.655 | 0.03 | 0.00 | 0.138 | host_schedule_scale=2.400(vision_conv2d) |
| microsoft/resnet-18 [resolution=512] | 128 | 0.998 | 0.990 | 0.808 | 0.03 | 0.00 | 0.124 | host_schedule_scale=2.400(vision_conv2d) |
| microsoft/resnet-50 [resolution=128] | 1 | 0.286 | 0.768 | 0.035 | 0.02 | 0.00 | 0.162 | host_schedule_scale=2.400(vision_conv2d) |
| microsoft/resnet-50 [resolution=128] | 8 | 0.789 | 0.787 | 0.058 | 0.02 | 0.00 | 0.163 | host_schedule_scale=2.400(vision_conv2d) |
| microsoft/resnet-50 [resolution=128] | 16 | 0.882 | 0.785 | 0.086 | 0.02 | 0.00 | 0.165 | host_schedule_scale=2.400(vision_conv2d) |
| microsoft/resnet-50 [resolution=128] | 32 | 0.934 | 0.770 | 0.636 | 0.02 | 0.00 | 0.222 | host_schedule_scale=2.400(vision_conv2d) |
| microsoft/resnet-50 [resolution=128] | 64 | 0.952 | 0.821 | 0.591 | 0.03 | 0.00 | 0.147 | host_schedule_scale=2.400(vision_conv2d) |
| microsoft/resnet-50 [resolution=128] | 128 | 0.975 | 0.880 | 0.786 | 0.03 | 0.00 | 0.141 | host_schedule_scale=2.400(vision_conv2d) |
| microsoft/resnet-50 [resolution=224] | 1 | 0.613 | 0.777 | 0.036 | 0.02 | 0.00 | 0.156 | host_schedule_scale=2.400(vision_conv2d) |
| microsoft/resnet-50 [resolution=224] | 8 | 0.915 | 0.793 | 0.058 | 0.02 | 0.00 | 0.167 | host_schedule_scale=2.400(vision_conv2d) |
| microsoft/resnet-50 [resolution=224] | 16 | 0.941 | 0.853 | 0.502 | 0.02 | 0.00 | 0.162 | host_schedule_scale=2.400(vision_conv2d) |
| microsoft/resnet-50 [resolution=224] | 32 | 0.967 | 0.873 | 0.540 | 0.03 | 0.00 | 0.140 | host_schedule_scale=2.400(vision_conv2d) |
| microsoft/resnet-50 [resolution=224] | 64 | 0.983 | 0.937 | 0.586 | 0.03 | 0.00 | 0.132 | host_schedule_scale=2.400(vision_conv2d) |
| microsoft/resnet-50 [resolution=224] | 128 | 0.991 | 0.938 | 0.812 | 0.03 | 0.00 | 0.125 | host_schedule_scale=2.400(vision_conv2d) |
| microsoft/resnet-50 [resolution=256] | 1 | 0.669 | 0.794 | 0.036 | 0.02 | 0.00 | 0.167 | host_schedule_scale=2.400(vision_conv2d) |
| microsoft/resnet-50 [resolution=256] | 8 | 0.933 | 0.854 | 0.289 | 0.02 | 0.00 | 0.226 | host_schedule_scale=2.400(vision_conv2d) |
| microsoft/resnet-50 [resolution=256] | 16 | 0.953 | 0.867 | 0.457 | 0.03 | 0.00 | 0.149 | host_schedule_scale=2.400(vision_conv2d) |
| microsoft/resnet-50 [resolution=256] | 32 | 0.974 | 0.917 | 0.707 | 0.03 | 0.00 | 0.136 | host_schedule_scale=2.400(vision_conv2d) |
| microsoft/resnet-50 [resolution=256] | 64 | 0.987 | 0.948 | 0.660 | 0.03 | 0.00 | 0.135 | host_schedule_scale=2.400(vision_conv2d) |
| microsoft/resnet-50 [resolution=256] | 128 | 0.993 | 0.950 | 0.785 | 0.03 | 0.00 | 0.127 | host_schedule_scale=2.400(vision_conv2d) |
| microsoft/resnet-50 [resolution=512] | 1 | 0.881 | 0.826 | 0.036 | 0.02 | 0.00 | 0.173 | host_schedule_scale=2.400(vision_conv2d) |
| microsoft/resnet-50 [resolution=512] | 8 | 0.974 | 0.924 | 0.287 | 0.03 | 0.00 | 0.133 | host_schedule_scale=2.400(vision_conv2d) |
| microsoft/resnet-50 [resolution=512] | 16 | 0.987 | 0.950 | 0.366 | 0.03 | 0.00 | 0.129 | host_schedule_scale=2.400(vision_conv2d) |
| microsoft/resnet-50 [resolution=512] | 32 | 0.993 | 0.956 | 0.570 | 0.03 | 0.00 | 0.128 | host_schedule_scale=2.400(vision_conv2d) |
| microsoft/resnet-50 [resolution=512] | 64 | 0.996 | 0.971 | 0.656 | 0.03 | 0.00 | 0.112 | host_schedule_scale=2.400(vision_conv2d) |
| microsoft/resnet-50 [resolution=512] | 128 | 0.998 | 0.986 | 0.702 | 0.04 | 0.00 | 0.106 | host_schedule_scale=2.400(vision_conv2d) |
| openai-community/gpt2 [max_new_tokens=128, seq_len=128] | 1 | 0.032 | — | 0.047 | 0.04 | — | — |  |
| openai-community/gpt2 [max_new_tokens=128, seq_len=128] | 8 | 0.054 | — | 0.067 | 0.04 | — | — |  |
| openai-community/gpt2 [max_new_tokens=128, seq_len=128] | 16 | 0.053 | — | 0.082 | 0.05 | — | — |  |
| openai-community/gpt2 [max_new_tokens=128, seq_len=128] | 32 | 0.085 | — | 0.119 | 0.05 | — | — |  |
| openai-community/gpt2 [max_new_tokens=128, seq_len=128] | 64 | 0.202 | — | 0.187 | 0.04 | — | — |  |
| openai-community/gpt2 [max_new_tokens=128, seq_len=128] | 128 | 0.348 | — | 0.322 | 0.04 | — | — |  |
| openai-community/gpt2 [max_new_tokens=128, seq_len=256] | 1 | 0.037 | — | 0.047 | 0.04 | — | — |  |
| openai-community/gpt2 [max_new_tokens=128, seq_len=256] | 8 | 0.054 | — | 0.063 | 0.05 | — | — |  |
| openai-community/gpt2 [max_new_tokens=128, seq_len=256] | 16 | 0.114 | — | 0.083 | 0.04 | — | — |  |
| openai-community/gpt2 [max_new_tokens=128, seq_len=256] | 32 | 0.176 | — | 0.110 | 0.04 | — | — |  |
| openai-community/gpt2 [max_new_tokens=128, seq_len=256] | 64 | 0.353 | — | 0.186 | 0.04 | — | — |  |
| openai-community/gpt2 [max_new_tokens=128, seq_len=256] | 128 | 0.564 | — | 0.317 | 0.04 | — | — |  |
| openai-community/gpt2 [max_new_tokens=128, seq_len=512] | 1 | — | — | — | 0.04 | 0.00 | 0.093 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2 [max_new_tokens=128, seq_len=512] | 8 | — | — | — | 0.05 | 0.00 | 0.086 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2 [max_new_tokens=128, seq_len=512] | 16 | — | — | — | 0.04 | 0.00 | 0.107 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2 [max_new_tokens=128, seq_len=512] | 32 | — | — | — | 0.03 | 0.00 | 0.111 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2 [max_new_tokens=128, seq_len=512] | 64 | — | — | — | 0.03 | 0.00 | 0.112 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2 [max_new_tokens=128, seq_len=512] | 128 | — | — | — | 0.03 | 0.00 | 0.116 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2 [max_new_tokens=256, seq_len=128] | 1 | 0.028 | — | 0.050 | 0.05 | — | — |  |
| openai-community/gpt2 [max_new_tokens=256, seq_len=128] | 8 | 0.044 | — | 0.087 | 0.05 | — | — |  |
| openai-community/gpt2 [max_new_tokens=256, seq_len=128] | 16 | 0.059 | — | 0.124 | 0.05 | — | — |  |
| openai-community/gpt2 [max_new_tokens=256, seq_len=128] | 32 | 0.113 | — | 0.193 | 0.04 | — | — |  |
| openai-community/gpt2 [max_new_tokens=256, seq_len=128] | 64 | 0.199 | — | 0.334 | 0.04 | — | — |  |
| openai-community/gpt2 [max_new_tokens=256, seq_len=128] | 128 | 0.372 | — | 0.540 | 0.04 | — | — |  |
| openai-community/gpt2 [max_new_tokens=256, seq_len=256] | 1 | 0.029 | — | 0.046 | 0.05 | — | — |  |
| openai-community/gpt2 [max_new_tokens=256, seq_len=256] | 8 | 0.072 | — | 0.084 | 0.04 | — | — |  |
| openai-community/gpt2 [max_new_tokens=256, seq_len=256] | 16 | 0.114 | — | 0.119 | 0.04 | — | — |  |
| openai-community/gpt2 [max_new_tokens=256, seq_len=256] | 32 | 0.194 | — | 0.189 | 0.04 | — | — |  |
| openai-community/gpt2 [max_new_tokens=256, seq_len=256] | 64 | 0.363 | — | 0.325 | 0.03 | — | — |  |
| openai-community/gpt2 [max_new_tokens=256, seq_len=256] | 128 | 0.556 | — | 0.541 | 0.02 | — | — |  |
| openai-community/gpt2 [max_new_tokens=256, seq_len=512] | 1 | — | — | — | 0.04 | 0.00 | 0.103 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2 [max_new_tokens=256, seq_len=512] | 8 | — | — | — | 0.04 | 0.00 | 0.101 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2 [max_new_tokens=256, seq_len=512] | 16 | — | — | — | 0.04 | 0.00 | 0.108 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2 [max_new_tokens=256, seq_len=512] | 32 | — | — | — | 0.04 | 0.00 | 0.098 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2 [max_new_tokens=256, seq_len=512] | 64 | — | — | — | 0.04 | 0.00 | 0.100 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2 [max_new_tokens=256, seq_len=512] | 128 | — | — | — | 0.02 | 0.00 | 0.242 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2 [max_new_tokens=512, seq_len=128] | 1 | — | — | — | 0.04 | 0.00 | 0.103 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2 [max_new_tokens=512, seq_len=128] | 8 | — | — | — | 0.03 | 0.00 | 0.113 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2 [max_new_tokens=512, seq_len=128] | 16 | — | — | — | 0.03 | 0.00 | 0.111 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2 [max_new_tokens=512, seq_len=128] | 32 | — | — | — | 0.03 | 0.00 | 0.115 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2 [max_new_tokens=512, seq_len=128] | 64 | — | — | — | 0.02 | 0.00 | 0.158 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2 [max_new_tokens=512, seq_len=128] | 128 | — | — | — | 0.01 | 0.00 | 0.406 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2 [max_new_tokens=512, seq_len=256] | 1 | — | — | — | 0.04 | 0.00 | 0.104 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2 [max_new_tokens=512, seq_len=256] | 8 | — | — | — | 0.04 | 0.00 | 0.087 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2 [max_new_tokens=512, seq_len=256] | 16 | — | — | — | 0.03 | 0.00 | 0.115 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2 [max_new_tokens=512, seq_len=256] | 32 | — | — | — | 0.04 | 0.00 | 0.105 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2 [max_new_tokens=512, seq_len=256] | 64 | — | — | — | 0.02 | 0.00 | 0.185 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2 [max_new_tokens=512, seq_len=256] | 128 | — | — | — | 0.01 | 0.00 | 0.398 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2 [max_new_tokens=512, seq_len=512] | 1 | — | — | — | 0.04 | 0.00 | 0.101 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2 [max_new_tokens=512, seq_len=512] | 8 | — | — | — | 0.04 | 0.00 | 0.107 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2 [max_new_tokens=512, seq_len=512] | 16 | — | — | — | 0.03 | 0.00 | 0.121 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2 [max_new_tokens=512, seq_len=512] | 32 | — | — | — | 0.03 | 0.00 | 0.132 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2 [max_new_tokens=512, seq_len=512] | 64 | — | — | — | 0.01 | 0.00 | 0.266 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2 [max_new_tokens=512, seq_len=512] | 128 | — | — | — | -0.00 | 0.00 | -1.433 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=128] | 1 | 0.030 | — | 0.047 | 0.04 | — | — |  |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=128] | 8 | 0.043 | — | 0.063 | 0.05 | — | — |  |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=128] | 16 | 0.074 | — | 0.082 | 0.04 | — | — |  |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=128] | 32 | 0.113 | — | 0.116 | 0.04 | — | — |  |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=128] | 64 | 0.178 | — | 0.179 | 0.04 | — | — |  |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=128] | 128 | 0.345 | — | 0.307 | 0.03 | — | — |  |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=256] | 1 | 0.036 | — | 0.046 | 0.04 | — | — |  |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=256] | 8 | 0.063 | — | 0.065 | 0.04 | — | — |  |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=256] | 16 | 0.085 | — | 0.081 | 0.05 | — | — |  |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=256] | 32 | 0.152 | — | 0.116 | 0.04 | — | — |  |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=256] | 64 | 0.325 | — | 0.175 | 0.04 | — | — |  |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=256] | 128 | 0.564 | — | 0.315 | 0.02 | — | — |  |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=512] | 1 | — | — | — | 0.04 | 0.00 | 0.102 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=512] | 8 | — | — | — | 0.04 | 0.00 | 0.094 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=512] | 16 | — | — | — | 0.04 | 0.00 | 0.107 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=512] | 32 | — | — | — | 0.04 | 0.00 | 0.093 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=512] | 64 | — | — | — | 0.03 | 0.00 | 0.115 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=128] | 1 | 0.028 | — | 0.047 | 0.05 | — | — |  |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=128] | 8 | 0.043 | — | 0.084 | 0.05 | — | — |  |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=128] | 16 | 0.072 | — | 0.117 | 0.04 | — | — |  |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=128] | 32 | 0.101 | — | 0.172 | 0.05 | — | — |  |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=128] | 64 | 0.170 | — | 0.311 | 0.04 | — | — |  |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=128] | 128 | 0.349 | — | 0.522 | 0.02 | — | — |  |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=256] | 1 | 0.038 | — | 0.047 | 0.04 | — | — |  |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=256] | 8 | 0.074 | — | 0.083 | 0.04 | — | — |  |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=256] | 16 | 0.106 | — | 0.112 | 0.04 | — | — |  |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=256] | 32 | 0.161 | — | 0.184 | 0.05 | — | — |  |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=256] | 64 | 0.353 | — | 0.291 | 0.03 | — | — |  |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=256] | 128 | 0.559 | — | 0.521 | 0.02 | — | — |  |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=512] | 1 | — | — | — | 0.05 | 0.00 | 0.079 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=512] | 8 | — | — | — | 0.04 | 0.00 | 0.110 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=512] | 16 | — | — | — | 0.03 | 0.00 | 0.111 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=512] | 32 | — | — | — | 0.03 | 0.00 | 0.126 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=512] | 64 | — | — | — | 0.02 | 0.00 | 0.184 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=128] | 1 | — | — | — | 0.04 | 0.00 | 0.101 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=128] | 8 | — | — | — | 0.03 | 0.00 | 0.112 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=128] | 16 | — | — | — | 0.03 | 0.00 | 0.113 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=128] | 32 | — | — | — | 0.03 | 0.00 | 0.134 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=128] | 64 | — | — | — | 0.03 | 0.00 | 0.130 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=128] | 128 | — | — | — | -0.02 | 0.00 | -0.235 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=256] | 1 | — | — | — | 0.04 | 0.00 | 0.101 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=256] | 8 | — | — | — | 0.05 | 0.00 | 0.083 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=256] | 16 | — | — | — | 0.03 | 0.00 | 0.123 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=256] | 32 | — | — | — | 0.03 | 0.00 | 0.133 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=256] | 64 | — | — | — | 0.01 | 0.00 | 0.365 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=256] | 128 | — | — | — | -0.02 | 0.00 | -0.167 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=512] | 1 | — | — | — | 0.04 | 0.00 | 0.102 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=512] | 8 | — | — | — | 0.04 | 0.00 | 0.107 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=512] | 16 | — | — | — | 0.03 | 0.00 | 0.123 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=512] | 32 | — | — | — | 0.02 | 0.00 | 0.188 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=512] | 64 | — | — | — | -0.00 | 0.00 | -0.807 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=128] | 1 | 0.034 | — | 0.045 | 0.04 | — | — |  |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=128] | 8 | 0.053 | — | 0.062 | 0.04 | — | — |  |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=128] | 16 | 0.070 | — | 0.073 | 0.04 | — | — |  |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=128] | 32 | 0.110 | — | 0.103 | 0.03 | — | — |  |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=128] | 64 | 0.185 | — | 0.169 | 0.03 | — | — |  |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=256] | 1 | 0.028 | — | 0.045 | 0.05 | — | — |  |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=256] | 8 | 0.072 | — | 0.058 | 0.04 | — | — |  |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=256] | 16 | 0.111 | — | 0.072 | 0.04 | — | — |  |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=256] | 32 | 0.186 | — | 0.101 | 0.03 | — | — |  |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=256] | 64 | 0.342 | — | 0.176 | 0.02 | — | — |  |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=512] | 1 | — | — | — | 0.04 | 0.00 | 0.104 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=512] | 8 | — | — | — | 0.03 | 0.00 | 0.113 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=512] | 16 | — | — | — | 0.03 | 0.00 | 0.117 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=512] | 32 | — | — | — | 0.03 | 0.00 | 0.136 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=128] | 1 | 0.035 | — | 0.045 | 0.04 | — | — |  |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=128] | 8 | 0.052 | — | 0.073 | 0.03 | — | — |  |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=128] | 16 | 0.073 | — | 0.105 | 0.03 | — | — |  |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=128] | 32 | 0.110 | — | 0.171 | 0.02 | — | — |  |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=128] | 64 | 0.184 | — | 0.308 | 0.02 | — | — |  |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=256] | 1 | 0.037 | — | 0.045 | 0.04 | — | — |  |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=256] | 8 | 0.070 | — | 0.072 | 0.03 | — | — |  |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=256] | 16 | 0.110 | — | 0.107 | 0.03 | — | — |  |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=256] | 32 | 0.191 | — | 0.161 | 0.02 | — | — |  |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=512] | 1 | — | — | — | 0.04 | 0.00 | 0.102 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=512] | 8 | — | — | — | 0.03 | 0.00 | 0.133 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=512] | 16 | — | — | — | 0.02 | 0.00 | 0.158 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=512] | 32 | — | — | — | 0.01 | 0.00 | 0.340 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=128] | 1 | — | — | — | 0.03 | 0.00 | 0.126 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=128] | 8 | — | — | — | 0.03 | 0.00 | 0.141 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=128] | 16 | — | — | — | 0.02 | 0.00 | 0.226 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=128] | 32 | — | — | — | 0.00 | 0.00 | 1.055 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=256] | 1 | — | — | — | 0.03 | 0.00 | 0.131 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=256] | 8 | — | — | — | 0.03 | 0.00 | 0.151 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=256] | 16 | — | — | — | 0.02 | 0.00 | 0.220 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=256] | 32 | — | — | — | -0.01 | 0.00 | -0.583 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=512] | 1 | — | — | — | 0.03 | 0.00 | 0.135 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=512] | 8 | — | — | — | 0.02 | 0.00 | 0.204 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=512] | 16 | — | — | — | 0.01 | 0.00 | 0.690 | host_schedule_scale=1.000(vision_conv2d) |

→ compute 열이 1.0에서 크게 벗어나면 host_schedule_scale 을 의심한다.
→ h2d/d2h 열이 벗어나면 bytes 정의 또는 대역폭 상수를 의심한다.
→ host_gap/sync_ms는 09부터 근사 대조가 가능하다 (04 트랩 D 갱신) — **MAPE에는 넣지 않는다**: host_gap엔 sync 반환 말고도 Python 루프 비용이 섞여 있어 정의가 정확히 같지 않다.

## 4. 정의 간 격차 (예측기에 대응값 없음)
| model | batch | A(단일) | B(버스트) | B_cold | C(지속) | pipelining_gain | throttle_ratio | throttle_ratio_cold | 예측기 오차 P/A−1 | 지속 하락 C/A |
|---|---|---|---|---|---|---|---|---|---|---|
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=128] | 1 | 0.32 | — | — | — | — | — | — | -12.9% | — |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=128] | 8 | 2.48 | — | — | — | — | — | — | -24.7% | — |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=128] | 16 | 4.81 | — | — | — | — | — | — | -19.1% | — |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=128] | 32 | 8.28 | — | — | — | — | — | — | -18.7% | — |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=128] | 64 | 10.69 | — | — | — | — | — | — | -0.3% | — |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=128] | 128 | 12.57 | — | — | — | — | — | — | +16.1% | — |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=256] | 1 | 0.32 | — | — | — | — | — | — | -10.6% | — |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=256] | 8 | 2.38 | — | — | — | — | — | — | -23.8% | — |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=256] | 16 | 4.53 | — | — | — | — | — | — | -22.2% | — |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=256] | 32 | 6.26 | 6.24 | — | 6.39 | 0.996 | 1.024 | — | -10.6% | 1.020 |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=256] | 64 | 7.30 | — | — | — | — | — | — | +9.7% | — |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=256] | 128 | 8.38 | — | — | — | — | — | — | +17.7% | — |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=512] | 1 | 0.32 | — | — | — | — | — | — | -11.7% | — |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=512] | 8 | 2.30 | — | — | — | — | — | — | -26.8% | — |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=512] | 16 | 3.45 | — | — | — | — | — | — | -16.6% | — |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=512] | 32 | 4.04 | — | — | — | — | — | — | +2.1% | — |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=512] | 64 | 4.57 | — | — | — | — | — | — | +15.7% | — |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=512] | 128 | 4.98 | — | — | — | — | — | — | +16.4% | — |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=128] | 1 | 0.16 | — | — | — | — | — | — | -14.4% | — |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=128] | 8 | 1.27 | — | — | — | — | — | — | -26.3% | — |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=128] | 16 | 2.46 | — | — | — | — | — | — | -22.1% | — |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=128] | 32 | 3.81 | — | — | — | — | — | — | -14.1% | — |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=128] | 64 | 4.82 | — | — | — | — | — | — | +6.1% | — |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=128] | 128 | 5.54 | — | — | — | — | — | — | +23.1% | — |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=256] | 1 | 0.16 | — | — | — | — | — | — | -12.1% | — |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=256] | 8 | 1.22 | — | — | — | — | — | — | -24.9% | — |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=256] | 16 | 2.24 | — | — | — | — | — | — | -21.0% | — |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=256] | 32 | 2.98 | — | — | — | — | — | — | -4.6% | — |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=256] | 64 | 3.50 | — | — | — | — | — | — | +16.8% | — |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=256] | 128 | 3.98 | — | — | — | — | — | — | +25.7% | — |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=512] | 1 | 0.16 | — | — | — | — | — | — | -13.6% | — |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=512] | 8 | 1.20 | — | — | — | — | — | — | -28.3% | — |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=512] | 16 | 1.74 | — | — | — | — | — | — | -13.7% | — |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=512] | 32 | 2.04 | — | — | — | — | — | — | +7.2% | — |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=512] | 64 | 2.34 | — | — | — | — | — | — | +23.9% | — |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=512] | 128 | 2.53 | — | — | — | — | — | — | +29.0% | — |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=128] | 1 | 0.08 | — | — | — | — | — | — | -12.1% | — |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=128] | 8 | 0.62 | — | — | — | — | — | — | -25.6% | — |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=128] | 16 | 1.12 | — | — | — | — | — | — | -19.4% | — |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=128] | 32 | 1.55 | — | — | — | — | — | — | -4.1% | — |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=128] | 64 | 1.85 | — | — | — | — | — | — | +18.8% | — |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=128] | 128 | 2.11 | — | — | — | — | — | — | +31.1% | — |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=256] | 1 | 0.08 | — | — | — | — | — | — | -14.0% | — |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=256] | 8 | 0.63 | — | — | — | — | — | — | -27.7% | — |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=256] | 16 | 1.02 | — | — | — | — | — | — | -16.8% | — |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=256] | 32 | 1.27 | — | — | — | — | — | — | +3.5% | — |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=256] | 64 | 1.49 | — | — | — | — | — | — | +24.9% | — |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=256] | 128 | 1.64 | — | — | — | — | — | — | +35.1% | — |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=512] | 1 | 0.08 | — | — | — | — | — | — | -11.3% | — |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=512] | 8 | 0.58 | — | — | — | — | — | — | -26.4% | — |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=512] | 16 | 0.80 | — | — | — | — | — | — | -8.6% | — |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=512] | 32 | 0.94 | — | — | — | — | — | — | +11.9% | — |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=512] | 64 | 1.07 | — | — | — | — | — | — | +31.8% | — |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=512] | 128 | 1.14 | — | — | — | — | — | — | +41.5% | — |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=128] | 1 | 0.43 | — | — | — | — | — | — | -17.0% | — |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=128] | 8 | 3.26 | — | — | — | — | — | — | -14.7% | — |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=128] | 16 | 6.42 | — | — | — | — | — | — | -16.0% | — |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=128] | 32 | 10.05 | — | — | — | — | — | — | -3.0% | — |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=128] | 64 | 12.67 | — | — | — | — | — | — | +17.7% | — |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=128] | 128 | 14.27 | — | — | — | — | — | — | +24.9% | — |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=256] | 1 | 0.43 | — | — | — | — | — | — | -16.9% | — |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=256] | 8 | 3.21 | — | — | — | — | — | — | -17.2% | — |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=256] | 16 | 5.77 | — | — | — | — | — | — | -13.6% | — |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=256] | 32 | 7.21 | 7.20 | — | 7.22 | 0.998 | 1.003 | — | +10.7% | 1.001 |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=256] | 64 | 8.53 | — | — | — | — | — | — | +25.3% | — |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=256] | 128 | 9.21 | — | — | — | — | — | — | +26.7% | — |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=512] | 1 | 0.43 | — | — | — | — | — | — | -16.6% | — |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=512] | 8 | 3.02 | — | — | — | — | — | — | -22.5% | — |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=512] | 16 | 3.94 | — | — | — | — | — | — | +3.5% | — |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=512] | 32 | 4.60 | — | — | — | — | — | — | +21.6% | — |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=512] | 64 | 5.15 | — | — | — | — | — | — | +26.8% | — |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=512] | 128 | 5.38 | — | — | — | — | — | — | +21.3% | — |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=128] | 1 | 0.22 | — | — | — | — | — | — | -17.6% | — |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=128] | 8 | 1.68 | — | — | — | — | — | — | -17.4% | — |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=128] | 16 | 3.18 | — | — | — | — | — | — | -14.7% | — |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=128] | 32 | 4.47 | — | — | — | — | — | — | +7.6% | — |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=128] | 64 | 5.51 | — | — | — | — | — | — | +29.7% | — |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=128] | 128 | 5.97 | — | — | — | — | — | — | +38.4% | — |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=256] | 1 | 0.21 | — | — | — | — | — | — | -16.6% | — |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=256] | 8 | 1.64 | — | — | — | — | — | — | -18.4% | — |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=256] | 16 | 2.76 | — | — | — | — | — | — | -6.5% | — |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=256] | 32 | 3.39 | — | — | — | — | — | — | +22.4% | — |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=256] | 64 | 4.00 | — | — | — | — | — | — | +37.8% | — |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=256] | 128 | 4.23 | — | — | — | — | — | — | +40.3% | — |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=512] | 1 | 0.21 | — | — | — | — | — | — | -16.3% | — |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=512] | 8 | 1.52 | — | — | — | — | — | — | -20.5% | — |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=512] | 16 | 1.95 | — | — | — | — | — | — | +12.2% | — |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=512] | 32 | 2.29 | — | — | — | — | — | — | +34.6% | — |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=512] | 64 | 2.53 | — | — | — | — | — | — | +45.8% | — |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=512] | 128 | 2.61 | — | — | — | — | — | — | +42.9% | — |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=128] | 1 | 0.11 | — | — | — | — | — | — | -17.1% | — |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=128] | 8 | 0.83 | — | — | — | — | — | — | -18.6% | — |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=128] | 16 | 1.37 | — | — | — | — | — | — | -2.7% | — |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=128] | 32 | 1.76 | — | — | — | — | — | — | +25.6% | — |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=128] | 64 | 2.10 | — | — | — | — | — | — | +44.0% | — |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=128] | 128 | 2.22 | — | — | — | — | — | — | +48.7% | — |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=256] | 1 | 0.11 | — | — | — | — | — | — | -16.0% | — |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=256] | 8 | 0.80 | — | — | — | — | — | — | -18.4% | — |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=256] | 16 | 1.18 | — | — | — | — | — | — | +6.7% | — |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=256] | 32 | 1.43 | — | — | — | — | — | — | +36.4% | — |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=256] | 64 | 1.62 | — | — | — | — | — | — | +53.3% | — |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=256] | 128 | 1.66 | — | — | — | — | — | — | +56.8% | — |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=512] | 1 | 0.11 | — | — | — | — | — | — | -18.0% | — |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=512] | 8 | 0.71 | — | — | — | — | — | — | -16.6% | — |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=512] | 16 | 0.89 | — | — | — | — | — | — | +22.0% | — |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=512] | 32 | 1.04 | — | — | — | — | — | — | +45.6% | — |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=512] | 64 | 1.12 | — | — | — | — | — | — | +62.0% | — |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=512] | 128 | 1.16 | — | — | — | — | — | — | +58.2% | — |
| facebook/opt-125m [max_new_tokens=128, seq_len=128] | 1 | 1.09 | — | — | — | — | — | — | +5.3% | — |
| facebook/opt-125m [max_new_tokens=128, seq_len=128] | 8 | 8.44 | — | — | — | — | — | — | +6.8% | — |
| facebook/opt-125m [max_new_tokens=128, seq_len=128] | 16 | 16.55 | — | — | — | — | — | — | +5.7% | — |
| facebook/opt-125m [max_new_tokens=128, seq_len=128] | 32 | 28.52 | — | — | — | — | — | — | +5.7% | — |
| facebook/opt-125m [max_new_tokens=128, seq_len=128] | 64 | 42.44 | — | — | — | — | — | — | +7.3% | — |
| facebook/opt-125m [max_new_tokens=128, seq_len=128] | 128 | 54.97 | — | — | — | — | — | — | -13.8% | — |
| facebook/opt-125m [max_new_tokens=128, seq_len=256] | 1 | 1.07 | — | — | — | — | — | — | +6.5% | — |
| facebook/opt-125m [max_new_tokens=128, seq_len=256] | 8 | 8.36 | — | — | — | — | — | — | +7.1% | — |
| facebook/opt-125m [max_new_tokens=128, seq_len=256] | 16 | 14.90 | — | — | — | — | — | — | +10.4% | — |
| facebook/opt-125m [max_new_tokens=128, seq_len=256] | 32 | 22.41 | 22.52 | — | 22.49 | 1.005 | 0.999 | — | -0.1% | 1.003 |
| facebook/opt-125m [max_new_tokens=128, seq_len=256] | 64 | 30.88 | — | — | — | — | — | — | -8.2% | — |
| facebook/opt-125m [max_new_tokens=128, seq_len=256] | 128 | 36.41 | — | — | — | — | — | — | -18.1% | — |
| facebook/opt-125m [max_new_tokens=128, seq_len=512] | 1 | 1.09 | — | — | — | — | — | — | +4.7% | — |
| facebook/opt-125m [max_new_tokens=128, seq_len=512] | 8 | 7.62 | — | — | — | — | — | — | +7.4% | — |
| facebook/opt-125m [max_new_tokens=128, seq_len=512] | 16 | 11.68 | — | — | — | — | — | — | +13.7% | — |
| facebook/opt-125m [max_new_tokens=128, seq_len=512] | 32 | 16.05 | — | — | — | — | — | — | -10.6% | — |
| facebook/opt-125m [max_new_tokens=128, seq_len=512] | 64 | 19.21 | — | — | — | — | — | — | -16.9% | — |
| facebook/opt-125m [max_new_tokens=128, seq_len=512] | 128 | 20.45 | — | — | — | — | — | — | -18.1% | — |
| facebook/opt-125m [max_new_tokens=256, seq_len=128] | 1 | 0.55 | — | — | — | — | — | — | +4.7% | — |
| facebook/opt-125m [max_new_tokens=256, seq_len=128] | 8 | 4.24 | — | — | — | — | — | — | +6.5% | — |
| facebook/opt-125m [max_new_tokens=256, seq_len=128] | 16 | 7.97 | — | — | — | — | — | — | +7.9% | — |
| facebook/opt-125m [max_new_tokens=256, seq_len=128] | 32 | 12.93 | — | — | — | — | — | — | +2.1% | — |
| facebook/opt-125m [max_new_tokens=256, seq_len=128] | 64 | 18.74 | — | — | — | — | — | — | -2.9% | — |
| facebook/opt-125m [max_new_tokens=256, seq_len=128] | 128 | 23.26 | — | — | — | — | — | — | -17.6% | — |
| facebook/opt-125m [max_new_tokens=256, seq_len=256] | 1 | 0.55 | — | — | — | — | — | — | +4.2% | — |
| facebook/opt-125m [max_new_tokens=256, seq_len=256] | 8 | 4.19 | — | — | — | — | — | — | +7.1% | — |
| facebook/opt-125m [max_new_tokens=256, seq_len=256] | 16 | 7.22 | — | — | — | — | — | — | +12.9% | — |
| facebook/opt-125m [max_new_tokens=256, seq_len=256] | 32 | 10.84 | — | — | — | — | — | — | -5.1% | — |
| facebook/opt-125m [max_new_tokens=256, seq_len=256] | 64 | 14.58 | — | — | — | — | — | — | -14.3% | — |
| facebook/opt-125m [max_new_tokens=256, seq_len=256] | 128 | 16.54 | — | — | — | — | — | — | -20.0% | — |
| facebook/opt-125m [max_new_tokens=256, seq_len=512] | 1 | 0.53 | — | — | — | — | — | — | +7.8% | — |
| facebook/opt-125m [max_new_tokens=256, seq_len=512] | 8 | 3.70 | — | — | — | — | — | — | +7.9% | — |
| facebook/opt-125m [max_new_tokens=256, seq_len=512] | 16 | 5.75 | — | — | — | — | — | — | +10.3% | — |
| facebook/opt-125m [max_new_tokens=256, seq_len=512] | 32 | 7.99 | — | — | — | — | — | — | -13.6% | — |
| facebook/opt-125m [max_new_tokens=256, seq_len=512] | 64 | 9.62 | — | — | — | — | — | — | -19.5% | — |
| facebook/opt-125m [max_new_tokens=256, seq_len=512] | 128 | 10.18 | — | — | — | — | — | — | -19.8% | — |
| facebook/opt-125m [max_new_tokens=512, seq_len=128] | 1 | 0.27 | — | — | — | — | — | — | +6.7% | — |
| facebook/opt-125m [max_new_tokens=512, seq_len=128] | 8 | 2.04 | — | — | — | — | — | — | +9.2% | — |
| facebook/opt-125m [max_new_tokens=512, seq_len=128] | 16 | 3.58 | — | — | — | — | — | — | +12.8% | — |
| facebook/opt-125m [max_new_tokens=512, seq_len=128] | 32 | 5.49 | — | — | — | — | — | — | -4.9% | — |
| facebook/opt-125m [max_new_tokens=512, seq_len=128] | 64 | 7.42 | — | — | — | — | — | — | -13.4% | — |
| facebook/opt-125m [max_new_tokens=512, seq_len=128] | 128 | 8.60 | — | — | — | — | — | — | -20.8% | — |
| facebook/opt-125m [max_new_tokens=512, seq_len=256] | 1 | 0.27 | — | — | — | — | — | — | +4.2% | — |
| facebook/opt-125m [max_new_tokens=512, seq_len=256] | 8 | 2.01 | — | — | — | — | — | — | +6.4% | — |
| facebook/opt-125m [max_new_tokens=512, seq_len=256] | 16 | 3.30 | — | — | — | — | — | — | +10.5% | — |
| facebook/opt-125m [max_new_tokens=512, seq_len=256] | 32 | 4.77 | — | — | — | — | — | — | -11.1% | — |
| facebook/opt-125m [max_new_tokens=512, seq_len=256] | 64 | 6.03 | — | — | — | — | — | — | -18.1% | — |
| facebook/opt-125m [max_new_tokens=512, seq_len=256] | 128 | 6.61 | — | — | — | — | — | — | -20.8% | — |
| facebook/opt-125m [max_new_tokens=512, seq_len=512] | 1 | 0.27 | — | — | — | — | — | — | +5.6% | — |
| facebook/opt-125m [max_new_tokens=512, seq_len=512] | 8 | 1.80 | — | — | — | — | — | — | +3.0% | — |
| facebook/opt-125m [max_new_tokens=512, seq_len=512] | 16 | 2.71 | — | — | — | — | — | — | +2.3% | — |
| facebook/opt-125m [max_new_tokens=512, seq_len=512] | 32 | 3.67 | — | — | — | — | — | — | -17.4% | — |
| facebook/opt-125m [max_new_tokens=512, seq_len=512] | 64 | 4.27 | — | — | — | — | — | — | -20.4% | — |
| facebook/opt-125m [max_new_tokens=512, seq_len=512] | 128 | 4.49 | — | — | — | — | — | — | -20.1% | — |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=128] | 1 | 0.25 | — | — | — | — | — | — | +5.9% | — |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=128] | 8 | 1.89 | — | — | — | — | — | — | -11.2% | — |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=128] | 16 | 3.64 | — | — | — | — | — | — | -5.6% | — |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=128] | 32 | 4.57 | — | — | — | — | — | — | +7.2% | — |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=128] | 64 | 5.06 | — | — | — | — | — | — | +24.9% | — |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=256] | 1 | 0.13 | — | — | — | — | — | — | +4.1% | — |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=256] | 8 | 0.95 | — | — | — | — | — | — | -18.1% | — |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=256] | 16 | 1.62 | — | — | — | — | — | — | -7.6% | — |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=256] | 32 | 1.93 | — | — | — | — | — | — | +2.4% | — |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=256] | 64 | 2.11 | — | — | — | — | — | — | +13.7% | — |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=512] | 1 | 0.06 | — | — | — | — | — | — | +3.9% | — |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=512] | 8 | 0.44 | — | — | — | — | — | — | -25.7% | — |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=512] | 16 | 0.63 | — | — | — | — | — | — | -12.0% | — |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=512] | 32 | 0.72 | — | — | — | — | — | — | -4.0% | — |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=128] | 1 | 0.25 | — | — | — | — | — | — | +7.2% | — |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=128] | 8 | 1.85 | — | — | — | — | — | — | -14.9% | — |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=128] | 16 | 2.57 | — | — | — | — | — | — | +18.9% | — |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=128] | 32 | 2.84 | 2.83 | — | 2.83 | 0.999 | 1.000 | — | +42.7% | 0.999 |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=128] | 64 | 3.11 | — | — | — | — | — | — | +60.4% | — |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=256] | 1 | 0.12 | — | — | — | — | — | — | +8.2% | — |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=256] | 8 | 0.91 | — | — | — | — | — | — | -18.7% | — |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=256] | 16 | 1.19 | — | — | — | — | — | — | +16.1% | — |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=256] | 32 | 1.30 | — | — | — | — | — | — | +33.6% | — |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=512] | 1 | 0.06 | — | — | — | — | — | — | +5.9% | — |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=512] | 8 | 0.41 | — | — | — | — | — | — | -22.4% | — |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=512] | 16 | 0.49 | — | — | — | — | — | — | +6.5% | — |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=512] | 32 | 0.53 | — | — | — | — | — | — | +19.3% | — |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=128] | 1 | 0.25 | — | — | — | — | — | — | +9.0% | — |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=128] | 8 | 1.35 | — | — | — | — | — | — | -0.2% | — |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=128] | 16 | 1.54 | — | — | — | — | — | — | +52.1% | — |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=128] | 32 | 1.68 | — | — | — | — | — | — | +75.5% | — |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=256] | 1 | 0.12 | — | — | — | — | — | — | +8.7% | — |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=256] | 8 | 0.68 | — | — | — | — | — | — | -3.5% | — |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=256] | 16 | 0.76 | — | — | — | — | — | — | +48.8% | — |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=256] | 32 | 0.82 | — | — | — | — | — | — | +67.7% | — |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=512] | 1 | 0.06 | — | — | — | — | — | — | +7.2% | — |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=512] | 8 | 0.31 | — | — | — | — | — | — | -7.0% | — |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=512] | 16 | 0.34 | — | — | — | — | — | — | +34.7% | — |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=128] | 1 | 0.49 | — | — | — | — | — | — | +23.1% | — |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=128] | 8 | 3.78 | — | — | — | — | — | — | +14.7% | — |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=128] | 16 | 7.44 | — | — | — | — | — | — | +15.9% | — |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=128] | 32 | 14.95 | — | — | — | — | — | — | +14.7% | — |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=128] | 64 | 29.39 | — | — | — | — | — | — | +10.3% | — |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=128] | 128 | 53.47 | — | — | — | — | — | — | -4.8% | — |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=256] | 1 | 0.24 | — | — | — | — | — | — | +25.3% | — |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=256] | 8 | 1.82 | — | — | — | — | — | — | +19.6% | — |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=256] | 16 | 3.62 | — | — | — | — | — | — | +18.6% | — |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=256] | 32 | 7.25 | — | — | — | — | — | — | +15.7% | — |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=256] | 64 | 14.30 | — | — | — | — | — | — | +5.1% | — |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=256] | 128 | 22.67 | — | — | — | — | — | — | -4.7% | — |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=512] | 1 | 0.12 | — | — | — | — | — | — | +23.5% | — |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=512] | 8 | 0.92 | — | — | — | — | — | — | +18.6% | — |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=512] | 16 | 1.84 | — | — | — | — | — | — | +14.6% | — |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=512] | 32 | 3.65 | — | — | — | — | — | — | +5.5% | — |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=512] | 64 | 6.63 | — | — | — | — | — | — | -10.0% | — |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=512] | 128 | 8.28 | — | — | — | — | — | — | -8.7% | — |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=128] | 1 | 0.48 | — | — | — | — | — | — | +26.9% | — |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=128] | 8 | 3.64 | — | — | — | — | — | — | +19.8% | — |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=128] | 16 | 7.24 | — | — | — | — | — | — | +18.4% | — |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=128] | 32 | 13.98 | 14.24 | — | 14.07 | 1.018 | 0.988 | — | +15.5% | 1.006 |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=128] | 64 | 26.70 | — | — | — | — | — | — | +10.7% | — |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=128] | 128 | 32.44 | — | — | — | — | — | — | +34.3% | — |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=256] | 1 | 0.24 | — | — | — | — | — | — | +23.2% | — |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=256] | 8 | 1.82 | — | — | — | — | — | — | +19.9% | — |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=256] | 16 | 3.65 | — | — | — | — | — | — | +17.7% | — |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=256] | 32 | 7.16 | — | — | — | — | — | — | +11.2% | — |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=256] | 64 | 13.60 | — | — | — | — | — | — | +5.4% | — |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=256] | 128 | 14.86 | — | — | — | — | — | — | +28.9% | — |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=512] | 1 | 0.12 | — | — | — | — | — | — | +25.7% | — |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=512] | 8 | 0.91 | — | — | — | — | — | — | +20.1% | — |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=512] | 16 | 1.81 | — | — | — | — | — | — | +16.7% | — |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=512] | 32 | 3.61 | — | — | — | — | — | — | +3.0% | — |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=512] | 64 | 5.79 | — | — | — | — | — | — | -0.6% | — |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=512] | 128 | 6.03 | — | — | — | — | — | — | +15.6% | — |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=128] | 1 | 0.48 | — | — | — | — | — | — | +25.8% | — |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=128] | 8 | 3.63 | — | — | — | — | — | — | +17.4% | — |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=128] | 16 | 6.96 | — | — | — | — | — | — | +17.9% | — |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=128] | 32 | 12.91 | — | — | — | — | — | — | +11.2% | — |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=128] | 64 | 17.17 | — | — | — | — | — | — | +45.0% | — |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=128] | 128 | 17.73 | — | — | — | — | — | — | +63.1% | — |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=256] | 1 | 0.24 | — | — | — | — | — | — | +26.7% | — |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=256] | 8 | 1.79 | — | — | — | — | — | — | +20.8% | — |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=256] | 16 | 3.53 | — | — | — | — | — | — | +18.9% | — |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=256] | 32 | 6.83 | — | — | — | — | — | — | +9.0% | — |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=256] | 64 | 8.73 | — | — | — | — | — | — | +46.7% | — |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=256] | 128 | 8.89 | — | — | — | — | — | — | +61.0% | — |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=512] | 1 | 0.12 | — | — | — | — | — | — | +22.6% | — |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=512] | 8 | 0.92 | — | — | — | — | — | — | +17.9% | — |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=512] | 16 | 1.83 | — | — | — | — | — | — | +14.5% | — |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=512] | 32 | 3.50 | — | — | — | — | — | — | +0.1% | — |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=512] | 64 | 3.90 | — | — | — | — | — | — | +34.7% | — |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=512] | 128 | 3.98 | — | — | — | — | — | — | +45.1% | — |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=128] | 1 | 0.88 | — | — | — | — | — | — | +19.9% | — |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=128] | 8 | 6.75 | — | — | — | — | — | — | +22.8% | — |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=128] | 16 | 13.53 | — | — | — | — | — | — | +22.8% | — |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=128] | 32 | 27.16 | — | — | — | — | — | — | +22.1% | — |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=128] | 64 | 53.98 | — | — | — | — | — | — | +21.1% | — |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=128] | 128 | 106.22 | — | — | — | — | — | — | +17.0% | — |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=256] | 1 | 0.44 | — | — | — | — | — | — | +22.0% | — |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=256] | 8 | 3.35 | — | — | — | — | — | — | +24.2% | — |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=256] | 16 | 6.74 | — | — | — | — | — | — | +23.7% | — |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=256] | 32 | 13.32 | — | — | — | — | — | — | +24.6% | — |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=256] | 64 | 26.69 | — | — | — | — | — | — | +15.8% | — |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=256] | 128 | 51.99 | — | — | — | — | — | — | +7.3% | — |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=512] | 1 | 0.22 | — | — | — | — | — | — | +21.6% | — |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=512] | 8 | 1.68 | — | — | — | — | — | — | +23.9% | — |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=512] | 16 | 3.33 | — | — | — | — | — | — | +25.0% | — |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=512] | 32 | 6.65 | — | — | — | — | — | — | +23.3% | — |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=512] | 64 | 13.26 | — | — | — | — | — | — | -3.6% | — |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=512] | 128 | 21.68 | — | — | — | — | — | — | -7.5% | — |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=128] | 1 | 0.88 | — | — | — | — | — | — | +20.0% | — |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=128] | 8 | 6.68 | — | — | — | — | — | — | +23.9% | — |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=128] | 16 | 13.44 | — | — | — | — | — | — | +23.5% | — |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=128] | 32 | 26.57 | 26.29 | — | 26.62 | 0.990 | 1.012 | — | +22.8% | 1.002 |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=128] | 64 | 51.38 | — | — | — | — | — | — | +20.3% | — |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=128] | 128 | 93.09 | — | — | — | — | — | — | +5.4% | — |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=256] | 1 | 0.44 | — | — | — | — | — | — | +21.1% | — |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=256] | 8 | 3.30 | — | — | — | — | — | — | +25.8% | — |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=256] | 16 | 6.67 | — | — | — | — | — | — | +24.8% | — |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=256] | 32 | 13.17 | — | — | — | — | — | — | +24.5% | — |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=256] | 64 | 26.16 | — | — | — | — | — | — | +13.5% | — |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=256] | 128 | 43.59 | — | — | — | — | — | — | +1.1% | — |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=512] | 1 | 0.22 | — | — | — | — | — | — | +19.2% | — |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=512] | 8 | 1.72 | — | — | — | — | — | — | +21.0% | — |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=512] | 16 | 3.38 | — | — | — | — | — | — | +23.0% | — |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=512] | 32 | 6.74 | — | — | — | — | — | — | +19.9% | — |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=512] | 64 | 13.00 | — | — | — | — | — | — | -4.5% | — |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=512] | 128 | 17.72 | — | — | — | — | — | — | -2.2% | — |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=128] | 1 | 0.88 | — | — | — | — | — | — | +19.9% | — |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=128] | 8 | 6.72 | — | — | — | — | — | — | +22.2% | — |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=128] | 16 | 13.20 | — | — | — | — | — | — | +22.2% | — |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=128] | 32 | 25.35 | — | — | — | — | — | — | +21.7% | — |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=128] | 64 | 46.21 | — | — | — | — | — | — | +5.9% | — |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=128] | 128 | 53.24 | — | — | — | — | — | — | +35.4% | — |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=256] | 1 | 0.45 | — | — | — | — | — | — | +18.2% | — |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=256] | 8 | 3.37 | — | — | — | — | — | — | +22.7% | — |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=256] | 16 | 6.81 | — | — | — | — | — | — | +20.6% | — |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=256] | 32 | 13.18 | — | — | — | — | — | — | +18.5% | — |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=256] | 64 | 25.12 | — | — | — | — | — | — | -4.8% | — |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=256] | 128 | 26.75 | — | — | — | — | — | — | +38.6% | — |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=512] | 1 | 0.22 | — | — | — | — | — | — | +21.0% | — |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=512] | 8 | 1.66 | — | — | — | — | — | — | +25.2% | — |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=512] | 16 | 3.30 | — | — | — | — | — | — | +25.4% | — |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=512] | 32 | 6.54 | — | — | — | — | — | — | +11.8% | — |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=512] | 64 | 11.42 | — | — | — | — | — | — | -6.8% | — |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=512] | 128 | 11.90 | — | — | — | — | — | — | +29.3% | — |
| google/mobilenet_v2_1.0_224 [resolution=128] | 1 | 149.11 | — | — | — | — | — | — | — | — |
| google/mobilenet_v2_1.0_224 [resolution=128] | 8 | 1188.96 | — | — | — | — | — | — | — | — |
| google/mobilenet_v2_1.0_224 [resolution=128] | 16 | 2366.44 | — | — | — | — | — | — | — | — |
| google/mobilenet_v2_1.0_224 [resolution=128] | 32 | 4704.04 | — | — | — | — | — | — | — | — |
| google/mobilenet_v2_1.0_224 [resolution=128] | 64 | 9378.28 | — | — | — | — | — | — | — | — |
| google/mobilenet_v2_1.0_224 [resolution=128] | 128 | 7558.19 | — | — | — | — | — | — | — | — |
| google/mobilenet_v2_1.0_224 [resolution=224] | 1 | 144.41 | — | — | — | — | — | — | — | — |
| google/mobilenet_v2_1.0_224 [resolution=224] | 8 | 1172.12 | — | — | — | — | — | — | — | — |
| google/mobilenet_v2_1.0_224 [resolution=224] | 16 | 2327.64 | — | — | — | — | — | — | — | — |
| google/mobilenet_v2_1.0_224 [resolution=224] | 32 | 2895.88 | 2913.53 | — | 2914.07 | 1.006 | 1.000 | — | — | 1.006 |
| google/mobilenet_v2_1.0_224 [resolution=224] | 64 | 2446.36 | — | — | — | — | — | — | — | — |
| google/mobilenet_v2_1.0_224 [resolution=224] | 128 | 2147.49 | — | — | — | — | — | — | — | — |
| google/mobilenet_v2_1.0_224 [resolution=256] | 1 | 147.35 | — | — | — | — | — | — | — | — |
| google/mobilenet_v2_1.0_224 [resolution=256] | 8 | 1177.12 | — | — | — | — | — | — | — | — |
| google/mobilenet_v2_1.0_224 [resolution=256] | 16 | 2404.82 | — | — | — | — | — | — | — | — |
| google/mobilenet_v2_1.0_224 [resolution=256] | 32 | 2088.08 | — | — | — | — | — | — | — | — |
| google/mobilenet_v2_1.0_224 [resolution=256] | 64 | 1850.42 | — | — | — | — | — | — | — | — |
| google/mobilenet_v2_1.0_224 [resolution=256] | 128 | 1588.13 | — | — | — | — | — | — | — | — |
| google/mobilenet_v2_1.0_224 [resolution=512] | 1 | 146.99 | — | — | — | — | — | — | — | — |
| google/mobilenet_v2_1.0_224 [resolution=512] | 8 | 538.61 | — | — | — | — | — | — | — | — |
| google/mobilenet_v2_1.0_224 [resolution=512] | 16 | 475.94 | — | — | — | — | — | — | — | — |
| google/mobilenet_v2_1.0_224 [resolution=512] | 32 | 407.52 | — | — | — | — | — | — | — | — |
| google/mobilenet_v2_1.0_224 [resolution=512] | 64 | 376.74 | — | — | — | — | — | — | — | — |
| google/mobilenet_v2_1.0_224 [resolution=512] | 128 | 369.69 | — | — | — | — | — | — | — | — |
| google/vit-large-patch16-224 | 1 | 107.00 | — | — | — | — | — | — | -11.7% | — |
| google/vit-large-patch16-224 | 8 | 284.94 | — | — | — | — | — | — | +9.6% | — |
| google/vit-large-patch16-224 | 16 | 282.84 | — | — | — | — | — | — | +8.8% | — |
| google/vit-large-patch16-224 | 32 | 273.97 | 273.18 | — | 271.74 | 0.997 | 0.995 | — | +13.7% | 0.992 |
| google/vit-large-patch16-224 | 64 | 267.69 | — | — | — | — | — | — | +9.9% | — |
| google/vit-large-patch16-224 | 128 | 263.02 | — | — | — | — | — | — | +7.8% | — |
| microsoft/resnet-18 [resolution=128] | 1 | 401.45 | — | — | — | — | — | — | +40.4% | — |
| microsoft/resnet-18 [resolution=128] | 8 | 3186.01 | — | — | — | — | — | — | +41.6% | — |
| microsoft/resnet-18 [resolution=128] | 16 | 6384.45 | — | — | — | — | — | — | +41.3% | — |
| microsoft/resnet-18 [resolution=128] | 32 | 13057.08 | — | — | — | — | — | — | +15.2% | — |
| microsoft/resnet-18 [resolution=128] | 64 | 13372.02 | — | — | — | — | — | — | +18.8% | — |
| microsoft/resnet-18 [resolution=128] | 128 | 13442.98 | — | — | — | — | — | — | +3.0% | — |
| microsoft/resnet-18 [resolution=224] | 1 | 398.58 | — | — | — | — | — | — | +41.3% | — |
| microsoft/resnet-18 [resolution=224] | 8 | 3221.27 | — | — | — | — | — | — | +35.7% | — |
| microsoft/resnet-18 [resolution=224] | 16 | 4836.67 | — | — | — | — | — | — | +8.2% | — |
| microsoft/resnet-18 [resolution=224] | 32 | 4493.94 | 4572.80 | — | 4578.58 | 1.018 | 1.001 | — | +15.4% | 1.019 |
| microsoft/resnet-18 [resolution=224] | 64 | 4443.14 | — | — | — | — | — | — | +3.6% | — |
| microsoft/resnet-18 [resolution=224] | 128 | 3865.27 | — | — | — | — | — | — | +5.4% | — |
| microsoft/resnet-18 [resolution=256] | 1 | 405.21 | — | — | — | — | — | — | +39.1% | — |
| microsoft/resnet-18 [resolution=256] | 8 | 3237.36 | — | — | — | — | — | — | +17.2% | — |
| microsoft/resnet-18 [resolution=256] | 16 | 3525.96 | — | — | — | — | — | — | +14.5% | — |
| microsoft/resnet-18 [resolution=256] | 32 | 3433.07 | — | — | — | — | — | — | +6.8% | — |
| microsoft/resnet-18 [resolution=256] | 64 | 3047.64 | — | — | — | — | — | — | +8.4% | — |
| microsoft/resnet-18 [resolution=256] | 128 | 2889.01 | — | — | — | — | — | — | +4.4% | — |
| microsoft/resnet-18 [resolution=512] | 1 | 403.51 | — | — | — | — | — | — | +39.7% | — |
| microsoft/resnet-18 [resolution=512] | 8 | 887.55 | — | — | — | — | — | — | +4.2% | — |
| microsoft/resnet-18 [resolution=512] | 16 | 800.67 | — | — | — | — | — | — | +4.0% | — |
| microsoft/resnet-18 [resolution=512] | 32 | 723.12 | — | — | — | — | — | — | +5.2% | — |
| microsoft/resnet-18 [resolution=512] | 64 | 700.72 | — | — | — | — | — | — | +3.2% | — |
| microsoft/resnet-18 [resolution=512] | 128 | 688.27 | — | — | — | — | — | — | +1.0% | — |
| microsoft/resnet-50 [resolution=128] | 1 | 167.73 | — | — | — | — | — | — | +32.1% | — |
| microsoft/resnet-50 [resolution=128] | 8 | 1379.72 | — | — | — | — | — | — | +28.5% | — |
| microsoft/resnet-50 [resolution=128] | 16 | 2764.39 | — | — | — | — | — | — | +28.3% | — |
| microsoft/resnet-50 [resolution=128] | 32 | 4729.99 | — | — | — | — | — | — | +29.0% | — |
| microsoft/resnet-50 [resolution=128] | 64 | 4527.14 | — | — | — | — | — | — | +21.4% | — |
| microsoft/resnet-50 [resolution=128] | 128 | 4019.07 | — | — | — | — | — | — | +13.3% | — |
| microsoft/resnet-50 [resolution=224] | 1 | 169.91 | — | — | — | — | — | — | +30.3% | — |
| microsoft/resnet-50 [resolution=224] | 8 | 1398.88 | — | — | — | — | — | — | +26.7% | — |
| microsoft/resnet-50 [resolution=224] | 16 | 1697.59 | — | — | — | — | — | — | +17.0% | — |
| microsoft/resnet-50 [resolution=224] | 32 | 1448.20 | 1452.20 | — | 1450.67 | 1.003 | 0.999 | — | +14.3% | 1.002 |
| microsoft/resnet-50 [resolution=224] | 64 | 1336.98 | — | — | — | — | — | — | +6.6% | — |
| microsoft/resnet-50 [resolution=224] | 128 | 1213.65 | — | — | — | — | — | — | +6.5% | — |
| microsoft/resnet-50 [resolution=256] | 1 | 173.75 | — | — | — | — | — | — | +27.5% | — |
| microsoft/resnet-50 [resolution=256] | 8 | 1341.68 | — | — | — | — | — | — | +16.9% | — |
| microsoft/resnet-50 [resolution=256] | 16 | 1235.19 | — | — | — | — | — | — | +15.2% | — |
| microsoft/resnet-50 [resolution=256] | 32 | 1069.21 | — | — | — | — | — | — | +8.9% | — |
| microsoft/resnet-50 [resolution=256] | 64 | 978.63 | — | — | — | — | — | — | +5.4% | — |
| microsoft/resnet-50 [resolution=256] | 128 | 922.31 | — | — | — | — | — | — | +5.1% | — |
| microsoft/resnet-50 [resolution=512] | 1 | 181.21 | — | — | — | — | — | — | +22.2% | — |
| microsoft/resnet-50 [resolution=512] | 8 | 274.06 | — | — | — | — | — | — | +8.2% | — |
| microsoft/resnet-50 [resolution=512] | 16 | 247.98 | — | — | — | — | — | — | +5.2% | — |
| microsoft/resnet-50 [resolution=512] | 32 | 233.16 | — | — | — | — | — | — | +4.5% | — |
| microsoft/resnet-50 [resolution=512] | 64 | 228.70 | — | — | — | — | — | — | +2.9% | — |
| microsoft/resnet-50 [resolution=512] | 128 | 228.42 | — | — | — | — | — | — | +1.4% | — |
| openai-community/gpt2 [max_new_tokens=128, seq_len=128] | 1 | 1.29 | — | — | — | — | — | — | +2.3% | — |
| openai-community/gpt2 [max_new_tokens=128, seq_len=128] | 8 | 9.83 | — | — | — | — | — | — | +4.9% | — |
| openai-community/gpt2 [max_new_tokens=128, seq_len=128] | 16 | 19.47 | — | — | — | — | — | — | +5.3% | — |
| openai-community/gpt2 [max_new_tokens=128, seq_len=128] | 32 | 37.90 | — | — | — | — | — | — | -8.2% | — |
| openai-community/gpt2 [max_new_tokens=128, seq_len=128] | 64 | 48.79 | — | — | — | — | — | — | +9.7% | — |
| openai-community/gpt2 [max_new_tokens=128, seq_len=128] | 128 | 50.22 | — | — | — | — | — | — | +8.8% | — |
| openai-community/gpt2 [max_new_tokens=128, seq_len=256] | 1 | 1.27 | — | — | — | — | — | — | +3.4% | — |
| openai-community/gpt2 [max_new_tokens=128, seq_len=256] | 8 | 9.59 | — | — | — | — | — | — | +6.7% | — |
| openai-community/gpt2 [max_new_tokens=128, seq_len=256] | 16 | 18.88 | — | — | — | — | — | — | +4.6% | — |
| openai-community/gpt2 [max_new_tokens=128, seq_len=256] | 32 | 29.28 | 29.15 | — | 29.25 | 0.996 | 1.003 | — | -11.7% | 0.999 |
| openai-community/gpt2 [max_new_tokens=128, seq_len=256] | 64 | 30.56 | — | — | — | — | — | — | +3.4% | — |
| openai-community/gpt2 [max_new_tokens=128, seq_len=256] | 128 | 31.54 | — | — | — | — | — | — | +2.3% | — |
| openai-community/gpt2 [max_new_tokens=128, seq_len=512] | 1 | 1.28 | — | — | — | — | — | — | — | — |
| openai-community/gpt2 [max_new_tokens=128, seq_len=512] | 8 | 9.61 | — | — | — | — | — | — | — | — |
| openai-community/gpt2 [max_new_tokens=128, seq_len=512] | 16 | 15.92 | — | — | — | — | — | — | — | — |
| openai-community/gpt2 [max_new_tokens=128, seq_len=512] | 32 | 16.91 | — | — | — | — | — | — | — | — |
| openai-community/gpt2 [max_new_tokens=128, seq_len=512] | 64 | 17.67 | — | — | — | — | — | — | — | — |
| openai-community/gpt2 [max_new_tokens=128, seq_len=512] | 128 | 18.19 | — | — | — | — | — | — | — | — |
| openai-community/gpt2 [max_new_tokens=256, seq_len=128] | 1 | 0.64 | — | — | — | — | — | — | +2.7% | — |
| openai-community/gpt2 [max_new_tokens=256, seq_len=128] | 8 | 4.98 | — | — | — | — | — | — | +3.5% | — |
| openai-community/gpt2 [max_new_tokens=256, seq_len=128] | 16 | 9.87 | — | — | — | — | — | — | +3.8% | — |
| openai-community/gpt2 [max_new_tokens=256, seq_len=128] | 32 | 17.46 | — | — | — | — | — | — | -11.6% | — |
| openai-community/gpt2 [max_new_tokens=256, seq_len=128] | 64 | 20.28 | — | — | — | — | — | — | +3.9% | — |
| openai-community/gpt2 [max_new_tokens=256, seq_len=128] | 128 | 21.20 | — | — | — | — | — | — | +1.7% | — |
| openai-community/gpt2 [max_new_tokens=256, seq_len=256] | 1 | 0.64 | — | — | — | — | — | — | +2.7% | — |
| openai-community/gpt2 [max_new_tokens=256, seq_len=256] | 8 | 4.94 | — | — | — | — | — | — | +3.8% | — |
| openai-community/gpt2 [max_new_tokens=256, seq_len=256] | 16 | 9.77 | — | — | — | — | — | — | +2.6% | — |
| openai-community/gpt2 [max_new_tokens=256, seq_len=256] | 32 | 13.32 | — | — | — | — | — | — | -9.2% | — |
| openai-community/gpt2 [max_new_tokens=256, seq_len=256] | 64 | 13.68 | — | — | — | — | — | — | +2.2% | — |
| openai-community/gpt2 [max_new_tokens=256, seq_len=256] | 128 | 14.21 | — | — | — | — | — | — | +0.6% | — |
| openai-community/gpt2 [max_new_tokens=256, seq_len=512] | 1 | 0.65 | — | — | — | — | — | — | — | — |
| openai-community/gpt2 [max_new_tokens=256, seq_len=512] | 8 | 4.92 | — | — | — | — | — | — | — | — |
| openai-community/gpt2 [max_new_tokens=256, seq_len=512] | 16 | 7.78 | — | — | — | — | — | — | — | — |
| openai-community/gpt2 [max_new_tokens=256, seq_len=512] | 32 | 8.33 | — | — | — | — | — | — | — | — |
| openai-community/gpt2 [max_new_tokens=256, seq_len=512] | 64 | 8.72 | — | — | — | — | — | — | — | — |
| openai-community/gpt2 [max_new_tokens=256, seq_len=512] | 128 | 8.78 | — | — | — | — | — | — | — | — |
| openai-community/gpt2 [max_new_tokens=512, seq_len=128] | 1 | 0.32 | — | — | — | — | — | — | — | — |
| openai-community/gpt2 [max_new_tokens=512, seq_len=128] | 8 | 2.47 | — | — | — | — | — | — | — | — |
| openai-community/gpt2 [max_new_tokens=512, seq_len=128] | 16 | 4.81 | — | — | — | — | — | — | — | — |
| openai-community/gpt2 [max_new_tokens=512, seq_len=128] | 32 | 6.61 | — | — | — | — | — | — | — | — |
| openai-community/gpt2 [max_new_tokens=512, seq_len=128] | 64 | 7.12 | — | — | — | — | — | — | — | — |
| openai-community/gpt2 [max_new_tokens=512, seq_len=128] | 128 | 7.40 | — | — | — | — | — | — | — | — |
| openai-community/gpt2 [max_new_tokens=512, seq_len=256] | 1 | 0.33 | — | — | — | — | — | — | — | — |
| openai-community/gpt2 [max_new_tokens=512, seq_len=256] | 8 | 2.53 | — | — | — | — | — | — | — | — |
| openai-community/gpt2 [max_new_tokens=512, seq_len=256] | 16 | 4.48 | — | — | — | — | — | — | — | — |
| openai-community/gpt2 [max_new_tokens=512, seq_len=256] | 32 | 5.22 | — | — | — | — | — | — | — | — |
| openai-community/gpt2 [max_new_tokens=512, seq_len=256] | 64 | 5.45 | — | — | — | — | — | — | — | — |
| openai-community/gpt2 [max_new_tokens=512, seq_len=256] | 128 | 5.62 | — | — | — | — | — | — | — | — |
| openai-community/gpt2 [max_new_tokens=512, seq_len=512] | 1 | 0.32 | — | — | — | — | — | — | — | — |
| openai-community/gpt2 [max_new_tokens=512, seq_len=512] | 8 | 2.47 | — | — | — | — | — | — | — | — |
| openai-community/gpt2 [max_new_tokens=512, seq_len=512] | 16 | 3.40 | — | — | — | — | — | — | — | — |
| openai-community/gpt2 [max_new_tokens=512, seq_len=512] | 32 | 3.57 | — | — | — | — | — | — | — | — |
| openai-community/gpt2 [max_new_tokens=512, seq_len=512] | 64 | 3.73 | — | — | — | — | — | — | — | — |
| openai-community/gpt2 [max_new_tokens=512, seq_len=512] | 128 | 3.83 | — | — | — | — | — | — | — | — |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=128] | 1 | 0.70 | — | — | — | — | — | — | +31.7% | — |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=128] | 8 | 5.34 | — | — | — | — | — | — | +34.2% | — |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=128] | 16 | 10.52 | — | — | — | — | — | — | +20.9% | — |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=128] | 32 | 16.97 | — | — | — | — | — | — | +8.7% | — |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=128] | 64 | 18.84 | — | — | — | — | — | — | +24.8% | — |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=128] | 128 | 19.73 | — | — | — | — | — | — | +4.4% | — |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=256] | 1 | 0.69 | — | — | — | — | — | — | +33.1% | — |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=256] | 8 | 5.24 | — | — | — | — | — | — | +30.2% | — |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=256] | 16 | 9.52 | — | — | — | — | — | — | +13.4% | — |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=256] | 32 | 11.14 | 11.14 | — | 11.29 | 1.000 | 1.013 | — | +1.3% | 1.013 |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=256] | 64 | 11.70 | — | — | — | — | — | — | +8.6% | — |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=256] | 128 | 12.30 | — | — | — | — | — | — | +0.1% | — |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=512] | 1 | 0.70 | — | — | — | — | — | — | — | — |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=512] | 8 | 5.01 | — | — | — | — | — | — | — | — |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=512] | 16 | 6.15 | — | — | — | — | — | — | — | — |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=512] | 32 | 6.49 | — | — | — | — | — | — | — | — |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=512] | 64 | 6.84 | — | — | — | — | — | — | — | — |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=128] | 1 | 0.34 | — | — | — | — | — | — | +34.6% | — |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=128] | 8 | 2.68 | — | — | — | — | — | — | +31.6% | — |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=128] | 16 | 5.19 | — | — | — | — | — | — | +16.9% | — |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=128] | 32 | 7.10 | — | — | — | — | — | — | +3.8% | — |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=128] | 64 | 7.77 | — | — | — | — | — | — | +13.2% | — |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=128] | 128 | 8.07 | — | — | — | — | — | — | +1.4% | — |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=256] | 1 | 0.35 | — | — | — | — | — | — | +33.0% | — |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=256] | 8 | 2.71 | — | — | — | — | — | — | +24.9% | — |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=256] | 16 | 4.43 | — | — | — | — | — | — | +20.4% | — |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=256] | 32 | 5.01 | — | — | — | — | — | — | -0.0% | — |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=256] | 64 | 5.31 | — | — | — | — | — | — | +3.8% | — |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=256] | 128 | 5.51 | — | — | — | — | — | — | -0.9% | — |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=512] | 1 | 0.35 | — | — | — | — | — | — | — | — |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=512] | 8 | 2.46 | — | — | — | — | — | — | — | — |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=512] | 16 | 2.94 | — | — | — | — | — | — | — | — |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=512] | 32 | 3.13 | — | — | — | — | — | — | — | — |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=512] | 64 | 3.29 | — | — | — | — | — | — | — | — |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=128] | 1 | 0.18 | — | — | — | — | — | — | — | — |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=128] | 8 | 1.37 | — | — | — | — | — | — | — | — |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=128] | 16 | 2.16 | — | — | — | — | — | — | — | — |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=128] | 32 | 2.58 | — | — | — | — | — | — | — | — |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=128] | 64 | 2.77 | — | — | — | — | — | — | — | — |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=128] | 128 | 2.85 | — | — | — | — | — | — | — | — |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=256] | 1 | 0.18 | — | — | — | — | — | — | — | — |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=256] | 8 | 1.31 | — | — | — | — | — | — | — | — |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=256] | 16 | 1.82 | — | — | — | — | — | — | — | — |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=256] | 32 | 1.99 | — | — | — | — | — | — | — | — |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=256] | 64 | 2.11 | — | — | — | — | — | — | — | — |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=256] | 128 | 2.17 | — | — | — | — | — | — | — | — |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=512] | 1 | 0.17 | — | — | — | — | — | — | — | — |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=512] | 8 | 1.11 | — | — | — | — | — | — | — | — |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=512] | 16 | 1.27 | — | — | — | — | — | — | — | — |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=512] | 32 | 1.37 | — | — | — | — | — | — | — | — |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=512] | 64 | 1.43 | — | — | — | — | — | — | — | — |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=128] | 1 | 0.35 | — | — | — | — | — | — | +32.7% | — |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=128] | 8 | 2.53 | — | — | — | — | — | — | +43.3% | — |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=128] | 16 | 3.78 | — | — | — | — | — | — | +45.4% | — |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=128] | 32 | 4.92 | — | — | — | — | — | — | +65.9% | — |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=128] | 64 | 5.79 | — | — | — | — | — | — | +18.8% | — |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=256] | 1 | 0.35 | — | — | — | — | — | — | +32.4% | — |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=256] | 8 | 2.07 | — | — | — | — | — | — | +60.3% | — |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=256] | 16 | 2.81 | — | — | — | — | — | — | +26.7% | — |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=256] | 32 | 3.33 | 3.32 | — | 3.32 | 0.998 | 1.001 | — | +28.9% | 0.999 |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=256] | 64 | 3.71 | — | — | — | — | — | — | +8.3% | — |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=512] | 1 | 0.36 | — | — | — | — | — | — | — | — |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=512] | 8 | 1.50 | — | — | — | — | — | — | — | — |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=512] | 16 | 1.80 | — | — | — | — | — | — | — | — |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=512] | 32 | 2.02 | — | — | — | — | — | — | — | — |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=128] | 1 | 0.18 | — | — | — | — | — | — | +29.9% | — |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=128] | 8 | 1.17 | — | — | — | — | — | — | +52.1% | — |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=128] | 16 | 1.68 | — | — | — | — | — | — | +34.4% | — |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=128] | 32 | 2.11 | — | — | — | — | — | — | +42.4% | — |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=128] | 64 | 2.42 | — | — | — | — | — | — | +11.5% | — |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=256] | 1 | 0.18 | — | — | — | — | — | — | +32.9% | — |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=256] | 8 | 0.98 | — | — | — | — | — | — | +70.1% | — |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=256] | 16 | 1.31 | — | — | — | — | — | — | +22.1% | — |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=256] | 32 | 1.53 | — | — | — | — | — | — | +21.4% | — |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=512] | 1 | 0.18 | — | — | — | — | — | — | — | — |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=512] | 8 | 0.74 | — | — | — | — | — | — | — | — |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=512] | 16 | 0.88 | — | — | — | — | — | — | — | — |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=512] | 32 | 0.98 | — | — | — | — | — | — | — | — |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=128] | 1 | 0.09 | — | — | — | — | — | — | — | — |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=128] | 8 | 0.50 | — | — | — | — | — | — | — | — |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=128] | 16 | 0.67 | — | — | — | — | — | — | — | — |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=128] | 32 | 0.79 | — | — | — | — | — | — | — | — |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=256] | 1 | 0.09 | — | — | — | — | — | — | — | — |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=256] | 8 | 0.43 | — | — | — | — | — | — | — | — |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=256] | 16 | 0.54 | — | — | — | — | — | — | — | — |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=256] | 32 | 0.62 | — | — | — | — | — | — | — | — |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=512] | 1 | 0.09 | — | — | — | — | — | — | — | — |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=512] | 8 | 0.34 | — | — | — | — | — | — | — | — |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=512] | 16 | 0.39 | — | — | — | — | — | — | — | — |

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
  - Qwen/Qwen2-1.5B batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - Qwen/Qwen2-1.5B batch=1: burn_in_shared_with_previous_run
  - Qwen/Qwen2-1.5B batch=1: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - Qwen/Qwen2-1.5B batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - Qwen/Qwen2-1.5B batch=8: burn_in_shared_with_previous_run
  - Qwen/Qwen2-1.5B batch=8: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - Qwen/Qwen2-1.5B batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - Qwen/Qwen2-1.5B batch=16: burn_in_shared_with_previous_run
  - Qwen/Qwen2-1.5B batch=16: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - Qwen/Qwen2-1.5B batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - Qwen/Qwen2-1.5B batch=32: burn_in_shared_with_previous_run
  - Qwen/Qwen2-1.5B batch=32: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - Qwen/Qwen2-1.5B batch=64: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - Qwen/Qwen2-1.5B batch=64: burn_in_shared_with_previous_run
  - Qwen/Qwen2-1.5B batch=64: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - Qwen/Qwen2-1.5B batch=128: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - Qwen/Qwen2-1.5B batch=128: burn_in_shared_with_previous_run
  - Qwen/Qwen2-1.5B batch=128: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - Qwen/Qwen2-1.5B batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - Qwen/Qwen2-1.5B batch=1: py_warning:UserWarning:thermal_warm_zone: 82C >= slowdown threshold - 8C = 75C (generate burn-in call 0)
  - Qwen/Qwen2-1.5B batch=1: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - Qwen/Qwen2-1.5B batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - Qwen/Qwen2-1.5B batch=8: py_warning:UserWarning:thermal_warm_zone: 82C >= slowdown threshold - 8C = 75C (generate burn-in call 0)
  - Qwen/Qwen2-1.5B batch=8: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - Qwen/Qwen2-1.5B batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - Qwen/Qwen2-1.5B batch=16: py_warning:UserWarning:thermal_warm_zone: 82C >= slowdown threshold - 8C = 75C (generate burn-in call 0)
  - Qwen/Qwen2-1.5B batch=16: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - Qwen/Qwen2-1.5B batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - Qwen/Qwen2-1.5B batch=32: py_warning:UserWarning:thermal_warm_zone: 82C >= slowdown threshold - 8C = 75C (generate burn-in call 0)
  - Qwen/Qwen2-1.5B batch=32: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - Qwen/Qwen2-1.5B batch=32: py_warning:UserWarning:thermal_warm_zone: 81C >= slowdown threshold - 8C = 75C (generate sustained call 0)
  - Qwen/Qwen2-1.5B batch=64: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - Qwen/Qwen2-1.5B batch=64: py_warning:UserWarning:thermal_warm_zone: 82C >= slowdown threshold - 8C = 75C (generate burn-in call 0)
  - Qwen/Qwen2-1.5B batch=64: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - Qwen/Qwen2-1.5B batch=128: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - Qwen/Qwen2-1.5B batch=128: py_warning:UserWarning:thermal_warm_zone: 82C >= slowdown threshold - 8C = 75C (generate burn-in call 0)
  - Qwen/Qwen2-1.5B batch=128: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - Qwen/Qwen2-1.5B batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - Qwen/Qwen2-1.5B batch=1: burn_in_shared_with_previous_run
  - Qwen/Qwen2-1.5B batch=1: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - Qwen/Qwen2-1.5B batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - Qwen/Qwen2-1.5B batch=8: burn_in_shared_with_previous_run
  - Qwen/Qwen2-1.5B batch=8: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - Qwen/Qwen2-1.5B batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - Qwen/Qwen2-1.5B batch=16: burn_in_shared_with_previous_run
  - Qwen/Qwen2-1.5B batch=16: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - Qwen/Qwen2-1.5B batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - Qwen/Qwen2-1.5B batch=32: burn_in_shared_with_previous_run
  - Qwen/Qwen2-1.5B batch=32: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - Qwen/Qwen2-1.5B batch=64: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - Qwen/Qwen2-1.5B batch=64: burn_in_shared_with_previous_run
  - Qwen/Qwen2-1.5B batch=64: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - Qwen/Qwen2-1.5B batch=128: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - Qwen/Qwen2-1.5B batch=128: burn_in_shared_with_previous_run
  - Qwen/Qwen2-1.5B batch=128: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - Qwen/Qwen2-1.5B batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - Qwen/Qwen2-1.5B batch=1: burn_in_shared_with_previous_run
  - Qwen/Qwen2-1.5B batch=1: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - Qwen/Qwen2-1.5B batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - Qwen/Qwen2-1.5B batch=8: burn_in_shared_with_previous_run
  - Qwen/Qwen2-1.5B batch=8: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - Qwen/Qwen2-1.5B batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - Qwen/Qwen2-1.5B batch=16: burn_in_shared_with_previous_run
  - Qwen/Qwen2-1.5B batch=16: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - Qwen/Qwen2-1.5B batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - Qwen/Qwen2-1.5B batch=32: burn_in_shared_with_previous_run
  - Qwen/Qwen2-1.5B batch=32: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - Qwen/Qwen2-1.5B batch=64: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - Qwen/Qwen2-1.5B batch=64: burn_in_shared_with_previous_run
  - Qwen/Qwen2-1.5B batch=64: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - Qwen/Qwen2-1.5B batch=128: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - Qwen/Qwen2-1.5B batch=128: burn_in_shared_with_previous_run
  - Qwen/Qwen2-1.5B batch=128: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - Qwen/Qwen2-1.5B batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - Qwen/Qwen2-1.5B batch=1: burn_in_shared_with_previous_run
  - Qwen/Qwen2-1.5B batch=1: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - Qwen/Qwen2-1.5B batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - Qwen/Qwen2-1.5B batch=8: burn_in_shared_with_previous_run
  - Qwen/Qwen2-1.5B batch=8: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - Qwen/Qwen2-1.5B batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - Qwen/Qwen2-1.5B batch=16: burn_in_shared_with_previous_run
  - Qwen/Qwen2-1.5B batch=16: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - Qwen/Qwen2-1.5B batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - Qwen/Qwen2-1.5B batch=32: burn_in_shared_with_previous_run
  - Qwen/Qwen2-1.5B batch=32: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - Qwen/Qwen2-1.5B batch=64: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - Qwen/Qwen2-1.5B batch=64: burn_in_shared_with_previous_run
  - Qwen/Qwen2-1.5B batch=64: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - Qwen/Qwen2-1.5B batch=128: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - Qwen/Qwen2-1.5B batch=128: burn_in_shared_with_previous_run
  - Qwen/Qwen2-1.5B batch=128: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - Qwen/Qwen2-1.5B batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - Qwen/Qwen2-1.5B batch=1: burn_in_shared_with_previous_run
  - Qwen/Qwen2-1.5B batch=1: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - Qwen/Qwen2-1.5B batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - Qwen/Qwen2-1.5B batch=8: burn_in_shared_with_previous_run
  - Qwen/Qwen2-1.5B batch=8: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - Qwen/Qwen2-1.5B batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - Qwen/Qwen2-1.5B batch=16: burn_in_shared_with_previous_run
  - Qwen/Qwen2-1.5B batch=16: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - Qwen/Qwen2-1.5B batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - Qwen/Qwen2-1.5B batch=32: burn_in_shared_with_previous_run
  - Qwen/Qwen2-1.5B batch=32: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - Qwen/Qwen2-1.5B batch=64: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - Qwen/Qwen2-1.5B batch=64: burn_in_shared_with_previous_run
  - Qwen/Qwen2-1.5B batch=64: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - Qwen/Qwen2-1.5B batch=128: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - Qwen/Qwen2-1.5B batch=128: burn_in_shared_with_previous_run
  - Qwen/Qwen2-1.5B batch=128: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - Qwen/Qwen2-1.5B batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - Qwen/Qwen2-1.5B batch=1: burn_in_shared_with_previous_run
  - Qwen/Qwen2-1.5B batch=1: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - Qwen/Qwen2-1.5B batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - Qwen/Qwen2-1.5B batch=8: burn_in_shared_with_previous_run
  - Qwen/Qwen2-1.5B batch=8: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - Qwen/Qwen2-1.5B batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - Qwen/Qwen2-1.5B batch=16: burn_in_shared_with_previous_run
  - Qwen/Qwen2-1.5B batch=16: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - Qwen/Qwen2-1.5B batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - Qwen/Qwen2-1.5B batch=32: burn_in_shared_with_previous_run
  - Qwen/Qwen2-1.5B batch=32: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - Qwen/Qwen2-1.5B batch=64: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - Qwen/Qwen2-1.5B batch=64: burn_in_shared_with_previous_run
  - Qwen/Qwen2-1.5B batch=64: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - Qwen/Qwen2-1.5B batch=128: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - Qwen/Qwen2-1.5B batch=128: burn_in_shared_with_previous_run
  - Qwen/Qwen2-1.5B batch=128: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - Qwen/Qwen2-1.5B batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - Qwen/Qwen2-1.5B batch=1: burn_in_shared_with_previous_run
  - Qwen/Qwen2-1.5B batch=1: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - Qwen/Qwen2-1.5B batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - Qwen/Qwen2-1.5B batch=8: burn_in_shared_with_previous_run
  - Qwen/Qwen2-1.5B batch=8: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - Qwen/Qwen2-1.5B batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - Qwen/Qwen2-1.5B batch=16: burn_in_shared_with_previous_run
  - Qwen/Qwen2-1.5B batch=16: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - Qwen/Qwen2-1.5B batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - Qwen/Qwen2-1.5B batch=32: burn_in_shared_with_previous_run
  - Qwen/Qwen2-1.5B batch=32: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - Qwen/Qwen2-1.5B batch=64: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - Qwen/Qwen2-1.5B batch=64: burn_in_shared_with_previous_run
  - Qwen/Qwen2-1.5B batch=64: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - Qwen/Qwen2-1.5B batch=128: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - Qwen/Qwen2-1.5B batch=128: burn_in_shared_with_previous_run
  - Qwen/Qwen2-1.5B batch=128: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - Qwen/Qwen2-1.5B batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - Qwen/Qwen2-1.5B batch=1: burn_in_shared_with_previous_run
  - Qwen/Qwen2-1.5B batch=1: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - Qwen/Qwen2-1.5B batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - Qwen/Qwen2-1.5B batch=8: burn_in_shared_with_previous_run
  - Qwen/Qwen2-1.5B batch=8: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - Qwen/Qwen2-1.5B batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - Qwen/Qwen2-1.5B batch=16: burn_in_shared_with_previous_run
  - Qwen/Qwen2-1.5B batch=16: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - Qwen/Qwen2-1.5B batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - Qwen/Qwen2-1.5B batch=32: burn_in_shared_with_previous_run
  - Qwen/Qwen2-1.5B batch=32: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - Qwen/Qwen2-1.5B batch=64: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - Qwen/Qwen2-1.5B batch=64: burn_in_shared_with_previous_run
  - Qwen/Qwen2-1.5B batch=64: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - Qwen/Qwen2-1.5B batch=128: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - Qwen/Qwen2-1.5B batch=128: burn_in_shared_with_previous_run
  - Qwen/Qwen2-1.5B batch=128: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=1: burn_in_shared_with_previous_run
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=1: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=8: burn_in_shared_with_previous_run
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=8: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=16: burn_in_shared_with_previous_run
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=16: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=32: burn_in_shared_with_previous_run
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=32: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=64: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=64: burn_in_shared_with_previous_run
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=64: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=128: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=128: burn_in_shared_with_previous_run
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=128: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=1: py_warning:UserWarning:thermal_warm_zone: 82C >= slowdown threshold - 8C = 75C (generate burn-in call 0)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=1: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=8: py_warning:UserWarning:thermal_warm_zone: 82C >= slowdown threshold - 8C = 75C (generate burn-in call 0)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=8: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=16: py_warning:UserWarning:thermal_warm_zone: 82C >= slowdown threshold - 8C = 75C (generate burn-in call 0)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=16: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=32: py_warning:UserWarning:thermal_warm_zone: 82C >= slowdown threshold - 8C = 75C (generate burn-in call 0)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=32: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=32: py_warning:UserWarning:thermal_warm_zone: 81C >= slowdown threshold - 8C = 75C (generate sustained call 0)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=64: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=64: py_warning:UserWarning:thermal_warm_zone: 82C >= slowdown threshold - 8C = 75C (generate burn-in call 0)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=64: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=128: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=128: py_warning:UserWarning:thermal_warm_zone: 82C >= slowdown threshold - 8C = 75C (generate burn-in call 0)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=128: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=1: burn_in_shared_with_previous_run
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=1: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=8: burn_in_shared_with_previous_run
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=8: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=16: burn_in_shared_with_previous_run
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=16: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=32: burn_in_shared_with_previous_run
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=32: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=64: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=64: burn_in_shared_with_previous_run
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=64: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=128: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=128: burn_in_shared_with_previous_run
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=128: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=1: burn_in_shared_with_previous_run
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=1: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=8: burn_in_shared_with_previous_run
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=8: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=16: burn_in_shared_with_previous_run
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=16: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=32: burn_in_shared_with_previous_run
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=32: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=64: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=64: burn_in_shared_with_previous_run
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=64: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=128: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=128: burn_in_shared_with_previous_run
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=128: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=1: burn_in_shared_with_previous_run
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=1: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=8: burn_in_shared_with_previous_run
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=8: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=16: burn_in_shared_with_previous_run
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=16: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=32: burn_in_shared_with_previous_run
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=32: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=64: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=64: burn_in_shared_with_previous_run
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=64: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=128: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=128: burn_in_shared_with_previous_run
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=128: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=1: burn_in_shared_with_previous_run
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=1: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=8: burn_in_shared_with_previous_run
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=8: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=16: burn_in_shared_with_previous_run
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=16: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=32: burn_in_shared_with_previous_run
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=32: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=64: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=64: burn_in_shared_with_previous_run
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=64: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=128: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=128: burn_in_shared_with_previous_run
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=128: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=1: burn_in_shared_with_previous_run
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=1: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=8: burn_in_shared_with_previous_run
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=8: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=16: burn_in_shared_with_previous_run
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=16: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=32: burn_in_shared_with_previous_run
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=32: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=64: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=64: burn_in_shared_with_previous_run
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=64: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=128: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=128: burn_in_shared_with_previous_run
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=128: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=1: burn_in_shared_with_previous_run
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=1: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=8: burn_in_shared_with_previous_run
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=8: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=16: burn_in_shared_with_previous_run
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=16: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=32: burn_in_shared_with_previous_run
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=32: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=64: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=64: burn_in_shared_with_previous_run
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=64: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=128: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=128: burn_in_shared_with_previous_run
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=128: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=1: burn_in_shared_with_previous_run
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=1: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=8: burn_in_shared_with_previous_run
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=8: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=16: burn_in_shared_with_previous_run
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=16: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=32: burn_in_shared_with_previous_run
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=32: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=64: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=64: burn_in_shared_with_previous_run
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=64: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=128: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=128: burn_in_shared_with_previous_run
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=128: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - facebook/opt-125m batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - facebook/opt-125m batch=1: burn_in_shared_with_previous_run
  - facebook/opt-125m batch=1: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - facebook/opt-125m batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - facebook/opt-125m batch=8: burn_in_shared_with_previous_run
  - facebook/opt-125m batch=8: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - facebook/opt-125m batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - facebook/opt-125m batch=16: burn_in_shared_with_previous_run
  - facebook/opt-125m batch=16: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - facebook/opt-125m batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - facebook/opt-125m batch=32: burn_in_shared_with_previous_run
  - facebook/opt-125m batch=32: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - facebook/opt-125m batch=64: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - facebook/opt-125m batch=64: burn_in_shared_with_previous_run
  - facebook/opt-125m batch=64: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - facebook/opt-125m batch=128: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - facebook/opt-125m batch=128: burn_in_shared_with_previous_run
  - facebook/opt-125m batch=128: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - facebook/opt-125m batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - facebook/opt-125m batch=1: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - facebook/opt-125m batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - facebook/opt-125m batch=8: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - facebook/opt-125m batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - facebook/opt-125m batch=16: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - facebook/opt-125m batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - facebook/opt-125m batch=32: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - facebook/opt-125m batch=32: py_warning:UserWarning:thermal_warm_zone: 75C >= slowdown threshold - 8C = 75C (generate sustained call 79)
  - facebook/opt-125m batch=64: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - facebook/opt-125m batch=64: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - facebook/opt-125m batch=128: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - facebook/opt-125m batch=128: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - facebook/opt-125m batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - facebook/opt-125m batch=1: burn_in_shared_with_previous_run
  - facebook/opt-125m batch=1: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - facebook/opt-125m batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - facebook/opt-125m batch=8: burn_in_shared_with_previous_run
  - facebook/opt-125m batch=8: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - facebook/opt-125m batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - facebook/opt-125m batch=16: burn_in_shared_with_previous_run
  - facebook/opt-125m batch=16: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - facebook/opt-125m batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - facebook/opt-125m batch=32: burn_in_shared_with_previous_run
  - facebook/opt-125m batch=32: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - facebook/opt-125m batch=64: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - facebook/opt-125m batch=64: burn_in_shared_with_previous_run
  - facebook/opt-125m batch=64: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - facebook/opt-125m batch=128: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - facebook/opt-125m batch=128: burn_in_shared_with_previous_run
  - facebook/opt-125m batch=128: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - facebook/opt-125m batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - facebook/opt-125m batch=1: burn_in_shared_with_previous_run
  - facebook/opt-125m batch=1: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - facebook/opt-125m batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - facebook/opt-125m batch=8: burn_in_shared_with_previous_run
  - facebook/opt-125m batch=8: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - facebook/opt-125m batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - facebook/opt-125m batch=16: burn_in_shared_with_previous_run
  - facebook/opt-125m batch=16: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - facebook/opt-125m batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - facebook/opt-125m batch=32: burn_in_shared_with_previous_run
  - facebook/opt-125m batch=32: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - facebook/opt-125m batch=64: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - facebook/opt-125m batch=64: burn_in_shared_with_previous_run
  - facebook/opt-125m batch=64: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - facebook/opt-125m batch=128: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - facebook/opt-125m batch=128: burn_in_shared_with_previous_run
  - facebook/opt-125m batch=128: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - facebook/opt-125m batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - facebook/opt-125m batch=1: burn_in_shared_with_previous_run
  - facebook/opt-125m batch=1: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - facebook/opt-125m batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - facebook/opt-125m batch=8: burn_in_shared_with_previous_run
  - facebook/opt-125m batch=8: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - facebook/opt-125m batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - facebook/opt-125m batch=16: burn_in_shared_with_previous_run
  - facebook/opt-125m batch=16: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - facebook/opt-125m batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - facebook/opt-125m batch=32: burn_in_shared_with_previous_run
  - facebook/opt-125m batch=32: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - facebook/opt-125m batch=64: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - facebook/opt-125m batch=64: burn_in_shared_with_previous_run
  - facebook/opt-125m batch=64: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - facebook/opt-125m batch=128: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - facebook/opt-125m batch=128: burn_in_shared_with_previous_run
  - facebook/opt-125m batch=128: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - facebook/opt-125m batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - facebook/opt-125m batch=1: burn_in_shared_with_previous_run
  - facebook/opt-125m batch=1: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - facebook/opt-125m batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - facebook/opt-125m batch=8: burn_in_shared_with_previous_run
  - facebook/opt-125m batch=8: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - facebook/opt-125m batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - facebook/opt-125m batch=16: burn_in_shared_with_previous_run
  - facebook/opt-125m batch=16: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - facebook/opt-125m batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - facebook/opt-125m batch=32: burn_in_shared_with_previous_run
  - facebook/opt-125m batch=32: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - facebook/opt-125m batch=64: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - facebook/opt-125m batch=64: burn_in_shared_with_previous_run
  - facebook/opt-125m batch=64: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - facebook/opt-125m batch=128: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - facebook/opt-125m batch=128: burn_in_shared_with_previous_run
  - facebook/opt-125m batch=128: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - facebook/opt-125m batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - facebook/opt-125m batch=1: burn_in_shared_with_previous_run
  - facebook/opt-125m batch=1: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - facebook/opt-125m batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - facebook/opt-125m batch=8: burn_in_shared_with_previous_run
  - facebook/opt-125m batch=8: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - facebook/opt-125m batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - facebook/opt-125m batch=16: burn_in_shared_with_previous_run
  - facebook/opt-125m batch=16: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - facebook/opt-125m batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - facebook/opt-125m batch=32: burn_in_shared_with_previous_run
  - facebook/opt-125m batch=32: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - facebook/opt-125m batch=64: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - facebook/opt-125m batch=64: burn_in_shared_with_previous_run
  - facebook/opt-125m batch=64: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - facebook/opt-125m batch=128: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - facebook/opt-125m batch=128: burn_in_shared_with_previous_run
  - facebook/opt-125m batch=128: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - facebook/opt-125m batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - facebook/opt-125m batch=1: burn_in_shared_with_previous_run
  - facebook/opt-125m batch=1: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - facebook/opt-125m batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - facebook/opt-125m batch=8: burn_in_shared_with_previous_run
  - facebook/opt-125m batch=8: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - facebook/opt-125m batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - facebook/opt-125m batch=16: burn_in_shared_with_previous_run
  - facebook/opt-125m batch=16: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - facebook/opt-125m batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - facebook/opt-125m batch=32: burn_in_shared_with_previous_run
  - facebook/opt-125m batch=32: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - facebook/opt-125m batch=64: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - facebook/opt-125m batch=64: burn_in_shared_with_previous_run
  - facebook/opt-125m batch=64: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - facebook/opt-125m batch=128: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - facebook/opt-125m batch=128: burn_in_shared_with_previous_run
  - facebook/opt-125m batch=128: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - facebook/opt-125m batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - facebook/opt-125m batch=1: burn_in_shared_with_previous_run
  - facebook/opt-125m batch=1: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - facebook/opt-125m batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - facebook/opt-125m batch=8: burn_in_shared_with_previous_run
  - facebook/opt-125m batch=8: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - facebook/opt-125m batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - facebook/opt-125m batch=16: burn_in_shared_with_previous_run
  - facebook/opt-125m batch=16: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - facebook/opt-125m batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - facebook/opt-125m batch=32: burn_in_shared_with_previous_run
  - facebook/opt-125m batch=32: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - facebook/opt-125m batch=64: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - facebook/opt-125m batch=64: burn_in_shared_with_previous_run
  - facebook/opt-125m batch=64: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - facebook/opt-125m batch=128: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - facebook/opt-125m batch=128: burn_in_shared_with_previous_run
  - facebook/opt-125m batch=128: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-3b batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-3b batch=1: burn_in_shared_with_previous_run
  - google-t5/t5-3b batch=1: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-3b batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-3b batch=8: burn_in_shared_with_previous_run
  - google-t5/t5-3b batch=8: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-3b batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-3b batch=16: burn_in_shared_with_previous_run
  - google-t5/t5-3b batch=16: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-3b batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-3b batch=32: burn_in_shared_with_previous_run
  - google-t5/t5-3b batch=32: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-3b batch=64: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-3b batch=64: burn_in_shared_with_previous_run
  - google-t5/t5-3b batch=64: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-3b batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-3b batch=1: burn_in_shared_with_previous_run
  - google-t5/t5-3b batch=1: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-3b batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-3b batch=8: burn_in_shared_with_previous_run
  - google-t5/t5-3b batch=8: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-3b batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-3b batch=16: burn_in_shared_with_previous_run
  - google-t5/t5-3b batch=16: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-3b batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-3b batch=32: burn_in_shared_with_previous_run
  - google-t5/t5-3b batch=32: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-3b batch=64: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-3b batch=64: burn_in_shared_with_previous_run
  - google-t5/t5-3b batch=64: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-3b batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-3b batch=1: burn_in_shared_with_previous_run
  - google-t5/t5-3b batch=1: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-3b batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-3b batch=8: burn_in_shared_with_previous_run
  - google-t5/t5-3b batch=8: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-3b batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-3b batch=16: burn_in_shared_with_previous_run
  - google-t5/t5-3b batch=16: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-3b batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-3b batch=32: burn_in_shared_with_previous_run
  - google-t5/t5-3b batch=32: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-3b batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-3b batch=1: py_warning:UserWarning:thermal_warm_zone: 78C >= slowdown threshold - 8C = 75C (generate burn-in call 0)
  - google-t5/t5-3b batch=1: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-3b batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-3b batch=8: py_warning:UserWarning:thermal_warm_zone: 78C >= slowdown threshold - 8C = 75C (generate burn-in call 0)
  - google-t5/t5-3b batch=8: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-3b batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-3b batch=16: py_warning:UserWarning:thermal_warm_zone: 78C >= slowdown threshold - 8C = 75C (generate burn-in call 0)
  - google-t5/t5-3b batch=16: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-3b batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-3b batch=32: py_warning:UserWarning:thermal_warm_zone: 78C >= slowdown threshold - 8C = 75C (generate burn-in call 0)
  - google-t5/t5-3b batch=32: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-3b batch=32: py_warning:UserWarning:thermal_warm_zone: 79C >= slowdown threshold - 8C = 75C (generate sustained call 0)
  - google-t5/t5-3b batch=64: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-3b batch=64: py_warning:UserWarning:thermal_warm_zone: 78C >= slowdown threshold - 8C = 75C (generate burn-in call 0)
  - google-t5/t5-3b batch=64: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-3b batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-3b batch=1: burn_in_shared_with_previous_run
  - google-t5/t5-3b batch=1: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-3b batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-3b batch=8: burn_in_shared_with_previous_run
  - google-t5/t5-3b batch=8: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-3b batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-3b batch=16: burn_in_shared_with_previous_run
  - google-t5/t5-3b batch=16: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-3b batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-3b batch=32: burn_in_shared_with_previous_run
  - google-t5/t5-3b batch=32: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-3b batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-3b batch=1: burn_in_shared_with_previous_run
  - google-t5/t5-3b batch=1: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-3b batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-3b batch=8: burn_in_shared_with_previous_run
  - google-t5/t5-3b batch=8: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-3b batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-3b batch=16: burn_in_shared_with_previous_run
  - google-t5/t5-3b batch=16: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-3b batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-3b batch=32: burn_in_shared_with_previous_run
  - google-t5/t5-3b batch=32: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-3b batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-3b batch=1: burn_in_shared_with_previous_run
  - google-t5/t5-3b batch=1: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-3b batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-3b batch=8: burn_in_shared_with_previous_run
  - google-t5/t5-3b batch=8: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-3b batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-3b batch=16: burn_in_shared_with_previous_run
  - google-t5/t5-3b batch=16: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-3b batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-3b batch=32: burn_in_shared_with_previous_run
  - google-t5/t5-3b batch=32: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-3b batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-3b batch=1: burn_in_shared_with_previous_run
  - google-t5/t5-3b batch=1: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-3b batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-3b batch=8: burn_in_shared_with_previous_run
  - google-t5/t5-3b batch=8: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-3b batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-3b batch=16: burn_in_shared_with_previous_run
  - google-t5/t5-3b batch=16: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-3b batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-3b batch=32: burn_in_shared_with_previous_run
  - google-t5/t5-3b batch=32: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-3b batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-3b batch=1: burn_in_shared_with_previous_run
  - google-t5/t5-3b batch=1: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-3b batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-3b batch=8: burn_in_shared_with_previous_run
  - google-t5/t5-3b batch=8: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-3b batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-3b batch=16: burn_in_shared_with_previous_run
  - google-t5/t5-3b batch=16: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-base batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-base batch=1: burn_in_shared_with_previous_run
  - google-t5/t5-base batch=1: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-base batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-base batch=8: burn_in_shared_with_previous_run
  - google-t5/t5-base batch=8: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-base batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-base batch=16: burn_in_shared_with_previous_run
  - google-t5/t5-base batch=16: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-base batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-base batch=32: burn_in_shared_with_previous_run
  - google-t5/t5-base batch=32: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-base batch=64: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-base batch=64: burn_in_shared_with_previous_run
  - google-t5/t5-base batch=64: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-base batch=128: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-base batch=128: burn_in_shared_with_previous_run
  - google-t5/t5-base batch=128: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-base batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-base batch=1: burn_in_shared_with_previous_run
  - google-t5/t5-base batch=1: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-base batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-base batch=8: burn_in_shared_with_previous_run
  - google-t5/t5-base batch=8: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-base batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-base batch=16: burn_in_shared_with_previous_run
  - google-t5/t5-base batch=16: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-base batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-base batch=32: burn_in_shared_with_previous_run
  - google-t5/t5-base batch=32: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-base batch=64: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-base batch=64: burn_in_shared_with_previous_run
  - google-t5/t5-base batch=64: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-base batch=128: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-base batch=128: burn_in_shared_with_previous_run
  - google-t5/t5-base batch=128: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-base batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-base batch=1: burn_in_shared_with_previous_run
  - google-t5/t5-base batch=1: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-base batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-base batch=8: burn_in_shared_with_previous_run
  - google-t5/t5-base batch=8: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-base batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-base batch=16: burn_in_shared_with_previous_run
  - google-t5/t5-base batch=16: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-base batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-base batch=32: burn_in_shared_with_previous_run
  - google-t5/t5-base batch=32: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-base batch=64: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-base batch=64: burn_in_shared_with_previous_run
  - google-t5/t5-base batch=64: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-base batch=128: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-base batch=128: burn_in_shared_with_previous_run
  - google-t5/t5-base batch=128: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-base batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-base batch=1: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-base batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-base batch=8: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-base batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-base batch=16: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-base batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-base batch=32: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-base batch=64: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-base batch=64: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-base batch=128: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-base batch=128: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-base batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-base batch=1: burn_in_shared_with_previous_run
  - google-t5/t5-base batch=1: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-base batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-base batch=8: burn_in_shared_with_previous_run
  - google-t5/t5-base batch=8: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-base batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-base batch=16: burn_in_shared_with_previous_run
  - google-t5/t5-base batch=16: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-base batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-base batch=32: burn_in_shared_with_previous_run
  - google-t5/t5-base batch=32: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-base batch=64: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-base batch=64: burn_in_shared_with_previous_run
  - google-t5/t5-base batch=64: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-base batch=128: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-base batch=128: burn_in_shared_with_previous_run
  - google-t5/t5-base batch=128: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-base batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-base batch=1: burn_in_shared_with_previous_run
  - google-t5/t5-base batch=1: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-base batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-base batch=8: burn_in_shared_with_previous_run
  - google-t5/t5-base batch=8: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-base batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-base batch=16: burn_in_shared_with_previous_run
  - google-t5/t5-base batch=16: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-base batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-base batch=32: burn_in_shared_with_previous_run
  - google-t5/t5-base batch=32: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-base batch=64: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-base batch=64: burn_in_shared_with_previous_run
  - google-t5/t5-base batch=64: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-base batch=128: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-base batch=128: burn_in_shared_with_previous_run
  - google-t5/t5-base batch=128: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-base batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-base batch=1: burn_in_shared_with_previous_run
  - google-t5/t5-base batch=1: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-base batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-base batch=8: burn_in_shared_with_previous_run
  - google-t5/t5-base batch=8: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-base batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-base batch=16: burn_in_shared_with_previous_run
  - google-t5/t5-base batch=16: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-base batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-base batch=32: burn_in_shared_with_previous_run
  - google-t5/t5-base batch=32: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-base batch=64: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-base batch=64: burn_in_shared_with_previous_run
  - google-t5/t5-base batch=64: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-base batch=128: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-base batch=128: burn_in_shared_with_previous_run
  - google-t5/t5-base batch=128: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-base batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-base batch=1: burn_in_shared_with_previous_run
  - google-t5/t5-base batch=1: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-base batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-base batch=8: burn_in_shared_with_previous_run
  - google-t5/t5-base batch=8: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-base batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-base batch=16: burn_in_shared_with_previous_run
  - google-t5/t5-base batch=16: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-base batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-base batch=32: burn_in_shared_with_previous_run
  - google-t5/t5-base batch=32: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-base batch=64: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-base batch=64: burn_in_shared_with_previous_run
  - google-t5/t5-base batch=64: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-base batch=128: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-base batch=128: burn_in_shared_with_previous_run
  - google-t5/t5-base batch=128: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-base batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-base batch=1: burn_in_shared_with_previous_run
  - google-t5/t5-base batch=1: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-base batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-base batch=8: burn_in_shared_with_previous_run
  - google-t5/t5-base batch=8: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-base batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-base batch=16: burn_in_shared_with_previous_run
  - google-t5/t5-base batch=16: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-base batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-base batch=32: burn_in_shared_with_previous_run
  - google-t5/t5-base batch=32: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-base batch=64: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-base batch=64: burn_in_shared_with_previous_run
  - google-t5/t5-base batch=64: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-base batch=128: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-base batch=128: burn_in_shared_with_previous_run
  - google-t5/t5-base batch=128: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-small batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-small batch=1: burn_in_shared_with_previous_run
  - google-t5/t5-small batch=1: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-small batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-small batch=8: burn_in_shared_with_previous_run
  - google-t5/t5-small batch=8: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-small batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-small batch=16: burn_in_shared_with_previous_run
  - google-t5/t5-small batch=16: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-small batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-small batch=32: burn_in_shared_with_previous_run
  - google-t5/t5-small batch=32: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-small batch=64: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-small batch=64: burn_in_shared_with_previous_run
  - google-t5/t5-small batch=64: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-small batch=128: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-small batch=128: burn_in_shared_with_previous_run
  - google-t5/t5-small batch=128: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-small batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-small batch=1: burn_in_shared_with_previous_run
  - google-t5/t5-small batch=1: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-small batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-small batch=8: burn_in_shared_with_previous_run
  - google-t5/t5-small batch=8: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-small batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-small batch=16: burn_in_shared_with_previous_run
  - google-t5/t5-small batch=16: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-small batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-small batch=32: burn_in_shared_with_previous_run
  - google-t5/t5-small batch=32: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-small batch=64: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-small batch=64: burn_in_shared_with_previous_run
  - google-t5/t5-small batch=64: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-small batch=128: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-small batch=128: burn_in_shared_with_previous_run
  - google-t5/t5-small batch=128: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-small batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-small batch=1: burn_in_shared_with_previous_run
  - google-t5/t5-small batch=1: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-small batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-small batch=8: burn_in_shared_with_previous_run
  - google-t5/t5-small batch=8: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-small batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-small batch=16: burn_in_shared_with_previous_run
  - google-t5/t5-small batch=16: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-small batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-small batch=32: burn_in_shared_with_previous_run
  - google-t5/t5-small batch=32: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-small batch=64: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-small batch=64: burn_in_shared_with_previous_run
  - google-t5/t5-small batch=64: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-small batch=128: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-small batch=128: burn_in_shared_with_previous_run
  - google-t5/t5-small batch=128: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-small batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-small batch=1: py_warning:UserWarning:thermal_warm_zone: 78C >= slowdown threshold - 8C = 75C (generate burn-in call 0)
  - google-t5/t5-small batch=1: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-small batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-small batch=8: py_warning:UserWarning:thermal_warm_zone: 78C >= slowdown threshold - 8C = 75C (generate burn-in call 0)
  - google-t5/t5-small batch=8: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-small batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-small batch=16: py_warning:UserWarning:thermal_warm_zone: 78C >= slowdown threshold - 8C = 75C (generate burn-in call 0)
  - google-t5/t5-small batch=16: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-small batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-small batch=32: py_warning:UserWarning:thermal_warm_zone: 78C >= slowdown threshold - 8C = 75C (generate burn-in call 0)
  - google-t5/t5-small batch=32: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-small batch=64: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-small batch=64: py_warning:UserWarning:thermal_warm_zone: 78C >= slowdown threshold - 8C = 75C (generate burn-in call 0)
  - google-t5/t5-small batch=64: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-small batch=128: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-small batch=128: py_warning:UserWarning:thermal_warm_zone: 78C >= slowdown threshold - 8C = 75C (generate burn-in call 0)
  - google-t5/t5-small batch=128: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-small batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-small batch=1: burn_in_shared_with_previous_run
  - google-t5/t5-small batch=1: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-small batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-small batch=8: burn_in_shared_with_previous_run
  - google-t5/t5-small batch=8: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-small batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-small batch=16: burn_in_shared_with_previous_run
  - google-t5/t5-small batch=16: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-small batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-small batch=32: burn_in_shared_with_previous_run
  - google-t5/t5-small batch=32: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-small batch=64: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-small batch=64: burn_in_shared_with_previous_run
  - google-t5/t5-small batch=64: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-small batch=128: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-small batch=128: burn_in_shared_with_previous_run
  - google-t5/t5-small batch=128: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-small batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-small batch=1: burn_in_shared_with_previous_run
  - google-t5/t5-small batch=1: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-small batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-small batch=8: burn_in_shared_with_previous_run
  - google-t5/t5-small batch=8: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-small batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-small batch=16: burn_in_shared_with_previous_run
  - google-t5/t5-small batch=16: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-small batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-small batch=32: burn_in_shared_with_previous_run
  - google-t5/t5-small batch=32: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-small batch=64: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-small batch=64: burn_in_shared_with_previous_run
  - google-t5/t5-small batch=64: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-small batch=128: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-small batch=128: burn_in_shared_with_previous_run
  - google-t5/t5-small batch=128: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-small batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-small batch=1: burn_in_shared_with_previous_run
  - google-t5/t5-small batch=1: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-small batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-small batch=8: burn_in_shared_with_previous_run
  - google-t5/t5-small batch=8: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-small batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-small batch=16: burn_in_shared_with_previous_run
  - google-t5/t5-small batch=16: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-small batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-small batch=32: burn_in_shared_with_previous_run
  - google-t5/t5-small batch=32: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-small batch=64: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-small batch=64: burn_in_shared_with_previous_run
  - google-t5/t5-small batch=64: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-small batch=128: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-small batch=128: burn_in_shared_with_previous_run
  - google-t5/t5-small batch=128: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-small batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-small batch=1: burn_in_shared_with_previous_run
  - google-t5/t5-small batch=1: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-small batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-small batch=8: burn_in_shared_with_previous_run
  - google-t5/t5-small batch=8: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-small batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-small batch=16: burn_in_shared_with_previous_run
  - google-t5/t5-small batch=16: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-small batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-small batch=32: burn_in_shared_with_previous_run
  - google-t5/t5-small batch=32: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-small batch=64: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-small batch=64: burn_in_shared_with_previous_run
  - google-t5/t5-small batch=64: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-small batch=128: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-small batch=128: burn_in_shared_with_previous_run
  - google-t5/t5-small batch=128: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-small batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-small batch=1: burn_in_shared_with_previous_run
  - google-t5/t5-small batch=1: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-small batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-small batch=8: burn_in_shared_with_previous_run
  - google-t5/t5-small batch=8: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-small batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-small batch=16: burn_in_shared_with_previous_run
  - google-t5/t5-small batch=16: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-small batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-small batch=32: burn_in_shared_with_previous_run
  - google-t5/t5-small batch=32: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-small batch=64: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-small batch=64: burn_in_shared_with_previous_run
  - google-t5/t5-small batch=64: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-small batch=128: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-small batch=128: burn_in_shared_with_previous_run
  - google-t5/t5-small batch=128: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google/mobilenet_v2_1.0_224 batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google/mobilenet_v2_1.0_224 batch=1: burn_in_shared_with_previous_run
  - google/mobilenet_v2_1.0_224 batch=1: resolution differs from the validated value 224
  - google/mobilenet_v2_1.0_224 batch=1: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable
  - google/mobilenet_v2_1.0_224 batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google/mobilenet_v2_1.0_224 batch=8: burn_in_shared_with_previous_run
  - google/mobilenet_v2_1.0_224 batch=8: resolution differs from the validated value 224
  - google/mobilenet_v2_1.0_224 batch=8: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable
  - google/mobilenet_v2_1.0_224 batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google/mobilenet_v2_1.0_224 batch=16: burn_in_shared_with_previous_run
  - google/mobilenet_v2_1.0_224 batch=16: resolution differs from the validated value 224
  - google/mobilenet_v2_1.0_224 batch=16: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable
  - google/mobilenet_v2_1.0_224 batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google/mobilenet_v2_1.0_224 batch=32: burn_in_shared_with_previous_run
  - google/mobilenet_v2_1.0_224 batch=32: resolution differs from the validated value 224
  - google/mobilenet_v2_1.0_224 batch=32: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable
  - google/mobilenet_v2_1.0_224 batch=64: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google/mobilenet_v2_1.0_224 batch=64: burn_in_shared_with_previous_run
  - google/mobilenet_v2_1.0_224 batch=64: resolution differs from the validated value 224
  - google/mobilenet_v2_1.0_224 batch=64: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable
  - google/mobilenet_v2_1.0_224 batch=128: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google/mobilenet_v2_1.0_224 batch=128: burn_in_shared_with_previous_run
  - google/mobilenet_v2_1.0_224 batch=128: resolution differs from the validated value 224
  - google/mobilenet_v2_1.0_224 batch=128: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable
  - google/mobilenet_v2_1.0_224 batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google/mobilenet_v2_1.0_224 batch=1: py_warning:UserWarning:thermal_warm_zone: 76C >= slowdown threshold - 8C = 75C (burn-in window 0)
  - google/mobilenet_v2_1.0_224 batch=1: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable
  - google/mobilenet_v2_1.0_224 batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google/mobilenet_v2_1.0_224 batch=8: py_warning:UserWarning:thermal_warm_zone: 76C >= slowdown threshold - 8C = 75C (burn-in window 0)
  - google/mobilenet_v2_1.0_224 batch=8: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable
  - google/mobilenet_v2_1.0_224 batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google/mobilenet_v2_1.0_224 batch=16: py_warning:UserWarning:thermal_warm_zone: 76C >= slowdown threshold - 8C = 75C (burn-in window 0)
  - google/mobilenet_v2_1.0_224 batch=16: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable
  - google/mobilenet_v2_1.0_224 batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google/mobilenet_v2_1.0_224 batch=32: py_warning:UserWarning:thermal_warm_zone: 76C >= slowdown threshold - 8C = 75C (burn-in window 0)
  - google/mobilenet_v2_1.0_224 batch=32: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable
  - google/mobilenet_v2_1.0_224 batch=32: py_warning:UserWarning:thermal_warm_zone: 79C >= slowdown threshold - 8C = 75C (sustained window 0)
  - google/mobilenet_v2_1.0_224 batch=64: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google/mobilenet_v2_1.0_224 batch=64: py_warning:UserWarning:thermal_warm_zone: 76C >= slowdown threshold - 8C = 75C (burn-in window 0)
  - google/mobilenet_v2_1.0_224 batch=64: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable
  - google/mobilenet_v2_1.0_224 batch=128: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google/mobilenet_v2_1.0_224 batch=128: py_warning:UserWarning:thermal_warm_zone: 76C >= slowdown threshold - 8C = 75C (burn-in window 0)
  - google/mobilenet_v2_1.0_224 batch=128: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable
  - google/mobilenet_v2_1.0_224 batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google/mobilenet_v2_1.0_224 batch=1: burn_in_shared_with_previous_run
  - google/mobilenet_v2_1.0_224 batch=1: resolution differs from the validated value 224
  - google/mobilenet_v2_1.0_224 batch=1: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable
  - google/mobilenet_v2_1.0_224 batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google/mobilenet_v2_1.0_224 batch=8: burn_in_shared_with_previous_run
  - google/mobilenet_v2_1.0_224 batch=8: resolution differs from the validated value 224
  - google/mobilenet_v2_1.0_224 batch=8: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable
  - google/mobilenet_v2_1.0_224 batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google/mobilenet_v2_1.0_224 batch=16: burn_in_shared_with_previous_run
  - google/mobilenet_v2_1.0_224 batch=16: resolution differs from the validated value 224
  - google/mobilenet_v2_1.0_224 batch=16: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable
  - google/mobilenet_v2_1.0_224 batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google/mobilenet_v2_1.0_224 batch=32: burn_in_shared_with_previous_run
  - google/mobilenet_v2_1.0_224 batch=32: resolution differs from the validated value 224
  - google/mobilenet_v2_1.0_224 batch=32: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable
  - google/mobilenet_v2_1.0_224 batch=64: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google/mobilenet_v2_1.0_224 batch=64: burn_in_shared_with_previous_run
  - google/mobilenet_v2_1.0_224 batch=64: resolution differs from the validated value 224
  - google/mobilenet_v2_1.0_224 batch=64: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable
  - google/mobilenet_v2_1.0_224 batch=128: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google/mobilenet_v2_1.0_224 batch=128: burn_in_shared_with_previous_run
  - google/mobilenet_v2_1.0_224 batch=128: resolution differs from the validated value 224
  - google/mobilenet_v2_1.0_224 batch=128: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable
  - google/mobilenet_v2_1.0_224 batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google/mobilenet_v2_1.0_224 batch=1: burn_in_shared_with_previous_run
  - google/mobilenet_v2_1.0_224 batch=1: resolution differs from the validated value 224
  - google/mobilenet_v2_1.0_224 batch=1: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable
  - google/mobilenet_v2_1.0_224 batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google/mobilenet_v2_1.0_224 batch=8: burn_in_shared_with_previous_run
  - google/mobilenet_v2_1.0_224 batch=8: resolution differs from the validated value 224
  - google/mobilenet_v2_1.0_224 batch=8: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable
  - google/mobilenet_v2_1.0_224 batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google/mobilenet_v2_1.0_224 batch=16: burn_in_shared_with_previous_run
  - google/mobilenet_v2_1.0_224 batch=16: resolution differs from the validated value 224
  - google/mobilenet_v2_1.0_224 batch=16: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable
  - google/mobilenet_v2_1.0_224 batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google/mobilenet_v2_1.0_224 batch=32: burn_in_shared_with_previous_run
  - google/mobilenet_v2_1.0_224 batch=32: resolution differs from the validated value 224
  - google/mobilenet_v2_1.0_224 batch=32: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable
  - google/mobilenet_v2_1.0_224 batch=64: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google/mobilenet_v2_1.0_224 batch=64: burn_in_shared_with_previous_run
  - google/mobilenet_v2_1.0_224 batch=64: resolution differs from the validated value 224
  - google/mobilenet_v2_1.0_224 batch=64: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable
  - google/mobilenet_v2_1.0_224 batch=128: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google/mobilenet_v2_1.0_224 batch=128: burn_in_shared_with_previous_run
  - google/mobilenet_v2_1.0_224 batch=128: resolution differs from the validated value 224
  - google/mobilenet_v2_1.0_224 batch=128: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable
  - google/vit-large-patch16-224 batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google/vit-large-patch16-224 batch=1: py_warning:UserWarning:thermal_warm_zone: 75C >= slowdown threshold - 8C = 75C (burn-in window 0)
  - google/vit-large-patch16-224 batch=1: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable
  - google/vit-large-patch16-224 batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google/vit-large-patch16-224 batch=8: py_warning:UserWarning:thermal_warm_zone: 75C >= slowdown threshold - 8C = 75C (burn-in window 0)
  - google/vit-large-patch16-224 batch=8: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable
  - google/vit-large-patch16-224 batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google/vit-large-patch16-224 batch=16: py_warning:UserWarning:thermal_warm_zone: 75C >= slowdown threshold - 8C = 75C (burn-in window 0)
  - google/vit-large-patch16-224 batch=16: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable
  - google/vit-large-patch16-224 batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google/vit-large-patch16-224 batch=32: py_warning:UserWarning:thermal_warm_zone: 75C >= slowdown threshold - 8C = 75C (burn-in window 0)
  - google/vit-large-patch16-224 batch=32: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable
  - google/vit-large-patch16-224 batch=32: py_warning:UserWarning:thermal_warm_zone: 79C >= slowdown threshold - 8C = 75C (sustained window 0)
  - google/vit-large-patch16-224 batch=64: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google/vit-large-patch16-224 batch=64: py_warning:UserWarning:thermal_warm_zone: 75C >= slowdown threshold - 8C = 75C (burn-in window 0)
  - google/vit-large-patch16-224 batch=64: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable
  - google/vit-large-patch16-224 batch=128: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google/vit-large-patch16-224 batch=128: py_warning:UserWarning:thermal_warm_zone: 75C >= slowdown threshold - 8C = 75C (burn-in window 0)
  - google/vit-large-patch16-224 batch=128: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable
  - microsoft/resnet-18 batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - microsoft/resnet-18 batch=1: burn_in_shared_with_previous_run
  - microsoft/resnet-18 batch=1: resolution differs from the validated value 224
  - microsoft/resnet-18 batch=1: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable
  - microsoft/resnet-18 batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - microsoft/resnet-18 batch=8: burn_in_shared_with_previous_run
  - microsoft/resnet-18 batch=8: resolution differs from the validated value 224
  - microsoft/resnet-18 batch=8: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable
  - microsoft/resnet-18 batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - microsoft/resnet-18 batch=16: burn_in_shared_with_previous_run
  - microsoft/resnet-18 batch=16: resolution differs from the validated value 224
  - microsoft/resnet-18 batch=16: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable
  - microsoft/resnet-18 batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - microsoft/resnet-18 batch=32: burn_in_shared_with_previous_run
  - microsoft/resnet-18 batch=32: resolution differs from the validated value 224
  - microsoft/resnet-18 batch=32: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable
  - microsoft/resnet-18 batch=64: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - microsoft/resnet-18 batch=64: burn_in_shared_with_previous_run
  - microsoft/resnet-18 batch=64: resolution differs from the validated value 224
  - microsoft/resnet-18 batch=64: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable
  - microsoft/resnet-18 batch=128: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - microsoft/resnet-18 batch=128: burn_in_shared_with_previous_run
  - microsoft/resnet-18 batch=128: resolution differs from the validated value 224
  - microsoft/resnet-18 batch=128: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable
  - microsoft/resnet-18 batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - microsoft/resnet-18 batch=1: py_warning:UserWarning:thermal_warm_zone: 81C >= slowdown threshold - 8C = 75C (burn-in window 0)
  - microsoft/resnet-18 batch=1: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable
  - microsoft/resnet-18 batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - microsoft/resnet-18 batch=8: py_warning:UserWarning:thermal_warm_zone: 81C >= slowdown threshold - 8C = 75C (burn-in window 0)
  - microsoft/resnet-18 batch=8: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable
  - microsoft/resnet-18 batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - microsoft/resnet-18 batch=16: py_warning:UserWarning:thermal_warm_zone: 81C >= slowdown threshold - 8C = 75C (burn-in window 0)
  - microsoft/resnet-18 batch=16: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable
  - microsoft/resnet-18 batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - microsoft/resnet-18 batch=32: py_warning:UserWarning:thermal_warm_zone: 81C >= slowdown threshold - 8C = 75C (burn-in window 0)
  - microsoft/resnet-18 batch=32: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable
  - microsoft/resnet-18 batch=32: py_warning:UserWarning:thermal_warm_zone: 82C >= slowdown threshold - 8C = 75C (sustained window 0)
  - microsoft/resnet-18 batch=64: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - microsoft/resnet-18 batch=64: py_warning:UserWarning:thermal_warm_zone: 81C >= slowdown threshold - 8C = 75C (burn-in window 0)
  - microsoft/resnet-18 batch=64: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable
  - microsoft/resnet-18 batch=128: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - microsoft/resnet-18 batch=128: py_warning:UserWarning:thermal_warm_zone: 81C >= slowdown threshold - 8C = 75C (burn-in window 0)
  - microsoft/resnet-18 batch=128: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable
  - microsoft/resnet-18 batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - microsoft/resnet-18 batch=1: burn_in_shared_with_previous_run
  - microsoft/resnet-18 batch=1: resolution differs from the validated value 224
  - microsoft/resnet-18 batch=1: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable
  - microsoft/resnet-18 batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - microsoft/resnet-18 batch=8: burn_in_shared_with_previous_run
  - microsoft/resnet-18 batch=8: resolution differs from the validated value 224
  - microsoft/resnet-18 batch=8: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable
  - microsoft/resnet-18 batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - microsoft/resnet-18 batch=16: burn_in_shared_with_previous_run
  - microsoft/resnet-18 batch=16: resolution differs from the validated value 224
  - microsoft/resnet-18 batch=16: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable
  - microsoft/resnet-18 batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - microsoft/resnet-18 batch=32: burn_in_shared_with_previous_run
  - microsoft/resnet-18 batch=32: resolution differs from the validated value 224
  - microsoft/resnet-18 batch=32: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable
  - microsoft/resnet-18 batch=64: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - microsoft/resnet-18 batch=64: burn_in_shared_with_previous_run
  - microsoft/resnet-18 batch=64: resolution differs from the validated value 224
  - microsoft/resnet-18 batch=64: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable
  - microsoft/resnet-18 batch=128: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - microsoft/resnet-18 batch=128: burn_in_shared_with_previous_run
  - microsoft/resnet-18 batch=128: resolution differs from the validated value 224
  - microsoft/resnet-18 batch=128: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable
  - microsoft/resnet-18 batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - microsoft/resnet-18 batch=1: burn_in_shared_with_previous_run
  - microsoft/resnet-18 batch=1: resolution differs from the validated value 224
  - microsoft/resnet-18 batch=1: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable
  - microsoft/resnet-18 batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - microsoft/resnet-18 batch=8: burn_in_shared_with_previous_run
  - microsoft/resnet-18 batch=8: resolution differs from the validated value 224
  - microsoft/resnet-18 batch=8: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable
  - microsoft/resnet-18 batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - microsoft/resnet-18 batch=16: burn_in_shared_with_previous_run
  - microsoft/resnet-18 batch=16: resolution differs from the validated value 224
  - microsoft/resnet-18 batch=16: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable
  - microsoft/resnet-18 batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - microsoft/resnet-18 batch=32: burn_in_shared_with_previous_run
  - microsoft/resnet-18 batch=32: resolution differs from the validated value 224
  - microsoft/resnet-18 batch=32: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable
  - microsoft/resnet-18 batch=64: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - microsoft/resnet-18 batch=64: burn_in_shared_with_previous_run
  - microsoft/resnet-18 batch=64: resolution differs from the validated value 224
  - microsoft/resnet-18 batch=64: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable
  - microsoft/resnet-18 batch=128: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - microsoft/resnet-18 batch=128: burn_in_shared_with_previous_run
  - microsoft/resnet-18 batch=128: resolution differs from the validated value 224
  - microsoft/resnet-18 batch=128: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable
  - microsoft/resnet-50 batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - microsoft/resnet-50 batch=1: burn_in_shared_with_previous_run
  - microsoft/resnet-50 batch=1: resolution differs from the validated value 224
  - microsoft/resnet-50 batch=1: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable
  - microsoft/resnet-50 batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - microsoft/resnet-50 batch=8: burn_in_shared_with_previous_run
  - microsoft/resnet-50 batch=8: resolution differs from the validated value 224
  - microsoft/resnet-50 batch=8: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable
  - microsoft/resnet-50 batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - microsoft/resnet-50 batch=16: burn_in_shared_with_previous_run
  - microsoft/resnet-50 batch=16: resolution differs from the validated value 224
  - microsoft/resnet-50 batch=16: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable
  - microsoft/resnet-50 batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - microsoft/resnet-50 batch=32: burn_in_shared_with_previous_run
  - microsoft/resnet-50 batch=32: resolution differs from the validated value 224
  - microsoft/resnet-50 batch=32: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable
  - microsoft/resnet-50 batch=64: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - microsoft/resnet-50 batch=64: burn_in_shared_with_previous_run
  - microsoft/resnet-50 batch=64: resolution differs from the validated value 224
  - microsoft/resnet-50 batch=64: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable
  - microsoft/resnet-50 batch=128: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - microsoft/resnet-50 batch=128: burn_in_shared_with_previous_run
  - microsoft/resnet-50 batch=128: resolution differs from the validated value 224
  - microsoft/resnet-50 batch=128: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable
  - microsoft/resnet-50 batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - microsoft/resnet-50 batch=1: py_warning:UserWarning:thermal_warm_zone: 77C >= slowdown threshold - 8C = 75C (burn-in window 0)
  - microsoft/resnet-50 batch=1: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable
  - microsoft/resnet-50 batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - microsoft/resnet-50 batch=8: py_warning:UserWarning:thermal_warm_zone: 77C >= slowdown threshold - 8C = 75C (burn-in window 0)
  - microsoft/resnet-50 batch=8: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable
  - microsoft/resnet-50 batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - microsoft/resnet-50 batch=16: py_warning:UserWarning:thermal_warm_zone: 77C >= slowdown threshold - 8C = 75C (burn-in window 0)
  - microsoft/resnet-50 batch=16: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable
  - microsoft/resnet-50 batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - microsoft/resnet-50 batch=32: py_warning:UserWarning:thermal_warm_zone: 77C >= slowdown threshold - 8C = 75C (burn-in window 0)
  - microsoft/resnet-50 batch=32: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable
  - microsoft/resnet-50 batch=32: py_warning:UserWarning:thermal_warm_zone: 79C >= slowdown threshold - 8C = 75C (sustained window 0)
  - microsoft/resnet-50 batch=64: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - microsoft/resnet-50 batch=64: py_warning:UserWarning:thermal_warm_zone: 77C >= slowdown threshold - 8C = 75C (burn-in window 0)
  - microsoft/resnet-50 batch=64: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable
  - microsoft/resnet-50 batch=128: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - microsoft/resnet-50 batch=128: py_warning:UserWarning:thermal_warm_zone: 77C >= slowdown threshold - 8C = 75C (burn-in window 0)
  - microsoft/resnet-50 batch=128: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable
  - microsoft/resnet-50 batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - microsoft/resnet-50 batch=1: burn_in_shared_with_previous_run
  - microsoft/resnet-50 batch=1: resolution differs from the validated value 224
  - microsoft/resnet-50 batch=1: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable
  - microsoft/resnet-50 batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - microsoft/resnet-50 batch=8: burn_in_shared_with_previous_run
  - microsoft/resnet-50 batch=8: resolution differs from the validated value 224
  - microsoft/resnet-50 batch=8: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable
  - microsoft/resnet-50 batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - microsoft/resnet-50 batch=16: burn_in_shared_with_previous_run
  - microsoft/resnet-50 batch=16: resolution differs from the validated value 224
  - microsoft/resnet-50 batch=16: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable
  - microsoft/resnet-50 batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - microsoft/resnet-50 batch=32: burn_in_shared_with_previous_run
  - microsoft/resnet-50 batch=32: resolution differs from the validated value 224
  - microsoft/resnet-50 batch=32: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable
  - microsoft/resnet-50 batch=64: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - microsoft/resnet-50 batch=64: burn_in_shared_with_previous_run
  - microsoft/resnet-50 batch=64: resolution differs from the validated value 224
  - microsoft/resnet-50 batch=64: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable
  - microsoft/resnet-50 batch=128: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - microsoft/resnet-50 batch=128: burn_in_shared_with_previous_run
  - microsoft/resnet-50 batch=128: resolution differs from the validated value 224
  - microsoft/resnet-50 batch=128: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable
  - microsoft/resnet-50 batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - microsoft/resnet-50 batch=1: burn_in_shared_with_previous_run
  - microsoft/resnet-50 batch=1: resolution differs from the validated value 224
  - microsoft/resnet-50 batch=1: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable
  - microsoft/resnet-50 batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - microsoft/resnet-50 batch=8: burn_in_shared_with_previous_run
  - microsoft/resnet-50 batch=8: resolution differs from the validated value 224
  - microsoft/resnet-50 batch=8: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable
  - microsoft/resnet-50 batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - microsoft/resnet-50 batch=16: burn_in_shared_with_previous_run
  - microsoft/resnet-50 batch=16: resolution differs from the validated value 224
  - microsoft/resnet-50 batch=16: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable
  - microsoft/resnet-50 batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - microsoft/resnet-50 batch=32: burn_in_shared_with_previous_run
  - microsoft/resnet-50 batch=32: resolution differs from the validated value 224
  - microsoft/resnet-50 batch=32: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable
  - microsoft/resnet-50 batch=64: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - microsoft/resnet-50 batch=64: burn_in_shared_with_previous_run
  - microsoft/resnet-50 batch=64: resolution differs from the validated value 224
  - microsoft/resnet-50 batch=64: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable
  - microsoft/resnet-50 batch=128: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - microsoft/resnet-50 batch=128: burn_in_shared_with_previous_run
  - microsoft/resnet-50 batch=128: resolution differs from the validated value 224
  - microsoft/resnet-50 batch=128: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable
  - openai-community/gpt2 batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2 batch=1: burn_in_shared_with_previous_run
  - openai-community/gpt2 batch=1: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2 batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2 batch=8: burn_in_shared_with_previous_run
  - openai-community/gpt2 batch=8: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2 batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2 batch=16: burn_in_shared_with_previous_run
  - openai-community/gpt2 batch=16: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2 batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2 batch=32: burn_in_shared_with_previous_run
  - openai-community/gpt2 batch=32: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2 batch=64: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2 batch=64: burn_in_shared_with_previous_run
  - openai-community/gpt2 batch=64: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2 batch=128: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2 batch=128: burn_in_shared_with_previous_run
  - openai-community/gpt2 batch=128: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2 batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2 batch=1: py_warning:UserWarning:thermal_warm_zone: 81C >= slowdown threshold - 8C = 75C (generate burn-in call 0)
  - openai-community/gpt2 batch=1: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2 batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2 batch=8: py_warning:UserWarning:thermal_warm_zone: 81C >= slowdown threshold - 8C = 75C (generate burn-in call 0)
  - openai-community/gpt2 batch=8: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2 batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2 batch=16: py_warning:UserWarning:thermal_warm_zone: 81C >= slowdown threshold - 8C = 75C (generate burn-in call 0)
  - openai-community/gpt2 batch=16: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2 batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2 batch=32: py_warning:UserWarning:thermal_warm_zone: 81C >= slowdown threshold - 8C = 75C (generate burn-in call 0)
  - openai-community/gpt2 batch=32: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2 batch=32: py_warning:UserWarning:thermal_warm_zone: 81C >= slowdown threshold - 8C = 75C (generate sustained call 0)
  - openai-community/gpt2 batch=64: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2 batch=64: py_warning:UserWarning:thermal_warm_zone: 81C >= slowdown threshold - 8C = 75C (generate burn-in call 0)
  - openai-community/gpt2 batch=64: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2 batch=128: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2 batch=128: py_warning:UserWarning:thermal_warm_zone: 81C >= slowdown threshold - 8C = 75C (generate burn-in call 0)
  - openai-community/gpt2 batch=128: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2 batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2 batch=1: burn_in_shared_with_previous_run
  - openai-community/gpt2 batch=1: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2 batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2 batch=8: burn_in_shared_with_previous_run
  - openai-community/gpt2 batch=8: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2 batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2 batch=16: burn_in_shared_with_previous_run
  - openai-community/gpt2 batch=16: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2 batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2 batch=32: burn_in_shared_with_previous_run
  - openai-community/gpt2 batch=32: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2 batch=64: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2 batch=64: burn_in_shared_with_previous_run
  - openai-community/gpt2 batch=64: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2 batch=128: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2 batch=128: burn_in_shared_with_previous_run
  - openai-community/gpt2 batch=128: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2 batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2 batch=1: burn_in_shared_with_previous_run
  - openai-community/gpt2 batch=1: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2 batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2 batch=8: burn_in_shared_with_previous_run
  - openai-community/gpt2 batch=8: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2 batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2 batch=16: burn_in_shared_with_previous_run
  - openai-community/gpt2 batch=16: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2 batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2 batch=32: burn_in_shared_with_previous_run
  - openai-community/gpt2 batch=32: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2 batch=64: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2 batch=64: burn_in_shared_with_previous_run
  - openai-community/gpt2 batch=64: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2 batch=128: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2 batch=128: burn_in_shared_with_previous_run
  - openai-community/gpt2 batch=128: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2 batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2 batch=1: burn_in_shared_with_previous_run
  - openai-community/gpt2 batch=1: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2 batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2 batch=8: burn_in_shared_with_previous_run
  - openai-community/gpt2 batch=8: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2 batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2 batch=16: burn_in_shared_with_previous_run
  - openai-community/gpt2 batch=16: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2 batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2 batch=32: burn_in_shared_with_previous_run
  - openai-community/gpt2 batch=32: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2 batch=64: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2 batch=64: burn_in_shared_with_previous_run
  - openai-community/gpt2 batch=64: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2 batch=128: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2 batch=128: burn_in_shared_with_previous_run
  - openai-community/gpt2 batch=128: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2 batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2 batch=1: burn_in_shared_with_previous_run
  - openai-community/gpt2 batch=1: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2 batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2 batch=8: burn_in_shared_with_previous_run
  - openai-community/gpt2 batch=8: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2 batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2 batch=16: burn_in_shared_with_previous_run
  - openai-community/gpt2 batch=16: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2 batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2 batch=32: burn_in_shared_with_previous_run
  - openai-community/gpt2 batch=32: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2 batch=64: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2 batch=64: burn_in_shared_with_previous_run
  - openai-community/gpt2 batch=64: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2 batch=128: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2 batch=128: burn_in_shared_with_previous_run
  - openai-community/gpt2 batch=128: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2 batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2 batch=1: burn_in_shared_with_previous_run
  - openai-community/gpt2 batch=1: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2 batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2 batch=8: burn_in_shared_with_previous_run
  - openai-community/gpt2 batch=8: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2 batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2 batch=16: burn_in_shared_with_previous_run
  - openai-community/gpt2 batch=16: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2 batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2 batch=32: burn_in_shared_with_previous_run
  - openai-community/gpt2 batch=32: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2 batch=64: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2 batch=64: burn_in_shared_with_previous_run
  - openai-community/gpt2 batch=64: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2 batch=128: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2 batch=128: burn_in_shared_with_previous_run
  - openai-community/gpt2 batch=128: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2 batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2 batch=1: burn_in_shared_with_previous_run
  - openai-community/gpt2 batch=1: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2 batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2 batch=8: burn_in_shared_with_previous_run
  - openai-community/gpt2 batch=8: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2 batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2 batch=16: burn_in_shared_with_previous_run
  - openai-community/gpt2 batch=16: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2 batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2 batch=32: burn_in_shared_with_previous_run
  - openai-community/gpt2 batch=32: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2 batch=64: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2 batch=64: burn_in_shared_with_previous_run
  - openai-community/gpt2 batch=64: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2 batch=128: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2 batch=128: burn_in_shared_with_previous_run
  - openai-community/gpt2 batch=128: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2 batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2 batch=1: burn_in_shared_with_previous_run
  - openai-community/gpt2 batch=1: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2 batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2 batch=8: burn_in_shared_with_previous_run
  - openai-community/gpt2 batch=8: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2 batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2 batch=16: burn_in_shared_with_previous_run
  - openai-community/gpt2 batch=16: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2 batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2 batch=32: burn_in_shared_with_previous_run
  - openai-community/gpt2 batch=32: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2 batch=64: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2 batch=64: burn_in_shared_with_previous_run
  - openai-community/gpt2 batch=64: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2 batch=128: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2 batch=128: burn_in_shared_with_previous_run
  - openai-community/gpt2 batch=128: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-medium batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-medium batch=1: burn_in_shared_with_previous_run
  - openai-community/gpt2-medium batch=1: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-medium batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-medium batch=8: burn_in_shared_with_previous_run
  - openai-community/gpt2-medium batch=8: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-medium batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-medium batch=16: burn_in_shared_with_previous_run
  - openai-community/gpt2-medium batch=16: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-medium batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-medium batch=32: burn_in_shared_with_previous_run
  - openai-community/gpt2-medium batch=32: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-medium batch=64: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-medium batch=64: burn_in_shared_with_previous_run
  - openai-community/gpt2-medium batch=64: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-medium batch=128: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-medium batch=128: burn_in_shared_with_previous_run
  - openai-community/gpt2-medium batch=128: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-medium batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-medium batch=1: py_warning:UserWarning:thermal_warm_zone: 81C >= slowdown threshold - 8C = 75C (generate burn-in call 0)
  - openai-community/gpt2-medium batch=1: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-medium batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-medium batch=8: py_warning:UserWarning:thermal_warm_zone: 81C >= slowdown threshold - 8C = 75C (generate burn-in call 0)
  - openai-community/gpt2-medium batch=8: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-medium batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-medium batch=16: py_warning:UserWarning:thermal_warm_zone: 81C >= slowdown threshold - 8C = 75C (generate burn-in call 0)
  - openai-community/gpt2-medium batch=16: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-medium batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-medium batch=32: py_warning:UserWarning:thermal_warm_zone: 81C >= slowdown threshold - 8C = 75C (generate burn-in call 0)
  - openai-community/gpt2-medium batch=32: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-medium batch=32: py_warning:UserWarning:thermal_warm_zone: 81C >= slowdown threshold - 8C = 75C (generate sustained call 0)
  - openai-community/gpt2-medium batch=64: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-medium batch=64: py_warning:UserWarning:thermal_warm_zone: 81C >= slowdown threshold - 8C = 75C (generate burn-in call 0)
  - openai-community/gpt2-medium batch=64: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-medium batch=128: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-medium batch=128: py_warning:UserWarning:thermal_warm_zone: 81C >= slowdown threshold - 8C = 75C (generate burn-in call 0)
  - openai-community/gpt2-medium batch=128: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-medium batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-medium batch=1: burn_in_shared_with_previous_run
  - openai-community/gpt2-medium batch=1: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-medium batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-medium batch=8: burn_in_shared_with_previous_run
  - openai-community/gpt2-medium batch=8: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-medium batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-medium batch=16: burn_in_shared_with_previous_run
  - openai-community/gpt2-medium batch=16: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-medium batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-medium batch=32: burn_in_shared_with_previous_run
  - openai-community/gpt2-medium batch=32: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-medium batch=64: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-medium batch=64: burn_in_shared_with_previous_run
  - openai-community/gpt2-medium batch=64: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-medium batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-medium batch=1: burn_in_shared_with_previous_run
  - openai-community/gpt2-medium batch=1: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-medium batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-medium batch=8: burn_in_shared_with_previous_run
  - openai-community/gpt2-medium batch=8: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-medium batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-medium batch=16: burn_in_shared_with_previous_run
  - openai-community/gpt2-medium batch=16: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-medium batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-medium batch=32: burn_in_shared_with_previous_run
  - openai-community/gpt2-medium batch=32: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-medium batch=64: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-medium batch=64: burn_in_shared_with_previous_run
  - openai-community/gpt2-medium batch=64: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-medium batch=128: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-medium batch=128: burn_in_shared_with_previous_run
  - openai-community/gpt2-medium batch=128: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-medium batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-medium batch=1: burn_in_shared_with_previous_run
  - openai-community/gpt2-medium batch=1: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-medium batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-medium batch=8: burn_in_shared_with_previous_run
  - openai-community/gpt2-medium batch=8: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-medium batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-medium batch=16: burn_in_shared_with_previous_run
  - openai-community/gpt2-medium batch=16: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-medium batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-medium batch=32: burn_in_shared_with_previous_run
  - openai-community/gpt2-medium batch=32: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-medium batch=64: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-medium batch=64: burn_in_shared_with_previous_run
  - openai-community/gpt2-medium batch=64: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-medium batch=128: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-medium batch=128: burn_in_shared_with_previous_run
  - openai-community/gpt2-medium batch=128: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-medium batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-medium batch=1: burn_in_shared_with_previous_run
  - openai-community/gpt2-medium batch=1: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-medium batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-medium batch=8: burn_in_shared_with_previous_run
  - openai-community/gpt2-medium batch=8: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-medium batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-medium batch=16: burn_in_shared_with_previous_run
  - openai-community/gpt2-medium batch=16: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-medium batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-medium batch=32: burn_in_shared_with_previous_run
  - openai-community/gpt2-medium batch=32: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-medium batch=64: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-medium batch=64: burn_in_shared_with_previous_run
  - openai-community/gpt2-medium batch=64: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-medium batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-medium batch=1: burn_in_shared_with_previous_run
  - openai-community/gpt2-medium batch=1: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-medium batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-medium batch=8: burn_in_shared_with_previous_run
  - openai-community/gpt2-medium batch=8: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-medium batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-medium batch=16: burn_in_shared_with_previous_run
  - openai-community/gpt2-medium batch=16: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-medium batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-medium batch=32: burn_in_shared_with_previous_run
  - openai-community/gpt2-medium batch=32: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-medium batch=64: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-medium batch=64: burn_in_shared_with_previous_run
  - openai-community/gpt2-medium batch=64: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-medium batch=128: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-medium batch=128: burn_in_shared_with_previous_run
  - openai-community/gpt2-medium batch=128: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-medium batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-medium batch=1: burn_in_shared_with_previous_run
  - openai-community/gpt2-medium batch=1: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-medium batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-medium batch=8: burn_in_shared_with_previous_run
  - openai-community/gpt2-medium batch=8: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-medium batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-medium batch=16: burn_in_shared_with_previous_run
  - openai-community/gpt2-medium batch=16: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-medium batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-medium batch=32: burn_in_shared_with_previous_run
  - openai-community/gpt2-medium batch=32: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-medium batch=64: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-medium batch=64: burn_in_shared_with_previous_run
  - openai-community/gpt2-medium batch=64: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-medium batch=128: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-medium batch=128: burn_in_shared_with_previous_run
  - openai-community/gpt2-medium batch=128: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-medium batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-medium batch=1: burn_in_shared_with_previous_run
  - openai-community/gpt2-medium batch=1: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-medium batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-medium batch=8: burn_in_shared_with_previous_run
  - openai-community/gpt2-medium batch=8: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-medium batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-medium batch=16: burn_in_shared_with_previous_run
  - openai-community/gpt2-medium batch=16: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-medium batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-medium batch=32: burn_in_shared_with_previous_run
  - openai-community/gpt2-medium batch=32: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-medium batch=64: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-medium batch=64: burn_in_shared_with_previous_run
  - openai-community/gpt2-medium batch=64: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-xl batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-xl batch=1: burn_in_shared_with_previous_run
  - openai-community/gpt2-xl batch=1: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-xl batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-xl batch=8: burn_in_shared_with_previous_run
  - openai-community/gpt2-xl batch=8: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-xl batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-xl batch=16: burn_in_shared_with_previous_run
  - openai-community/gpt2-xl batch=16: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-xl batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-xl batch=32: burn_in_shared_with_previous_run
  - openai-community/gpt2-xl batch=32: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-xl batch=64: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-xl batch=64: burn_in_shared_with_previous_run
  - openai-community/gpt2-xl batch=64: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-xl batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-xl batch=1: py_warning:UserWarning:thermal_warm_zone: 80C >= slowdown threshold - 8C = 75C (generate burn-in call 0)
  - openai-community/gpt2-xl batch=1: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-xl batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-xl batch=8: py_warning:UserWarning:thermal_warm_zone: 80C >= slowdown threshold - 8C = 75C (generate burn-in call 0)
  - openai-community/gpt2-xl batch=8: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-xl batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-xl batch=16: py_warning:UserWarning:thermal_warm_zone: 80C >= slowdown threshold - 8C = 75C (generate burn-in call 0)
  - openai-community/gpt2-xl batch=16: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-xl batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-xl batch=32: py_warning:UserWarning:thermal_warm_zone: 80C >= slowdown threshold - 8C = 75C (generate burn-in call 0)
  - openai-community/gpt2-xl batch=32: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-xl batch=32: py_warning:UserWarning:thermal_warm_zone: 80C >= slowdown threshold - 8C = 75C (generate sustained call 0)
  - openai-community/gpt2-xl batch=64: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-xl batch=64: py_warning:UserWarning:thermal_warm_zone: 80C >= slowdown threshold - 8C = 75C (generate burn-in call 0)
  - openai-community/gpt2-xl batch=64: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-xl batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-xl batch=1: burn_in_shared_with_previous_run
  - openai-community/gpt2-xl batch=1: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-xl batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-xl batch=8: burn_in_shared_with_previous_run
  - openai-community/gpt2-xl batch=8: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-xl batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-xl batch=16: burn_in_shared_with_previous_run
  - openai-community/gpt2-xl batch=16: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-xl batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-xl batch=32: burn_in_shared_with_previous_run
  - openai-community/gpt2-xl batch=32: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-xl batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-xl batch=1: burn_in_shared_with_previous_run
  - openai-community/gpt2-xl batch=1: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-xl batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-xl batch=8: burn_in_shared_with_previous_run
  - openai-community/gpt2-xl batch=8: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-xl batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-xl batch=16: burn_in_shared_with_previous_run
  - openai-community/gpt2-xl batch=16: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-xl batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-xl batch=32: burn_in_shared_with_previous_run
  - openai-community/gpt2-xl batch=32: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-xl batch=64: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-xl batch=64: burn_in_shared_with_previous_run
  - openai-community/gpt2-xl batch=64: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-xl batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-xl batch=1: burn_in_shared_with_previous_run
  - openai-community/gpt2-xl batch=1: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-xl batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-xl batch=8: burn_in_shared_with_previous_run
  - openai-community/gpt2-xl batch=8: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-xl batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-xl batch=16: burn_in_shared_with_previous_run
  - openai-community/gpt2-xl batch=16: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-xl batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-xl batch=32: burn_in_shared_with_previous_run
  - openai-community/gpt2-xl batch=32: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-xl batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-xl batch=1: burn_in_shared_with_previous_run
  - openai-community/gpt2-xl batch=1: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-xl batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-xl batch=8: burn_in_shared_with_previous_run
  - openai-community/gpt2-xl batch=8: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-xl batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-xl batch=16: burn_in_shared_with_previous_run
  - openai-community/gpt2-xl batch=16: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-xl batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-xl batch=32: burn_in_shared_with_previous_run
  - openai-community/gpt2-xl batch=32: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-xl batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-xl batch=1: burn_in_shared_with_previous_run
  - openai-community/gpt2-xl batch=1: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-xl batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-xl batch=8: burn_in_shared_with_previous_run
  - openai-community/gpt2-xl batch=8: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-xl batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-xl batch=16: burn_in_shared_with_previous_run
  - openai-community/gpt2-xl batch=16: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-xl batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-xl batch=32: burn_in_shared_with_previous_run
  - openai-community/gpt2-xl batch=32: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-xl batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-xl batch=1: burn_in_shared_with_previous_run
  - openai-community/gpt2-xl batch=1: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-xl batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-xl batch=8: burn_in_shared_with_previous_run
  - openai-community/gpt2-xl batch=8: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-xl batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-xl batch=16: burn_in_shared_with_previous_run
  - openai-community/gpt2-xl batch=16: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-xl batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-xl batch=32: burn_in_shared_with_previous_run
  - openai-community/gpt2-xl batch=32: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-xl batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-xl batch=1: burn_in_shared_with_previous_run
  - openai-community/gpt2-xl batch=1: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-xl batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-xl batch=8: burn_in_shared_with_previous_run
  - openai-community/gpt2-xl batch=8: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-xl batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-xl batch=16: burn_in_shared_with_previous_run
  - openai-community/gpt2-xl batch=16: py_warning:UserWarning:iters=5 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
- OOM이 난 배치: 없음
- 예측 실패한 배치: ['google/mobilenet_v2_1.0_224 batch=1 (NotImplementedError: Model MobileNetV2ForImageClassification is not supported yet, supported models: AlbertForMaskedLM, AlbertForMultipleChoice, AlbertForPreTraining, AlbertForQuestionAnswering, AlbertForSequenceClassification, AlbertForTokenClassification, AlbertModel, AltCLIPModel, AltCLIPTextModel, AltCLIPVisionModel, BartForCausalLM, BartForConditionalGeneration, BartForQuestionAnswering, BartForSequenceClassification, BartModel, BertForMaskedLM, BertForMultipleChoice, BertForNextSentencePrediction, BertForPreTraining, BertForQuestionAnswering, BertForSequenceClassification, BertForTokenClassification, BertLMHeadModel, BertModel, BlenderbotForCausalLM, BlenderbotForConditionalGeneration, BlenderbotModel, BlenderbotSmallForCausalLM, BlenderbotSmallForConditionalGeneration, BlenderbotSmallModel, BloomForCausalLM, BloomForQuestionAnswering, BloomForSequenceClassification, BloomForTokenClassification, BloomModel, CLIPForImageClassification, CLIPModel, CLIPTextModel, CLIPTextModelWithProjection, CLIPVisionModel, CLIPVisionModelWithProjection, CohereForCausalLM, CohereModel, ConvNextBackbone, ConvNextForImageClassification, ConvNextModel, DebertaForMaskedLM, DebertaForQuestionAnswering, DebertaForSequenceClassification, DebertaForTokenClassification, DebertaModel, DebertaV2ForMaskedLM, DebertaV2ForMultipleChoice, DebertaV2ForQuestionAnswering, DebertaV2ForSequenceClassification, DebertaV2ForTokenClassification, DebertaV2Model, Dinov2Backbone, Dinov2ForImageClassification, Dinov2Model, DistilBertForMaskedLM, DistilBertForMultipleChoice, DistilBertForQuestionAnswering, DistilBertForSequenceClassification, DistilBertForTokenClassification, DistilBertModel, DonutSwinModel, ElectraForCausalLM, ElectraForMaskedLM, ElectraForMultipleChoice, ElectraForPreTraining, ElectraForQuestionAnswering, ElectraForSequenceClassification, ElectraForTokenClassification, ElectraModel, GPT2DoubleHeadsModel, GPT2ForQuestionAnswering, GPT2ForSequenceClassification, GPT2ForTokenClassification, GPT2LMHeadModel, GPT2Model, GPTJForCausalLM, GPTJForQuestionAnswering, GPTJForSequenceClassification, GPTJModel, GPTNeoForCausalLM, GPTNeoForQuestionAnswering, GPTNeoForSequenceClassification, GPTNeoForTokenClassification, GPTNeoModel, GitVisionModel, HieraBackbone, HieraForImageClassification, HieraForPreTraining, HieraModel, HubertForCTC, HubertForSequenceClassification, HubertModel, LayoutLMForMaskedLM, LayoutLMForQuestionAnswering, LayoutLMForSequenceClassification, LayoutLMForTokenClassification, LayoutLMModel, LlamaForCausalLM, LlamaForQuestionAnswering, LlamaForSequenceClassification, LlamaForTokenClassification, LlamaModel, LxmertForPreTraining, LxmertForQuestionAnswering, LxmertModel, M2M100ForConditionalGeneration, M2M100Model, MBartForCausalLM, MBartForConditionalGeneration, MBartForQuestionAnswering, MBartForSequenceClassification, MBartModel, MT5ForConditionalGeneration, MT5ForQuestionAnswering, MT5ForSequenceClassification, MT5ForTokenClassification, MT5Model, MarianForCausalLM, MarianMTModel, MarianModel, MegatronBertForCausalLM, MegatronBertForMaskedLM, MegatronBertForMultipleChoice, MegatronBertForNextSentencePrediction, MegatronBertForPreTraining, MegatronBertForQuestionAnswering, MegatronBertForSequenceClassification, MegatronBertForTokenClassification, MegatronBertModel, MistralForCausalLM, MistralForSequenceClassification, MistralForTokenClassification, MistralModel, MixtralForCausalLM, MixtralForSequenceClassification, MixtralForTokenClassification, MixtralModel, MobileBertForMaskedLM, MobileBertForMultipleChoice, MobileBertForNextSentencePrediction, MobileBertForPreTraining, MobileBertForQuestionAnswering, MobileBertForSequenceClassification, MobileBertForTokenClassification, MobileBertModel, NezhaForMaskedLM, NezhaForMultipleChoice, NezhaForNextSentencePrediction, NezhaForPreTraining, NezhaForQuestionAnswering, NezhaForSequenceClassification, NezhaForTokenClassification, NezhaModel, OPTForCausalLM, OPTForQuestionAnswering, OPTForSequenceClassification, OPTModel, PLBartForCausalLM, PLBartForConditionalGeneration, PLBartForSequenceClassification, PLBartModel, PeftModelForCausalLM, PeftModelForSeq2SeqLM, PegasusForCausalLM, PegasusForConditionalGeneration, PegasusModel, Qwen2ForCausalLM, Qwen2ForSequenceClassification, Qwen2ForTokenClassification, Qwen2Model, Qwen2MoeForCausalLM, Qwen2MoeForSequenceClassification, Qwen2MoeForTokenClassification, Qwen2MoeModel, ResNetBackbone, ResNetForImageClassification, ResNetModel, RobertaForCausalLM, RobertaForMaskedLM, RobertaForMultipleChoice, RobertaForQuestionAnswering, RobertaForSequenceClassification, RobertaForTokenClassification, RobertaModel, SegformerForImageClassification, SegformerForSemanticSegmentation, SegformerModel, Speech2Text2Decoder, Speech2Text2ForCausalLM, Speech2TextForConditionalGeneration, Speech2TextModel, SwinBackbone, SwinForImageClassification, SwinForMaskedImageModeling, SwinModel, T5ForConditionalGeneration, T5ForQuestionAnswering, T5ForSequenceClassification, T5ForTokenClassification, T5Model, TrOCRDecoder, TrOCRForCausalLM, ViTForImageClassification, ViTForMaskedImageModeling, ViTModel, Wav2Vec2ForCTC, Wav2Vec2ForMaskedLM, Wav2Vec2ForPreTraining, Wav2Vec2ForSequenceClassification, Wav2Vec2Model, XGLMForCausalLM, XGLMModel)', 'google/mobilenet_v2_1.0_224 batch=8 (NotImplementedError: Model MobileNetV2ForImageClassification is not supported yet, supported models: AlbertForMaskedLM, AlbertForMultipleChoice, AlbertForPreTraining, AlbertForQuestionAnswering, AlbertForSequenceClassification, AlbertForTokenClassification, AlbertModel, AltCLIPModel, AltCLIPTextModel, AltCLIPVisionModel, BartForCausalLM, BartForConditionalGeneration, BartForQuestionAnswering, BartForSequenceClassification, BartModel, BertForMaskedLM, BertForMultipleChoice, BertForNextSentencePrediction, BertForPreTraining, BertForQuestionAnswering, BertForSequenceClassification, BertForTokenClassification, BertLMHeadModel, BertModel, BlenderbotForCausalLM, BlenderbotForConditionalGeneration, BlenderbotModel, BlenderbotSmallForCausalLM, BlenderbotSmallForConditionalGeneration, BlenderbotSmallModel, BloomForCausalLM, BloomForQuestionAnswering, BloomForSequenceClassification, BloomForTokenClassification, BloomModel, CLIPForImageClassification, CLIPModel, CLIPTextModel, CLIPTextModelWithProjection, CLIPVisionModel, CLIPVisionModelWithProjection, CohereForCausalLM, CohereModel, ConvNextBackbone, ConvNextForImageClassification, ConvNextModel, DebertaForMaskedLM, DebertaForQuestionAnswering, DebertaForSequenceClassification, DebertaForTokenClassification, DebertaModel, DebertaV2ForMaskedLM, DebertaV2ForMultipleChoice, DebertaV2ForQuestionAnswering, DebertaV2ForSequenceClassification, DebertaV2ForTokenClassification, DebertaV2Model, Dinov2Backbone, Dinov2ForImageClassification, Dinov2Model, DistilBertForMaskedLM, DistilBertForMultipleChoice, DistilBertForQuestionAnswering, DistilBertForSequenceClassification, DistilBertForTokenClassification, DistilBertModel, DonutSwinModel, ElectraForCausalLM, ElectraForMaskedLM, ElectraForMultipleChoice, ElectraForPreTraining, ElectraForQuestionAnswering, ElectraForSequenceClassification, ElectraForTokenClassification, ElectraModel, GPT2DoubleHeadsModel, GPT2ForQuestionAnswering, GPT2ForSequenceClassification, GPT2ForTokenClassification, GPT2LMHeadModel, GPT2Model, GPTJForCausalLM, GPTJForQuestionAnswering, GPTJForSequenceClassification, GPTJModel, GPTNeoForCausalLM, GPTNeoForQuestionAnswering, GPTNeoForSequenceClassification, GPTNeoForTokenClassification, GPTNeoModel, GitVisionModel, HieraBackbone, HieraForImageClassification, HieraForPreTraining, HieraModel, HubertForCTC, HubertForSequenceClassification, HubertModel, LayoutLMForMaskedLM, LayoutLMForQuestionAnswering, LayoutLMForSequenceClassification, LayoutLMForTokenClassification, LayoutLMModel, LlamaForCausalLM, LlamaForQuestionAnswering, LlamaForSequenceClassification, LlamaForTokenClassification, LlamaModel, LxmertForPreTraining, LxmertForQuestionAnswering, LxmertModel, M2M100ForConditionalGeneration, M2M100Model, MBartForCausalLM, MBartForConditionalGeneration, MBartForQuestionAnswering, MBartForSequenceClassification, MBartModel, MT5ForConditionalGeneration, MT5ForQuestionAnswering, MT5ForSequenceClassification, MT5ForTokenClassification, MT5Model, MarianForCausalLM, MarianMTModel, MarianModel, MegatronBertForCausalLM, MegatronBertForMaskedLM, MegatronBertForMultipleChoice, MegatronBertForNextSentencePrediction, MegatronBertForPreTraining, MegatronBertForQuestionAnswering, MegatronBertForSequenceClassification, MegatronBertForTokenClassification, MegatronBertModel, MistralForCausalLM, MistralForSequenceClassification, MistralForTokenClassification, MistralModel, MixtralForCausalLM, MixtralForSequenceClassification, MixtralForTokenClassification, MixtralModel, MobileBertForMaskedLM, MobileBertForMultipleChoice, MobileBertForNextSentencePrediction, MobileBertForPreTraining, MobileBertForQuestionAnswering, MobileBertForSequenceClassification, MobileBertForTokenClassification, MobileBertModel, NezhaForMaskedLM, NezhaForMultipleChoice, NezhaForNextSentencePrediction, NezhaForPreTraining, NezhaForQuestionAnswering, NezhaForSequenceClassification, NezhaForTokenClassification, NezhaModel, OPTForCausalLM, OPTForQuestionAnswering, OPTForSequenceClassification, OPTModel, PLBartForCausalLM, PLBartForConditionalGeneration, PLBartForSequenceClassification, PLBartModel, PeftModelForCausalLM, PeftModelForSeq2SeqLM, PegasusForCausalLM, PegasusForConditionalGeneration, PegasusModel, Qwen2ForCausalLM, Qwen2ForSequenceClassification, Qwen2ForTokenClassification, Qwen2Model, Qwen2MoeForCausalLM, Qwen2MoeForSequenceClassification, Qwen2MoeForTokenClassification, Qwen2MoeModel, ResNetBackbone, ResNetForImageClassification, ResNetModel, RobertaForCausalLM, RobertaForMaskedLM, RobertaForMultipleChoice, RobertaForQuestionAnswering, RobertaForSequenceClassification, RobertaForTokenClassification, RobertaModel, SegformerForImageClassification, SegformerForSemanticSegmentation, SegformerModel, Speech2Text2Decoder, Speech2Text2ForCausalLM, Speech2TextForConditionalGeneration, Speech2TextModel, SwinBackbone, SwinForImageClassification, SwinForMaskedImageModeling, SwinModel, T5ForConditionalGeneration, T5ForQuestionAnswering, T5ForSequenceClassification, T5ForTokenClassification, T5Model, TrOCRDecoder, TrOCRForCausalLM, ViTForImageClassification, ViTForMaskedImageModeling, ViTModel, Wav2Vec2ForCTC, Wav2Vec2ForMaskedLM, Wav2Vec2ForPreTraining, Wav2Vec2ForSequenceClassification, Wav2Vec2Model, XGLMForCausalLM, XGLMModel)', 'google/mobilenet_v2_1.0_224 batch=16 (NotImplementedError: Model MobileNetV2ForImageClassification is not supported yet, supported models: AlbertForMaskedLM, AlbertForMultipleChoice, AlbertForPreTraining, AlbertForQuestionAnswering, AlbertForSequenceClassification, AlbertForTokenClassification, AlbertModel, AltCLIPModel, AltCLIPTextModel, AltCLIPVisionModel, BartForCausalLM, BartForConditionalGeneration, BartForQuestionAnswering, BartForSequenceClassification, BartModel, BertForMaskedLM, BertForMultipleChoice, BertForNextSentencePrediction, BertForPreTraining, BertForQuestionAnswering, BertForSequenceClassification, BertForTokenClassification, BertLMHeadModel, BertModel, BlenderbotForCausalLM, BlenderbotForConditionalGeneration, BlenderbotModel, BlenderbotSmallForCausalLM, BlenderbotSmallForConditionalGeneration, BlenderbotSmallModel, BloomForCausalLM, BloomForQuestionAnswering, BloomForSequenceClassification, BloomForTokenClassification, BloomModel, CLIPForImageClassification, CLIPModel, CLIPTextModel, CLIPTextModelWithProjection, CLIPVisionModel, CLIPVisionModelWithProjection, CohereForCausalLM, CohereModel, ConvNextBackbone, ConvNextForImageClassification, ConvNextModel, DebertaForMaskedLM, DebertaForQuestionAnswering, DebertaForSequenceClassification, DebertaForTokenClassification, DebertaModel, DebertaV2ForMaskedLM, DebertaV2ForMultipleChoice, DebertaV2ForQuestionAnswering, DebertaV2ForSequenceClassification, DebertaV2ForTokenClassification, DebertaV2Model, Dinov2Backbone, Dinov2ForImageClassification, Dinov2Model, DistilBertForMaskedLM, DistilBertForMultipleChoice, DistilBertForQuestionAnswering, DistilBertForSequenceClassification, DistilBertForTokenClassification, DistilBertModel, DonutSwinModel, ElectraForCausalLM, ElectraForMaskedLM, ElectraForMultipleChoice, ElectraForPreTraining, ElectraForQuestionAnswering, ElectraForSequenceClassification, ElectraForTokenClassification, ElectraModel, GPT2DoubleHeadsModel, GPT2ForQuestionAnswering, GPT2ForSequenceClassification, GPT2ForTokenClassification, GPT2LMHeadModel, GPT2Model, GPTJForCausalLM, GPTJForQuestionAnswering, GPTJForSequenceClassification, GPTJModel, GPTNeoForCausalLM, GPTNeoForQuestionAnswering, GPTNeoForSequenceClassification, GPTNeoForTokenClassification, GPTNeoModel, GitVisionModel, HieraBackbone, HieraForImageClassification, HieraForPreTraining, HieraModel, HubertForCTC, HubertForSequenceClassification, HubertModel, LayoutLMForMaskedLM, LayoutLMForQuestionAnswering, LayoutLMForSequenceClassification, LayoutLMForTokenClassification, LayoutLMModel, LlamaForCausalLM, LlamaForQuestionAnswering, LlamaForSequenceClassification, LlamaForTokenClassification, LlamaModel, LxmertForPreTraining, LxmertForQuestionAnswering, LxmertModel, M2M100ForConditionalGeneration, M2M100Model, MBartForCausalLM, MBartForConditionalGeneration, MBartForQuestionAnswering, MBartForSequenceClassification, MBartModel, MT5ForConditionalGeneration, MT5ForQuestionAnswering, MT5ForSequenceClassification, MT5ForTokenClassification, MT5Model, MarianForCausalLM, MarianMTModel, MarianModel, MegatronBertForCausalLM, MegatronBertForMaskedLM, MegatronBertForMultipleChoice, MegatronBertForNextSentencePrediction, MegatronBertForPreTraining, MegatronBertForQuestionAnswering, MegatronBertForSequenceClassification, MegatronBertForTokenClassification, MegatronBertModel, MistralForCausalLM, MistralForSequenceClassification, MistralForTokenClassification, MistralModel, MixtralForCausalLM, MixtralForSequenceClassification, MixtralForTokenClassification, MixtralModel, MobileBertForMaskedLM, MobileBertForMultipleChoice, MobileBertForNextSentencePrediction, MobileBertForPreTraining, MobileBertForQuestionAnswering, MobileBertForSequenceClassification, MobileBertForTokenClassification, MobileBertModel, NezhaForMaskedLM, NezhaForMultipleChoice, NezhaForNextSentencePrediction, NezhaForPreTraining, NezhaForQuestionAnswering, NezhaForSequenceClassification, NezhaForTokenClassification, NezhaModel, OPTForCausalLM, OPTForQuestionAnswering, OPTForSequenceClassification, OPTModel, PLBartForCausalLM, PLBartForConditionalGeneration, PLBartForSequenceClassification, PLBartModel, PeftModelForCausalLM, PeftModelForSeq2SeqLM, PegasusForCausalLM, PegasusForConditionalGeneration, PegasusModel, Qwen2ForCausalLM, Qwen2ForSequenceClassification, Qwen2ForTokenClassification, Qwen2Model, Qwen2MoeForCausalLM, Qwen2MoeForSequenceClassification, Qwen2MoeForTokenClassification, Qwen2MoeModel, ResNetBackbone, ResNetForImageClassification, ResNetModel, RobertaForCausalLM, RobertaForMaskedLM, RobertaForMultipleChoice, RobertaForQuestionAnswering, RobertaForSequenceClassification, RobertaForTokenClassification, RobertaModel, SegformerForImageClassification, SegformerForSemanticSegmentation, SegformerModel, Speech2Text2Decoder, Speech2Text2ForCausalLM, Speech2TextForConditionalGeneration, Speech2TextModel, SwinBackbone, SwinForImageClassification, SwinForMaskedImageModeling, SwinModel, T5ForConditionalGeneration, T5ForQuestionAnswering, T5ForSequenceClassification, T5ForTokenClassification, T5Model, TrOCRDecoder, TrOCRForCausalLM, ViTForImageClassification, ViTForMaskedImageModeling, ViTModel, Wav2Vec2ForCTC, Wav2Vec2ForMaskedLM, Wav2Vec2ForPreTraining, Wav2Vec2ForSequenceClassification, Wav2Vec2Model, XGLMForCausalLM, XGLMModel)', 'google/mobilenet_v2_1.0_224 batch=32 (NotImplementedError: Model MobileNetV2ForImageClassification is not supported yet, supported models: AlbertForMaskedLM, AlbertForMultipleChoice, AlbertForPreTraining, AlbertForQuestionAnswering, AlbertForSequenceClassification, AlbertForTokenClassification, AlbertModel, AltCLIPModel, AltCLIPTextModel, AltCLIPVisionModel, BartForCausalLM, BartForConditionalGeneration, BartForQuestionAnswering, BartForSequenceClassification, BartModel, BertForMaskedLM, BertForMultipleChoice, BertForNextSentencePrediction, BertForPreTraining, BertForQuestionAnswering, BertForSequenceClassification, BertForTokenClassification, BertLMHeadModel, BertModel, BlenderbotForCausalLM, BlenderbotForConditionalGeneration, BlenderbotModel, BlenderbotSmallForCausalLM, BlenderbotSmallForConditionalGeneration, BlenderbotSmallModel, BloomForCausalLM, BloomForQuestionAnswering, BloomForSequenceClassification, BloomForTokenClassification, BloomModel, CLIPForImageClassification, CLIPModel, CLIPTextModel, CLIPTextModelWithProjection, CLIPVisionModel, CLIPVisionModelWithProjection, CohereForCausalLM, CohereModel, ConvNextBackbone, ConvNextForImageClassification, ConvNextModel, DebertaForMaskedLM, DebertaForQuestionAnswering, DebertaForSequenceClassification, DebertaForTokenClassification, DebertaModel, DebertaV2ForMaskedLM, DebertaV2ForMultipleChoice, DebertaV2ForQuestionAnswering, DebertaV2ForSequenceClassification, DebertaV2ForTokenClassification, DebertaV2Model, Dinov2Backbone, Dinov2ForImageClassification, Dinov2Model, DistilBertForMaskedLM, DistilBertForMultipleChoice, DistilBertForQuestionAnswering, DistilBertForSequenceClassification, DistilBertForTokenClassification, DistilBertModel, DonutSwinModel, ElectraForCausalLM, ElectraForMaskedLM, ElectraForMultipleChoice, ElectraForPreTraining, ElectraForQuestionAnswering, ElectraForSequenceClassification, ElectraForTokenClassification, ElectraModel, GPT2DoubleHeadsModel, GPT2ForQuestionAnswering, GPT2ForSequenceClassification, GPT2ForTokenClassification, GPT2LMHeadModel, GPT2Model, GPTJForCausalLM, GPTJForQuestionAnswering, GPTJForSequenceClassification, GPTJModel, GPTNeoForCausalLM, GPTNeoForQuestionAnswering, GPTNeoForSequenceClassification, GPTNeoForTokenClassification, GPTNeoModel, GitVisionModel, HieraBackbone, HieraForImageClassification, HieraForPreTraining, HieraModel, HubertForCTC, HubertForSequenceClassification, HubertModel, LayoutLMForMaskedLM, LayoutLMForQuestionAnswering, LayoutLMForSequenceClassification, LayoutLMForTokenClassification, LayoutLMModel, LlamaForCausalLM, LlamaForQuestionAnswering, LlamaForSequenceClassification, LlamaForTokenClassification, LlamaModel, LxmertForPreTraining, LxmertForQuestionAnswering, LxmertModel, M2M100ForConditionalGeneration, M2M100Model, MBartForCausalLM, MBartForConditionalGeneration, MBartForQuestionAnswering, MBartForSequenceClassification, MBartModel, MT5ForConditionalGeneration, MT5ForQuestionAnswering, MT5ForSequenceClassification, MT5ForTokenClassification, MT5Model, MarianForCausalLM, MarianMTModel, MarianModel, MegatronBertForCausalLM, MegatronBertForMaskedLM, MegatronBertForMultipleChoice, MegatronBertForNextSentencePrediction, MegatronBertForPreTraining, MegatronBertForQuestionAnswering, MegatronBertForSequenceClassification, MegatronBertForTokenClassification, MegatronBertModel, MistralForCausalLM, MistralForSequenceClassification, MistralForTokenClassification, MistralModel, MixtralForCausalLM, MixtralForSequenceClassification, MixtralForTokenClassification, MixtralModel, MobileBertForMaskedLM, MobileBertForMultipleChoice, MobileBertForNextSentencePrediction, MobileBertForPreTraining, MobileBertForQuestionAnswering, MobileBertForSequenceClassification, MobileBertForTokenClassification, MobileBertModel, NezhaForMaskedLM, NezhaForMultipleChoice, NezhaForNextSentencePrediction, NezhaForPreTraining, NezhaForQuestionAnswering, NezhaForSequenceClassification, NezhaForTokenClassification, NezhaModel, OPTForCausalLM, OPTForQuestionAnswering, OPTForSequenceClassification, OPTModel, PLBartForCausalLM, PLBartForConditionalGeneration, PLBartForSequenceClassification, PLBartModel, PeftModelForCausalLM, PeftModelForSeq2SeqLM, PegasusForCausalLM, PegasusForConditionalGeneration, PegasusModel, Qwen2ForCausalLM, Qwen2ForSequenceClassification, Qwen2ForTokenClassification, Qwen2Model, Qwen2MoeForCausalLM, Qwen2MoeForSequenceClassification, Qwen2MoeForTokenClassification, Qwen2MoeModel, ResNetBackbone, ResNetForImageClassification, ResNetModel, RobertaForCausalLM, RobertaForMaskedLM, RobertaForMultipleChoice, RobertaForQuestionAnswering, RobertaForSequenceClassification, RobertaForTokenClassification, RobertaModel, SegformerForImageClassification, SegformerForSemanticSegmentation, SegformerModel, Speech2Text2Decoder, Speech2Text2ForCausalLM, Speech2TextForConditionalGeneration, Speech2TextModel, SwinBackbone, SwinForImageClassification, SwinForMaskedImageModeling, SwinModel, T5ForConditionalGeneration, T5ForQuestionAnswering, T5ForSequenceClassification, T5ForTokenClassification, T5Model, TrOCRDecoder, TrOCRForCausalLM, ViTForImageClassification, ViTForMaskedImageModeling, ViTModel, Wav2Vec2ForCTC, Wav2Vec2ForMaskedLM, Wav2Vec2ForPreTraining, Wav2Vec2ForSequenceClassification, Wav2Vec2Model, XGLMForCausalLM, XGLMModel)', 'google/mobilenet_v2_1.0_224 batch=64 (NotImplementedError: Model MobileNetV2ForImageClassification is not supported yet, supported models: AlbertForMaskedLM, AlbertForMultipleChoice, AlbertForPreTraining, AlbertForQuestionAnswering, AlbertForSequenceClassification, AlbertForTokenClassification, AlbertModel, AltCLIPModel, AltCLIPTextModel, AltCLIPVisionModel, BartForCausalLM, BartForConditionalGeneration, BartForQuestionAnswering, BartForSequenceClassification, BartModel, BertForMaskedLM, BertForMultipleChoice, BertForNextSentencePrediction, BertForPreTraining, BertForQuestionAnswering, BertForSequenceClassification, BertForTokenClassification, BertLMHeadModel, BertModel, BlenderbotForCausalLM, BlenderbotForConditionalGeneration, BlenderbotModel, BlenderbotSmallForCausalLM, BlenderbotSmallForConditionalGeneration, BlenderbotSmallModel, BloomForCausalLM, BloomForQuestionAnswering, BloomForSequenceClassification, BloomForTokenClassification, BloomModel, CLIPForImageClassification, CLIPModel, CLIPTextModel, CLIPTextModelWithProjection, CLIPVisionModel, CLIPVisionModelWithProjection, CohereForCausalLM, CohereModel, ConvNextBackbone, ConvNextForImageClassification, ConvNextModel, DebertaForMaskedLM, DebertaForQuestionAnswering, DebertaForSequenceClassification, DebertaForTokenClassification, DebertaModel, DebertaV2ForMaskedLM, DebertaV2ForMultipleChoice, DebertaV2ForQuestionAnswering, DebertaV2ForSequenceClassification, DebertaV2ForTokenClassification, DebertaV2Model, Dinov2Backbone, Dinov2ForImageClassification, Dinov2Model, DistilBertForMaskedLM, DistilBertForMultipleChoice, DistilBertForQuestionAnswering, DistilBertForSequenceClassification, DistilBertForTokenClassification, DistilBertModel, DonutSwinModel, ElectraForCausalLM, ElectraForMaskedLM, ElectraForMultipleChoice, ElectraForPreTraining, ElectraForQuestionAnswering, ElectraForSequenceClassification, ElectraForTokenClassification, ElectraModel, GPT2DoubleHeadsModel, GPT2ForQuestionAnswering, GPT2ForSequenceClassification, GPT2ForTokenClassification, GPT2LMHeadModel, GPT2Model, GPTJForCausalLM, GPTJForQuestionAnswering, GPTJForSequenceClassification, GPTJModel, GPTNeoForCausalLM, GPTNeoForQuestionAnswering, GPTNeoForSequenceClassification, GPTNeoForTokenClassification, GPTNeoModel, GitVisionModel, HieraBackbone, HieraForImageClassification, HieraForPreTraining, HieraModel, HubertForCTC, HubertForSequenceClassification, HubertModel, LayoutLMForMaskedLM, LayoutLMForQuestionAnswering, LayoutLMForSequenceClassification, LayoutLMForTokenClassification, LayoutLMModel, LlamaForCausalLM, LlamaForQuestionAnswering, LlamaForSequenceClassification, LlamaForTokenClassification, LlamaModel, LxmertForPreTraining, LxmertForQuestionAnswering, LxmertModel, M2M100ForConditionalGeneration, M2M100Model, MBartForCausalLM, MBartForConditionalGeneration, MBartForQuestionAnswering, MBartForSequenceClassification, MBartModel, MT5ForConditionalGeneration, MT5ForQuestionAnswering, MT5ForSequenceClassification, MT5ForTokenClassification, MT5Model, MarianForCausalLM, MarianMTModel, MarianModel, MegatronBertForCausalLM, MegatronBertForMaskedLM, MegatronBertForMultipleChoice, MegatronBertForNextSentencePrediction, MegatronBertForPreTraining, MegatronBertForQuestionAnswering, MegatronBertForSequenceClassification, MegatronBertForTokenClassification, MegatronBertModel, MistralForCausalLM, MistralForSequenceClassification, MistralForTokenClassification, MistralModel, MixtralForCausalLM, MixtralForSequenceClassification, MixtralForTokenClassification, MixtralModel, MobileBertForMaskedLM, MobileBertForMultipleChoice, MobileBertForNextSentencePrediction, MobileBertForPreTraining, MobileBertForQuestionAnswering, MobileBertForSequenceClassification, MobileBertForTokenClassification, MobileBertModel, NezhaForMaskedLM, NezhaForMultipleChoice, NezhaForNextSentencePrediction, NezhaForPreTraining, NezhaForQuestionAnswering, NezhaForSequenceClassification, NezhaForTokenClassification, NezhaModel, OPTForCausalLM, OPTForQuestionAnswering, OPTForSequenceClassification, OPTModel, PLBartForCausalLM, PLBartForConditionalGeneration, PLBartForSequenceClassification, PLBartModel, PeftModelForCausalLM, PeftModelForSeq2SeqLM, PegasusForCausalLM, PegasusForConditionalGeneration, PegasusModel, Qwen2ForCausalLM, Qwen2ForSequenceClassification, Qwen2ForTokenClassification, Qwen2Model, Qwen2MoeForCausalLM, Qwen2MoeForSequenceClassification, Qwen2MoeForTokenClassification, Qwen2MoeModel, ResNetBackbone, ResNetForImageClassification, ResNetModel, RobertaForCausalLM, RobertaForMaskedLM, RobertaForMultipleChoice, RobertaForQuestionAnswering, RobertaForSequenceClassification, RobertaForTokenClassification, RobertaModel, SegformerForImageClassification, SegformerForSemanticSegmentation, SegformerModel, Speech2Text2Decoder, Speech2Text2ForCausalLM, Speech2TextForConditionalGeneration, Speech2TextModel, SwinBackbone, SwinForImageClassification, SwinForMaskedImageModeling, SwinModel, T5ForConditionalGeneration, T5ForQuestionAnswering, T5ForSequenceClassification, T5ForTokenClassification, T5Model, TrOCRDecoder, TrOCRForCausalLM, ViTForImageClassification, ViTForMaskedImageModeling, ViTModel, Wav2Vec2ForCTC, Wav2Vec2ForMaskedLM, Wav2Vec2ForPreTraining, Wav2Vec2ForSequenceClassification, Wav2Vec2Model, XGLMForCausalLM, XGLMModel)', 'google/mobilenet_v2_1.0_224 batch=128 (NotImplementedError: Model MobileNetV2ForImageClassification is not supported yet, supported models: AlbertForMaskedLM, AlbertForMultipleChoice, AlbertForPreTraining, AlbertForQuestionAnswering, AlbertForSequenceClassification, AlbertForTokenClassification, AlbertModel, AltCLIPModel, AltCLIPTextModel, AltCLIPVisionModel, BartForCausalLM, BartForConditionalGeneration, BartForQuestionAnswering, BartForSequenceClassification, BartModel, BertForMaskedLM, BertForMultipleChoice, BertForNextSentencePrediction, BertForPreTraining, BertForQuestionAnswering, BertForSequenceClassification, BertForTokenClassification, BertLMHeadModel, BertModel, BlenderbotForCausalLM, BlenderbotForConditionalGeneration, BlenderbotModel, BlenderbotSmallForCausalLM, BlenderbotSmallForConditionalGeneration, BlenderbotSmallModel, BloomForCausalLM, BloomForQuestionAnswering, BloomForSequenceClassification, BloomForTokenClassification, BloomModel, CLIPForImageClassification, CLIPModel, CLIPTextModel, CLIPTextModelWithProjection, CLIPVisionModel, CLIPVisionModelWithProjection, CohereForCausalLM, CohereModel, ConvNextBackbone, ConvNextForImageClassification, ConvNextModel, DebertaForMaskedLM, DebertaForQuestionAnswering, DebertaForSequenceClassification, DebertaForTokenClassification, DebertaModel, DebertaV2ForMaskedLM, DebertaV2ForMultipleChoice, DebertaV2ForQuestionAnswering, DebertaV2ForSequenceClassification, DebertaV2ForTokenClassification, DebertaV2Model, Dinov2Backbone, Dinov2ForImageClassification, Dinov2Model, DistilBertForMaskedLM, DistilBertForMultipleChoice, DistilBertForQuestionAnswering, DistilBertForSequenceClassification, DistilBertForTokenClassification, DistilBertModel, DonutSwinModel, ElectraForCausalLM, ElectraForMaskedLM, ElectraForMultipleChoice, ElectraForPreTraining, ElectraForQuestionAnswering, ElectraForSequenceClassification, ElectraForTokenClassification, ElectraModel, GPT2DoubleHeadsModel, GPT2ForQuestionAnswering, GPT2ForSequenceClassification, GPT2ForTokenClassification, GPT2LMHeadModel, GPT2Model, GPTJForCausalLM, GPTJForQuestionAnswering, GPTJForSequenceClassification, GPTJModel, GPTNeoForCausalLM, GPTNeoForQuestionAnswering, GPTNeoForSequenceClassification, GPTNeoForTokenClassification, GPTNeoModel, GitVisionModel, HieraBackbone, HieraForImageClassification, HieraForPreTraining, HieraModel, HubertForCTC, HubertForSequenceClassification, HubertModel, LayoutLMForMaskedLM, LayoutLMForQuestionAnswering, LayoutLMForSequenceClassification, LayoutLMForTokenClassification, LayoutLMModel, LlamaForCausalLM, LlamaForQuestionAnswering, LlamaForSequenceClassification, LlamaForTokenClassification, LlamaModel, LxmertForPreTraining, LxmertForQuestionAnswering, LxmertModel, M2M100ForConditionalGeneration, M2M100Model, MBartForCausalLM, MBartForConditionalGeneration, MBartForQuestionAnswering, MBartForSequenceClassification, MBartModel, MT5ForConditionalGeneration, MT5ForQuestionAnswering, MT5ForSequenceClassification, MT5ForTokenClassification, MT5Model, MarianForCausalLM, MarianMTModel, MarianModel, MegatronBertForCausalLM, MegatronBertForMaskedLM, MegatronBertForMultipleChoice, MegatronBertForNextSentencePrediction, MegatronBertForPreTraining, MegatronBertForQuestionAnswering, MegatronBertForSequenceClassification, MegatronBertForTokenClassification, MegatronBertModel, MistralForCausalLM, MistralForSequenceClassification, MistralForTokenClassification, MistralModel, MixtralForCausalLM, MixtralForSequenceClassification, MixtralForTokenClassification, MixtralModel, MobileBertForMaskedLM, MobileBertForMultipleChoice, MobileBertForNextSentencePrediction, MobileBertForPreTraining, MobileBertForQuestionAnswering, MobileBertForSequenceClassification, MobileBertForTokenClassification, MobileBertModel, NezhaForMaskedLM, NezhaForMultipleChoice, NezhaForNextSentencePrediction, NezhaForPreTraining, NezhaForQuestionAnswering, NezhaForSequenceClassification, NezhaForTokenClassification, NezhaModel, OPTForCausalLM, OPTForQuestionAnswering, OPTForSequenceClassification, OPTModel, PLBartForCausalLM, PLBartForConditionalGeneration, PLBartForSequenceClassification, PLBartModel, PeftModelForCausalLM, PeftModelForSeq2SeqLM, PegasusForCausalLM, PegasusForConditionalGeneration, PegasusModel, Qwen2ForCausalLM, Qwen2ForSequenceClassification, Qwen2ForTokenClassification, Qwen2Model, Qwen2MoeForCausalLM, Qwen2MoeForSequenceClassification, Qwen2MoeForTokenClassification, Qwen2MoeModel, ResNetBackbone, ResNetForImageClassification, ResNetModel, RobertaForCausalLM, RobertaForMaskedLM, RobertaForMultipleChoice, RobertaForQuestionAnswering, RobertaForSequenceClassification, RobertaForTokenClassification, RobertaModel, SegformerForImageClassification, SegformerForSemanticSegmentation, SegformerModel, Speech2Text2Decoder, Speech2Text2ForCausalLM, Speech2TextForConditionalGeneration, Speech2TextModel, SwinBackbone, SwinForImageClassification, SwinForMaskedImageModeling, SwinModel, T5ForConditionalGeneration, T5ForQuestionAnswering, T5ForSequenceClassification, T5ForTokenClassification, T5Model, TrOCRDecoder, TrOCRForCausalLM, ViTForImageClassification, ViTForMaskedImageModeling, ViTModel, Wav2Vec2ForCTC, Wav2Vec2ForMaskedLM, Wav2Vec2ForPreTraining, Wav2Vec2ForSequenceClassification, Wav2Vec2Model, XGLMForCausalLM, XGLMModel)', 'google/mobilenet_v2_1.0_224 batch=1 (NotImplementedError: Model MobileNetV2ForImageClassification is not supported yet, supported models: AlbertForMaskedLM, AlbertForMultipleChoice, AlbertForPreTraining, AlbertForQuestionAnswering, AlbertForSequenceClassification, AlbertForTokenClassification, AlbertModel, AltCLIPModel, AltCLIPTextModel, AltCLIPVisionModel, BartForCausalLM, BartForConditionalGeneration, BartForQuestionAnswering, BartForSequenceClassification, BartModel, BertForMaskedLM, BertForMultipleChoice, BertForNextSentencePrediction, BertForPreTraining, BertForQuestionAnswering, BertForSequenceClassification, BertForTokenClassification, BertLMHeadModel, BertModel, BlenderbotForCausalLM, BlenderbotForConditionalGeneration, BlenderbotModel, BlenderbotSmallForCausalLM, BlenderbotSmallForConditionalGeneration, BlenderbotSmallModel, BloomForCausalLM, BloomForQuestionAnswering, BloomForSequenceClassification, BloomForTokenClassification, BloomModel, CLIPForImageClassification, CLIPModel, CLIPTextModel, CLIPTextModelWithProjection, CLIPVisionModel, CLIPVisionModelWithProjection, CohereForCausalLM, CohereModel, ConvNextBackbone, ConvNextForImageClassification, ConvNextModel, DebertaForMaskedLM, DebertaForQuestionAnswering, DebertaForSequenceClassification, DebertaForTokenClassification, DebertaModel, DebertaV2ForMaskedLM, DebertaV2ForMultipleChoice, DebertaV2ForQuestionAnswering, DebertaV2ForSequenceClassification, DebertaV2ForTokenClassification, DebertaV2Model, Dinov2Backbone, Dinov2ForImageClassification, Dinov2Model, DistilBertForMaskedLM, DistilBertForMultipleChoice, DistilBertForQuestionAnswering, DistilBertForSequenceClassification, DistilBertForTokenClassification, DistilBertModel, DonutSwinModel, ElectraForCausalLM, ElectraForMaskedLM, ElectraForMultipleChoice, ElectraForPreTraining, ElectraForQuestionAnswering, ElectraForSequenceClassification, ElectraForTokenClassification, ElectraModel, GPT2DoubleHeadsModel, GPT2ForQuestionAnswering, GPT2ForSequenceClassification, GPT2ForTokenClassification, GPT2LMHeadModel, GPT2Model, GPTJForCausalLM, GPTJForQuestionAnswering, GPTJForSequenceClassification, GPTJModel, GPTNeoForCausalLM, GPTNeoForQuestionAnswering, GPTNeoForSequenceClassification, GPTNeoForTokenClassification, GPTNeoModel, GitVisionModel, HieraBackbone, HieraForImageClassification, HieraForPreTraining, HieraModel, HubertForCTC, HubertForSequenceClassification, HubertModel, LayoutLMForMaskedLM, LayoutLMForQuestionAnswering, LayoutLMForSequenceClassification, LayoutLMForTokenClassification, LayoutLMModel, LlamaForCausalLM, LlamaForQuestionAnswering, LlamaForSequenceClassification, LlamaForTokenClassification, LlamaModel, LxmertForPreTraining, LxmertForQuestionAnswering, LxmertModel, M2M100ForConditionalGeneration, M2M100Model, MBartForCausalLM, MBartForConditionalGeneration, MBartForQuestionAnswering, MBartForSequenceClassification, MBartModel, MT5ForConditionalGeneration, MT5ForQuestionAnswering, MT5ForSequenceClassification, MT5ForTokenClassification, MT5Model, MarianForCausalLM, MarianMTModel, MarianModel, MegatronBertForCausalLM, MegatronBertForMaskedLM, MegatronBertForMultipleChoice, MegatronBertForNextSentencePrediction, MegatronBertForPreTraining, MegatronBertForQuestionAnswering, MegatronBertForSequenceClassification, MegatronBertForTokenClassification, MegatronBertModel, MistralForCausalLM, MistralForSequenceClassification, MistralForTokenClassification, MistralModel, MixtralForCausalLM, MixtralForSequenceClassification, MixtralForTokenClassification, MixtralModel, MobileBertForMaskedLM, MobileBertForMultipleChoice, MobileBertForNextSentencePrediction, MobileBertForPreTraining, MobileBertForQuestionAnswering, MobileBertForSequenceClassification, MobileBertForTokenClassification, MobileBertModel, NezhaForMaskedLM, NezhaForMultipleChoice, NezhaForNextSentencePrediction, NezhaForPreTraining, NezhaForQuestionAnswering, NezhaForSequenceClassification, NezhaForTokenClassification, NezhaModel, OPTForCausalLM, OPTForQuestionAnswering, OPTForSequenceClassification, OPTModel, PLBartForCausalLM, PLBartForConditionalGeneration, PLBartForSequenceClassification, PLBartModel, PeftModelForCausalLM, PeftModelForSeq2SeqLM, PegasusForCausalLM, PegasusForConditionalGeneration, PegasusModel, Qwen2ForCausalLM, Qwen2ForSequenceClassification, Qwen2ForTokenClassification, Qwen2Model, Qwen2MoeForCausalLM, Qwen2MoeForSequenceClassification, Qwen2MoeForTokenClassification, Qwen2MoeModel, ResNetBackbone, ResNetForImageClassification, ResNetModel, RobertaForCausalLM, RobertaForMaskedLM, RobertaForMultipleChoice, RobertaForQuestionAnswering, RobertaForSequenceClassification, RobertaForTokenClassification, RobertaModel, SegformerForImageClassification, SegformerForSemanticSegmentation, SegformerModel, Speech2Text2Decoder, Speech2Text2ForCausalLM, Speech2TextForConditionalGeneration, Speech2TextModel, SwinBackbone, SwinForImageClassification, SwinForMaskedImageModeling, SwinModel, T5ForConditionalGeneration, T5ForQuestionAnswering, T5ForSequenceClassification, T5ForTokenClassification, T5Model, TrOCRDecoder, TrOCRForCausalLM, ViTForImageClassification, ViTForMaskedImageModeling, ViTModel, Wav2Vec2ForCTC, Wav2Vec2ForMaskedLM, Wav2Vec2ForPreTraining, Wav2Vec2ForSequenceClassification, Wav2Vec2Model, XGLMForCausalLM, XGLMModel)', 'google/mobilenet_v2_1.0_224 batch=8 (NotImplementedError: Model MobileNetV2ForImageClassification is not supported yet, supported models: AlbertForMaskedLM, AlbertForMultipleChoice, AlbertForPreTraining, AlbertForQuestionAnswering, AlbertForSequenceClassification, AlbertForTokenClassification, AlbertModel, AltCLIPModel, AltCLIPTextModel, AltCLIPVisionModel, BartForCausalLM, BartForConditionalGeneration, BartForQuestionAnswering, BartForSequenceClassification, BartModel, BertForMaskedLM, BertForMultipleChoice, BertForNextSentencePrediction, BertForPreTraining, BertForQuestionAnswering, BertForSequenceClassification, BertForTokenClassification, BertLMHeadModel, BertModel, BlenderbotForCausalLM, BlenderbotForConditionalGeneration, BlenderbotModel, BlenderbotSmallForCausalLM, BlenderbotSmallForConditionalGeneration, BlenderbotSmallModel, BloomForCausalLM, BloomForQuestionAnswering, BloomForSequenceClassification, BloomForTokenClassification, BloomModel, CLIPForImageClassification, CLIPModel, CLIPTextModel, CLIPTextModelWithProjection, CLIPVisionModel, CLIPVisionModelWithProjection, CohereForCausalLM, CohereModel, ConvNextBackbone, ConvNextForImageClassification, ConvNextModel, DebertaForMaskedLM, DebertaForQuestionAnswering, DebertaForSequenceClassification, DebertaForTokenClassification, DebertaModel, DebertaV2ForMaskedLM, DebertaV2ForMultipleChoice, DebertaV2ForQuestionAnswering, DebertaV2ForSequenceClassification, DebertaV2ForTokenClassification, DebertaV2Model, Dinov2Backbone, Dinov2ForImageClassification, Dinov2Model, DistilBertForMaskedLM, DistilBertForMultipleChoice, DistilBertForQuestionAnswering, DistilBertForSequenceClassification, DistilBertForTokenClassification, DistilBertModel, DonutSwinModel, ElectraForCausalLM, ElectraForMaskedLM, ElectraForMultipleChoice, ElectraForPreTraining, ElectraForQuestionAnswering, ElectraForSequenceClassification, ElectraForTokenClassification, ElectraModel, GPT2DoubleHeadsModel, GPT2ForQuestionAnswering, GPT2ForSequenceClassification, GPT2ForTokenClassification, GPT2LMHeadModel, GPT2Model, GPTJForCausalLM, GPTJForQuestionAnswering, GPTJForSequenceClassification, GPTJModel, GPTNeoForCausalLM, GPTNeoForQuestionAnswering, GPTNeoForSequenceClassification, GPTNeoForTokenClassification, GPTNeoModel, GitVisionModel, HieraBackbone, HieraForImageClassification, HieraForPreTraining, HieraModel, HubertForCTC, HubertForSequenceClassification, HubertModel, LayoutLMForMaskedLM, LayoutLMForQuestionAnswering, LayoutLMForSequenceClassification, LayoutLMForTokenClassification, LayoutLMModel, LlamaForCausalLM, LlamaForQuestionAnswering, LlamaForSequenceClassification, LlamaForTokenClassification, LlamaModel, LxmertForPreTraining, LxmertForQuestionAnswering, LxmertModel, M2M100ForConditionalGeneration, M2M100Model, MBartForCausalLM, MBartForConditionalGeneration, MBartForQuestionAnswering, MBartForSequenceClassification, MBartModel, MT5ForConditionalGeneration, MT5ForQuestionAnswering, MT5ForSequenceClassification, MT5ForTokenClassification, MT5Model, MarianForCausalLM, MarianMTModel, MarianModel, MegatronBertForCausalLM, MegatronBertForMaskedLM, MegatronBertForMultipleChoice, MegatronBertForNextSentencePrediction, MegatronBertForPreTraining, MegatronBertForQuestionAnswering, MegatronBertForSequenceClassification, MegatronBertForTokenClassification, MegatronBertModel, MistralForCausalLM, MistralForSequenceClassification, MistralForTokenClassification, MistralModel, MixtralForCausalLM, MixtralForSequenceClassification, MixtralForTokenClassification, MixtralModel, MobileBertForMaskedLM, MobileBertForMultipleChoice, MobileBertForNextSentencePrediction, MobileBertForPreTraining, MobileBertForQuestionAnswering, MobileBertForSequenceClassification, MobileBertForTokenClassification, MobileBertModel, NezhaForMaskedLM, NezhaForMultipleChoice, NezhaForNextSentencePrediction, NezhaForPreTraining, NezhaForQuestionAnswering, NezhaForSequenceClassification, NezhaForTokenClassification, NezhaModel, OPTForCausalLM, OPTForQuestionAnswering, OPTForSequenceClassification, OPTModel, PLBartForCausalLM, PLBartForConditionalGeneration, PLBartForSequenceClassification, PLBartModel, PeftModelForCausalLM, PeftModelForSeq2SeqLM, PegasusForCausalLM, PegasusForConditionalGeneration, PegasusModel, Qwen2ForCausalLM, Qwen2ForSequenceClassification, Qwen2ForTokenClassification, Qwen2Model, Qwen2MoeForCausalLM, Qwen2MoeForSequenceClassification, Qwen2MoeForTokenClassification, Qwen2MoeModel, ResNetBackbone, ResNetForImageClassification, ResNetModel, RobertaForCausalLM, RobertaForMaskedLM, RobertaForMultipleChoice, RobertaForQuestionAnswering, RobertaForSequenceClassification, RobertaForTokenClassification, RobertaModel, SegformerForImageClassification, SegformerForSemanticSegmentation, SegformerModel, Speech2Text2Decoder, Speech2Text2ForCausalLM, Speech2TextForConditionalGeneration, Speech2TextModel, SwinBackbone, SwinForImageClassification, SwinForMaskedImageModeling, SwinModel, T5ForConditionalGeneration, T5ForQuestionAnswering, T5ForSequenceClassification, T5ForTokenClassification, T5Model, TrOCRDecoder, TrOCRForCausalLM, ViTForImageClassification, ViTForMaskedImageModeling, ViTModel, Wav2Vec2ForCTC, Wav2Vec2ForMaskedLM, Wav2Vec2ForPreTraining, Wav2Vec2ForSequenceClassification, Wav2Vec2Model, XGLMForCausalLM, XGLMModel)', 'google/mobilenet_v2_1.0_224 batch=16 (NotImplementedError: Model MobileNetV2ForImageClassification is not supported yet, supported models: AlbertForMaskedLM, AlbertForMultipleChoice, AlbertForPreTraining, AlbertForQuestionAnswering, AlbertForSequenceClassification, AlbertForTokenClassification, AlbertModel, AltCLIPModel, AltCLIPTextModel, AltCLIPVisionModel, BartForCausalLM, BartForConditionalGeneration, BartForQuestionAnswering, BartForSequenceClassification, BartModel, BertForMaskedLM, BertForMultipleChoice, BertForNextSentencePrediction, BertForPreTraining, BertForQuestionAnswering, BertForSequenceClassification, BertForTokenClassification, BertLMHeadModel, BertModel, BlenderbotForCausalLM, BlenderbotForConditionalGeneration, BlenderbotModel, BlenderbotSmallForCausalLM, BlenderbotSmallForConditionalGeneration, BlenderbotSmallModel, BloomForCausalLM, BloomForQuestionAnswering, BloomForSequenceClassification, BloomForTokenClassification, BloomModel, CLIPForImageClassification, CLIPModel, CLIPTextModel, CLIPTextModelWithProjection, CLIPVisionModel, CLIPVisionModelWithProjection, CohereForCausalLM, CohereModel, ConvNextBackbone, ConvNextForImageClassification, ConvNextModel, DebertaForMaskedLM, DebertaForQuestionAnswering, DebertaForSequenceClassification, DebertaForTokenClassification, DebertaModel, DebertaV2ForMaskedLM, DebertaV2ForMultipleChoice, DebertaV2ForQuestionAnswering, DebertaV2ForSequenceClassification, DebertaV2ForTokenClassification, DebertaV2Model, Dinov2Backbone, Dinov2ForImageClassification, Dinov2Model, DistilBertForMaskedLM, DistilBertForMultipleChoice, DistilBertForQuestionAnswering, DistilBertForSequenceClassification, DistilBertForTokenClassification, DistilBertModel, DonutSwinModel, ElectraForCausalLM, ElectraForMaskedLM, ElectraForMultipleChoice, ElectraForPreTraining, ElectraForQuestionAnswering, ElectraForSequenceClassification, ElectraForTokenClassification, ElectraModel, GPT2DoubleHeadsModel, GPT2ForQuestionAnswering, GPT2ForSequenceClassification, GPT2ForTokenClassification, GPT2LMHeadModel, GPT2Model, GPTJForCausalLM, GPTJForQuestionAnswering, GPTJForSequenceClassification, GPTJModel, GPTNeoForCausalLM, GPTNeoForQuestionAnswering, GPTNeoForSequenceClassification, GPTNeoForTokenClassification, GPTNeoModel, GitVisionModel, HieraBackbone, HieraForImageClassification, HieraForPreTraining, HieraModel, HubertForCTC, HubertForSequenceClassification, HubertModel, LayoutLMForMaskedLM, LayoutLMForQuestionAnswering, LayoutLMForSequenceClassification, LayoutLMForTokenClassification, LayoutLMModel, LlamaForCausalLM, LlamaForQuestionAnswering, LlamaForSequenceClassification, LlamaForTokenClassification, LlamaModel, LxmertForPreTraining, LxmertForQuestionAnswering, LxmertModel, M2M100ForConditionalGeneration, M2M100Model, MBartForCausalLM, MBartForConditionalGeneration, MBartForQuestionAnswering, MBartForSequenceClassification, MBartModel, MT5ForConditionalGeneration, MT5ForQuestionAnswering, MT5ForSequenceClassification, MT5ForTokenClassification, MT5Model, MarianForCausalLM, MarianMTModel, MarianModel, MegatronBertForCausalLM, MegatronBertForMaskedLM, MegatronBertForMultipleChoice, MegatronBertForNextSentencePrediction, MegatronBertForPreTraining, MegatronBertForQuestionAnswering, MegatronBertForSequenceClassification, MegatronBertForTokenClassification, MegatronBertModel, MistralForCausalLM, MistralForSequenceClassification, MistralForTokenClassification, MistralModel, MixtralForCausalLM, MixtralForSequenceClassification, MixtralForTokenClassification, MixtralModel, MobileBertForMaskedLM, MobileBertForMultipleChoice, MobileBertForNextSentencePrediction, MobileBertForPreTraining, MobileBertForQuestionAnswering, MobileBertForSequenceClassification, MobileBertForTokenClassification, MobileBertModel, NezhaForMaskedLM, NezhaForMultipleChoice, NezhaForNextSentencePrediction, NezhaForPreTraining, NezhaForQuestionAnswering, NezhaForSequenceClassification, NezhaForTokenClassification, NezhaModel, OPTForCausalLM, OPTForQuestionAnswering, OPTForSequenceClassification, OPTModel, PLBartForCausalLM, PLBartForConditionalGeneration, PLBartForSequenceClassification, PLBartModel, PeftModelForCausalLM, PeftModelForSeq2SeqLM, PegasusForCausalLM, PegasusForConditionalGeneration, PegasusModel, Qwen2ForCausalLM, Qwen2ForSequenceClassification, Qwen2ForTokenClassification, Qwen2Model, Qwen2MoeForCausalLM, Qwen2MoeForSequenceClassification, Qwen2MoeForTokenClassification, Qwen2MoeModel, ResNetBackbone, ResNetForImageClassification, ResNetModel, RobertaForCausalLM, RobertaForMaskedLM, RobertaForMultipleChoice, RobertaForQuestionAnswering, RobertaForSequenceClassification, RobertaForTokenClassification, RobertaModel, SegformerForImageClassification, SegformerForSemanticSegmentation, SegformerModel, Speech2Text2Decoder, Speech2Text2ForCausalLM, Speech2TextForConditionalGeneration, Speech2TextModel, SwinBackbone, SwinForImageClassification, SwinForMaskedImageModeling, SwinModel, T5ForConditionalGeneration, T5ForQuestionAnswering, T5ForSequenceClassification, T5ForTokenClassification, T5Model, TrOCRDecoder, TrOCRForCausalLM, ViTForImageClassification, ViTForMaskedImageModeling, ViTModel, Wav2Vec2ForCTC, Wav2Vec2ForMaskedLM, Wav2Vec2ForPreTraining, Wav2Vec2ForSequenceClassification, Wav2Vec2Model, XGLMForCausalLM, XGLMModel)', 'google/mobilenet_v2_1.0_224 batch=32 (NotImplementedError: Model MobileNetV2ForImageClassification is not supported yet, supported models: AlbertForMaskedLM, AlbertForMultipleChoice, AlbertForPreTraining, AlbertForQuestionAnswering, AlbertForSequenceClassification, AlbertForTokenClassification, AlbertModel, AltCLIPModel, AltCLIPTextModel, AltCLIPVisionModel, BartForCausalLM, BartForConditionalGeneration, BartForQuestionAnswering, BartForSequenceClassification, BartModel, BertForMaskedLM, BertForMultipleChoice, BertForNextSentencePrediction, BertForPreTraining, BertForQuestionAnswering, BertForSequenceClassification, BertForTokenClassification, BertLMHeadModel, BertModel, BlenderbotForCausalLM, BlenderbotForConditionalGeneration, BlenderbotModel, BlenderbotSmallForCausalLM, BlenderbotSmallForConditionalGeneration, BlenderbotSmallModel, BloomForCausalLM, BloomForQuestionAnswering, BloomForSequenceClassification, BloomForTokenClassification, BloomModel, CLIPForImageClassification, CLIPModel, CLIPTextModel, CLIPTextModelWithProjection, CLIPVisionModel, CLIPVisionModelWithProjection, CohereForCausalLM, CohereModel, ConvNextBackbone, ConvNextForImageClassification, ConvNextModel, DebertaForMaskedLM, DebertaForQuestionAnswering, DebertaForSequenceClassification, DebertaForTokenClassification, DebertaModel, DebertaV2ForMaskedLM, DebertaV2ForMultipleChoice, DebertaV2ForQuestionAnswering, DebertaV2ForSequenceClassification, DebertaV2ForTokenClassification, DebertaV2Model, Dinov2Backbone, Dinov2ForImageClassification, Dinov2Model, DistilBertForMaskedLM, DistilBertForMultipleChoice, DistilBertForQuestionAnswering, DistilBertForSequenceClassification, DistilBertForTokenClassification, DistilBertModel, DonutSwinModel, ElectraForCausalLM, ElectraForMaskedLM, ElectraForMultipleChoice, ElectraForPreTraining, ElectraForQuestionAnswering, ElectraForSequenceClassification, ElectraForTokenClassification, ElectraModel, GPT2DoubleHeadsModel, GPT2ForQuestionAnswering, GPT2ForSequenceClassification, GPT2ForTokenClassification, GPT2LMHeadModel, GPT2Model, GPTJForCausalLM, GPTJForQuestionAnswering, GPTJForSequenceClassification, GPTJModel, GPTNeoForCausalLM, GPTNeoForQuestionAnswering, GPTNeoForSequenceClassification, GPTNeoForTokenClassification, GPTNeoModel, GitVisionModel, HieraBackbone, HieraForImageClassification, HieraForPreTraining, HieraModel, HubertForCTC, HubertForSequenceClassification, HubertModel, LayoutLMForMaskedLM, LayoutLMForQuestionAnswering, LayoutLMForSequenceClassification, LayoutLMForTokenClassification, LayoutLMModel, LlamaForCausalLM, LlamaForQuestionAnswering, LlamaForSequenceClassification, LlamaForTokenClassification, LlamaModel, LxmertForPreTraining, LxmertForQuestionAnswering, LxmertModel, M2M100ForConditionalGeneration, M2M100Model, MBartForCausalLM, MBartForConditionalGeneration, MBartForQuestionAnswering, MBartForSequenceClassification, MBartModel, MT5ForConditionalGeneration, MT5ForQuestionAnswering, MT5ForSequenceClassification, MT5ForTokenClassification, MT5Model, MarianForCausalLM, MarianMTModel, MarianModel, MegatronBertForCausalLM, MegatronBertForMaskedLM, MegatronBertForMultipleChoice, MegatronBertForNextSentencePrediction, MegatronBertForPreTraining, MegatronBertForQuestionAnswering, MegatronBertForSequenceClassification, MegatronBertForTokenClassification, MegatronBertModel, MistralForCausalLM, MistralForSequenceClassification, MistralForTokenClassification, MistralModel, MixtralForCausalLM, MixtralForSequenceClassification, MixtralForTokenClassification, MixtralModel, MobileBertForMaskedLM, MobileBertForMultipleChoice, MobileBertForNextSentencePrediction, MobileBertForPreTraining, MobileBertForQuestionAnswering, MobileBertForSequenceClassification, MobileBertForTokenClassification, MobileBertModel, NezhaForMaskedLM, NezhaForMultipleChoice, NezhaForNextSentencePrediction, NezhaForPreTraining, NezhaForQuestionAnswering, NezhaForSequenceClassification, NezhaForTokenClassification, NezhaModel, OPTForCausalLM, OPTForQuestionAnswering, OPTForSequenceClassification, OPTModel, PLBartForCausalLM, PLBartForConditionalGeneration, PLBartForSequenceClassification, PLBartModel, PeftModelForCausalLM, PeftModelForSeq2SeqLM, PegasusForCausalLM, PegasusForConditionalGeneration, PegasusModel, Qwen2ForCausalLM, Qwen2ForSequenceClassification, Qwen2ForTokenClassification, Qwen2Model, Qwen2MoeForCausalLM, Qwen2MoeForSequenceClassification, Qwen2MoeForTokenClassification, Qwen2MoeModel, ResNetBackbone, ResNetForImageClassification, ResNetModel, RobertaForCausalLM, RobertaForMaskedLM, RobertaForMultipleChoice, RobertaForQuestionAnswering, RobertaForSequenceClassification, RobertaForTokenClassification, RobertaModel, SegformerForImageClassification, SegformerForSemanticSegmentation, SegformerModel, Speech2Text2Decoder, Speech2Text2ForCausalLM, Speech2TextForConditionalGeneration, Speech2TextModel, SwinBackbone, SwinForImageClassification, SwinForMaskedImageModeling, SwinModel, T5ForConditionalGeneration, T5ForQuestionAnswering, T5ForSequenceClassification, T5ForTokenClassification, T5Model, TrOCRDecoder, TrOCRForCausalLM, ViTForImageClassification, ViTForMaskedImageModeling, ViTModel, Wav2Vec2ForCTC, Wav2Vec2ForMaskedLM, Wav2Vec2ForPreTraining, Wav2Vec2ForSequenceClassification, Wav2Vec2Model, XGLMForCausalLM, XGLMModel)', 'google/mobilenet_v2_1.0_224 batch=64 (NotImplementedError: Model MobileNetV2ForImageClassification is not supported yet, supported models: AlbertForMaskedLM, AlbertForMultipleChoice, AlbertForPreTraining, AlbertForQuestionAnswering, AlbertForSequenceClassification, AlbertForTokenClassification, AlbertModel, AltCLIPModel, AltCLIPTextModel, AltCLIPVisionModel, BartForCausalLM, BartForConditionalGeneration, BartForQuestionAnswering, BartForSequenceClassification, BartModel, BertForMaskedLM, BertForMultipleChoice, BertForNextSentencePrediction, BertForPreTraining, BertForQuestionAnswering, BertForSequenceClassification, BertForTokenClassification, BertLMHeadModel, BertModel, BlenderbotForCausalLM, BlenderbotForConditionalGeneration, BlenderbotModel, BlenderbotSmallForCausalLM, BlenderbotSmallForConditionalGeneration, BlenderbotSmallModel, BloomForCausalLM, BloomForQuestionAnswering, BloomForSequenceClassification, BloomForTokenClassification, BloomModel, CLIPForImageClassification, CLIPModel, CLIPTextModel, CLIPTextModelWithProjection, CLIPVisionModel, CLIPVisionModelWithProjection, CohereForCausalLM, CohereModel, ConvNextBackbone, ConvNextForImageClassification, ConvNextModel, DebertaForMaskedLM, DebertaForQuestionAnswering, DebertaForSequenceClassification, DebertaForTokenClassification, DebertaModel, DebertaV2ForMaskedLM, DebertaV2ForMultipleChoice, DebertaV2ForQuestionAnswering, DebertaV2ForSequenceClassification, DebertaV2ForTokenClassification, DebertaV2Model, Dinov2Backbone, Dinov2ForImageClassification, Dinov2Model, DistilBertForMaskedLM, DistilBertForMultipleChoice, DistilBertForQuestionAnswering, DistilBertForSequenceClassification, DistilBertForTokenClassification, DistilBertModel, DonutSwinModel, ElectraForCausalLM, ElectraForMaskedLM, ElectraForMultipleChoice, ElectraForPreTraining, ElectraForQuestionAnswering, ElectraForSequenceClassification, ElectraForTokenClassification, ElectraModel, GPT2DoubleHeadsModel, GPT2ForQuestionAnswering, GPT2ForSequenceClassification, GPT2ForTokenClassification, GPT2LMHeadModel, GPT2Model, GPTJForCausalLM, GPTJForQuestionAnswering, GPTJForSequenceClassification, GPTJModel, GPTNeoForCausalLM, GPTNeoForQuestionAnswering, GPTNeoForSequenceClassification, GPTNeoForTokenClassification, GPTNeoModel, GitVisionModel, HieraBackbone, HieraForImageClassification, HieraForPreTraining, HieraModel, HubertForCTC, HubertForSequenceClassification, HubertModel, LayoutLMForMaskedLM, LayoutLMForQuestionAnswering, LayoutLMForSequenceClassification, LayoutLMForTokenClassification, LayoutLMModel, LlamaForCausalLM, LlamaForQuestionAnswering, LlamaForSequenceClassification, LlamaForTokenClassification, LlamaModel, LxmertForPreTraining, LxmertForQuestionAnswering, LxmertModel, M2M100ForConditionalGeneration, M2M100Model, MBartForCausalLM, MBartForConditionalGeneration, MBartForQuestionAnswering, MBartForSequenceClassification, MBartModel, MT5ForConditionalGeneration, MT5ForQuestionAnswering, MT5ForSequenceClassification, MT5ForTokenClassification, MT5Model, MarianForCausalLM, MarianMTModel, MarianModel, MegatronBertForCausalLM, MegatronBertForMaskedLM, MegatronBertForMultipleChoice, MegatronBertForNextSentencePrediction, MegatronBertForPreTraining, MegatronBertForQuestionAnswering, MegatronBertForSequenceClassification, MegatronBertForTokenClassification, MegatronBertModel, MistralForCausalLM, MistralForSequenceClassification, MistralForTokenClassification, MistralModel, MixtralForCausalLM, MixtralForSequenceClassification, MixtralForTokenClassification, MixtralModel, MobileBertForMaskedLM, MobileBertForMultipleChoice, MobileBertForNextSentencePrediction, MobileBertForPreTraining, MobileBertForQuestionAnswering, MobileBertForSequenceClassification, MobileBertForTokenClassification, MobileBertModel, NezhaForMaskedLM, NezhaForMultipleChoice, NezhaForNextSentencePrediction, NezhaForPreTraining, NezhaForQuestionAnswering, NezhaForSequenceClassification, NezhaForTokenClassification, NezhaModel, OPTForCausalLM, OPTForQuestionAnswering, OPTForSequenceClassification, OPTModel, PLBartForCausalLM, PLBartForConditionalGeneration, PLBartForSequenceClassification, PLBartModel, PeftModelForCausalLM, PeftModelForSeq2SeqLM, PegasusForCausalLM, PegasusForConditionalGeneration, PegasusModel, Qwen2ForCausalLM, Qwen2ForSequenceClassification, Qwen2ForTokenClassification, Qwen2Model, Qwen2MoeForCausalLM, Qwen2MoeForSequenceClassification, Qwen2MoeForTokenClassification, Qwen2MoeModel, ResNetBackbone, ResNetForImageClassification, ResNetModel, RobertaForCausalLM, RobertaForMaskedLM, RobertaForMultipleChoice, RobertaForQuestionAnswering, RobertaForSequenceClassification, RobertaForTokenClassification, RobertaModel, SegformerForImageClassification, SegformerForSemanticSegmentation, SegformerModel, Speech2Text2Decoder, Speech2Text2ForCausalLM, Speech2TextForConditionalGeneration, Speech2TextModel, SwinBackbone, SwinForImageClassification, SwinForMaskedImageModeling, SwinModel, T5ForConditionalGeneration, T5ForQuestionAnswering, T5ForSequenceClassification, T5ForTokenClassification, T5Model, TrOCRDecoder, TrOCRForCausalLM, ViTForImageClassification, ViTForMaskedImageModeling, ViTModel, Wav2Vec2ForCTC, Wav2Vec2ForMaskedLM, Wav2Vec2ForPreTraining, Wav2Vec2ForSequenceClassification, Wav2Vec2Model, XGLMForCausalLM, XGLMModel)', 'google/mobilenet_v2_1.0_224 batch=128 (NotImplementedError: Model MobileNetV2ForImageClassification is not supported yet, supported models: AlbertForMaskedLM, AlbertForMultipleChoice, AlbertForPreTraining, AlbertForQuestionAnswering, AlbertForSequenceClassification, AlbertForTokenClassification, AlbertModel, AltCLIPModel, AltCLIPTextModel, AltCLIPVisionModel, BartForCausalLM, BartForConditionalGeneration, BartForQuestionAnswering, BartForSequenceClassification, BartModel, BertForMaskedLM, BertForMultipleChoice, BertForNextSentencePrediction, BertForPreTraining, BertForQuestionAnswering, BertForSequenceClassification, BertForTokenClassification, BertLMHeadModel, BertModel, BlenderbotForCausalLM, BlenderbotForConditionalGeneration, BlenderbotModel, BlenderbotSmallForCausalLM, BlenderbotSmallForConditionalGeneration, BlenderbotSmallModel, BloomForCausalLM, BloomForQuestionAnswering, BloomForSequenceClassification, BloomForTokenClassification, BloomModel, CLIPForImageClassification, CLIPModel, CLIPTextModel, CLIPTextModelWithProjection, CLIPVisionModel, CLIPVisionModelWithProjection, CohereForCausalLM, CohereModel, ConvNextBackbone, ConvNextForImageClassification, ConvNextModel, DebertaForMaskedLM, DebertaForQuestionAnswering, DebertaForSequenceClassification, DebertaForTokenClassification, DebertaModel, DebertaV2ForMaskedLM, DebertaV2ForMultipleChoice, DebertaV2ForQuestionAnswering, DebertaV2ForSequenceClassification, DebertaV2ForTokenClassification, DebertaV2Model, Dinov2Backbone, Dinov2ForImageClassification, Dinov2Model, DistilBertForMaskedLM, DistilBertForMultipleChoice, DistilBertForQuestionAnswering, DistilBertForSequenceClassification, DistilBertForTokenClassification, DistilBertModel, DonutSwinModel, ElectraForCausalLM, ElectraForMaskedLM, ElectraForMultipleChoice, ElectraForPreTraining, ElectraForQuestionAnswering, ElectraForSequenceClassification, ElectraForTokenClassification, ElectraModel, GPT2DoubleHeadsModel, GPT2ForQuestionAnswering, GPT2ForSequenceClassification, GPT2ForTokenClassification, GPT2LMHeadModel, GPT2Model, GPTJForCausalLM, GPTJForQuestionAnswering, GPTJForSequenceClassification, GPTJModel, GPTNeoForCausalLM, GPTNeoForQuestionAnswering, GPTNeoForSequenceClassification, GPTNeoForTokenClassification, GPTNeoModel, GitVisionModel, HieraBackbone, HieraForImageClassification, HieraForPreTraining, HieraModel, HubertForCTC, HubertForSequenceClassification, HubertModel, LayoutLMForMaskedLM, LayoutLMForQuestionAnswering, LayoutLMForSequenceClassification, LayoutLMForTokenClassification, LayoutLMModel, LlamaForCausalLM, LlamaForQuestionAnswering, LlamaForSequenceClassification, LlamaForTokenClassification, LlamaModel, LxmertForPreTraining, LxmertForQuestionAnswering, LxmertModel, M2M100ForConditionalGeneration, M2M100Model, MBartForCausalLM, MBartForConditionalGeneration, MBartForQuestionAnswering, MBartForSequenceClassification, MBartModel, MT5ForConditionalGeneration, MT5ForQuestionAnswering, MT5ForSequenceClassification, MT5ForTokenClassification, MT5Model, MarianForCausalLM, MarianMTModel, MarianModel, MegatronBertForCausalLM, MegatronBertForMaskedLM, MegatronBertForMultipleChoice, MegatronBertForNextSentencePrediction, MegatronBertForPreTraining, MegatronBertForQuestionAnswering, MegatronBertForSequenceClassification, MegatronBertForTokenClassification, MegatronBertModel, MistralForCausalLM, MistralForSequenceClassification, MistralForTokenClassification, MistralModel, MixtralForCausalLM, MixtralForSequenceClassification, MixtralForTokenClassification, MixtralModel, MobileBertForMaskedLM, MobileBertForMultipleChoice, MobileBertForNextSentencePrediction, MobileBertForPreTraining, MobileBertForQuestionAnswering, MobileBertForSequenceClassification, MobileBertForTokenClassification, MobileBertModel, NezhaForMaskedLM, NezhaForMultipleChoice, NezhaForNextSentencePrediction, NezhaForPreTraining, NezhaForQuestionAnswering, NezhaForSequenceClassification, NezhaForTokenClassification, NezhaModel, OPTForCausalLM, OPTForQuestionAnswering, OPTForSequenceClassification, OPTModel, PLBartForCausalLM, PLBartForConditionalGeneration, PLBartForSequenceClassification, PLBartModel, PeftModelForCausalLM, PeftModelForSeq2SeqLM, PegasusForCausalLM, PegasusForConditionalGeneration, PegasusModel, Qwen2ForCausalLM, Qwen2ForSequenceClassification, Qwen2ForTokenClassification, Qwen2Model, Qwen2MoeForCausalLM, Qwen2MoeForSequenceClassification, Qwen2MoeForTokenClassification, Qwen2MoeModel, ResNetBackbone, ResNetForImageClassification, ResNetModel, RobertaForCausalLM, RobertaForMaskedLM, RobertaForMultipleChoice, RobertaForQuestionAnswering, RobertaForSequenceClassification, RobertaForTokenClassification, RobertaModel, SegformerForImageClassification, SegformerForSemanticSegmentation, SegformerModel, Speech2Text2Decoder, Speech2Text2ForCausalLM, Speech2TextForConditionalGeneration, Speech2TextModel, SwinBackbone, SwinForImageClassification, SwinForMaskedImageModeling, SwinModel, T5ForConditionalGeneration, T5ForQuestionAnswering, T5ForSequenceClassification, T5ForTokenClassification, T5Model, TrOCRDecoder, TrOCRForCausalLM, ViTForImageClassification, ViTForMaskedImageModeling, ViTModel, Wav2Vec2ForCTC, Wav2Vec2ForMaskedLM, Wav2Vec2ForPreTraining, Wav2Vec2ForSequenceClassification, Wav2Vec2Model, XGLMForCausalLM, XGLMModel)', 'google/mobilenet_v2_1.0_224 batch=1 (NotImplementedError: Model MobileNetV2ForImageClassification is not supported yet, supported models: AlbertForMaskedLM, AlbertForMultipleChoice, AlbertForPreTraining, AlbertForQuestionAnswering, AlbertForSequenceClassification, AlbertForTokenClassification, AlbertModel, AltCLIPModel, AltCLIPTextModel, AltCLIPVisionModel, BartForCausalLM, BartForConditionalGeneration, BartForQuestionAnswering, BartForSequenceClassification, BartModel, BertForMaskedLM, BertForMultipleChoice, BertForNextSentencePrediction, BertForPreTraining, BertForQuestionAnswering, BertForSequenceClassification, BertForTokenClassification, BertLMHeadModel, BertModel, BlenderbotForCausalLM, BlenderbotForConditionalGeneration, BlenderbotModel, BlenderbotSmallForCausalLM, BlenderbotSmallForConditionalGeneration, BlenderbotSmallModel, BloomForCausalLM, BloomForQuestionAnswering, BloomForSequenceClassification, BloomForTokenClassification, BloomModel, CLIPForImageClassification, CLIPModel, CLIPTextModel, CLIPTextModelWithProjection, CLIPVisionModel, CLIPVisionModelWithProjection, CohereForCausalLM, CohereModel, ConvNextBackbone, ConvNextForImageClassification, ConvNextModel, DebertaForMaskedLM, DebertaForQuestionAnswering, DebertaForSequenceClassification, DebertaForTokenClassification, DebertaModel, DebertaV2ForMaskedLM, DebertaV2ForMultipleChoice, DebertaV2ForQuestionAnswering, DebertaV2ForSequenceClassification, DebertaV2ForTokenClassification, DebertaV2Model, Dinov2Backbone, Dinov2ForImageClassification, Dinov2Model, DistilBertForMaskedLM, DistilBertForMultipleChoice, DistilBertForQuestionAnswering, DistilBertForSequenceClassification, DistilBertForTokenClassification, DistilBertModel, DonutSwinModel, ElectraForCausalLM, ElectraForMaskedLM, ElectraForMultipleChoice, ElectraForPreTraining, ElectraForQuestionAnswering, ElectraForSequenceClassification, ElectraForTokenClassification, ElectraModel, GPT2DoubleHeadsModel, GPT2ForQuestionAnswering, GPT2ForSequenceClassification, GPT2ForTokenClassification, GPT2LMHeadModel, GPT2Model, GPTJForCausalLM, GPTJForQuestionAnswering, GPTJForSequenceClassification, GPTJModel, GPTNeoForCausalLM, GPTNeoForQuestionAnswering, GPTNeoForSequenceClassification, GPTNeoForTokenClassification, GPTNeoModel, GitVisionModel, HieraBackbone, HieraForImageClassification, HieraForPreTraining, HieraModel, HubertForCTC, HubertForSequenceClassification, HubertModel, LayoutLMForMaskedLM, LayoutLMForQuestionAnswering, LayoutLMForSequenceClassification, LayoutLMForTokenClassification, LayoutLMModel, LlamaForCausalLM, LlamaForQuestionAnswering, LlamaForSequenceClassification, LlamaForTokenClassification, LlamaModel, LxmertForPreTraining, LxmertForQuestionAnswering, LxmertModel, M2M100ForConditionalGeneration, M2M100Model, MBartForCausalLM, MBartForConditionalGeneration, MBartForQuestionAnswering, MBartForSequenceClassification, MBartModel, MT5ForConditionalGeneration, MT5ForQuestionAnswering, MT5ForSequenceClassification, MT5ForTokenClassification, MT5Model, MarianForCausalLM, MarianMTModel, MarianModel, MegatronBertForCausalLM, MegatronBertForMaskedLM, MegatronBertForMultipleChoice, MegatronBertForNextSentencePrediction, MegatronBertForPreTraining, MegatronBertForQuestionAnswering, MegatronBertForSequenceClassification, MegatronBertForTokenClassification, MegatronBertModel, MistralForCausalLM, MistralForSequenceClassification, MistralForTokenClassification, MistralModel, MixtralForCausalLM, MixtralForSequenceClassification, MixtralForTokenClassification, MixtralModel, MobileBertForMaskedLM, MobileBertForMultipleChoice, MobileBertForNextSentencePrediction, MobileBertForPreTraining, MobileBertForQuestionAnswering, MobileBertForSequenceClassification, MobileBertForTokenClassification, MobileBertModel, NezhaForMaskedLM, NezhaForMultipleChoice, NezhaForNextSentencePrediction, NezhaForPreTraining, NezhaForQuestionAnswering, NezhaForSequenceClassification, NezhaForTokenClassification, NezhaModel, OPTForCausalLM, OPTForQuestionAnswering, OPTForSequenceClassification, OPTModel, PLBartForCausalLM, PLBartForConditionalGeneration, PLBartForSequenceClassification, PLBartModel, PeftModelForCausalLM, PeftModelForSeq2SeqLM, PegasusForCausalLM, PegasusForConditionalGeneration, PegasusModel, Qwen2ForCausalLM, Qwen2ForSequenceClassification, Qwen2ForTokenClassification, Qwen2Model, Qwen2MoeForCausalLM, Qwen2MoeForSequenceClassification, Qwen2MoeForTokenClassification, Qwen2MoeModel, ResNetBackbone, ResNetForImageClassification, ResNetModel, RobertaForCausalLM, RobertaForMaskedLM, RobertaForMultipleChoice, RobertaForQuestionAnswering, RobertaForSequenceClassification, RobertaForTokenClassification, RobertaModel, SegformerForImageClassification, SegformerForSemanticSegmentation, SegformerModel, Speech2Text2Decoder, Speech2Text2ForCausalLM, Speech2TextForConditionalGeneration, Speech2TextModel, SwinBackbone, SwinForImageClassification, SwinForMaskedImageModeling, SwinModel, T5ForConditionalGeneration, T5ForQuestionAnswering, T5ForSequenceClassification, T5ForTokenClassification, T5Model, TrOCRDecoder, TrOCRForCausalLM, ViTForImageClassification, ViTForMaskedImageModeling, ViTModel, Wav2Vec2ForCTC, Wav2Vec2ForMaskedLM, Wav2Vec2ForPreTraining, Wav2Vec2ForSequenceClassification, Wav2Vec2Model, XGLMForCausalLM, XGLMModel)', 'google/mobilenet_v2_1.0_224 batch=8 (NotImplementedError: Model MobileNetV2ForImageClassification is not supported yet, supported models: AlbertForMaskedLM, AlbertForMultipleChoice, AlbertForPreTraining, AlbertForQuestionAnswering, AlbertForSequenceClassification, AlbertForTokenClassification, AlbertModel, AltCLIPModel, AltCLIPTextModel, AltCLIPVisionModel, BartForCausalLM, BartForConditionalGeneration, BartForQuestionAnswering, BartForSequenceClassification, BartModel, BertForMaskedLM, BertForMultipleChoice, BertForNextSentencePrediction, BertForPreTraining, BertForQuestionAnswering, BertForSequenceClassification, BertForTokenClassification, BertLMHeadModel, BertModel, BlenderbotForCausalLM, BlenderbotForConditionalGeneration, BlenderbotModel, BlenderbotSmallForCausalLM, BlenderbotSmallForConditionalGeneration, BlenderbotSmallModel, BloomForCausalLM, BloomForQuestionAnswering, BloomForSequenceClassification, BloomForTokenClassification, BloomModel, CLIPForImageClassification, CLIPModel, CLIPTextModel, CLIPTextModelWithProjection, CLIPVisionModel, CLIPVisionModelWithProjection, CohereForCausalLM, CohereModel, ConvNextBackbone, ConvNextForImageClassification, ConvNextModel, DebertaForMaskedLM, DebertaForQuestionAnswering, DebertaForSequenceClassification, DebertaForTokenClassification, DebertaModel, DebertaV2ForMaskedLM, DebertaV2ForMultipleChoice, DebertaV2ForQuestionAnswering, DebertaV2ForSequenceClassification, DebertaV2ForTokenClassification, DebertaV2Model, Dinov2Backbone, Dinov2ForImageClassification, Dinov2Model, DistilBertForMaskedLM, DistilBertForMultipleChoice, DistilBertForQuestionAnswering, DistilBertForSequenceClassification, DistilBertForTokenClassification, DistilBertModel, DonutSwinModel, ElectraForCausalLM, ElectraForMaskedLM, ElectraForMultipleChoice, ElectraForPreTraining, ElectraForQuestionAnswering, ElectraForSequenceClassification, ElectraForTokenClassification, ElectraModel, GPT2DoubleHeadsModel, GPT2ForQuestionAnswering, GPT2ForSequenceClassification, GPT2ForTokenClassification, GPT2LMHeadModel, GPT2Model, GPTJForCausalLM, GPTJForQuestionAnswering, GPTJForSequenceClassification, GPTJModel, GPTNeoForCausalLM, GPTNeoForQuestionAnswering, GPTNeoForSequenceClassification, GPTNeoForTokenClassification, GPTNeoModel, GitVisionModel, HieraBackbone, HieraForImageClassification, HieraForPreTraining, HieraModel, HubertForCTC, HubertForSequenceClassification, HubertModel, LayoutLMForMaskedLM, LayoutLMForQuestionAnswering, LayoutLMForSequenceClassification, LayoutLMForTokenClassification, LayoutLMModel, LlamaForCausalLM, LlamaForQuestionAnswering, LlamaForSequenceClassification, LlamaForTokenClassification, LlamaModel, LxmertForPreTraining, LxmertForQuestionAnswering, LxmertModel, M2M100ForConditionalGeneration, M2M100Model, MBartForCausalLM, MBartForConditionalGeneration, MBartForQuestionAnswering, MBartForSequenceClassification, MBartModel, MT5ForConditionalGeneration, MT5ForQuestionAnswering, MT5ForSequenceClassification, MT5ForTokenClassification, MT5Model, MarianForCausalLM, MarianMTModel, MarianModel, MegatronBertForCausalLM, MegatronBertForMaskedLM, MegatronBertForMultipleChoice, MegatronBertForNextSentencePrediction, MegatronBertForPreTraining, MegatronBertForQuestionAnswering, MegatronBertForSequenceClassification, MegatronBertForTokenClassification, MegatronBertModel, MistralForCausalLM, MistralForSequenceClassification, MistralForTokenClassification, MistralModel, MixtralForCausalLM, MixtralForSequenceClassification, MixtralForTokenClassification, MixtralModel, MobileBertForMaskedLM, MobileBertForMultipleChoice, MobileBertForNextSentencePrediction, MobileBertForPreTraining, MobileBertForQuestionAnswering, MobileBertForSequenceClassification, MobileBertForTokenClassification, MobileBertModel, NezhaForMaskedLM, NezhaForMultipleChoice, NezhaForNextSentencePrediction, NezhaForPreTraining, NezhaForQuestionAnswering, NezhaForSequenceClassification, NezhaForTokenClassification, NezhaModel, OPTForCausalLM, OPTForQuestionAnswering, OPTForSequenceClassification, OPTModel, PLBartForCausalLM, PLBartForConditionalGeneration, PLBartForSequenceClassification, PLBartModel, PeftModelForCausalLM, PeftModelForSeq2SeqLM, PegasusForCausalLM, PegasusForConditionalGeneration, PegasusModel, Qwen2ForCausalLM, Qwen2ForSequenceClassification, Qwen2ForTokenClassification, Qwen2Model, Qwen2MoeForCausalLM, Qwen2MoeForSequenceClassification, Qwen2MoeForTokenClassification, Qwen2MoeModel, ResNetBackbone, ResNetForImageClassification, ResNetModel, RobertaForCausalLM, RobertaForMaskedLM, RobertaForMultipleChoice, RobertaForQuestionAnswering, RobertaForSequenceClassification, RobertaForTokenClassification, RobertaModel, SegformerForImageClassification, SegformerForSemanticSegmentation, SegformerModel, Speech2Text2Decoder, Speech2Text2ForCausalLM, Speech2TextForConditionalGeneration, Speech2TextModel, SwinBackbone, SwinForImageClassification, SwinForMaskedImageModeling, SwinModel, T5ForConditionalGeneration, T5ForQuestionAnswering, T5ForSequenceClassification, T5ForTokenClassification, T5Model, TrOCRDecoder, TrOCRForCausalLM, ViTForImageClassification, ViTForMaskedImageModeling, ViTModel, Wav2Vec2ForCTC, Wav2Vec2ForMaskedLM, Wav2Vec2ForPreTraining, Wav2Vec2ForSequenceClassification, Wav2Vec2Model, XGLMForCausalLM, XGLMModel)', 'google/mobilenet_v2_1.0_224 batch=16 (NotImplementedError: Model MobileNetV2ForImageClassification is not supported yet, supported models: AlbertForMaskedLM, AlbertForMultipleChoice, AlbertForPreTraining, AlbertForQuestionAnswering, AlbertForSequenceClassification, AlbertForTokenClassification, AlbertModel, AltCLIPModel, AltCLIPTextModel, AltCLIPVisionModel, BartForCausalLM, BartForConditionalGeneration, BartForQuestionAnswering, BartForSequenceClassification, BartModel, BertForMaskedLM, BertForMultipleChoice, BertForNextSentencePrediction, BertForPreTraining, BertForQuestionAnswering, BertForSequenceClassification, BertForTokenClassification, BertLMHeadModel, BertModel, BlenderbotForCausalLM, BlenderbotForConditionalGeneration, BlenderbotModel, BlenderbotSmallForCausalLM, BlenderbotSmallForConditionalGeneration, BlenderbotSmallModel, BloomForCausalLM, BloomForQuestionAnswering, BloomForSequenceClassification, BloomForTokenClassification, BloomModel, CLIPForImageClassification, CLIPModel, CLIPTextModel, CLIPTextModelWithProjection, CLIPVisionModel, CLIPVisionModelWithProjection, CohereForCausalLM, CohereModel, ConvNextBackbone, ConvNextForImageClassification, ConvNextModel, DebertaForMaskedLM, DebertaForQuestionAnswering, DebertaForSequenceClassification, DebertaForTokenClassification, DebertaModel, DebertaV2ForMaskedLM, DebertaV2ForMultipleChoice, DebertaV2ForQuestionAnswering, DebertaV2ForSequenceClassification, DebertaV2ForTokenClassification, DebertaV2Model, Dinov2Backbone, Dinov2ForImageClassification, Dinov2Model, DistilBertForMaskedLM, DistilBertForMultipleChoice, DistilBertForQuestionAnswering, DistilBertForSequenceClassification, DistilBertForTokenClassification, DistilBertModel, DonutSwinModel, ElectraForCausalLM, ElectraForMaskedLM, ElectraForMultipleChoice, ElectraForPreTraining, ElectraForQuestionAnswering, ElectraForSequenceClassification, ElectraForTokenClassification, ElectraModel, GPT2DoubleHeadsModel, GPT2ForQuestionAnswering, GPT2ForSequenceClassification, GPT2ForTokenClassification, GPT2LMHeadModel, GPT2Model, GPTJForCausalLM, GPTJForQuestionAnswering, GPTJForSequenceClassification, GPTJModel, GPTNeoForCausalLM, GPTNeoForQuestionAnswering, GPTNeoForSequenceClassification, GPTNeoForTokenClassification, GPTNeoModel, GitVisionModel, HieraBackbone, HieraForImageClassification, HieraForPreTraining, HieraModel, HubertForCTC, HubertForSequenceClassification, HubertModel, LayoutLMForMaskedLM, LayoutLMForQuestionAnswering, LayoutLMForSequenceClassification, LayoutLMForTokenClassification, LayoutLMModel, LlamaForCausalLM, LlamaForQuestionAnswering, LlamaForSequenceClassification, LlamaForTokenClassification, LlamaModel, LxmertForPreTraining, LxmertForQuestionAnswering, LxmertModel, M2M100ForConditionalGeneration, M2M100Model, MBartForCausalLM, MBartForConditionalGeneration, MBartForQuestionAnswering, MBartForSequenceClassification, MBartModel, MT5ForConditionalGeneration, MT5ForQuestionAnswering, MT5ForSequenceClassification, MT5ForTokenClassification, MT5Model, MarianForCausalLM, MarianMTModel, MarianModel, MegatronBertForCausalLM, MegatronBertForMaskedLM, MegatronBertForMultipleChoice, MegatronBertForNextSentencePrediction, MegatronBertForPreTraining, MegatronBertForQuestionAnswering, MegatronBertForSequenceClassification, MegatronBertForTokenClassification, MegatronBertModel, MistralForCausalLM, MistralForSequenceClassification, MistralForTokenClassification, MistralModel, MixtralForCausalLM, MixtralForSequenceClassification, MixtralForTokenClassification, MixtralModel, MobileBertForMaskedLM, MobileBertForMultipleChoice, MobileBertForNextSentencePrediction, MobileBertForPreTraining, MobileBertForQuestionAnswering, MobileBertForSequenceClassification, MobileBertForTokenClassification, MobileBertModel, NezhaForMaskedLM, NezhaForMultipleChoice, NezhaForNextSentencePrediction, NezhaForPreTraining, NezhaForQuestionAnswering, NezhaForSequenceClassification, NezhaForTokenClassification, NezhaModel, OPTForCausalLM, OPTForQuestionAnswering, OPTForSequenceClassification, OPTModel, PLBartForCausalLM, PLBartForConditionalGeneration, PLBartForSequenceClassification, PLBartModel, PeftModelForCausalLM, PeftModelForSeq2SeqLM, PegasusForCausalLM, PegasusForConditionalGeneration, PegasusModel, Qwen2ForCausalLM, Qwen2ForSequenceClassification, Qwen2ForTokenClassification, Qwen2Model, Qwen2MoeForCausalLM, Qwen2MoeForSequenceClassification, Qwen2MoeForTokenClassification, Qwen2MoeModel, ResNetBackbone, ResNetForImageClassification, ResNetModel, RobertaForCausalLM, RobertaForMaskedLM, RobertaForMultipleChoice, RobertaForQuestionAnswering, RobertaForSequenceClassification, RobertaForTokenClassification, RobertaModel, SegformerForImageClassification, SegformerForSemanticSegmentation, SegformerModel, Speech2Text2Decoder, Speech2Text2ForCausalLM, Speech2TextForConditionalGeneration, Speech2TextModel, SwinBackbone, SwinForImageClassification, SwinForMaskedImageModeling, SwinModel, T5ForConditionalGeneration, T5ForQuestionAnswering, T5ForSequenceClassification, T5ForTokenClassification, T5Model, TrOCRDecoder, TrOCRForCausalLM, ViTForImageClassification, ViTForMaskedImageModeling, ViTModel, Wav2Vec2ForCTC, Wav2Vec2ForMaskedLM, Wav2Vec2ForPreTraining, Wav2Vec2ForSequenceClassification, Wav2Vec2Model, XGLMForCausalLM, XGLMModel)', 'google/mobilenet_v2_1.0_224 batch=32 (NotImplementedError: Model MobileNetV2ForImageClassification is not supported yet, supported models: AlbertForMaskedLM, AlbertForMultipleChoice, AlbertForPreTraining, AlbertForQuestionAnswering, AlbertForSequenceClassification, AlbertForTokenClassification, AlbertModel, AltCLIPModel, AltCLIPTextModel, AltCLIPVisionModel, BartForCausalLM, BartForConditionalGeneration, BartForQuestionAnswering, BartForSequenceClassification, BartModel, BertForMaskedLM, BertForMultipleChoice, BertForNextSentencePrediction, BertForPreTraining, BertForQuestionAnswering, BertForSequenceClassification, BertForTokenClassification, BertLMHeadModel, BertModel, BlenderbotForCausalLM, BlenderbotForConditionalGeneration, BlenderbotModel, BlenderbotSmallForCausalLM, BlenderbotSmallForConditionalGeneration, BlenderbotSmallModel, BloomForCausalLM, BloomForQuestionAnswering, BloomForSequenceClassification, BloomForTokenClassification, BloomModel, CLIPForImageClassification, CLIPModel, CLIPTextModel, CLIPTextModelWithProjection, CLIPVisionModel, CLIPVisionModelWithProjection, CohereForCausalLM, CohereModel, ConvNextBackbone, ConvNextForImageClassification, ConvNextModel, DebertaForMaskedLM, DebertaForQuestionAnswering, DebertaForSequenceClassification, DebertaForTokenClassification, DebertaModel, DebertaV2ForMaskedLM, DebertaV2ForMultipleChoice, DebertaV2ForQuestionAnswering, DebertaV2ForSequenceClassification, DebertaV2ForTokenClassification, DebertaV2Model, Dinov2Backbone, Dinov2ForImageClassification, Dinov2Model, DistilBertForMaskedLM, DistilBertForMultipleChoice, DistilBertForQuestionAnswering, DistilBertForSequenceClassification, DistilBertForTokenClassification, DistilBertModel, DonutSwinModel, ElectraForCausalLM, ElectraForMaskedLM, ElectraForMultipleChoice, ElectraForPreTraining, ElectraForQuestionAnswering, ElectraForSequenceClassification, ElectraForTokenClassification, ElectraModel, GPT2DoubleHeadsModel, GPT2ForQuestionAnswering, GPT2ForSequenceClassification, GPT2ForTokenClassification, GPT2LMHeadModel, GPT2Model, GPTJForCausalLM, GPTJForQuestionAnswering, GPTJForSequenceClassification, GPTJModel, GPTNeoForCausalLM, GPTNeoForQuestionAnswering, GPTNeoForSequenceClassification, GPTNeoForTokenClassification, GPTNeoModel, GitVisionModel, HieraBackbone, HieraForImageClassification, HieraForPreTraining, HieraModel, HubertForCTC, HubertForSequenceClassification, HubertModel, LayoutLMForMaskedLM, LayoutLMForQuestionAnswering, LayoutLMForSequenceClassification, LayoutLMForTokenClassification, LayoutLMModel, LlamaForCausalLM, LlamaForQuestionAnswering, LlamaForSequenceClassification, LlamaForTokenClassification, LlamaModel, LxmertForPreTraining, LxmertForQuestionAnswering, LxmertModel, M2M100ForConditionalGeneration, M2M100Model, MBartForCausalLM, MBartForConditionalGeneration, MBartForQuestionAnswering, MBartForSequenceClassification, MBartModel, MT5ForConditionalGeneration, MT5ForQuestionAnswering, MT5ForSequenceClassification, MT5ForTokenClassification, MT5Model, MarianForCausalLM, MarianMTModel, MarianModel, MegatronBertForCausalLM, MegatronBertForMaskedLM, MegatronBertForMultipleChoice, MegatronBertForNextSentencePrediction, MegatronBertForPreTraining, MegatronBertForQuestionAnswering, MegatronBertForSequenceClassification, MegatronBertForTokenClassification, MegatronBertModel, MistralForCausalLM, MistralForSequenceClassification, MistralForTokenClassification, MistralModel, MixtralForCausalLM, MixtralForSequenceClassification, MixtralForTokenClassification, MixtralModel, MobileBertForMaskedLM, MobileBertForMultipleChoice, MobileBertForNextSentencePrediction, MobileBertForPreTraining, MobileBertForQuestionAnswering, MobileBertForSequenceClassification, MobileBertForTokenClassification, MobileBertModel, NezhaForMaskedLM, NezhaForMultipleChoice, NezhaForNextSentencePrediction, NezhaForPreTraining, NezhaForQuestionAnswering, NezhaForSequenceClassification, NezhaForTokenClassification, NezhaModel, OPTForCausalLM, OPTForQuestionAnswering, OPTForSequenceClassification, OPTModel, PLBartForCausalLM, PLBartForConditionalGeneration, PLBartForSequenceClassification, PLBartModel, PeftModelForCausalLM, PeftModelForSeq2SeqLM, PegasusForCausalLM, PegasusForConditionalGeneration, PegasusModel, Qwen2ForCausalLM, Qwen2ForSequenceClassification, Qwen2ForTokenClassification, Qwen2Model, Qwen2MoeForCausalLM, Qwen2MoeForSequenceClassification, Qwen2MoeForTokenClassification, Qwen2MoeModel, ResNetBackbone, ResNetForImageClassification, ResNetModel, RobertaForCausalLM, RobertaForMaskedLM, RobertaForMultipleChoice, RobertaForQuestionAnswering, RobertaForSequenceClassification, RobertaForTokenClassification, RobertaModel, SegformerForImageClassification, SegformerForSemanticSegmentation, SegformerModel, Speech2Text2Decoder, Speech2Text2ForCausalLM, Speech2TextForConditionalGeneration, Speech2TextModel, SwinBackbone, SwinForImageClassification, SwinForMaskedImageModeling, SwinModel, T5ForConditionalGeneration, T5ForQuestionAnswering, T5ForSequenceClassification, T5ForTokenClassification, T5Model, TrOCRDecoder, TrOCRForCausalLM, ViTForImageClassification, ViTForMaskedImageModeling, ViTModel, Wav2Vec2ForCTC, Wav2Vec2ForMaskedLM, Wav2Vec2ForPreTraining, Wav2Vec2ForSequenceClassification, Wav2Vec2Model, XGLMForCausalLM, XGLMModel)', 'google/mobilenet_v2_1.0_224 batch=64 (NotImplementedError: Model MobileNetV2ForImageClassification is not supported yet, supported models: AlbertForMaskedLM, AlbertForMultipleChoice, AlbertForPreTraining, AlbertForQuestionAnswering, AlbertForSequenceClassification, AlbertForTokenClassification, AlbertModel, AltCLIPModel, AltCLIPTextModel, AltCLIPVisionModel, BartForCausalLM, BartForConditionalGeneration, BartForQuestionAnswering, BartForSequenceClassification, BartModel, BertForMaskedLM, BertForMultipleChoice, BertForNextSentencePrediction, BertForPreTraining, BertForQuestionAnswering, BertForSequenceClassification, BertForTokenClassification, BertLMHeadModel, BertModel, BlenderbotForCausalLM, BlenderbotForConditionalGeneration, BlenderbotModel, BlenderbotSmallForCausalLM, BlenderbotSmallForConditionalGeneration, BlenderbotSmallModel, BloomForCausalLM, BloomForQuestionAnswering, BloomForSequenceClassification, BloomForTokenClassification, BloomModel, CLIPForImageClassification, CLIPModel, CLIPTextModel, CLIPTextModelWithProjection, CLIPVisionModel, CLIPVisionModelWithProjection, CohereForCausalLM, CohereModel, ConvNextBackbone, ConvNextForImageClassification, ConvNextModel, DebertaForMaskedLM, DebertaForQuestionAnswering, DebertaForSequenceClassification, DebertaForTokenClassification, DebertaModel, DebertaV2ForMaskedLM, DebertaV2ForMultipleChoice, DebertaV2ForQuestionAnswering, DebertaV2ForSequenceClassification, DebertaV2ForTokenClassification, DebertaV2Model, Dinov2Backbone, Dinov2ForImageClassification, Dinov2Model, DistilBertForMaskedLM, DistilBertForMultipleChoice, DistilBertForQuestionAnswering, DistilBertForSequenceClassification, DistilBertForTokenClassification, DistilBertModel, DonutSwinModel, ElectraForCausalLM, ElectraForMaskedLM, ElectraForMultipleChoice, ElectraForPreTraining, ElectraForQuestionAnswering, ElectraForSequenceClassification, ElectraForTokenClassification, ElectraModel, GPT2DoubleHeadsModel, GPT2ForQuestionAnswering, GPT2ForSequenceClassification, GPT2ForTokenClassification, GPT2LMHeadModel, GPT2Model, GPTJForCausalLM, GPTJForQuestionAnswering, GPTJForSequenceClassification, GPTJModel, GPTNeoForCausalLM, GPTNeoForQuestionAnswering, GPTNeoForSequenceClassification, GPTNeoForTokenClassification, GPTNeoModel, GitVisionModel, HieraBackbone, HieraForImageClassification, HieraForPreTraining, HieraModel, HubertForCTC, HubertForSequenceClassification, HubertModel, LayoutLMForMaskedLM, LayoutLMForQuestionAnswering, LayoutLMForSequenceClassification, LayoutLMForTokenClassification, LayoutLMModel, LlamaForCausalLM, LlamaForQuestionAnswering, LlamaForSequenceClassification, LlamaForTokenClassification, LlamaModel, LxmertForPreTraining, LxmertForQuestionAnswering, LxmertModel, M2M100ForConditionalGeneration, M2M100Model, MBartForCausalLM, MBartForConditionalGeneration, MBartForQuestionAnswering, MBartForSequenceClassification, MBartModel, MT5ForConditionalGeneration, MT5ForQuestionAnswering, MT5ForSequenceClassification, MT5ForTokenClassification, MT5Model, MarianForCausalLM, MarianMTModel, MarianModel, MegatronBertForCausalLM, MegatronBertForMaskedLM, MegatronBertForMultipleChoice, MegatronBertForNextSentencePrediction, MegatronBertForPreTraining, MegatronBertForQuestionAnswering, MegatronBertForSequenceClassification, MegatronBertForTokenClassification, MegatronBertModel, MistralForCausalLM, MistralForSequenceClassification, MistralForTokenClassification, MistralModel, MixtralForCausalLM, MixtralForSequenceClassification, MixtralForTokenClassification, MixtralModel, MobileBertForMaskedLM, MobileBertForMultipleChoice, MobileBertForNextSentencePrediction, MobileBertForPreTraining, MobileBertForQuestionAnswering, MobileBertForSequenceClassification, MobileBertForTokenClassification, MobileBertModel, NezhaForMaskedLM, NezhaForMultipleChoice, NezhaForNextSentencePrediction, NezhaForPreTraining, NezhaForQuestionAnswering, NezhaForSequenceClassification, NezhaForTokenClassification, NezhaModel, OPTForCausalLM, OPTForQuestionAnswering, OPTForSequenceClassification, OPTModel, PLBartForCausalLM, PLBartForConditionalGeneration, PLBartForSequenceClassification, PLBartModel, PeftModelForCausalLM, PeftModelForSeq2SeqLM, PegasusForCausalLM, PegasusForConditionalGeneration, PegasusModel, Qwen2ForCausalLM, Qwen2ForSequenceClassification, Qwen2ForTokenClassification, Qwen2Model, Qwen2MoeForCausalLM, Qwen2MoeForSequenceClassification, Qwen2MoeForTokenClassification, Qwen2MoeModel, ResNetBackbone, ResNetForImageClassification, ResNetModel, RobertaForCausalLM, RobertaForMaskedLM, RobertaForMultipleChoice, RobertaForQuestionAnswering, RobertaForSequenceClassification, RobertaForTokenClassification, RobertaModel, SegformerForImageClassification, SegformerForSemanticSegmentation, SegformerModel, Speech2Text2Decoder, Speech2Text2ForCausalLM, Speech2TextForConditionalGeneration, Speech2TextModel, SwinBackbone, SwinForImageClassification, SwinForMaskedImageModeling, SwinModel, T5ForConditionalGeneration, T5ForQuestionAnswering, T5ForSequenceClassification, T5ForTokenClassification, T5Model, TrOCRDecoder, TrOCRForCausalLM, ViTForImageClassification, ViTForMaskedImageModeling, ViTModel, Wav2Vec2ForCTC, Wav2Vec2ForMaskedLM, Wav2Vec2ForPreTraining, Wav2Vec2ForSequenceClassification, Wav2Vec2Model, XGLMForCausalLM, XGLMModel)', 'google/mobilenet_v2_1.0_224 batch=128 (NotImplementedError: Model MobileNetV2ForImageClassification is not supported yet, supported models: AlbertForMaskedLM, AlbertForMultipleChoice, AlbertForPreTraining, AlbertForQuestionAnswering, AlbertForSequenceClassification, AlbertForTokenClassification, AlbertModel, AltCLIPModel, AltCLIPTextModel, AltCLIPVisionModel, BartForCausalLM, BartForConditionalGeneration, BartForQuestionAnswering, BartForSequenceClassification, BartModel, BertForMaskedLM, BertForMultipleChoice, BertForNextSentencePrediction, BertForPreTraining, BertForQuestionAnswering, BertForSequenceClassification, BertForTokenClassification, BertLMHeadModel, BertModel, BlenderbotForCausalLM, BlenderbotForConditionalGeneration, BlenderbotModel, BlenderbotSmallForCausalLM, BlenderbotSmallForConditionalGeneration, BlenderbotSmallModel, BloomForCausalLM, BloomForQuestionAnswering, BloomForSequenceClassification, BloomForTokenClassification, BloomModel, CLIPForImageClassification, CLIPModel, CLIPTextModel, CLIPTextModelWithProjection, CLIPVisionModel, CLIPVisionModelWithProjection, CohereForCausalLM, CohereModel, ConvNextBackbone, ConvNextForImageClassification, ConvNextModel, DebertaForMaskedLM, DebertaForQuestionAnswering, DebertaForSequenceClassification, DebertaForTokenClassification, DebertaModel, DebertaV2ForMaskedLM, DebertaV2ForMultipleChoice, DebertaV2ForQuestionAnswering, DebertaV2ForSequenceClassification, DebertaV2ForTokenClassification, DebertaV2Model, Dinov2Backbone, Dinov2ForImageClassification, Dinov2Model, DistilBertForMaskedLM, DistilBertForMultipleChoice, DistilBertForQuestionAnswering, DistilBertForSequenceClassification, DistilBertForTokenClassification, DistilBertModel, DonutSwinModel, ElectraForCausalLM, ElectraForMaskedLM, ElectraForMultipleChoice, ElectraForPreTraining, ElectraForQuestionAnswering, ElectraForSequenceClassification, ElectraForTokenClassification, ElectraModel, GPT2DoubleHeadsModel, GPT2ForQuestionAnswering, GPT2ForSequenceClassification, GPT2ForTokenClassification, GPT2LMHeadModel, GPT2Model, GPTJForCausalLM, GPTJForQuestionAnswering, GPTJForSequenceClassification, GPTJModel, GPTNeoForCausalLM, GPTNeoForQuestionAnswering, GPTNeoForSequenceClassification, GPTNeoForTokenClassification, GPTNeoModel, GitVisionModel, HieraBackbone, HieraForImageClassification, HieraForPreTraining, HieraModel, HubertForCTC, HubertForSequenceClassification, HubertModel, LayoutLMForMaskedLM, LayoutLMForQuestionAnswering, LayoutLMForSequenceClassification, LayoutLMForTokenClassification, LayoutLMModel, LlamaForCausalLM, LlamaForQuestionAnswering, LlamaForSequenceClassification, LlamaForTokenClassification, LlamaModel, LxmertForPreTraining, LxmertForQuestionAnswering, LxmertModel, M2M100ForConditionalGeneration, M2M100Model, MBartForCausalLM, MBartForConditionalGeneration, MBartForQuestionAnswering, MBartForSequenceClassification, MBartModel, MT5ForConditionalGeneration, MT5ForQuestionAnswering, MT5ForSequenceClassification, MT5ForTokenClassification, MT5Model, MarianForCausalLM, MarianMTModel, MarianModel, MegatronBertForCausalLM, MegatronBertForMaskedLM, MegatronBertForMultipleChoice, MegatronBertForNextSentencePrediction, MegatronBertForPreTraining, MegatronBertForQuestionAnswering, MegatronBertForSequenceClassification, MegatronBertForTokenClassification, MegatronBertModel, MistralForCausalLM, MistralForSequenceClassification, MistralForTokenClassification, MistralModel, MixtralForCausalLM, MixtralForSequenceClassification, MixtralForTokenClassification, MixtralModel, MobileBertForMaskedLM, MobileBertForMultipleChoice, MobileBertForNextSentencePrediction, MobileBertForPreTraining, MobileBertForQuestionAnswering, MobileBertForSequenceClassification, MobileBertForTokenClassification, MobileBertModel, NezhaForMaskedLM, NezhaForMultipleChoice, NezhaForNextSentencePrediction, NezhaForPreTraining, NezhaForQuestionAnswering, NezhaForSequenceClassification, NezhaForTokenClassification, NezhaModel, OPTForCausalLM, OPTForQuestionAnswering, OPTForSequenceClassification, OPTModel, PLBartForCausalLM, PLBartForConditionalGeneration, PLBartForSequenceClassification, PLBartModel, PeftModelForCausalLM, PeftModelForSeq2SeqLM, PegasusForCausalLM, PegasusForConditionalGeneration, PegasusModel, Qwen2ForCausalLM, Qwen2ForSequenceClassification, Qwen2ForTokenClassification, Qwen2Model, Qwen2MoeForCausalLM, Qwen2MoeForSequenceClassification, Qwen2MoeForTokenClassification, Qwen2MoeModel, ResNetBackbone, ResNetForImageClassification, ResNetModel, RobertaForCausalLM, RobertaForMaskedLM, RobertaForMultipleChoice, RobertaForQuestionAnswering, RobertaForSequenceClassification, RobertaForTokenClassification, RobertaModel, SegformerForImageClassification, SegformerForSemanticSegmentation, SegformerModel, Speech2Text2Decoder, Speech2Text2ForCausalLM, Speech2TextForConditionalGeneration, Speech2TextModel, SwinBackbone, SwinForImageClassification, SwinForMaskedImageModeling, SwinModel, T5ForConditionalGeneration, T5ForQuestionAnswering, T5ForSequenceClassification, T5ForTokenClassification, T5Model, TrOCRDecoder, TrOCRForCausalLM, ViTForImageClassification, ViTForMaskedImageModeling, ViTModel, Wav2Vec2ForCTC, Wav2Vec2ForMaskedLM, Wav2Vec2ForPreTraining, Wav2Vec2ForSequenceClassification, Wav2Vec2Model, XGLMForCausalLM, XGLMModel)', 'google/mobilenet_v2_1.0_224 batch=1 (NotImplementedError: Model MobileNetV2ForImageClassification is not supported yet, supported models: AlbertForMaskedLM, AlbertForMultipleChoice, AlbertForPreTraining, AlbertForQuestionAnswering, AlbertForSequenceClassification, AlbertForTokenClassification, AlbertModel, AltCLIPModel, AltCLIPTextModel, AltCLIPVisionModel, BartForCausalLM, BartForConditionalGeneration, BartForQuestionAnswering, BartForSequenceClassification, BartModel, BertForMaskedLM, BertForMultipleChoice, BertForNextSentencePrediction, BertForPreTraining, BertForQuestionAnswering, BertForSequenceClassification, BertForTokenClassification, BertLMHeadModel, BertModel, BlenderbotForCausalLM, BlenderbotForConditionalGeneration, BlenderbotModel, BlenderbotSmallForCausalLM, BlenderbotSmallForConditionalGeneration, BlenderbotSmallModel, BloomForCausalLM, BloomForQuestionAnswering, BloomForSequenceClassification, BloomForTokenClassification, BloomModel, CLIPForImageClassification, CLIPModel, CLIPTextModel, CLIPTextModelWithProjection, CLIPVisionModel, CLIPVisionModelWithProjection, CohereForCausalLM, CohereModel, ConvNextBackbone, ConvNextForImageClassification, ConvNextModel, DebertaForMaskedLM, DebertaForQuestionAnswering, DebertaForSequenceClassification, DebertaForTokenClassification, DebertaModel, DebertaV2ForMaskedLM, DebertaV2ForMultipleChoice, DebertaV2ForQuestionAnswering, DebertaV2ForSequenceClassification, DebertaV2ForTokenClassification, DebertaV2Model, Dinov2Backbone, Dinov2ForImageClassification, Dinov2Model, DistilBertForMaskedLM, DistilBertForMultipleChoice, DistilBertForQuestionAnswering, DistilBertForSequenceClassification, DistilBertForTokenClassification, DistilBertModel, DonutSwinModel, ElectraForCausalLM, ElectraForMaskedLM, ElectraForMultipleChoice, ElectraForPreTraining, ElectraForQuestionAnswering, ElectraForSequenceClassification, ElectraForTokenClassification, ElectraModel, GPT2DoubleHeadsModel, GPT2ForQuestionAnswering, GPT2ForSequenceClassification, GPT2ForTokenClassification, GPT2LMHeadModel, GPT2Model, GPTJForCausalLM, GPTJForQuestionAnswering, GPTJForSequenceClassification, GPTJModel, GPTNeoForCausalLM, GPTNeoForQuestionAnswering, GPTNeoForSequenceClassification, GPTNeoForTokenClassification, GPTNeoModel, GitVisionModel, HieraBackbone, HieraForImageClassification, HieraForPreTraining, HieraModel, HubertForCTC, HubertForSequenceClassification, HubertModel, LayoutLMForMaskedLM, LayoutLMForQuestionAnswering, LayoutLMForSequenceClassification, LayoutLMForTokenClassification, LayoutLMModel, LlamaForCausalLM, LlamaForQuestionAnswering, LlamaForSequenceClassification, LlamaForTokenClassification, LlamaModel, LxmertForPreTraining, LxmertForQuestionAnswering, LxmertModel, M2M100ForConditionalGeneration, M2M100Model, MBartForCausalLM, MBartForConditionalGeneration, MBartForQuestionAnswering, MBartForSequenceClassification, MBartModel, MT5ForConditionalGeneration, MT5ForQuestionAnswering, MT5ForSequenceClassification, MT5ForTokenClassification, MT5Model, MarianForCausalLM, MarianMTModel, MarianModel, MegatronBertForCausalLM, MegatronBertForMaskedLM, MegatronBertForMultipleChoice, MegatronBertForNextSentencePrediction, MegatronBertForPreTraining, MegatronBertForQuestionAnswering, MegatronBertForSequenceClassification, MegatronBertForTokenClassification, MegatronBertModel, MistralForCausalLM, MistralForSequenceClassification, MistralForTokenClassification, MistralModel, MixtralForCausalLM, MixtralForSequenceClassification, MixtralForTokenClassification, MixtralModel, MobileBertForMaskedLM, MobileBertForMultipleChoice, MobileBertForNextSentencePrediction, MobileBertForPreTraining, MobileBertForQuestionAnswering, MobileBertForSequenceClassification, MobileBertForTokenClassification, MobileBertModel, NezhaForMaskedLM, NezhaForMultipleChoice, NezhaForNextSentencePrediction, NezhaForPreTraining, NezhaForQuestionAnswering, NezhaForSequenceClassification, NezhaForTokenClassification, NezhaModel, OPTForCausalLM, OPTForQuestionAnswering, OPTForSequenceClassification, OPTModel, PLBartForCausalLM, PLBartForConditionalGeneration, PLBartForSequenceClassification, PLBartModel, PeftModelForCausalLM, PeftModelForSeq2SeqLM, PegasusForCausalLM, PegasusForConditionalGeneration, PegasusModel, Qwen2ForCausalLM, Qwen2ForSequenceClassification, Qwen2ForTokenClassification, Qwen2Model, Qwen2MoeForCausalLM, Qwen2MoeForSequenceClassification, Qwen2MoeForTokenClassification, Qwen2MoeModel, ResNetBackbone, ResNetForImageClassification, ResNetModel, RobertaForCausalLM, RobertaForMaskedLM, RobertaForMultipleChoice, RobertaForQuestionAnswering, RobertaForSequenceClassification, RobertaForTokenClassification, RobertaModel, SegformerForImageClassification, SegformerForSemanticSegmentation, SegformerModel, Speech2Text2Decoder, Speech2Text2ForCausalLM, Speech2TextForConditionalGeneration, Speech2TextModel, SwinBackbone, SwinForImageClassification, SwinForMaskedImageModeling, SwinModel, T5ForConditionalGeneration, T5ForQuestionAnswering, T5ForSequenceClassification, T5ForTokenClassification, T5Model, TrOCRDecoder, TrOCRForCausalLM, ViTForImageClassification, ViTForMaskedImageModeling, ViTModel, Wav2Vec2ForCTC, Wav2Vec2ForMaskedLM, Wav2Vec2ForPreTraining, Wav2Vec2ForSequenceClassification, Wav2Vec2Model, XGLMForCausalLM, XGLMModel)', 'google/mobilenet_v2_1.0_224 batch=8 (NotImplementedError: Model MobileNetV2ForImageClassification is not supported yet, supported models: AlbertForMaskedLM, AlbertForMultipleChoice, AlbertForPreTraining, AlbertForQuestionAnswering, AlbertForSequenceClassification, AlbertForTokenClassification, AlbertModel, AltCLIPModel, AltCLIPTextModel, AltCLIPVisionModel, BartForCausalLM, BartForConditionalGeneration, BartForQuestionAnswering, BartForSequenceClassification, BartModel, BertForMaskedLM, BertForMultipleChoice, BertForNextSentencePrediction, BertForPreTraining, BertForQuestionAnswering, BertForSequenceClassification, BertForTokenClassification, BertLMHeadModel, BertModel, BlenderbotForCausalLM, BlenderbotForConditionalGeneration, BlenderbotModel, BlenderbotSmallForCausalLM, BlenderbotSmallForConditionalGeneration, BlenderbotSmallModel, BloomForCausalLM, BloomForQuestionAnswering, BloomForSequenceClassification, BloomForTokenClassification, BloomModel, CLIPForImageClassification, CLIPModel, CLIPTextModel, CLIPTextModelWithProjection, CLIPVisionModel, CLIPVisionModelWithProjection, CohereForCausalLM, CohereModel, ConvNextBackbone, ConvNextForImageClassification, ConvNextModel, DebertaForMaskedLM, DebertaForQuestionAnswering, DebertaForSequenceClassification, DebertaForTokenClassification, DebertaModel, DebertaV2ForMaskedLM, DebertaV2ForMultipleChoice, DebertaV2ForQuestionAnswering, DebertaV2ForSequenceClassification, DebertaV2ForTokenClassification, DebertaV2Model, Dinov2Backbone, Dinov2ForImageClassification, Dinov2Model, DistilBertForMaskedLM, DistilBertForMultipleChoice, DistilBertForQuestionAnswering, DistilBertForSequenceClassification, DistilBertForTokenClassification, DistilBertModel, DonutSwinModel, ElectraForCausalLM, ElectraForMaskedLM, ElectraForMultipleChoice, ElectraForPreTraining, ElectraForQuestionAnswering, ElectraForSequenceClassification, ElectraForTokenClassification, ElectraModel, GPT2DoubleHeadsModel, GPT2ForQuestionAnswering, GPT2ForSequenceClassification, GPT2ForTokenClassification, GPT2LMHeadModel, GPT2Model, GPTJForCausalLM, GPTJForQuestionAnswering, GPTJForSequenceClassification, GPTJModel, GPTNeoForCausalLM, GPTNeoForQuestionAnswering, GPTNeoForSequenceClassification, GPTNeoForTokenClassification, GPTNeoModel, GitVisionModel, HieraBackbone, HieraForImageClassification, HieraForPreTraining, HieraModel, HubertForCTC, HubertForSequenceClassification, HubertModel, LayoutLMForMaskedLM, LayoutLMForQuestionAnswering, LayoutLMForSequenceClassification, LayoutLMForTokenClassification, LayoutLMModel, LlamaForCausalLM, LlamaForQuestionAnswering, LlamaForSequenceClassification, LlamaForTokenClassification, LlamaModel, LxmertForPreTraining, LxmertForQuestionAnswering, LxmertModel, M2M100ForConditionalGeneration, M2M100Model, MBartForCausalLM, MBartForConditionalGeneration, MBartForQuestionAnswering, MBartForSequenceClassification, MBartModel, MT5ForConditionalGeneration, MT5ForQuestionAnswering, MT5ForSequenceClassification, MT5ForTokenClassification, MT5Model, MarianForCausalLM, MarianMTModel, MarianModel, MegatronBertForCausalLM, MegatronBertForMaskedLM, MegatronBertForMultipleChoice, MegatronBertForNextSentencePrediction, MegatronBertForPreTraining, MegatronBertForQuestionAnswering, MegatronBertForSequenceClassification, MegatronBertForTokenClassification, MegatronBertModel, MistralForCausalLM, MistralForSequenceClassification, MistralForTokenClassification, MistralModel, MixtralForCausalLM, MixtralForSequenceClassification, MixtralForTokenClassification, MixtralModel, MobileBertForMaskedLM, MobileBertForMultipleChoice, MobileBertForNextSentencePrediction, MobileBertForPreTraining, MobileBertForQuestionAnswering, MobileBertForSequenceClassification, MobileBertForTokenClassification, MobileBertModel, NezhaForMaskedLM, NezhaForMultipleChoice, NezhaForNextSentencePrediction, NezhaForPreTraining, NezhaForQuestionAnswering, NezhaForSequenceClassification, NezhaForTokenClassification, NezhaModel, OPTForCausalLM, OPTForQuestionAnswering, OPTForSequenceClassification, OPTModel, PLBartForCausalLM, PLBartForConditionalGeneration, PLBartForSequenceClassification, PLBartModel, PeftModelForCausalLM, PeftModelForSeq2SeqLM, PegasusForCausalLM, PegasusForConditionalGeneration, PegasusModel, Qwen2ForCausalLM, Qwen2ForSequenceClassification, Qwen2ForTokenClassification, Qwen2Model, Qwen2MoeForCausalLM, Qwen2MoeForSequenceClassification, Qwen2MoeForTokenClassification, Qwen2MoeModel, ResNetBackbone, ResNetForImageClassification, ResNetModel, RobertaForCausalLM, RobertaForMaskedLM, RobertaForMultipleChoice, RobertaForQuestionAnswering, RobertaForSequenceClassification, RobertaForTokenClassification, RobertaModel, SegformerForImageClassification, SegformerForSemanticSegmentation, SegformerModel, Speech2Text2Decoder, Speech2Text2ForCausalLM, Speech2TextForConditionalGeneration, Speech2TextModel, SwinBackbone, SwinForImageClassification, SwinForMaskedImageModeling, SwinModel, T5ForConditionalGeneration, T5ForQuestionAnswering, T5ForSequenceClassification, T5ForTokenClassification, T5Model, TrOCRDecoder, TrOCRForCausalLM, ViTForImageClassification, ViTForMaskedImageModeling, ViTModel, Wav2Vec2ForCTC, Wav2Vec2ForMaskedLM, Wav2Vec2ForPreTraining, Wav2Vec2ForSequenceClassification, Wav2Vec2Model, XGLMForCausalLM, XGLMModel)', 'google/mobilenet_v2_1.0_224 batch=16 (NotImplementedError: Model MobileNetV2ForImageClassification is not supported yet, supported models: AlbertForMaskedLM, AlbertForMultipleChoice, AlbertForPreTraining, AlbertForQuestionAnswering, AlbertForSequenceClassification, AlbertForTokenClassification, AlbertModel, AltCLIPModel, AltCLIPTextModel, AltCLIPVisionModel, BartForCausalLM, BartForConditionalGeneration, BartForQuestionAnswering, BartForSequenceClassification, BartModel, BertForMaskedLM, BertForMultipleChoice, BertForNextSentencePrediction, BertForPreTraining, BertForQuestionAnswering, BertForSequenceClassification, BertForTokenClassification, BertLMHeadModel, BertModel, BlenderbotForCausalLM, BlenderbotForConditionalGeneration, BlenderbotModel, BlenderbotSmallForCausalLM, BlenderbotSmallForConditionalGeneration, BlenderbotSmallModel, BloomForCausalLM, BloomForQuestionAnswering, BloomForSequenceClassification, BloomForTokenClassification, BloomModel, CLIPForImageClassification, CLIPModel, CLIPTextModel, CLIPTextModelWithProjection, CLIPVisionModel, CLIPVisionModelWithProjection, CohereForCausalLM, CohereModel, ConvNextBackbone, ConvNextForImageClassification, ConvNextModel, DebertaForMaskedLM, DebertaForQuestionAnswering, DebertaForSequenceClassification, DebertaForTokenClassification, DebertaModel, DebertaV2ForMaskedLM, DebertaV2ForMultipleChoice, DebertaV2ForQuestionAnswering, DebertaV2ForSequenceClassification, DebertaV2ForTokenClassification, DebertaV2Model, Dinov2Backbone, Dinov2ForImageClassification, Dinov2Model, DistilBertForMaskedLM, DistilBertForMultipleChoice, DistilBertForQuestionAnswering, DistilBertForSequenceClassification, DistilBertForTokenClassification, DistilBertModel, DonutSwinModel, ElectraForCausalLM, ElectraForMaskedLM, ElectraForMultipleChoice, ElectraForPreTraining, ElectraForQuestionAnswering, ElectraForSequenceClassification, ElectraForTokenClassification, ElectraModel, GPT2DoubleHeadsModel, GPT2ForQuestionAnswering, GPT2ForSequenceClassification, GPT2ForTokenClassification, GPT2LMHeadModel, GPT2Model, GPTJForCausalLM, GPTJForQuestionAnswering, GPTJForSequenceClassification, GPTJModel, GPTNeoForCausalLM, GPTNeoForQuestionAnswering, GPTNeoForSequenceClassification, GPTNeoForTokenClassification, GPTNeoModel, GitVisionModel, HieraBackbone, HieraForImageClassification, HieraForPreTraining, HieraModel, HubertForCTC, HubertForSequenceClassification, HubertModel, LayoutLMForMaskedLM, LayoutLMForQuestionAnswering, LayoutLMForSequenceClassification, LayoutLMForTokenClassification, LayoutLMModel, LlamaForCausalLM, LlamaForQuestionAnswering, LlamaForSequenceClassification, LlamaForTokenClassification, LlamaModel, LxmertForPreTraining, LxmertForQuestionAnswering, LxmertModel, M2M100ForConditionalGeneration, M2M100Model, MBartForCausalLM, MBartForConditionalGeneration, MBartForQuestionAnswering, MBartForSequenceClassification, MBartModel, MT5ForConditionalGeneration, MT5ForQuestionAnswering, MT5ForSequenceClassification, MT5ForTokenClassification, MT5Model, MarianForCausalLM, MarianMTModel, MarianModel, MegatronBertForCausalLM, MegatronBertForMaskedLM, MegatronBertForMultipleChoice, MegatronBertForNextSentencePrediction, MegatronBertForPreTraining, MegatronBertForQuestionAnswering, MegatronBertForSequenceClassification, MegatronBertForTokenClassification, MegatronBertModel, MistralForCausalLM, MistralForSequenceClassification, MistralForTokenClassification, MistralModel, MixtralForCausalLM, MixtralForSequenceClassification, MixtralForTokenClassification, MixtralModel, MobileBertForMaskedLM, MobileBertForMultipleChoice, MobileBertForNextSentencePrediction, MobileBertForPreTraining, MobileBertForQuestionAnswering, MobileBertForSequenceClassification, MobileBertForTokenClassification, MobileBertModel, NezhaForMaskedLM, NezhaForMultipleChoice, NezhaForNextSentencePrediction, NezhaForPreTraining, NezhaForQuestionAnswering, NezhaForSequenceClassification, NezhaForTokenClassification, NezhaModel, OPTForCausalLM, OPTForQuestionAnswering, OPTForSequenceClassification, OPTModel, PLBartForCausalLM, PLBartForConditionalGeneration, PLBartForSequenceClassification, PLBartModel, PeftModelForCausalLM, PeftModelForSeq2SeqLM, PegasusForCausalLM, PegasusForConditionalGeneration, PegasusModel, Qwen2ForCausalLM, Qwen2ForSequenceClassification, Qwen2ForTokenClassification, Qwen2Model, Qwen2MoeForCausalLM, Qwen2MoeForSequenceClassification, Qwen2MoeForTokenClassification, Qwen2MoeModel, ResNetBackbone, ResNetForImageClassification, ResNetModel, RobertaForCausalLM, RobertaForMaskedLM, RobertaForMultipleChoice, RobertaForQuestionAnswering, RobertaForSequenceClassification, RobertaForTokenClassification, RobertaModel, SegformerForImageClassification, SegformerForSemanticSegmentation, SegformerModel, Speech2Text2Decoder, Speech2Text2ForCausalLM, Speech2TextForConditionalGeneration, Speech2TextModel, SwinBackbone, SwinForImageClassification, SwinForMaskedImageModeling, SwinModel, T5ForConditionalGeneration, T5ForQuestionAnswering, T5ForSequenceClassification, T5ForTokenClassification, T5Model, TrOCRDecoder, TrOCRForCausalLM, ViTForImageClassification, ViTForMaskedImageModeling, ViTModel, Wav2Vec2ForCTC, Wav2Vec2ForMaskedLM, Wav2Vec2ForPreTraining, Wav2Vec2ForSequenceClassification, Wav2Vec2Model, XGLMForCausalLM, XGLMModel)', 'google/mobilenet_v2_1.0_224 batch=32 (NotImplementedError: Model MobileNetV2ForImageClassification is not supported yet, supported models: AlbertForMaskedLM, AlbertForMultipleChoice, AlbertForPreTraining, AlbertForQuestionAnswering, AlbertForSequenceClassification, AlbertForTokenClassification, AlbertModel, AltCLIPModel, AltCLIPTextModel, AltCLIPVisionModel, BartForCausalLM, BartForConditionalGeneration, BartForQuestionAnswering, BartForSequenceClassification, BartModel, BertForMaskedLM, BertForMultipleChoice, BertForNextSentencePrediction, BertForPreTraining, BertForQuestionAnswering, BertForSequenceClassification, BertForTokenClassification, BertLMHeadModel, BertModel, BlenderbotForCausalLM, BlenderbotForConditionalGeneration, BlenderbotModel, BlenderbotSmallForCausalLM, BlenderbotSmallForConditionalGeneration, BlenderbotSmallModel, BloomForCausalLM, BloomForQuestionAnswering, BloomForSequenceClassification, BloomForTokenClassification, BloomModel, CLIPForImageClassification, CLIPModel, CLIPTextModel, CLIPTextModelWithProjection, CLIPVisionModel, CLIPVisionModelWithProjection, CohereForCausalLM, CohereModel, ConvNextBackbone, ConvNextForImageClassification, ConvNextModel, DebertaForMaskedLM, DebertaForQuestionAnswering, DebertaForSequenceClassification, DebertaForTokenClassification, DebertaModel, DebertaV2ForMaskedLM, DebertaV2ForMultipleChoice, DebertaV2ForQuestionAnswering, DebertaV2ForSequenceClassification, DebertaV2ForTokenClassification, DebertaV2Model, Dinov2Backbone, Dinov2ForImageClassification, Dinov2Model, DistilBertForMaskedLM, DistilBertForMultipleChoice, DistilBertForQuestionAnswering, DistilBertForSequenceClassification, DistilBertForTokenClassification, DistilBertModel, DonutSwinModel, ElectraForCausalLM, ElectraForMaskedLM, ElectraForMultipleChoice, ElectraForPreTraining, ElectraForQuestionAnswering, ElectraForSequenceClassification, ElectraForTokenClassification, ElectraModel, GPT2DoubleHeadsModel, GPT2ForQuestionAnswering, GPT2ForSequenceClassification, GPT2ForTokenClassification, GPT2LMHeadModel, GPT2Model, GPTJForCausalLM, GPTJForQuestionAnswering, GPTJForSequenceClassification, GPTJModel, GPTNeoForCausalLM, GPTNeoForQuestionAnswering, GPTNeoForSequenceClassification, GPTNeoForTokenClassification, GPTNeoModel, GitVisionModel, HieraBackbone, HieraForImageClassification, HieraForPreTraining, HieraModel, HubertForCTC, HubertForSequenceClassification, HubertModel, LayoutLMForMaskedLM, LayoutLMForQuestionAnswering, LayoutLMForSequenceClassification, LayoutLMForTokenClassification, LayoutLMModel, LlamaForCausalLM, LlamaForQuestionAnswering, LlamaForSequenceClassification, LlamaForTokenClassification, LlamaModel, LxmertForPreTraining, LxmertForQuestionAnswering, LxmertModel, M2M100ForConditionalGeneration, M2M100Model, MBartForCausalLM, MBartForConditionalGeneration, MBartForQuestionAnswering, MBartForSequenceClassification, MBartModel, MT5ForConditionalGeneration, MT5ForQuestionAnswering, MT5ForSequenceClassification, MT5ForTokenClassification, MT5Model, MarianForCausalLM, MarianMTModel, MarianModel, MegatronBertForCausalLM, MegatronBertForMaskedLM, MegatronBertForMultipleChoice, MegatronBertForNextSentencePrediction, MegatronBertForPreTraining, MegatronBertForQuestionAnswering, MegatronBertForSequenceClassification, MegatronBertForTokenClassification, MegatronBertModel, MistralForCausalLM, MistralForSequenceClassification, MistralForTokenClassification, MistralModel, MixtralForCausalLM, MixtralForSequenceClassification, MixtralForTokenClassification, MixtralModel, MobileBertForMaskedLM, MobileBertForMultipleChoice, MobileBertForNextSentencePrediction, MobileBertForPreTraining, MobileBertForQuestionAnswering, MobileBertForSequenceClassification, MobileBertForTokenClassification, MobileBertModel, NezhaForMaskedLM, NezhaForMultipleChoice, NezhaForNextSentencePrediction, NezhaForPreTraining, NezhaForQuestionAnswering, NezhaForSequenceClassification, NezhaForTokenClassification, NezhaModel, OPTForCausalLM, OPTForQuestionAnswering, OPTForSequenceClassification, OPTModel, PLBartForCausalLM, PLBartForConditionalGeneration, PLBartForSequenceClassification, PLBartModel, PeftModelForCausalLM, PeftModelForSeq2SeqLM, PegasusForCausalLM, PegasusForConditionalGeneration, PegasusModel, Qwen2ForCausalLM, Qwen2ForSequenceClassification, Qwen2ForTokenClassification, Qwen2Model, Qwen2MoeForCausalLM, Qwen2MoeForSequenceClassification, Qwen2MoeForTokenClassification, Qwen2MoeModel, ResNetBackbone, ResNetForImageClassification, ResNetModel, RobertaForCausalLM, RobertaForMaskedLM, RobertaForMultipleChoice, RobertaForQuestionAnswering, RobertaForSequenceClassification, RobertaForTokenClassification, RobertaModel, SegformerForImageClassification, SegformerForSemanticSegmentation, SegformerModel, Speech2Text2Decoder, Speech2Text2ForCausalLM, Speech2TextForConditionalGeneration, Speech2TextModel, SwinBackbone, SwinForImageClassification, SwinForMaskedImageModeling, SwinModel, T5ForConditionalGeneration, T5ForQuestionAnswering, T5ForSequenceClassification, T5ForTokenClassification, T5Model, TrOCRDecoder, TrOCRForCausalLM, ViTForImageClassification, ViTForMaskedImageModeling, ViTModel, Wav2Vec2ForCTC, Wav2Vec2ForMaskedLM, Wav2Vec2ForPreTraining, Wav2Vec2ForSequenceClassification, Wav2Vec2Model, XGLMForCausalLM, XGLMModel)', 'google/mobilenet_v2_1.0_224 batch=64 (NotImplementedError: Model MobileNetV2ForImageClassification is not supported yet, supported models: AlbertForMaskedLM, AlbertForMultipleChoice, AlbertForPreTraining, AlbertForQuestionAnswering, AlbertForSequenceClassification, AlbertForTokenClassification, AlbertModel, AltCLIPModel, AltCLIPTextModel, AltCLIPVisionModel, BartForCausalLM, BartForConditionalGeneration, BartForQuestionAnswering, BartForSequenceClassification, BartModel, BertForMaskedLM, BertForMultipleChoice, BertForNextSentencePrediction, BertForPreTraining, BertForQuestionAnswering, BertForSequenceClassification, BertForTokenClassification, BertLMHeadModel, BertModel, BlenderbotForCausalLM, BlenderbotForConditionalGeneration, BlenderbotModel, BlenderbotSmallForCausalLM, BlenderbotSmallForConditionalGeneration, BlenderbotSmallModel, BloomForCausalLM, BloomForQuestionAnswering, BloomForSequenceClassification, BloomForTokenClassification, BloomModel, CLIPForImageClassification, CLIPModel, CLIPTextModel, CLIPTextModelWithProjection, CLIPVisionModel, CLIPVisionModelWithProjection, CohereForCausalLM, CohereModel, ConvNextBackbone, ConvNextForImageClassification, ConvNextModel, DebertaForMaskedLM, DebertaForQuestionAnswering, DebertaForSequenceClassification, DebertaForTokenClassification, DebertaModel, DebertaV2ForMaskedLM, DebertaV2ForMultipleChoice, DebertaV2ForQuestionAnswering, DebertaV2ForSequenceClassification, DebertaV2ForTokenClassification, DebertaV2Model, Dinov2Backbone, Dinov2ForImageClassification, Dinov2Model, DistilBertForMaskedLM, DistilBertForMultipleChoice, DistilBertForQuestionAnswering, DistilBertForSequenceClassification, DistilBertForTokenClassification, DistilBertModel, DonutSwinModel, ElectraForCausalLM, ElectraForMaskedLM, ElectraForMultipleChoice, ElectraForPreTraining, ElectraForQuestionAnswering, ElectraForSequenceClassification, ElectraForTokenClassification, ElectraModel, GPT2DoubleHeadsModel, GPT2ForQuestionAnswering, GPT2ForSequenceClassification, GPT2ForTokenClassification, GPT2LMHeadModel, GPT2Model, GPTJForCausalLM, GPTJForQuestionAnswering, GPTJForSequenceClassification, GPTJModel, GPTNeoForCausalLM, GPTNeoForQuestionAnswering, GPTNeoForSequenceClassification, GPTNeoForTokenClassification, GPTNeoModel, GitVisionModel, HieraBackbone, HieraForImageClassification, HieraForPreTraining, HieraModel, HubertForCTC, HubertForSequenceClassification, HubertModel, LayoutLMForMaskedLM, LayoutLMForQuestionAnswering, LayoutLMForSequenceClassification, LayoutLMForTokenClassification, LayoutLMModel, LlamaForCausalLM, LlamaForQuestionAnswering, LlamaForSequenceClassification, LlamaForTokenClassification, LlamaModel, LxmertForPreTraining, LxmertForQuestionAnswering, LxmertModel, M2M100ForConditionalGeneration, M2M100Model, MBartForCausalLM, MBartForConditionalGeneration, MBartForQuestionAnswering, MBartForSequenceClassification, MBartModel, MT5ForConditionalGeneration, MT5ForQuestionAnswering, MT5ForSequenceClassification, MT5ForTokenClassification, MT5Model, MarianForCausalLM, MarianMTModel, MarianModel, MegatronBertForCausalLM, MegatronBertForMaskedLM, MegatronBertForMultipleChoice, MegatronBertForNextSentencePrediction, MegatronBertForPreTraining, MegatronBertForQuestionAnswering, MegatronBertForSequenceClassification, MegatronBertForTokenClassification, MegatronBertModel, MistralForCausalLM, MistralForSequenceClassification, MistralForTokenClassification, MistralModel, MixtralForCausalLM, MixtralForSequenceClassification, MixtralForTokenClassification, MixtralModel, MobileBertForMaskedLM, MobileBertForMultipleChoice, MobileBertForNextSentencePrediction, MobileBertForPreTraining, MobileBertForQuestionAnswering, MobileBertForSequenceClassification, MobileBertForTokenClassification, MobileBertModel, NezhaForMaskedLM, NezhaForMultipleChoice, NezhaForNextSentencePrediction, NezhaForPreTraining, NezhaForQuestionAnswering, NezhaForSequenceClassification, NezhaForTokenClassification, NezhaModel, OPTForCausalLM, OPTForQuestionAnswering, OPTForSequenceClassification, OPTModel, PLBartForCausalLM, PLBartForConditionalGeneration, PLBartForSequenceClassification, PLBartModel, PeftModelForCausalLM, PeftModelForSeq2SeqLM, PegasusForCausalLM, PegasusForConditionalGeneration, PegasusModel, Qwen2ForCausalLM, Qwen2ForSequenceClassification, Qwen2ForTokenClassification, Qwen2Model, Qwen2MoeForCausalLM, Qwen2MoeForSequenceClassification, Qwen2MoeForTokenClassification, Qwen2MoeModel, ResNetBackbone, ResNetForImageClassification, ResNetModel, RobertaForCausalLM, RobertaForMaskedLM, RobertaForMultipleChoice, RobertaForQuestionAnswering, RobertaForSequenceClassification, RobertaForTokenClassification, RobertaModel, SegformerForImageClassification, SegformerForSemanticSegmentation, SegformerModel, Speech2Text2Decoder, Speech2Text2ForCausalLM, Speech2TextForConditionalGeneration, Speech2TextModel, SwinBackbone, SwinForImageClassification, SwinForMaskedImageModeling, SwinModel, T5ForConditionalGeneration, T5ForQuestionAnswering, T5ForSequenceClassification, T5ForTokenClassification, T5Model, TrOCRDecoder, TrOCRForCausalLM, ViTForImageClassification, ViTForMaskedImageModeling, ViTModel, Wav2Vec2ForCTC, Wav2Vec2ForMaskedLM, Wav2Vec2ForPreTraining, Wav2Vec2ForSequenceClassification, Wav2Vec2Model, XGLMForCausalLM, XGLMModel)', 'google/mobilenet_v2_1.0_224 batch=128 (NotImplementedError: Model MobileNetV2ForImageClassification is not supported yet, supported models: AlbertForMaskedLM, AlbertForMultipleChoice, AlbertForPreTraining, AlbertForQuestionAnswering, AlbertForSequenceClassification, AlbertForTokenClassification, AlbertModel, AltCLIPModel, AltCLIPTextModel, AltCLIPVisionModel, BartForCausalLM, BartForConditionalGeneration, BartForQuestionAnswering, BartForSequenceClassification, BartModel, BertForMaskedLM, BertForMultipleChoice, BertForNextSentencePrediction, BertForPreTraining, BertForQuestionAnswering, BertForSequenceClassification, BertForTokenClassification, BertLMHeadModel, BertModel, BlenderbotForCausalLM, BlenderbotForConditionalGeneration, BlenderbotModel, BlenderbotSmallForCausalLM, BlenderbotSmallForConditionalGeneration, BlenderbotSmallModel, BloomForCausalLM, BloomForQuestionAnswering, BloomForSequenceClassification, BloomForTokenClassification, BloomModel, CLIPForImageClassification, CLIPModel, CLIPTextModel, CLIPTextModelWithProjection, CLIPVisionModel, CLIPVisionModelWithProjection, CohereForCausalLM, CohereModel, ConvNextBackbone, ConvNextForImageClassification, ConvNextModel, DebertaForMaskedLM, DebertaForQuestionAnswering, DebertaForSequenceClassification, DebertaForTokenClassification, DebertaModel, DebertaV2ForMaskedLM, DebertaV2ForMultipleChoice, DebertaV2ForQuestionAnswering, DebertaV2ForSequenceClassification, DebertaV2ForTokenClassification, DebertaV2Model, Dinov2Backbone, Dinov2ForImageClassification, Dinov2Model, DistilBertForMaskedLM, DistilBertForMultipleChoice, DistilBertForQuestionAnswering, DistilBertForSequenceClassification, DistilBertForTokenClassification, DistilBertModel, DonutSwinModel, ElectraForCausalLM, ElectraForMaskedLM, ElectraForMultipleChoice, ElectraForPreTraining, ElectraForQuestionAnswering, ElectraForSequenceClassification, ElectraForTokenClassification, ElectraModel, GPT2DoubleHeadsModel, GPT2ForQuestionAnswering, GPT2ForSequenceClassification, GPT2ForTokenClassification, GPT2LMHeadModel, GPT2Model, GPTJForCausalLM, GPTJForQuestionAnswering, GPTJForSequenceClassification, GPTJModel, GPTNeoForCausalLM, GPTNeoForQuestionAnswering, GPTNeoForSequenceClassification, GPTNeoForTokenClassification, GPTNeoModel, GitVisionModel, HieraBackbone, HieraForImageClassification, HieraForPreTraining, HieraModel, HubertForCTC, HubertForSequenceClassification, HubertModel, LayoutLMForMaskedLM, LayoutLMForQuestionAnswering, LayoutLMForSequenceClassification, LayoutLMForTokenClassification, LayoutLMModel, LlamaForCausalLM, LlamaForQuestionAnswering, LlamaForSequenceClassification, LlamaForTokenClassification, LlamaModel, LxmertForPreTraining, LxmertForQuestionAnswering, LxmertModel, M2M100ForConditionalGeneration, M2M100Model, MBartForCausalLM, MBartForConditionalGeneration, MBartForQuestionAnswering, MBartForSequenceClassification, MBartModel, MT5ForConditionalGeneration, MT5ForQuestionAnswering, MT5ForSequenceClassification, MT5ForTokenClassification, MT5Model, MarianForCausalLM, MarianMTModel, MarianModel, MegatronBertForCausalLM, MegatronBertForMaskedLM, MegatronBertForMultipleChoice, MegatronBertForNextSentencePrediction, MegatronBertForPreTraining, MegatronBertForQuestionAnswering, MegatronBertForSequenceClassification, MegatronBertForTokenClassification, MegatronBertModel, MistralForCausalLM, MistralForSequenceClassification, MistralForTokenClassification, MistralModel, MixtralForCausalLM, MixtralForSequenceClassification, MixtralForTokenClassification, MixtralModel, MobileBertForMaskedLM, MobileBertForMultipleChoice, MobileBertForNextSentencePrediction, MobileBertForPreTraining, MobileBertForQuestionAnswering, MobileBertForSequenceClassification, MobileBertForTokenClassification, MobileBertModel, NezhaForMaskedLM, NezhaForMultipleChoice, NezhaForNextSentencePrediction, NezhaForPreTraining, NezhaForQuestionAnswering, NezhaForSequenceClassification, NezhaForTokenClassification, NezhaModel, OPTForCausalLM, OPTForQuestionAnswering, OPTForSequenceClassification, OPTModel, PLBartForCausalLM, PLBartForConditionalGeneration, PLBartForSequenceClassification, PLBartModel, PeftModelForCausalLM, PeftModelForSeq2SeqLM, PegasusForCausalLM, PegasusForConditionalGeneration, PegasusModel, Qwen2ForCausalLM, Qwen2ForSequenceClassification, Qwen2ForTokenClassification, Qwen2Model, Qwen2MoeForCausalLM, Qwen2MoeForSequenceClassification, Qwen2MoeForTokenClassification, Qwen2MoeModel, ResNetBackbone, ResNetForImageClassification, ResNetModel, RobertaForCausalLM, RobertaForMaskedLM, RobertaForMultipleChoice, RobertaForQuestionAnswering, RobertaForSequenceClassification, RobertaForTokenClassification, RobertaModel, SegformerForImageClassification, SegformerForSemanticSegmentation, SegformerModel, Speech2Text2Decoder, Speech2Text2ForCausalLM, Speech2TextForConditionalGeneration, Speech2TextModel, SwinBackbone, SwinForImageClassification, SwinForMaskedImageModeling, SwinModel, T5ForConditionalGeneration, T5ForQuestionAnswering, T5ForSequenceClassification, T5ForTokenClassification, T5Model, TrOCRDecoder, TrOCRForCausalLM, ViTForImageClassification, ViTForMaskedImageModeling, ViTModel, Wav2Vec2ForCTC, Wav2Vec2ForMaskedLM, Wav2Vec2ForPreTraining, Wav2Vec2ForSequenceClassification, Wav2Vec2Model, XGLMForCausalLM, XGLMModel)']

## 6. 2라운드 대조 (schema v7)

오차 = (예측 − 실측) ÷ 실측. 처리량 오차는 **측정 기준(`measured_basis`)** 에 따른다: `single` = 2라운드 그 외 조건(A, 측정 5회 중앙값), `steady` = C 를 잰 대표 조건. 2라운드의 처리량 오차는 single 기준이다 — 1라운드에서 C/A ≈ 1 을 확인했기 때문 (대표 조건 C/A 는 `analyze` 의 `representative_ca.md`). p90 오차는 기록만 하고 요약 판정에 쓰지 않는다 (예측기가 `p90_status=diagnostic_uncalibrated` 로 표시).
지연은 배치 하나의 처리 시간이다. 요청이 대기열에서 기다리는 시간은 포함하지 않는다.

### 6.1 generate — 요청 지연·prefill·decode 상세

| model | batch | 기준 | 예측 지연 | 실측 지연 | 지연 오차 | prefill 예측/실측 | prefill 오차 | decode 예측/실측 | decode 오차 | TPOT 오차 | 처리량 오차 | 비고 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=128] | 1 | single | 3551.2 | 3093.2 | +14.8% | 30.4/24.3 | +25.0% | 3520.9/3068.9 | +14.7% | +14.7% | -12.9% |  |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=128] | 8 | single | 4288.7 | 3228.5 | +32.8% | 75.6/58.9 | +28.4% | 4213.0/3169.3 | +32.9% | +32.9% | -24.7% |  |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=128] | 16 | single | 4112.9 | 3326.8 | +23.6% | 145.6/134.6 | +8.2% | 3967.3/3191.9 | +24.3% | +24.3% | -19.1% |  |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=128] | 32 | single | 4757.6 | 3866.1 | +23.1% | 299.7/271.8 | +10.3% | 4457.9/3591.9 | +24.1% | +24.1% | -18.7% |  |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=128] | 64 | single | 6005.6 | 5984.6 | +0.4% | 698.5/612.7 | +14.0% | 5307.1/5367.7 | -1.1% | -1.1% | -0.3% |  |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=128] | 128 | single | 8769.2 | 10182.7 | -13.9% | 1456.3/1305.0 | +11.6% | 7312.9/8874.8 | -17.6% | -17.6% | +16.1% |  |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=256] | 1 | single | 3547.1 | 3169.9 | +11.9% | 35.2/25.5 | +37.9% | 3511.9/3144.2 | +11.7% | +11.7% | -10.6% |  |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=256] | 8 | single | 4401.0 | 3354.4 | +31.2% | 148.3/135.3 | +9.6% | 4252.7/3217.3 | +32.2% | +32.2% | -23.8% |  |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=256] | 16 | single | 4534.1 | 3529.7 | +28.5% | 320.0/272.1 | +17.6% | 4214.1/3260.0 | +29.3% | +29.3% | -22.2% |  |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=256] | 32 | steady | 5716.4 | 5110.1 | +11.9% | 739.3/615.0 | +20.2% | 4977.1/4494.8 | +10.7% | +10.7% | -10.6% |  |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=256] | 64 | single | 7990.4 | 8761.6 | -8.8% | 1522.6/1311.4 | +16.1% | 6467.8/7449.9 | -13.2% | -13.2% | +9.7% |  |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=256] | 128 | single | 12975.4 | 15271.4 | -15.0% | 3054.3/2592.9 | +17.8% | 9921.0/12673.8 | -21.7% | -21.7% | +17.7% |  |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=512] | 1 | single | 3545.1 | 3130.2 | +13.3% | 43.6/30.4 | +43.5% | 3501.5/3099.5 | +13.0% | +13.0% | -11.7% |  |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=512] | 8 | single | 4745.9 | 3473.7 | +36.6% | 365.9/272.0 | +34.5% | 4380.0/3198.0 | +37.0% | +37.0% | -26.8% |  |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=512] | 16 | single | 5559.1 | 4635.3 | +19.9% | 808.6/618.4 | +30.8% | 4750.5/4016.3 | +18.3% | +18.3% | -16.6% |  |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=512] | 32 | single | 7767.7 | 7929.3 | -2.0% | 1658.3/1312.9 | +26.3% | 6109.4/6615.5 | -7.7% | -7.7% | +2.1% |  |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=512] | 64 | single | 12099.2 | 13993.8 | -13.5% | 3331.9/2655.3 | +25.5% | 8767.2/11335.1 | -22.7% | -22.7% | +15.7% |  |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=512] | 128 | single | 22092.0 | 25712.6 | -14.1% | 7217.7/5322.5 | +35.6% | 14874.2/20402.9 | -27.1% | -27.1% | +16.4% |  |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=128] | 1 | single | 7090.8 | 6072.2 | +16.8% | 30.4/24.1 | +26.0% | 7060.4/6048.1 | +16.7% | +16.7% | -14.4% |  |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=128] | 8 | single | 8574.7 | 6323.8 | +35.6% | 75.6/60.0 | +26.0% | 8499.1/6263.9 | +35.7% | +35.7% | -26.3% |  |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=128] | 16 | single | 8359.2 | 6508.9 | +28.4% | 145.6/131.4 | +10.8% | 8213.6/6378.1 | +28.8% | +28.8% | -22.1% |  |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=128] | 32 | single | 9771.8 | 8390.2 | +16.5% | 299.7/271.0 | +10.6% | 9472.1/8123.8 | +16.6% | +16.6% | -14.1% |  |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=128] | 64 | single | 12519.8 | 13283.7 | -5.8% | 698.5/595.1 | +17.4% | 11821.2/12687.2 | -6.8% | -6.8% | +6.1% |  |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=128] | 128 | single | 18758.1 | 23086.9 | -18.7% | 1456.3/1316.8 | +10.6% | 17301.8/21768.2 | -20.5% | -20.5% | +23.1% |  |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=256] | 1 | single | 7077.6 | 6221.6 | +13.8% | 35.2/25.2 | +39.6% | 7042.4/6196.0 | +13.7% | +13.7% | -12.1% |  |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=256] | 8 | single | 8727.1 | 6553.7 | +33.2% | 148.3/134.8 | +10.0% | 8578.8/6418.0 | +33.7% | +33.7% | -24.9% |  |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=256] | 16 | single | 9029.2 | 7137.1 | +26.5% | 320.0/272.7 | +17.4% | 8709.2/6861.8 | +26.9% | +26.9% | -21.0% |  |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=256] | 32 | single | 11253.9 | 10738.4 | +4.8% | 739.3/618.7 | +19.5% | 10514.6/10120.0 | +3.9% | +3.9% | -4.6% |  |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=256] | 64 | single | 15674.3 | 18310.6 | -14.4% | 1522.6/1323.4 | +15.1% | 14151.7/16986.9 | -16.7% | -16.7% | +16.8% |  |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=256] | 128 | single | 25592.9 | 32182.7 | -20.5% | 3054.3/2666.4 | +14.5% | 22538.6/29509.6 | -23.6% | -23.6% | +25.7% |  |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=512] | 1 | single | 7080.5 | 6117.1 | +15.7% | 43.6/30.6 | +42.4% | 7036.8/6086.5 | +15.6% | +15.6% | -13.6% |  |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=512] | 8 | single | 9297.9 | 6671.1 | +39.4% | 365.9/270.4 | +35.3% | 8932.0/6400.8 | +39.5% | +39.5% | -28.3% |  |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=512] | 16 | single | 10681.9 | 9218.8 | +15.9% | 808.6/618.3 | +30.8% | 9873.3/8599.7 | +14.8% | +14.8% | -13.7% |  |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=512] | 32 | single | 14637.8 | 15687.1 | -6.7% | 1658.3/1327.4 | +24.9% | 12979.5/14359.4 | -9.6% | -9.6% | +7.2% |  |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=512] | 64 | single | 22056.0 | 27323.1 | -19.3% | 3331.9/2644.7 | +26.0% | 18724.1/24657.8 | -24.1% | -24.1% | +23.9% |  |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=512] | 128 | single | 39165.0 | 50518.4 | -22.5% | 7217.7/5369.8 | +34.4% | 31947.1/45128.9 | -29.2% | -29.2% | +29.0% |  |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=128] | 1 | single | 14150.4 | 12431.8 | +13.8% | 30.4/24.7 | +22.9% | 14120.0/12407.1 | +13.8% | +13.8% | -12.1% |  |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=128] | 8 | single | 17314.8 | 12890.1 | +34.3% | 75.6/59.7 | +26.7% | 17239.2/12830.0 | +34.4% | +34.4% | -25.6% |  |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=128] | 16 | single | 17641.0 | 14226.5 | +24.0% | 145.6/132.7 | +9.7% | 17495.4/14093.2 | +24.1% | +24.1% | -19.4% |  |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=128] | 32 | single | 21464.1 | 20593.6 | +4.2% | 299.7/266.6 | +12.4% | 21164.4/20325.0 | +4.1% | +4.1% | -4.1% |  |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=128] | 64 | single | 29035.6 | 34506.9 | -15.9% | 698.5/613.7 | +13.8% | 28337.1/33889.7 | -16.4% | -16.4% | +18.8% |  |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=128] | 128 | single | 46358.8 | 60773.9 | -23.7% | 1456.3/1317.8 | +10.5% | 44902.5/59453.9 | -24.5% | -24.5% | +31.1% |  |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=256] | 1 | single | 14142.0 | 12158.6 | +16.3% | 35.2/24.7 | +42.5% | 14106.8/12134.0 | +16.3% | +16.3% | -14.0% |  |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=256] | 8 | single | 17693.1 | 12798.0 | +38.2% | 148.3/133.9 | +10.7% | 17544.8/12663.8 | +38.5% | +38.5% | -27.7% |  |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=256] | 16 | single | 18938.6 | 15753.2 | +20.2% | 320.0/274.1 | +16.7% | 18618.6/15481.7 | +20.3% | +20.3% | -16.8% |  |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=256] | 32 | single | 24278.8 | 25131.7 | -3.4% | 739.3/617.5 | +19.7% | 23539.4/24513.9 | -4.0% | -4.0% | +3.5% |  |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=256] | 64 | single | 34463.0 | 43059.7 | -20.0% | 1522.6/1320.0 | +15.3% | 32940.4/41737.6 | -21.1% | -21.1% | +24.9% |  |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=256] | 128 | single | 57649.0 | 77870.5 | -26.0% | 3054.3/2658.4 | +14.9% | 54594.6/75210.0 | -27.4% | -27.4% | +35.1% |  |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=512] | 1 | single | 14170.3 | 12568.5 | +12.7% | 43.6/30.6 | +42.4% | 14126.6/12537.6 | +12.7% | +12.7% | -11.3% |  |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=512] | 8 | single | 18816.1 | 13850.8 | +35.8% | 365.9/274.0 | +33.5% | 18450.2/13576.5 | +35.9% | +35.9% | -26.4% |  |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=512] | 16 | single | 21936.1 | 20047.2 | +9.4% | 808.6/616.7 | +31.1% | 21127.5/19434.0 | +8.7% | +8.7% | -8.6% |  |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=512] | 32 | single | 30524.5 | 34170.4 | -10.7% | 1658.3/1325.3 | +25.1% | 28866.1/32848.5 | -12.1% | -12.1% | +11.9% |  |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=512] | 64 | single | 45344.6 | 59774.2 | -24.1% | 3331.9/2664.9 | +25.0% | 42012.6/57109.1 | -26.4% | -26.4% | +31.8% |  |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=512] | 128 | single | 79580.4 | 112645.7 | -29.4% | 7217.7/5354.5 | +34.8% | 72362.5/107333.8 | -32.6% | -32.6% | +41.5% |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=128] | 1 | single | 2801.3 | 2325.1 | +20.5% | 22.1/18.5 | +19.3% | 2779.2/2306.3 | +20.5% | +20.5% | -17.0% |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=128] | 8 | single | 2872.4 | 2450.4 | +17.2% | 51.9/44.9 | +15.6% | 2820.4/2406.1 | +17.2% | +17.2% | -14.7% |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=128] | 16 | single | 2966.6 | 2491.0 | +19.1% | 107.7/95.8 | +12.5% | 2858.9/2395.2 | +19.4% | +19.4% | -16.0% |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=128] | 32 | single | 3283.7 | 3183.8 | +3.1% | 268.5/218.0 | +23.2% | 3015.2/2964.2 | +1.7% | +1.7% | -3.0% |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=128] | 64 | single | 4292.4 | 5052.9 | -15.1% | 606.9/488.9 | +24.1% | 3685.5/4563.1 | -19.2% | -19.2% | +17.7% |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=128] | 128 | single | 7182.9 | 8970.9 | -19.9% | 1221.3/1002.1 | +21.9% | 5961.6/7968.5 | -25.2% | -25.2% | +24.9% |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=256] | 1 | single | 2793.1 | 2322.2 | +20.3% | 24.8/18.7 | +32.4% | 2768.2/2303.2 | +20.2% | +20.2% | -16.9% |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=256] | 8 | single | 3008.5 | 2490.6 | +20.8% | 133.0/98.0 | +35.7% | 2875.5/2391.7 | +20.2% | +20.2% | -17.2% |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=256] | 16 | single | 3211.0 | 2774.8 | +15.7% | 303.7/213.3 | +42.4% | 2907.3/2560.8 | +13.5% | +13.5% | -13.6% |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=256] | 32 | steady | 4008.6 | 4438.5 | -9.7% | 673.6/490.8 | +37.2% | 3335.0/3947.0 | -15.5% | -15.5% | +10.7% |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=256] | 64 | single | 5988.1 | 7504.9 | -20.2% | 1356.8/998.9 | +35.8% | 4631.2/6504.8 | -28.8% | -28.8% | +25.3% |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=256] | 128 | single | 10967.5 | 13898.7 | -21.1% | 2716.6/2015.1 | +34.8% | 8250.9/11879.9 | -30.5% | -30.5% | +26.7% |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=512] | 1 | single | 2807.8 | 2341.0 | +19.9% | 35.3/24.4 | +44.5% | 2772.6/2316.2 | +19.7% | +19.7% | -16.6% |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=512] | 8 | single | 3422.4 | 2653.3 | +29.0% | 373.4/217.9 | +71.4% | 3049.0/2432.9 | +25.3% | +25.3% | -22.5% |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=512] | 16 | single | 3929.4 | 4065.5 | -3.3% | 810.8/490.9 | +65.2% | 3118.6/3574.3 | -12.7% | -12.7% | +3.5% |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=512] | 32 | single | 5720.9 | 6955.9 | -17.8% | 1630.3/1005.4 | +62.1% | 4090.6/5950.0 | -31.3% | -31.3% | +21.6% |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=512] | 64 | single | 9804.3 | 12435.3 | -21.2% | 3271.6/2029.6 | +61.2% | 6532.7/10401.4 | -37.2% | -37.2% | +26.8% |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=512] | 128 | single | 19625.5 | 23802.4 | -17.5% | 6953.4/4017.5 | +73.1% | 12672.0/19804.7 | -36.0% | -36.0% | +21.3% |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=128] | 1 | single | 5605.3 | 4619.7 | +21.3% | 22.1/19.1 | +15.7% | 5583.2/4599.9 | +21.4% | +21.4% | -17.6% |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=128] | 8 | single | 5777.3 | 4773.7 | +21.0% | 51.9/44.0 | +18.0% | 5725.4/4729.5 | +21.1% | +21.1% | -17.4% |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=128] | 16 | single | 5904.8 | 5037.9 | +17.2% | 107.7/96.8 | +11.2% | 5797.1/4941.6 | +17.3% | +17.3% | -14.7% |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=128] | 32 | single | 6651.9 | 7159.0 | -7.1% | 268.5/214.6 | +25.1% | 6383.4/6942.2 | -8.0% | -8.0% | +7.6% |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=128] | 64 | single | 8956.4 | 11618.5 | -22.9% | 606.9/489.9 | +23.9% | 8349.4/11126.2 | -25.0% | -25.0% | +29.7% |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=128] | 128 | single | 15489.8 | 21440.4 | -27.8% | 1221.3/1009.4 | +21.0% | 14268.5/20433.2 | -30.2% | -30.2% | +38.4% |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=256] | 1 | single | 5586.0 | 4659.0 | +19.9% | 24.8/19.2 | +29.6% | 5561.2/4640.1 | +19.8% | +19.8% | -16.6% |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=256] | 8 | single | 5973.6 | 4872.7 | +22.6% | 133.0/99.9 | +33.1% | 5840.7/4773.0 | +22.4% | +22.4% | -18.4% |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=256] | 16 | single | 6203.4 | 5801.5 | +6.9% | 303.7/214.9 | +41.3% | 5899.7/5586.3 | +5.6% | +5.6% | -6.5% |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=256] | 32 | single | 7704.7 | 9433.6 | -18.3% | 673.6/488.1 | +38.0% | 7031.1/8945.1 | -21.4% | -21.4% | +22.4% |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=256] | 64 | single | 11605.2 | 15991.2 | -27.4% | 1356.8/998.0 | +36.0% | 10248.4/14992.9 | -31.6% | -31.6% | +37.8% |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=256] | 128 | single | 21581.7 | 30286.8 | -28.7% | 2716.6/2022.7 | +34.3% | 18865.1/28276.1 | -33.3% | -33.3% | +40.3% |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=512] | 1 | single | 5601.8 | 4689.1 | +19.5% | 35.3/24.2 | +45.6% | 5566.6/4664.4 | +19.3% | +19.3% | -16.3% |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=512] | 8 | single | 6644.0 | 5279.9 | +25.8% | 373.4/219.2 | +70.3% | 6270.5/5060.6 | +23.9% | +23.9% | -20.5% |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=512] | 16 | single | 7313.1 | 8207.6 | -10.9% | 810.8/495.5 | +63.6% | 6502.2/7711.7 | -15.7% | -15.7% | +12.2% |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=512] | 32 | single | 10359.1 | 13947.9 | -25.7% | 1630.3/1015.5 | +60.5% | 8728.8/12932.6 | -32.5% | -32.5% | +34.6% |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=512] | 64 | single | 17358.3 | 25309.3 | -31.4% | 3271.6/2048.8 | +59.7% | 14086.7/23258.6 | -39.4% | -39.4% | +45.8% |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=512] | 128 | single | 34374.2 | 49116.2 | -30.0% | 6953.4/4116.6 | +68.9% | 27420.7/44968.2 | -39.0% | -39.0% | +42.9% |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=128] | 1 | single | 11220.5 | 9297.4 | +20.7% | 22.1/18.8 | +17.3% | 11198.4/9278.4 | +20.7% | +20.7% | -17.1% |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=128] | 8 | single | 11817.3 | 9619.8 | +22.8% | 51.9/46.3 | +12.2% | 11765.4/9573.2 | +22.9% | +22.9% | -18.6% |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=128] | 16 | single | 12042.2 | 11715.8 | +2.8% | 107.7/98.3 | +9.6% | 11934.5/11616.5 | +2.7% | +2.7% | -2.7% |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=128] | 32 | single | 14471.7 | 18170.8 | -20.4% | 268.5/215.8 | +24.4% | 14203.2/17954.4 | -20.9% | -20.9% | +25.6% |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=128] | 64 | single | 21153.9 | 30451.8 | -30.5% | 606.9/483.5 | +25.5% | 20547.0/29960.8 | -31.4% | -31.4% | +44.0% |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=128] | 128 | single | 38868.0 | 57783.4 | -32.7% | 1221.3/1003.1 | +21.7% | 37646.7/56780.0 | -33.7% | -33.7% | +48.7% |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=256] | 1 | single | 11174.0 | 9390.2 | +19.0% | 24.8/19.3 | +28.6% | 11149.2/9370.9 | +19.0% | +19.0% | -16.0% |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=256] | 8 | single | 12267.6 | 10016.1 | +22.5% | 133.0/97.9 | +35.8% | 12134.6/9917.2 | +22.4% | +22.4% | -18.4% |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=256] | 16 | single | 12729.2 | 13576.5 | -6.2% | 303.7/216.5 | +40.3% | 12425.5/13360.1 | -7.0% | -7.0% | +6.7% |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=256] | 32 | single | 16463.8 | 22455.9 | -26.7% | 673.6/490.3 | +37.4% | 15790.2/21960.6 | -28.1% | -28.1% | +36.4% |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=256] | 64 | single | 25739.6 | 39465.8 | -34.8% | 1356.8/1007.9 | +34.6% | 24382.7/38464.6 | -36.6% | -36.6% | +53.3% |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=256] | 128 | single | 49094.4 | 76968.9 | -36.2% | 2716.6/2042.9 | +33.0% | 46377.8/74925.7 | -38.1% | -38.1% | +56.8% |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=512] | 1 | single | 11188.6 | 9170.3 | +22.0% | 35.3/24.4 | +44.4% | 11153.3/9145.7 | +22.0% | +22.0% | -18.0% |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=512] | 8 | single | 13534.4 | 11282.9 | +20.0% | 373.4/219.4 | +70.2% | 13161.0/11065.1 | +18.9% | +18.9% | -16.6% |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=512] | 16 | single | 14804.7 | 18060.7 | -18.0% | 810.8/491.8 | +64.9% | 13993.8/17562.5 | -20.3% | -20.3% | +22.0% |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=512] | 32 | single | 21187.9 | 30855.8 | -31.3% | 1630.3/1014.0 | +60.8% | 19557.6/29844.2 | -34.5% | -34.5% | +45.6% |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=512] | 64 | single | 35387.2 | 57312.1 | -38.3% | 3271.6/2045.9 | +59.9% | 32115.6/55269.0 | -41.9% | -41.9% | +62.0% |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=512] | 128 | single | 69825.8 | 110485.8 | -36.8% | 6953.4/4119.2 | +68.8% | 62872.3/106366.0 | -40.9% | -40.9% | +58.2% |  |
| facebook/opt-125m [max_new_tokens=128, seq_len=128] | 1 | single | 871.8 | 917.8 | -5.0% | 7.4/8.8 | -15.3% | 864.3/908.7 | -4.9% | -4.9% | +5.3% |  |
| facebook/opt-125m [max_new_tokens=128, seq_len=128] | 8 | single | 887.5 | 947.5 | -6.3% | 11.2/10.6 | +6.2% | 876.3/936.8 | -6.5% | -6.5% | +6.8% |  |
| facebook/opt-125m [max_new_tokens=128, seq_len=128] | 16 | single | 914.5 | 966.5 | -5.4% | 13.7/15.0 | -8.6% | 900.8/951.3 | -5.3% | -5.3% | +5.7% |  |
| facebook/opt-125m [max_new_tokens=128, seq_len=128] | 32 | single | 1061.5 | 1122.1 | -5.4% | 25.6/30.7 | -16.6% | 1035.9/1091.1 | -5.1% | -5.1% | +5.7% |  |
| facebook/opt-125m [max_new_tokens=128, seq_len=128] | 64 | single | 1406.0 | 1508.0 | -6.8% | 55.3/68.4 | -19.2% | 1350.7/1439.3 | -6.2% | -6.2% | +7.3% |  |
| facebook/opt-125m [max_new_tokens=128, seq_len=128] | 128 | single | 2702.1 | 2328.7 | +16.0% | 133.1/159.4 | -16.5% | 2569.0/2169.5 | +18.4% | +18.4% | -13.8% |  |
| facebook/opt-125m [max_new_tokens=128, seq_len=256] | 1 | single | 874.8 | 931.4 | -6.1% | 7.5/9.1 | -17.0% | 867.3/922.2 | -6.0% | -6.0% | +6.5% |  |
| facebook/opt-125m [max_new_tokens=128, seq_len=256] | 8 | single | 893.3 | 957.0 | -6.7% | 14.3/17.0 | -15.7% | 878.9/939.7 | -6.5% | -6.5% | +7.1% |  |
| facebook/opt-125m [max_new_tokens=128, seq_len=256] | 16 | single | 973.0 | 1074.1 | -9.4% | 32.1/38.9 | -17.5% | 940.9/1034.8 | -9.1% | -9.1% | +10.4% |  |
| facebook/opt-125m [max_new_tokens=128, seq_len=256] | 32 | steady | 1429.2 | 1427.6 | +0.1% | 75.7/85.8 | -11.7% | 1353.4/1341.5 | +0.9% | +0.9% | -0.1% |  |
| facebook/opt-125m [max_new_tokens=128, seq_len=256] | 64 | single | 2258.7 | 2072.5 | +9.0% | 160.9/187.4 | -14.1% | 2097.8/1886.9 | +11.2% | +11.2% | -8.2% |  |
| facebook/opt-125m [max_new_tokens=128, seq_len=256] | 128 | single | 4293.8 | 3516.0 | +22.1% | 339.3/386.6 | -12.2% | 3954.4/3129.0 | +26.4% | +26.4% | -18.1% |  |
| facebook/opt-125m [max_new_tokens=128, seq_len=512] | 1 | single | 879.6 | 921.1 | -4.5% | 8.5/9.6 | -12.0% | 871.1/911.8 | -4.5% | -4.5% | +4.7% |  |
| facebook/opt-125m [max_new_tokens=128, seq_len=512] | 8 | single | 977.7 | 1049.9 | -6.9% | 51.6/58.4 | -11.7% | 926.1/991.2 | -6.6% | -6.6% | +7.4% |  |
| facebook/opt-125m [max_new_tokens=128, seq_len=512] | 16 | single | 1205.5 | 1370.4 | -12.0% | 103.3/119.2 | -13.4% | 1102.2/1250.7 | -11.9% | -11.9% | +13.7% |  |
| facebook/opt-125m [max_new_tokens=128, seq_len=512] | 32 | single | 2230.4 | 1994.1 | +11.9% | 216.3/246.8 | -12.4% | 2014.0/1745.2 | +15.4% | +15.4% | -10.6% |  |
| facebook/opt-125m [max_new_tokens=128, seq_len=512] | 64 | single | 4007.5 | 3331.0 | +20.3% | 452.5/514.1 | -12.0% | 3554.9/2816.6 | +26.2% | +26.2% | -16.9% |  |
| facebook/opt-125m [max_new_tokens=128, seq_len=512] | 128 | single | 7641.4 | 6260.4 | +22.1% | 958.9/1041.9 | -8.0% | 6682.5/5216.9 | +28.1% | +28.1% | -18.1% |  |
| facebook/opt-125m [max_new_tokens=256, seq_len=128] | 1 | single | 1745.4 | 1827.5 | -4.5% | 7.4/8.9 | -16.0% | 1738.0/1818.4 | -4.4% | -4.4% | +4.7% |  |
| facebook/opt-125m [max_new_tokens=256, seq_len=128] | 8 | single | 1772.4 | 1887.2 | -6.1% | 11.2/10.3 | +8.5% | 1761.2/1876.3 | -6.1% | -6.1% | +6.5% |  |
| facebook/opt-125m [max_new_tokens=256, seq_len=128] | 16 | single | 1862.2 | 2008.8 | -7.3% | 13.7/15.2 | -9.6% | 1848.5/1993.3 | -7.3% | -7.3% | +7.9% |  |
| facebook/opt-125m [max_new_tokens=256, seq_len=128] | 32 | single | 2424.3 | 2474.2 | -2.0% | 25.6/30.9 | -17.0% | 2398.7/2442.9 | -1.8% | -1.8% | +2.1% |  |
| facebook/opt-125m [max_new_tokens=256, seq_len=128] | 64 | single | 3517.2 | 3415.3 | +3.0% | 55.3/68.5 | -19.3% | 3461.9/3346.3 | +3.5% | +3.5% | -2.9% |  |
| facebook/opt-125m [max_new_tokens=256, seq_len=128] | 128 | single | 6682.3 | 5503.7 | +21.4% | 133.1/155.8 | -14.6% | 6549.1/5346.5 | +22.5% | +22.5% | -17.6% |  |
| facebook/opt-125m [max_new_tokens=256, seq_len=256] | 1 | single | 1751.4 | 1824.6 | -4.0% | 7.5/8.8 | -14.3% | 1743.9/1815.4 | -3.9% | -3.9% | +4.2% |  |
| facebook/opt-125m [max_new_tokens=256, seq_len=256] | 8 | single | 1780.9 | 1907.5 | -6.6% | 14.3/17.5 | -18.3% | 1766.6/1889.6 | -6.5% | -6.5% | +7.1% |  |
| facebook/opt-125m [max_new_tokens=256, seq_len=256] | 16 | single | 1961.2 | 2214.9 | -11.5% | 32.1/39.2 | -18.1% | 1929.1/2175.6 | -11.3% | -11.3% | +12.9% |  |
| facebook/opt-125m [max_new_tokens=256, seq_len=256] | 32 | single | 3111.9 | 2952.4 | +5.4% | 75.7/87.7 | -13.6% | 3036.2/2864.9 | +6.0% | +6.0% | -5.1% |  |
| facebook/opt-125m [max_new_tokens=256, seq_len=256] | 64 | single | 5122.6 | 4390.8 | +16.7% | 160.9/183.0 | -12.1% | 4961.7/4206.0 | +18.0% | +18.0% | -14.3% |  |
| facebook/opt-125m [max_new_tokens=256, seq_len=256] | 128 | single | 9670.2 | 7738.1 | +25.0% | 339.3/395.0 | -14.1% | 9330.8/7344.6 | +27.0% | +27.0% | -20.0% |  |
| facebook/opt-125m [max_new_tokens=256, seq_len=512] | 1 | single | 1757.5 | 1895.3 | -7.3% | 8.5/9.2 | -8.3% | 1749.0/1884.9 | -7.2% | -7.2% | +7.8% |  |
| facebook/opt-125m [max_new_tokens=256, seq_len=512] | 8 | single | 2002.0 | 2159.9 | -7.3% | 51.6/58.6 | -11.9% | 1950.4/2100.9 | -7.2% | -7.2% | +7.9% |  |
| facebook/opt-125m [max_new_tokens=256, seq_len=512] | 16 | single | 2523.1 | 2783.6 | -9.4% | 103.3/119.1 | -13.3% | 2419.8/2664.4 | -9.2% | -9.2% | +10.3% |  |
| facebook/opt-125m [max_new_tokens=256, seq_len=512] | 32 | single | 4631.3 | 4002.7 | +15.7% | 216.3/243.7 | -11.2% | 4414.9/3757.4 | +17.5% | +17.5% | -13.6% |  |
| facebook/opt-125m [max_new_tokens=256, seq_len=512] | 64 | single | 8266.2 | 6652.6 | +24.3% | 452.5/505.7 | -10.5% | 7813.6/6145.8 | +27.1% | +27.1% | -19.5% |  |
| facebook/opt-125m [max_new_tokens=256, seq_len=512] | 128 | single | 15680.1 | 12568.1 | +24.8% | 958.9/1039.5 | -7.8% | 14721.1/11528.3 | +27.7% | +27.7% | -19.8% |  |
| facebook/opt-125m [max_new_tokens=512, seq_len=128] | 1 | single | 3499.0 | 3734.9 | -6.3% | 7.4/9.1 | -18.4% | 3491.6/3725.3 | -6.3% | -6.3% | +6.7% |  |
| facebook/opt-125m [max_new_tokens=512, seq_len=128] | 8 | single | 3591.0 | 3923.1 | -8.5% | 11.2/10.8 | +3.8% | 3579.8/3911.9 | -8.5% | -8.5% | +9.2% |  |
| facebook/opt-125m [max_new_tokens=512, seq_len=128] | 16 | single | 3959.6 | 4467.0 | -11.4% | 13.7/15.3 | -10.1% | 3945.8/4451.4 | -11.4% | -11.4% | +12.8% |  |
| facebook/opt-125m [max_new_tokens=512, seq_len=128] | 32 | single | 6135.5 | 5832.9 | +5.2% | 25.6/31.1 | -17.5% | 6109.9/5801.5 | +5.3% | +5.3% | -4.9% |  |
| facebook/opt-125m [max_new_tokens=512, seq_len=128] | 64 | single | 9961.4 | 8625.0 | +15.5% | 55.3/68.1 | -18.8% | 9906.1/8556.3 | +15.8% | +15.8% | -13.4% |  |
| facebook/opt-125m [max_new_tokens=512, seq_len=128] | 128 | single | 18788.7 | 14878.0 | +26.3% | 133.1/155.2 | -14.2% | 18655.6/14723.1 | +26.7% | +26.7% | -20.8% |  |
| facebook/opt-125m [max_new_tokens=512, seq_len=256] | 1 | single | 3507.2 | 3655.3 | -4.0% | 7.5/9.0 | -16.4% | 3499.7/3646.1 | -4.0% | -4.0% | +4.2% |  |
| facebook/opt-125m [max_new_tokens=512, seq_len=256] | 8 | single | 3738.1 | 3975.7 | -6.0% | 14.3/17.4 | -17.6% | 3723.8/3958.0 | -5.9% | -5.9% | +6.4% |  |
| facebook/opt-125m [max_new_tokens=512, seq_len=256] | 16 | single | 4388.8 | 4850.0 | -9.5% | 32.1/39.6 | -18.9% | 4356.7/4810.1 | -9.4% | -9.4% | +10.5% |  |
| facebook/opt-125m [max_new_tokens=512, seq_len=256] | 32 | single | 7541.2 | 6701.7 | +12.5% | 75.7/88.0 | -13.9% | 7465.5/6613.2 | +12.9% | +12.9% | -11.1% |  |
| facebook/opt-125m [max_new_tokens=512, seq_len=256] | 64 | single | 12961.6 | 10616.9 | +22.1% | 160.9/186.2 | -13.6% | 12800.7/10428.8 | +22.7% | +22.7% | -18.1% |  |
| facebook/opt-125m [max_new_tokens=512, seq_len=256] | 128 | single | 24438.8 | 19354.7 | +26.3% | 339.3/395.6 | -14.2% | 24099.4/18958.8 | +27.1% | +27.1% | -20.8% |  |
| facebook/opt-125m [max_new_tokens=512, seq_len=512] | 1 | single | 3513.4 | 3711.2 | -5.3% | 8.5/9.5 | -10.3% | 3504.9/3701.4 | -5.3% | -5.3% | +5.6% |  |
| facebook/opt-125m [max_new_tokens=512, seq_len=512] | 8 | single | 4324.0 | 4451.6 | -2.9% | 51.6/58.7 | -12.1% | 4272.4/4392.5 | -2.7% | -2.7% | +3.0% |  |
| facebook/opt-125m [max_new_tokens=512, seq_len=512] | 16 | single | 5781.1 | 5912.5 | -2.2% | 103.3/121.1 | -14.7% | 5677.8/5791.4 | -2.0% | -2.0% | +2.3% |  |
| facebook/opt-125m [max_new_tokens=512, seq_len=512] | 32 | single | 10550.7 | 8713.2 | +21.1% | 216.3/246.6 | -12.3% | 10334.3/8464.1 | +22.1% | +22.1% | -17.4% |  |
| facebook/opt-125m [max_new_tokens=512, seq_len=512] | 64 | single | 18818.9 | 14981.1 | +25.6% | 452.5/516.4 | -12.4% | 18366.3/14464.3 | +27.0% | +27.0% | -20.4% |  |
| facebook/opt-125m [max_new_tokens=512, seq_len=512] | 128 | single | 35683.4 | 28503.9 | +25.2% | 958.9/1047.9 | -8.5% | 34724.4/27454.3 | +26.5% | +26.5% | -20.1% |  |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=128] | 1 | single | 3730.6 | 3952.0 | -5.6% | 55.4/53.6 | +3.4% | 3675.2/3898.0 | -5.7% | -5.7% | +5.9% |  |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=128] | 8 | single | 4763.7 | 4232.5 | +12.6% | 107.2/100.1 | +7.1% | 4656.5/4130.7 | +12.7% | +12.7% | -11.2% |  |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=128] | 16 | single | 4662.6 | 4399.4 | +6.0% | 181.1/196.0 | -7.6% | 4481.5/4201.5 | +6.7% | +6.7% | -5.6% |  |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=128] | 32 | single | 6534.2 | 7007.6 | -6.8% | 368.7/396.7 | -7.1% | 6165.5/6610.5 | -6.7% | -6.7% | +7.2% |  |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=128] | 64 | single | 10126.6 | 12651.9 | -20.0% | 749.7/791.6 | -5.3% | 9376.9/11860.7 | -20.9% | -20.9% | +24.9% |  |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=256] | 1 | single | 7582.5 | 7891.8 | -3.9% | 55.4/53.6 | +3.4% | 7527.1/7838.0 | -4.0% | -4.0% | +4.1% |  |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=256] | 8 | single | 10269.4 | 8410.3 | +22.1% | 107.2/100.8 | +6.3% | 10162.2/8309.1 | +22.3% | +22.3% | -18.1% |  |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=256] | 16 | single | 10695.2 | 9877.5 | +8.3% | 181.1/189.6 | -4.4% | 10514.1/9685.2 | +8.6% | +8.6% | -7.6% |  |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=256] | 32 | single | 16204.4 | 16588.7 | -2.3% | 368.7/395.0 | -6.7% | 15835.7/16190.3 | -2.2% | -2.2% | +2.4% |  |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=256] | 64 | single | 26661.5 | 30326.5 | -12.1% | 749.7/797.2 | -6.0% | 25911.7/29528.9 | -12.2% | -12.2% | +13.7% |  |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=512] | 1 | single | 15224.6 | 15816.8 | -3.7% | 55.4/53.2 | +4.2% | 15169.2/15763.4 | -3.8% | -3.8% | +3.9% |  |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=512] | 8 | single | 24459.4 | 18180.4 | +34.5% | 107.2/99.8 | +7.5% | 24352.2/18080.3 | +34.7% | +34.7% | -25.7% |  |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=512] | 16 | single | 28947.2 | 25460.6 | +13.7% | 181.1/192.0 | -5.7% | 28766.0/25268.2 | +13.8% | +13.8% | -12.0% |  |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=512] | 32 | single | 46272.7 | 44428.2 | +4.2% | 368.7/393.9 | -6.4% | 45904.0/44038.9 | +4.2% | +4.2% | -4.0% |  |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=128] | 1 | single | 3695.7 | 3961.6 | -6.7% | 58.6/53.9 | +8.8% | 3637.1/3908.6 | -6.9% | -6.9% | +7.2% |  |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=128] | 8 | single | 5083.6 | 4324.0 | +17.6% | 221.2/227.0 | -2.6% | 4862.4/4096.6 | +18.7% | +18.7% | -14.9% |  |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=128] | 16 | single | 5233.6 | 6224.4 | -15.9% | 413.4/445.7 | -7.3% | 4820.2/5780.3 | -16.6% | -16.6% | +18.9% |  |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=128] | 32 | steady | 7904.1 | 11277.3 | -29.9% | 835.2/894.4 | -6.6% | 7068.8/10381.8 | -31.9% | -31.9% | +42.7% |  |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=128] | 64 | single | 12818.5 | 20560.1 | -37.7% | 1695.6/1818.7 | -6.8% | 11122.8/18740.4 | -40.6% | -40.6% | +60.4% |  |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=256] | 1 | single | 7487.4 | 8103.3 | -7.6% | 58.6/54.4 | +7.6% | 7428.8/8048.6 | -7.7% | -7.7% | +8.2% |  |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=256] | 8 | single | 10797.1 | 8782.5 | +22.9% | 221.2/226.4 | -2.3% | 10575.9/8555.5 | +23.6% | +23.6% | -18.7% |  |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=256] | 16 | single | 11608.0 | 13473.5 | -13.8% | 413.4/443.0 | -6.7% | 11194.6/13031.5 | -14.1% | -14.1% | +16.1% |  |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=256] | 32 | single | 18485.2 | 24694.0 | -25.1% | 835.2/895.0 | -6.7% | 17649.9/23798.6 | -25.8% | -25.8% | +33.6% |  |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=512] | 1 | single | 15009.1 | 15892.9 | -5.6% | 58.6/53.8 | +8.9% | 14950.5/15838.9 | -5.6% | -5.6% | +5.9% |  |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=512] | 8 | single | 25403.5 | 19707.7 | +28.9% | 221.2/224.4 | -1.4% | 25182.3/19484.0 | +29.2% | +29.2% | -22.4% |  |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=512] | 16 | single | 30543.9 | 32543.9 | -6.1% | 413.4/444.2 | -6.9% | 30130.5/32099.3 | -6.1% | -6.1% | +6.5% |  |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=512] | 32 | single | 50375.6 | 60079.5 | -16.2% | 835.2/897.2 | -6.9% | 49540.3/59189.3 | -16.3% | -16.3% | +19.3% |  |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=128] | 1 | single | 3694.0 | 4024.8 | -8.2% | 77.4/67.2 | +15.1% | 3616.5/3957.6 | -8.6% | -8.6% | +9.0% |  |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=128] | 8 | single | 5921.0 | 5907.3 | +0.2% | 511.0/546.1 | -6.4% | 5410.0/5358.5 | +1.0% | +1.0% | -0.2% |  |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=128] | 16 | single | 6817.7 | 10372.8 | -34.3% | 1019.5/1096.3 | -7.0% | 5798.1/9276.7 | -37.5% | -37.5% | +52.1% |  |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=128] | 32 | single | 10860.7 | 19057.8 | -43.0% | 2058.8/2228.2 | -7.6% | 8801.9/16829.2 | -47.7% | -47.7% | +75.5% |  |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=256] | 1 | single | 7444.0 | 8094.5 | -8.0% | 77.4/67.2 | +15.1% | 7366.5/8026.9 | -8.2% | -8.2% | +8.7% |  |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=256] | 8 | single | 12187.6 | 11767.1 | +3.6% | 511.0/544.7 | -6.2% | 11676.6/11216.4 | +4.1% | +4.1% | -3.5% |  |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=256] | 16 | single | 14179.0 | 21093.3 | -32.8% | 1019.5/1086.9 | -6.2% | 13159.4/20004.3 | -34.2% | -34.2% | +48.8% |  |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=256] | 32 | single | 23189.8 | 38891.0 | -40.4% | 2058.8/2225.7 | -7.5% | 21131.0/36663.9 | -42.4% | -42.4% | +67.7% |  |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=512] | 1 | single | 14882.1 | 15956.9 | -6.7% | 77.4/67.2 | +15.2% | 14804.7/15889.3 | -6.8% | -6.8% | +7.2% |  |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=512] | 8 | single | 27907.5 | 25950.1 | +7.5% | 511.0/542.7 | -5.8% | 27396.5/25407.1 | +7.8% | +7.8% | -7.0% |  |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=512] | 16 | single | 35096.0 | 47282.7 | -25.8% | 1019.5/1093.3 | -6.7% | 34076.5/46185.7 | -26.2% | -26.2% | +34.7% |  |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=128] | 1 | single | 1666.1 | 2050.3 | -18.7% | 24.2/27.2 | -11.2% | 1641.9/2022.4 | -18.8% | -18.8% | +23.1% |  |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=128] | 8 | single | 1845.2 | 2116.8 | -12.8% | 25.5/28.3 | -10.0% | 1819.8/2088.2 | -12.9% | -12.9% | +14.7% |  |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=128] | 16 | single | 1855.6 | 2150.8 | -13.7% | 25.8/29.0 | -11.1% | 1829.8/2121.3 | -13.7% | -13.7% | +15.9% |  |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=128] | 32 | single | 1865.8 | 2140.8 | -12.8% | 35.3/33.5 | +5.4% | 1830.5/2106.1 | -13.1% | -13.1% | +14.7% |  |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=128] | 64 | single | 1973.8 | 2177.7 | -9.4% | 75.6/77.2 | -2.1% | 1898.2/2099.9 | -9.6% | -9.6% | +10.3% |  |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=128] | 128 | single | 2514.4 | 2393.6 | +5.0% | 182.1/183.2 | -0.6% | 2332.2/2209.4 | +5.6% | +5.6% | -4.8% |  |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=256] | 1 | single | 3347.5 | 4194.5 | -20.2% | 24.2/28.1 | -13.9% | 3323.3/4166.0 | -20.2% | -20.2% | +25.3% |  |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=256] | 8 | single | 3684.4 | 4407.4 | -16.4% | 25.5/29.7 | -14.2% | 3658.9/4377.3 | -16.4% | -16.4% | +19.6% |  |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=256] | 16 | single | 3726.3 | 4418.5 | -15.7% | 25.8/30.3 | -14.8% | 3700.5/4388.3 | -15.7% | -15.7% | +18.6% |  |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=256] | 32 | single | 3814.6 | 4414.2 | -13.6% | 35.3/33.5 | +5.4% | 3779.2/4380.7 | -13.7% | -13.7% | +15.7% |  |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=256] | 64 | single | 4258.2 | 4475.9 | -4.9% | 75.6/77.4 | -2.3% | 4182.6/4398.5 | -4.9% | -4.9% | +5.1% |  |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=256] | 128 | single | 5924.5 | 5646.1 | +4.9% | 182.1/182.0 | +0.1% | 5742.3/5463.8 | +5.1% | +5.1% | -4.7% |  |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=512] | 1 | single | 6715.3 | 8291.2 | -19.0% | 24.2/28.2 | -14.2% | 6691.1/8262.6 | -19.0% | -19.0% | +23.5% |  |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=512] | 8 | single | 7367.2 | 8740.7 | -15.7% | 25.5/29.4 | -13.3% | 7341.7/8711.2 | -15.7% | -15.7% | +18.6% |  |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=512] | 16 | single | 7587.6 | 8696.8 | -12.8% | 25.8/29.3 | -12.0% | 7561.8/8667.3 | -12.8% | -12.8% | +14.6% |  |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=512] | 32 | single | 8298.2 | 8757.5 | -5.2% | 35.3/33.8 | +4.4% | 8262.9/8723.2 | -5.3% | -5.3% | +5.5% |  |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=512] | 64 | single | 10725.5 | 9656.9 | +11.1% | 75.6/78.5 | -3.7% | 10649.9/9578.4 | +11.2% | +11.2% | -10.0% |  |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=512] | 128 | single | 16933.6 | 15465.5 | +9.5% | 182.1/184.3 | -1.2% | 16751.4/15280.9 | +9.6% | +9.6% | -8.7% |  |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=128] | 1 | single | 1659.1 | 2105.2 | -21.2% | 24.1/29.3 | -17.7% | 1635.0/2075.5 | -21.2% | -21.2% | +26.9% |  |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=128] | 8 | single | 1836.9 | 2200.7 | -16.5% | 25.4/29.6 | -14.4% | 1811.5/2170.8 | -16.5% | -16.5% | +19.8% |  |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=128] | 16 | single | 1865.6 | 2208.6 | -15.5% | 45.2/46.7 | -3.2% | 1820.4/2161.5 | -15.8% | -15.8% | +18.4% |  |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=128] | 32 | steady | 1981.0 | 2288.2 | -13.4% | 96.4/98.9 | -2.5% | 1884.6/2189.2 | -13.9% | -13.9% | +15.5% |  |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=128] | 64 | single | 2165.0 | 2397.1 | -9.7% | 214.7/221.3 | -3.0% | 1950.3/2176.1 | -10.4% | -10.4% | +10.7% |  |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=128] | 128 | single | 2937.9 | 3946.1 | -25.6% | 439.3/465.9 | -5.7% | 2498.5/3480.5 | -28.2% | -28.2% | +34.3% |  |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=256] | 1 | single | 3333.5 | 4106.2 | -18.8% | 24.1/28.1 | -14.4% | 3309.4/4077.6 | -18.8% | -18.8% | +23.2% |  |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=256] | 8 | single | 3666.8 | 4394.8 | -16.6% | 25.4/29.4 | -13.8% | 3641.4/4365.1 | -16.6% | -16.6% | +19.9% |  |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=256] | 16 | single | 3726.3 | 4384.4 | -15.0% | 45.2/46.7 | -3.3% | 3681.1/4336.8 | -15.1% | -15.1% | +17.7% |  |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=256] | 32 | single | 4021.7 | 4471.2 | -10.1% | 96.4/99.1 | -2.7% | 3925.3/4371.8 | -10.2% | -10.2% | +11.2% |  |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=256] | 64 | single | 4463.6 | 4705.0 | -5.1% | 214.7/220.5 | -2.6% | 4248.8/4483.4 | -5.2% | -5.2% | +5.4% |  |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=256] | 128 | single | 6683.8 | 8615.6 | -22.4% | 439.3/465.9 | -5.7% | 6244.4/8149.3 | -23.4% | -23.4% | +28.9% |  |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=512] | 1 | single | 6687.2 | 8408.0 | -20.5% | 24.1/28.7 | -16.2% | 6663.1/8379.7 | -20.5% | -20.5% | +25.7% |  |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=512] | 8 | single | 7331.3 | 8807.6 | -16.8% | 25.4/29.8 | -14.9% | 7306.0/8777.4 | -16.8% | -16.8% | +20.1% |  |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=512] | 16 | single | 7566.2 | 8831.3 | -14.3% | 45.2/46.7 | -3.3% | 7521.0/8784.4 | -14.4% | -14.4% | +16.7% |  |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=512] | 32 | single | 8611.2 | 8872.7 | -2.9% | 96.4/99.3 | -3.0% | 8514.8/8772.7 | -2.9% | -2.9% | +3.0% |  |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=512] | 64 | single | 11111.1 | 11045.5 | +0.6% | 214.7/220.2 | -2.5% | 10896.3/10825.0 | +0.7% | +0.7% | -0.6% |  |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=512] | 128 | single | 18364.7 | 21225.3 | -13.5% | 439.3/468.9 | -6.3% | 17925.3/20756.4 | -13.6% | -13.6% | +15.6% |  |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=128] | 1 | single | 1659.3 | 2086.5 | -20.5% | 25.2/27.9 | -9.6% | 1634.0/2058.7 | -20.6% | -20.6% | +25.8% |  |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=128] | 8 | single | 1877.3 | 2204.3 | -14.8% | 65.6/68.2 | -3.7% | 1811.6/2135.7 | -15.2% | -15.2% | +17.4% |  |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=128] | 16 | single | 1950.4 | 2299.6 | -15.2% | 129.7/138.2 | -6.2% | 1820.6/2161.1 | -15.8% | -15.8% | +17.9% |  |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=128] | 32 | single | 2227.9 | 2477.7 | -10.1% | 280.3/297.4 | -5.8% | 1947.6/2179.3 | -10.6% | -10.6% | +11.2% |  |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=128] | 64 | single | 2569.9 | 3726.5 | -31.0% | 572.9/618.3 | -7.3% | 1996.9/3107.7 | -35.7% | -35.7% | +45.0% |  |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=128] | 128 | single | 4427.7 | 7221.2 | -38.7% | 1190.3/1249.3 | -4.7% | 3237.3/5973.3 | -45.8% | -45.8% | +63.1% |  |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=256] | 1 | single | 3333.7 | 4225.0 | -21.1% | 25.2/28.2 | -10.6% | 3308.5/4196.6 | -21.2% | -21.2% | +26.7% |  |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=256] | 8 | single | 3707.3 | 4476.8 | -17.2% | 65.6/68.3 | -3.9% | 3641.7/4408.2 | -17.4% | -17.4% | +20.8% |  |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=256] | 16 | single | 3811.4 | 4533.0 | -15.9% | 129.7/138.2 | -6.1% | 3681.7/4394.1 | -16.2% | -16.2% | +18.9% |  |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=256] | 32 | single | 4298.8 | 4685.6 | -8.3% | 280.3/296.6 | -5.5% | 4018.5/4390.0 | -8.5% | -8.5% | +9.0% |  |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=256] | 64 | single | 4999.4 | 7333.0 | -31.8% | 572.9/616.5 | -7.1% | 4426.4/6716.1 | -34.1% | -34.1% | +46.7% |  |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=256] | 128 | single | 8947.0 | 14400.4 | -37.9% | 1190.3/1248.1 | -4.6% | 7756.6/13151.9 | -41.0% | -41.0% | +61.0% |  |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=512] | 1 | single | 6687.1 | 8200.8 | -18.5% | 25.2/27.6 | -8.7% | 6661.9/8172.7 | -18.5% | -18.5% | +22.6% |  |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=512] | 8 | single | 7372.1 | 8691.1 | -15.2% | 65.6/68.8 | -4.5% | 7306.4/8622.3 | -15.3% | -15.3% | +17.9% |  |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=512] | 16 | single | 7651.8 | 8761.9 | -12.7% | 129.7/138.7 | -6.5% | 7522.1/8623.4 | -12.8% | -12.8% | +14.5% |  |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=512] | 32 | single | 9131.3 | 9139.7 | -0.1% | 280.3/296.1 | -5.4% | 8851.0/8842.8 | +0.1% | +0.1% | +0.1% |  |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=512] | 64 | single | 12181.0 | 16413.4 | -25.8% | 572.9/619.1 | -7.5% | 11608.0/15795.0 | -26.5% | -26.5% | +34.7% |  |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=512] | 128 | single | 22174.7 | 32169.3 | -31.1% | 1190.3/1254.0 | -5.1% | 20984.3/30915.0 | -32.1% | -32.1% | +45.1% |  |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=128] | 1 | single | 942.9 | 1130.7 | -16.6% | 12.4/15.8 | -21.5% | 930.5/1115.4 | -16.6% | -16.6% | +19.9% |  |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=128] | 8 | single | 964.5 | 1184.7 | -18.6% | 13.1/16.2 | -18.9% | 951.3/1168.0 | -18.5% | -18.5% | +22.8% |  |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=128] | 16 | single | 963.2 | 1182.8 | -18.6% | 13.1/16.0 | -17.9% | 950.1/1166.5 | -18.5% | -18.5% | +22.8% |  |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=128] | 32 | single | 964.7 | 1178.2 | -18.1% | 14.1/16.2 | -13.2% | 950.7/1162.3 | -18.2% | -18.2% | +22.1% |  |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=128] | 64 | single | 978.8 | 1185.6 | -17.4% | 21.7/20.3 | +6.8% | 957.1/1164.9 | -17.8% | -17.8% | +21.1% |  |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=128] | 128 | single | 1029.9 | 1205.0 | -14.5% | 50.9/48.2 | +5.5% | 979.0/1156.5 | -15.4% | -15.4% | +17.0% |  |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=256] | 1 | single | 1880.9 | 2295.1 | -18.0% | 12.4/15.7 | -20.7% | 1868.4/2278.6 | -18.0% | -18.0% | +22.0% |  |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=256] | 8 | single | 1924.1 | 2390.6 | -19.5% | 13.1/16.5 | -20.7% | 1911.0/2373.4 | -19.5% | -19.5% | +24.2% |  |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=256] | 16 | single | 1920.0 | 2375.4 | -19.2% | 13.1/16.2 | -19.0% | 1906.9/2358.8 | -19.2% | -19.2% | +23.7% |  |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=256] | 32 | single | 1928.4 | 2402.2 | -19.7% | 14.1/17.0 | -17.1% | 1914.3/2384.9 | -19.7% | -19.7% | +24.6% |  |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=256] | 64 | single | 2071.4 | 2397.7 | -13.6% | 21.7/20.8 | +4.1% | 2049.6/2376.5 | -13.8% | -13.8% | +15.8% |  |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=256] | 128 | single | 2295.5 | 2462.1 | -6.8% | 50.9/48.9 | +4.1% | 2244.6/2412.6 | -7.0% | -7.0% | +7.3% |  |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=512] | 1 | single | 3764.8 | 4578.6 | -17.8% | 12.4/15.9 | -21.7% | 3752.4/4562.5 | -17.8% | -17.8% | +21.6% |  |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=512] | 8 | single | 3849.1 | 4770.2 | -19.3% | 13.1/16.6 | -20.9% | 3836.0/4753.4 | -19.3% | -19.3% | +23.9% |  |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=512] | 16 | single | 3841.4 | 4800.3 | -20.0% | 13.1/16.5 | -20.7% | 3828.3/4783.4 | -20.0% | -20.0% | +25.0% |  |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=512] | 32 | single | 3901.6 | 4812.4 | -18.9% | 14.1/16.3 | -13.9% | 3887.5/4795.7 | -18.9% | -18.9% | +23.3% |  |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=512] | 64 | single | 5008.2 | 4827.1 | +3.8% | 21.7/21.2 | +2.4% | 4986.5/4805.5 | +3.8% | +3.8% | -3.6% |  |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=512] | 128 | single | 6382.4 | 5904.0 | +8.1% | 50.9/49.2 | +3.3% | 6331.5/5854.4 | +8.2% | +8.2% | -7.5% |  |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=128] | 1 | single | 942.9 | 1131.3 | -16.7% | 12.4/15.9 | -22.0% | 930.5/1115.2 | -16.6% | -16.6% | +20.0% |  |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=128] | 8 | single | 965.7 | 1197.0 | -19.3% | 13.0/16.5 | -21.1% | 952.7/1180.3 | -19.3% | -19.3% | +23.9% |  |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=128] | 16 | single | 964.1 | 1190.3 | -19.0% | 14.0/16.5 | -15.5% | 950.1/1173.6 | -19.0% | -19.0% | +23.5% |  |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=128] | 32 | steady | 981.3 | 1204.5 | -18.5% | 28.9/29.1 | -0.7% | 952.3/1174.8 | -18.9% | -18.9% | +22.8% |  |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=128] | 64 | single | 1035.4 | 1245.6 | -16.9% | 62.8/61.9 | +1.4% | 972.6/1183.4 | -17.8% | -17.8% | +20.3% |  |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=128] | 128 | single | 1304.6 | 1375.0 | -5.1% | 136.6/142.9 | -4.4% | 1167.9/1231.6 | -5.2% | -5.2% | +5.4% |  |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=256] | 1 | single | 1882.2 | 2278.9 | -17.4% | 12.4/16.2 | -23.4% | 1869.8/2262.2 | -17.3% | -17.3% | +21.1% |  |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=256] | 8 | single | 1925.4 | 2421.5 | -20.5% | 13.0/16.5 | -21.0% | 1912.4/2404.5 | -20.5% | -20.5% | +25.8% |  |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=256] | 16 | single | 1920.8 | 2397.5 | -19.9% | 14.0/16.3 | -14.3% | 1906.8/2380.9 | -19.9% | -19.9% | +24.8% |  |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=256] | 32 | single | 1952.6 | 2430.0 | -19.6% | 28.9/29.0 | -0.1% | 1923.6/2400.7 | -19.9% | -19.9% | +24.5% |  |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=256] | 64 | single | 2156.1 | 2446.9 | -11.9% | 62.8/61.9 | +1.4% | 2093.3/2384.5 | -12.2% | -12.2% | +13.5% |  |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=256] | 128 | single | 2904.9 | 2936.6 | -1.1% | 136.6/143.3 | -4.7% | 2768.2/2793.0 | -0.9% | -0.9% | +1.1% |  |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=512] | 1 | single | 3777.1 | 4501.2 | -16.1% | 12.4/15.9 | -21.6% | 3764.7/4484.1 | -16.0% | -16.0% | +19.2% |  |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=512] | 8 | single | 3850.4 | 4657.4 | -17.3% | 13.0/16.3 | -20.1% | 3837.4/4640.7 | -17.3% | -17.3% | +21.0% |  |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=512] | 16 | single | 3842.2 | 4726.9 | -18.7% | 14.0/16.7 | -16.1% | 3828.2/4709.9 | -18.7% | -18.7% | +23.0% |  |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=512] | 32 | single | 3959.2 | 4748.5 | -16.6% | 28.9/29.3 | -1.4% | 3930.3/4718.8 | -16.7% | -16.7% | +19.9% |  |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=512] | 64 | single | 5153.3 | 4922.2 | +4.7% | 62.8/62.3 | +0.9% | 5090.5/4859.6 | +4.7% | +4.7% | -4.5% |  |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=512] | 128 | single | 7383.8 | 7223.9 | +2.2% | 136.6/142.7 | -4.3% | 7247.1/7080.9 | +2.3% | +2.3% | -2.2% |  |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=128] | 1 | single | 942.9 | 1130.6 | -16.6% | 12.3/15.9 | -22.3% | 930.5/1114.3 | -16.5% | -16.5% | +19.9% |  |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=128] | 8 | single | 973.6 | 1189.8 | -18.2% | 20.9/21.9 | -4.4% | 952.7/1167.6 | -18.4% | -18.4% | +22.2% |  |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=128] | 16 | single | 991.3 | 1211.7 | -18.2% | 40.2/42.4 | -5.1% | 951.0/1169.0 | -18.7% | -18.7% | +22.2% |  |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=128] | 32 | single | 1037.6 | 1262.5 | -17.8% | 84.3/88.0 | -4.2% | 953.3/1174.0 | -18.8% | -18.8% | +21.7% |  |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=128] | 64 | single | 1307.7 | 1384.9 | -5.6% | 182.0/192.8 | -5.6% | 1125.6/1191.7 | -5.5% | -5.5% | +5.9% |  |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=128] | 128 | single | 1775.4 | 2404.3 | -26.2% | 367.9/392.9 | -6.4% | 1407.4/2011.0 | -30.0% | -30.0% | +35.4% |  |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=256] | 1 | single | 1882.1 | 2225.0 | -15.4% | 12.3/15.4 | -19.6% | 1869.8/2209.3 | -15.4% | -15.4% | +18.2% |  |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=256] | 8 | single | 1933.4 | 2372.9 | -18.5% | 20.9/21.7 | -3.7% | 1912.5/2350.9 | -18.6% | -18.6% | +22.7% |  |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=256] | 16 | single | 1949.0 | 2350.7 | -17.1% | 40.2/42.5 | -5.4% | 1908.8/2308.1 | -17.3% | -17.3% | +20.6% |  |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=256] | 32 | single | 2049.4 | 2428.8 | -15.6% | 84.3/87.8 | -4.1% | 1965.1/2340.8 | -16.1% | -16.1% | +18.5% |  |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=256] | 64 | single | 2674.4 | 2547.3 | +5.0% | 182.0/192.9 | -5.6% | 2492.3/2354.0 | +5.9% | +5.9% | -4.8% |  |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=256] | 128 | single | 3454.1 | 4785.6 | -27.8% | 367.9/393.0 | -6.4% | 3086.1/4392.3 | -29.7% | -29.7% | +38.6% |  |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=512] | 1 | single | 3777.0 | 4569.8 | -17.3% | 12.3/16.2 | -23.7% | 3764.7/4553.2 | -17.3% | -17.3% | +21.0% |  |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=512] | 8 | single | 3859.0 | 4833.3 | -20.2% | 20.9/21.8 | -4.1% | 3838.1/4811.2 | -20.2% | -20.2% | +25.2% |  |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=512] | 16 | single | 3871.3 | 4853.0 | -20.2% | 40.2/42.9 | -6.1% | 3831.1/4809.9 | -20.3% | -20.3% | +25.4% |  |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=512] | 32 | single | 4377.5 | 4894.2 | -10.6% | 84.3/88.2 | -4.4% | 4293.2/4805.7 | -10.7% | -10.7% | +11.8% |  |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=512] | 64 | single | 6010.1 | 5603.0 | +7.3% | 182.0/192.9 | -5.6% | 5828.0/5409.7 | +7.7% | +7.7% | -6.8% |  |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=512] | 128 | single | 8324.7 | 10759.8 | -22.6% | 367.9/393.4 | -6.5% | 7956.6/10365.9 | -23.2% | -23.2% | +29.3% |  |
| openai-community/gpt2 [max_new_tokens=128, seq_len=128] | 1 | single | 760.7 | 778.1 | -2.2% | 6.3/7.1 | -10.9% | 754.4/770.7 | -2.1% | -2.1% | +2.3% | ⚠예측기 미검증 구조 |
| openai-community/gpt2 [max_new_tokens=128, seq_len=128] | 8 | single | 776.1 | 813.8 | -4.6% | 7.8/9.3 | -16.1% | 768.3/804.1 | -4.5% | -4.5% | +4.9% | ⚠예측기 미검증 구조 |
| openai-community/gpt2 [max_new_tokens=128, seq_len=128] | 16 | single | 780.7 | 821.8 | -5.0% | 11.2/16.6 | -32.7% | 769.5/804.8 | -4.4% | -4.4% | +5.3% | ⚠예측기 미검증 구조 |
| openai-community/gpt2 [max_new_tokens=128, seq_len=128] | 32 | single | 919.9 | 844.3 | +9.0% | 27.9/43.0 | -35.1% | 892.0/800.2 | +11.5% | +11.5% | -8.2% | ⚠예측기 미검증 구조 |
| openai-community/gpt2 [max_new_tokens=128, seq_len=128] | 64 | single | 1195.7 | 1311.8 | -8.9% | 68.5/103.2 | -33.6% | 1127.1/1208.6 | -6.7% | -6.7% | +9.7% | ⚠예측기 미검증 구조 |
| openai-community/gpt2 [max_new_tokens=128, seq_len=128] | 128 | single | 2342.8 | 2548.6 | -8.1% | 161.5/216.3 | -25.3% | 2181.3/2332.3 | -6.5% | -6.5% | +8.8% | ⚠예측기 미검증 구조 |
| openai-community/gpt2 [max_new_tokens=128, seq_len=256] | 1 | single | 762.9 | 789.0 | -3.3% | 6.4/6.9 | -6.9% | 756.4/781.9 | -3.3% | -3.3% | +3.4% | ⚠예측기 미검증 구조 |
| openai-community/gpt2 [max_new_tokens=128, seq_len=256] | 8 | single | 781.3 | 833.9 | -6.3% | 11.2/16.6 | -32.8% | 770.2/816.9 | -5.7% | -5.7% | +6.7% | ⚠예측기 미검증 구조 |
| openai-community/gpt2 [max_new_tokens=128, seq_len=256] | 16 | single | 810.4 | 847.5 | -4.4% | 35.9/42.5 | -15.5% | 774.5/804.9 | -3.8% | -3.8% | +4.6% | ⚠예측기 미검증 구조 |
| openai-community/gpt2 [max_new_tokens=128, seq_len=256] | 32 | steady | 1238.2 | 1092.9 | +13.3% | 94.1/103.3 | -9.0% | 1144.1/989.2 | +15.7% | +15.7% | -11.7% | ⚠예측기 미검증 구조 |
| openai-community/gpt2 [max_new_tokens=128, seq_len=256] | 64 | single | 2025.5 | 2093.9 | -3.3% | 195.6/214.9 | -9.0% | 1829.8/1877.6 | -2.5% | -2.5% | +3.4% | ⚠예측기 미검증 구조 |
| openai-community/gpt2 [max_new_tokens=128, seq_len=256] | 128 | single | 3967.4 | 4058.7 | -2.2% | 399.4/437.6 | -8.7% | 3568.0/3616.9 | -1.4% | -1.4% | +2.3% | ⚠예측기 미검증 구조 |
| openai-community/gpt2 [max_new_tokens=128, seq_len=512] | 1 | single | 6.6 | 784.2 | — | —/7.7 | — | —/776.3 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2 [max_new_tokens=128, seq_len=512] | 8 | single | 37.7 | 832.8 | — | —/42.4 | — | —/790.6 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2 [max_new_tokens=128, seq_len=512] | 16 | single | 82.9 | 1005.1 | — | —/105.2 | — | —/900.6 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2 [max_new_tokens=128, seq_len=512] | 32 | single | 173.2 | 1892.7 | — | —/220.1 | — | —/1672.3 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2 [max_new_tokens=128, seq_len=512] | 64 | single | 362.3 | 3622.0 | — | —/441.1 | — | —/3183.3 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2 [max_new_tokens=128, seq_len=512] | 128 | single | 767.3 | 7037.9 | — | —/869.1 | — | —/6170.5 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2 [max_new_tokens=256, seq_len=128] | 1 | single | 1523.0 | 1563.9 | -2.6% | 6.3/7.3 | -13.9% | 1516.7/1556.1 | -2.5% | -2.5% | +2.7% | ⚠예측기 미검증 구조 |
| openai-community/gpt2 [max_new_tokens=256, seq_len=128] | 8 | single | 1552.2 | 1606.9 | -3.4% | 7.8/9.6 | -18.3% | 1544.4/1597.1 | -3.3% | -3.3% | +3.5% | ⚠예측기 미검증 구조 |
| openai-community/gpt2 [max_new_tokens=256, seq_len=128] | 16 | single | 1561.3 | 1621.1 | -3.7% | 11.2/16.7 | -32.9% | 1550.1/1604.0 | -3.4% | -3.4% | +3.8% | ⚠예측기 미검증 구조 |
| openai-community/gpt2 [max_new_tokens=256, seq_len=128] | 32 | single | 2072.0 | 1832.7 | +13.1% | 27.9/43.3 | -35.7% | 2044.1/1789.0 | +14.3% | +14.3% | -11.6% | ⚠예측기 미검증 구조 |
| openai-community/gpt2 [max_new_tokens=256, seq_len=128] | 64 | single | 3037.2 | 3156.5 | -3.8% | 68.5/102.5 | -33.1% | 2968.6/3052.9 | -2.8% | -2.8% | +3.9% | ⚠예측기 미검증 구조 |
| openai-community/gpt2 [max_new_tokens=256, seq_len=128] | 128 | single | 5933.4 | 6036.9 | -1.7% | 161.5/211.9 | -23.8% | 5771.9/5824.7 | -0.9% | -0.9% | +1.7% | ⚠예측기 미검증 구조 |
| openai-community/gpt2 [max_new_tokens=256, seq_len=256] | 1 | single | 1527.2 | 1568.1 | -2.6% | 6.4/7.4 | -13.3% | 1520.7/1560.3 | -2.5% | -2.5% | +2.7% | ⚠예측기 미검증 구조 |
| openai-community/gpt2 [max_new_tokens=256, seq_len=256] | 8 | single | 1559.4 | 1618.8 | -3.7% | 11.2/16.3 | -31.6% | 1548.2/1602.2 | -3.4% | -3.4% | +3.8% | ⚠예측기 미검증 구조 |
| openai-community/gpt2 [max_new_tokens=256, seq_len=256] | 16 | single | 1596.1 | 1638.1 | -2.6% | 35.9/42.0 | -14.6% | 1560.2/1595.8 | -2.2% | -2.2% | +2.6% | ⚠예측기 미검증 구조 |
| openai-community/gpt2 [max_new_tokens=256, seq_len=256] | 32 | single | 2644.3 | 2401.7 | +10.1% | 94.1/102.7 | -8.4% | 2550.2/2298.9 | +10.9% | +10.9% | -9.2% | ⚠예측기 미검증 구조 |
| openai-community/gpt2 [max_new_tokens=256, seq_len=256] | 64 | single | 4575.2 | 4677.0 | -2.2% | 195.6/216.0 | -9.5% | 4379.6/4459.4 | -1.8% | -1.8% | +2.2% | ⚠예측기 미검증 구조 |
| openai-community/gpt2 [max_new_tokens=256, seq_len=256] | 128 | single | 8955.6 | 9008.0 | -0.6% | 399.4/440.8 | -9.4% | 8556.2/8566.9 | -0.1% | -0.1% | +0.6% | ⚠예측기 미검증 구조 |
| openai-community/gpt2 [max_new_tokens=256, seq_len=512] | 1 | single | 6.6 | 1538.0 | — | —/7.7 | — | —/1530.0 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2 [max_new_tokens=256, seq_len=512] | 8 | single | 37.7 | 1627.2 | — | —/43.0 | — | —/1583.6 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2 [max_new_tokens=256, seq_len=512] | 16 | single | 82.9 | 2055.8 | — | —/104.0 | — | —/1951.7 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2 [max_new_tokens=256, seq_len=512] | 32 | single | 173.2 | 3843.7 | — | —/214.1 | — | —/3629.3 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2 [max_new_tokens=256, seq_len=512] | 64 | single | 362.3 | 7343.1 | — | —/434.1 | — | —/6905.8 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2 [max_new_tokens=256, seq_len=512] | 128 | single | 767.3 | 14580.4 | — | —/873.3 | — | —/13704.6 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2 [max_new_tokens=512, seq_len=128] | 1 | single | 5.5 | 3143.3 | — | —/7.2 | — | —/3135.9 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2 [max_new_tokens=512, seq_len=128] | 8 | single | 7.9 | 3234.9 | — | —/9.5 | — | —/3225.0 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2 [max_new_tokens=512, seq_len=128] | 16 | single | 14.1 | 3324.3 | — | —/16.7 | — | —/3307.3 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2 [max_new_tokens=512, seq_len=128] | 32 | single | 34.8 | 4844.3 | — | —/43.3 | — | —/4800.9 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2 [max_new_tokens=512, seq_len=128] | 64 | single | 79.0 | 8983.3 | — | —/103.9 | — | —/8879.1 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2 [max_new_tokens=512, seq_len=128] | 128 | single | 164.6 | 17304.8 | — | —/215.1 | — | —/17089.8 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2 [max_new_tokens=512, seq_len=256] | 1 | single | 5.8 | 3057.8 | — | —/6.9 | — | —/3050.6 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2 [max_new_tokens=512, seq_len=256] | 8 | single | 14.6 | 3159.4 | — | —/16.9 | — | —/3142.6 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2 [max_new_tokens=512, seq_len=256] | 16 | single | 36.4 | 3572.9 | — | —/42.6 | — | —/3530.0 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2 [max_new_tokens=512, seq_len=256] | 32 | single | 80.4 | 6128.6 | — | —/103.8 | — | —/6024.9 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2 [max_new_tokens=512, seq_len=256] | 64 | single | 166.8 | 11745.9 | — | —/215.9 | — | —/11529.9 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2 [max_new_tokens=512, seq_len=256] | 128 | single | 346.6 | 22782.2 | — | —/440.2 | — | —/22340.2 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2 [max_new_tokens=512, seq_len=512] | 1 | single | 6.6 | 3123.3 | — | —/7.8 | — | —/3115.2 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2 [max_new_tokens=512, seq_len=512] | 8 | single | 37.7 | 3241.9 | — | —/43.3 | — | —/3198.4 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2 [max_new_tokens=512, seq_len=512] | 16 | single | 82.9 | 4706.6 | — | —/104.3 | — | —/4601.7 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2 [max_new_tokens=512, seq_len=512] | 32 | single | 173.2 | 8969.0 | — | —/215.7 | — | —/8752.0 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2 [max_new_tokens=512, seq_len=512] | 64 | single | 362.3 | 17169.3 | — | —/440.6 | — | —/16728.4 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2 [max_new_tokens=512, seq_len=512] | 128 | single | 767.3 | 33452.2 | — | —/869.3 | — | —/32579.2 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=128] | 1 | single | 1080.9 | 1424.0 | -24.1% | 9.3/11.8 | -21.1% | 1071.6/1412.1 | -24.1% | -24.1% | +31.7% | ⚠예측기 미검증 구조 |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=128] | 8 | single | 1116.3 | 1497.6 | -25.5% | 12.9/19.9 | -34.9% | 1103.4/1477.5 | -25.3% | -25.3% | +34.2% | ⚠예측기 미검증 구조 |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=128] | 16 | single | 1257.8 | 1520.3 | -17.3% | 25.3/42.1 | -40.0% | 1232.5/1477.8 | -16.6% | -16.6% | +20.9% | ⚠예측기 미검증 구조 |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=128] | 32 | single | 1735.1 | 1885.7 | -8.0% | 78.5/117.8 | -33.3% | 1656.6/1767.7 | -6.3% | -6.3% | +8.7% | ⚠예측기 미검증 구조 |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=128] | 64 | single | 2721.8 | 3397.4 | -19.9% | 197.7/257.4 | -23.2% | 2524.1/3139.2 | -19.6% | -19.6% | +24.8% | ⚠예측기 미검증 구조 |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=128] | 128 | single | 6216.7 | 6488.5 | -4.2% | 417.9/540.2 | -22.6% | 5798.7/5946.8 | -2.5% | -2.5% | +4.4% | ⚠예측기 미검증 구조 |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=256] | 1 | single | 1082.8 | 1441.3 | -24.9% | 9.5/12.0 | -21.1% | 1073.3/1429.2 | -24.9% | -24.9% | +33.1% | ⚠예측기 미검증 구조 |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=256] | 8 | single | 1171.9 | 1525.7 | -23.2% | 30.0/42.9 | -30.1% | 1141.9/1483.6 | -23.0% | -23.0% | +30.2% | ⚠예측기 미검증 구조 |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=256] | 16 | single | 1482.1 | 1680.3 | -11.8% | 112.3/116.8 | -3.8% | 1369.8/1563.1 | -12.4% | -12.4% | +13.4% | ⚠예측기 미검증 구조 |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=256] | 32 | steady | 2835.7 | 2871.4 | -1.2% | 244.7/262.2 | -6.7% | 2591.0/2608.9 | -0.7% | -0.7% | +1.3% | ⚠예측기 미검증 구조 |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=256] | 64 | single | 5038.8 | 5471.8 | -7.9% | 509.7/544.4 | -6.4% | 4529.1/4927.5 | -8.1% | -8.1% | +8.6% | ⚠예측기 미검증 구조 |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=256] | 128 | single | 10395.5 | 10402.8 | -0.1% | 1020.3/1069.8 | -4.6% | 9375.1/9330.0 | +0.5% | +0.5% | +0.1% | ⚠예측기 미검증 구조 |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=512] | 1 | single | 13.7 | 1434.1 | — | —/12.9 | — | —/1420.8 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=512] | 8 | single | 119.8 | 1597.5 | — | —/116.0 | — | —/1481.3 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=512] | 16 | single | 254.7 | 2602.6 | — | —/260.4 | — | —/2342.1 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=512] | 32 | single | 532.3 | 4932.9 | — | —/543.4 | — | —/4389.4 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=512] | 64 | single | 1080.0 | 9362.0 | — | —/1073.8 | — | —/8290.7 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=128] | 1 | single | 2162.5 | 2911.0 | -25.7% | 9.3/12.3 | -24.0% | 2153.1/2898.3 | -25.7% | -25.7% | +34.6% | ⚠예측기 미검증 구조 |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=128] | 8 | single | 2266.6 | 2983.0 | -24.0% | 12.9/19.9 | -35.1% | 2253.6/2962.9 | -23.9% | -23.9% | +31.6% | ⚠예측기 미검증 구조 |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=128] | 16 | single | 2637.7 | 3084.4 | -14.5% | 25.3/42.4 | -40.4% | 2612.4/3041.2 | -14.1% | -14.1% | +16.9% | ⚠예측기 미검증 구조 |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=128] | 32 | single | 4342.7 | 4508.3 | -3.7% | 78.5/115.7 | -32.1% | 4264.2/4392.8 | -2.9% | -2.9% | +3.8% | ⚠예측기 미검증 구조 |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=128] | 64 | single | 7278.9 | 8236.9 | -11.6% | 197.7/257.9 | -23.3% | 7081.2/7978.9 | -11.3% | -11.3% | +13.2% | ⚠예측기 미검증 구조 |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=128] | 128 | single | 15651.5 | 15863.7 | -1.3% | 417.9/536.9 | -22.2% | 15233.6/15328.1 | -0.6% | -0.6% | +1.4% | ⚠예측기 미검증 구조 |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=256] | 1 | single | 2166.1 | 2881.3 | -24.8% | 9.5/12.1 | -21.5% | 2156.6/2868.7 | -24.8% | -24.8% | +33.0% | ⚠예측기 미검증 구조 |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=256] | 8 | single | 2361.0 | 2949.3 | -19.9% | 30.0/42.0 | -28.6% | 2331.1/2907.2 | -19.8% | -19.8% | +24.9% | ⚠예측기 미검증 구조 |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=256] | 16 | single | 3000.2 | 3613.0 | -17.0% | 112.3/115.9 | -3.1% | 2887.8/3496.6 | -17.4% | -17.4% | +20.4% | ⚠예측기 미검증 구조 |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=256] | 32 | single | 6385.0 | 6384.3 | +0.0% | 244.7/258.2 | -5.2% | 6140.3/6125.8 | +0.2% | +0.2% | -0.0% | ⚠예측기 미검증 구조 |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=256] | 64 | single | 11616.9 | 12062.4 | -3.7% | 509.7/539.5 | -5.5% | 11107.2/11521.1 | -3.6% | -3.6% | +3.8% | ⚠예측기 미검증 구조 |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=256] | 128 | single | 23434.9 | 23222.5 | +0.9% | 1020.3/1067.8 | -4.5% | 22414.6/22154.3 | +1.2% | +1.2% | -0.9% | ⚠예측기 미검증 구조 |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=512] | 1 | single | 13.7 | 2824.7 | — | —/13.3 | — | —/2810.8 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=512] | 8 | single | 119.8 | 3251.9 | — | —/117.7 | — | —/3132.9 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=512] | 16 | single | 254.7 | 5435.9 | — | —/258.1 | — | —/5176.0 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=512] | 32 | single | 532.3 | 10235.0 | — | —/542.3 | — | —/9692.0 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=512] | 64 | single | 1080.0 | 19433.1 | — | —/1071.6 | — | —/18363.4 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=128] | 1 | single | 9.4 | 5586.0 | — | —/11.8 | — | —/5574.1 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=128] | 8 | single | 21.6 | 5825.4 | — | —/19.8 | — | —/5805.3 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=128] | 16 | single | 46.9 | 7399.8 | — | —/43.5 | — | —/7355.9 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=128] | 32 | single | 114.2 | 12405.7 | — | —/116.7 | — | —/12288.4 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=128] | 64 | single | 245.7 | 23064.6 | — | —/256.8 | — | —/22808.6 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=128] | 128 | single | 503.9 | 44945.3 | — | —/543.2 | — | —/44405.2 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=256] | 1 | single | 10.6 | 5700.1 | — | —/12.2 | — | —/5687.6 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=256] | 8 | single | 48.2 | 6091.5 | — | —/42.3 | — | —/6048.7 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=256] | 16 | single | 116.2 | 8800.2 | — | —/117.1 | — | —/8683.6 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=256] | 32 | single | 247.9 | 16120.8 | — | —/259.7 | — | —/15860.1 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=256] | 64 | single | 510.2 | 30388.1 | — | —/540.5 | — | —/29848.0 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=256] | 128 | single | 1045.0 | 58949.7 | — | —/1067.4 | — | —/57882.0 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=512] | 1 | single | 13.7 | 5771.3 | — | —/13.3 | — | —/5757.5 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=512] | 8 | single | 119.8 | 7175.5 | — | —/117.4 | — | —/7057.2 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=512] | 16 | single | 254.7 | 12552.1 | — | —/260.9 | — | —/12291.3 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=512] | 32 | single | 532.3 | 23420.0 | — | —/541.6 | — | —/22885.9 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=512] | 64 | single | 1080.0 | 44678.2 | — | —/1073.1 | — | —/43604.5 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=128] | 1 | single | 2152.8 | 2857.6 | -24.7% | 16.4/23.0 | -28.5% | 2136.4/2834.4 | -24.6% | -24.6% | +32.7% | ⚠예측기 미검증 구조 |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=128] | 8 | single | 2209.0 | 3165.7 | -30.2% | 28.2/86.7 | -67.5% | 2180.8/3077.2 | -29.1% | -29.1% | +43.3% | ⚠예측기 미검증 구조 |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=128] | 16 | single | 2907.8 | 4228.5 | -31.2% | 108.7/209.5 | -48.1% | 2799.2/4019.7 | -30.4% | -30.4% | +45.4% | ⚠예측기 미검증 구조 |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=128] | 32 | single | 3917.5 | 6500.1 | -39.7% | 271.0/454.0 | -40.3% | 3646.5/6044.1 | -39.7% | -39.7% | +65.9% | ⚠예측기 미검증 구조 |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=128] | 64 | single | 9300.1 | 11048.0 | -15.8% | 624.8/1001.6 | -37.6% | 8675.3/10046.0 | -13.6% | -13.6% | +18.8% | ⚠예측기 미검증 구조 |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=256] | 1 | single | 2143.8 | 2838.5 | -24.5% | 16.6/23.1 | -27.9% | 2127.2/2814.9 | -24.4% | -24.4% | +32.4% | ⚠예측기 미검증 구조 |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=256] | 8 | single | 2412.0 | 3866.8 | -37.6% | 147.2/209.3 | -29.7% | 2264.8/3657.0 | -38.1% | -38.1% | +60.3% | ⚠예측기 미검증 구조 |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=256] | 16 | single | 4492.9 | 5693.2 | -21.1% | 364.8/455.7 | -19.9% | 4128.0/5237.7 | -21.2% | -21.2% | +26.7% | ⚠예측기 미검증 구조 |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=256] | 32 | steady | 7460.8 | 9620.0 | -22.4% | 767.5/985.8 | -22.2% | 6693.3/8632.6 | -22.5% | -22.5% | +28.9% | ⚠예측기 미검증 구조 |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=256] | 64 | single | 15922.1 | 17244.2 | -7.7% | 1567.2/1887.3 | -17.0% | 14354.9/15356.6 | -6.5% | -6.5% | +8.3% | ⚠예측기 미검증 구조 |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=512] | 1 | single | 51.4 | 2790.3 | — | —/36.5 | — | —/2754.3 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=512] | 8 | single | 464.9 | 5319.8 | — | —/457.6 | — | —/4860.3 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=512] | 16 | single | 966.0 | 8871.1 | — | —/1000.2 | — | —/7870.5 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=512] | 32 | single | 2000.5 | 15836.5 | — | —/1888.5 | — | —/13945.9 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=128] | 1 | single | 4307.1 | 5596.4 | -23.0% | 16.4/22.3 | -26.2% | 4290.7/5573.8 | -23.0% | -23.0% | +29.9% | ⚠예측기 미검증 구조 |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=128] | 8 | single | 4496.5 | 6837.5 | -34.2% | 28.2/85.7 | -67.1% | 4468.4/6752.4 | -33.8% | -33.8% | +52.1% | ⚠예측기 미검증 구조 |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=128] | 16 | single | 7068.6 | 9499.5 | -25.6% | 108.7/205.8 | -47.2% | 6959.9/9293.3 | -25.1% | -25.1% | +34.4% | ⚠예측기 미검증 구조 |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=128] | 32 | single | 10657.0 | 15174.0 | -29.8% | 271.0/452.8 | -40.1% | 10385.9/14720.9 | -29.4% | -29.4% | +42.4% | ⚠예측기 미검증 구조 |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=128] | 64 | single | 23745.7 | 26484.5 | -10.3% | 624.8/986.4 | -36.7% | 23120.9/25486.7 | -9.3% | -9.3% | +11.5% | ⚠예측기 미검증 구조 |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=256] | 1 | single | 4288.8 | 5697.8 | -24.7% | 16.6/22.8 | -27.0% | 4272.1/5674.7 | -24.7% | -24.7% | +32.9% | ⚠예측기 미검증 구조 |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=256] | 8 | single | 4787.6 | 8144.4 | -41.2% | 147.2/209.3 | -29.7% | 4640.4/7934.6 | -41.5% | -41.5% | +70.1% | ⚠예측기 미검증 구조 |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=256] | 16 | single | 9996.5 | 12208.2 | -18.1% | 364.8/455.1 | -19.8% | 9631.7/11754.6 | -18.1% | -18.1% | +22.1% | ⚠예측기 미검증 구조 |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=256] | 32 | single | 17274.7 | 20973.0 | -17.6% | 767.5/991.5 | -22.6% | 16507.2/19981.1 | -17.4% | -17.4% | +21.4% | ⚠예측기 미검증 구조 |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=512] | 1 | single | 51.4 | 5606.2 | — | —/35.7 | — | —/5570.0 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=512] | 8 | single | 464.9 | 10863.4 | — | —/460.0 | — | —/10404.5 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=512] | 16 | single | 966.0 | 18130.5 | — | —/1005.7 | — | —/17124.3 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=512] | 32 | single | 2000.5 | 32554.1 | — | —/1892.3 | — | —/30658.2 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=128] | 1 | single | 27.4 | 11002.2 | — | —/22.2 | — | —/10979.6 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=128] | 8 | single | 87.0 | 16049.5 | — | —/86.0 | — | —/15963.2 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=128] | 16 | single | 205.7 | 23975.5 | — | —/208.1 | — | —/23766.8 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=128] | 32 | single | 447.3 | 40643.4 | — | —/455.2 | — | —/40185.9 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=256] | 1 | single | 34.1 | 11252.7 | — | —/23.0 | — | —/11229.2 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=256] | 8 | single | 209.2 | 18584.8 | — | —/208.4 | — | —/18375.4 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=256] | 16 | single | 452.4 | 29406.5 | — | —/454.6 | — | —/28948.8 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=256] | 32 | single | 936.7 | 51772.4 | — | —/999.0 | — | —/50775.6 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=512] | 1 | single | 51.4 | 11222.5 | — | —/36.9 | — | —/11185.3 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=512] | 8 | single | 464.9 | 23830.2 | — | —/459.0 | — | —/23369.5 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=512] | 16 | single | 966.0 | 40646.5 | — | —/1003.7 | — | —/39640.4 | — | — | — | 제외: prefill_fallback |

### 6.2 generate — 모델별 평균 절대오차 (범위), 배치 1 과 배치 8 이상

| model | 구분 | n | 요청 지연 | prefill | decode(토큰당 TPOT) |
|---|---|---|---|---|---|
| Qwen/Qwen2-1.5B | 배치 1 | 9 | 14.3% (11.9~16.8) | 35.8% (22.9~43.5) | 14.2% (11.7~16.7) |
| Qwen/Qwen2-1.5B | 배치 ≥ 8 | 45 | 20.1% (0.4~39.4) | 20.2% (8.2~35.6) | 21.8% (1.1~39.5) |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 | 배치 1 | 9 | 20.3% (19.0~22.0) | 30.8% (15.7~45.6) | 20.3% (19.0~22.0) |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 | 배치 ≥ 8 | 45 | 21.2% (2.8~38.3) | 40.5% (9.6~73.1) | 24.5% (1.7~41.9) |
| facebook/opt-125m | 배치 1 | 9 | 5.2% (4.0~7.3) | 14.2% (8.3~18.4) | 5.2% (3.9~7.2) |
| facebook/opt-125m | 배치 ≥ 8 | 45 | 12.6% (0.1~26.3) | 13.3% (3.8~19.3) | 13.5% (0.9~28.1) |
| google-t5/t5-3b | 배치 1 | 9 | 6.2% (3.7~8.2) | 9.1% (3.4~15.2) | 6.4% (3.8~8.6) |
| google-t5/t5-3b | 배치 ≥ 8 | 29 | 18.8% (0.2~43.0) | 6.1% (1.4~7.6) | 19.6% (1.0~47.7) |
| google-t5/t5-base | 배치 1 | 9 | 19.8% (18.5~21.2) | 12.9% (8.7~17.7) | 19.9% (18.5~21.2) |
| google-t5/t5-base | 배치 ≥ 8 | 45 | 14.8% (0.1~38.7) | 6.0% (0.1~14.9) | 15.5% (0.1~45.8) |
| google-t5/t5-small | 배치 1 | 9 | 16.9% (15.4~18.0) | 21.8% (19.6~23.7) | 16.8% (15.4~18.0) |
| google-t5/t5-small | 배치 ≥ 8 | 45 | 15.5% (1.1~27.8) | 8.7% (0.1~21.1) | 15.8% (0.9~30.0) |
| openai-community/gpt2 | 배치 1 | 4 | 2.7% (2.2~3.3) | 11.2% (6.9~13.9) | 2.6% (2.1~3.3) |
| openai-community/gpt2 | 배치 ≥ 8 | 20 | 5.5% (0.6~13.3) | 21.8% (8.4~35.7) | 5.3% (0.1~15.7) |
| openai-community/gpt2-medium | 배치 1 | 4 | 24.9% (24.1~25.7) | 21.9% (21.1~24.0) | 24.9% (24.1~25.7) |
| openai-community/gpt2-medium | 배치 ≥ 8 | 20 | 10.8% (0.0~25.5) | 20.3% (3.1~40.4) | 10.5% (0.2~25.3) |
| openai-community/gpt2-xl | 배치 1 | 4 | 24.2% (23.0~24.7) | 27.4% (26.2~28.5) | 24.2% (23.0~24.7) |
| openai-community/gpt2-xl | 배치 ≥ 8 | 15 | 25.5% (7.7~41.2) | 36.4% (17.0~67.5) | 25.0% (6.5~41.5) |

### 6.3 오차가 어디서 나나 — prefill vs decode (부호 있는 오차의 중앙값)

| model | n | prefill 오차 중앙값 | decode 오차 중앙값 | 더 큰 쪽 |
|---|---|---|---|---|
| Qwen/Qwen2-1.5B | 54 | +21.5% | +12.2% | prefill |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 | 54 | +35.8% | -14.1% | prefill |
| facebook/opt-125m | 54 | -13.6% | -3.3% | prefill |
| google-t5/t5-3b | 38 | -5.9% | -6.4% | decode |
| google-t5/t5-base | 54 | -5.7% | -15.5% | decode |
| google-t5/t5-small | 54 | -6.2% | -17.8% | decode |
| openai-community/gpt2 | 24 | -15.8% | -2.5% | prefill |
| openai-community/gpt2-medium | 24 | -22.4% | -13.2% | prefill |
| openai-community/gpt2-xl | 19 | -29.7% | -24.6% | prefill |

→ 예측기 담당에게 넘길 근거다. 부호가 +면 예측이 실측보다 크다 (과대 예측).

### 6.4 이미지 — 해상도별 처리량 오차 (예측 vs A)

| model | 해상도 | n | 평균 절대오차 (범위) | 비고 |
|---|---|---|---|---|
| microsoft/resnet-18 | 128 | 6 | 26.7% (3.0~41.6) | 224 외 해상도는 예측기 미검증 구간 (예측기는 경고만 낸다) |
| microsoft/resnet-18 | 224 | 6 | 18.3% (3.6~41.3) |  |
| microsoft/resnet-18 | 256 | 6 | 15.1% (4.4~39.1) | 224 외 해상도는 예측기 미검증 구간 (예측기는 경고만 낸다) |
| microsoft/resnet-18 | 512 | 6 | 9.5% (1.0~39.7) | 224 외 해상도는 예측기 미검증 구간 (예측기는 경고만 낸다) |
| microsoft/resnet-50 | 128 | 6 | 25.4% (13.3~32.1) | 224 외 해상도는 예측기 미검증 구간 (예측기는 경고만 낸다) |
| microsoft/resnet-50 | 224 | 6 | 16.9% (6.5~30.3) |  |
| microsoft/resnet-50 | 256 | 6 | 13.2% (5.1~27.5) | 224 외 해상도는 예측기 미검증 구간 (예측기는 경고만 낸다) |
| microsoft/resnet-50 | 512 | 6 | 7.4% (1.4~22.2) | 224 외 해상도는 예측기 미검증 구간 (예측기는 경고만 낸다) |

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

