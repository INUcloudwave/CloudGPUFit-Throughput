# 예측 처리량 vs 실측 처리량 — 예측 타깃 g7.2xlarge (NVIDIA RTX PRO 4500 Blackwell Server Edition) / 실측 g7.2xlarge (NVIDIA RTX PRO 4500 Blackwell Server Edition)

> 처리량 정의: 초당 처리 건수(rps) = batch ÷ 1회 forward 벽시계 시간 (H2D·D2H 포함).  
> 한 건 = 입력 1개 (이미지 1장 / 128토큰 문장 1개 / 오디오 2초). 토큰/초가 아니며, 디코딩(generate)은 포함하지 않는다.  
> 오차율 = |예측 − 실측| ÷ 실측. 실측 = 평형 지속 처리량 C (thermal_mode=warm, 평형 판정 통과).  
> 오차율은 예측기 출력과 실제 인스턴스 실측의 차이이며, 예측기 내부 ML 모델의 학습 오차가 아니다.

측정: 2026-11-15T18:18:12.908526+00:00, torch 2.7.1+cu128, driver 595.112.07
실측 행 540개 (ok 540 / oom 0 / error 0 / dry_run 0), 예측 성공 516개
중복으로 버린 실측 행: 0

## 1. 처리량 ★
| model | batch | n | 예측 P | A 중앙값 | C 중앙값 | C 평균 ± 표준편차 | C CV | P/C | 오차율(%) | 평형 판정 |
|---|---|---|---|---|---|---|---|---|---|---|
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=128] | 1 | 1 | 0.47 | 0.57 | — | — | - | — | — | - |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=128] | 8 | 1 | 3.57 | 4.38 | — | — | - | — | — | - |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=128] | 16 | 1 | 7.05 | 8.54 | — | — | - | — | — | - |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=128] | 32 | 1 | 13.89 | 16.32 | — | — | - | — | — | - |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=128] | 64 | 1 | 24.67 | 25.80 | — | — | - | — | — | - |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=128] | 128 | 1 | 38.57 | 29.79 | — | — | - | — | — | - |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=256] | 1 | 1 | 0.47 | 0.57 | — | — | - | — | — | - |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=256] | 8 | 1 | 3.57 | 4.04 | — | — | - | — | — | - |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=256] | 16 | 1 | 6.96 | 8.20 | — | — | - | — | — | - |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=256] | 32 | 1 | 13.00 | 14.96 | 14.88 | 14.88 ± - | - | 0.874 | 12.6 | 통과 |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=256] | 64 | 1 | 19.94 | 18.02 | — | — | - | — | — | - |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=256] | 128 | 1 | 26.65 | 20.01 | — | — | - | — | — | - |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=512] | 1 | 1 | 0.48 | 0.56 | — | — | - | — | — | - |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=512] | 8 | 1 | 3.52 | 4.11 | — | — | - | — | — | - |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=512] | 16 | 1 | 6.54 | 7.84 | — | — | - | — | — | - |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=512] | 32 | 1 | 10.91 | 10.17 | — | — | - | — | — | - |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=512] | 64 | 1 | 13.99 | 11.42 | — | — | - | — | — | - |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=512] | 128 | 1 | 16.20 | 12.30 | — | — | - | — | — | - |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=128] | 1 | 1 | 0.24 | 0.28 | — | — | - | — | — | - |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=128] | 8 | 1 | 1.79 | 2.17 | — | — | - | — | — | - |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=128] | 16 | 1 | 3.57 | 4.26 | — | — | - | — | — | - |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=128] | 32 | 1 | 7.05 | 8.30 | — | — | - | — | — | - |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=128] | 64 | 1 | 12.06 | 11.64 | — | — | - | — | — | - |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=128] | 128 | 1 | 18.04 | 13.25 | — | — | - | — | — | - |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=256] | 1 | 1 | 0.24 | 0.28 | — | — | - | — | — | - |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=256] | 8 | 1 | 1.81 | 2.13 | — | — | - | — | — | - |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=256] | 16 | 1 | 3.57 | 4.20 | — | — | - | — | — | - |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=256] | 32 | 1 | 6.79 | 7.28 | — | — | - | — | — | - |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=256] | 64 | 1 | 10.23 | 8.72 | — | — | - | — | — | - |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=256] | 128 | 1 | 13.45 | 9.66 | — | — | - | — | — | - |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=512] | 1 | 1 | 0.24 | 0.28 | — | — | - | — | — | - |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=512] | 8 | 1 | 1.80 | 2.09 | — | — | - | — | — | - |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=512] | 16 | 1 | 3.41 | 4.01 | — | — | - | — | — | - |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=512] | 32 | 1 | 5.79 | 5.15 | — | — | - | — | — | - |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=512] | 64 | 1 | 7.56 | 5.81 | — | — | - | — | — | - |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=512] | 128 | 1 | 9.01 | 6.27 | — | — | - | — | — | - |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=128] | 1 | 1 | 0.12 | 0.14 | — | — | - | — | — | - |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=128] | 8 | 1 | 0.90 | 1.08 | — | — | - | — | — | - |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=128] | 16 | 1 | 1.80 | 2.16 | — | — | - | — | — | - |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=128] | 32 | 1 | 3.49 | 3.65 | — | — | - | — | — | - |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=128] | 64 | 1 | 5.43 | 4.59 | — | — | - | — | — | - |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=128] | 128 | 1 | 7.37 | 5.13 | — | — | - | — | — | - |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=256] | 1 | 1 | 0.12 | 0.14 | — | — | - | — | — | - |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=256] | 8 | 1 | 0.91 | 1.07 | — | — | - | — | — | - |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=256] | 16 | 1 | 1.78 | 2.10 | — | — | - | — | — | - |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=256] | 32 | 1 | 3.30 | 3.16 | — | — | - | — | — | - |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=256] | 64 | 1 | 4.71 | 3.68 | — | — | - | — | — | - |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=256] | 128 | 1 | 5.99 | 4.04 | — | — | - | — | — | - |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=512] | 1 | 1 | 0.12 | 0.14 | — | — | - | — | — | - |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=512] | 8 | 1 | 0.91 | 1.05 | — | — | - | — | — | - |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=512] | 16 | 1 | 1.71 | 1.90 | — | — | - | — | — | - |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=512] | 32 | 1 | 2.81 | 2.37 | — | — | - | — | — | - |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=512] | 64 | 1 | 3.63 | 2.66 | — | — | - | — | — | - |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=512] | 128 | 1 | 4.41 | 2.86 | — | — | - | — | — | - |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=128] | 1 | 1 | 0.60 | 0.73 | — | — | - | — | — | - |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=128] | 8 | 1 | 4.69 | 5.52 | — | — | - | — | — | - |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=128] | 16 | 1 | 9.21 | 10.90 | — | — | - | — | — | - |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=128] | 32 | 1 | 17.57 | 21.66 | — | — | - | — | — | - |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=128] | 64 | 1 | 31.40 | 29.38 | — | — | - | — | — | - |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=128] | 128 | 1 | 47.08 | 32.09 | — | — | - | — | — | - |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=256] | 1 | 1 | 0.60 | 0.71 | — | — | - | — | — | - |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=256] | 8 | 1 | 4.63 | 5.35 | — | — | - | — | — | - |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=256] | 16 | 1 | 8.91 | 10.46 | — | — | - | — | — | - |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=256] | 32 | 1 | 16.11 | 17.37 | 17.27 | 17.27 ± - | - | 0.932 | 6.8 | 통과 |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=256] | 64 | 1 | 24.96 | 20.23 | — | — | - | — | — | - |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=256] | 128 | 1 | 31.45 | 21.54 | — | — | - | — | — | - |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=512] | 1 | 1 | 0.61 | 0.72 | — | — | - | — | — | - |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=512] | 8 | 1 | 4.45 | 5.35 | — | — | - | — | — | - |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=512] | 16 | 1 | 8.09 | 9.54 | — | — | - | — | — | - |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=512] | 32 | 1 | 12.86 | 11.43 | — | — | - | — | — | - |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=512] | 64 | 1 | 16.82 | 12.57 | — | — | - | — | — | - |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=512] | 128 | 1 | 18.23 | 13.12 | — | — | - | — | — | - |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=128] | 1 | 1 | 0.30 | 0.36 | — | — | - | — | — | - |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=128] | 8 | 1 | 2.35 | 2.79 | — | — | - | — | — | - |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=128] | 16 | 1 | 4.65 | 5.56 | — | — | - | — | — | - |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=128] | 32 | 1 | 8.91 | 10.26 | — | — | - | — | — | - |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=128] | 64 | 1 | 15.44 | 12.96 | — | — | - | — | — | - |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=128] | 128 | 1 | 21.84 | 13.99 | — | — | - | — | — | - |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=256] | 1 | 1 | 0.30 | 0.36 | — | — | - | — | — | - |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=256] | 8 | 1 | 2.34 | 2.77 | — | — | - | — | — | - |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=256] | 16 | 1 | 4.58 | 5.62 | — | — | - | — | — | - |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=256] | 32 | 1 | 8.44 | 8.29 | — | — | - | — | — | - |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=256] | 64 | 1 | 12.97 | 9.59 | — | — | - | — | — | - |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=256] | 128 | 1 | 15.90 | 10.16 | — | — | - | — | — | - |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=512] | 1 | 1 | 0.30 | 0.36 | — | — | - | — | — | - |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=512] | 8 | 1 | 2.31 | 2.70 | — | — | - | — | — | - |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=512] | 16 | 1 | 4.27 | 4.76 | — | — | - | — | — | - |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=512] | 32 | 1 | 6.93 | 5.71 | — | — | - | — | — | - |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=512] | 64 | 1 | 9.37 | 6.29 | — | — | - | — | — | - |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=512] | 128 | 1 | 10.30 | 6.57 | — | — | - | — | — | - |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=128] | 1 | 1 | 0.15 | 0.18 | — | — | - | — | — | - |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=128] | 8 | 1 | 1.17 | 1.39 | — | — | - | — | — | - |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=128] | 16 | 1 | 2.32 | 2.78 | — | — | - | — | — | - |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=128] | 32 | 1 | 4.37 | 4.23 | — | — | - | — | — | - |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=128] | 64 | 1 | 6.96 | 4.99 | — | — | - | — | — | - |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=128] | 128 | 1 | 8.78 | 5.31 | — | — | - | — | — | - |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=256] | 1 | 1 | 0.15 | 0.18 | — | — | - | — | — | - |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=256] | 8 | 1 | 1.17 | 1.39 | — | — | - | — | — | - |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=256] | 16 | 1 | 2.28 | 2.65 | — | — | - | — | — | - |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=256] | 32 | 1 | 4.08 | 3.52 | — | — | - | — | — | - |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=256] | 64 | 1 | 6.02 | 3.97 | — | — | - | — | — | - |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=256] | 128 | 1 | 7.04 | 4.19 | — | — | - | — | — | - |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=512] | 1 | 1 | 0.15 | 0.18 | — | — | - | — | — | - |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=512] | 8 | 1 | 1.18 | 1.40 | — | — | - | — | — | - |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=512] | 16 | 1 | 2.14 | 2.18 | — | — | - | — | — | - |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=512] | 32 | 1 | 3.37 | 2.58 | — | — | - | — | — | - |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=512] | 64 | 1 | 4.59 | 2.83 | — | — | - | — | — | - |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=512] | 128 | 1 | 5.07 | 2.95 | — | — | - | — | — | - |
| facebook/opt-125m [max_new_tokens=128, seq_len=128] | 1 | 1 | 2.14 | 1.89 | — | — | - | — | — | - |
| facebook/opt-125m [max_new_tokens=128, seq_len=128] | 8 | 1 | 16.84 | 14.65 | — | — | - | — | — | - |
| facebook/opt-125m [max_new_tokens=128, seq_len=128] | 16 | 1 | 31.87 | 28.67 | — | — | - | — | — | - |
| facebook/opt-125m [max_new_tokens=128, seq_len=128] | 32 | 1 | 59.80 | 51.77 | — | — | - | — | — | - |
| facebook/opt-125m [max_new_tokens=128, seq_len=128] | 64 | 1 | 85.68 | 84.56 | — | — | - | — | — | - |
| facebook/opt-125m [max_new_tokens=128, seq_len=128] | 128 | 1 | 120.03 | 124.10 | — | — | - | — | — | - |
| facebook/opt-125m [max_new_tokens=128, seq_len=256] | 1 | 1 | 2.13 | 1.87 | — | — | - | — | — | - |
| facebook/opt-125m [max_new_tokens=128, seq_len=256] | 8 | 1 | 16.72 | 14.43 | — | — | - | — | — | - |
| facebook/opt-125m [max_new_tokens=128, seq_len=256] | 16 | 1 | 29.08 | 26.77 | — | — | - | — | — | - |
| facebook/opt-125m [max_new_tokens=128, seq_len=256] | 32 | 1 | 49.61 | 44.90 | 44.96 | 44.96 ± - | - | 1.103 | 10.3 | 통과 (연장 1) |
| facebook/opt-125m [max_new_tokens=128, seq_len=256] | 64 | 1 | 62.01 | 64.24 | — | — | - | — | — | - |
| facebook/opt-125m [max_new_tokens=128, seq_len=256] | 128 | 1 | 75.97 | 88.90 | — | — | - | — | — | - |
| facebook/opt-125m [max_new_tokens=128, seq_len=512] | 1 | 1 | 2.12 | 1.88 | — | — | - | — | — | - |
| facebook/opt-125m [max_new_tokens=128, seq_len=512] | 8 | 1 | 15.81 | 13.45 | — | — | - | — | — | - |
| facebook/opt-125m [max_new_tokens=128, seq_len=512] | 16 | 1 | 23.96 | 22.81 | — | — | - | — | — | - |
| facebook/opt-125m [max_new_tokens=128, seq_len=512] | 32 | 1 | 35.56 | 34.01 | — | — | - | — | — | - |
| facebook/opt-125m [max_new_tokens=128, seq_len=512] | 64 | 1 | 39.08 | 45.60 | — | — | - | — | — | - |
| facebook/opt-125m [max_new_tokens=128, seq_len=512] | 128 | 1 | 43.32 | 53.61 | — | — | - | — | — | - |
| facebook/opt-125m [max_new_tokens=256, seq_len=128] | 1 | 1 | 1.07 | 0.95 | — | — | - | — | — | - |
| facebook/opt-125m [max_new_tokens=256, seq_len=128] | 8 | 1 | 8.42 | 7.38 | — | — | - | — | — | - |
| facebook/opt-125m [max_new_tokens=256, seq_len=128] | 16 | 1 | 15.36 | 14.11 | — | — | - | — | — | - |
| facebook/opt-125m [max_new_tokens=256, seq_len=128] | 32 | 1 | 27.77 | 24.96 | — | — | - | — | — | - |
| facebook/opt-125m [max_new_tokens=256, seq_len=128] | 64 | 1 | 37.18 | 39.17 | — | — | - | — | — | - |
| facebook/opt-125m [max_new_tokens=256, seq_len=128] | 128 | 1 | 48.75 | 55.32 | — | — | - | — | — | - |
| facebook/opt-125m [max_new_tokens=256, seq_len=256] | 1 | 1 | 1.06 | 0.94 | — | — | - | — | — | - |
| facebook/opt-125m [max_new_tokens=256, seq_len=256] | 8 | 1 | 8.39 | 7.19 | — | — | - | — | — | - |
| facebook/opt-125m [max_new_tokens=256, seq_len=256] | 16 | 1 | 14.14 | 13.12 | — | — | - | — | — | - |
| facebook/opt-125m [max_new_tokens=256, seq_len=256] | 32 | 1 | 23.64 | 21.59 | — | — | - | — | — | - |
| facebook/opt-125m [max_new_tokens=256, seq_len=256] | 64 | 1 | 28.38 | 31.81 | — | — | - | — | — | - |
| facebook/opt-125m [max_new_tokens=256, seq_len=256] | 128 | 1 | 33.81 | 41.61 | — | — | - | — | — | - |
| facebook/opt-125m [max_new_tokens=256, seq_len=512] | 1 | 1 | 1.06 | 0.94 | — | — | - | — | — | - |
| facebook/opt-125m [max_new_tokens=256, seq_len=512] | 8 | 1 | 7.84 | 6.73 | — | — | - | — | — | - |
| facebook/opt-125m [max_new_tokens=256, seq_len=512] | 16 | 1 | 11.78 | 11.38 | — | — | - | — | — | - |
| facebook/opt-125m [max_new_tokens=256, seq_len=512] | 32 | 1 | 17.24 | 17.06 | — | — | - | — | — | - |
| facebook/opt-125m [max_new_tokens=256, seq_len=512] | 64 | 1 | 19.06 | 22.93 | — | — | - | — | — | - |
| facebook/opt-125m [max_new_tokens=256, seq_len=512] | 128 | 1 | 21.14 | 26.74 | — | — | - | — | — | - |
| facebook/opt-125m [max_new_tokens=512, seq_len=128] | 1 | 1 | 0.53 | 0.47 | — | — | - | — | — | - |
| facebook/opt-125m [max_new_tokens=512, seq_len=128] | 8 | 1 | 4.18 | 3.59 | — | — | - | — | — | - |
| facebook/opt-125m [max_new_tokens=512, seq_len=128] | 16 | 1 | 7.09 | 6.60 | — | — | - | — | — | - |
| facebook/opt-125m [max_new_tokens=512, seq_len=128] | 32 | 1 | 11.93 | 10.92 | — | — | - | — | — | - |
| facebook/opt-125m [max_new_tokens=512, seq_len=128] | 64 | 1 | 14.49 | 16.31 | — | — | - | — | — | - |
| facebook/opt-125m [max_new_tokens=512, seq_len=128] | 128 | 1 | 17.43 | 21.39 | — | — | - | — | — | - |
| facebook/opt-125m [max_new_tokens=512, seq_len=256] | 1 | 1 | 0.53 | 0.46 | — | — | - | — | — | - |
| facebook/opt-125m [max_new_tokens=512, seq_len=256] | 8 | 1 | 4.09 | 3.46 | — | — | - | — | — | - |
| facebook/opt-125m [max_new_tokens=512, seq_len=256] | 16 | 1 | 6.51 | 6.13 | — | — | - | — | — | - |
| facebook/opt-125m [max_new_tokens=512, seq_len=256] | 32 | 1 | 10.21 | 9.70 | — | — | - | — | — | - |
| facebook/opt-125m [max_new_tokens=512, seq_len=256] | 64 | 1 | 11.75 | 13.78 | — | — | - | — | — | - |
| facebook/opt-125m [max_new_tokens=512, seq_len=256] | 128 | 1 | 13.47 | 17.06 | — | — | - | — | — | - |
| facebook/opt-125m [max_new_tokens=512, seq_len=512] | 1 | 1 | 0.53 | 0.47 | — | — | - | — | — | - |
| facebook/opt-125m [max_new_tokens=512, seq_len=512] | 8 | 1 | 3.76 | 3.28 | — | — | - | — | — | - |
| facebook/opt-125m [max_new_tokens=512, seq_len=512] | 16 | 1 | 5.47 | 5.41 | — | — | - | — | — | - |
| facebook/opt-125m [max_new_tokens=512, seq_len=512] | 32 | 1 | 7.66 | 8.00 | — | — | - | — | — | - |
| facebook/opt-125m [max_new_tokens=512, seq_len=512] | 64 | 1 | 8.48 | 10.54 | — | — | - | — | — | - |
| facebook/opt-125m [max_new_tokens=512, seq_len=512] | 128 | 1 | 9.33 | 11.92 | — | — | - | — | — | - |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=128] | 1 | 1 | 0.43 | 0.42 | — | — | - | — | — | - |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=128] | 8 | 1 | 3.31 | 2.92 | — | — | - | — | — | - |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=128] | 16 | 1 | 6.52 | 6.26 | — | — | - | — | — | - |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=128] | 32 | 1 | 11.17 | 10.82 | — | — | - | — | — | - |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=128] | 64 | 1 | 16.48 | 11.80 | — | — | - | — | — | - |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=128] | 128 | 1 | 20.75 | 12.93 | — | — | - | — | — | - |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=256] | 1 | 1 | 0.22 | 0.21 | — | — | - | — | — | - |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=256] | 8 | 1 | 1.65 | 1.57 | — | — | - | — | — | - |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=256] | 16 | 1 | 3.10 | 3.17 | — | — | - | — | — | - |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=256] | 32 | 1 | 4.77 | 4.67 | — | — | - | — | — | - |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=256] | 64 | 1 | 6.33 | 5.06 | — | — | - | — | — | - |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=512] | 1 | 1 | 0.11 | 0.11 | — | — | - | — | — | - |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=512] | 8 | 1 | 0.80 | 0.80 | — | — | - | — | — | - |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=512] | 16 | 1 | 1.28 | 1.41 | — | — | - | — | — | - |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=512] | 32 | 1 | 1.70 | 1.80 | — | — | - | — | — | - |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=128] | 1 | 1 | 0.44 | 0.42 | — | — | - | — | — | - |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=128] | 8 | 1 | 3.27 | 3.11 | — | — | - | — | — | - |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=128] | 16 | 1 | 6.34 | 6.01 | — | — | - | — | — | - |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=128] | 32 | 1 | 9.90 | 6.82 | 6.77 | 6.77 ± - | - | 1.463 | 46.3 | 통과 |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=128] | 64 | 1 | 13.40 | 7.37 | — | — | - | — | — | - |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=256] | 1 | 1 | 0.22 | 0.21 | — | — | - | — | — | - |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=256] | 8 | 1 | 1.64 | 1.58 | — | — | - | — | — | - |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=256] | 16 | 1 | 3.05 | 2.84 | — | — | - | — | — | - |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=256] | 32 | 1 | 4.28 | 3.15 | — | — | - | — | — | - |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=256] | 64 | 1 | 5.49 | 3.42 | — | — | - | — | — | - |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=512] | 1 | 1 | 0.11 | 0.10 | — | — | - | — | — | - |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=512] | 8 | 1 | 0.80 | 0.79 | — | — | - | — | — | - |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=512] | 16 | 1 | 1.25 | 1.20 | — | — | - | — | — | - |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=512] | 32 | 1 | 1.57 | 1.32 | — | — | - | — | — | - |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=128] | 1 | 1 | 0.44 | 0.42 | — | — | - | — | — | - |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=128] | 8 | 1 | 3.17 | 3.08 | — | — | - | — | — | - |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=128] | 16 | 1 | 5.72 | 3.74 | — | — | - | — | — | - |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=128] | 32 | 1 | 7.23 | 4.17 | — | — | - | — | — | - |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=128] | 64 | 1 | 9.13 | 4.41 | — | — | - | — | — | - |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=256] | 1 | 1 | 0.22 | 0.21 | — | — | - | — | — | - |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=256] | 8 | 1 | 1.61 | 1.57 | — | — | - | — | — | - |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=256] | 16 | 1 | 2.81 | 1.85 | — | — | - | — | — | - |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=256] | 32 | 1 | 3.38 | 2.05 | — | — | - | — | — | - |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=512] | 1 | 1 | 0.11 | 0.11 | — | — | - | — | — | - |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=512] | 8 | 1 | 0.77 | 0.74 | — | — | - | — | — | - |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=512] | 16 | 1 | 1.16 | 0.84 | — | — | - | — | — | - |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=512] | 32 | 1 | 1.33 | 0.93 | — | — | - | — | — | - |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=128] | 1 | 1 | 0.88 | 0.78 | — | — | - | — | — | - |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=128] | 8 | 1 | 6.66 | 5.97 | — | — | - | — | — | - |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=128] | 16 | 1 | 13.30 | 11.87 | — | — | - | — | — | - |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=128] | 32 | 1 | 26.29 | 23.64 | — | — | - | — | — | - |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=128] | 64 | 1 | 50.69 | 46.40 | — | — | - | — | — | - |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=128] | 128 | 1 | 97.28 | 91.67 | — | — | - | — | — | - |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=256] | 1 | 1 | 0.43 | 0.39 | — | — | - | — | — | - |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=256] | 8 | 1 | 3.34 | 3.02 | — | — | - | — | — | - |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=256] | 16 | 1 | 6.64 | 6.01 | — | — | - | — | — | - |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=256] | 32 | 1 | 13.09 | 11.93 | — | — | - | — | — | - |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=256] | 64 | 1 | 24.73 | 23.53 | — | — | - | — | — | - |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=256] | 128 | 1 | 45.30 | 45.18 | — | — | - | — | — | - |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=512] | 1 | 1 | 0.22 | 0.20 | — | — | - | — | — | - |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=512] | 8 | 1 | 1.66 | 1.50 | — | — | - | — | — | - |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=512] | 16 | 1 | 3.28 | 2.96 | — | — | - | — | — | - |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=512] | 32 | 1 | 6.48 | 5.91 | — | — | - | — | — | - |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=512] | 64 | 1 | 11.35 | 11.85 | — | — | - | — | — | - |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=512] | 128 | 1 | 17.37 | 18.63 | — | — | - | — | — | - |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=128] | 1 | 1 | 0.88 | 0.77 | — | — | - | — | — | - |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=128] | 8 | 1 | 6.71 | 5.92 | — | — | - | — | — | - |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=128] | 16 | 1 | 13.34 | 11.79 | — | — | - | — | — | - |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=128] | 32 | 1 | 25.63 | 23.21 | 23.25 | 23.25 ± - | - | 1.102 | 10.2 | 통과 |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=128] | 64 | 1 | 48.48 | 45.48 | — | — | - | — | — | - |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=128] | 128 | 1 | 89.65 | 74.77 | — | — | - | — | — | - |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=256] | 1 | 1 | 0.44 | 0.39 | — | — | - | — | — | - |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=256] | 8 | 1 | 3.36 | 2.98 | — | — | - | — | — | - |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=256] | 16 | 1 | 6.67 | 5.93 | — | — | - | — | — | - |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=256] | 32 | 1 | 12.81 | 11.63 | — | — | - | — | — | - |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=256] | 64 | 1 | 24.17 | 23.15 | — | — | - | — | — | - |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=256] | 128 | 1 | 42.78 | 34.80 | — | — | - | — | — | - |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=512] | 1 | 1 | 0.22 | 0.19 | — | — | - | — | — | - |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=512] | 8 | 1 | 1.67 | 1.47 | — | — | - | — | — | - |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=512] | 16 | 1 | 3.30 | 2.93 | — | — | - | — | — | - |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=512] | 32 | 1 | 6.40 | 5.84 | — | — | - | — | — | - |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=512] | 64 | 1 | 11.09 | 11.47 | — | — | - | — | — | - |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=512] | 128 | 1 | 16.56 | 14.48 | — | — | - | — | — | - |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=128] | 1 | 1 | 0.88 | 0.77 | — | — | - | — | — | - |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=128] | 8 | 1 | 6.67 | 5.82 | — | — | - | — | — | - |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=128] | 16 | 1 | 13.01 | 11.37 | — | — | - | — | — | - |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=128] | 32 | 1 | 24.21 | 22.26 | — | — | - | — | — | - |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=128] | 64 | 1 | 44.71 | 40.28 | — | — | - | — | — | - |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=128] | 128 | 1 | 69.58 | 42.37 | — | — | - | — | — | - |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=256] | 1 | 1 | 0.44 | 0.39 | — | — | - | — | — | - |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=256] | 8 | 1 | 3.36 | 2.95 | — | — | - | — | — | - |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=256] | 16 | 1 | 6.59 | 5.80 | — | — | - | — | — | - |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=256] | 32 | 1 | 12.56 | 11.57 | — | — | - | — | — | - |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=256] | 64 | 1 | 23.13 | 20.63 | — | — | - | — | — | - |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=256] | 128 | 1 | 34.60 | 21.39 | — | — | - | — | — | - |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=512] | 1 | 1 | 0.22 | 0.19 | — | — | - | — | — | - |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=512] | 8 | 1 | 1.68 | 1.47 | — | — | - | — | — | - |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=512] | 16 | 1 | 3.29 | 2.91 | — | — | - | — | — | - |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=512] | 32 | 1 | 6.40 | 5.87 | — | — | - | — | — | - |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=512] | 64 | 1 | 10.52 | 9.42 | — | — | - | — | — | - |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=512] | 128 | 1 | 14.15 | 9.74 | — | — | - | — | — | - |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=128] | 1 | 1 | 1.74 | 1.38 | — | — | - | — | — | - |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=128] | 8 | 1 | 13.79 | 9.82 | — | — | - | — | — | - |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=128] | 16 | 1 | 27.39 | 21.02 | — | — | - | — | — | - |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=128] | 32 | 1 | 54.21 | 41.68 | — | — | - | — | — | - |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=128] | 64 | 1 | 107.55 | 83.09 | — | — | - | — | — | - |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=128] | 128 | 1 | 196.97 | 163.31 | — | — | - | — | — | - |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=256] | 1 | 1 | 0.87 | 0.70 | — | — | - | — | — | - |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=256] | 8 | 1 | 6.90 | 5.30 | — | — | - | — | — | - |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=256] | 16 | 1 | 13.73 | 10.58 | — | — | - | — | — | - |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=256] | 32 | 1 | 27.14 | 20.92 | — | — | - | — | — | - |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=256] | 64 | 1 | 52.77 | 41.65 | — | — | - | — | — | - |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=256] | 128 | 1 | 91.60 | 82.88 | — | — | - | — | — | - |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=512] | 1 | 1 | 0.44 | 0.35 | — | — | - | — | — | - |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=512] | 8 | 1 | 3.44 | 2.63 | — | — | - | — | — | - |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=512] | 16 | 1 | 6.85 | 5.23 | — | — | - | — | — | - |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=512] | 32 | 1 | 13.55 | 10.39 | — | — | - | — | — | - |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=512] | 64 | 1 | 24.65 | 20.75 | — | — | - | — | — | - |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=512] | 128 | 1 | 38.94 | 40.77 | — | — | - | — | — | - |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=128] | 1 | 1 | 1.74 | 1.37 | — | — | - | — | — | - |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=128] | 8 | 1 | 13.79 | 10.44 | — | — | - | — | — | - |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=128] | 16 | 1 | 27.29 | 19.68 | — | — | - | — | — | - |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=128] | 32 | 1 | 53.92 | 41.24 | 41.38 | 41.38 ± - | - | 1.303 | 30.3 | 통과 |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=128] | 64 | 1 | 105.18 | 81.63 | — | — | - | — | — | - |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=128] | 128 | 1 | 182.87 | 158.69 | — | — | - | — | — | - |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=256] | 1 | 1 | 0.87 | 0.69 | — | — | - | — | — | - |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=256] | 8 | 1 | 6.90 | 5.03 | — | — | - | — | — | - |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=256] | 16 | 1 | 13.66 | 10.46 | — | — | - | — | — | - |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=256] | 32 | 1 | 26.99 | 20.74 | — | — | - | — | — | - |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=256] | 64 | 1 | 52.21 | 41.30 | — | — | - | — | — | - |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=256] | 128 | 1 | 86.08 | 81.58 | — | — | - | — | — | - |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=512] | 1 | 1 | 0.43 | 0.35 | — | — | - | — | — | - |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=512] | 8 | 1 | 3.44 | 2.65 | — | — | - | — | — | - |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=512] | 16 | 1 | 6.82 | 5.28 | — | — | - | — | — | - |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=512] | 32 | 1 | 13.35 | 10.44 | — | — | - | — | — | - |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=512] | 64 | 1 | 24.53 | 20.96 | — | — | - | — | — | - |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=512] | 128 | 1 | 36.99 | 37.91 | — | — | - | — | — | - |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=128] | 1 | 1 | 1.74 | 1.38 | — | — | - | — | — | - |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=128] | 8 | 1 | 13.73 | 10.49 | — | — | - | — | — | - |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=128] | 16 | 1 | 26.93 | 20.75 | — | — | - | — | — | - |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=128] | 32 | 1 | 52.16 | 40.49 | — | — | - | — | — | - |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=128] | 64 | 1 | 92.29 | 73.17 | — | — | - | — | — | - |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=128] | 128 | 1 | 150.72 | 118.56 | — | — | - | — | — | - |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=256] | 1 | 1 | 0.87 | 0.69 | — | — | - | — | — | - |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=256] | 8 | 1 | 6.89 | 5.24 | — | — | - | — | — | - |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=256] | 16 | 1 | 13.58 | 10.36 | — | — | - | — | — | - |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=256] | 32 | 1 | 26.55 | 20.56 | — | — | - | — | — | - |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=256] | 64 | 1 | 46.35 | 40.69 | — | — | - | — | — | - |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=256] | 128 | 1 | 77.24 | 59.67 | — | — | - | — | — | - |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=512] | 1 | 1 | 0.44 | 0.35 | — | — | - | — | — | - |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=512] | 8 | 1 | 3.45 | 2.65 | — | — | - | — | — | - |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=512] | 16 | 1 | 6.80 | 5.26 | — | — | - | — | — | - |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=512] | 32 | 1 | 13.25 | 10.43 | — | — | - | — | — | - |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=512] | 64 | 1 | 22.75 | 20.99 | — | — | - | — | — | - |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=512] | 128 | 1 | 33.86 | 27.66 | — | — | - | — | — | - |
| google/mobilenet_v2_1.0_224 [resolution=128] | 1 | 1 | — | 261.19 | — | — | - | — | — | - |
| google/mobilenet_v2_1.0_224 [resolution=128] | 8 | 1 | — | 2078.95 | — | — | - | — | — | - |
| google/mobilenet_v2_1.0_224 [resolution=128] | 16 | 1 | — | 4149.92 | — | — | - | — | — | - |
| google/mobilenet_v2_1.0_224 [resolution=128] | 32 | 1 | — | 8019.97 | — | — | - | — | — | - |
| google/mobilenet_v2_1.0_224 [resolution=128] | 64 | 1 | — | 16727.95 | — | — | - | — | — | - |
| google/mobilenet_v2_1.0_224 [resolution=128] | 128 | 1 | — | 18433.90 | — | — | - | — | — | - |
| google/mobilenet_v2_1.0_224 [resolution=224] | 1 | 1 | — | 257.27 | — | — | - | — | — | - |
| google/mobilenet_v2_1.0_224 [resolution=224] | 8 | 1 | — | 2047.85 | — | — | - | — | — | - |
| google/mobilenet_v2_1.0_224 [resolution=224] | 16 | 1 | — | 4118.63 | — | — | - | — | — | - |
| google/mobilenet_v2_1.0_224 [resolution=224] | 32 | 1 | — | 7093.25 | 7207.22 | 7207.22 ± - | - | — | — | 통과 |
| google/mobilenet_v2_1.0_224 [resolution=224] | 64 | 1 | — | 6107.75 | — | — | - | — | — | - |
| google/mobilenet_v2_1.0_224 [resolution=224] | 128 | 1 | — | 5697.22 | — | — | - | — | — | - |
| google/mobilenet_v2_1.0_224 [resolution=256] | 1 | 1 | — | 260.43 | — | — | - | — | — | - |
| google/mobilenet_v2_1.0_224 [resolution=256] | 8 | 1 | — | 2046.18 | — | — | - | — | — | - |
| google/mobilenet_v2_1.0_224 [resolution=256] | 16 | 1 | — | 4199.16 | — | — | - | — | — | - |
| google/mobilenet_v2_1.0_224 [resolution=256] | 32 | 1 | — | 5383.33 | — | — | - | — | — | - |
| google/mobilenet_v2_1.0_224 [resolution=256] | 64 | 1 | — | 4786.70 | — | — | - | — | — | - |
| google/mobilenet_v2_1.0_224 [resolution=256] | 128 | 1 | — | 4311.36 | — | — | - | — | — | - |
| google/mobilenet_v2_1.0_224 [resolution=512] | 1 | 1 | — | 256.30 | — | — | - | — | — | - |
| google/mobilenet_v2_1.0_224 [resolution=512] | 8 | 1 | — | 1364.88 | — | — | - | — | — | - |
| google/mobilenet_v2_1.0_224 [resolution=512] | 16 | 1 | — | 1231.93 | — | — | - | — | — | - |
| google/mobilenet_v2_1.0_224 [resolution=512] | 32 | 1 | — | 1116.70 | — | — | - | — | — | - |
| google/mobilenet_v2_1.0_224 [resolution=512] | 64 | 1 | — | 1025.61 | — | — | - | — | — | - |
| google/mobilenet_v2_1.0_224 [resolution=512] | 128 | 1 | — | 968.20 | — | — | - | — | — | - |
| google/vit-large-patch16-224 | 1 | 1 | 205.40 | 196.19 | — | — | - | — | — | - |
| google/vit-large-patch16-224 | 8 | 1 | 640.25 | 636.06 | — | — | - | — | — | - |
| google/vit-large-patch16-224 | 16 | 1 | 682.06 | 722.65 | — | — | - | — | — | - |
| google/vit-large-patch16-224 | 32 | 1 | 694.58 | 745.00 | 747.08 | 747.08 ± - | - | 0.930 | 7.0 | 통과 |
| google/vit-large-patch16-224 | 64 | 1 | 731.93 | 759.61 | — | — | - | — | — | - |
| google/vit-large-patch16-224 | 128 | 1 | 697.57 | 735.72 | — | — | - | — | — | - |
| microsoft/resnet-18 [resolution=128] | 1 | 1 | 1113.57 | 669.19 | — | — | - | — | — | - |
| microsoft/resnet-18 [resolution=128] | 8 | 1 | 8745.39 | 5128.62 | — | — | - | — | — | - |
| microsoft/resnet-18 [resolution=128] | 16 | 1 | 15737.33 | 10462.40 | — | — | - | — | — | - |
| microsoft/resnet-18 [resolution=128] | 32 | 1 | 25087.49 | 22073.75 | — | — | - | — | — | - |
| microsoft/resnet-18 [resolution=128] | 64 | 1 | 30454.04 | 25712.20 | — | — | - | — | — | - |
| microsoft/resnet-18 [resolution=128] | 128 | 1 | 34133.25 | 26953.70 | — | — | - | — | — | - |
| microsoft/resnet-18 [resolution=224] | 1 | 1 | 1069.77 | 641.81 | — | — | - | — | — | - |
| microsoft/resnet-18 [resolution=224] | 8 | 1 | 6715.23 | 5023.79 | — | — | - | — | — | - |
| microsoft/resnet-18 [resolution=224] | 16 | 1 | 9239.49 | 8039.85 | — | — | - | — | — | - |
| microsoft/resnet-18 [resolution=224] | 32 | 1 | 10605.68 | 8534.15 | 8853.68 | 8853.68 ± - | - | 1.198 | 19.8 | 통과 (연장 1) |
| microsoft/resnet-18 [resolution=224] | 64 | 1 | 11262.54 | 8926.83 | — | — | - | — | — | - |
| microsoft/resnet-18 [resolution=224] | 128 | 1 | 11001.61 | 8348.44 | — | — | - | — | — | - |
| microsoft/resnet-18 [resolution=256] | 1 | 1 | 1090.99 | 661.16 | — | — | - | — | — | - |
| microsoft/resnet-18 [resolution=256] | 8 | 1 | 6263.70 | 5410.72 | — | — | - | — | — | - |
| microsoft/resnet-18 [resolution=256] | 16 | 1 | 7658.23 | 6558.48 | — | — | - | — | — | - |
| microsoft/resnet-18 [resolution=256] | 32 | 1 | 8567.22 | 6785.48 | — | — | - | — | — | - |
| microsoft/resnet-18 [resolution=256] | 64 | 1 | 8649.60 | 6950.91 | — | — | - | — | — | - |
| microsoft/resnet-18 [resolution=256] | 128 | 1 | 8365.89 | 6500.13 | — | — | - | — | — | - |
| microsoft/resnet-18 [resolution=512] | 1 | 1 | 980.13 | 637.75 | — | — | - | — | — | - |
| microsoft/resnet-18 [resolution=512] | 8 | 1 | 2134.63 | 1680.69 | — | — | - | — | — | - |
| microsoft/resnet-18 [resolution=512] | 16 | 1 | 2167.05 | 1734.65 | — | — | - | — | — | - |
| microsoft/resnet-18 [resolution=512] | 32 | 1 | 2105.70 | 1597.53 | — | — | - | — | — | - |
| microsoft/resnet-18 [resolution=512] | 64 | 1 | 2034.56 | 1544.89 | — | — | - | — | — | - |
| microsoft/resnet-18 [resolution=512] | 128 | 1 | 1975.05 | 1530.65 | — | — | - | — | — | - |
| microsoft/resnet-50 [resolution=128] | 1 | 1 | 518.94 | 287.70 | — | — | - | — | — | - |
| microsoft/resnet-50 [resolution=128] | 8 | 1 | 4012.91 | 2215.31 | — | — | - | — | — | - |
| microsoft/resnet-50 [resolution=128] | 16 | 1 | 7356.35 | 4520.17 | — | — | - | — | — | - |
| microsoft/resnet-50 [resolution=128] | 32 | 1 | 11074.44 | 8919.84 | — | — | - | — | — | - |
| microsoft/resnet-50 [resolution=128] | 64 | 1 | 12356.10 | 9459.16 | — | — | - | — | — | - |
| microsoft/resnet-50 [resolution=128] | 128 | 1 | 12088.46 | 8417.69 | — | — | - | — | — | - |
| microsoft/resnet-50 [resolution=224] | 1 | 1 | 492.42 | 285.22 | — | — | - | — | — | - |
| microsoft/resnet-50 [resolution=224] | 8 | 1 | 3006.03 | 2273.88 | — | — | - | — | — | - |
| microsoft/resnet-50 [resolution=224] | 16 | 1 | 3870.06 | 3042.58 | — | — | - | — | — | - |
| microsoft/resnet-50 [resolution=224] | 32 | 1 | 3968.23 | 2847.05 | 2878.08 | 2878.08 ± - | - | 1.379 | 37.9 | 통과 |
| microsoft/resnet-50 [resolution=224] | 64 | 1 | 3787.73 | 2666.14 | — | — | - | — | — | - |
| microsoft/resnet-50 [resolution=224] | 128 | 1 | 3499.44 | 2537.61 | — | — | - | — | — | - |
| microsoft/resnet-50 [resolution=256] | 1 | 1 | 511.90 | 290.33 | — | — | - | — | — | - |
| microsoft/resnet-50 [resolution=256] | 8 | 1 | 2769.99 | 2290.83 | — | — | - | — | — | - |
| microsoft/resnet-50 [resolution=256] | 16 | 1 | 3115.47 | 2414.02 | — | — | - | — | — | - |
| microsoft/resnet-50 [resolution=256] | 32 | 1 | 3025.04 | 2200.97 | — | — | - | — | — | - |
| microsoft/resnet-50 [resolution=256] | 64 | 1 | 2811.85 | 2119.72 | — | — | - | — | — | - |
| microsoft/resnet-50 [resolution=256] | 128 | 1 | 2639.93 | 1971.61 | — | — | - | — | — | - |
| microsoft/resnet-50 [resolution=512] | 1 | 1 | 458.76 | 278.94 | — | — | - | — | — | - |
| microsoft/resnet-50 [resolution=512] | 8 | 1 | 758.35 | 571.29 | — | — | - | — | — | - |
| microsoft/resnet-50 [resolution=512] | 16 | 1 | 705.33 | 523.66 | — | — | - | — | — | - |
| microsoft/resnet-50 [resolution=512] | 32 | 1 | 663.83 | 493.66 | — | — | - | — | — | - |
| microsoft/resnet-50 [resolution=512] | 64 | 1 | 643.54 | 478.12 | — | — | - | — | — | - |
| microsoft/resnet-50 [resolution=512] | 128 | 1 | 631.26 | 472.02 | — | — | - | — | — | - |
| openai-community/gpt2 [max_new_tokens=128, seq_len=128] | 1 | 1 | 2.23 | 2.10 | — | — | - | — | — | - |
| openai-community/gpt2 [max_new_tokens=128, seq_len=128] | 8 | 1 | 17.75 | 16.02 | — | — | - | — | — | - |
| openai-community/gpt2 [max_new_tokens=128, seq_len=128] | 16 | 1 | 34.43 | 31.63 | — | — | - | — | — | - |
| openai-community/gpt2 [max_new_tokens=128, seq_len=128] | 32 | 1 | 65.76 | 62.71 | — | — | - | — | — | - |
| openai-community/gpt2 [max_new_tokens=128, seq_len=128] | 64 | 1 | 97.50 | 103.47 | — | — | - | — | — | - |
| openai-community/gpt2 [max_new_tokens=128, seq_len=128] | 128 | 1 | 140.62 | 113.26 | — | — | - | — | — | - |
| openai-community/gpt2 [max_new_tokens=128, seq_len=256] | 1 | 1 | 2.23 | 2.00 | — | — | - | — | — | - |
| openai-community/gpt2 [max_new_tokens=128, seq_len=256] | 8 | 1 | 17.63 | 15.47 | — | — | - | — | — | - |
| openai-community/gpt2 [max_new_tokens=128, seq_len=256] | 16 | 1 | 32.40 | 30.45 | — | — | - | — | — | - |
| openai-community/gpt2 [max_new_tokens=128, seq_len=256] | 32 | 1 | 57.58 | 59.06 | 58.98 | 58.98 ± - | - | 0.976 | 2.4 | 통과 |
| openai-community/gpt2 [max_new_tokens=128, seq_len=256] | 64 | 1 | 69.15 | 67.83 | — | — | - | — | — | - |
| openai-community/gpt2 [max_new_tokens=128, seq_len=256] | 128 | 1 | 83.49 | 72.80 | — | — | - | — | — | - |
| openai-community/gpt2 [max_new_tokens=128, seq_len=512] | 1 | 1 | 350.17 | 2.03 | — | — | - | — | — | - |
| openai-community/gpt2 [max_new_tokens=128, seq_len=512] | 8 | 1 | 577.14 | 15.06 | — | — | - | — | — | - |
| openai-community/gpt2 [max_new_tokens=128, seq_len=512] | 16 | 1 | 516.41 | 30.32 | — | — | - | — | — | - |
| openai-community/gpt2 [max_new_tokens=128, seq_len=512] | 32 | 1 | 520.40 | 38.17 | — | — | - | — | — | - |
| openai-community/gpt2 [max_new_tokens=128, seq_len=512] | 64 | 1 | 500.31 | 40.95 | — | — | - | — | — | - |
| openai-community/gpt2 [max_new_tokens=128, seq_len=512] | 128 | 1 | 499.16 | 42.95 | — | — | - | — | — | - |
| openai-community/gpt2 [max_new_tokens=256, seq_len=128] | 1 | 1 | 1.12 | 1.03 | — | — | - | — | — | - |
| openai-community/gpt2 [max_new_tokens=256, seq_len=128] | 8 | 1 | 8.87 | 7.88 | — | — | - | — | — | - |
| openai-community/gpt2 [max_new_tokens=256, seq_len=128] | 16 | 1 | 16.84 | 15.66 | — | — | - | — | — | - |
| openai-community/gpt2 [max_new_tokens=256, seq_len=128] | 32 | 1 | 31.60 | 31.40 | — | — | - | — | — | - |
| openai-community/gpt2 [max_new_tokens=256, seq_len=128] | 64 | 1 | 42.13 | 43.47 | — | — | - | — | — | - |
| openai-community/gpt2 [max_new_tokens=256, seq_len=128] | 128 | 1 | 55.41 | 47.19 | — | — | - | — | — | - |
| openai-community/gpt2 [max_new_tokens=256, seq_len=256] | 1 | 1 | 1.11 | 1.02 | — | — | - | — | — | - |
| openai-community/gpt2 [max_new_tokens=256, seq_len=256] | 8 | 1 | 8.82 | 7.80 | — | — | - | — | — | - |
| openai-community/gpt2 [max_new_tokens=256, seq_len=256] | 16 | 1 | 15.97 | 15.66 | — | — | - | — | — | - |
| openai-community/gpt2 [max_new_tokens=256, seq_len=256] | 32 | 1 | 28.38 | 27.78 | — | — | - | — | — | - |
| openai-community/gpt2 [max_new_tokens=256, seq_len=256] | 64 | 1 | 31.76 | 31.09 | — | — | - | — | — | - |
| openai-community/gpt2 [max_new_tokens=256, seq_len=256] | 128 | 1 | 36.84 | 33.14 | — | — | - | — | — | - |
| openai-community/gpt2 [max_new_tokens=256, seq_len=512] | 1 | 1 | 350.17 | 1.03 | — | — | - | — | — | - |
| openai-community/gpt2 [max_new_tokens=256, seq_len=512] | 8 | 1 | 577.14 | 7.71 | — | — | - | — | — | - |
| openai-community/gpt2 [max_new_tokens=256, seq_len=512] | 16 | 1 | 516.41 | 15.54 | — | — | - | — | — | - |
| openai-community/gpt2 [max_new_tokens=256, seq_len=512] | 32 | 1 | 520.40 | 18.37 | — | — | - | — | — | - |
| openai-community/gpt2 [max_new_tokens=256, seq_len=512] | 64 | 1 | 500.31 | 19.79 | — | — | - | — | — | - |
| openai-community/gpt2 [max_new_tokens=256, seq_len=512] | 128 | 1 | 499.16 | 20.76 | — | — | - | — | — | - |
| openai-community/gpt2 [max_new_tokens=512, seq_len=128] | 1 | 1 | 460.51 | 0.51 | — | — | - | — | — | - |
| openai-community/gpt2 [max_new_tokens=512, seq_len=128] | 8 | 1 | 2083.32 | 3.97 | — | — | - | — | — | - |
| openai-community/gpt2 [max_new_tokens=512, seq_len=128] | 16 | 1 | 2324.54 | 8.05 | — | — | - | — | — | - |
| openai-community/gpt2 [max_new_tokens=512, seq_len=128] | 32 | 1 | 2535.59 | 13.44 | — | — | - | — | — | - |
| openai-community/gpt2 [max_new_tokens=512, seq_len=128] | 64 | 1 | 2234.20 | 15.98 | — | — | - | — | — | - |
| openai-community/gpt2 [max_new_tokens=512, seq_len=128] | 128 | 1 | 2239.54 | 17.03 | — | — | - | — | — | - |
| openai-community/gpt2 [max_new_tokens=512, seq_len=256] | 1 | 1 | 412.00 | 0.51 | — | — | - | — | — | - |
| openai-community/gpt2 [max_new_tokens=512, seq_len=256] | 8 | 1 | 1131.24 | 3.91 | — | — | - | — | — | - |
| openai-community/gpt2 [max_new_tokens=512, seq_len=256] | 16 | 1 | 1219.52 | 7.94 | — | — | - | — | — | - |
| openai-community/gpt2 [max_new_tokens=512, seq_len=256] | 32 | 1 | 1090.59 | 11.34 | — | — | - | — | — | - |
| openai-community/gpt2 [max_new_tokens=512, seq_len=256] | 64 | 1 | 1092.27 | 12.43 | — | — | - | — | — | - |
| openai-community/gpt2 [max_new_tokens=512, seq_len=256] | 128 | 1 | 1050.20 | 13.14 | — | — | - | — | — | - |
| openai-community/gpt2 [max_new_tokens=512, seq_len=512] | 1 | 1 | 350.17 | 0.51 | — | — | - | — | — | - |
| openai-community/gpt2 [max_new_tokens=512, seq_len=512] | 8 | 1 | 577.14 | 3.91 | — | — | - | — | — | - |
| openai-community/gpt2 [max_new_tokens=512, seq_len=512] | 16 | 1 | 516.41 | 7.13 | — | — | - | — | — | - |
| openai-community/gpt2 [max_new_tokens=512, seq_len=512] | 32 | 1 | 520.40 | 8.01 | — | — | - | — | — | - |
| openai-community/gpt2 [max_new_tokens=512, seq_len=512] | 64 | 1 | 500.31 | 8.63 | — | — | - | — | — | - |
| openai-community/gpt2 [max_new_tokens=512, seq_len=512] | 128 | 1 | 499.16 | 9.03 | — | — | - | — | — | - |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=128] | 1 | 1 | 1.34 | 1.21 | — | — | - | — | — | - |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=128] | 8 | 1 | 9.71 | 9.15 | — | — | - | — | — | - |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=128] | 16 | 1 | 17.94 | 17.98 | — | — | - | — | — | - |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=128] | 32 | 1 | 31.63 | 34.72 | — | — | - | — | — | - |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=128] | 64 | 1 | 48.41 | 40.91 | — | — | - | — | — | - |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=128] | 128 | 1 | 55.34 | 45.04 | — | — | - | — | — | - |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=256] | 1 | 1 | 1.34 | 1.15 | — | — | - | — | — | - |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=256] | 8 | 1 | 9.36 | 8.83 | — | — | - | — | — | - |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=256] | 16 | 1 | 17.40 | 17.58 | — | — | - | — | — | - |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=256] | 32 | 1 | 24.95 | 24.38 | 24.22 | 24.22 ± - | - | 1.030 | 3.0 | 통과 |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=256] | 64 | 1 | 29.73 | 26.67 | — | — | - | — | — | - |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=256] | 128 | 1 | 32.84 | 28.58 | — | — | - | — | — | - |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=512] | 1 | 1 | 145.31 | 1.18 | — | — | - | — | — | - |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=512] | 8 | 1 | 189.70 | 8.89 | — | — | - | — | — | - |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=512] | 16 | 1 | 166.94 | 13.62 | — | — | - | — | — | - |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=512] | 32 | 1 | 171.82 | 14.89 | — | — | - | — | — | - |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=512] | 64 | 1 | 167.59 | 15.92 | — | — | - | — | — | - |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=512] | 128 | 1 | 167.81 | 16.60 | — | — | - | — | — | - |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=128] | 1 | 1 | 0.67 | 0.59 | — | — | - | — | — | - |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=128] | 8 | 1 | 4.77 | 4.53 | — | — | - | — | — | - |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=128] | 16 | 1 | 8.94 | 9.06 | — | — | - | — | — | - |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=128] | 32 | 1 | 14.40 | 14.97 | — | — | - | — | — | - |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=128] | 64 | 1 | 19.29 | 17.04 | — | — | - | — | — | - |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=128] | 128 | 1 | 21.77 | 18.49 | — | — | - | — | — | - |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=256] | 1 | 1 | 0.67 | 0.58 | — | — | - | — | — | - |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=256] | 8 | 1 | 4.60 | 4.36 | — | — | - | — | — | - |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=256] | 16 | 1 | 8.79 | 8.90 | — | — | - | — | — | - |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=256] | 32 | 1 | 11.82 | 11.04 | — | — | - | — | — | - |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=256] | 64 | 1 | 13.13 | 12.08 | — | — | - | — | — | - |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=256] | 128 | 1 | 14.47 | 12.82 | — | — | - | — | — | - |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=512] | 1 | 1 | 145.31 | 0.59 | — | — | - | — | — | - |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=512] | 8 | 1 | 189.70 | 4.51 | — | — | - | — | — | - |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=512] | 16 | 1 | 166.94 | 6.51 | — | — | - | — | — | - |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=512] | 32 | 1 | 171.82 | 7.13 | — | — | - | — | — | - |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=512] | 64 | 1 | 167.59 | 7.62 | — | — | - | — | — | - |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=512] | 128 | 1 | 167.81 | 7.96 | — | — | - | — | — | - |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=128] | 1 | 1 | 205.89 | 0.29 | — | — | - | — | — | - |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=128] | 8 | 1 | 721.49 | 2.28 | — | — | - | — | — | - |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=128] | 16 | 1 | 841.05 | 4.27 | — | — | - | — | — | - |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=128] | 32 | 1 | 819.83 | 5.60 | — | — | - | — | — | - |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=128] | 64 | 1 | 716.86 | 6.18 | — | — | - | — | — | - |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=128] | 128 | 1 | 733.76 | 6.58 | — | — | - | — | — | - |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=256] | 1 | 1 | 196.85 | 0.29 | — | — | - | — | — | - |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=256] | 8 | 1 | 411.49 | 2.30 | — | — | - | — | — | - |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=256] | 16 | 1 | 396.82 | 3.85 | — | — | - | — | — | - |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=256] | 32 | 1 | 350.01 | 4.44 | — | — | - | — | — | - |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=256] | 64 | 1 | 358.30 | 4.79 | — | — | - | — | — | - |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=256] | 128 | 1 | 350.11 | 5.05 | — | — | - | — | — | - |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=512] | 1 | 1 | 145.31 | 0.29 | — | — | - | — | — | - |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=512] | 8 | 1 | 189.70 | 2.25 | — | — | - | — | — | - |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=512] | 16 | 1 | 166.94 | 2.86 | — | — | - | — | — | - |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=512] | 32 | 1 | 171.82 | 3.11 | — | — | - | — | — | - |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=512] | 64 | 1 | 167.59 | 3.32 | — | — | - | — | — | - |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=512] | 128 | 1 | 167.81 | 3.45 | — | — | - | — | — | - |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=128] | 1 | 1 | 0.56 | 0.62 | — | — | - | — | — | - |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=128] | 8 | 1 | 4.46 | 4.84 | — | — | - | — | — | - |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=128] | 16 | 1 | 8.38 | 7.99 | — | — | - | — | — | - |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=128] | 32 | 1 | 13.47 | 11.13 | — | — | - | — | — | - |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=128] | 64 | 1 | 17.70 | 13.03 | — | — | - | — | — | - |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=128] | 128 | 1 | 17.78 | 14.38 | — | — | - | — | — | - |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=256] | 1 | 1 | 0.56 | 0.59 | — | — | - | — | — | - |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=256] | 8 | 1 | 4.43 | 4.53 | — | — | - | — | — | - |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=256] | 16 | 1 | 7.40 | 6.08 | — | — | - | — | — | - |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=256] | 32 | 1 | 8.89 | 7.70 | 7.69 | 7.69 ± - | - | 1.156 | 15.6 | 통과 |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=256] | 64 | 1 | 10.31 | 8.55 | — | — | - | — | — | - |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=512] | 1 | 1 | 43.25 | 0.61 | — | — | - | — | — | - |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=512] | 8 | 1 | 45.34 | 3.32 | — | — | - | — | — | - |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=512] | 16 | 1 | 46.95 | 4.04 | — | — | - | — | — | - |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=512] | 32 | 1 | 46.25 | 4.75 | — | — | - | — | — | - |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=128] | 1 | 1 | 0.28 | 0.31 | — | — | - | — | — | - |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=128] | 8 | 1 | 2.24 | 2.38 | — | — | - | — | — | - |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=128] | 16 | 1 | 4.03 | 3.59 | — | — | - | — | — | - |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=128] | 32 | 1 | 5.57 | 4.78 | — | — | - | — | — | - |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=128] | 64 | 1 | 6.86 | 5.47 | — | — | - | — | — | - |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=256] | 1 | 1 | 0.28 | 0.30 | — | — | - | — | — | - |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=256] | 8 | 1 | 2.24 | 2.15 | — | — | - | — | — | - |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=256] | 16 | 1 | 3.65 | 2.82 | — | — | - | — | — | - |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=256] | 32 | 1 | 3.99 | 3.53 | — | — | - | — | — | - |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=256] | 64 | 1 | 4.51 | 3.88 | — | — | - | — | — | - |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=512] | 1 | 1 | 43.25 | 0.30 | — | — | - | — | — | - |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=512] | 8 | 1 | 45.34 | 1.61 | — | — | - | — | — | - |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=512] | 16 | 1 | 46.95 | 1.96 | — | — | - | — | — | - |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=512] | 32 | 1 | 46.25 | 2.30 | — | — | - | — | — | - |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=128] | 1 | 1 | 85.70 | 0.15 | — | — | - | — | — | - |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=128] | 8 | 1 | 207.40 | 1.06 | — | — | - | — | — | - |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=128] | 16 | 1 | 211.82 | 1.43 | — | — | - | — | — | - |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=128] | 32 | 1 | 192.15 | 1.81 | — | — | - | — | — | - |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=128] | 64 | 1 | 199.18 | 2.00 | — | — | - | — | — | - |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=256] | 1 | 1 | 72.00 | 0.15 | — | — | - | — | — | - |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=256] | 8 | 1 | 104.02 | 0.94 | — | — | - | — | — | - |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=256] | 16 | 1 | 93.89 | 1.18 | — | — | - | — | — | - |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=256] | 32 | 1 | 97.78 | 1.43 | — | — | - | — | — | - |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=512] | 1 | 1 | 43.25 | 0.15 | — | — | - | — | — | - |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=512] | 8 | 1 | 45.34 | 0.73 | — | — | - | — | — | - |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=512] | 16 | 1 | 46.95 | 0.87 | — | — | - | — | — | - |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=512] | 32 | 1 | 46.25 | 1.01 | — | — | - | — | — | - |

요약 [Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=128]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +17.1% / MPE -7.3% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=256]]: 오차율(|P−C|/C) 평균 ± 표준편차 12.6% ± - (n=1 조건)
      예측 vs A → MAPE +16.7% / MPE -2.1% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 -12.6% 낮다
요약 [Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=512]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +17.8% / MPE +2.7% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=128]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +17.5% / MPE -4.2% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=256]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +18.3% / MPE +0.5% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=512]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +21.4% / MPE +7.2% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=128]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +19.3% / MPE +1.4% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=256]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +21.0% / MPE +5.7% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=512]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +24.5% / MPE +11.9% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=128]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +20.2% / MPE -2.4% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=256]]: 오차율(|P−C|/C) 평균 ± 표준편차 6.8% ± - (n=1 조건)
      예측 vs A → MAPE +20.1% / MPE +3.1% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 -6.8% 낮다
요약 [TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=512]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +22.2% / MPE +6.3% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=128]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +23.1% / MPE +2.0% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=256]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +24.2% / MPE +7.1% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=512]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +27.8% / MPE +14.5% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=128]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +26.3% / MPE +9.8% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=256]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +30.3% / MPE +15.0% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=512]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +33.1% / MPE +22.1% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [facebook/opt-125m [max_new_tokens=128, seq_len=128]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +10.0% / MPE +8.9% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [facebook/opt-125m [max_new_tokens=128, seq_len=256]]: 오차율(|P−C|/C) 평균 ± 표준편차 10.3% ± - (n=1 조건)
      예측 vs A → MAPE +11.2% / MPE +5.2% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 +10.3% 높다
요약 [facebook/opt-125m [max_new_tokens=128, seq_len=512]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +12.3% / MPE +1.1% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [facebook/opt-125m [max_new_tokens=256, seq_len=128]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +10.7% / MPE +5.0% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [facebook/opt-125m [max_new_tokens=256, seq_len=256]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +12.8% / MPE +2.9% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [facebook/opt-125m [max_new_tokens=256, seq_len=512]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +12.1% / MPE -0.5% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [facebook/opt-125m [max_new_tokens=512, seq_len=128]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +12.7% / MPE +2.8% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [facebook/opt-125m [max_new_tokens=512, seq_len=256]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +13.3% / MPE +1.4% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [facebook/opt-125m [max_new_tokens=512, seq_len=512]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +12.5% / MPE -2.7% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=128]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +20.8% / MPE +20.8% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=256]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +7.5% / MPE +6.6% (n=5/5)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=512]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +4.5% / MPE -2.7% (n=4/4)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=128]]: 오차율(|P−C|/C) 평균 ± 표준편차 46.3% ± - (n=1 조건)
      예측 vs A → MAPE +28.4% / MPE +28.4% (n=5/5)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 +46.3% 높다
요약 [google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=256]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +22.4% / MPE +22.4% (n=5/5)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=512]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +7.0% / MPE +7.0% (n=4/4)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=128]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +48.3% / MPE +48.3% (n=5/5)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=256]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +31.0% / MPE +31.0% (n=4/4)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=512]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +22.6% / MPE +22.6% (n=4/4)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [google-t5/t5-base [encoder_seq_len=128, max_new_tokens=128]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +10.4% / MPE +10.4% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [google-t5/t5-base [encoder_seq_len=128, max_new_tokens=256]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +7.6% / MPE +7.6% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [google-t5/t5-base [encoder_seq_len=128, max_new_tokens=512]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +8.7% / MPE +5.0% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [google-t5/t5-base [encoder_seq_len=256, max_new_tokens=128]]: 오차율(|P−C|/C) 평균 ± 표준편차 10.2% ± - (n=1 조건)
      예측 vs A → MAPE +12.8% / MPE +12.8% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 +10.2% 높다
요약 [google-t5/t5-base [encoder_seq_len=256, max_new_tokens=256]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +12.4% / MPE +12.4% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [google-t5/t5-base [encoder_seq_len=256, max_new_tokens=512]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +10.8% / MPE +9.7% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [google-t5/t5-base [encoder_seq_len=512, max_new_tokens=128]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +21.2% / MPE +21.2% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [google-t5/t5-base [encoder_seq_len=512, max_new_tokens=256]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +20.4% / MPE +20.4% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [google-t5/t5-base [encoder_seq_len=512, max_new_tokens=512]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +17.5% / MPE +17.5% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [google-t5/t5-small [encoder_seq_len=128, max_new_tokens=128]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +29.4% / MPE +29.4% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [google-t5/t5-small [encoder_seq_len=128, max_new_tokens=256]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +25.3% / MPE +25.3% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [google-t5/t5-small [encoder_seq_len=128, max_new_tokens=512]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +23.6% / MPE +22.1% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [google-t5/t5-small [encoder_seq_len=256, max_new_tokens=128]]: 오차율(|P−C|/C) 평균 ± 표준편차 30.3% ± - (n=1 조건)
      예측 vs A → MAPE +28.7% / MPE +28.7% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 +30.3% 높다
요약 [google-t5/t5-small [encoder_seq_len=256, max_new_tokens=256]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +26.1% / MPE +26.1% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [google-t5/t5-small [encoder_seq_len=256, max_new_tokens=512]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +22.0% / MPE +21.2% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [google-t5/t5-small [encoder_seq_len=512, max_new_tokens=128]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +28.1% / MPE +28.1% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [google-t5/t5-small [encoder_seq_len=512, max_new_tokens=256]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +27.0% / MPE +27.0% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [google-t5/t5-small [encoder_seq_len=512, max_new_tokens=512]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +23.7% / MPE +23.7% (n=6/6)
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
요약 [google/vit-large-patch16-224]: 오차율(|P−C|/C) 평균 ± 표준편차 7.0% ± - (n=1 조건)
      예측 vs A → MAPE +4.4% / MPE -2.6% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 -7.0% 낮다
요약 [microsoft/resnet-18 [resolution=128]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +41.0% / MPE +41.0% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [microsoft/resnet-18 [resolution=224]]: 오차율(|P−C|/C) 평균 ± 표준편차 19.8% ± - (n=1 조건)
      예측 vs A → MAPE +32.9% / MPE +32.9% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 +19.8% 높다
요약 [microsoft/resnet-18 [resolution=256]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +29.5% / MPE +29.5% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [microsoft/resnet-18 [resolution=512]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +33.0% / MPE +33.0% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [microsoft/resnet-50 [resolution=128]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +53.8% / MPE +53.8% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [microsoft/resnet-50 [resolution=224]]: 오차율(|P−C|/C) 평균 ± 표준편차 37.9% ± - (n=1 조건)
      예측 vs A → MAPE +41.9% / MPE +41.9% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 +37.9% 높다
요약 [microsoft/resnet-50 [resolution=256]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +38.4% / MPE +38.4% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [microsoft/resnet-50 [resolution=512]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +39.1% / MPE +39.1% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [openai-community/gpt2 [max_new_tokens=128, seq_len=128]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +10.1% / MPE +8.2% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [openai-community/gpt2 [max_new_tokens=128, seq_len=256]]: 오차율(|P−C|/C) 평균 ± 표준편차 2.4% ± - (n=1 조건)
      예측 vs A → MAPE +8.5% / MPE +7.6% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 -2.4% 낮다
요약 [openai-community/gpt2 [max_new_tokens=128, seq_len=512]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE — / MPE — (n=0/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [openai-community/gpt2 [max_new_tokens=256, seq_len=128]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +8.3% / MPE +7.3% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [openai-community/gpt2 [max_new_tokens=256, seq_len=256]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +6.7% / MPE +6.7% (n=6/6)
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
      예측 vs A → MAPE +11.1% / MPE +8.1% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [openai-community/gpt2-medium [max_new_tokens=128, seq_len=256]]: 오차율(|P−C|/C) 평균 ± 표준편차 3.0% ± - (n=1 조건)
      예측 vs A → MAPE +8.7% / MPE +8.4% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 +3.0% 높다
요약 [openai-community/gpt2-medium [max_new_tokens=128, seq_len=512]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE — / MPE — (n=0/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [openai-community/gpt2-medium [max_new_tokens=256, seq_len=128]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +9.0% / MPE +7.3% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [openai-community/gpt2-medium [max_new_tokens=256, seq_len=256]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +8.4% / MPE +8.0% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [openai-community/gpt2-medium [max_new_tokens=256, seq_len=512]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE — / MPE — (n=0/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [openai-community/gpt2-medium [max_new_tokens=512, seq_len=128]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE — / MPE — (n=0/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [openai-community/gpt2-medium [max_new_tokens=512, seq_len=256]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE — / MPE — (n=0/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [openai-community/gpt2-medium [max_new_tokens=512, seq_len=512]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE — / MPE — (n=0/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [openai-community/gpt2-xl [max_new_tokens=128, seq_len=128]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +17.2% / MPE +11.2% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [openai-community/gpt2-xl [max_new_tokens=128, seq_len=256]]: 오차율(|P−C|/C) 평균 ± 표준편차 15.6% ± - (n=1 조건)
      예측 vs A → MAPE +13.2% / MPE +9.9% (n=5/5)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 +15.6% 높다
요약 [openai-community/gpt2-xl [max_new_tokens=128, seq_len=512]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE — / MPE — (n=0/4)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [openai-community/gpt2-xl [max_new_tokens=256, seq_len=128]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +13.9% / MPE +7.9% (n=5/5)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [openai-community/gpt2-xl [max_new_tokens=256, seq_len=256]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +14.0% / MPE +11.1% (n=5/5)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [openai-community/gpt2-xl [max_new_tokens=256, seq_len=512]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE — / MPE — (n=0/4)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [openai-community/gpt2-xl [max_new_tokens=512, seq_len=128]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE — / MPE — (n=0/5)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [openai-community/gpt2-xl [max_new_tokens=512, seq_len=256]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE — / MPE — (n=0/4)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [openai-community/gpt2-xl [max_new_tokens=512, seq_len=512]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE — / MPE — (n=0/4)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [전체]: 오차율(|P−C|/C) 평균 ± 표준편차 16.9% ± 14.2% (n=12 조건)
      예측 vs A → MAPE +20.0% / MPE +14.0% (n=435/540)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 +12.1% 높다

→ "예측 vs A" 가 유도식의 정확도.
→ "예측 vs C" 가 제품 사용자가 실제로 겪는 괴리.

## 2. 지연시간 (처리량 오차의 원인 진단)
| model | batch | pred_median | meas_median | err% | pred_p90 | meas_p90 | err% |
|---|---|---|---|---|---|---|---|
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=128] | 1 | 2130.86 | 1749.29 | +21.8% | 2311.25 | 1749.65 | +32.1% |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=128] | 8 | 2242.60 | 1826.72 | +22.8% | 2366.23 | 1827.04 | +29.5% |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=128] | 16 | 2267.97 | 1873.16 | +21.1% | 2707.07 | 1874.08 | +44.4% |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=128] | 32 | 2303.68 | 1961.17 | +17.5% | 3230.81 | 1962.03 | +64.7% |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=128] | 64 | 2593.84 | 2480.65 | +4.6% | 4146.92 | 2480.78 | +67.2% |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=128] | 128 | 3318.72 | 4296.78 | -22.8% | 6062.27 | 4301.06 | +40.9% |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=256] | 1 | 2110.67 | 1761.56 | +19.8% | 2270.98 | 1762.36 | +28.9% |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=256] | 8 | 2242.70 | 1981.08 | +13.2% | 2668.48 | 1999.38 | +33.5% |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=256] | 16 | 2299.50 | 1952.05 | +17.8% | 3064.23 | 1952.36 | +57.0% |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=256] | 32 | 2461.41 | 2138.79 | +15.1% | 4025.61 | 2140.09 | +88.1% |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=256] | 64 | 3209.68 | 3551.65 | -9.6% | 5694.98 | 3552.81 | +60.3% |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=256] | 128 | 4802.69 | 6395.31 | -24.9% | 8694.66 | 6403.67 | +35.8% |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=512] | 1 | 2071.72 | 1771.41 | +17.0% | 2241.17 | 1771.75 | +26.5% |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=512] | 8 | 2271.63 | 1944.62 | +16.8% | 3263.82 | 1946.31 | +67.7% |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=512] | 16 | 2446.51 | 2041.16 | +19.9% | 3843.24 | 2041.18 | +88.3% |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=512] | 32 | 2934.05 | 3145.85 | -6.7% | 5642.22 | 3151.98 | +79.0% |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=512] | 64 | 4574.56 | 5605.62 | -18.4% | 8711.88 | 5608.54 | +55.3% |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=512] | 128 | 7900.72 | 10405.22 | -24.1% | 13884.81 | 10411.98 | +33.4% |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=128] | 1 | 4254.53 | 3530.48 | +20.5% | 4584.53 | 3533.42 | +29.7% |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=128] | 8 | 4457.38 | 3690.44 | +20.8% | 4999.53 | 3692.67 | +35.4% |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=128] | 16 | 4481.72 | 3759.43 | +19.2% | 5668.46 | 3759.63 | +50.8% |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=128] | 32 | 4536.58 | 3855.54 | +17.7% | 7017.68 | 3858.90 | +81.9% |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=128] | 64 | 5305.77 | 5500.48 | -3.5% | 9306.56 | 5508.01 | +69.0% |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=128] | 128 | 7094.63 | 9663.39 | -26.6% | 13659.17 | 9669.35 | +41.3% |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=256] | 1 | 4214.11 | 3533.48 | +19.3% | 4503.29 | 3536.42 | +27.3% |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=256] | 8 | 4430.89 | 3752.75 | +18.1% | 5582.22 | 3752.91 | +48.7% |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=256] | 16 | 4485.92 | 3809.27 | +17.8% | 6319.64 | 3809.31 | +65.9% |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=256] | 32 | 4714.98 | 4393.86 | +7.3% | 8465.59 | 4398.21 | +92.5% |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=256] | 64 | 6255.97 | 7342.12 | -14.8% | 12090.74 | 7345.83 | +64.6% |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=256] | 128 | 9515.67 | 13248.94 | -28.2% | 18334.78 | 13254.46 | +38.3% |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=512] | 1 | 4141.80 | 3562.13 | +16.3% | 4527.14 | 3562.26 | +27.1% |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=512] | 8 | 4440.17 | 3830.72 | +15.9% | 6584.66 | 3831.50 | +71.9% |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=512] | 16 | 4693.00 | 3992.24 | +17.6% | 7776.50 | 3995.76 | +94.6% |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=512] | 32 | 5528.73 | 6207.65 | -10.9% | 11286.92 | 6208.97 | +81.8% |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=512] | 64 | 8470.34 | 11017.36 | -23.1% | 17218.50 | 11021.06 | +56.2% |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=512] | 128 | 14204.78 | 20399.16 | -30.4% | 26876.53 | 20402.22 | +31.7% |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=128] | 1 | 8481.98 | 7111.46 | +19.3% | 9052.71 | 7267.66 | +24.6% |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=128] | 8 | 8856.80 | 7400.87 | +19.7% | 11061.50 | 7403.28 | +49.4% |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=128] | 16 | 8902.09 | 7415.03 | +20.1% | 12502.79 | 7420.13 | +68.5% |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=128] | 32 | 9167.16 | 8764.82 | +4.6% | 16517.47 | 8780.39 | +88.1% |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=128] | 64 | 11796.43 | 13940.58 | -15.4% | 23215.66 | 13948.29 | +66.4% |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=128] | 128 | 17364.81 | 24968.08 | -30.5% | 34741.55 | 24977.41 | +39.1% |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=256] | 1 | 8417.99 | 7112.53 | +18.4% | 9025.13 | 7117.14 | +26.8% |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=256] | 8 | 8813.18 | 7467.25 | +18.0% | 12049.08 | 7469.40 | +61.3% |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=256] | 16 | 8964.82 | 7609.91 | +17.8% | 13831.81 | 7659.55 | +80.6% |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=256] | 32 | 9684.50 | 10112.20 | -4.2% | 19170.10 | 10125.73 | +89.3% |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=256] | 64 | 13593.95 | 17382.02 | -21.8% | 28110.70 | 17387.91 | +61.7% |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=256] | 128 | 21376.93 | 31650.72 | -32.5% | 42768.76 | 31663.48 | +35.1% |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=512] | 1 | 8291.35 | 7140.98 | +16.1% | 9249.54 | 7142.25 | +29.5% |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=512] | 8 | 8815.20 | 7586.92 | +16.2% | 13750.98 | 7588.68 | +81.2% |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=512] | 16 | 9375.92 | 8437.44 | +11.1% | 16706.13 | 8443.98 | +97.8% |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=512] | 32 | 11377.80 | 13484.59 | -15.6% | 24331.05 | 13492.20 | +80.3% |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=512] | 64 | 17622.78 | 24093.46 | -26.9% | 37211.68 | 24098.82 | +54.4% |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=512] | 128 | 29053.57 | 44777.30 | -35.1% | 57508.42 | 44787.69 | +28.4% |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=128] | 1 | 1679.29 | 1370.98 | +22.5% | 1723.44 | 1372.06 | +25.6% |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=128] | 8 | 1704.80 | 1448.39 | +17.7% | 2000.30 | 1449.40 | +38.0% |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=128] | 16 | 1737.56 | 1467.51 | +18.4% | 1973.80 | 1467.67 | +34.5% |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=128] | 32 | 1821.76 | 1477.69 | +23.3% | 2413.85 | 1478.45 | +63.3% |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=128] | 64 | 2038.14 | 2178.65 | -6.4% | 3231.78 | 2178.93 | +48.3% |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=128] | 128 | 2718.72 | 3989.18 | -31.8% | 4508.54 | 3990.60 | +13.0% |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=256] | 1 | 1671.15 | 1414.14 | +18.2% | 1716.75 | 1415.92 | +21.2% |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=256] | 8 | 1727.58 | 1496.19 | +15.5% | 2214.18 | 1496.41 | +48.0% |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=256] | 16 | 1796.39 | 1529.08 | +17.5% | 2358.81 | 1529.68 | +54.2% |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=256] | 32 | 1986.96 | 1841.80 | +7.9% | 3159.31 | 1842.87 | +71.4% |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=256] | 64 | 2563.76 | 3163.17 | -18.9% | 4575.76 | 3164.28 | +44.6% |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=256] | 128 | 4069.31 | 5941.66 | -31.5% | 6552.27 | 5942.01 | +10.3% |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=512] | 1 | 1648.38 | 1386.86 | +18.9% | 1711.00 | 1389.32 | +23.2% |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=512] | 8 | 1795.90 | 1496.37 | +20.0% | 2666.56 | 1514.08 | +76.1% |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=512] | 16 | 1976.60 | 1677.95 | +17.8% | 3175.84 | 1677.97 | +89.3% |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=512] | 32 | 2489.21 | 2800.72 | -11.1% | 4672.89 | 2803.58 | +66.7% |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=512] | 64 | 3804.94 | 5092.70 | -25.3% | 7244.61 | 5095.45 | +42.2% |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=512] | 128 | 7020.69 | 9752.64 | -28.0% | 10871.59 | 9763.04 | +11.4% |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=128] | 1 | 3360.95 | 2746.87 | +22.4% | 3450.72 | 2749.84 | +25.5% |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=128] | 8 | 3403.13 | 2872.22 | +18.5% | 4175.02 | 2872.68 | +45.3% |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=128] | 16 | 3443.53 | 2879.87 | +19.6% | 4228.59 | 2886.92 | +46.5% |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=128] | 32 | 3593.29 | 3118.23 | +15.2% | 5339.93 | 3126.27 | +70.8% |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=128] | 64 | 4144.93 | 4936.81 | -16.0% | 7305.39 | 4938.67 | +47.9% |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=128] | 128 | 5861.46 | 9150.41 | -35.9% | 10026.71 | 9153.85 | +9.5% |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=256] | 1 | 3344.71 | 2773.31 | +20.6% | 3437.12 | 2774.74 | +23.9% |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=256] | 8 | 3421.42 | 2884.90 | +18.6% | 4574.81 | 2885.70 | +58.5% |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=256] | 16 | 3494.02 | 2848.19 | +22.7% | 4929.88 | 2849.93 | +73.0% |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=256] | 32 | 3791.09 | 3861.44 | -1.8% | 6688.16 | 3862.65 | +73.1% |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=256] | 64 | 4933.08 | 6673.53 | -26.1% | 9699.41 | 6681.93 | +45.2% |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=256] | 128 | 8048.73 | 12604.05 | -36.1% | 13539.51 | 12610.39 | +7.4% |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=512] | 1 | 3291.85 | 2802.51 | +17.5% | 3448.75 | 2806.69 | +22.9% |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=512] | 8 | 3465.73 | 2958.20 | +17.2% | 5377.56 | 3080.74 | +74.6% |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=512] | 16 | 3745.12 | 3359.47 | +11.5% | 6403.24 | 3361.06 | +90.5% |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=512] | 32 | 4616.08 | 5603.91 | -17.6% | 9228.21 | 5606.52 | +64.6% |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=512] | 64 | 6830.30 | 10179.17 | -32.9% | 13985.81 | 10183.94 | +37.3% |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=512] | 128 | 12427.65 | 19468.88 | -36.2% | 20482.61 | 19482.38 | +5.1% |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=128] | 1 | 6728.64 | 5565.02 | +20.9% | 6926.77 | 5566.57 | +24.4% |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=128] | 8 | 6813.96 | 5745.85 | +18.6% | 9075.19 | 5752.04 | +57.8% |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=128] | 16 | 6890.91 | 5753.55 | +19.8% | 9694.83 | 5772.56 | +67.9% |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=128] | 32 | 7323.45 | 7565.50 | -3.2% | 12941.68 | 7574.62 | +70.9% |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=128] | 64 | 9193.46 | 12835.89 | -28.4% | 18445.44 | 12847.60 | +43.6% |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=128] | 128 | 14577.36 | 24088.09 | -39.5% | 25368.14 | 24099.72 | +5.3% |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=256] | 1 | 6693.92 | 5594.66 | +19.6% | 6939.15 | 5597.08 | +24.0% |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=256] | 8 | 6815.43 | 5753.38 | +18.5% | 9825.35 | 5763.17 | +70.5% |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=256] | 16 | 7016.75 | 6043.35 | +16.1% | 11052.44 | 6047.24 | +82.8% |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=256] | 32 | 7842.24 | 9100.10 | -13.8% | 15316.38 | 9106.17 | +68.2% |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=256] | 64 | 10636.10 | 16129.59 | -34.1% | 22457.13 | 16140.12 | +39.1% |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=256] | 128 | 18192.30 | 30561.00 | -40.5% | 31504.84 | 30561.61 | +3.1% |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=512] | 1 | 6578.81 | 5597.11 | +17.5% | 7020.36 | 5601.94 | +25.3% |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=512] | 8 | 6807.07 | 5704.27 | +19.3% | 11314.13 | 5705.32 | +98.3% |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=512] | 16 | 7478.88 | 7325.68 | +2.1% | 13854.81 | 7331.86 | +89.0% |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=512] | 32 | 9482.30 | 12409.87 | -23.6% | 19786.23 | 12413.31 | +59.4% |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=512] | 64 | 13928.78 | 22652.56 | -38.5% | 29646.87 | 22657.70 | +30.8% |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=512] | 128 | 25257.35 | 43437.41 | -41.9% | 43479.43 | 43455.76 | +0.1% |
| facebook/opt-125m [max_new_tokens=128, seq_len=128] | 1 | 467.36 | 530.48 | -11.9% | 508.06 | 530.73 | -4.3% |
| facebook/opt-125m [max_new_tokens=128, seq_len=128] | 8 | 475.13 | 545.92 | -13.0% | 560.16 | 546.29 | +2.5% |
| facebook/opt-125m [max_new_tokens=128, seq_len=128] | 16 | 501.97 | 558.17 | -10.1% | 580.97 | 562.81 | +3.2% |
| facebook/opt-125m [max_new_tokens=128, seq_len=128] | 32 | 535.10 | 618.16 | -13.4% | 839.22 | 618.76 | +35.6% |
| facebook/opt-125m [max_new_tokens=128, seq_len=128] | 64 | 746.93 | 756.90 | -1.3% | 1073.30 | 757.11 | +41.8% |
| facebook/opt-125m [max_new_tokens=128, seq_len=128] | 128 | 1066.36 | 1031.44 | +3.4% | 1704.94 | 1031.65 | +65.3% |
| facebook/opt-125m [max_new_tokens=128, seq_len=256] | 1 | 468.98 | 535.66 | -12.4% | 508.38 | 536.30 | -5.2% |
| facebook/opt-125m [max_new_tokens=128, seq_len=256] | 8 | 478.58 | 554.23 | -13.6% | 670.41 | 554.35 | +20.9% |
| facebook/opt-125m [max_new_tokens=128, seq_len=256] | 16 | 550.13 | 597.76 | -8.0% | 718.93 | 597.79 | +20.3% |
| facebook/opt-125m [max_new_tokens=128, seq_len=256] | 32 | 645.07 | 712.65 | -9.5% | 1057.97 | 712.84 | +48.4% |
| facebook/opt-125m [max_new_tokens=128, seq_len=256] | 64 | 1032.13 | 996.27 | +3.6% | 1563.70 | 996.38 | +56.9% |
| facebook/opt-125m [max_new_tokens=128, seq_len=256] | 128 | 1684.92 | 1439.77 | +17.0% | 2634.22 | 1440.05 | +82.9% |
| facebook/opt-125m [max_new_tokens=128, seq_len=512] | 1 | 471.67 | 532.97 | -11.5% | 508.11 | 533.23 | -4.7% |
| facebook/opt-125m [max_new_tokens=128, seq_len=512] | 8 | 505.89 | 594.98 | -15.0% | 871.46 | 595.06 | +46.5% |
| facebook/opt-125m [max_new_tokens=128, seq_len=512] | 16 | 667.90 | 701.37 | -4.8% | 1003.72 | 701.53 | +43.1% |
| facebook/opt-125m [max_new_tokens=128, seq_len=512] | 32 | 900.00 | 940.97 | -4.4% | 1525.94 | 941.18 | +62.1% |
| facebook/opt-125m [max_new_tokens=128, seq_len=512] | 64 | 1637.54 | 1403.56 | +16.7% | 2547.67 | 1404.57 | +81.4% |
| facebook/opt-125m [max_new_tokens=128, seq_len=512] | 128 | 2954.91 | 2387.72 | +23.8% | 4451.58 | 2388.59 | +86.4% |
| facebook/opt-125m [max_new_tokens=256, seq_len=128] | 1 | 935.82 | 1056.81 | -11.4% | 1016.65 | 1057.34 | -3.8% |
| facebook/opt-125m [max_new_tokens=256, seq_len=128] | 8 | 949.62 | 1083.34 | -12.3% | 1226.05 | 1083.96 | +13.1% |
| facebook/opt-125m [max_new_tokens=256, seq_len=128] | 16 | 1041.71 | 1134.25 | -8.2% | 1288.29 | 1134.37 | +13.6% |
| facebook/opt-125m [max_new_tokens=256, seq_len=128] | 32 | 1152.26 | 1282.17 | -10.1% | 1868.73 | 1282.47 | +45.7% |
| facebook/opt-125m [max_new_tokens=256, seq_len=128] | 64 | 1721.51 | 1634.10 | +5.3% | 2573.96 | 1635.66 | +57.4% |
| facebook/opt-125m [max_new_tokens=256, seq_len=128] | 128 | 2625.91 | 2313.75 | +13.5% | 4201.92 | 2314.22 | +81.6% |
| facebook/opt-125m [max_new_tokens=256, seq_len=256] | 1 | 939.06 | 1062.00 | -11.6% | 1017.33 | 1062.40 | -4.2% |
| facebook/opt-125m [max_new_tokens=256, seq_len=256] | 8 | 954.04 | 1113.34 | -14.3% | 1443.77 | 1113.87 | +29.6% |
| facebook/opt-125m [max_new_tokens=256, seq_len=256] | 16 | 1131.58 | 1219.12 | -7.2% | 1557.64 | 1219.34 | +27.7% |
| facebook/opt-125m [max_new_tokens=256, seq_len=256] | 32 | 1353.54 | 1482.28 | -8.7% | 2286.92 | 1491.71 | +53.3% |
| facebook/opt-125m [max_new_tokens=256, seq_len=256] | 64 | 2254.77 | 2011.74 | +12.1% | 3514.28 | 2012.96 | +74.6% |
| facebook/opt-125m [max_new_tokens=256, seq_len=256] | 128 | 3785.98 | 3075.96 | +23.1% | 5976.49 | 3082.26 | +93.9% |
| facebook/opt-125m [max_new_tokens=256, seq_len=512] | 1 | 941.61 | 1069.01 | -11.9% | 1015.48 | 1069.74 | -5.1% |
| facebook/opt-125m [max_new_tokens=256, seq_len=512] | 8 | 1019.90 | 1189.36 | -14.2% | 1779.09 | 1189.48 | +49.6% |
| facebook/opt-125m [max_new_tokens=256, seq_len=512] | 16 | 1358.81 | 1406.48 | -3.4% | 2089.69 | 1407.09 | +48.5% |
| facebook/opt-125m [max_new_tokens=256, seq_len=512] | 32 | 1856.40 | 1875.97 | -1.0% | 3196.79 | 1876.20 | +70.4% |
| facebook/opt-125m [max_new_tokens=256, seq_len=512] | 64 | 3358.33 | 2791.15 | +20.3% | 5301.93 | 2791.53 | +89.9% |
| facebook/opt-125m [max_new_tokens=256, seq_len=512] | 128 | 6055.57 | 4786.95 | +26.5% | 9156.01 | 4788.74 | +91.2% |
| facebook/opt-125m [max_new_tokens=512, seq_len=128] | 1 | 1876.59 | 2126.67 | -11.8% | 2035.91 | 2127.41 | -4.3% |
| facebook/opt-125m [max_new_tokens=512, seq_len=128] | 8 | 1914.44 | 2226.35 | -14.0% | 2854.08 | 2229.05 | +28.0% |
| facebook/opt-125m [max_new_tokens=512, seq_len=128] | 16 | 2256.10 | 2425.71 | -7.0% | 3092.39 | 2428.52 | +27.3% |
| facebook/opt-125m [max_new_tokens=512, seq_len=128] | 32 | 2682.57 | 2929.50 | -8.4% | 4540.58 | 2931.04 | +54.9% |
| facebook/opt-125m [max_new_tokens=512, seq_len=128] | 64 | 4416.04 | 3924.52 | +12.5% | 6893.52 | 3924.76 | +75.6% |
| facebook/opt-125m [max_new_tokens=512, seq_len=128] | 128 | 7342.48 | 5985.32 | +22.7% | 11624.07 | 5989.39 | +94.1% |
| facebook/opt-125m [max_new_tokens=512, seq_len=256] | 1 | 1880.06 | 2155.95 | -12.8% | 2036.40 | 2158.73 | -5.7% |
| facebook/opt-125m [max_new_tokens=512, seq_len=256] | 8 | 1957.62 | 2309.89 | -15.3% | 3206.18 | 2314.76 | +38.5% |
| facebook/opt-125m [max_new_tokens=512, seq_len=256] | 16 | 2458.50 | 2608.16 | -5.7% | 3610.28 | 2608.35 | +38.4% |
| facebook/opt-125m [max_new_tokens=512, seq_len=256] | 32 | 3133.10 | 3298.11 | -5.0% | 5402.00 | 3300.91 | +63.7% |
| facebook/opt-125m [max_new_tokens=512, seq_len=256] | 64 | 5448.67 | 4644.52 | +17.3% | 8637.83 | 4645.27 | +85.9% |
| facebook/opt-125m [max_new_tokens=512, seq_len=256] | 128 | 9503.28 | 7504.85 | +26.6% | 14761.31 | 7508.97 | +96.6% |
| facebook/opt-125m [max_new_tokens=512, seq_len=512] | 1 | 1880.28 | 2137.14 | -12.0% | 2031.32 | 2137.62 | -5.0% |
| facebook/opt-125m [max_new_tokens=512, seq_len=512] | 8 | 2125.45 | 2441.01 | -12.9% | 3753.91 | 2442.01 | +53.7% |
| facebook/opt-125m [max_new_tokens=512, seq_len=512] | 16 | 2924.82 | 2957.52 | -1.1% | 4627.25 | 2958.44 | +56.4% |
| facebook/opt-125m [max_new_tokens=512, seq_len=512] | 32 | 4177.37 | 3998.57 | +4.5% | 7226.23 | 3999.00 | +80.7% |
| facebook/opt-125m [max_new_tokens=512, seq_len=512] | 64 | 7550.53 | 6071.67 | +24.4% | 11966.73 | 6127.56 | +95.3% |
| facebook/opt-125m [max_new_tokens=512, seq_len=512] | 128 | 13715.44 | 10740.94 | +27.7% | 20439.54 | 10749.07 | +90.2% |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=128] | 1 | 2301.21 | 2386.33 | -3.6% | 2390.02 | 2386.39 | +0.2% |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=128] | 8 | 2415.53 | 2739.28 | -11.8% | 2962.44 | 2739.73 | +8.1% |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=128] | 16 | 2453.03 | 2556.36 | -4.0% | 3637.77 | 2557.31 | +42.2% |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=128] | 32 | 2864.42 | 2956.84 | -3.1% | 4544.95 | 2958.26 | +53.6% |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=128] | 64 | 3883.03 | 5422.40 | -28.4% | 6813.05 | 5425.37 | +25.6% |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=128] | 128 | 6167.92 | 9900.21 | -37.7% | 9707.04 | 9902.54 | -2.0% |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=256] | 1 | 4614.58 | 4751.35 | -2.9% | 4895.87 | 4752.74 | +3.0% |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=256] | 8 | 4848.90 | 5082.50 | -4.6% | 6521.46 | 5090.27 | +28.1% |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=256] | 16 | 5166.69 | 5054.76 | +2.2% | 8420.38 | 5258.12 | +60.1% |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=256] | 32 | 6702.42 | 6852.04 | -2.2% | 11158.07 | 6864.18 | +62.6% |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=256] | 64 | 10103.59 | 12643.21 | -20.1% | 17309.34 | 12648.50 | +36.8% |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=512] | 1 | 9242.37 | 9495.38 | -2.7% | 10187.01 | 9501.69 | +7.2% |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=512] | 8 | 9950.33 | 10025.23 | -0.7% | 15331.18 | 10036.29 | +52.8% |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=512] | 16 | 12482.47 | 11332.86 | +10.1% | 21651.02 | 11336.69 | +91.0% |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=512] | 32 | 18811.65 | 17821.22 | +5.6% | 30909.69 | 17826.40 | +73.4% |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=128] | 1 | 2289.26 | 2396.24 | -4.5% | 2328.41 | 2396.54 | -2.8% |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=128] | 8 | 2443.08 | 2569.55 | -4.9% | 3419.43 | 2569.86 | +33.1% |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=128] | 16 | 2522.12 | 2661.67 | -5.2% | 4245.75 | 2661.80 | +59.5% |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=128] | 32 | 3232.31 | 4692.66 | -31.1% | 6086.19 | 4694.82 | +29.6% |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=128] | 64 | 4776.50 | 8678.21 | -45.0% | 9284.90 | 8680.44 | +7.0% |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=256] | 1 | 4590.97 | 4800.93 | -4.4% | 4717.88 | 4801.53 | -1.7% |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=256] | 8 | 4876.94 | 5064.22 | -3.7% | 7396.65 | 5066.17 | +46.0% |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=256] | 16 | 5253.70 | 5631.87 | -6.7% | 9554.32 | 5634.91 | +69.6% |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=256] | 32 | 7471.12 | 10165.60 | -26.5% | 14074.12 | 10169.81 | +38.4% |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=256] | 64 | 11649.81 | 18700.07 | -37.7% | 21918.11 | 18719.45 | +17.1% |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=512] | 1 | 9195.41 | 9617.39 | -4.4% | 9776.26 | 9623.71 | +1.6% |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=512] | 8 | 10058.85 | 10080.35 | -0.2% | 17043.03 | 10086.89 | +69.0% |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=512] | 16 | 12790.83 | 13345.75 | -4.2% | 23837.19 | 13361.32 | +78.4% |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=512] | 32 | 20382.16 | 24243.81 | -15.9% | 36575.65 | 24260.37 | +50.8% |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=128] | 1 | 2268.89 | 2372.37 | -4.4% | 2612.01 | 2372.75 | +10.1% |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=128] | 8 | 2525.77 | 2597.02 | -2.7% | 4081.20 | 2599.06 | +57.0% |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=128] | 16 | 2796.70 | 4282.02 | -34.7% | 5931.10 | 4283.60 | +38.5% |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=128] | 32 | 4423.01 | 7682.56 | -42.4% | 8798.80 | 7683.80 | +14.5% |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=128] | 64 | 7010.16 | 14523.55 | -51.7% | 13259.69 | 14528.11 | -8.7% |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=256] | 1 | 4541.77 | 4773.74 | -4.9% | 5365.71 | 4785.21 | +12.1% |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=256] | 8 | 4965.76 | 5101.03 | -2.7% | 8615.79 | 5102.90 | +68.8% |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=256] | 16 | 5693.03 | 8629.24 | -34.0% | 12709.20 | 8636.64 | +47.2% |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=256] | 32 | 9470.30 | 15590.76 | -39.3% | 19059.02 | 15599.54 | +22.2% |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=512] | 1 | 9088.53 | 9475.03 | -4.1% | 11157.41 | 9477.61 | +17.7% |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=512] | 8 | 10358.32 | 10785.83 | -4.0% | 19378.38 | 10791.13 | +79.6% |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=512] | 16 | 13826.36 | 19088.69 | -27.6% | 29932.57 | 19091.23 | +56.8% |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=512] | 32 | 23999.20 | 34550.79 | -30.5% | 46106.59 | 34560.46 | +33.4% |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=128] | 1 | 1142.36 | 1283.48 | -11.0% | 1201.00 | 1297.03 | -7.4% |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=128] | 8 | 1201.81 | 1340.00 | -10.3% | 1223.34 | 1340.06 | -8.7% |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=128] | 16 | 1203.26 | 1348.00 | -10.7% | 1225.13 | 1348.19 | -9.1% |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=128] | 32 | 1217.02 | 1353.39 | -10.1% | 1275.25 | 1353.99 | -5.8% |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=128] | 64 | 1262.52 | 1379.25 | -8.5% | 1357.66 | 1381.03 | -1.7% |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=128] | 128 | 1315.82 | 1396.34 | -5.8% | 1694.68 | 1396.45 | +21.4% |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=256] | 1 | 2308.82 | 2535.04 | -8.9% | 2409.94 | 2535.64 | -5.0% |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=256] | 8 | 2398.14 | 2647.66 | -9.4% | 2438.56 | 2650.62 | -8.0% |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=256] | 16 | 2409.07 | 2663.91 | -9.6% | 2452.11 | 2665.56 | -8.0% |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=256] | 32 | 2444.89 | 2682.43 | -8.9% | 2680.68 | 2695.40 | -0.5% |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=256] | 64 | 2587.52 | 2720.08 | -4.9% | 3022.97 | 2722.11 | +11.1% |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=256] | 128 | 2825.82 | 2833.10 | -0.3% | 4112.60 | 2834.02 | +45.1% |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=512] | 1 | 4645.00 | 5099.96 | -8.9% | 4831.32 | 5103.73 | -5.3% |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=512] | 8 | 4817.52 | 5348.45 | -9.9% | 4870.01 | 5350.23 | -9.0% |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=512] | 16 | 4881.16 | 5404.27 | -9.7% | 4956.03 | 5411.44 | -8.4% |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=512] | 32 | 4935.69 | 5415.64 | -8.9% | 6075.92 | 5423.77 | +12.0% |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=512] | 64 | 5639.32 | 5400.51 | +4.4% | 7706.25 | 5404.25 | +42.6% |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=512] | 128 | 7366.98 | 6870.77 | +7.2% | 11489.90 | 6876.62 | +67.1% |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=128] | 1 | 1139.42 | 1291.67 | -11.8% | 1195.04 | 1292.20 | -7.5% |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=128] | 8 | 1191.89 | 1350.81 | -11.8% | 1213.87 | 1353.01 | -10.3% |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=128] | 16 | 1198.98 | 1356.61 | -11.6% | 1225.03 | 1357.45 | -9.8% |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=128] | 32 | 1248.70 | 1378.93 | -9.4% | 1341.93 | 1379.39 | -2.7% |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=128] | 64 | 1320.09 | 1407.32 | -6.2% | 1539.42 | 1408.19 | +9.3% |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=128] | 128 | 1427.73 | 1711.90 | -16.6% | 2273.37 | 1712.94 | +32.7% |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=256] | 1 | 2298.28 | 2562.73 | -10.3% | 2396.26 | 2562.78 | -6.5% |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=256] | 8 | 2380.47 | 2686.11 | -11.4% | 2421.04 | 2686.36 | -9.9% |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=256] | 16 | 2397.10 | 2697.31 | -11.1% | 2471.37 | 2700.19 | -8.5% |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=256] | 32 | 2497.83 | 2751.80 | -9.2% | 2838.89 | 2752.32 | +3.1% |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=256] | 64 | 2648.07 | 2764.16 | -4.2% | 3427.52 | 2764.45 | +24.0% |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=256] | 128 | 2991.83 | 3678.15 | -18.7% | 5180.59 | 3682.03 | +40.7% |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=512] | 1 | 4619.80 | 5136.12 | -10.1% | 4802.79 | 5138.12 | -6.5% |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=512] | 8 | 4783.45 | 5431.87 | -11.9% | 4835.86 | 5432.55 | -11.0% |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=512] | 16 | 4854.48 | 5458.25 | -11.1% | 5180.30 | 5458.50 | -5.1% |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=512] | 32 | 4997.12 | 5482.02 | -8.8% | 6420.03 | 5484.42 | +17.1% |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=512] | 64 | 5771.24 | 5581.22 | +3.4% | 8560.17 | 5593.38 | +53.0% |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=512] | 128 | 7727.40 | 8842.19 | -12.6% | 13536.19 | 8860.72 | +52.8% |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=128] | 1 | 1134.73 | 1296.65 | -12.5% | 1182.70 | 1297.54 | -8.9% |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=128] | 8 | 1198.69 | 1375.01 | -12.8% | 1210.03 | 1375.65 | -12.0% |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=128] | 16 | 1230.25 | 1406.79 | -12.5% | 1241.59 | 1407.09 | -11.8% |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=128] | 32 | 1321.76 | 1437.55 | -8.1% | 1608.68 | 1437.74 | +11.9% |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=128] | 64 | 1431.43 | 1588.98 | -9.9% | 2187.81 | 1589.00 | +37.7% |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=128] | 128 | 1839.56 | 3021.17 | -39.1% | 3467.31 | 3021.41 | +14.8% |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=256] | 1 | 2289.53 | 2571.27 | -11.0% | 2363.02 | 2585.25 | -8.6% |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=256] | 8 | 2380.16 | 2716.05 | -12.4% | 2433.49 | 2716.78 | -10.4% |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=256] | 16 | 2427.85 | 2757.14 | -11.9% | 2490.49 | 2757.16 | -9.7% |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=256] | 32 | 2548.36 | 2765.11 | -7.8% | 3351.14 | 2766.34 | +21.1% |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=256] | 64 | 2766.81 | 3102.58 | -10.8% | 4590.55 | 3103.50 | +47.9% |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=256] | 128 | 3698.95 | 5983.78 | -38.2% | 7292.67 | 5987.05 | +21.8% |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=512] | 1 | 4601.89 | 5134.71 | -10.4% | 4726.54 | 5148.87 | -8.2% |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=512] | 8 | 4752.15 | 5427.89 | -12.4% | 5099.69 | 5442.35 | -6.3% |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=512] | 16 | 4857.77 | 5505.32 | -11.8% | 5328.79 | 5505.43 | -3.2% |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=512] | 32 | 5002.55 | 5453.24 | -8.3% | 7424.86 | 5455.13 | +36.1% |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=512] | 64 | 6085.72 | 6791.58 | -10.4% | 10752.77 | 6799.01 | +58.2% |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=512] | 128 | 9042.76 | 13135.28 | -31.2% | 17485.32 | 13149.54 | +33.0% |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=128] | 1 | 575.83 | 723.18 | -20.4% | 582.23 | 733.48 | -20.6% |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=128] | 8 | 580.21 | 814.93 | -28.8% | 589.54 | 816.07 | -27.8% |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=128] | 16 | 584.21 | 761.30 | -23.3% | 587.90 | 761.50 | -22.8% |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=128] | 32 | 590.30 | 767.78 | -23.1% | 619.89 | 768.20 | -19.3% |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=128] | 64 | 595.06 | 770.27 | -22.7% | 663.85 | 770.81 | -13.9% |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=128] | 128 | 649.83 | 783.81 | -17.1% | 755.89 | 783.87 | -3.6% |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=256] | 1 | 1148.52 | 1436.35 | -20.0% | 1165.22 | 1448.94 | -19.6% |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=256] | 8 | 1159.42 | 1508.42 | -23.1% | 1183.77 | 1509.21 | -21.6% |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=256] | 16 | 1165.61 | 1512.96 | -23.0% | 1179.65 | 1513.99 | -22.1% |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=256] | 32 | 1179.06 | 1529.54 | -22.9% | 1262.08 | 1529.88 | -17.5% |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=256] | 64 | 1212.78 | 1536.77 | -21.1% | 1426.28 | 1537.43 | -7.2% |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=256] | 128 | 1397.41 | 1544.49 | -9.5% | 1751.93 | 1545.01 | +13.4% |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=512] | 1 | 2296.65 | 2889.43 | -20.5% | 2334.09 | 2890.70 | -19.3% |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=512] | 8 | 2323.49 | 3042.59 | -23.6% | 2403.27 | 3043.33 | -21.0% |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=512] | 16 | 2336.13 | 3061.78 | -23.7% | 2397.53 | 3063.52 | -21.7% |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=512] | 32 | 2361.63 | 3079.76 | -23.3% | 2684.79 | 3080.17 | -12.8% |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=512] | 64 | 2595.96 | 3084.80 | -15.8% | 3379.08 | 3087.76 | +9.4% |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=512] | 128 | 3286.89 | 3139.22 | +4.7% | 4623.96 | 3140.40 | +47.2% |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=128] | 1 | 575.90 | 730.55 | -21.2% | 584.61 | 730.79 | -20.0% |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=128] | 8 | 580.24 | 766.32 | -24.3% | 589.28 | 766.95 | -23.2% |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=128] | 16 | 586.32 | 812.88 | -27.9% | 615.99 | 822.88 | -25.1% |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=128] | 32 | 593.47 | 775.99 | -23.5% | 628.47 | 802.52 | -21.7% |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=128] | 64 | 608.50 | 784.01 | -22.4% | 739.48 | 785.05 | -5.8% |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=128] | 128 | 699.96 | 806.58 | -13.2% | 908.42 | 806.79 | +12.6% |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=256] | 1 | 1149.36 | 1453.47 | -20.9% | 1167.54 | 1454.37 | -19.7% |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=256] | 8 | 1159.46 | 1590.35 | -27.1% | 1183.17 | 1629.72 | -27.4% |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=256] | 16 | 1171.08 | 1529.74 | -23.4% | 1239.19 | 1530.94 | -19.1% |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=256] | 32 | 1185.44 | 1543.19 | -23.2% | 1276.38 | 1544.00 | -17.3% |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=256] | 64 | 1225.77 | 1549.65 | -20.9% | 1600.16 | 1550.35 | +3.2% |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=256] | 128 | 1486.98 | 1569.11 | -5.2% | 2040.61 | 1569.79 | +30.0% |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=512] | 1 | 2303.71 | 2883.57 | -20.1% | 2336.28 | 2883.97 | -19.0% |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=512] | 8 | 2323.53 | 3021.93 | -23.1% | 2401.86 | 3022.30 | -20.5% |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=512] | 16 | 2345.06 | 3031.69 | -22.6% | 2552.78 | 3031.93 | -15.8% |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=512] | 32 | 2397.62 | 3066.10 | -21.8% | 2742.15 | 3066.56 | -10.6% |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=512] | 64 | 2608.95 | 3052.96 | -14.5% | 3753.56 | 3055.43 | +22.8% |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=512] | 128 | 3460.83 | 3376.30 | +2.5% | 5183.27 | 3390.33 | +52.9% |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=128] | 1 | 575.78 | 724.45 | -20.5% | 581.95 | 724.54 | -19.7% |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=128] | 8 | 582.71 | 762.36 | -23.6% | 619.18 | 762.77 | -18.8% |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=128] | 16 | 594.18 | 770.92 | -22.9% | 631.15 | 770.94 | -18.1% |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=128] | 32 | 613.53 | 790.35 | -22.4% | 701.38 | 790.54 | -11.3% |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=128] | 64 | 693.44 | 874.65 | -20.7% | 930.87 | 876.01 | +6.3% |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=128] | 128 | 849.26 | 1079.64 | -21.3% | 1335.62 | 1079.71 | +23.7% |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=256] | 1 | 1148.37 | 1454.91 | -21.1% | 1164.61 | 1455.01 | -20.0% |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=256] | 8 | 1161.21 | 1527.47 | -24.0% | 1237.94 | 1529.11 | -19.0% |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=256] | 16 | 1178.52 | 1543.97 | -23.7% | 1266.15 | 1546.01 | -18.1% |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=256] | 32 | 1205.37 | 1556.09 | -22.5% | 1440.71 | 1556.11 | -7.4% |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=256] | 64 | 1380.91 | 1572.97 | -12.2% | 1943.47 | 1574.64 | +23.4% |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=256] | 128 | 1657.11 | 2145.27 | -22.8% | 2802.50 | 2149.03 | +30.4% |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=512] | 1 | 2296.30 | 2878.63 | -20.2% | 2332.73 | 2882.03 | -19.1% |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=512] | 8 | 2321.86 | 3017.56 | -23.1% | 2488.99 | 3018.20 | -17.5% |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=512] | 16 | 2351.44 | 3039.48 | -22.6% | 2643.16 | 3041.16 | -13.1% |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=512] | 32 | 2414.41 | 3066.66 | -21.3% | 3105.37 | 3068.89 | +1.2% |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=512] | 64 | 2812.61 | 3049.15 | -7.8% | 4391.68 | 3062.48 | +43.4% |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=512] | 128 | 3780.57 | 4627.78 | -18.3% | 6614.43 | 4635.28 | +42.7% |
| google/mobilenet_v2_1.0_224 [resolution=128] | 1 | — | 3.83 | — | — | 3.85 | — |
| google/mobilenet_v2_1.0_224 [resolution=128] | 8 | — | 3.85 | — | — | 3.90 | — |
| google/mobilenet_v2_1.0_224 [resolution=128] | 16 | — | 3.86 | — | — | 3.93 | — |
| google/mobilenet_v2_1.0_224 [resolution=128] | 32 | — | 3.99 | — | — | 4.00 | — |
| google/mobilenet_v2_1.0_224 [resolution=128] | 64 | — | 3.83 | — | — | 3.85 | — |
| google/mobilenet_v2_1.0_224 [resolution=128] | 128 | — | 6.94 | — | — | 6.95 | — |
| google/mobilenet_v2_1.0_224 [resolution=224] | 1 | — | 3.89 | — | — | 3.90 | — |
| google/mobilenet_v2_1.0_224 [resolution=224] | 8 | — | 3.91 | — | — | 3.92 | — |
| google/mobilenet_v2_1.0_224 [resolution=224] | 16 | — | 3.88 | — | — | 3.90 | — |
| google/mobilenet_v2_1.0_224 [resolution=224] | 32 | — | 4.51 | — | — | 4.52 | — |
| google/mobilenet_v2_1.0_224 [resolution=224] | 64 | — | 10.48 | — | — | 10.50 | — |
| google/mobilenet_v2_1.0_224 [resolution=224] | 128 | — | 22.47 | — | — | 22.47 | — |
| google/mobilenet_v2_1.0_224 [resolution=256] | 1 | — | 3.84 | — | — | 3.85 | — |
| google/mobilenet_v2_1.0_224 [resolution=256] | 8 | — | 3.91 | — | — | 3.91 | — |
| google/mobilenet_v2_1.0_224 [resolution=256] | 16 | — | 3.81 | — | — | 3.82 | — |
| google/mobilenet_v2_1.0_224 [resolution=256] | 32 | — | 5.94 | — | — | 5.97 | — |
| google/mobilenet_v2_1.0_224 [resolution=256] | 64 | — | 13.37 | — | — | 13.37 | — |
| google/mobilenet_v2_1.0_224 [resolution=256] | 128 | — | 29.69 | — | — | 29.72 | — |
| google/mobilenet_v2_1.0_224 [resolution=512] | 1 | — | 3.90 | — | — | 3.91 | — |
| google/mobilenet_v2_1.0_224 [resolution=512] | 8 | — | 5.86 | — | — | 5.86 | — |
| google/mobilenet_v2_1.0_224 [resolution=512] | 16 | — | 12.99 | — | — | 13.00 | — |
| google/mobilenet_v2_1.0_224 [resolution=512] | 32 | — | 28.66 | — | — | 28.69 | — |
| google/mobilenet_v2_1.0_224 [resolution=512] | 64 | — | 62.40 | — | — | 62.44 | — |
| google/mobilenet_v2_1.0_224 [resolution=512] | 128 | — | 132.20 | — | — | 132.22 | — |
| google/vit-large-patch16-224 | 1 | 4.87 | 5.10 | -4.5% | 5.61 | 5.11 | +9.9% |
| google/vit-large-patch16-224 | 8 | 12.50 | 12.58 | -0.7% | 13.74 | 12.58 | +9.2% |
| google/vit-large-patch16-224 | 16 | 23.46 | 22.14 | +6.0% | 25.80 | 22.15 | +16.5% |
| google/vit-large-patch16-224 | 32 | 46.07 | 42.95 | +7.3% | 50.68 | 42.99 | +17.9% |
| google/vit-large-patch16-224 | 64 | 87.44 | 84.25 | +3.8% | 97.93 | 84.32 | +16.1% |
| google/vit-large-patch16-224 | 128 | 183.49 | 173.98 | +5.5% | 205.36 | 173.99 | +18.0% |
| microsoft/resnet-18 [resolution=128] | 1 | 0.90 | 1.49 | -39.9% | 0.99 | 1.53 | -35.3% |
| microsoft/resnet-18 [resolution=128] | 8 | 0.91 | 1.56 | -41.4% | 1.09 | 1.73 | -37.3% |
| microsoft/resnet-18 [resolution=128] | 16 | 1.02 | 1.53 | -33.5% | 1.28 | 1.56 | -17.7% |
| microsoft/resnet-18 [resolution=128] | 32 | 1.28 | 1.45 | -12.0% | 1.71 | 1.49 | +14.6% |
| microsoft/resnet-18 [resolution=128] | 64 | 2.10 | 2.49 | -15.6% | 2.80 | 2.50 | +11.8% |
| microsoft/resnet-18 [resolution=128] | 128 | 3.75 | 4.75 | -21.0% | 5.06 | 4.75 | +6.5% |
| microsoft/resnet-18 [resolution=224] | 1 | 0.93 | 1.56 | -40.0% | 1.07 | 1.59 | -32.7% |
| microsoft/resnet-18 [resolution=224] | 8 | 1.19 | 1.59 | -25.2% | 1.50 | 1.62 | -6.9% |
| microsoft/resnet-18 [resolution=224] | 16 | 1.73 | 1.99 | -13.0% | 2.25 | 1.99 | +13.1% |
| microsoft/resnet-18 [resolution=224] | 32 | 3.02 | 3.75 | -19.5% | 3.89 | 3.75 | +3.7% |
| microsoft/resnet-18 [resolution=224] | 64 | 5.68 | 7.17 | -20.7% | 7.75 | 7.19 | +7.8% |
| microsoft/resnet-18 [resolution=224] | 128 | 11.63 | 15.33 | -24.1% | 15.18 | 15.34 | -1.1% |
| microsoft/resnet-18 [resolution=256] | 1 | 0.92 | 1.51 | -39.4% | 1.01 | 1.56 | -35.2% |
| microsoft/resnet-18 [resolution=256] | 8 | 1.28 | 1.48 | -13.6% | 1.71 | 1.54 | +10.7% |
| microsoft/resnet-18 [resolution=256] | 16 | 2.09 | 2.44 | -14.4% | 2.74 | 2.46 | +11.6% |
| microsoft/resnet-18 [resolution=256] | 32 | 3.74 | 4.72 | -20.8% | 5.00 | 4.73 | +5.7% |
| microsoft/resnet-18 [resolution=256] | 64 | 7.40 | 9.21 | -19.6% | 10.17 | 9.21 | +10.4% |
| microsoft/resnet-18 [resolution=256] | 128 | 15.30 | 19.69 | -22.3% | 20.17 | 19.70 | +2.4% |
| microsoft/resnet-18 [resolution=512] | 1 | 1.02 | 1.57 | -34.9% | 1.29 | 1.60 | -19.8% |
| microsoft/resnet-18 [resolution=512] | 8 | 3.75 | 4.76 | -21.3% | 4.98 | 4.78 | +4.2% |
| microsoft/resnet-18 [resolution=512] | 16 | 7.38 | 9.22 | -20.0% | 10.00 | 9.22 | +8.4% |
| microsoft/resnet-18 [resolution=512] | 32 | 15.20 | 20.03 | -24.1% | 20.02 | 20.05 | -0.1% |
| microsoft/resnet-18 [resolution=512] | 64 | 31.46 | 41.43 | -24.1% | 41.12 | 41.46 | -0.8% |
| microsoft/resnet-18 [resolution=512] | 128 | 64.81 | 83.62 | -22.5% | 82.39 | 83.70 | -1.6% |
| microsoft/resnet-50 [resolution=128] | 1 | 1.93 | 3.48 | -44.6% | 2.12 | 3.51 | -39.7% |
| microsoft/resnet-50 [resolution=128] | 8 | 1.99 | 3.61 | -44.8% | 2.51 | 3.71 | -32.4% |
| microsoft/resnet-50 [resolution=128] | 16 | 2.17 | 3.54 | -38.6% | 2.80 | 3.58 | -21.8% |
| microsoft/resnet-50 [resolution=128] | 32 | 2.89 | 3.59 | -19.5% | 3.90 | 3.59 | +8.5% |
| microsoft/resnet-50 [resolution=128] | 64 | 5.18 | 6.77 | -23.4% | 6.99 | 6.77 | +3.3% |
| microsoft/resnet-50 [resolution=128] | 128 | 10.59 | 15.21 | -30.4% | 13.84 | 15.21 | -9.0% |
| microsoft/resnet-50 [resolution=224] | 1 | 2.03 | 3.51 | -42.1% | 2.45 | 3.54 | -30.7% |
| microsoft/resnet-50 [resolution=224] | 8 | 2.66 | 3.52 | -24.4% | 3.33 | 3.57 | -6.8% |
| microsoft/resnet-50 [resolution=224] | 16 | 4.13 | 5.26 | -21.4% | 5.22 | 5.27 | -1.0% |
| microsoft/resnet-50 [resolution=224] | 32 | 8.06 | 11.24 | -28.3% | 10.18 | 11.25 | -9.5% |
| microsoft/resnet-50 [resolution=224] | 64 | 16.90 | 24.00 | -29.6% | 21.29 | 24.01 | -11.3% |
| microsoft/resnet-50 [resolution=224] | 128 | 36.58 | 50.44 | -27.5% | 43.29 | 50.45 | -14.2% |
| microsoft/resnet-50 [resolution=256] | 1 | 1.95 | 3.44 | -43.3% | 2.30 | 3.50 | -34.3% |
| microsoft/resnet-50 [resolution=256] | 8 | 2.89 | 3.49 | -17.3% | 3.85 | 3.50 | +10.1% |
| microsoft/resnet-50 [resolution=256] | 16 | 5.14 | 6.63 | -22.5% | 6.71 | 6.63 | +1.2% |
| microsoft/resnet-50 [resolution=256] | 32 | 10.58 | 14.54 | -27.2% | 13.58 | 14.56 | -6.7% |
| microsoft/resnet-50 [resolution=256] | 64 | 22.76 | 30.19 | -24.6% | 28.43 | 30.19 | -5.8% |
| microsoft/resnet-50 [resolution=256] | 128 | 48.49 | 64.92 | -25.3% | 57.46 | 64.96 | -11.5% |
| microsoft/resnet-50 [resolution=512] | 1 | 2.18 | 3.58 | -39.2% | 2.79 | 3.60 | -22.4% |
| microsoft/resnet-50 [resolution=512] | 8 | 10.55 | 14.00 | -24.7% | 13.43 | 14.02 | -4.2% |
| microsoft/resnet-50 [resolution=512] | 16 | 22.68 | 30.55 | -25.8% | 27.91 | 30.60 | -8.8% |
| microsoft/resnet-50 [resolution=512] | 32 | 48.20 | 64.82 | -25.6% | 57.02 | 64.93 | -12.2% |
| microsoft/resnet-50 [resolution=512] | 64 | 99.45 | 133.86 | -25.7% | 116.26 | 133.94 | -13.2% |
| microsoft/resnet-50 [resolution=512] | 128 | 202.77 | 271.17 | -25.2% | 232.05 | 271.27 | -14.5% |
| openai-community/gpt2 [max_new_tokens=128, seq_len=128] | 1 | 447.89 | 475.45 | -5.8% | 454.85 | 475.95 | -4.4% |
| openai-community/gpt2 [max_new_tokens=128, seq_len=128] | 8 | 450.72 | 499.39 | -9.7% | 477.58 | 499.60 | -4.4% |
| openai-community/gpt2 [max_new_tokens=128, seq_len=128] | 16 | 464.64 | 505.77 | -8.1% | 490.83 | 506.35 | -3.1% |
| openai-community/gpt2 [max_new_tokens=128, seq_len=128] | 32 | 486.61 | 510.31 | -4.6% | 617.02 | 517.92 | +19.1% |
| openai-community/gpt2 [max_new_tokens=128, seq_len=128] | 64 | 656.40 | 618.55 | +6.1% | 893.85 | 618.80 | +44.4% |
| openai-community/gpt2 [max_new_tokens=128, seq_len=128] | 128 | 910.22 | 1130.17 | -19.5% | 1492.69 | 1130.87 | +32.0% |
| openai-community/gpt2 [max_new_tokens=128, seq_len=256] | 1 | 448.82 | 499.75 | -10.2% | 455.77 | 500.00 | -8.8% |
| openai-community/gpt2 [max_new_tokens=128, seq_len=256] | 8 | 453.65 | 517.11 | -12.3% | 534.89 | 517.24 | +3.4% |
| openai-community/gpt2 [max_new_tokens=128, seq_len=256] | 16 | 493.89 | 525.44 | -6.0% | 579.01 | 525.59 | +10.2% |
| openai-community/gpt2 [max_new_tokens=128, seq_len=256] | 32 | 555.77 | 541.84 | +2.6% | 837.74 | 541.93 | +54.6% |
| openai-community/gpt2 [max_new_tokens=128, seq_len=256] | 64 | 925.51 | 943.51 | -1.9% | 1389.70 | 943.79 | +47.2% |
| openai-community/gpt2 [max_new_tokens=128, seq_len=256] | 128 | 1533.08 | 1758.23 | -12.8% | 2426.45 | 1758.81 | +38.0% |
| openai-community/gpt2 [max_new_tokens=128, seq_len=512] | 1 | 2.86 | 492.97 | — | 3.46 | 493.01 | — |
| openai-community/gpt2 [max_new_tokens=128, seq_len=512] | 8 | 13.86 | 531.04 | — | 15.90 | 531.83 | — |
| openai-community/gpt2 [max_new_tokens=128, seq_len=512] | 16 | 30.98 | 527.62 | — | 34.08 | 528.11 | — |
| openai-community/gpt2 [max_new_tokens=128, seq_len=512] | 32 | 61.49 | 838.36 | — | 67.64 | 838.54 | — |
| openai-community/gpt2 [max_new_tokens=128, seq_len=512] | 64 | 127.92 | 1562.75 | — | 141.85 | 1563.06 | — |
| openai-community/gpt2 [max_new_tokens=128, seq_len=512] | 128 | 256.43 | 2979.89 | — | 291.65 | 2980.55 | — |
| openai-community/gpt2 [max_new_tokens=256, seq_len=128] | 1 | 896.45 | 973.92 | -8.0% | 910.44 | 975.01 | -6.6% |
| openai-community/gpt2 [max_new_tokens=256, seq_len=128] | 8 | 902.12 | 1015.43 | -11.2% | 1010.24 | 1016.24 | -0.6% |
| openai-community/gpt2 [max_new_tokens=256, seq_len=128] | 16 | 949.86 | 1021.64 | -7.0% | 1058.87 | 1022.10 | +3.6% |
| openai-community/gpt2 [max_new_tokens=256, seq_len=128] | 32 | 1012.54 | 1018.97 | -0.6% | 1422.56 | 1020.18 | +39.4% |
| openai-community/gpt2 [max_new_tokens=256, seq_len=128] | 64 | 1519.27 | 1472.28 | +3.2% | 2214.81 | 1472.77 | +50.4% |
| openai-community/gpt2 [max_new_tokens=256, seq_len=128] | 128 | 2310.22 | 2712.65 | -14.8% | 3776.13 | 2713.80 | +39.1% |
| openai-community/gpt2 [max_new_tokens=256, seq_len=256] | 1 | 898.27 | 983.86 | -8.7% | 912.28 | 984.43 | -7.3% |
| openai-community/gpt2 [max_new_tokens=256, seq_len=256] | 8 | 907.15 | 1026.08 | -11.6% | 1124.29 | 1036.82 | +8.4% |
| openai-community/gpt2 [max_new_tokens=256, seq_len=256] | 16 | 1001.96 | 1021.87 | -1.9% | 1226.93 | 1022.25 | +20.0% |
| openai-community/gpt2 [max_new_tokens=256, seq_len=256] | 32 | 1127.75 | 1151.80 | -2.1% | 1840.86 | 1152.09 | +59.8% |
| openai-community/gpt2 [max_new_tokens=256, seq_len=256] | 64 | 2015.14 | 2058.57 | -2.1% | 3161.41 | 2059.49 | +53.5% |
| openai-community/gpt2 [max_new_tokens=256, seq_len=256] | 128 | 3474.36 | 3862.91 | -10.1% | 5556.41 | 3865.82 | +43.7% |
| openai-community/gpt2 [max_new_tokens=256, seq_len=512] | 1 | 2.86 | 973.49 | — | 3.46 | 974.47 | — |
| openai-community/gpt2 [max_new_tokens=256, seq_len=512] | 8 | 13.86 | 1037.40 | — | 15.90 | 1039.34 | — |
| openai-community/gpt2 [max_new_tokens=256, seq_len=512] | 16 | 30.98 | 1029.56 | — | 34.08 | 1029.84 | — |
| openai-community/gpt2 [max_new_tokens=256, seq_len=512] | 32 | 61.49 | 1741.94 | — | 67.64 | 1742.70 | — |
| openai-community/gpt2 [max_new_tokens=256, seq_len=512] | 64 | 127.92 | 3233.96 | — | 141.85 | 3236.62 | — |
| openai-community/gpt2 [max_new_tokens=256, seq_len=512] | 128 | 256.43 | 6166.72 | — | 291.65 | 6169.76 | — |
| openai-community/gpt2 [max_new_tokens=512, seq_len=128] | 1 | 2.17 | 1942.32 | — | 2.80 | 1943.70 | — |
| openai-community/gpt2 [max_new_tokens=512, seq_len=128] | 8 | 3.84 | 2013.22 | — | 4.38 | 2013.51 | — |
| openai-community/gpt2 [max_new_tokens=512, seq_len=128] | 16 | 6.88 | 1987.87 | — | 7.76 | 1990.02 | — |
| openai-community/gpt2 [max_new_tokens=512, seq_len=128] | 32 | 12.62 | 2381.14 | — | 14.72 | 2393.72 | — |
| openai-community/gpt2 [max_new_tokens=512, seq_len=128] | 64 | 28.65 | 4005.26 | — | 31.52 | 4007.75 | — |
| openai-community/gpt2 [max_new_tokens=512, seq_len=128] | 128 | 57.15 | 7515.59 | — | 62.87 | 7523.04 | — |
| openai-community/gpt2 [max_new_tokens=512, seq_len=256] | 1 | 2.43 | 1962.20 | — | 2.90 | 1962.54 | — |
| openai-community/gpt2 [max_new_tokens=512, seq_len=256] | 8 | 7.07 | 2045.23 | — | 7.96 | 2045.82 | — |
| openai-community/gpt2 [max_new_tokens=512, seq_len=256] | 16 | 13.12 | 2014.56 | — | 15.01 | 2014.84 | — |
| openai-community/gpt2 [max_new_tokens=512, seq_len=256] | 32 | 29.34 | 2820.84 | — | 32.28 | 2820.92 | — |
| openai-community/gpt2 [max_new_tokens=512, seq_len=256] | 64 | 58.59 | 5147.86 | — | 64.45 | 5151.50 | — |
| openai-community/gpt2 [max_new_tokens=512, seq_len=256] | 128 | 121.88 | 9744.63 | — | 134.35 | 9749.09 | — |
| openai-community/gpt2 [max_new_tokens=512, seq_len=512] | 1 | 2.86 | 1945.24 | — | 3.46 | 1946.14 | — |
| openai-community/gpt2 [max_new_tokens=512, seq_len=512] | 8 | 13.86 | 2046.48 | — | 15.90 | 2049.62 | — |
| openai-community/gpt2 [max_new_tokens=512, seq_len=512] | 16 | 30.98 | 2242.92 | — | 34.08 | 2243.64 | — |
| openai-community/gpt2 [max_new_tokens=512, seq_len=512] | 32 | 61.49 | 3992.98 | — | 67.64 | 3994.57 | — |
| openai-community/gpt2 [max_new_tokens=512, seq_len=512] | 64 | 127.92 | 7419.67 | — | 141.85 | 7423.39 | — |
| openai-community/gpt2 [max_new_tokens=512, seq_len=512] | 128 | 256.43 | 14182.02 | — | 291.65 | 14193.36 | — |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=128] | 1 | 747.97 | 826.10 | -9.5% | 784.89 | 827.55 | -5.2% |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=128] | 8 | 824.19 | 874.39 | -5.7% | 913.55 | 874.93 | +4.4% |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=128] | 16 | 892.10 | 889.75 | +0.3% | 1020.15 | 889.78 | +14.7% |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=128] | 32 | 1011.80 | 921.73 | +9.8% | 1308.57 | 923.04 | +41.8% |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=128] | 64 | 1322.13 | 1564.53 | -15.5% | 2113.90 | 1565.04 | +35.1% |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=128] | 128 | 2312.96 | 2841.69 | -18.6% | 3600.50 | 2842.53 | +26.7% |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=256] | 1 | 744.31 | 868.26 | -14.3% | 781.69 | 868.39 | -10.0% |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=256] | 8 | 855.09 | 905.92 | -5.6% | 1054.54 | 906.36 | +16.3% |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=256] | 16 | 919.36 | 910.23 | +1.0% | 1284.13 | 911.06 | +40.9% |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=256] | 32 | 1282.53 | 1312.30 | -2.3% | 1924.89 | 1312.40 | +46.7% |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=256] | 64 | 2153.00 | 2399.36 | -10.3% | 3390.11 | 2400.00 | +41.3% |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=256] | 128 | 3897.65 | 4478.40 | -13.0% | 5883.36 | 4479.62 | +31.3% |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=512] | 1 | 6.88 | 845.45 | — | 7.84 | 873.21 | — |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=512] | 8 | 42.17 | 899.79 | — | 50.63 | 900.06 | — |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=512] | 16 | 95.84 | 1174.74 | — | 105.43 | 1175.94 | — |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=512] | 32 | 186.24 | 2148.82 | — | 208.35 | 2149.07 | — |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=512] | 64 | 381.89 | 4019.39 | — | 439.30 | 4021.33 | — |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=512] | 128 | 762.78 | 7711.20 | — | 881.97 | 7713.21 | — |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=128] | 1 | 1494.59 | 1683.18 | -11.2% | 1569.61 | 1683.22 | -6.7% |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=128] | 8 | 1678.63 | 1767.93 | -5.1% | 1964.06 | 1768.47 | +11.1% |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=128] | 16 | 1789.52 | 1766.54 | +1.3% | 2273.39 | 1766.97 | +28.7% |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=128] | 32 | 2221.65 | 2137.53 | +3.9% | 3153.92 | 2138.15 | +47.5% |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=128] | 64 | 3316.97 | 3756.40 | -11.7% | 5331.89 | 3758.98 | +41.8% |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=128] | 128 | 5880.68 | 6923.97 | -15.1% | 9135.71 | 6930.42 | +31.8% |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=256] | 1 | 1487.31 | 1709.57 | -13.0% | 1563.25 | 1710.21 | -8.6% |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=256] | 8 | 1737.44 | 1832.90 | -5.2% | 2242.38 | 1906.22 | +17.6% |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=256] | 16 | 1820.21 | 1798.49 | +1.2% | 2774.25 | 1800.23 | +54.1% |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=256] | 32 | 2707.64 | 2899.15 | -6.6% | 4332.48 | 2901.86 | +49.3% |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=256] | 64 | 4874.27 | 5296.51 | -8.0% | 7771.61 | 5298.50 | +46.7% |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=256] | 128 | 8847.20 | 9982.07 | -11.4% | 13488.91 | 9986.12 | +35.1% |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=512] | 1 | 6.88 | 1705.65 | — | 7.84 | 1705.67 | — |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=512] | 8 | 42.17 | 1774.29 | — | 50.63 | 1776.11 | — |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=512] | 16 | 95.84 | 2456.77 | — | 105.43 | 2458.74 | — |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=512] | 32 | 186.24 | 4488.31 | — | 208.35 | 4489.19 | — |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=512] | 64 | 381.89 | 8394.37 | — | 439.30 | 8399.90 | — |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=512] | 128 | 762.78 | 16087.99 | — | 881.97 | 16103.90 | — |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=128] | 1 | 4.86 | 3407.87 | — | 5.59 | 3408.66 | — |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=128] | 8 | 11.09 | 3514.03 | — | 12.52 | 3518.39 | — |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=128] | 16 | 19.02 | 3748.51 | — | 21.87 | 3750.93 | — |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=128] | 32 | 39.03 | 5718.21 | — | 47.64 | 5720.66 | — |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=128] | 64 | 89.28 | 10354.39 | — | 98.21 | 10361.31 | — |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=128] | 128 | 174.44 | 19456.63 | — | 195.44 | 19483.95 | — |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=256] | 1 | 5.08 | 3426.39 | — | 5.85 | 3428.49 | — |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=256] | 8 | 19.44 | 3474.07 | — | 22.40 | 3475.70 | — |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=256] | 16 | 40.32 | 4152.48 | — | 48.50 | 4154.27 | — |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=256] | 32 | 91.43 | 7209.85 | — | 100.57 | 7210.75 | — |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=256] | 64 | 178.62 | 13355.70 | — | 200.21 | 13367.83 | — |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=256] | 128 | 365.60 | 25351.31 | — | 420.80 | 25371.24 | — |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=512] | 1 | 6.88 | 3401.04 | — | 7.84 | 3401.76 | — |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=512] | 8 | 42.17 | 3551.80 | — | 50.63 | 3553.89 | — |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=512] | 16 | 95.84 | 5588.42 | — | 105.43 | 5598.18 | — |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=512] | 32 | 186.24 | 10280.70 | — | 208.35 | 10286.08 | — |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=512] | 64 | 381.89 | 19286.06 | — | 439.30 | 19300.67 | — |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=512] | 128 | 762.78 | 37093.29 | — | 881.97 | 37106.86 | — |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=128] | 1 | 1794.71 | 1610.79 | +11.4% | 1794.71 | 1611.13 | +11.4% |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=128] | 8 | 1793.12 | 1652.21 | +8.5% | 1931.18 | 1653.85 | +16.8% |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=128] | 16 | 1909.68 | 2002.70 | -4.6% | 2335.36 | 2002.73 | +16.6% |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=128] | 32 | 2375.97 | 2874.69 | -17.3% | 3524.60 | 2876.47 | +22.5% |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=128] | 64 | 3615.17 | 4911.85 | -26.4% | 5873.98 | 4913.32 | +19.6% |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=128] | 128 | 7197.73 | 8898.67 | -19.1% | 10711.24 | 8911.10 | +20.2% |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=256] | 1 | 1785.28 | 1682.26 | +6.1% | 1785.28 | 1684.31 | +6.0% |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=256] | 8 | 1807.19 | 1765.35 | +2.4% | 2241.54 | 1765.84 | +26.9% |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=256] | 16 | 2161.10 | 2630.92 | -17.9% | 3212.53 | 2632.82 | +22.0% |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=256] | 32 | 3598.37 | 4156.22 | -13.4% | 5564.60 | 4157.76 | +33.8% |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=256] | 64 | 6209.01 | 7486.89 | -17.1% | 9614.21 | 7487.87 | +28.4% |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=512] | 1 | 23.12 | 1643.23 | — | 25.74 | 1645.40 | — |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=512] | 8 | 176.43 | 2406.04 | — | 194.08 | 2408.83 | — |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=512] | 16 | 340.79 | 3962.27 | — | 388.11 | 3963.00 | — |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=512] | 32 | 691.97 | 6734.11 | — | 805.29 | 6736.26 | — |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=128] | 1 | 3591.33 | 3266.02 | +10.0% | 3591.33 | 3266.50 | +9.9% |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=128] | 8 | 3578.50 | 3363.24 | +6.4% | 4138.79 | 3374.97 | +22.6% |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=128] | 16 | 3965.50 | 4461.60 | -11.1% | 5435.16 | 4463.83 | +21.8% |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=128] | 32 | 5742.61 | 6690.15 | -14.2% | 8844.81 | 6692.24 | +32.2% |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=128] | 64 | 9327.64 | 11702.05 | -20.3% | 14974.13 | 11705.80 | +27.9% |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=256] | 1 | 3572.89 | 3310.11 | +7.9% | 3572.89 | 3317.12 | +7.7% |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=256] | 8 | 3574.96 | 3727.28 | -4.1% | 4726.68 | 3727.46 | +26.8% |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=256] | 16 | 4384.34 | 5670.92 | -22.7% | 7106.75 | 5675.66 | +25.2% |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=256] | 32 | 8027.27 | 9068.30 | -11.5% | 12759.92 | 9077.01 | +40.6% |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=256] | 64 | 14205.28 | 16507.01 | -13.9% | 22130.97 | 16526.69 | +33.9% |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=512] | 1 | 23.12 | 3304.53 | — | 25.74 | 3310.19 | — |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=512] | 8 | 176.43 | 4954.21 | — | 194.08 | 4960.15 | — |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=512] | 16 | 340.79 | 8182.17 | — | 388.11 | 8188.22 | — |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=512] | 32 | 691.97 | 13902.09 | — | 805.29 | 13915.73 | — |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=128] | 1 | 11.67 | 6620.10 | — | 15.13 | 6621.01 | — |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=128] | 8 | 38.57 | 7578.46 | — | 44.61 | 7583.23 | — |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=128] | 16 | 75.54 | 11160.42 | — | 88.53 | 11170.06 | — |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=128] | 32 | 166.54 | 17684.91 | — | 183.56 | 17686.33 | — |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=128] | 64 | 321.32 | 32063.42 | — | 367.76 | 32067.03 | — |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=256] | 1 | 13.89 | 6678.65 | — | 17.40 | 6693.05 | — |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=256] | 8 | 76.91 | 8523.16 | — | 89.94 | 8537.91 | — |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=256] | 16 | 170.42 | 13548.36 | — | 187.46 | 13550.97 | — |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=256] | 32 | 327.26 | 22344.55 | — | 373.13 | 22358.49 | — |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=512] | 1 | 23.12 | 6759.40 | — | 25.74 | 6783.18 | — |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=512] | 8 | 176.43 | 10914.92 | — | 194.08 | 10927.55 | — |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=512] | 16 | 340.79 | 18434.79 | — | 388.11 | 18441.73 | — |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=512] | 32 | 691.97 | 31680.17 | — | 805.29 | 31681.59 | — |

## 3. 구간별 비율 (predicted / measured)
| model | batch | h2d | compute | d2h | host_gap (실측) | sync_ms (예측) | 비율 | 비고 |
|---|---|---|---|---|---|---|---|---|
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=128] | 1 | 0.208 | — | 0.053 | 0.08 | — | — |  |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=128] | 8 | 0.197 | — | 0.060 | 0.07 | — | — |  |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=128] | 16 | 0.203 | — | 0.062 | 0.08 | — | — |  |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=128] | 32 | 0.230 | — | 0.068 | 0.08 | — | — |  |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=128] | 64 | 0.247 | — | 0.091 | 0.09 | — | — |  |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=128] | 128 | 0.296 | — | 0.141 | 0.13 | — | — |  |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=256] | 1 | 0.222 | — | 0.050 | 0.07 | — | — |  |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=256] | 8 | 0.199 | — | 0.059 | 0.08 | — | — |  |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=256] | 16 | 0.232 | — | 0.064 | 0.08 | — | — |  |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=256] | 32 | 0.263 | — | 0.069 | 0.08 | — | — |  |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=256] | 64 | 0.296 | — | 0.091 | 0.12 | — | — |  |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=256] | 128 | 0.389 | — | 0.130 | 0.18 | — | — |  |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=512] | 1 | 0.207 | — | 0.047 | 0.08 | — | — |  |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=512] | 8 | 0.230 | — | 0.055 | 0.08 | — | — |  |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=512] | 16 | 0.245 | — | 0.063 | 0.08 | — | — |  |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=512] | 32 | 0.297 | — | 0.065 | 0.10 | — | — |  |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=512] | 64 | 0.352 | — | 0.085 | 0.16 | — | — |  |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=512] | 128 | 0.428 | — | 0.128 | 0.26 | — | — |  |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=128] | 1 | 0.219 | — | 0.046 | 0.11 | — | — |  |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=128] | 8 | 0.203 | — | 0.063 | 0.11 | — | — |  |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=128] | 16 | 0.209 | — | 0.074 | 0.11 | — | — |  |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=128] | 32 | 0.238 | — | 0.094 | 0.12 | — | — |  |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=128] | 64 | 0.257 | — | 0.130 | 0.15 | — | — |  |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=128] | 128 | 0.295 | — | 0.231 | 0.24 | — | — |  |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=256] | 1 | 0.197 | — | 0.048 | 0.11 | — | — |  |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=256] | 8 | 0.193 | — | 0.064 | 0.11 | — | — |  |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=256] | 16 | 0.222 | — | 0.071 | 0.11 | — | — |  |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=256] | 32 | 0.254 | — | 0.087 | 0.13 | — | — |  |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=256] | 64 | 0.272 | — | 0.135 | 0.19 | — | — |  |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=256] | 128 | 0.367 | — | 0.195 | 0.32 | — | — |  |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=512] | 1 | 0.200 | — | 0.050 | 0.11 | — | — |  |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=512] | 8 | 0.233 | — | 0.063 | 0.12 | — | — |  |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=512] | 16 | 0.243 | — | 0.069 | 0.12 | — | — |  |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=512] | 32 | 0.298 | — | 0.087 | 0.17 | — | — |  |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=512] | 64 | 0.391 | — | 0.134 | 0.27 | — | — |  |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=512] | 128 | 0.462 | — | 0.200 | 0.48 | — | — |  |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=128] | 1 | 0.215 | — | 0.055 | 0.19 | — | — |  |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=128] | 8 | 0.198 | — | 0.079 | 0.18 | — | — |  |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=128] | 16 | 0.183 | — | 0.097 | 0.19 | — | — |  |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=128] | 32 | 0.248 | — | 0.140 | 0.22 | — | — |  |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=128] | 64 | 0.248 | — | 0.227 | 0.34 | — | — |  |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=128] | 128 | 0.283 | — | 0.373 | 0.58 | — | — |  |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=256] | 1 | 0.202 | — | 0.054 | 0.18 | — | — |  |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=256] | 8 | 0.192 | — | 0.071 | 0.19 | — | — |  |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=256] | 16 | 0.217 | — | 0.088 | 0.19 | — | — |  |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=256] | 32 | 0.238 | — | 0.136 | 0.25 | — | — |  |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=256] | 64 | 0.282 | — | 0.220 | 0.41 | — | — |  |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=256] | 128 | 0.377 | — | 0.274 | 0.72 | — | — |  |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=512] | 1 | 0.211 | — | 0.054 | 0.19 | — | — |  |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=512] | 8 | 0.228 | — | 0.079 | 0.19 | — | — |  |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=512] | 16 | 0.260 | — | 0.082 | 0.21 | — | — |  |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=512] | 32 | 0.287 | — | 0.128 | 0.32 | — | — |  |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=512] | 64 | 0.363 | — | 0.210 | 0.56 | — | — |  |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=512] | 128 | 0.449 | — | 0.367 | 1.02 | — | — |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=128] | 1 | 0.216 | — | 0.053 | 0.07 | — | — |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=128] | 8 | 0.199 | — | 0.059 | 0.07 | — | — |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=128] | 16 | 0.194 | — | 0.068 | 0.07 | — | — |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=128] | 32 | 0.222 | — | 0.074 | 0.07 | — | — |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=128] | 64 | 0.263 | — | 0.094 | 0.08 | — | — |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=128] | 128 | 0.295 | — | 0.135 | 0.12 | — | — |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=256] | 1 | 0.197 | — | 0.048 | 0.07 | — | — |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=256] | 8 | 0.182 | — | 0.051 | 0.07 | — | — |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=256] | 16 | 0.224 | — | 0.065 | 0.07 | — | — |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=256] | 32 | 0.239 | — | 0.063 | 0.08 | — | — |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=256] | 64 | 0.291 | — | 0.084 | 0.11 | — | — |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=256] | 128 | 0.327 | — | 0.124 | 0.17 | — | — |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=512] | 1 | 0.205 | — | 0.052 | 0.07 | — | — |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=512] | 8 | 0.213 | — | 0.054 | 0.07 | — | — |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=512] | 16 | 0.244 | — | 0.057 | 0.07 | — | — |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=512] | 32 | 0.293 | — | 0.066 | 0.10 | — | — |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=512] | 64 | 0.378 | — | 0.088 | 0.15 | — | — |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=512] | 128 | 0.388 | — | 0.129 | 0.25 | — | — |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=128] | 1 | 0.219 | — | 0.052 | 0.10 | — | — |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=128] | 8 | 0.199 | — | 0.066 | 0.10 | — | — |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=128] | 16 | 0.202 | — | 0.079 | 0.09 | — | — |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=128] | 32 | 0.228 | — | 0.091 | 0.10 | — | — |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=128] | 64 | 0.242 | — | 0.115 | 0.14 | — | — |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=128] | 128 | 0.283 | — | 0.186 | 0.23 | — | — |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=256] | 1 | 0.204 | — | 0.053 | 0.10 | — | — |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=256] | 8 | 0.201 | — | 0.063 | 0.10 | — | — |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=256] | 16 | 0.242 | — | 0.081 | 0.09 | — | — |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=256] | 32 | 0.269 | — | 0.089 | 0.12 | — | — |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=256] | 64 | 0.307 | — | 0.137 | 0.18 | — | — |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=256] | 128 | 0.371 | — | 0.220 | 0.31 | — | — |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=512] | 1 | 0.210 | — | 0.053 | 0.10 | — | — |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=512] | 8 | 0.231 | — | 0.047 | 0.10 | — | — |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=512] | 16 | 0.261 | — | 0.072 | 0.11 | — | — |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=512] | 32 | 0.302 | — | 0.090 | 0.16 | — | — |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=512] | 64 | 0.363 | — | 0.130 | 0.26 | — | — |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=512] | 128 | 0.357 | — | 0.213 | 0.47 | — | — |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=128] | 1 | 0.202 | — | 0.056 | 0.16 | — | — |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=128] | 8 | 0.208 | — | 0.075 | 0.15 | — | — |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=128] | 16 | 0.196 | — | 0.089 | 0.16 | — | — |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=128] | 32 | 0.245 | — | 0.111 | 0.20 | — | — |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=128] | 64 | 0.249 | — | 0.219 | 0.31 | — | — |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=128] | 128 | 0.280 | — | 0.377 | 0.56 | — | — |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=256] | 1 | 0.202 | — | 0.055 | 0.16 | — | — |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=256] | 8 | 0.193 | — | 0.074 | 0.16 | — | — |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=256] | 16 | 0.228 | — | 0.094 | 0.16 | — | — |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=256] | 32 | 0.238 | — | 0.081 | 0.23 | — | — |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=256] | 64 | 0.308 | — | 0.224 | 0.38 | — | — |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=256] | 128 | 0.378 | — | 0.372 | 0.71 | — | — |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=512] | 1 | 0.205 | — | 0.052 | 0.16 | — | — |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=512] | 8 | 0.232 | — | 0.077 | 0.16 | — | — |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=512] | 16 | 0.263 | — | 0.092 | 0.19 | — | — |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=512] | 32 | 0.312 | — | 0.133 | 0.31 | — | — |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=512] | 64 | 0.369 | — | 0.216 | 0.53 | — | — |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=512] | 128 | 0.450 | — | 0.385 | 0.99 | — | — |  |
| facebook/opt-125m [max_new_tokens=128, seq_len=128] | 1 | 0.203 | — | 0.055 | 0.05 | — | — |  |
| facebook/opt-125m [max_new_tokens=128, seq_len=128] | 8 | 0.207 | — | 0.059 | 0.05 | — | — |  |
| facebook/opt-125m [max_new_tokens=128, seq_len=128] | 16 | 0.191 | — | 0.066 | 0.05 | — | — |  |
| facebook/opt-125m [max_new_tokens=128, seq_len=128] | 32 | 0.214 | — | 0.082 | 0.05 | — | — |  |
| facebook/opt-125m [max_new_tokens=128, seq_len=128] | 64 | 0.229 | — | 0.108 | 0.05 | — | — |  |
| facebook/opt-125m [max_new_tokens=128, seq_len=128] | 128 | 0.281 | — | 0.171 | 0.06 | — | — |  |
| facebook/opt-125m [max_new_tokens=128, seq_len=256] | 1 | 0.204 | — | 0.054 | 0.05 | — | — |  |
| facebook/opt-125m [max_new_tokens=128, seq_len=256] | 8 | 0.186 | — | 0.061 | 0.05 | — | — |  |
| facebook/opt-125m [max_new_tokens=128, seq_len=256] | 16 | 0.223 | — | 0.070 | 0.05 | — | — |  |
| facebook/opt-125m [max_new_tokens=128, seq_len=256] | 32 | 0.232 | — | 0.083 | 0.05 | — | — |  |
| facebook/opt-125m [max_new_tokens=128, seq_len=256] | 64 | 0.250 | — | 0.088 | 0.06 | — | — |  |
| facebook/opt-125m [max_new_tokens=128, seq_len=256] | 128 | 0.346 | — | 0.160 | 0.06 | — | — |  |
| facebook/opt-125m [max_new_tokens=128, seq_len=512] | 1 | 0.197 | — | 0.054 | 0.05 | — | — |  |
| facebook/opt-125m [max_new_tokens=128, seq_len=512] | 8 | 0.217 | — | 0.063 | 0.06 | — | — |  |
| facebook/opt-125m [max_new_tokens=128, seq_len=512] | 16 | 0.244 | — | 0.067 | 0.05 | — | — |  |
| facebook/opt-125m [max_new_tokens=128, seq_len=512] | 32 | 0.280 | — | 0.079 | 0.06 | — | — |  |
| facebook/opt-125m [max_new_tokens=128, seq_len=512] | 64 | 0.353 | — | 0.100 | 0.06 | — | — |  |
| facebook/opt-125m [max_new_tokens=128, seq_len=512] | 128 | 0.395 | — | 0.168 | 0.08 | — | — |  |
| facebook/opt-125m [max_new_tokens=256, seq_len=128] | 1 | 0.206 | — | 0.053 | 0.06 | — | — |  |
| facebook/opt-125m [max_new_tokens=256, seq_len=128] | 8 | 0.198 | — | 0.066 | 0.06 | — | — |  |
| facebook/opt-125m [max_new_tokens=256, seq_len=128] | 16 | 0.192 | — | 0.084 | 0.06 | — | — |  |
| facebook/opt-125m [max_new_tokens=256, seq_len=128] | 32 | 0.216 | — | 0.110 | 0.06 | — | — |  |
| facebook/opt-125m [max_new_tokens=256, seq_len=128] | 64 | 0.239 | — | 0.159 | 0.07 | — | — |  |
| facebook/opt-125m [max_new_tokens=256, seq_len=128] | 128 | 0.275 | — | 0.274 | 0.08 | — | — |  |
| facebook/opt-125m [max_new_tokens=256, seq_len=256] | 1 | 0.202 | — | 0.051 | 0.06 | — | — |  |
| facebook/opt-125m [max_new_tokens=256, seq_len=256] | 8 | 0.190 | — | 0.068 | 0.06 | — | — |  |
| facebook/opt-125m [max_new_tokens=256, seq_len=256] | 16 | 0.216 | — | 0.084 | 0.06 | — | — |  |
| facebook/opt-125m [max_new_tokens=256, seq_len=256] | 32 | 0.246 | — | 0.106 | 0.06 | — | — |  |
| facebook/opt-125m [max_new_tokens=256, seq_len=256] | 64 | 0.277 | — | 0.168 | 0.07 | — | — |  |
| facebook/opt-125m [max_new_tokens=256, seq_len=256] | 128 | 0.341 | — | 0.238 | 0.10 | — | — |  |
| facebook/opt-125m [max_new_tokens=256, seq_len=512] | 1 | 0.200 | — | 0.054 | 0.06 | — | — |  |
| facebook/opt-125m [max_new_tokens=256, seq_len=512] | 8 | 0.215 | — | 0.068 | 0.06 | — | — |  |
| facebook/opt-125m [max_new_tokens=256, seq_len=512] | 16 | 0.240 | — | 0.080 | 0.07 | — | — |  |
| facebook/opt-125m [max_new_tokens=256, seq_len=512] | 32 | 0.276 | — | 0.110 | 0.08 | — | — |  |
| facebook/opt-125m [max_new_tokens=256, seq_len=512] | 64 | 0.352 | — | 0.155 | 0.09 | — | — |  |
| facebook/opt-125m [max_new_tokens=256, seq_len=512] | 128 | 0.362 | — | 0.266 | 0.13 | — | — |  |
| facebook/opt-125m [max_new_tokens=512, seq_len=128] | 1 | 0.197 | — | 0.056 | 0.08 | — | — |  |
| facebook/opt-125m [max_new_tokens=512, seq_len=128] | 8 | 0.208 | — | 0.082 | 0.08 | — | — |  |
| facebook/opt-125m [max_new_tokens=512, seq_len=128] | 16 | 0.186 | — | 0.105 | 0.08 | — | — |  |
| facebook/opt-125m [max_new_tokens=512, seq_len=128] | 32 | 0.182 | — | 0.163 | 0.09 | — | — |  |
| facebook/opt-125m [max_new_tokens=512, seq_len=128] | 64 | 0.233 | — | 0.277 | 0.11 | — | — |  |
| facebook/opt-125m [max_new_tokens=512, seq_len=128] | 128 | 0.262 | — | 0.473 | 0.15 | — | — |  |
| facebook/opt-125m [max_new_tokens=512, seq_len=256] | 1 | 0.212 | — | 0.051 | 0.08 | — | — |  |
| facebook/opt-125m [max_new_tokens=512, seq_len=256] | 8 | 0.190 | — | 0.079 | 0.08 | — | — |  |
| facebook/opt-125m [max_new_tokens=512, seq_len=256] | 16 | 0.222 | — | 0.104 | 0.08 | — | — |  |
| facebook/opt-125m [max_new_tokens=512, seq_len=256] | 32 | 0.228 | — | 0.133 | 0.10 | — | — |  |
| facebook/opt-125m [max_new_tokens=512, seq_len=256] | 64 | 0.263 | — | 0.253 | 0.13 | — | — |  |
| facebook/opt-125m [max_new_tokens=512, seq_len=256] | 128 | 0.313 | — | 0.447 | 0.19 | — | — |  |
| facebook/opt-125m [max_new_tokens=512, seq_len=512] | 1 | 0.197 | — | 0.050 | 0.08 | — | — |  |
| facebook/opt-125m [max_new_tokens=512, seq_len=512] | 8 | 0.217 | — | 0.081 | 0.09 | — | — |  |
| facebook/opt-125m [max_new_tokens=512, seq_len=512] | 16 | 0.240 | — | 0.103 | 0.09 | — | — |  |
| facebook/opt-125m [max_new_tokens=512, seq_len=512] | 32 | 0.287 | — | 0.151 | 0.11 | — | — |  |
| facebook/opt-125m [max_new_tokens=512, seq_len=512] | 64 | 0.360 | — | 0.268 | 0.16 | — | — |  |
| facebook/opt-125m [max_new_tokens=512, seq_len=512] | 128 | 0.351 | — | 0.467 | 0.26 | — | — |  |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=128] | 1 | 0.202 | — | 0.051 | 0.09 | — | — |  |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=128] | 8 | 0.189 | — | 0.053 | 0.10 | — | — |  |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=128] | 16 | 0.189 | — | 0.061 | 0.09 | — | — |  |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=128] | 32 | 0.218 | — | 0.064 | 0.10 | — | — |  |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=128] | 64 | 0.255 | — | 0.083 | 0.15 | — | — |  |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=128] | 128 | 0.275 | — | 0.120 | 0.25 | — | — |  |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=256] | 1 | 0.205 | — | 0.051 | 0.14 | — | — |  |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=256] | 8 | 0.196 | — | 0.059 | 0.14 | — | — |  |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=256] | 16 | 0.195 | — | 0.068 | 0.14 | — | — |  |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=256] | 32 | 0.191 | — | 0.085 | 0.19 | — | — |  |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=256] | 64 | 0.206 | — | 0.126 | 0.31 | — | — |  |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=512] | 1 | 0.199 | — | 0.050 | 0.22 | — | — |  |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=512] | 8 | 0.191 | — | 0.074 | 0.23 | — | — |  |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=512] | 16 | 0.173 | — | 0.084 | 0.27 | — | — |  |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=512] | 32 | 0.189 | — | 0.127 | 0.42 | — | — |  |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=128] | 1 | 0.193 | — | 0.050 | 0.09 | — | — |  |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=128] | 8 | 0.187 | — | 0.054 | 0.09 | — | — |  |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=128] | 16 | 0.226 | — | 0.055 | 0.09 | — | — |  |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=128] | 32 | 0.239 | — | 0.063 | 0.14 | — | — |  |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=128] | 64 | 0.280 | — | 0.069 | 0.23 | — | — |  |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=256] | 1 | 0.200 | — | 0.049 | 0.14 | — | — |  |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=256] | 8 | 0.189 | — | 0.063 | 0.14 | — | — |  |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=256] | 16 | 0.222 | — | 0.063 | 0.16 | — | — |  |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=256] | 32 | 0.229 | — | 0.083 | 0.25 | — | — |  |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=256] | 64 | 0.280 | — | 0.121 | 0.45 | — | — |  |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=512] | 1 | 0.200 | — | 0.052 | 0.23 | — | — |  |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=512] | 8 | 0.193 | — | 0.062 | 0.24 | — | — |  |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=512] | 16 | 0.190 | — | 0.084 | 0.33 | — | — |  |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=512] | 32 | 0.195 | — | 0.124 | 0.57 | — | — |  |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=128] | 1 | 0.208 | — | 0.048 | 0.09 | — | — |  |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=128] | 8 | 0.193 | — | 0.051 | 0.10 | — | — |  |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=128] | 16 | 0.241 | — | 0.054 | 0.13 | — | — |  |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=128] | 32 | 0.278 | — | 0.059 | 0.20 | — | — |  |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=128] | 64 | 0.363 | — | 0.081 | 0.35 | — | — |  |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=256] | 1 | 0.204 | — | 0.048 | 0.14 | — | — |  |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=256] | 8 | 0.202 | — | 0.054 | 0.14 | — | — |  |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=256] | 16 | 0.244 | — | 0.064 | 0.22 | — | — |  |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=256] | 32 | 0.281 | — | 0.085 | 0.38 | — | — |  |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=512] | 1 | 0.207 | — | 0.055 | 0.22 | — | — |  |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=512] | 8 | 0.216 | — | 0.065 | 0.26 | — | — |  |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=512] | 16 | 0.246 | — | 0.082 | 0.45 | — | — |  |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=512] | 32 | 0.291 | — | 0.112 | 0.78 | — | — |  |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=128] | 1 | 0.212 | — | 0.052 | 0.06 | — | — |  |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=128] | 8 | 0.205 | — | 0.057 | 0.06 | — | — |  |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=128] | 16 | 0.198 | — | 0.068 | 0.06 | — | — |  |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=128] | 32 | 0.241 | — | 0.079 | 0.06 | — | — |  |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=128] | 64 | 0.251 | — | 0.103 | 0.06 | — | — |  |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=128] | 128 | 0.294 | — | 0.164 | 0.06 | — | — |  |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=256] | 1 | 0.226 | — | 0.053 | 0.08 | — | — |  |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=256] | 8 | 0.193 | — | 0.068 | 0.07 | — | — |  |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=256] | 16 | 0.215 | — | 0.080 | 0.07 | — | — |  |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=256] | 32 | 0.245 | — | 0.102 | 0.07 | — | — |  |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=256] | 64 | 0.266 | — | 0.155 | 0.08 | — | — |  |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=256] | 128 | 0.302 | — | 0.208 | 0.08 | — | — |  |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=512] | 1 | 0.201 | — | 0.052 | 0.11 | — | — |  |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=512] | 8 | 0.193 | — | 0.075 | 0.11 | — | — |  |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=512] | 16 | 0.191 | — | 0.099 | 0.11 | — | — |  |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=512] | 32 | 0.216 | — | 0.155 | 0.12 | — | — |  |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=512] | 64 | 0.235 | — | 0.262 | 0.12 | — | — |  |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=512] | 128 | 0.247 | — | 0.388 | 0.16 | — | — |  |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=128] | 1 | 0.209 | — | 0.052 | 0.06 | — | — |  |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=128] | 8 | 0.197 | — | 0.059 | 0.06 | — | — |  |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=128] | 16 | 0.240 | — | 0.065 | 0.06 | — | — |  |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=128] | 32 | 0.264 | — | 0.080 | 0.06 | — | — |  |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=128] | 64 | 0.292 | — | 0.107 | 0.06 | — | — |  |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=128] | 128 | 0.382 | — | 0.144 | 0.06 | — | — |  |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=256] | 1 | 0.213 | — | 0.052 | 0.09 | — | — |  |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=256] | 8 | 0.194 | — | 0.063 | 0.08 | — | — |  |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=256] | 16 | 0.229 | — | 0.076 | 0.08 | — | — |  |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=256] | 32 | 0.246 | — | 0.105 | 0.09 | — | — |  |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=256] | 64 | 0.289 | — | 0.161 | 0.08 | — | — |  |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=256] | 128 | 0.359 | — | 0.232 | 0.10 | — | — |  |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=512] | 1 | 0.188 | — | 0.052 | 0.13 | — | — |  |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=512] | 8 | 0.174 | — | 0.069 | 0.12 | — | — |  |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=512] | 16 | 0.205 | — | 0.100 | 0.12 | — | — |  |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=512] | 32 | 0.234 | — | 0.150 | 0.12 | — | — |  |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=512] | 64 | 0.263 | — | 0.247 | 0.13 | — | — |  |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=512] | 128 | 0.302 | — | 0.380 | 0.21 | — | — |  |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=128] | 1 | 0.205 | — | 0.055 | 0.07 | — | — |  |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=128] | 8 | 0.212 | — | 0.056 | 0.07 | — | — |  |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=128] | 16 | 0.243 | — | 0.064 | 0.07 | — | — |  |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=128] | 32 | 0.285 | — | 0.075 | 0.07 | — | — |  |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=128] | 64 | 0.364 | — | 0.100 | 0.07 | — | — |  |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=128] | 128 | 0.367 | — | 0.138 | 0.10 | — | — |  |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=256] | 1 | 0.199 | — | 0.053 | 0.09 | — | — |  |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=256] | 8 | 0.228 | — | 0.063 | 0.09 | — | — |  |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=256] | 16 | 0.254 | — | 0.079 | 0.08 | — | — |  |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=256] | 32 | 0.284 | — | 0.102 | 0.09 | — | — |  |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=256] | 64 | 0.371 | — | 0.149 | 0.09 | — | — |  |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=256] | 128 | 0.361 | — | 0.223 | 0.15 | — | — |  |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=512] | 1 | 0.199 | — | 0.055 | 0.13 | — | — |  |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=512] | 8 | 0.211 | — | 0.075 | 0.13 | — | — |  |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=512] | 16 | 0.229 | — | 0.109 | 0.13 | — | — |  |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=512] | 32 | 0.274 | — | 0.153 | 0.13 | — | — |  |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=512] | 64 | 0.365 | — | 0.226 | 0.16 | — | — |  |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=512] | 128 | 0.383 | — | 0.392 | 0.30 | — | — |  |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=128] | 1 | 0.223 | — | 0.052 | 0.05 | — | — |  |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=128] | 8 | 0.196 | — | 0.058 | 0.05 | — | — |  |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=128] | 16 | 0.209 | — | 0.067 | 0.05 | — | — |  |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=128] | 32 | 0.226 | — | 0.071 | 0.05 | — | — |  |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=128] | 64 | 0.255 | — | 0.104 | 0.05 | — | — |  |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=128] | 128 | 0.302 | — | 0.160 | 0.05 | — | — |  |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=256] | 1 | 0.213 | — | 0.054 | 0.06 | — | — |  |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=256] | 8 | 0.207 | — | 0.067 | 0.06 | — | — |  |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=256] | 16 | 0.191 | — | 0.079 | 0.06 | — | — |  |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=256] | 32 | 0.221 | — | 0.109 | 0.06 | — | — |  |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=256] | 64 | 0.239 | — | 0.163 | 0.06 | — | — |  |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=256] | 128 | 0.287 | — | 0.259 | 0.06 | — | — |  |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=512] | 1 | 0.196 | — | 0.055 | 0.08 | — | — |  |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=512] | 8 | 0.197 | — | 0.075 | 0.08 | — | — |  |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=512] | 16 | 0.193 | — | 0.082 | 0.08 | — | — |  |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=512] | 32 | 0.213 | — | 0.159 | 0.08 | — | — |  |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=512] | 64 | 0.242 | — | 0.241 | 0.08 | — | — |  |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=512] | 128 | 0.268 | — | 0.437 | 0.08 | — | — |  |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=128] | 1 | 0.207 | — | 0.053 | 0.05 | — | — |  |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=128] | 8 | 0.213 | — | 0.058 | 0.05 | — | — |  |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=128] | 16 | 0.221 | — | 0.067 | 0.05 | — | — |  |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=128] | 32 | 0.255 | — | 0.081 | 0.05 | — | — |  |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=128] | 64 | 0.294 | — | 0.102 | 0.05 | — | — |  |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=128] | 128 | 0.372 | — | 0.167 | 0.05 | — | — |  |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=256] | 1 | 0.208 | — | 0.051 | 0.06 | — | — |  |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=256] | 8 | 0.188 | — | 0.056 | 0.06 | — | — |  |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=256] | 16 | 0.234 | — | 0.040 | 0.06 | — | — |  |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=256] | 32 | 0.244 | — | 0.105 | 0.06 | — | — |  |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=256] | 64 | 0.303 | — | 0.162 | 0.06 | — | — |  |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=256] | 128 | 0.362 | — | 0.240 | 0.06 | — | — |  |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=512] | 1 | 0.215 | — | 0.058 | 0.08 | — | — |  |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=512] | 8 | 0.196 | — | 0.066 | 0.08 | — | — |  |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=512] | 16 | 0.231 | — | 0.109 | 0.08 | — | — |  |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=512] | 32 | 0.209 | — | 0.162 | 0.08 | — | — |  |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=512] | 64 | 0.273 | — | 0.267 | 0.08 | — | — |  |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=512] | 128 | 0.364 | — | 0.407 | 0.09 | — | — |  |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=128] | 1 | 0.215 | — | 0.052 | 0.05 | — | — |  |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=128] | 8 | 0.223 | — | 0.058 | 0.05 | — | — |  |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=128] | 16 | 0.262 | — | 0.066 | 0.05 | — | — |  |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=128] | 32 | 0.291 | — | 0.080 | 0.05 | — | — |  |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=128] | 64 | 0.332 | — | 0.105 | 0.06 | — | — |  |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=128] | 128 | 0.393 | — | 0.140 | 0.06 | — | — |  |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=256] | 1 | 0.217 | — | 0.054 | 0.06 | — | — |  |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=256] | 8 | 0.228 | — | 0.065 | 0.06 | — | — |  |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=256] | 16 | 0.249 | — | 0.079 | 0.06 | — | — |  |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=256] | 32 | 0.283 | — | 0.109 | 0.07 | — | — |  |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=256] | 64 | 0.366 | — | 0.162 | 0.06 | — | — |  |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=256] | 128 | 0.345 | — | 0.228 | 0.07 | — | — |  |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=512] | 1 | 0.211 | — | 0.059 | 0.08 | — | — |  |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=512] | 8 | 0.226 | — | 0.080 | 0.09 | — | — |  |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=512] | 16 | 0.235 | — | 0.098 | 0.08 | — | — |  |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=512] | 32 | 0.297 | — | 0.167 | 0.08 | — | — |  |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=512] | 64 | 0.376 | — | 0.265 | 0.09 | — | — |  |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=512] | 128 | 0.366 | — | 0.337 | 0.12 | — | — |  |
| google/mobilenet_v2_1.0_224 [resolution=128] | 1 | — | — | — | 0.02 | — | — |  |
| google/mobilenet_v2_1.0_224 [resolution=128] | 8 | — | — | — | 0.02 | — | — |  |
| google/mobilenet_v2_1.0_224 [resolution=128] | 16 | — | — | — | 0.02 | — | — |  |
| google/mobilenet_v2_1.0_224 [resolution=128] | 32 | — | — | — | 0.02 | — | — |  |
| google/mobilenet_v2_1.0_224 [resolution=128] | 64 | — | — | — | 0.02 | — | — |  |
| google/mobilenet_v2_1.0_224 [resolution=128] | 128 | — | — | — | 0.02 | — | — |  |
| google/mobilenet_v2_1.0_224 [resolution=224] | 1 | — | — | — | 0.02 | — | — |  |
| google/mobilenet_v2_1.0_224 [resolution=224] | 8 | — | — | — | 0.02 | — | — |  |
| google/mobilenet_v2_1.0_224 [resolution=224] | 16 | — | — | — | 0.02 | — | — |  |
| google/mobilenet_v2_1.0_224 [resolution=224] | 32 | — | — | — | 0.01 | — | — |  |
| google/mobilenet_v2_1.0_224 [resolution=224] | 64 | — | — | — | 0.02 | — | — |  |
| google/mobilenet_v2_1.0_224 [resolution=224] | 128 | — | — | — | 0.02 | — | — |  |
| google/mobilenet_v2_1.0_224 [resolution=256] | 1 | — | — | — | 0.02 | — | — |  |
| google/mobilenet_v2_1.0_224 [resolution=256] | 8 | — | — | — | 0.02 | — | — |  |
| google/mobilenet_v2_1.0_224 [resolution=256] | 16 | — | — | — | 0.02 | — | — |  |
| google/mobilenet_v2_1.0_224 [resolution=256] | 32 | — | — | — | 0.02 | — | — |  |
| google/mobilenet_v2_1.0_224 [resolution=256] | 64 | — | — | — | 0.02 | — | — |  |
| google/mobilenet_v2_1.0_224 [resolution=256] | 128 | — | — | — | 0.02 | — | — |  |
| google/mobilenet_v2_1.0_224 [resolution=512] | 1 | — | — | — | 0.02 | — | — |  |
| google/mobilenet_v2_1.0_224 [resolution=512] | 8 | — | — | — | 0.02 | — | — |  |
| google/mobilenet_v2_1.0_224 [resolution=512] | 16 | — | — | — | 0.02 | — | — |  |
| google/mobilenet_v2_1.0_224 [resolution=512] | 32 | — | — | — | 0.02 | — | — |  |
| google/mobilenet_v2_1.0_224 [resolution=512] | 64 | — | — | — | 0.02 | — | — |  |
| google/mobilenet_v2_1.0_224 [resolution=512] | 128 | — | — | — | 0.02 | — | — |  |
| google/vit-large-patch16-224 | 1 | 0.840 | 0.970 | 0.022 | 0.02 | 0.00 | 0.127 | host_schedule_scale=1.000(vision_conv2d) |
| google/vit-large-patch16-224 | 8 | 0.437 | 1.000 | 0.544 | 0.02 | 0.00 | 0.158 | host_schedule_scale=1.000(vision_conv2d) |
| google/vit-large-patch16-224 | 16 | 0.414 | 1.067 | 0.251 | 0.02 | 0.00 | 0.163 | host_schedule_scale=1.000(vision_conv2d) |
| google/vit-large-patch16-224 | 32 | 0.489 | 1.078 | 0.719 | 0.02 | 0.00 | 0.152 | host_schedule_scale=1.000(vision_conv2d) |
| google/vit-large-patch16-224 | 64 | 0.694 | 1.040 | 0.618 | 0.02 | 0.00 | 0.140 | host_schedule_scale=1.000(vision_conv2d) |
| google/vit-large-patch16-224 | 128 | 0.839 | 1.056 | 0.636 | 0.02 | 0.00 | 0.130 | host_schedule_scale=1.000(vision_conv2d) |
| microsoft/resnet-18 [resolution=128] | 1 | 0.886 | 0.619 | 0.034 | 0.02 | 0.00 | 0.141 | host_schedule_scale=1.000(vision_conv2d) |
| microsoft/resnet-18 [resolution=128] | 8 | 0.604 | 0.607 | 0.035 | 0.02 | 0.00 | 0.145 | host_schedule_scale=1.000(vision_conv2d) |
| microsoft/resnet-18 [resolution=128] | 16 | 0.503 | 0.696 | 0.049 | 0.02 | 0.00 | 0.158 | host_schedule_scale=1.000(vision_conv2d) |
| microsoft/resnet-18 [resolution=128] | 32 | 0.442 | 0.967 | 0.065 | 0.02 | 0.00 | 0.153 | host_schedule_scale=1.000(vision_conv2d) |
| microsoft/resnet-18 [resolution=128] | 64 | 0.433 | 0.907 | 0.462 | 0.02 | 0.00 | 0.186 | host_schedule_scale=1.000(vision_conv2d) |
| microsoft/resnet-18 [resolution=128] | 128 | 0.647 | 0.805 | 0.735 | 0.02 | 0.00 | 0.164 | host_schedule_scale=1.000(vision_conv2d) |
| microsoft/resnet-18 [resolution=224] | 1 | 0.778 | 0.620 | 0.028 | 0.02 | 0.00 | 0.140 | host_schedule_scale=1.000(vision_conv2d) |
| microsoft/resnet-18 [resolution=224] | 8 | 0.462 | 0.802 | 0.034 | 0.02 | 0.00 | 0.145 | host_schedule_scale=1.000(vision_conv2d) |
| microsoft/resnet-18 [resolution=224] | 16 | 0.432 | 0.934 | 0.461 | 0.01 | 0.00 | 0.209 | host_schedule_scale=1.000(vision_conv2d) |
| microsoft/resnet-18 [resolution=224] | 32 | 0.509 | 0.840 | 0.367 | 0.02 | 0.00 | 0.173 | host_schedule_scale=1.000(vision_conv2d) |
| microsoft/resnet-18 [resolution=224] | 64 | 0.679 | 0.804 | 0.645 | 0.02 | 0.00 | 0.167 | host_schedule_scale=1.000(vision_conv2d) |
| microsoft/resnet-18 [resolution=224] | 128 | 0.818 | 0.756 | 0.655 | 0.02 | 0.00 | 0.166 | host_schedule_scale=1.000(vision_conv2d) |
| microsoft/resnet-18 [resolution=256] | 1 | 0.750 | 0.624 | 0.028 | 0.02 | 0.00 | 0.143 | host_schedule_scale=1.000(vision_conv2d) |
| microsoft/resnet-18 [resolution=256] | 8 | 0.461 | 0.943 | 0.040 | 0.02 | 0.00 | 0.154 | host_schedule_scale=1.000(vision_conv2d) |
| microsoft/resnet-18 [resolution=256] | 16 | 0.449 | 0.916 | 0.465 | 0.02 | 0.00 | 0.185 | host_schedule_scale=1.000(vision_conv2d) |
| microsoft/resnet-18 [resolution=256] | 32 | 0.586 | 0.814 | 0.274 | 0.02 | 0.00 | 0.173 | host_schedule_scale=1.000(vision_conv2d) |
| microsoft/resnet-18 [resolution=256] | 64 | 0.734 | 0.810 | 0.323 | 0.02 | 0.00 | 0.171 | host_schedule_scale=1.000(vision_conv2d) |
| microsoft/resnet-18 [resolution=256] | 128 | 0.853 | 0.773 | 0.742 | 0.02 | 0.00 | 0.177 | host_schedule_scale=1.000(vision_conv2d) |
| microsoft/resnet-18 [resolution=512] | 1 | 0.516 | 0.682 | 0.029 | 0.02 | 0.00 | 0.144 | host_schedule_scale=1.000(vision_conv2d) |
| microsoft/resnet-18 [resolution=512] | 8 | 0.602 | 0.807 | 0.212 | 0.02 | 0.00 | 0.177 | host_schedule_scale=1.000(vision_conv2d) |
| microsoft/resnet-18 [resolution=512] | 16 | 0.732 | 0.807 | 0.465 | 0.02 | 0.00 | 0.166 | host_schedule_scale=1.000(vision_conv2d) |
| microsoft/resnet-18 [resolution=512] | 32 | 0.848 | 0.754 | 0.306 | 0.02 | 0.00 | 0.162 | host_schedule_scale=1.000(vision_conv2d) |
| microsoft/resnet-18 [resolution=512] | 64 | 0.935 | 0.751 | 0.388 | 0.02 | 0.00 | 0.164 | host_schedule_scale=1.000(vision_conv2d) |
| microsoft/resnet-18 [resolution=512] | 128 | 0.966 | 0.766 | 0.382 | 0.02 | 0.00 | 0.148 | host_schedule_scale=1.000(vision_conv2d) |
| microsoft/resnet-50 [resolution=128] | 1 | 0.717 | 0.563 | 0.023 | 0.02 | 0.00 | 0.130 | host_schedule_scale=1.000(vision_conv2d) |
| microsoft/resnet-50 [resolution=128] | 8 | 0.615 | 0.562 | 0.028 | 0.02 | 0.00 | 0.124 | host_schedule_scale=1.000(vision_conv2d) |
| microsoft/resnet-50 [resolution=128] | 16 | 0.490 | 0.629 | 0.033 | 0.02 | 0.00 | 0.126 | host_schedule_scale=1.000(vision_conv2d) |
| microsoft/resnet-50 [resolution=128] | 32 | 0.462 | 0.822 | 0.446 | 0.02 | 0.00 | 0.193 | host_schedule_scale=1.000(vision_conv2d) |
| microsoft/resnet-50 [resolution=128] | 64 | 0.430 | 0.782 | 0.645 | 0.02 | 0.00 | 0.171 | host_schedule_scale=1.000(vision_conv2d) |
| microsoft/resnet-50 [resolution=128] | 128 | 0.565 | 0.701 | 0.877 | 0.02 | 0.00 | 0.155 | host_schedule_scale=1.000(vision_conv2d) |
| microsoft/resnet-50 [resolution=224] | 1 | 0.778 | 0.589 | 0.024 | 0.02 | 0.00 | 0.132 | host_schedule_scale=1.000(vision_conv2d) |
| microsoft/resnet-50 [resolution=224] | 8 | 0.456 | 0.782 | 0.029 | 0.02 | 0.00 | 0.138 | host_schedule_scale=1.000(vision_conv2d) |
| microsoft/resnet-50 [resolution=224] | 16 | 0.423 | 0.805 | 0.461 | 0.02 | 0.00 | 0.174 | host_schedule_scale=1.000(vision_conv2d) |
| microsoft/resnet-50 [resolution=224] | 32 | 0.514 | 0.725 | 0.369 | 0.02 | 0.00 | 0.171 | host_schedule_scale=1.000(vision_conv2d) |
| microsoft/resnet-50 [resolution=224] | 64 | 0.682 | 0.705 | 0.641 | 0.02 | 0.00 | 0.159 | host_schedule_scale=1.000(vision_conv2d) |
| microsoft/resnet-50 [resolution=224] | 128 | 0.809 | 0.724 | 0.482 | 0.02 | 0.00 | 0.153 | host_schedule_scale=1.000(vision_conv2d) |
| microsoft/resnet-50 [resolution=256] | 1 | 0.716 | 0.577 | 0.022 | 0.02 | 0.00 | 0.132 | host_schedule_scale=1.000(vision_conv2d) |
| microsoft/resnet-50 [resolution=256] | 8 | 0.440 | 0.849 | 0.163 | 0.01 | 0.00 | 0.205 | host_schedule_scale=1.000(vision_conv2d) |
| microsoft/resnet-50 [resolution=256] | 16 | 0.440 | 0.791 | 0.465 | 0.02 | 0.00 | 0.180 | host_schedule_scale=1.000(vision_conv2d) |
| microsoft/resnet-50 [resolution=256] | 32 | 0.568 | 0.733 | 0.562 | 0.02 | 0.00 | 0.168 | host_schedule_scale=1.000(vision_conv2d) |
| microsoft/resnet-50 [resolution=256] | 64 | 0.736 | 0.755 | 0.799 | 0.02 | 0.00 | 0.157 | host_schedule_scale=1.000(vision_conv2d) |
| microsoft/resnet-50 [resolution=256] | 128 | 0.855 | 0.745 | 0.446 | 0.02 | 0.00 | 0.153 | host_schedule_scale=1.000(vision_conv2d) |
| microsoft/resnet-50 [resolution=512] | 1 | 0.493 | 0.623 | 0.022 | 0.02 | 0.00 | 0.123 | host_schedule_scale=1.000(vision_conv2d) |
| microsoft/resnet-50 [resolution=512] | 8 | 0.569 | 0.760 | 0.394 | 0.02 | 0.00 | 0.164 | host_schedule_scale=1.000(vision_conv2d) |
| microsoft/resnet-50 [resolution=512] | 16 | 0.726 | 0.743 | 0.293 | 0.02 | 0.00 | 0.154 | host_schedule_scale=1.000(vision_conv2d) |
| microsoft/resnet-50 [resolution=512] | 32 | 0.864 | 0.742 | 0.236 | 0.02 | 0.00 | 0.144 | host_schedule_scale=1.000(vision_conv2d) |
| microsoft/resnet-50 [resolution=512] | 64 | 0.927 | 0.740 | 0.460 | 0.02 | 0.00 | 0.138 | host_schedule_scale=1.000(vision_conv2d) |
| microsoft/resnet-50 [resolution=512] | 128 | 0.972 | 0.745 | 0.462 | 0.02 | 0.00 | 0.118 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2 [max_new_tokens=128, seq_len=128] | 1 | 0.198 | — | 0.053 | 0.05 | — | — |  |
| openai-community/gpt2 [max_new_tokens=128, seq_len=128] | 8 | 0.198 | — | 0.058 | 0.05 | — | — |  |
| openai-community/gpt2 [max_new_tokens=128, seq_len=128] | 16 | 0.184 | — | 0.062 | 0.05 | — | — |  |
| openai-community/gpt2 [max_new_tokens=128, seq_len=128] | 32 | 0.211 | — | 0.065 | 0.05 | — | — |  |
| openai-community/gpt2 [max_new_tokens=128, seq_len=128] | 64 | 0.247 | — | 0.089 | 0.05 | — | — |  |
| openai-community/gpt2 [max_new_tokens=128, seq_len=128] | 128 | 0.279 | — | 0.134 | 0.06 | — | — |  |
| openai-community/gpt2 [max_new_tokens=128, seq_len=256] | 1 | 0.190 | — | 0.052 | 0.05 | — | — |  |
| openai-community/gpt2 [max_new_tokens=128, seq_len=256] | 8 | 0.183 | — | 0.052 | 0.05 | — | — |  |
| openai-community/gpt2 [max_new_tokens=128, seq_len=256] | 16 | 0.201 | — | 0.062 | 0.05 | — | — |  |
| openai-community/gpt2 [max_new_tokens=128, seq_len=256] | 32 | 0.228 | — | 0.064 | 0.05 | — | — |  |
| openai-community/gpt2 [max_new_tokens=128, seq_len=256] | 64 | 0.264 | — | 0.085 | 0.06 | — | — |  |
| openai-community/gpt2 [max_new_tokens=128, seq_len=256] | 128 | 0.331 | — | 0.128 | 0.08 | — | — |  |
| openai-community/gpt2 [max_new_tokens=128, seq_len=512] | 1 | — | — | — | 0.05 | 0.00 | 0.057 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2 [max_new_tokens=128, seq_len=512] | 8 | — | — | — | 0.05 | 0.00 | 0.056 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2 [max_new_tokens=128, seq_len=512] | 16 | — | — | — | 0.05 | 0.00 | 0.059 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2 [max_new_tokens=128, seq_len=512] | 32 | — | — | — | 0.06 | 0.00 | 0.051 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2 [max_new_tokens=128, seq_len=512] | 64 | — | — | — | 0.07 | 0.00 | 0.041 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2 [max_new_tokens=128, seq_len=512] | 128 | — | — | — | 0.10 | 0.00 | 0.028 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2 [max_new_tokens=256, seq_len=128] | 1 | 0.186 | — | 0.052 | 0.06 | — | — |  |
| openai-community/gpt2 [max_new_tokens=256, seq_len=128] | 8 | 0.182 | — | 0.059 | 0.06 | — | — |  |
| openai-community/gpt2 [max_new_tokens=256, seq_len=128] | 16 | 0.160 | — | 0.074 | 0.06 | — | — |  |
| openai-community/gpt2 [max_new_tokens=256, seq_len=128] | 32 | 0.195 | — | 0.100 | 0.06 | — | — |  |
| openai-community/gpt2 [max_new_tokens=256, seq_len=128] | 64 | 0.223 | — | 0.137 | 0.07 | — | — |  |
| openai-community/gpt2 [max_new_tokens=256, seq_len=128] | 128 | 0.261 | — | 0.212 | 0.10 | — | — |  |
| openai-community/gpt2 [max_new_tokens=256, seq_len=256] | 1 | 0.199 | — | 0.051 | 0.06 | — | — |  |
| openai-community/gpt2 [max_new_tokens=256, seq_len=256] | 8 | 0.185 | — | 0.064 | 0.06 | — | — |  |
| openai-community/gpt2 [max_new_tokens=256, seq_len=256] | 16 | 0.206 | — | 0.077 | 0.06 | — | — |  |
| openai-community/gpt2 [max_new_tokens=256, seq_len=256] | 32 | 0.215 | — | 0.100 | 0.06 | — | — |  |
| openai-community/gpt2 [max_new_tokens=256, seq_len=256] | 64 | 0.275 | — | 0.137 | 0.08 | — | — |  |
| openai-community/gpt2 [max_new_tokens=256, seq_len=256] | 128 | 0.332 | — | 0.215 | 0.12 | — | — |  |
| openai-community/gpt2 [max_new_tokens=256, seq_len=512] | 1 | — | — | — | 0.06 | 0.00 | 0.048 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2 [max_new_tokens=256, seq_len=512] | 8 | — | — | — | 0.06 | 0.00 | 0.049 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2 [max_new_tokens=256, seq_len=512] | 16 | — | — | — | 0.06 | 0.00 | 0.050 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2 [max_new_tokens=256, seq_len=512] | 32 | — | — | — | 0.08 | 0.00 | 0.039 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2 [max_new_tokens=256, seq_len=512] | 64 | — | — | — | 0.11 | 0.00 | 0.027 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2 [max_new_tokens=256, seq_len=512] | 128 | — | — | — | 0.17 | 0.00 | 0.018 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2 [max_new_tokens=512, seq_len=128] | 1 | — | — | — | 0.08 | 0.00 | 0.035 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2 [max_new_tokens=512, seq_len=128] | 8 | — | — | — | 0.08 | 0.00 | 0.036 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2 [max_new_tokens=512, seq_len=128] | 16 | — | — | — | 0.08 | 0.00 | 0.036 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2 [max_new_tokens=512, seq_len=128] | 32 | — | — | — | 0.09 | 0.00 | 0.033 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2 [max_new_tokens=512, seq_len=128] | 64 | — | — | — | 0.12 | 0.00 | 0.025 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2 [max_new_tokens=512, seq_len=128] | 128 | — | — | — | 0.20 | 0.00 | 0.015 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2 [max_new_tokens=512, seq_len=256] | 1 | — | — | — | 0.08 | 0.00 | 0.035 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2 [max_new_tokens=512, seq_len=256] | 8 | — | — | — | 0.08 | 0.00 | 0.036 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2 [max_new_tokens=512, seq_len=256] | 16 | — | — | — | 0.08 | 0.00 | 0.035 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2 [max_new_tokens=512, seq_len=256] | 32 | — | — | — | 0.10 | 0.00 | 0.030 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2 [max_new_tokens=512, seq_len=256] | 64 | — | — | — | 0.15 | 0.00 | 0.020 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2 [max_new_tokens=512, seq_len=256] | 128 | — | — | — | 0.25 | 0.00 | 0.012 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2 [max_new_tokens=512, seq_len=512] | 1 | — | — | — | 0.08 | 0.00 | 0.036 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2 [max_new_tokens=512, seq_len=512] | 8 | — | — | — | 0.08 | 0.00 | 0.036 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2 [max_new_tokens=512, seq_len=512] | 16 | — | — | — | 0.08 | 0.00 | 0.035 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2 [max_new_tokens=512, seq_len=512] | 32 | — | — | — | 0.12 | 0.00 | 0.024 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2 [max_new_tokens=512, seq_len=512] | 64 | — | — | — | 0.20 | 0.00 | 0.015 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2 [max_new_tokens=512, seq_len=512] | 128 | — | — | — | 0.35 | 0.00 | 0.009 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=128] | 1 | 0.187 | — | 0.047 | 0.06 | — | — |  |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=128] | 8 | 0.188 | — | 0.053 | 0.06 | — | — |  |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=128] | 16 | 0.184 | — | 0.061 | 0.06 | — | — |  |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=128] | 32 | 0.209 | — | 0.066 | 0.06 | — | — |  |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=128] | 64 | 0.219 | — | 0.092 | 0.07 | — | — |  |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=128] | 128 | 0.259 | — | 0.127 | 0.10 | — | — |  |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=256] | 1 | 0.190 | — | 0.050 | 0.06 | — | — |  |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=256] | 8 | 0.174 | — | 0.056 | 0.06 | — | — |  |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=256] | 16 | 0.211 | — | 0.057 | 0.06 | — | — |  |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=256] | 32 | 0.212 | — | 0.065 | 0.07 | — | — |  |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=256] | 64 | 0.255 | — | 0.078 | 0.10 | — | — |  |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=256] | 128 | 0.335 | — | 0.121 | 0.14 | — | — |  |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=512] | 1 | — | — | — | 0.06 | 0.00 | 0.049 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=512] | 8 | — | — | — | 0.06 | 0.00 | 0.049 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=512] | 16 | — | — | — | 0.07 | 0.00 | 0.044 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=512] | 32 | — | — | — | 0.09 | 0.00 | 0.034 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=512] | 64 | — | — | — | 0.13 | 0.00 | 0.023 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=512] | 128 | — | — | — | 0.21 | 0.00 | 0.014 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=128] | 1 | 0.177 | — | 0.051 | 0.08 | — | — |  |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=128] | 8 | 0.173 | — | 0.057 | 0.08 | — | — |  |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=128] | 16 | 0.171 | — | 0.068 | 0.08 | — | — |  |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=128] | 32 | 0.192 | — | 0.091 | 0.09 | — | — |  |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=128] | 64 | 0.231 | — | 0.113 | 0.12 | — | — |  |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=128] | 128 | 0.277 | — | 0.203 | 0.19 | — | — |  |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=256] | 1 | 0.187 | — | 0.050 | 0.08 | — | — |  |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=256] | 8 | 0.169 | — | 0.054 | 0.08 | — | — |  |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=256] | 16 | 0.200 | — | 0.064 | 0.08 | — | — |  |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=256] | 32 | 0.216 | — | 0.087 | 0.10 | — | — |  |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=256] | 64 | 0.249 | — | 0.114 | 0.15 | — | — |  |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=256] | 128 | 0.338 | — | 0.180 | 0.25 | — | — |  |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=512] | 1 | — | — | — | 0.08 | 0.00 | 0.036 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=512] | 8 | — | — | — | 0.08 | 0.00 | 0.037 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=512] | 16 | — | — | — | 0.09 | 0.00 | 0.031 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=512] | 32 | — | — | — | 0.14 | 0.00 | 0.021 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=512] | 64 | — | — | — | 0.22 | 0.00 | 0.013 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=512] | 128 | — | — | — | 0.39 | 0.00 | 0.008 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=128] | 1 | — | — | — | 0.11 | 0.00 | 0.026 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=128] | 8 | — | — | — | 0.11 | 0.00 | 0.026 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=128] | 16 | — | — | — | 0.12 | 0.00 | 0.025 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=128] | 32 | — | — | — | 0.16 | 0.00 | 0.018 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=128] | 64 | — | — | — | 0.26 | 0.00 | 0.011 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=128] | 128 | — | — | — | 0.47 | 0.00 | 0.006 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=256] | 1 | — | — | — | 0.12 | 0.00 | 0.025 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=256] | 8 | — | — | — | 0.11 | 0.00 | 0.027 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=256] | 16 | — | — | — | 0.13 | 0.00 | 0.023 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=256] | 32 | — | — | — | 0.19 | 0.00 | 0.015 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=256] | 64 | — | — | — | 0.33 | 0.00 | 0.009 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=256] | 128 | — | — | — | 0.59 | 0.00 | 0.005 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=512] | 1 | — | — | — | 0.11 | 0.00 | 0.026 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=512] | 8 | — | — | — | 0.12 | 0.00 | 0.026 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=512] | 16 | — | — | — | 0.16 | 0.00 | 0.018 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=512] | 32 | — | — | — | 0.26 | 0.00 | 0.011 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=512] | 64 | — | — | — | 0.47 | 0.00 | 0.006 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=512] | 128 | — | — | — | 0.85 | 0.00 | 0.003 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=128] | 1 | 0.178 | — | 0.046 | 0.08 | — | — |  |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=128] | 8 | 0.192 | — | 0.055 | 0.08 | — | — |  |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=128] | 16 | 0.179 | — | 0.045 | 0.09 | — | — |  |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=128] | 32 | 0.208 | — | 0.062 | 0.10 | — | — |  |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=128] | 64 | 0.235 | — | 0.086 | 0.15 | — | — |  |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=128] | 128 | 0.281 | — | 0.123 | 0.23 | — | — |  |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=256] | 1 | 0.179 | — | 0.047 | 0.08 | — | — |  |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=256] | 8 | 0.176 | — | 0.041 | 0.08 | — | — |  |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=256] | 16 | 0.195 | — | 0.049 | 0.10 | — | — |  |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=256] | 32 | 0.202 | — | 0.060 | 0.14 | — | — |  |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=256] | 64 | 0.237 | — | 0.078 | 0.21 | — | — |  |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=512] | 1 | — | — | — | 0.08 | 0.00 | 0.037 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=512] | 8 | — | — | — | 0.09 | 0.00 | 0.033 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=512] | 16 | — | — | — | 0.13 | 0.00 | 0.023 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=512] | 32 | — | — | — | 0.19 | 0.00 | 0.016 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=128] | 1 | 0.182 | — | 0.045 | 0.11 | — | — |  |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=128] | 8 | 0.170 | — | 0.046 | 0.11 | — | — |  |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=128] | 16 | 0.189 | — | 0.058 | 0.13 | — | — |  |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=128] | 32 | 0.180 | — | 0.076 | 0.19 | — | — |  |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=128] | 64 | 0.238 | — | 0.107 | 0.29 | — | — |  |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=256] | 1 | 0.177 | — | 0.046 | 0.12 | — | — |  |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=256] | 8 | 0.191 | — | 0.048 | 0.12 | — | — |  |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=256] | 16 | 0.202 | — | 0.062 | 0.16 | — | — |  |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=256] | 32 | 0.218 | — | 0.080 | 0.24 | — | — |  |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=256] | 64 | 0.260 | — | 0.122 | 0.40 | — | — |  |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=512] | 1 | — | — | — | 0.11 | 0.00 | 0.026 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=512] | 8 | — | — | — | 0.15 | 0.00 | 0.020 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=512] | 16 | — | — | — | 0.22 | 0.00 | 0.013 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=512] | 32 | — | — | — | 0.35 | 0.00 | 0.009 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=128] | 1 | — | — | — | 0.19 | 0.00 | 0.016 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=128] | 8 | — | — | — | 0.20 | 0.00 | 0.015 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=128] | 16 | — | — | — | 0.28 | 0.00 | 0.010 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=128] | 32 | — | — | — | 0.43 | 0.00 | 0.007 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=128] | 64 | — | — | — | 0.74 | 0.00 | 0.004 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=256] | 1 | — | — | — | 0.18 | 0.00 | 0.016 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=256] | 8 | — | — | — | 0.22 | 0.00 | 0.013 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=256] | 16 | — | — | — | 0.34 | 0.00 | 0.009 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=256] | 32 | — | — | — | 0.54 | 0.00 | 0.005 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=512] | 1 | — | — | — | 0.19 | 0.00 | 0.016 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=512] | 8 | — | — | — | 0.27 | 0.00 | 0.011 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=512] | 16 | — | — | — | 0.44 | 0.00 | 0.007 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=512] | 32 | — | — | — | 0.73 | 0.00 | 0.004 | host_schedule_scale=1.000(vision_conv2d) |

→ compute 열이 1.0에서 크게 벗어나면 host_schedule_scale 을 의심한다.
→ h2d/d2h 열이 벗어나면 bytes 정의 또는 대역폭 상수를 의심한다.
→ host_gap/sync_ms는 09부터 근사 대조가 가능하다 (04 트랩 D 갱신) — **MAPE에는 넣지 않는다**: host_gap엔 sync 반환 말고도 Python 루프 비용이 섞여 있어 정의가 정확히 같지 않다.

## 4. 정의 간 격차 (예측기에 대응값 없음)
| model | batch | A(단일) | B(버스트) | B_cold | C(지속) | pipelining_gain | throttle_ratio | throttle_ratio_cold | 예측기 오차 P/A−1 | 지속 하락 C/A |
|---|---|---|---|---|---|---|---|---|---|---|
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=128] | 1 | 0.57 | — | — | — | — | — | — | -17.9% | — |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=128] | 8 | 4.38 | — | — | — | — | — | — | -18.5% | — |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=128] | 16 | 8.54 | — | — | — | — | — | — | -17.4% | — |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=128] | 32 | 16.32 | — | — | — | — | — | — | -14.9% | — |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=128] | 64 | 25.80 | — | — | — | — | — | — | -4.4% | — |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=128] | 128 | 29.79 | — | — | — | — | — | — | +29.5% | — |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=256] | 1 | 0.57 | — | — | — | — | — | — | -16.5% | — |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=256] | 8 | 4.04 | — | — | — | — | — | — | -11.7% | — |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=256] | 16 | 8.20 | — | — | — | — | — | — | -15.1% | — |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=256] | 32 | 14.96 | 14.91 | — | 14.88 | 0.996 | 0.998 | — | -13.1% | 0.994 |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=256] | 64 | 18.02 | — | — | — | — | — | — | +10.7% | — |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=256] | 128 | 20.01 | — | — | — | — | — | — | +33.2% | — |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=512] | 1 | 0.56 | — | — | — | — | — | — | -14.5% | — |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=512] | 8 | 4.11 | — | — | — | — | — | — | -14.4% | — |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=512] | 16 | 7.84 | — | — | — | — | — | — | -16.6% | — |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=512] | 32 | 10.17 | — | — | — | — | — | — | +7.2% | — |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=512] | 64 | 11.42 | — | — | — | — | — | — | +22.5% | — |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=512] | 128 | 12.30 | — | — | — | — | — | — | +31.7% | — |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=128] | 1 | 0.28 | — | — | — | — | — | — | -17.0% | — |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=128] | 8 | 2.17 | — | — | — | — | — | — | -17.2% | — |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=128] | 16 | 4.26 | — | — | — | — | — | — | -16.1% | — |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=128] | 32 | 8.30 | — | — | — | — | — | — | -15.0% | — |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=128] | 64 | 11.64 | — | — | — | — | — | — | +3.7% | — |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=128] | 128 | 13.25 | — | — | — | — | — | — | +36.2% | — |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=256] | 1 | 0.28 | — | — | — | — | — | — | -16.2% | — |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=256] | 8 | 2.13 | — | — | — | — | — | — | -15.3% | — |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=256] | 16 | 4.20 | — | — | — | — | — | — | -15.1% | — |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=256] | 32 | 7.28 | — | — | — | — | — | — | -6.8% | — |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=256] | 64 | 8.72 | — | — | — | — | — | — | +17.4% | — |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=256] | 128 | 9.66 | — | — | — | — | — | — | +39.2% | — |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=512] | 1 | 0.28 | — | — | — | — | — | — | -14.0% | — |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=512] | 8 | 2.09 | — | — | — | — | — | — | -13.7% | — |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=512] | 16 | 4.01 | — | — | — | — | — | — | -14.9% | — |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=512] | 32 | 5.15 | — | — | — | — | — | — | +12.3% | — |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=512] | 64 | 5.81 | — | — | — | — | — | — | +30.1% | — |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=512] | 128 | 6.27 | — | — | — | — | — | — | +43.6% | — |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=128] | 1 | 0.14 | — | — | — | — | — | — | -16.2% | — |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=128] | 8 | 1.08 | — | — | — | — | — | — | -16.4% | — |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=128] | 16 | 2.16 | — | — | — | — | — | — | -16.7% | — |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=128] | 32 | 3.65 | — | — | — | — | — | — | -4.4% | — |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=128] | 64 | 4.59 | — | — | — | — | — | — | +18.2% | — |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=128] | 128 | 5.13 | — | — | — | — | — | — | +43.8% | — |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=256] | 1 | 0.14 | — | — | — | — | — | — | -15.5% | — |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=256] | 8 | 1.07 | — | — | — | — | — | — | -15.3% | — |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=256] | 16 | 2.10 | — | — | — | — | — | — | -15.1% | — |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=256] | 32 | 3.16 | — | — | — | — | — | — | +4.4% | — |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=256] | 64 | 3.68 | — | — | — | — | — | — | +27.9% | — |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=256] | 128 | 4.04 | — | — | — | — | — | — | +48.1% | — |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=512] | 1 | 0.14 | — | — | — | — | — | — | -13.9% | — |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=512] | 8 | 1.05 | — | — | — | — | — | — | -13.9% | — |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=512] | 16 | 1.90 | — | — | — | — | — | — | -10.0% | — |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=512] | 32 | 2.37 | — | — | — | — | — | — | +18.5% | — |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=512] | 64 | 2.66 | — | — | — | — | — | — | +36.7% | — |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=512] | 128 | 2.86 | — | — | — | — | — | — | +54.1% | — |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=128] | 1 | 0.73 | — | — | — | — | — | — | -18.4% | — |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=128] | 8 | 5.52 | — | — | — | — | — | — | -15.0% | — |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=128] | 16 | 10.90 | — | — | — | — | — | — | -15.5% | — |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=128] | 32 | 21.66 | — | — | — | — | — | — | -18.9% | — |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=128] | 64 | 29.38 | — | — | — | — | — | — | +6.9% | — |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=128] | 128 | 32.09 | — | — | — | — | — | — | +46.7% | — |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=256] | 1 | 0.71 | — | — | — | — | — | — | -15.4% | — |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=256] | 8 | 5.35 | — | — | — | — | — | — | -13.4% | — |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=256] | 16 | 10.46 | — | — | — | — | — | — | -14.9% | — |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=256] | 32 | 17.37 | 17.32 | — | 17.27 | 0.997 | 0.997 | — | -7.3% | 0.994 |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=256] | 64 | 20.23 | — | — | — | — | — | — | +23.4% | — |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=256] | 128 | 21.54 | — | — | — | — | — | — | +46.0% | — |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=512] | 1 | 0.72 | — | — | — | — | — | — | -15.9% | — |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=512] | 8 | 5.35 | — | — | — | — | — | — | -16.7% | — |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=512] | 16 | 9.54 | — | — | — | — | — | — | -15.1% | — |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=512] | 32 | 11.43 | — | — | — | — | — | — | +12.5% | — |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=512] | 64 | 12.57 | — | — | — | — | — | — | +33.8% | — |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=512] | 128 | 13.12 | — | — | — | — | — | — | +38.9% | — |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=128] | 1 | 0.36 | — | — | — | — | — | — | -18.3% | — |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=128] | 8 | 2.79 | — | — | — | — | — | — | -15.6% | — |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=128] | 16 | 5.56 | — | — | — | — | — | — | -16.4% | — |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=128] | 32 | 10.26 | — | — | — | — | — | — | -13.2% | — |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=128] | 64 | 12.96 | — | — | — | — | — | — | +19.1% | — |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=128] | 128 | 13.99 | — | — | — | — | — | — | +56.1% | — |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=256] | 1 | 0.36 | — | — | — | — | — | — | -17.1% | — |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=256] | 8 | 2.77 | — | — | — | — | — | — | -15.7% | — |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=256] | 16 | 5.62 | — | — | — | — | — | — | -18.5% | — |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=256] | 32 | 8.29 | — | — | — | — | — | — | +1.9% | — |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=256] | 64 | 9.59 | — | — | — | — | — | — | +35.3% | — |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=256] | 128 | 10.16 | — | — | — | — | — | — | +56.6% | — |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=512] | 1 | 0.36 | — | — | — | — | — | — | -14.9% | — |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=512] | 8 | 2.70 | — | — | — | — | — | — | -14.6% | — |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=512] | 16 | 4.76 | — | — | — | — | — | — | -10.3% | — |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=512] | 32 | 5.71 | — | — | — | — | — | — | +21.4% | — |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=512] | 64 | 6.29 | — | — | — | — | — | — | +49.0% | — |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=512] | 128 | 6.57 | — | — | — | — | — | — | +56.7% | — |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=128] | 1 | 0.18 | — | — | — | — | — | — | -17.3% | — |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=128] | 8 | 1.39 | — | — | — | — | — | — | -15.7% | — |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=128] | 16 | 2.78 | — | — | — | — | — | — | -16.5% | — |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=128] | 32 | 4.23 | — | — | — | — | — | — | +3.3% | — |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=128] | 64 | 4.99 | — | — | — | — | — | — | +39.6% | — |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=128] | 128 | 5.31 | — | — | — | — | — | — | +65.2% | — |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=256] | 1 | 0.18 | — | — | — | — | — | — | -16.4% | — |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=256] | 8 | 1.39 | — | — | — | — | — | — | -15.6% | — |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=256] | 16 | 2.65 | — | — | — | — | — | — | -13.9% | — |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=256] | 32 | 3.52 | — | — | — | — | — | — | +16.0% | — |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=256] | 64 | 3.97 | — | — | — | — | — | — | +51.6% | — |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=256] | 128 | 4.19 | — | — | — | — | — | — | +68.0% | — |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=512] | 1 | 0.18 | — | — | — | — | — | — | -14.9% | — |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=512] | 8 | 1.40 | — | — | — | — | — | — | -16.2% | — |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=512] | 16 | 2.18 | — | — | — | — | — | — | -2.0% | — |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=512] | 32 | 2.58 | — | — | — | — | — | — | +30.9% | — |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=512] | 64 | 2.83 | — | — | — | — | — | — | +62.6% | — |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=512] | 128 | 2.95 | — | — | — | — | — | — | +72.0% | — |
| facebook/opt-125m [max_new_tokens=128, seq_len=128] | 1 | 1.89 | — | — | — | — | — | — | +13.5% | — |
| facebook/opt-125m [max_new_tokens=128, seq_len=128] | 8 | 14.65 | — | — | — | — | — | — | +14.9% | — |
| facebook/opt-125m [max_new_tokens=128, seq_len=128] | 16 | 28.67 | — | — | — | — | — | — | +11.2% | — |
| facebook/opt-125m [max_new_tokens=128, seq_len=128] | 32 | 51.77 | — | — | — | — | — | — | +15.5% | — |
| facebook/opt-125m [max_new_tokens=128, seq_len=128] | 64 | 84.56 | — | — | — | — | — | — | +1.3% | — |
| facebook/opt-125m [max_new_tokens=128, seq_len=128] | 128 | 124.10 | — | — | — | — | — | — | -3.3% | — |
| facebook/opt-125m [max_new_tokens=128, seq_len=256] | 1 | 1.87 | — | — | — | — | — | — | +14.2% | — |
| facebook/opt-125m [max_new_tokens=128, seq_len=256] | 8 | 14.43 | — | — | — | — | — | — | +15.8% | — |
| facebook/opt-125m [max_new_tokens=128, seq_len=256] | 16 | 26.77 | — | — | — | — | — | — | +8.7% | — |
| facebook/opt-125m [max_new_tokens=128, seq_len=256] | 32 | 44.90 | 44.97 | — | 44.96 | 1.001 | 1.000 | — | +10.5% | 1.001 |
| facebook/opt-125m [max_new_tokens=128, seq_len=256] | 64 | 64.24 | — | — | — | — | — | — | -3.5% | — |
| facebook/opt-125m [max_new_tokens=128, seq_len=256] | 128 | 88.90 | — | — | — | — | — | — | -14.5% | — |
| facebook/opt-125m [max_new_tokens=128, seq_len=512] | 1 | 1.88 | — | — | — | — | — | — | +13.0% | — |
| facebook/opt-125m [max_new_tokens=128, seq_len=512] | 8 | 13.45 | — | — | — | — | — | — | +17.6% | — |
| facebook/opt-125m [max_new_tokens=128, seq_len=512] | 16 | 22.81 | — | — | — | — | — | — | +5.0% | — |
| facebook/opt-125m [max_new_tokens=128, seq_len=512] | 32 | 34.01 | — | — | — | — | — | — | +4.6% | — |
| facebook/opt-125m [max_new_tokens=128, seq_len=512] | 64 | 45.60 | — | — | — | — | — | — | -14.3% | — |
| facebook/opt-125m [max_new_tokens=128, seq_len=512] | 128 | 53.61 | — | — | — | — | — | — | -19.2% | — |
| facebook/opt-125m [max_new_tokens=256, seq_len=128] | 1 | 0.95 | — | — | — | — | — | — | +12.9% | — |
| facebook/opt-125m [max_new_tokens=256, seq_len=128] | 8 | 7.38 | — | — | — | — | — | — | +14.1% | — |
| facebook/opt-125m [max_new_tokens=256, seq_len=128] | 16 | 14.11 | — | — | — | — | — | — | +8.9% | — |
| facebook/opt-125m [max_new_tokens=256, seq_len=128] | 32 | 24.96 | — | — | — | — | — | — | +11.3% | — |
| facebook/opt-125m [max_new_tokens=256, seq_len=128] | 64 | 39.17 | — | — | — | — | — | — | -5.1% | — |
| facebook/opt-125m [max_new_tokens=256, seq_len=128] | 128 | 55.32 | — | — | — | — | — | — | -11.9% | — |
| facebook/opt-125m [max_new_tokens=256, seq_len=256] | 1 | 0.94 | — | — | — | — | — | — | +13.1% | — |
| facebook/opt-125m [max_new_tokens=256, seq_len=256] | 8 | 7.19 | — | — | — | — | — | — | +16.7% | — |
| facebook/opt-125m [max_new_tokens=256, seq_len=256] | 16 | 13.12 | — | — | — | — | — | — | +7.7% | — |
| facebook/opt-125m [max_new_tokens=256, seq_len=256] | 32 | 21.59 | — | — | — | — | — | — | +9.5% | — |
| facebook/opt-125m [max_new_tokens=256, seq_len=256] | 64 | 31.81 | — | — | — | — | — | — | -10.8% | — |
| facebook/opt-125m [max_new_tokens=256, seq_len=256] | 128 | 41.61 | — | — | — | — | — | — | -18.8% | — |
| facebook/opt-125m [max_new_tokens=256, seq_len=512] | 1 | 0.94 | — | — | — | — | — | — | +13.5% | — |
| facebook/opt-125m [max_new_tokens=256, seq_len=512] | 8 | 6.73 | — | — | — | — | — | — | +16.6% | — |
| facebook/opt-125m [max_new_tokens=256, seq_len=512] | 16 | 11.38 | — | — | — | — | — | — | +3.5% | — |
| facebook/opt-125m [max_new_tokens=256, seq_len=512] | 32 | 17.06 | — | — | — | — | — | — | +1.1% | — |
| facebook/opt-125m [max_new_tokens=256, seq_len=512] | 64 | 22.93 | — | — | — | — | — | — | -16.9% | — |
| facebook/opt-125m [max_new_tokens=256, seq_len=512] | 128 | 26.74 | — | — | — | — | — | — | -20.9% | — |
| facebook/opt-125m [max_new_tokens=512, seq_len=128] | 1 | 0.47 | — | — | — | — | — | — | +13.3% | — |
| facebook/opt-125m [max_new_tokens=512, seq_len=128] | 8 | 3.59 | — | — | — | — | — | — | +16.3% | — |
| facebook/opt-125m [max_new_tokens=512, seq_len=128] | 16 | 6.60 | — | — | — | — | — | — | +7.5% | — |
| facebook/opt-125m [max_new_tokens=512, seq_len=128] | 32 | 10.92 | — | — | — | — | — | — | +9.2% | — |
| facebook/opt-125m [max_new_tokens=512, seq_len=128] | 64 | 16.31 | — | — | — | — | — | — | -11.1% | — |
| facebook/opt-125m [max_new_tokens=512, seq_len=128] | 128 | 21.39 | — | — | — | — | — | — | -18.5% | — |
| facebook/opt-125m [max_new_tokens=512, seq_len=256] | 1 | 0.46 | — | — | — | — | — | — | +14.7% | — |
| facebook/opt-125m [max_new_tokens=512, seq_len=256] | 8 | 3.46 | — | — | — | — | — | — | +18.0% | — |
| facebook/opt-125m [max_new_tokens=512, seq_len=256] | 16 | 6.13 | — | — | — | — | — | — | +6.1% | — |
| facebook/opt-125m [max_new_tokens=512, seq_len=256] | 32 | 9.70 | — | — | — | — | — | — | +5.3% | — |
| facebook/opt-125m [max_new_tokens=512, seq_len=256] | 64 | 13.78 | — | — | — | — | — | — | -14.8% | — |
| facebook/opt-125m [max_new_tokens=512, seq_len=256] | 128 | 17.06 | — | — | — | — | — | — | -21.0% | — |
| facebook/opt-125m [max_new_tokens=512, seq_len=512] | 1 | 0.47 | — | — | — | — | — | — | +13.7% | — |
| facebook/opt-125m [max_new_tokens=512, seq_len=512] | 8 | 3.28 | — | — | — | — | — | — | +14.8% | — |
| facebook/opt-125m [max_new_tokens=512, seq_len=512] | 16 | 5.41 | — | — | — | — | — | — | +1.1% | — |
| facebook/opt-125m [max_new_tokens=512, seq_len=512] | 32 | 8.00 | — | — | — | — | — | — | -4.3% | — |
| facebook/opt-125m [max_new_tokens=512, seq_len=512] | 64 | 10.54 | — | — | — | — | — | — | -19.6% | — |
| facebook/opt-125m [max_new_tokens=512, seq_len=512] | 128 | 11.92 | — | — | — | — | — | — | -21.7% | — |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=128] | 1 | 0.42 | — | — | — | — | — | — | +3.7% | — |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=128] | 8 | 2.92 | — | — | — | — | — | — | +13.4% | — |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=128] | 16 | 6.26 | — | — | — | — | — | — | +4.2% | — |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=128] | 32 | 10.82 | — | — | — | — | — | — | +3.2% | — |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=128] | 64 | 11.80 | — | — | — | — | — | — | +39.6% | — |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=128] | 128 | 12.93 | — | — | — | — | — | — | +60.5% | — |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=256] | 1 | 0.21 | — | — | — | — | — | — | +3.0% | — |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=256] | 8 | 1.57 | — | — | — | — | — | — | +4.8% | — |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=256] | 16 | 3.17 | — | — | — | — | — | — | -2.2% | — |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=256] | 32 | 4.67 | — | — | — | — | — | — | +2.2% | — |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=256] | 64 | 5.06 | — | — | — | — | — | — | +25.1% | — |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=512] | 1 | 0.11 | — | — | — | — | — | — | +2.7% | — |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=512] | 8 | 0.80 | — | — | — | — | — | — | +0.8% | — |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=512] | 16 | 1.41 | — | — | — | — | — | — | -9.2% | — |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=512] | 32 | 1.80 | — | — | — | — | — | — | -5.3% | — |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=128] | 1 | 0.42 | — | — | — | — | — | — | +4.7% | — |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=128] | 8 | 3.11 | — | — | — | — | — | — | +5.2% | — |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=128] | 16 | 6.01 | — | — | — | — | — | — | +5.5% | — |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=128] | 32 | 6.82 | 6.79 | — | 6.77 | 0.995 | 0.997 | — | +45.2% | 0.992 |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=128] | 64 | 7.37 | — | — | — | — | — | — | +81.7% | — |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=256] | 1 | 0.21 | — | — | — | — | — | — | +4.6% | — |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=256] | 8 | 1.58 | — | — | — | — | — | — | +3.8% | — |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=256] | 16 | 2.84 | — | — | — | — | — | — | +7.2% | — |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=256] | 32 | 3.15 | — | — | — | — | — | — | +36.1% | — |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=256] | 64 | 3.42 | — | — | — | — | — | — | +60.5% | — |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=512] | 1 | 0.10 | — | — | — | — | — | — | +4.6% | — |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=512] | 8 | 0.79 | — | — | — | — | — | — | +0.2% | — |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=512] | 16 | 1.20 | — | — | — | — | — | — | +4.3% | — |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=512] | 32 | 1.32 | — | — | — | — | — | — | +18.9% | — |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=128] | 1 | 0.42 | — | — | — | — | — | — | +4.6% | — |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=128] | 8 | 3.08 | — | — | — | — | — | — | +2.8% | — |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=128] | 16 | 3.74 | — | — | — | — | — | — | +53.1% | — |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=128] | 32 | 4.17 | — | — | — | — | — | — | +73.7% | — |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=128] | 64 | 4.41 | — | — | — | — | — | — | +107.2% | — |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=256] | 1 | 0.21 | — | — | — | — | — | — | +5.1% | — |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=256] | 8 | 1.57 | — | — | — | — | — | — | +2.7% | — |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=256] | 16 | 1.85 | — | — | — | — | — | — | +51.6% | — |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=256] | 32 | 2.05 | — | — | — | — | — | — | +64.6% | — |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=512] | 1 | 0.11 | — | — | — | — | — | — | +4.3% | — |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=512] | 8 | 0.74 | — | — | — | — | — | — | +4.1% | — |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=512] | 16 | 0.84 | — | — | — | — | — | — | +38.1% | — |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=512] | 32 | 0.93 | — | — | — | — | — | — | +44.0% | — |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=128] | 1 | 0.78 | — | — | — | — | — | — | +12.4% | — |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=128] | 8 | 5.97 | — | — | — | — | — | — | +11.5% | — |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=128] | 16 | 11.87 | — | — | — | — | — | — | +12.0% | — |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=128] | 32 | 23.64 | — | — | — | — | — | — | +11.2% | — |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=128] | 64 | 46.40 | — | — | — | — | — | — | +9.2% | — |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=128] | 128 | 91.67 | — | — | — | — | — | — | +6.1% | — |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=256] | 1 | 0.39 | — | — | — | — | — | — | +9.8% | — |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=256] | 8 | 3.02 | — | — | — | — | — | — | +10.4% | — |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=256] | 16 | 6.01 | — | — | — | — | — | — | +10.6% | — |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=256] | 32 | 11.93 | — | — | — | — | — | — | +9.7% | — |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=256] | 64 | 23.53 | — | — | — | — | — | — | +5.1% | — |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=256] | 128 | 45.18 | — | — | — | — | — | — | +0.3% | — |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=512] | 1 | 0.20 | — | — | — | — | — | — | +9.8% | — |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=512] | 8 | 1.50 | — | — | — | — | — | — | +11.0% | — |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=512] | 16 | 2.96 | — | — | — | — | — | — | +10.7% | — |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=512] | 32 | 5.91 | — | — | — | — | — | — | +9.7% | — |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=512] | 64 | 11.85 | — | — | — | — | — | — | -4.2% | — |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=512] | 128 | 18.63 | — | — | — | — | — | — | -6.7% | — |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=128] | 1 | 0.77 | — | — | — | — | — | — | +13.4% | — |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=128] | 8 | 5.92 | — | — | — | — | — | — | +13.3% | — |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=128] | 16 | 11.79 | — | — | — | — | — | — | +13.1% | — |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=128] | 32 | 23.21 | 23.22 | — | 23.25 | 1.001 | 1.001 | — | +10.4% | 1.002 |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=128] | 64 | 45.48 | — | — | — | — | — | — | +6.6% | — |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=128] | 128 | 74.77 | — | — | — | — | — | — | +19.9% | — |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=256] | 1 | 0.39 | — | — | — | — | — | — | +11.5% | — |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=256] | 8 | 2.98 | — | — | — | — | — | — | +12.8% | — |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=256] | 16 | 5.93 | — | — | — | — | — | — | +12.5% | — |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=256] | 32 | 11.63 | — | — | — | — | — | — | +10.2% | — |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=256] | 64 | 23.15 | — | — | — | — | — | — | +4.4% | — |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=256] | 128 | 34.80 | — | — | — | — | — | — | +22.9% | — |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=512] | 1 | 0.19 | — | — | — | — | — | — | +11.2% | — |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=512] | 8 | 1.47 | — | — | — | — | — | — | +13.6% | — |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=512] | 16 | 2.93 | — | — | — | — | — | — | +12.4% | — |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=512] | 32 | 5.84 | — | — | — | — | — | — | +9.7% | — |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=512] | 64 | 11.47 | — | — | — | — | — | — | -3.3% | — |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=512] | 128 | 14.48 | — | — | — | — | — | — | +14.4% | — |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=128] | 1 | 0.77 | — | — | — | — | — | — | +14.3% | — |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=128] | 8 | 5.82 | — | — | — | — | — | — | +14.7% | — |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=128] | 16 | 11.37 | — | — | — | — | — | — | +14.3% | — |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=128] | 32 | 22.26 | — | — | — | — | — | — | +8.8% | — |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=128] | 64 | 40.28 | — | — | — | — | — | — | +11.0% | — |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=128] | 128 | 42.37 | — | — | — | — | — | — | +64.2% | — |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=256] | 1 | 0.39 | — | — | — | — | — | — | +12.3% | — |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=256] | 8 | 2.95 | — | — | — | — | — | — | +14.1% | — |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=256] | 16 | 5.80 | — | — | — | — | — | — | +13.6% | — |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=256] | 32 | 11.57 | — | — | — | — | — | — | +8.5% | — |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=256] | 64 | 20.63 | — | — | — | — | — | — | +12.1% | — |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=256] | 128 | 21.39 | — | — | — | — | — | — | +61.8% | — |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=512] | 1 | 0.19 | — | — | — | — | — | — | +11.6% | — |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=512] | 8 | 1.47 | — | — | — | — | — | — | +14.2% | — |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=512] | 16 | 2.91 | — | — | — | — | — | — | +13.3% | — |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=512] | 32 | 5.87 | — | — | — | — | — | — | +9.0% | — |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=512] | 64 | 9.42 | — | — | — | — | — | — | +11.6% | — |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=512] | 128 | 9.74 | — | — | — | — | — | — | +45.3% | — |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=128] | 1 | 1.38 | — | — | — | — | — | — | +25.6% | — |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=128] | 8 | 9.82 | — | — | — | — | — | — | +40.5% | — |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=128] | 16 | 21.02 | — | — | — | — | — | — | +30.3% | — |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=128] | 32 | 41.68 | — | — | — | — | — | — | +30.1% | — |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=128] | 64 | 83.09 | — | — | — | — | — | — | +29.4% | — |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=128] | 128 | 163.31 | — | — | — | — | — | — | +20.6% | — |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=256] | 1 | 0.70 | — | — | — | — | — | — | +25.1% | — |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=256] | 8 | 5.30 | — | — | — | — | — | — | +30.1% | — |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=256] | 16 | 10.58 | — | — | — | — | — | — | +29.8% | — |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=256] | 32 | 20.92 | — | — | — | — | — | — | +29.7% | — |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=256] | 64 | 41.65 | — | — | — | — | — | — | +26.7% | — |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=256] | 128 | 82.88 | — | — | — | — | — | — | +10.5% | — |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=512] | 1 | 0.35 | — | — | — | — | — | — | +25.8% | — |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=512] | 8 | 2.63 | — | — | — | — | — | — | +30.9% | — |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=512] | 16 | 5.23 | — | — | — | — | — | — | +31.1% | — |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=512] | 32 | 10.39 | — | — | — | — | — | — | +30.4% | — |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=512] | 64 | 20.75 | — | — | — | — | — | — | +18.8% | — |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=512] | 128 | 40.77 | — | — | — | — | — | — | -4.5% | — |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=128] | 1 | 1.37 | — | — | — | — | — | — | +26.9% | — |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=128] | 8 | 10.44 | — | — | — | — | — | — | +32.1% | — |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=128] | 16 | 19.68 | — | — | — | — | — | — | +38.6% | — |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=128] | 32 | 41.24 | 41.21 | — | 41.38 | 0.999 | 1.004 | — | +30.8% | 1.003 |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=128] | 64 | 81.63 | — | — | — | — | — | — | +28.8% | — |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=128] | 128 | 158.69 | — | — | — | — | — | — | +15.2% | — |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=256] | 1 | 0.69 | — | — | — | — | — | — | +26.5% | — |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=256] | 8 | 5.03 | — | — | — | — | — | — | +37.2% | — |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=256] | 16 | 10.46 | — | — | — | — | — | — | +30.6% | — |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=256] | 32 | 20.74 | — | — | — | — | — | — | +30.2% | — |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=256] | 64 | 41.30 | — | — | — | — | — | — | +26.4% | — |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=256] | 128 | 81.58 | — | — | — | — | — | — | +5.5% | — |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=512] | 1 | 0.35 | — | — | — | — | — | — | +25.2% | — |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=512] | 8 | 2.65 | — | — | — | — | — | — | +30.1% | — |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=512] | 16 | 5.28 | — | — | — | — | — | — | +29.3% | — |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=512] | 32 | 10.44 | — | — | — | — | — | — | +27.9% | — |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=512] | 64 | 20.96 | — | — | — | — | — | — | +17.0% | — |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=512] | 128 | 37.91 | — | — | — | — | — | — | -2.4% | — |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=128] | 1 | 1.38 | — | — | — | — | — | — | +25.8% | — |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=128] | 8 | 10.49 | — | — | — | — | — | — | +30.8% | — |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=128] | 16 | 20.75 | — | — | — | — | — | — | +29.7% | — |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=128] | 32 | 40.49 | — | — | — | — | — | — | +28.8% | — |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=128] | 64 | 73.17 | — | — | — | — | — | — | +26.1% | — |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=128] | 128 | 118.56 | — | — | — | — | — | — | +27.1% | — |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=256] | 1 | 0.69 | — | — | — | — | — | — | +26.7% | — |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=256] | 8 | 5.24 | — | — | — | — | — | — | +31.5% | — |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=256] | 16 | 10.36 | — | — | — | — | — | — | +31.0% | — |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=256] | 32 | 20.56 | — | — | — | — | — | — | +29.1% | — |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=256] | 64 | 40.69 | — | — | — | — | — | — | +13.9% | — |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=256] | 128 | 59.67 | — | — | — | — | — | — | +29.5% | — |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=512] | 1 | 0.35 | — | — | — | — | — | — | +25.4% | — |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=512] | 8 | 2.65 | — | — | — | — | — | — | +30.0% | — |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=512] | 16 | 5.26 | — | — | — | — | — | — | +29.3% | — |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=512] | 32 | 10.43 | — | — | — | — | — | — | +27.0% | — |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=512] | 64 | 20.99 | — | — | — | — | — | — | +8.4% | — |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=512] | 128 | 27.66 | — | — | — | — | — | — | +22.4% | — |
| google/mobilenet_v2_1.0_224 [resolution=128] | 1 | 261.19 | — | — | — | — | — | — | — | — |
| google/mobilenet_v2_1.0_224 [resolution=128] | 8 | 2078.95 | — | — | — | — | — | — | — | — |
| google/mobilenet_v2_1.0_224 [resolution=128] | 16 | 4149.92 | — | — | — | — | — | — | — | — |
| google/mobilenet_v2_1.0_224 [resolution=128] | 32 | 8019.97 | — | — | — | — | — | — | — | — |
| google/mobilenet_v2_1.0_224 [resolution=128] | 64 | 16727.95 | — | — | — | — | — | — | — | — |
| google/mobilenet_v2_1.0_224 [resolution=128] | 128 | 18433.90 | — | — | — | — | — | — | — | — |
| google/mobilenet_v2_1.0_224 [resolution=224] | 1 | 257.27 | — | — | — | — | — | — | — | — |
| google/mobilenet_v2_1.0_224 [resolution=224] | 8 | 2047.85 | — | — | — | — | — | — | — | — |
| google/mobilenet_v2_1.0_224 [resolution=224] | 16 | 4118.63 | — | — | — | — | — | — | — | — |
| google/mobilenet_v2_1.0_224 [resolution=224] | 32 | 7093.25 | 7163.95 | — | 7207.22 | 1.010 | 1.006 | — | — | 1.016 |
| google/mobilenet_v2_1.0_224 [resolution=224] | 64 | 6107.75 | — | — | — | — | — | — | — | — |
| google/mobilenet_v2_1.0_224 [resolution=224] | 128 | 5697.22 | — | — | — | — | — | — | — | — |
| google/mobilenet_v2_1.0_224 [resolution=256] | 1 | 260.43 | — | — | — | — | — | — | — | — |
| google/mobilenet_v2_1.0_224 [resolution=256] | 8 | 2046.18 | — | — | — | — | — | — | — | — |
| google/mobilenet_v2_1.0_224 [resolution=256] | 16 | 4199.16 | — | — | — | — | — | — | — | — |
| google/mobilenet_v2_1.0_224 [resolution=256] | 32 | 5383.33 | — | — | — | — | — | — | — | — |
| google/mobilenet_v2_1.0_224 [resolution=256] | 64 | 4786.70 | — | — | — | — | — | — | — | — |
| google/mobilenet_v2_1.0_224 [resolution=256] | 128 | 4311.36 | — | — | — | — | — | — | — | — |
| google/mobilenet_v2_1.0_224 [resolution=512] | 1 | 256.30 | — | — | — | — | — | — | — | — |
| google/mobilenet_v2_1.0_224 [resolution=512] | 8 | 1364.88 | — | — | — | — | — | — | — | — |
| google/mobilenet_v2_1.0_224 [resolution=512] | 16 | 1231.93 | — | — | — | — | — | — | — | — |
| google/mobilenet_v2_1.0_224 [resolution=512] | 32 | 1116.70 | — | — | — | — | — | — | — | — |
| google/mobilenet_v2_1.0_224 [resolution=512] | 64 | 1025.61 | — | — | — | — | — | — | — | — |
| google/mobilenet_v2_1.0_224 [resolution=512] | 128 | 968.20 | — | — | — | — | — | — | — | — |
| google/vit-large-patch16-224 | 1 | 196.19 | — | — | — | — | — | — | +4.7% | — |
| google/vit-large-patch16-224 | 8 | 636.06 | — | — | — | — | — | — | +0.7% | — |
| google/vit-large-patch16-224 | 16 | 722.65 | — | — | — | — | — | — | -5.6% | — |
| google/vit-large-patch16-224 | 32 | 745.00 | 747.67 | — | 747.08 | 1.004 | 0.999 | — | -6.8% | 1.003 |
| google/vit-large-patch16-224 | 64 | 759.61 | — | — | — | — | — | — | -3.6% | — |
| google/vit-large-patch16-224 | 128 | 735.72 | — | — | — | — | — | — | -5.2% | — |
| microsoft/resnet-18 [resolution=128] | 1 | 669.19 | — | — | — | — | — | — | +66.4% | — |
| microsoft/resnet-18 [resolution=128] | 8 | 5128.62 | — | — | — | — | — | — | +70.5% | — |
| microsoft/resnet-18 [resolution=128] | 16 | 10462.40 | — | — | — | — | — | — | +50.4% | — |
| microsoft/resnet-18 [resolution=128] | 32 | 22073.75 | — | — | — | — | — | — | +13.7% | — |
| microsoft/resnet-18 [resolution=128] | 64 | 25712.20 | — | — | — | — | — | — | +18.4% | — |
| microsoft/resnet-18 [resolution=128] | 128 | 26953.70 | — | — | — | — | — | — | +26.6% | — |
| microsoft/resnet-18 [resolution=224] | 1 | 641.81 | — | — | — | — | — | — | +66.7% | — |
| microsoft/resnet-18 [resolution=224] | 8 | 5023.79 | — | — | — | — | — | — | +33.7% | — |
| microsoft/resnet-18 [resolution=224] | 16 | 8039.85 | — | — | — | — | — | — | +14.9% | — |
| microsoft/resnet-18 [resolution=224] | 32 | 8534.15 | 8578.32 | — | 8853.68 | 1.005 | 1.032 | — | +24.3% | 1.037 |
| microsoft/resnet-18 [resolution=224] | 64 | 8926.83 | — | — | — | — | — | — | +26.2% | — |
| microsoft/resnet-18 [resolution=224] | 128 | 8348.44 | — | — | — | — | — | — | +31.8% | — |
| microsoft/resnet-18 [resolution=256] | 1 | 661.16 | — | — | — | — | — | — | +65.0% | — |
| microsoft/resnet-18 [resolution=256] | 8 | 5410.72 | — | — | — | — | — | — | +15.8% | — |
| microsoft/resnet-18 [resolution=256] | 16 | 6558.48 | — | — | — | — | — | — | +16.8% | — |
| microsoft/resnet-18 [resolution=256] | 32 | 6785.48 | — | — | — | — | — | — | +26.3% | — |
| microsoft/resnet-18 [resolution=256] | 64 | 6950.91 | — | — | — | — | — | — | +24.4% | — |
| microsoft/resnet-18 [resolution=256] | 128 | 6500.13 | — | — | — | — | — | — | +28.7% | — |
| microsoft/resnet-18 [resolution=512] | 1 | 637.75 | — | — | — | — | — | — | +53.7% | — |
| microsoft/resnet-18 [resolution=512] | 8 | 1680.69 | — | — | — | — | — | — | +27.0% | — |
| microsoft/resnet-18 [resolution=512] | 16 | 1734.65 | — | — | — | — | — | — | +24.9% | — |
| microsoft/resnet-18 [resolution=512] | 32 | 1597.53 | — | — | — | — | — | — | +31.8% | — |
| microsoft/resnet-18 [resolution=512] | 64 | 1544.89 | — | — | — | — | — | — | +31.7% | — |
| microsoft/resnet-18 [resolution=512] | 128 | 1530.65 | — | — | — | — | — | — | +29.0% | — |
| microsoft/resnet-50 [resolution=128] | 1 | 287.70 | — | — | — | — | — | — | +80.4% | — |
| microsoft/resnet-50 [resolution=128] | 8 | 2215.31 | — | — | — | — | — | — | +81.1% | — |
| microsoft/resnet-50 [resolution=128] | 16 | 4520.17 | — | — | — | — | — | — | +62.7% | — |
| microsoft/resnet-50 [resolution=128] | 32 | 8919.84 | — | — | — | — | — | — | +24.2% | — |
| microsoft/resnet-50 [resolution=128] | 64 | 9459.16 | — | — | — | — | — | — | +30.6% | — |
| microsoft/resnet-50 [resolution=128] | 128 | 8417.69 | — | — | — | — | — | — | +43.6% | — |
| microsoft/resnet-50 [resolution=224] | 1 | 285.22 | — | — | — | — | — | — | +72.6% | — |
| microsoft/resnet-50 [resolution=224] | 8 | 2273.88 | — | — | — | — | — | — | +32.2% | — |
| microsoft/resnet-50 [resolution=224] | 16 | 3042.58 | — | — | — | — | — | — | +27.2% | — |
| microsoft/resnet-50 [resolution=224] | 32 | 2847.05 | 2857.83 | — | 2878.08 | 1.004 | 1.007 | — | +39.4% | 1.011 |
| microsoft/resnet-50 [resolution=224] | 64 | 2666.14 | — | — | — | — | — | — | +42.1% | — |
| microsoft/resnet-50 [resolution=224] | 128 | 2537.61 | — | — | — | — | — | — | +37.9% | — |
| microsoft/resnet-50 [resolution=256] | 1 | 290.33 | — | — | — | — | — | — | +76.3% | — |
| microsoft/resnet-50 [resolution=256] | 8 | 2290.83 | — | — | — | — | — | — | +20.9% | — |
| microsoft/resnet-50 [resolution=256] | 16 | 2414.02 | — | — | — | — | — | — | +29.1% | — |
| microsoft/resnet-50 [resolution=256] | 32 | 2200.97 | — | — | — | — | — | — | +37.4% | — |
| microsoft/resnet-50 [resolution=256] | 64 | 2119.72 | — | — | — | — | — | — | +32.7% | — |
| microsoft/resnet-50 [resolution=256] | 128 | 1971.61 | — | — | — | — | — | — | +33.9% | — |
| microsoft/resnet-50 [resolution=512] | 1 | 278.94 | — | — | — | — | — | — | +64.5% | — |
| microsoft/resnet-50 [resolution=512] | 8 | 571.29 | — | — | — | — | — | — | +32.7% | — |
| microsoft/resnet-50 [resolution=512] | 16 | 523.66 | — | — | — | — | — | — | +34.7% | — |
| microsoft/resnet-50 [resolution=512] | 32 | 493.66 | — | — | — | — | — | — | +34.5% | — |
| microsoft/resnet-50 [resolution=512] | 64 | 478.12 | — | — | — | — | — | — | +34.6% | — |
| microsoft/resnet-50 [resolution=512] | 128 | 472.02 | — | — | — | — | — | — | +33.7% | — |
| openai-community/gpt2 [max_new_tokens=128, seq_len=128] | 1 | 2.10 | — | — | — | — | — | — | +6.2% | — |
| openai-community/gpt2 [max_new_tokens=128, seq_len=128] | 8 | 16.02 | — | — | — | — | — | — | +10.8% | — |
| openai-community/gpt2 [max_new_tokens=128, seq_len=128] | 16 | 31.63 | — | — | — | — | — | — | +8.9% | — |
| openai-community/gpt2 [max_new_tokens=128, seq_len=128] | 32 | 62.71 | — | — | — | — | — | — | +4.9% | — |
| openai-community/gpt2 [max_new_tokens=128, seq_len=128] | 64 | 103.47 | — | — | — | — | — | — | -5.8% | — |
| openai-community/gpt2 [max_new_tokens=128, seq_len=128] | 128 | 113.26 | — | — | — | — | — | — | +24.2% | — |
| openai-community/gpt2 [max_new_tokens=128, seq_len=256] | 1 | 2.00 | — | — | — | — | — | — | +11.3% | — |
| openai-community/gpt2 [max_new_tokens=128, seq_len=256] | 8 | 15.47 | — | — | — | — | — | — | +14.0% | — |
| openai-community/gpt2 [max_new_tokens=128, seq_len=256] | 16 | 30.45 | — | — | — | — | — | — | +6.4% | — |
| openai-community/gpt2 [max_new_tokens=128, seq_len=256] | 32 | 59.06 | 59.00 | — | 58.98 | 0.999 | 1.000 | — | -2.5% | 0.999 |
| openai-community/gpt2 [max_new_tokens=128, seq_len=256] | 64 | 67.83 | — | — | — | — | — | — | +1.9% | — |
| openai-community/gpt2 [max_new_tokens=128, seq_len=256] | 128 | 72.80 | — | — | — | — | — | — | +14.7% | — |
| openai-community/gpt2 [max_new_tokens=128, seq_len=512] | 1 | 2.03 | — | — | — | — | — | — | — | — |
| openai-community/gpt2 [max_new_tokens=128, seq_len=512] | 8 | 15.06 | — | — | — | — | — | — | — | — |
| openai-community/gpt2 [max_new_tokens=128, seq_len=512] | 16 | 30.32 | — | — | — | — | — | — | — | — |
| openai-community/gpt2 [max_new_tokens=128, seq_len=512] | 32 | 38.17 | — | — | — | — | — | — | — | — |
| openai-community/gpt2 [max_new_tokens=128, seq_len=512] | 64 | 40.95 | — | — | — | — | — | — | — | — |
| openai-community/gpt2 [max_new_tokens=128, seq_len=512] | 128 | 42.95 | — | — | — | — | — | — | — | — |
| openai-community/gpt2 [max_new_tokens=256, seq_len=128] | 1 | 1.03 | — | — | — | — | — | — | +8.6% | — |
| openai-community/gpt2 [max_new_tokens=256, seq_len=128] | 8 | 7.88 | — | — | — | — | — | — | +12.6% | — |
| openai-community/gpt2 [max_new_tokens=256, seq_len=128] | 16 | 15.66 | — | — | — | — | — | — | +7.6% | — |
| openai-community/gpt2 [max_new_tokens=256, seq_len=128] | 32 | 31.40 | — | — | — | — | — | — | +0.6% | — |
| openai-community/gpt2 [max_new_tokens=256, seq_len=128] | 64 | 43.47 | — | — | — | — | — | — | -3.1% | — |
| openai-community/gpt2 [max_new_tokens=256, seq_len=128] | 128 | 47.19 | — | — | — | — | — | — | +17.4% | — |
| openai-community/gpt2 [max_new_tokens=256, seq_len=256] | 1 | 1.02 | — | — | — | — | — | — | +9.5% | — |
| openai-community/gpt2 [max_new_tokens=256, seq_len=256] | 8 | 7.80 | — | — | — | — | — | — | +13.1% | — |
| openai-community/gpt2 [max_new_tokens=256, seq_len=256] | 16 | 15.66 | — | — | — | — | — | — | +2.0% | — |
| openai-community/gpt2 [max_new_tokens=256, seq_len=256] | 32 | 27.78 | — | — | — | — | — | — | +2.1% | — |
| openai-community/gpt2 [max_new_tokens=256, seq_len=256] | 64 | 31.09 | — | — | — | — | — | — | +2.2% | — |
| openai-community/gpt2 [max_new_tokens=256, seq_len=256] | 128 | 33.14 | — | — | — | — | — | — | +11.2% | — |
| openai-community/gpt2 [max_new_tokens=256, seq_len=512] | 1 | 1.03 | — | — | — | — | — | — | — | — |
| openai-community/gpt2 [max_new_tokens=256, seq_len=512] | 8 | 7.71 | — | — | — | — | — | — | — | — |
| openai-community/gpt2 [max_new_tokens=256, seq_len=512] | 16 | 15.54 | — | — | — | — | — | — | — | — |
| openai-community/gpt2 [max_new_tokens=256, seq_len=512] | 32 | 18.37 | — | — | — | — | — | — | — | — |
| openai-community/gpt2 [max_new_tokens=256, seq_len=512] | 64 | 19.79 | — | — | — | — | — | — | — | — |
| openai-community/gpt2 [max_new_tokens=256, seq_len=512] | 128 | 20.76 | — | — | — | — | — | — | — | — |
| openai-community/gpt2 [max_new_tokens=512, seq_len=128] | 1 | 0.51 | — | — | — | — | — | — | — | — |
| openai-community/gpt2 [max_new_tokens=512, seq_len=128] | 8 | 3.97 | — | — | — | — | — | — | — | — |
| openai-community/gpt2 [max_new_tokens=512, seq_len=128] | 16 | 8.05 | — | — | — | — | — | — | — | — |
| openai-community/gpt2 [max_new_tokens=512, seq_len=128] | 32 | 13.44 | — | — | — | — | — | — | — | — |
| openai-community/gpt2 [max_new_tokens=512, seq_len=128] | 64 | 15.98 | — | — | — | — | — | — | — | — |
| openai-community/gpt2 [max_new_tokens=512, seq_len=128] | 128 | 17.03 | — | — | — | — | — | — | — | — |
| openai-community/gpt2 [max_new_tokens=512, seq_len=256] | 1 | 0.51 | — | — | — | — | — | — | — | — |
| openai-community/gpt2 [max_new_tokens=512, seq_len=256] | 8 | 3.91 | — | — | — | — | — | — | — | — |
| openai-community/gpt2 [max_new_tokens=512, seq_len=256] | 16 | 7.94 | — | — | — | — | — | — | — | — |
| openai-community/gpt2 [max_new_tokens=512, seq_len=256] | 32 | 11.34 | — | — | — | — | — | — | — | — |
| openai-community/gpt2 [max_new_tokens=512, seq_len=256] | 64 | 12.43 | — | — | — | — | — | — | — | — |
| openai-community/gpt2 [max_new_tokens=512, seq_len=256] | 128 | 13.14 | — | — | — | — | — | — | — | — |
| openai-community/gpt2 [max_new_tokens=512, seq_len=512] | 1 | 0.51 | — | — | — | — | — | — | — | — |
| openai-community/gpt2 [max_new_tokens=512, seq_len=512] | 8 | 3.91 | — | — | — | — | — | — | — | — |
| openai-community/gpt2 [max_new_tokens=512, seq_len=512] | 16 | 7.13 | — | — | — | — | — | — | — | — |
| openai-community/gpt2 [max_new_tokens=512, seq_len=512] | 32 | 8.01 | — | — | — | — | — | — | — | — |
| openai-community/gpt2 [max_new_tokens=512, seq_len=512] | 64 | 8.63 | — | — | — | — | — | — | — | — |
| openai-community/gpt2 [max_new_tokens=512, seq_len=512] | 128 | 9.03 | — | — | — | — | — | — | — | — |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=128] | 1 | 1.21 | — | — | — | — | — | — | +10.4% | — |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=128] | 8 | 9.15 | — | — | — | — | — | — | +6.1% | — |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=128] | 16 | 17.98 | — | — | — | — | — | — | -0.3% | — |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=128] | 32 | 34.72 | — | — | — | — | — | — | -8.9% | — |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=128] | 64 | 40.91 | — | — | — | — | — | — | +18.3% | — |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=128] | 128 | 45.04 | — | — | — | — | — | — | +22.9% | — |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=256] | 1 | 1.15 | — | — | — | — | — | — | +16.7% | — |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=256] | 8 | 8.83 | — | — | — | — | — | — | +5.9% | — |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=256] | 16 | 17.58 | — | — | — | — | — | — | -1.0% | — |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=256] | 32 | 24.38 | 24.24 | — | 24.22 | 0.994 | 0.999 | — | +2.3% | 0.993 |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=256] | 64 | 26.67 | — | — | — | — | — | — | +11.4% | — |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=256] | 128 | 28.58 | — | — | — | — | — | — | +14.9% | — |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=512] | 1 | 1.18 | — | — | — | — | — | — | — | — |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=512] | 8 | 8.89 | — | — | — | — | — | — | — | — |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=512] | 16 | 13.62 | — | — | — | — | — | — | — | — |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=512] | 32 | 14.89 | — | — | — | — | — | — | — | — |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=512] | 64 | 15.92 | — | — | — | — | — | — | — | — |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=512] | 128 | 16.60 | — | — | — | — | — | — | — | — |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=128] | 1 | 0.59 | — | — | — | — | — | — | +12.6% | — |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=128] | 8 | 4.53 | — | — | — | — | — | — | +5.3% | — |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=128] | 16 | 9.06 | — | — | — | — | — | — | -1.3% | — |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=128] | 32 | 14.97 | — | — | — | — | — | — | -3.8% | — |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=128] | 64 | 17.04 | — | — | — | — | — | — | +13.2% | — |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=128] | 128 | 18.49 | — | — | — | — | — | — | +17.7% | — |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=256] | 1 | 0.58 | — | — | — | — | — | — | +14.9% | — |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=256] | 8 | 4.36 | — | — | — | — | — | — | +5.5% | — |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=256] | 16 | 8.90 | — | — | — | — | — | — | -1.2% | — |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=256] | 32 | 11.04 | — | — | — | — | — | — | +7.1% | — |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=256] | 64 | 12.08 | — | — | — | — | — | — | +8.7% | — |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=256] | 128 | 12.82 | — | — | — | — | — | — | +12.8% | — |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=512] | 1 | 0.59 | — | — | — | — | — | — | — | — |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=512] | 8 | 4.51 | — | — | — | — | — | — | — | — |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=512] | 16 | 6.51 | — | — | — | — | — | — | — | — |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=512] | 32 | 7.13 | — | — | — | — | — | — | — | — |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=512] | 64 | 7.62 | — | — | — | — | — | — | — | — |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=512] | 128 | 7.96 | — | — | — | — | — | — | — | — |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=128] | 1 | 0.29 | — | — | — | — | — | — | — | — |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=128] | 8 | 2.28 | — | — | — | — | — | — | — | — |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=128] | 16 | 4.27 | — | — | — | — | — | — | — | — |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=128] | 32 | 5.60 | — | — | — | — | — | — | — | — |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=128] | 64 | 6.18 | — | — | — | — | — | — | — | — |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=128] | 128 | 6.58 | — | — | — | — | — | — | — | — |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=256] | 1 | 0.29 | — | — | — | — | — | — | — | — |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=256] | 8 | 2.30 | — | — | — | — | — | — | — | — |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=256] | 16 | 3.85 | — | — | — | — | — | — | — | — |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=256] | 32 | 4.44 | — | — | — | — | — | — | — | — |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=256] | 64 | 4.79 | — | — | — | — | — | — | — | — |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=256] | 128 | 5.05 | — | — | — | — | — | — | — | — |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=512] | 1 | 0.29 | — | — | — | — | — | — | — | — |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=512] | 8 | 2.25 | — | — | — | — | — | — | — | — |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=512] | 16 | 2.86 | — | — | — | — | — | — | — | — |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=512] | 32 | 3.11 | — | — | — | — | — | — | — | — |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=512] | 64 | 3.32 | — | — | — | — | — | — | — | — |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=512] | 128 | 3.45 | — | — | — | — | — | — | — | — |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=128] | 1 | 0.62 | — | — | — | — | — | — | -10.2% | — |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=128] | 8 | 4.84 | — | — | — | — | — | — | -7.9% | — |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=128] | 16 | 7.99 | — | — | — | — | — | — | +4.9% | — |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=128] | 32 | 11.13 | — | — | — | — | — | — | +21.0% | — |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=128] | 64 | 13.03 | — | — | — | — | — | — | +35.9% | — |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=128] | 128 | 14.38 | — | — | — | — | — | — | +23.6% | — |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=256] | 1 | 0.59 | — | — | — | — | — | — | -5.8% | — |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=256] | 8 | 4.53 | — | — | — | — | — | — | -2.3% | — |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=256] | 16 | 6.08 | — | — | — | — | — | — | +21.7% | — |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=256] | 32 | 7.70 | 7.68 | — | 7.69 | 0.998 | 1.001 | — | +15.5% | 0.999 |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=256] | 64 | 8.55 | — | — | — | — | — | — | +20.6% | — |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=512] | 1 | 0.61 | — | — | — | — | — | — | — | — |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=512] | 8 | 3.32 | — | — | — | — | — | — | — | — |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=512] | 16 | 4.04 | — | — | — | — | — | — | — | — |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=512] | 32 | 4.75 | — | — | — | — | — | — | — | — |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=128] | 1 | 0.31 | — | — | — | — | — | — | -9.1% | — |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=128] | 8 | 2.38 | — | — | — | — | — | — | -6.0% | — |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=128] | 16 | 3.59 | — | — | — | — | — | — | +12.5% | — |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=128] | 32 | 4.78 | — | — | — | — | — | — | +16.5% | — |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=128] | 64 | 5.47 | — | — | — | — | — | — | +25.5% | — |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=256] | 1 | 0.30 | — | — | — | — | — | — | -7.4% | — |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=256] | 8 | 2.15 | — | — | — | — | — | — | +4.3% | — |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=256] | 16 | 2.82 | — | — | — | — | — | — | +29.3% | — |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=256] | 32 | 3.53 | — | — | — | — | — | — | +13.0% | — |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=256] | 64 | 3.88 | — | — | — | — | — | — | +16.2% | — |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=512] | 1 | 0.30 | — | — | — | — | — | — | — | — |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=512] | 8 | 1.61 | — | — | — | — | — | — | — | — |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=512] | 16 | 1.96 | — | — | — | — | — | — | — | — |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=512] | 32 | 2.30 | — | — | — | — | — | — | — | — |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=128] | 1 | 0.15 | — | — | — | — | — | — | — | — |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=128] | 8 | 1.06 | — | — | — | — | — | — | — | — |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=128] | 16 | 1.43 | — | — | — | — | — | — | — | — |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=128] | 32 | 1.81 | — | — | — | — | — | — | — | — |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=128] | 64 | 2.00 | — | — | — | — | — | — | — | — |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=256] | 1 | 0.15 | — | — | — | — | — | — | — | — |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=256] | 8 | 0.94 | — | — | — | — | — | — | — | — |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=256] | 16 | 1.18 | — | — | — | — | — | — | — | — |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=256] | 32 | 1.43 | — | — | — | — | — | — | — | — |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=512] | 1 | 0.15 | — | — | — | — | — | — | — | — |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=512] | 8 | 0.73 | — | — | — | — | — | — | — | — |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=512] | 16 | 0.87 | — | — | — | — | — | — | — | — |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=512] | 32 | 1.01 | — | — | — | — | — | — | — | — |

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
  - google-t5/t5-3b batch=128: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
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
  - google/vit-large-patch16-224 batch=1: Eager P90 for this target has no E2E calibration data yet (identity factor); use predicted_median_ms.
  - google/vit-large-patch16-224 batch=8: Eager P90 for this target has no E2E calibration data yet (identity factor); use predicted_median_ms.
  - google/vit-large-patch16-224 batch=16: Eager P90 for this target has no E2E calibration data yet (identity factor); use predicted_median_ms.
  - google/vit-large-patch16-224 batch=32: Eager P90 for this target has no E2E calibration data yet (identity factor); use predicted_median_ms.
  - google/vit-large-patch16-224 batch=64: Eager P90 for this target has no E2E calibration data yet (identity factor); use predicted_median_ms.
  - google/vit-large-patch16-224 batch=128: Eager P90 for this target has no E2E calibration data yet (identity factor); use predicted_median_ms.
  - microsoft/resnet-18 batch=1: resolution differs from the validated value 224
  - microsoft/resnet-18 batch=1: Eager P90 for this target has no E2E calibration data yet (identity factor); use predicted_median_ms.
  - microsoft/resnet-18 batch=8: resolution differs from the validated value 224
  - microsoft/resnet-18 batch=8: Eager P90 for this target has no E2E calibration data yet (identity factor); use predicted_median_ms.
  - microsoft/resnet-18 batch=16: resolution differs from the validated value 224
  - microsoft/resnet-18 batch=16: Eager P90 for this target has no E2E calibration data yet (identity factor); use predicted_median_ms.
  - microsoft/resnet-18 batch=32: resolution differs from the validated value 224
  - microsoft/resnet-18 batch=32: Eager P90 for this target has no E2E calibration data yet (identity factor); use predicted_median_ms.
  - microsoft/resnet-18 batch=64: resolution differs from the validated value 224
  - microsoft/resnet-18 batch=64: Eager P90 for this target has no E2E calibration data yet (identity factor); use predicted_median_ms.
  - microsoft/resnet-18 batch=128: resolution differs from the validated value 224
  - microsoft/resnet-18 batch=128: Eager P90 for this target has no E2E calibration data yet (identity factor); use predicted_median_ms.
  - microsoft/resnet-18 batch=1: Eager P90 for this target has no E2E calibration data yet (identity factor); use predicted_median_ms.
  - microsoft/resnet-18 batch=8: Eager P90 for this target has no E2E calibration data yet (identity factor); use predicted_median_ms.
  - microsoft/resnet-18 batch=16: Eager P90 for this target has no E2E calibration data yet (identity factor); use predicted_median_ms.
  - microsoft/resnet-18 batch=32: Eager P90 for this target has no E2E calibration data yet (identity factor); use predicted_median_ms.
  - microsoft/resnet-18 batch=64: Eager P90 for this target has no E2E calibration data yet (identity factor); use predicted_median_ms.
  - microsoft/resnet-18 batch=128: Eager P90 for this target has no E2E calibration data yet (identity factor); use predicted_median_ms.
  - microsoft/resnet-18 batch=1: resolution differs from the validated value 224
  - microsoft/resnet-18 batch=1: Eager P90 for this target has no E2E calibration data yet (identity factor); use predicted_median_ms.
  - microsoft/resnet-18 batch=8: resolution differs from the validated value 224
  - microsoft/resnet-18 batch=8: Eager P90 for this target has no E2E calibration data yet (identity factor); use predicted_median_ms.
  - microsoft/resnet-18 batch=16: resolution differs from the validated value 224
  - microsoft/resnet-18 batch=16: Eager P90 for this target has no E2E calibration data yet (identity factor); use predicted_median_ms.
  - microsoft/resnet-18 batch=32: resolution differs from the validated value 224
  - microsoft/resnet-18 batch=32: Eager P90 for this target has no E2E calibration data yet (identity factor); use predicted_median_ms.
  - microsoft/resnet-18 batch=64: resolution differs from the validated value 224
  - microsoft/resnet-18 batch=64: Eager P90 for this target has no E2E calibration data yet (identity factor); use predicted_median_ms.
  - microsoft/resnet-18 batch=128: resolution differs from the validated value 224
  - microsoft/resnet-18 batch=128: Eager P90 for this target has no E2E calibration data yet (identity factor); use predicted_median_ms.
  - microsoft/resnet-18 batch=1: resolution differs from the validated value 224
  - microsoft/resnet-18 batch=1: Eager P90 for this target has no E2E calibration data yet (identity factor); use predicted_median_ms.
  - microsoft/resnet-18 batch=8: resolution differs from the validated value 224
  - microsoft/resnet-18 batch=8: Eager P90 for this target has no E2E calibration data yet (identity factor); use predicted_median_ms.
  - microsoft/resnet-18 batch=16: resolution differs from the validated value 224
  - microsoft/resnet-18 batch=16: Eager P90 for this target has no E2E calibration data yet (identity factor); use predicted_median_ms.
  - microsoft/resnet-18 batch=32: resolution differs from the validated value 224
  - microsoft/resnet-18 batch=32: Eager P90 for this target has no E2E calibration data yet (identity factor); use predicted_median_ms.
  - microsoft/resnet-18 batch=64: resolution differs from the validated value 224
  - microsoft/resnet-18 batch=64: Eager P90 for this target has no E2E calibration data yet (identity factor); use predicted_median_ms.
  - microsoft/resnet-18 batch=128: resolution differs from the validated value 224
  - microsoft/resnet-18 batch=128: Eager P90 for this target has no E2E calibration data yet (identity factor); use predicted_median_ms.
  - microsoft/resnet-50 batch=1: resolution differs from the validated value 224
  - microsoft/resnet-50 batch=1: Eager P90 for this target has no E2E calibration data yet (identity factor); use predicted_median_ms.
  - microsoft/resnet-50 batch=8: resolution differs from the validated value 224
  - microsoft/resnet-50 batch=8: Eager P90 for this target has no E2E calibration data yet (identity factor); use predicted_median_ms.
  - microsoft/resnet-50 batch=16: resolution differs from the validated value 224
  - microsoft/resnet-50 batch=16: Eager P90 for this target has no E2E calibration data yet (identity factor); use predicted_median_ms.
  - microsoft/resnet-50 batch=32: resolution differs from the validated value 224
  - microsoft/resnet-50 batch=32: Eager P90 for this target has no E2E calibration data yet (identity factor); use predicted_median_ms.
  - microsoft/resnet-50 batch=64: resolution differs from the validated value 224
  - microsoft/resnet-50 batch=64: Eager P90 for this target has no E2E calibration data yet (identity factor); use predicted_median_ms.
  - microsoft/resnet-50 batch=128: resolution differs from the validated value 224
  - microsoft/resnet-50 batch=128: Eager P90 for this target has no E2E calibration data yet (identity factor); use predicted_median_ms.
  - microsoft/resnet-50 batch=1: Eager P90 for this target has no E2E calibration data yet (identity factor); use predicted_median_ms.
  - microsoft/resnet-50 batch=8: Eager P90 for this target has no E2E calibration data yet (identity factor); use predicted_median_ms.
  - microsoft/resnet-50 batch=16: Eager P90 for this target has no E2E calibration data yet (identity factor); use predicted_median_ms.
  - microsoft/resnet-50 batch=32: Eager P90 for this target has no E2E calibration data yet (identity factor); use predicted_median_ms.
  - microsoft/resnet-50 batch=64: Eager P90 for this target has no E2E calibration data yet (identity factor); use predicted_median_ms.
  - microsoft/resnet-50 batch=128: Eager P90 for this target has no E2E calibration data yet (identity factor); use predicted_median_ms.
  - microsoft/resnet-50 batch=1: resolution differs from the validated value 224
  - microsoft/resnet-50 batch=1: Eager P90 for this target has no E2E calibration data yet (identity factor); use predicted_median_ms.
  - microsoft/resnet-50 batch=8: resolution differs from the validated value 224
  - microsoft/resnet-50 batch=8: Eager P90 for this target has no E2E calibration data yet (identity factor); use predicted_median_ms.
  - microsoft/resnet-50 batch=16: resolution differs from the validated value 224
  - microsoft/resnet-50 batch=16: Eager P90 for this target has no E2E calibration data yet (identity factor); use predicted_median_ms.
  - microsoft/resnet-50 batch=32: resolution differs from the validated value 224
  - microsoft/resnet-50 batch=32: Eager P90 for this target has no E2E calibration data yet (identity factor); use predicted_median_ms.
  - microsoft/resnet-50 batch=64: resolution differs from the validated value 224
  - microsoft/resnet-50 batch=64: Eager P90 for this target has no E2E calibration data yet (identity factor); use predicted_median_ms.
  - microsoft/resnet-50 batch=128: resolution differs from the validated value 224
  - microsoft/resnet-50 batch=128: Eager P90 for this target has no E2E calibration data yet (identity factor); use predicted_median_ms.
  - microsoft/resnet-50 batch=1: resolution differs from the validated value 224
  - microsoft/resnet-50 batch=1: Eager P90 for this target has no E2E calibration data yet (identity factor); use predicted_median_ms.
  - microsoft/resnet-50 batch=8: resolution differs from the validated value 224
  - microsoft/resnet-50 batch=8: Eager P90 for this target has no E2E calibration data yet (identity factor); use predicted_median_ms.
  - microsoft/resnet-50 batch=16: resolution differs from the validated value 224
  - microsoft/resnet-50 batch=16: Eager P90 for this target has no E2E calibration data yet (identity factor); use predicted_median_ms.
  - microsoft/resnet-50 batch=32: resolution differs from the validated value 224
  - microsoft/resnet-50 batch=32: Eager P90 for this target has no E2E calibration data yet (identity factor); use predicted_median_ms.
  - microsoft/resnet-50 batch=64: resolution differs from the validated value 224
  - microsoft/resnet-50 batch=64: Eager P90 for this target has no E2E calibration data yet (identity factor); use predicted_median_ms.
  - microsoft/resnet-50 batch=128: resolution differs from the validated value 224
  - microsoft/resnet-50 batch=128: Eager P90 for this target has no E2E calibration data yet (identity factor); use predicted_median_ms.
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
  - openai-community/gpt2 batch=1: Eager P90 for this target has no E2E calibration data yet (identity factor); use predicted_median_ms.
  - openai-community/gpt2 batch=8: Generate graph extraction failed; only Prefill latency is predicted (Decode and max_new_tokens are not reflected).
  - openai-community/gpt2 batch=8: decoder_llm predicts prompt processing plus an LM head over only the final hidden-state position; autoregressive decode repetition is not included
  - openai-community/gpt2 batch=8: Eager P90 for this target has no E2E calibration data yet (identity factor); use predicted_median_ms.
  - openai-community/gpt2 batch=16: Generate graph extraction failed; only Prefill latency is predicted (Decode and max_new_tokens are not reflected).
  - openai-community/gpt2 batch=16: decoder_llm predicts prompt processing plus an LM head over only the final hidden-state position; autoregressive decode repetition is not included
  - openai-community/gpt2 batch=16: Eager P90 for this target has no E2E calibration data yet (identity factor); use predicted_median_ms.
  - openai-community/gpt2 batch=32: Generate graph extraction failed; only Prefill latency is predicted (Decode and max_new_tokens are not reflected).
  - openai-community/gpt2 batch=32: decoder_llm predicts prompt processing plus an LM head over only the final hidden-state position; autoregressive decode repetition is not included
  - openai-community/gpt2 batch=32: Eager P90 for this target has no E2E calibration data yet (identity factor); use predicted_median_ms.
  - openai-community/gpt2 batch=64: Generate graph extraction failed; only Prefill latency is predicted (Decode and max_new_tokens are not reflected).
  - openai-community/gpt2 batch=64: decoder_llm predicts prompt processing plus an LM head over only the final hidden-state position; autoregressive decode repetition is not included
  - openai-community/gpt2 batch=64: Eager P90 for this target has no E2E calibration data yet (identity factor); use predicted_median_ms.
  - openai-community/gpt2 batch=128: Generate graph extraction failed; only Prefill latency is predicted (Decode and max_new_tokens are not reflected).
  - openai-community/gpt2 batch=128: decoder_llm predicts prompt processing plus an LM head over only the final hidden-state position; autoregressive decode repetition is not included
  - openai-community/gpt2 batch=128: Eager P90 for this target has no E2E calibration data yet (identity factor); use predicted_median_ms.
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
  - openai-community/gpt2 batch=1: Eager P90 for this target has no E2E calibration data yet (identity factor); use predicted_median_ms.
  - openai-community/gpt2 batch=8: Generate graph extraction failed; only Prefill latency is predicted (Decode and max_new_tokens are not reflected).
  - openai-community/gpt2 batch=8: decoder_llm predicts prompt processing plus an LM head over only the final hidden-state position; autoregressive decode repetition is not included
  - openai-community/gpt2 batch=8: Eager P90 for this target has no E2E calibration data yet (identity factor); use predicted_median_ms.
  - openai-community/gpt2 batch=16: Generate graph extraction failed; only Prefill latency is predicted (Decode and max_new_tokens are not reflected).
  - openai-community/gpt2 batch=16: decoder_llm predicts prompt processing plus an LM head over only the final hidden-state position; autoregressive decode repetition is not included
  - openai-community/gpt2 batch=16: Eager P90 for this target has no E2E calibration data yet (identity factor); use predicted_median_ms.
  - openai-community/gpt2 batch=32: Generate graph extraction failed; only Prefill latency is predicted (Decode and max_new_tokens are not reflected).
  - openai-community/gpt2 batch=32: decoder_llm predicts prompt processing plus an LM head over only the final hidden-state position; autoregressive decode repetition is not included
  - openai-community/gpt2 batch=32: Eager P90 for this target has no E2E calibration data yet (identity factor); use predicted_median_ms.
  - openai-community/gpt2 batch=64: Generate graph extraction failed; only Prefill latency is predicted (Decode and max_new_tokens are not reflected).
  - openai-community/gpt2 batch=64: decoder_llm predicts prompt processing plus an LM head over only the final hidden-state position; autoregressive decode repetition is not included
  - openai-community/gpt2 batch=64: Eager P90 for this target has no E2E calibration data yet (identity factor); use predicted_median_ms.
  - openai-community/gpt2 batch=128: Generate graph extraction failed; only Prefill latency is predicted (Decode and max_new_tokens are not reflected).
  - openai-community/gpt2 batch=128: decoder_llm predicts prompt processing plus an LM head over only the final hidden-state position; autoregressive decode repetition is not included
  - openai-community/gpt2 batch=128: Eager P90 for this target has no E2E calibration data yet (identity factor); use predicted_median_ms.
  - openai-community/gpt2 batch=1: Generate graph extraction failed; only Prefill latency is predicted (Decode and max_new_tokens are not reflected).
  - openai-community/gpt2 batch=1: decoder_llm predicts prompt processing plus an LM head over only the final hidden-state position; autoregressive decode repetition is not included
  - openai-community/gpt2 batch=1: Eager P90 for this target has no E2E calibration data yet (identity factor); use predicted_median_ms.
  - openai-community/gpt2 batch=8: Generate graph extraction failed; only Prefill latency is predicted (Decode and max_new_tokens are not reflected).
  - openai-community/gpt2 batch=8: decoder_llm predicts prompt processing plus an LM head over only the final hidden-state position; autoregressive decode repetition is not included
  - openai-community/gpt2 batch=8: Eager P90 for this target has no E2E calibration data yet (identity factor); use predicted_median_ms.
  - openai-community/gpt2 batch=16: Generate graph extraction failed; only Prefill latency is predicted (Decode and max_new_tokens are not reflected).
  - openai-community/gpt2 batch=16: decoder_llm predicts prompt processing plus an LM head over only the final hidden-state position; autoregressive decode repetition is not included
  - openai-community/gpt2 batch=16: Eager P90 for this target has no E2E calibration data yet (identity factor); use predicted_median_ms.
  - openai-community/gpt2 batch=32: Generate graph extraction failed; only Prefill latency is predicted (Decode and max_new_tokens are not reflected).
  - openai-community/gpt2 batch=32: decoder_llm predicts prompt processing plus an LM head over only the final hidden-state position; autoregressive decode repetition is not included
  - openai-community/gpt2 batch=32: Eager P90 for this target has no E2E calibration data yet (identity factor); use predicted_median_ms.
  - openai-community/gpt2 batch=64: Generate graph extraction failed; only Prefill latency is predicted (Decode and max_new_tokens are not reflected).
  - openai-community/gpt2 batch=64: decoder_llm predicts prompt processing plus an LM head over only the final hidden-state position; autoregressive decode repetition is not included
  - openai-community/gpt2 batch=64: Eager P90 for this target has no E2E calibration data yet (identity factor); use predicted_median_ms.
  - openai-community/gpt2 batch=128: Generate graph extraction failed; only Prefill latency is predicted (Decode and max_new_tokens are not reflected).
  - openai-community/gpt2 batch=128: decoder_llm predicts prompt processing plus an LM head over only the final hidden-state position; autoregressive decode repetition is not included
  - openai-community/gpt2 batch=128: Eager P90 for this target has no E2E calibration data yet (identity factor); use predicted_median_ms.
  - openai-community/gpt2 batch=1: Generate graph extraction failed; only Prefill latency is predicted (Decode and max_new_tokens are not reflected).
  - openai-community/gpt2 batch=1: decoder_llm predicts prompt processing plus an LM head over only the final hidden-state position; autoregressive decode repetition is not included
  - openai-community/gpt2 batch=1: Eager P90 for this target has no E2E calibration data yet (identity factor); use predicted_median_ms.
  - openai-community/gpt2 batch=8: Generate graph extraction failed; only Prefill latency is predicted (Decode and max_new_tokens are not reflected).
  - openai-community/gpt2 batch=8: decoder_llm predicts prompt processing plus an LM head over only the final hidden-state position; autoregressive decode repetition is not included
  - openai-community/gpt2 batch=8: Eager P90 for this target has no E2E calibration data yet (identity factor); use predicted_median_ms.
  - openai-community/gpt2 batch=16: Generate graph extraction failed; only Prefill latency is predicted (Decode and max_new_tokens are not reflected).
  - openai-community/gpt2 batch=16: decoder_llm predicts prompt processing plus an LM head over only the final hidden-state position; autoregressive decode repetition is not included
  - openai-community/gpt2 batch=16: Eager P90 for this target has no E2E calibration data yet (identity factor); use predicted_median_ms.
  - openai-community/gpt2 batch=32: Generate graph extraction failed; only Prefill latency is predicted (Decode and max_new_tokens are not reflected).
  - openai-community/gpt2 batch=32: decoder_llm predicts prompt processing plus an LM head over only the final hidden-state position; autoregressive decode repetition is not included
  - openai-community/gpt2 batch=32: Eager P90 for this target has no E2E calibration data yet (identity factor); use predicted_median_ms.
  - openai-community/gpt2 batch=64: Generate graph extraction failed; only Prefill latency is predicted (Decode and max_new_tokens are not reflected).
  - openai-community/gpt2 batch=64: decoder_llm predicts prompt processing plus an LM head over only the final hidden-state position; autoregressive decode repetition is not included
  - openai-community/gpt2 batch=64: Eager P90 for this target has no E2E calibration data yet (identity factor); use predicted_median_ms.
  - openai-community/gpt2 batch=128: Generate graph extraction failed; only Prefill latency is predicted (Decode and max_new_tokens are not reflected).
  - openai-community/gpt2 batch=128: decoder_llm predicts prompt processing plus an LM head over only the final hidden-state position; autoregressive decode repetition is not included
  - openai-community/gpt2 batch=128: Eager P90 for this target has no E2E calibration data yet (identity factor); use predicted_median_ms.
  - openai-community/gpt2 batch=1: Generate graph extraction failed; only Prefill latency is predicted (Decode and max_new_tokens are not reflected).
  - openai-community/gpt2 batch=1: decoder_llm predicts prompt processing plus an LM head over only the final hidden-state position; autoregressive decode repetition is not included
  - openai-community/gpt2 batch=1: Eager P90 for this target has no E2E calibration data yet (identity factor); use predicted_median_ms.
  - openai-community/gpt2 batch=8: Generate graph extraction failed; only Prefill latency is predicted (Decode and max_new_tokens are not reflected).
  - openai-community/gpt2 batch=8: decoder_llm predicts prompt processing plus an LM head over only the final hidden-state position; autoregressive decode repetition is not included
  - openai-community/gpt2 batch=8: Eager P90 for this target has no E2E calibration data yet (identity factor); use predicted_median_ms.
  - openai-community/gpt2 batch=16: Generate graph extraction failed; only Prefill latency is predicted (Decode and max_new_tokens are not reflected).
  - openai-community/gpt2 batch=16: decoder_llm predicts prompt processing plus an LM head over only the final hidden-state position; autoregressive decode repetition is not included
  - openai-community/gpt2 batch=16: Eager P90 for this target has no E2E calibration data yet (identity factor); use predicted_median_ms.
  - openai-community/gpt2 batch=32: Generate graph extraction failed; only Prefill latency is predicted (Decode and max_new_tokens are not reflected).
  - openai-community/gpt2 batch=32: decoder_llm predicts prompt processing plus an LM head over only the final hidden-state position; autoregressive decode repetition is not included
  - openai-community/gpt2 batch=32: Eager P90 for this target has no E2E calibration data yet (identity factor); use predicted_median_ms.
  - openai-community/gpt2 batch=64: Generate graph extraction failed; only Prefill latency is predicted (Decode and max_new_tokens are not reflected).
  - openai-community/gpt2 batch=64: decoder_llm predicts prompt processing plus an LM head over only the final hidden-state position; autoregressive decode repetition is not included
  - openai-community/gpt2 batch=64: Eager P90 for this target has no E2E calibration data yet (identity factor); use predicted_median_ms.
  - openai-community/gpt2 batch=128: Generate graph extraction failed; only Prefill latency is predicted (Decode and max_new_tokens are not reflected).
  - openai-community/gpt2 batch=128: decoder_llm predicts prompt processing plus an LM head over only the final hidden-state position; autoregressive decode repetition is not included
  - openai-community/gpt2 batch=128: Eager P90 for this target has no E2E calibration data yet (identity factor); use predicted_median_ms.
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
  - openai-community/gpt2-medium batch=1: Eager P90 for this target has no E2E calibration data yet (identity factor); use predicted_median_ms.
  - openai-community/gpt2-medium batch=8: Generate graph extraction failed; only Prefill latency is predicted (Decode and max_new_tokens are not reflected).
  - openai-community/gpt2-medium batch=8: decoder_llm predicts prompt processing plus an LM head over only the final hidden-state position; autoregressive decode repetition is not included
  - openai-community/gpt2-medium batch=8: Eager P90 for this target has no E2E calibration data yet (identity factor); use predicted_median_ms.
  - openai-community/gpt2-medium batch=16: Generate graph extraction failed; only Prefill latency is predicted (Decode and max_new_tokens are not reflected).
  - openai-community/gpt2-medium batch=16: decoder_llm predicts prompt processing plus an LM head over only the final hidden-state position; autoregressive decode repetition is not included
  - openai-community/gpt2-medium batch=16: Eager P90 for this target has no E2E calibration data yet (identity factor); use predicted_median_ms.
  - openai-community/gpt2-medium batch=32: Generate graph extraction failed; only Prefill latency is predicted (Decode and max_new_tokens are not reflected).
  - openai-community/gpt2-medium batch=32: decoder_llm predicts prompt processing plus an LM head over only the final hidden-state position; autoregressive decode repetition is not included
  - openai-community/gpt2-medium batch=32: Eager P90 for this target has no E2E calibration data yet (identity factor); use predicted_median_ms.
  - openai-community/gpt2-medium batch=64: Generate graph extraction failed; only Prefill latency is predicted (Decode and max_new_tokens are not reflected).
  - openai-community/gpt2-medium batch=64: decoder_llm predicts prompt processing plus an LM head over only the final hidden-state position; autoregressive decode repetition is not included
  - openai-community/gpt2-medium batch=64: Eager P90 for this target has no E2E calibration data yet (identity factor); use predicted_median_ms.
  - openai-community/gpt2-medium batch=128: Generate graph extraction failed; only Prefill latency is predicted (Decode and max_new_tokens are not reflected).
  - openai-community/gpt2-medium batch=128: decoder_llm predicts prompt processing plus an LM head over only the final hidden-state position; autoregressive decode repetition is not included
  - openai-community/gpt2-medium batch=128: Eager P90 for this target has no E2E calibration data yet (identity factor); use predicted_median_ms.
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
  - openai-community/gpt2-medium batch=1: Eager P90 for this target has no E2E calibration data yet (identity factor); use predicted_median_ms.
  - openai-community/gpt2-medium batch=8: Generate graph extraction failed; only Prefill latency is predicted (Decode and max_new_tokens are not reflected).
  - openai-community/gpt2-medium batch=8: decoder_llm predicts prompt processing plus an LM head over only the final hidden-state position; autoregressive decode repetition is not included
  - openai-community/gpt2-medium batch=8: Eager P90 for this target has no E2E calibration data yet (identity factor); use predicted_median_ms.
  - openai-community/gpt2-medium batch=16: Generate graph extraction failed; only Prefill latency is predicted (Decode and max_new_tokens are not reflected).
  - openai-community/gpt2-medium batch=16: decoder_llm predicts prompt processing plus an LM head over only the final hidden-state position; autoregressive decode repetition is not included
  - openai-community/gpt2-medium batch=16: Eager P90 for this target has no E2E calibration data yet (identity factor); use predicted_median_ms.
  - openai-community/gpt2-medium batch=32: Generate graph extraction failed; only Prefill latency is predicted (Decode and max_new_tokens are not reflected).
  - openai-community/gpt2-medium batch=32: decoder_llm predicts prompt processing plus an LM head over only the final hidden-state position; autoregressive decode repetition is not included
  - openai-community/gpt2-medium batch=32: Eager P90 for this target has no E2E calibration data yet (identity factor); use predicted_median_ms.
  - openai-community/gpt2-medium batch=64: Generate graph extraction failed; only Prefill latency is predicted (Decode and max_new_tokens are not reflected).
  - openai-community/gpt2-medium batch=64: decoder_llm predicts prompt processing plus an LM head over only the final hidden-state position; autoregressive decode repetition is not included
  - openai-community/gpt2-medium batch=64: Eager P90 for this target has no E2E calibration data yet (identity factor); use predicted_median_ms.
  - openai-community/gpt2-medium batch=128: Generate graph extraction failed; only Prefill latency is predicted (Decode and max_new_tokens are not reflected).
  - openai-community/gpt2-medium batch=128: decoder_llm predicts prompt processing plus an LM head over only the final hidden-state position; autoregressive decode repetition is not included
  - openai-community/gpt2-medium batch=128: Eager P90 for this target has no E2E calibration data yet (identity factor); use predicted_median_ms.
  - openai-community/gpt2-medium batch=1: Generate graph extraction failed; only Prefill latency is predicted (Decode and max_new_tokens are not reflected).
  - openai-community/gpt2-medium batch=1: decoder_llm predicts prompt processing plus an LM head over only the final hidden-state position; autoregressive decode repetition is not included
  - openai-community/gpt2-medium batch=1: Eager P90 for this target has no E2E calibration data yet (identity factor); use predicted_median_ms.
  - openai-community/gpt2-medium batch=8: Generate graph extraction failed; only Prefill latency is predicted (Decode and max_new_tokens are not reflected).
  - openai-community/gpt2-medium batch=8: decoder_llm predicts prompt processing plus an LM head over only the final hidden-state position; autoregressive decode repetition is not included
  - openai-community/gpt2-medium batch=8: Eager P90 for this target has no E2E calibration data yet (identity factor); use predicted_median_ms.
  - openai-community/gpt2-medium batch=16: Generate graph extraction failed; only Prefill latency is predicted (Decode and max_new_tokens are not reflected).
  - openai-community/gpt2-medium batch=16: decoder_llm predicts prompt processing plus an LM head over only the final hidden-state position; autoregressive decode repetition is not included
  - openai-community/gpt2-medium batch=16: Eager P90 for this target has no E2E calibration data yet (identity factor); use predicted_median_ms.
  - openai-community/gpt2-medium batch=32: Generate graph extraction failed; only Prefill latency is predicted (Decode and max_new_tokens are not reflected).
  - openai-community/gpt2-medium batch=32: decoder_llm predicts prompt processing plus an LM head over only the final hidden-state position; autoregressive decode repetition is not included
  - openai-community/gpt2-medium batch=32: Eager P90 for this target has no E2E calibration data yet (identity factor); use predicted_median_ms.
  - openai-community/gpt2-medium batch=64: Generate graph extraction failed; only Prefill latency is predicted (Decode and max_new_tokens are not reflected).
  - openai-community/gpt2-medium batch=64: decoder_llm predicts prompt processing plus an LM head over only the final hidden-state position; autoregressive decode repetition is not included
  - openai-community/gpt2-medium batch=64: Eager P90 for this target has no E2E calibration data yet (identity factor); use predicted_median_ms.
  - openai-community/gpt2-medium batch=128: Generate graph extraction failed; only Prefill latency is predicted (Decode and max_new_tokens are not reflected).
  - openai-community/gpt2-medium batch=128: decoder_llm predicts prompt processing plus an LM head over only the final hidden-state position; autoregressive decode repetition is not included
  - openai-community/gpt2-medium batch=128: Eager P90 for this target has no E2E calibration data yet (identity factor); use predicted_median_ms.
  - openai-community/gpt2-medium batch=1: Generate graph extraction failed; only Prefill latency is predicted (Decode and max_new_tokens are not reflected).
  - openai-community/gpt2-medium batch=1: decoder_llm predicts prompt processing plus an LM head over only the final hidden-state position; autoregressive decode repetition is not included
  - openai-community/gpt2-medium batch=1: Eager P90 for this target has no E2E calibration data yet (identity factor); use predicted_median_ms.
  - openai-community/gpt2-medium batch=8: Generate graph extraction failed; only Prefill latency is predicted (Decode and max_new_tokens are not reflected).
  - openai-community/gpt2-medium batch=8: decoder_llm predicts prompt processing plus an LM head over only the final hidden-state position; autoregressive decode repetition is not included
  - openai-community/gpt2-medium batch=8: Eager P90 for this target has no E2E calibration data yet (identity factor); use predicted_median_ms.
  - openai-community/gpt2-medium batch=16: Generate graph extraction failed; only Prefill latency is predicted (Decode and max_new_tokens are not reflected).
  - openai-community/gpt2-medium batch=16: decoder_llm predicts prompt processing plus an LM head over only the final hidden-state position; autoregressive decode repetition is not included
  - openai-community/gpt2-medium batch=16: Eager P90 for this target has no E2E calibration data yet (identity factor); use predicted_median_ms.
  - openai-community/gpt2-medium batch=32: Generate graph extraction failed; only Prefill latency is predicted (Decode and max_new_tokens are not reflected).
  - openai-community/gpt2-medium batch=32: decoder_llm predicts prompt processing plus an LM head over only the final hidden-state position; autoregressive decode repetition is not included
  - openai-community/gpt2-medium batch=32: Eager P90 for this target has no E2E calibration data yet (identity factor); use predicted_median_ms.
  - openai-community/gpt2-medium batch=64: Generate graph extraction failed; only Prefill latency is predicted (Decode and max_new_tokens are not reflected).
  - openai-community/gpt2-medium batch=64: decoder_llm predicts prompt processing plus an LM head over only the final hidden-state position; autoregressive decode repetition is not included
  - openai-community/gpt2-medium batch=64: Eager P90 for this target has no E2E calibration data yet (identity factor); use predicted_median_ms.
  - openai-community/gpt2-medium batch=128: Generate graph extraction failed; only Prefill latency is predicted (Decode and max_new_tokens are not reflected).
  - openai-community/gpt2-medium batch=128: decoder_llm predicts prompt processing plus an LM head over only the final hidden-state position; autoregressive decode repetition is not included
  - openai-community/gpt2-medium batch=128: Eager P90 for this target has no E2E calibration data yet (identity factor); use predicted_median_ms.
  - openai-community/gpt2-medium batch=1: Generate graph extraction failed; only Prefill latency is predicted (Decode and max_new_tokens are not reflected).
  - openai-community/gpt2-medium batch=1: decoder_llm predicts prompt processing plus an LM head over only the final hidden-state position; autoregressive decode repetition is not included
  - openai-community/gpt2-medium batch=1: Eager P90 for this target has no E2E calibration data yet (identity factor); use predicted_median_ms.
  - openai-community/gpt2-medium batch=8: Generate graph extraction failed; only Prefill latency is predicted (Decode and max_new_tokens are not reflected).
  - openai-community/gpt2-medium batch=8: decoder_llm predicts prompt processing plus an LM head over only the final hidden-state position; autoregressive decode repetition is not included
  - openai-community/gpt2-medium batch=8: Eager P90 for this target has no E2E calibration data yet (identity factor); use predicted_median_ms.
  - openai-community/gpt2-medium batch=16: Generate graph extraction failed; only Prefill latency is predicted (Decode and max_new_tokens are not reflected).
  - openai-community/gpt2-medium batch=16: decoder_llm predicts prompt processing plus an LM head over only the final hidden-state position; autoregressive decode repetition is not included
  - openai-community/gpt2-medium batch=16: Eager P90 for this target has no E2E calibration data yet (identity factor); use predicted_median_ms.
  - openai-community/gpt2-medium batch=32: Generate graph extraction failed; only Prefill latency is predicted (Decode and max_new_tokens are not reflected).
  - openai-community/gpt2-medium batch=32: decoder_llm predicts prompt processing plus an LM head over only the final hidden-state position; autoregressive decode repetition is not included
  - openai-community/gpt2-medium batch=32: Eager P90 for this target has no E2E calibration data yet (identity factor); use predicted_median_ms.
  - openai-community/gpt2-medium batch=64: Generate graph extraction failed; only Prefill latency is predicted (Decode and max_new_tokens are not reflected).
  - openai-community/gpt2-medium batch=64: decoder_llm predicts prompt processing plus an LM head over only the final hidden-state position; autoregressive decode repetition is not included
  - openai-community/gpt2-medium batch=64: Eager P90 for this target has no E2E calibration data yet (identity factor); use predicted_median_ms.
  - openai-community/gpt2-medium batch=128: Generate graph extraction failed; only Prefill latency is predicted (Decode and max_new_tokens are not reflected).
  - openai-community/gpt2-medium batch=128: decoder_llm predicts prompt processing plus an LM head over only the final hidden-state position; autoregressive decode repetition is not included
  - openai-community/gpt2-medium batch=128: Eager P90 for this target has no E2E calibration data yet (identity factor); use predicted_median_ms.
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
  - openai-community/gpt2-xl batch=128: Generate prediction succeeded, but this architecture has not been validated against measured runtime.
  - openai-community/gpt2-xl batch=128: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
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
  - openai-community/gpt2-xl batch=1: Eager P90 for this target has no E2E calibration data yet (identity factor); use predicted_median_ms.
  - openai-community/gpt2-xl batch=8: Generate graph extraction failed; only Prefill latency is predicted (Decode and max_new_tokens are not reflected).
  - openai-community/gpt2-xl batch=8: decoder_llm predicts prompt processing plus an LM head over only the final hidden-state position; autoregressive decode repetition is not included
  - openai-community/gpt2-xl batch=8: Eager P90 for this target has no E2E calibration data yet (identity factor); use predicted_median_ms.
  - openai-community/gpt2-xl batch=16: Generate graph extraction failed; only Prefill latency is predicted (Decode and max_new_tokens are not reflected).
  - openai-community/gpt2-xl batch=16: decoder_llm predicts prompt processing plus an LM head over only the final hidden-state position; autoregressive decode repetition is not included
  - openai-community/gpt2-xl batch=16: Eager P90 for this target has no E2E calibration data yet (identity factor); use predicted_median_ms.
  - openai-community/gpt2-xl batch=32: Generate graph extraction failed; only Prefill latency is predicted (Decode and max_new_tokens are not reflected).
  - openai-community/gpt2-xl batch=32: decoder_llm predicts prompt processing plus an LM head over only the final hidden-state position; autoregressive decode repetition is not included
  - openai-community/gpt2-xl batch=32: Eager P90 for this target has no E2E calibration data yet (identity factor); use predicted_median_ms.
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
  - openai-community/gpt2-xl batch=1: Eager P90 for this target has no E2E calibration data yet (identity factor); use predicted_median_ms.
  - openai-community/gpt2-xl batch=8: Generate graph extraction failed; only Prefill latency is predicted (Decode and max_new_tokens are not reflected).
  - openai-community/gpt2-xl batch=8: decoder_llm predicts prompt processing plus an LM head over only the final hidden-state position; autoregressive decode repetition is not included
  - openai-community/gpt2-xl batch=8: Eager P90 for this target has no E2E calibration data yet (identity factor); use predicted_median_ms.
  - openai-community/gpt2-xl batch=16: Generate graph extraction failed; only Prefill latency is predicted (Decode and max_new_tokens are not reflected).
  - openai-community/gpt2-xl batch=16: decoder_llm predicts prompt processing plus an LM head over only the final hidden-state position; autoregressive decode repetition is not included
  - openai-community/gpt2-xl batch=16: Eager P90 for this target has no E2E calibration data yet (identity factor); use predicted_median_ms.
  - openai-community/gpt2-xl batch=32: Generate graph extraction failed; only Prefill latency is predicted (Decode and max_new_tokens are not reflected).
  - openai-community/gpt2-xl batch=32: decoder_llm predicts prompt processing plus an LM head over only the final hidden-state position; autoregressive decode repetition is not included
  - openai-community/gpt2-xl batch=32: Eager P90 for this target has no E2E calibration data yet (identity factor); use predicted_median_ms.
  - openai-community/gpt2-xl batch=1: Generate graph extraction failed; only Prefill latency is predicted (Decode and max_new_tokens are not reflected).
  - openai-community/gpt2-xl batch=1: decoder_llm predicts prompt processing plus an LM head over only the final hidden-state position; autoregressive decode repetition is not included
  - openai-community/gpt2-xl batch=1: Eager P90 for this target has no E2E calibration data yet (identity factor); use predicted_median_ms.
  - openai-community/gpt2-xl batch=8: Generate graph extraction failed; only Prefill latency is predicted (Decode and max_new_tokens are not reflected).
  - openai-community/gpt2-xl batch=8: decoder_llm predicts prompt processing plus an LM head over only the final hidden-state position; autoregressive decode repetition is not included
  - openai-community/gpt2-xl batch=8: Eager P90 for this target has no E2E calibration data yet (identity factor); use predicted_median_ms.
  - openai-community/gpt2-xl batch=16: Generate graph extraction failed; only Prefill latency is predicted (Decode and max_new_tokens are not reflected).
  - openai-community/gpt2-xl batch=16: decoder_llm predicts prompt processing plus an LM head over only the final hidden-state position; autoregressive decode repetition is not included
  - openai-community/gpt2-xl batch=16: Eager P90 for this target has no E2E calibration data yet (identity factor); use predicted_median_ms.
  - openai-community/gpt2-xl batch=32: Generate graph extraction failed; only Prefill latency is predicted (Decode and max_new_tokens are not reflected).
  - openai-community/gpt2-xl batch=32: decoder_llm predicts prompt processing plus an LM head over only the final hidden-state position; autoregressive decode repetition is not included
  - openai-community/gpt2-xl batch=32: Eager P90 for this target has no E2E calibration data yet (identity factor); use predicted_median_ms.
  - openai-community/gpt2-xl batch=64: Generate graph extraction failed; only Prefill latency is predicted (Decode and max_new_tokens are not reflected).
  - openai-community/gpt2-xl batch=64: decoder_llm predicts prompt processing plus an LM head over only the final hidden-state position; autoregressive decode repetition is not included
  - openai-community/gpt2-xl batch=64: Eager P90 for this target has no E2E calibration data yet (identity factor); use predicted_median_ms.
  - openai-community/gpt2-xl batch=1: Generate graph extraction failed; only Prefill latency is predicted (Decode and max_new_tokens are not reflected).
  - openai-community/gpt2-xl batch=1: decoder_llm predicts prompt processing plus an LM head over only the final hidden-state position; autoregressive decode repetition is not included
  - openai-community/gpt2-xl batch=1: Eager P90 for this target has no E2E calibration data yet (identity factor); use predicted_median_ms.
  - openai-community/gpt2-xl batch=8: Generate graph extraction failed; only Prefill latency is predicted (Decode and max_new_tokens are not reflected).
  - openai-community/gpt2-xl batch=8: decoder_llm predicts prompt processing plus an LM head over only the final hidden-state position; autoregressive decode repetition is not included
  - openai-community/gpt2-xl batch=8: Eager P90 for this target has no E2E calibration data yet (identity factor); use predicted_median_ms.
  - openai-community/gpt2-xl batch=16: Generate graph extraction failed; only Prefill latency is predicted (Decode and max_new_tokens are not reflected).
  - openai-community/gpt2-xl batch=16: decoder_llm predicts prompt processing plus an LM head over only the final hidden-state position; autoregressive decode repetition is not included
  - openai-community/gpt2-xl batch=16: Eager P90 for this target has no E2E calibration data yet (identity factor); use predicted_median_ms.
  - openai-community/gpt2-xl batch=32: Generate graph extraction failed; only Prefill latency is predicted (Decode and max_new_tokens are not reflected).
  - openai-community/gpt2-xl batch=32: decoder_llm predicts prompt processing plus an LM head over only the final hidden-state position; autoregressive decode repetition is not included
  - openai-community/gpt2-xl batch=32: Eager P90 for this target has no E2E calibration data yet (identity factor); use predicted_median_ms.
  - openai-community/gpt2-xl batch=1: Generate graph extraction failed; only Prefill latency is predicted (Decode and max_new_tokens are not reflected).
  - openai-community/gpt2-xl batch=1: decoder_llm predicts prompt processing plus an LM head over only the final hidden-state position; autoregressive decode repetition is not included
  - openai-community/gpt2-xl batch=1: Eager P90 for this target has no E2E calibration data yet (identity factor); use predicted_median_ms.
  - openai-community/gpt2-xl batch=8: Generate graph extraction failed; only Prefill latency is predicted (Decode and max_new_tokens are not reflected).
  - openai-community/gpt2-xl batch=8: decoder_llm predicts prompt processing plus an LM head over only the final hidden-state position; autoregressive decode repetition is not included
  - openai-community/gpt2-xl batch=8: Eager P90 for this target has no E2E calibration data yet (identity factor); use predicted_median_ms.
  - openai-community/gpt2-xl batch=16: Generate graph extraction failed; only Prefill latency is predicted (Decode and max_new_tokens are not reflected).
  - openai-community/gpt2-xl batch=16: decoder_llm predicts prompt processing plus an LM head over only the final hidden-state position; autoregressive decode repetition is not included
  - openai-community/gpt2-xl batch=16: Eager P90 for this target has no E2E calibration data yet (identity factor); use predicted_median_ms.
  - openai-community/gpt2-xl batch=32: Generate graph extraction failed; only Prefill latency is predicted (Decode and max_new_tokens are not reflected).
  - openai-community/gpt2-xl batch=32: decoder_llm predicts prompt processing plus an LM head over only the final hidden-state position; autoregressive decode repetition is not included
  - openai-community/gpt2-xl batch=32: Eager P90 for this target has no E2E calibration data yet (identity factor); use predicted_median_ms.
- 실측 warnings 원문:
  - Qwen/Qwen2-1.5B batch=1: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - Qwen/Qwen2-1.5B batch=1: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - Qwen/Qwen2-1.5B batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - Qwen/Qwen2-1.5B batch=1: burn_in_shared_with_previous_run
  - Qwen/Qwen2-1.5B batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - Qwen/Qwen2-1.5B batch=8: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - Qwen/Qwen2-1.5B batch=8: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - Qwen/Qwen2-1.5B batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - Qwen/Qwen2-1.5B batch=8: burn_in_shared_with_previous_run
  - Qwen/Qwen2-1.5B batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - Qwen/Qwen2-1.5B batch=16: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - Qwen/Qwen2-1.5B batch=16: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - Qwen/Qwen2-1.5B batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - Qwen/Qwen2-1.5B batch=16: burn_in_shared_with_previous_run
  - Qwen/Qwen2-1.5B batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - Qwen/Qwen2-1.5B batch=32: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - Qwen/Qwen2-1.5B batch=32: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - Qwen/Qwen2-1.5B batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - Qwen/Qwen2-1.5B batch=32: burn_in_shared_with_previous_run
  - Qwen/Qwen2-1.5B batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - Qwen/Qwen2-1.5B batch=64: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - Qwen/Qwen2-1.5B batch=64: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - Qwen/Qwen2-1.5B batch=64: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - Qwen/Qwen2-1.5B batch=64: burn_in_shared_with_previous_run
  - Qwen/Qwen2-1.5B batch=64: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - Qwen/Qwen2-1.5B batch=128: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - Qwen/Qwen2-1.5B batch=128: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - Qwen/Qwen2-1.5B batch=128: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - Qwen/Qwen2-1.5B batch=128: burn_in_shared_with_previous_run
  - Qwen/Qwen2-1.5B batch=128: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - Qwen/Qwen2-1.5B batch=1: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - Qwen/Qwen2-1.5B batch=1: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - Qwen/Qwen2-1.5B batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - Qwen/Qwen2-1.5B batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - Qwen/Qwen2-1.5B batch=8: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - Qwen/Qwen2-1.5B batch=8: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - Qwen/Qwen2-1.5B batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - Qwen/Qwen2-1.5B batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - Qwen/Qwen2-1.5B batch=16: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - Qwen/Qwen2-1.5B batch=16: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - Qwen/Qwen2-1.5B batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - Qwen/Qwen2-1.5B batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - Qwen/Qwen2-1.5B batch=32: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - Qwen/Qwen2-1.5B batch=32: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - Qwen/Qwen2-1.5B batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - Qwen/Qwen2-1.5B batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - Qwen/Qwen2-1.5B batch=64: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - Qwen/Qwen2-1.5B batch=64: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - Qwen/Qwen2-1.5B batch=64: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - Qwen/Qwen2-1.5B batch=64: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - Qwen/Qwen2-1.5B batch=128: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - Qwen/Qwen2-1.5B batch=128: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - Qwen/Qwen2-1.5B batch=128: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - Qwen/Qwen2-1.5B batch=128: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - Qwen/Qwen2-1.5B batch=1: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - Qwen/Qwen2-1.5B batch=1: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - Qwen/Qwen2-1.5B batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - Qwen/Qwen2-1.5B batch=1: burn_in_shared_with_previous_run
  - Qwen/Qwen2-1.5B batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - Qwen/Qwen2-1.5B batch=8: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - Qwen/Qwen2-1.5B batch=8: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - Qwen/Qwen2-1.5B batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - Qwen/Qwen2-1.5B batch=8: burn_in_shared_with_previous_run
  - Qwen/Qwen2-1.5B batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - Qwen/Qwen2-1.5B batch=16: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - Qwen/Qwen2-1.5B batch=16: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - Qwen/Qwen2-1.5B batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - Qwen/Qwen2-1.5B batch=16: burn_in_shared_with_previous_run
  - Qwen/Qwen2-1.5B batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - Qwen/Qwen2-1.5B batch=32: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - Qwen/Qwen2-1.5B batch=32: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - Qwen/Qwen2-1.5B batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - Qwen/Qwen2-1.5B batch=32: burn_in_shared_with_previous_run
  - Qwen/Qwen2-1.5B batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - Qwen/Qwen2-1.5B batch=64: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - Qwen/Qwen2-1.5B batch=64: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - Qwen/Qwen2-1.5B batch=64: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - Qwen/Qwen2-1.5B batch=64: burn_in_shared_with_previous_run
  - Qwen/Qwen2-1.5B batch=64: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - Qwen/Qwen2-1.5B batch=128: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - Qwen/Qwen2-1.5B batch=128: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - Qwen/Qwen2-1.5B batch=128: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - Qwen/Qwen2-1.5B batch=128: burn_in_shared_with_previous_run
  - Qwen/Qwen2-1.5B batch=128: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - Qwen/Qwen2-1.5B batch=1: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - Qwen/Qwen2-1.5B batch=1: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - Qwen/Qwen2-1.5B batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - Qwen/Qwen2-1.5B batch=1: burn_in_shared_with_previous_run
  - Qwen/Qwen2-1.5B batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - Qwen/Qwen2-1.5B batch=8: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - Qwen/Qwen2-1.5B batch=8: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - Qwen/Qwen2-1.5B batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - Qwen/Qwen2-1.5B batch=8: burn_in_shared_with_previous_run
  - Qwen/Qwen2-1.5B batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - Qwen/Qwen2-1.5B batch=16: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - Qwen/Qwen2-1.5B batch=16: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - Qwen/Qwen2-1.5B batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - Qwen/Qwen2-1.5B batch=16: burn_in_shared_with_previous_run
  - Qwen/Qwen2-1.5B batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - Qwen/Qwen2-1.5B batch=32: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - Qwen/Qwen2-1.5B batch=32: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - Qwen/Qwen2-1.5B batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - Qwen/Qwen2-1.5B batch=32: burn_in_shared_with_previous_run
  - Qwen/Qwen2-1.5B batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - Qwen/Qwen2-1.5B batch=64: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - Qwen/Qwen2-1.5B batch=64: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - Qwen/Qwen2-1.5B batch=64: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - Qwen/Qwen2-1.5B batch=64: burn_in_shared_with_previous_run
  - Qwen/Qwen2-1.5B batch=64: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - Qwen/Qwen2-1.5B batch=128: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - Qwen/Qwen2-1.5B batch=128: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - Qwen/Qwen2-1.5B batch=128: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - Qwen/Qwen2-1.5B batch=128: burn_in_shared_with_previous_run
  - Qwen/Qwen2-1.5B batch=128: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - Qwen/Qwen2-1.5B batch=1: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - Qwen/Qwen2-1.5B batch=1: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - Qwen/Qwen2-1.5B batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - Qwen/Qwen2-1.5B batch=1: burn_in_shared_with_previous_run
  - Qwen/Qwen2-1.5B batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - Qwen/Qwen2-1.5B batch=8: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - Qwen/Qwen2-1.5B batch=8: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - Qwen/Qwen2-1.5B batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - Qwen/Qwen2-1.5B batch=8: burn_in_shared_with_previous_run
  - Qwen/Qwen2-1.5B batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - Qwen/Qwen2-1.5B batch=16: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - Qwen/Qwen2-1.5B batch=16: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - Qwen/Qwen2-1.5B batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - Qwen/Qwen2-1.5B batch=16: burn_in_shared_with_previous_run
  - Qwen/Qwen2-1.5B batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - Qwen/Qwen2-1.5B batch=32: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - Qwen/Qwen2-1.5B batch=32: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - Qwen/Qwen2-1.5B batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - Qwen/Qwen2-1.5B batch=32: burn_in_shared_with_previous_run
  - Qwen/Qwen2-1.5B batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - Qwen/Qwen2-1.5B batch=64: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - Qwen/Qwen2-1.5B batch=64: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - Qwen/Qwen2-1.5B batch=64: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - Qwen/Qwen2-1.5B batch=64: burn_in_shared_with_previous_run
  - Qwen/Qwen2-1.5B batch=64: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - Qwen/Qwen2-1.5B batch=128: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - Qwen/Qwen2-1.5B batch=128: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - Qwen/Qwen2-1.5B batch=128: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - Qwen/Qwen2-1.5B batch=128: burn_in_shared_with_previous_run
  - Qwen/Qwen2-1.5B batch=128: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - Qwen/Qwen2-1.5B batch=1: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - Qwen/Qwen2-1.5B batch=1: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - Qwen/Qwen2-1.5B batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - Qwen/Qwen2-1.5B batch=1: burn_in_shared_with_previous_run
  - Qwen/Qwen2-1.5B batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - Qwen/Qwen2-1.5B batch=8: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - Qwen/Qwen2-1.5B batch=8: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - Qwen/Qwen2-1.5B batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - Qwen/Qwen2-1.5B batch=8: burn_in_shared_with_previous_run
  - Qwen/Qwen2-1.5B batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - Qwen/Qwen2-1.5B batch=16: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - Qwen/Qwen2-1.5B batch=16: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - Qwen/Qwen2-1.5B batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - Qwen/Qwen2-1.5B batch=16: burn_in_shared_with_previous_run
  - Qwen/Qwen2-1.5B batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - Qwen/Qwen2-1.5B batch=32: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - Qwen/Qwen2-1.5B batch=32: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - Qwen/Qwen2-1.5B batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - Qwen/Qwen2-1.5B batch=32: burn_in_shared_with_previous_run
  - Qwen/Qwen2-1.5B batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - Qwen/Qwen2-1.5B batch=64: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - Qwen/Qwen2-1.5B batch=64: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - Qwen/Qwen2-1.5B batch=64: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - Qwen/Qwen2-1.5B batch=64: burn_in_shared_with_previous_run
  - Qwen/Qwen2-1.5B batch=64: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - Qwen/Qwen2-1.5B batch=128: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - Qwen/Qwen2-1.5B batch=128: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - Qwen/Qwen2-1.5B batch=128: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - Qwen/Qwen2-1.5B batch=128: burn_in_shared_with_previous_run
  - Qwen/Qwen2-1.5B batch=128: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - Qwen/Qwen2-1.5B batch=1: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - Qwen/Qwen2-1.5B batch=1: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - Qwen/Qwen2-1.5B batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - Qwen/Qwen2-1.5B batch=1: burn_in_shared_with_previous_run
  - Qwen/Qwen2-1.5B batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - Qwen/Qwen2-1.5B batch=8: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - Qwen/Qwen2-1.5B batch=8: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - Qwen/Qwen2-1.5B batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - Qwen/Qwen2-1.5B batch=8: burn_in_shared_with_previous_run
  - Qwen/Qwen2-1.5B batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - Qwen/Qwen2-1.5B batch=16: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - Qwen/Qwen2-1.5B batch=16: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - Qwen/Qwen2-1.5B batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - Qwen/Qwen2-1.5B batch=16: burn_in_shared_with_previous_run
  - Qwen/Qwen2-1.5B batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - Qwen/Qwen2-1.5B batch=32: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - Qwen/Qwen2-1.5B batch=32: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - Qwen/Qwen2-1.5B batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - Qwen/Qwen2-1.5B batch=32: burn_in_shared_with_previous_run
  - Qwen/Qwen2-1.5B batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - Qwen/Qwen2-1.5B batch=64: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - Qwen/Qwen2-1.5B batch=64: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - Qwen/Qwen2-1.5B batch=64: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - Qwen/Qwen2-1.5B batch=64: burn_in_shared_with_previous_run
  - Qwen/Qwen2-1.5B batch=64: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - Qwen/Qwen2-1.5B batch=128: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - Qwen/Qwen2-1.5B batch=128: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - Qwen/Qwen2-1.5B batch=128: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - Qwen/Qwen2-1.5B batch=128: burn_in_shared_with_previous_run
  - Qwen/Qwen2-1.5B batch=128: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - Qwen/Qwen2-1.5B batch=1: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - Qwen/Qwen2-1.5B batch=1: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - Qwen/Qwen2-1.5B batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - Qwen/Qwen2-1.5B batch=1: burn_in_shared_with_previous_run
  - Qwen/Qwen2-1.5B batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - Qwen/Qwen2-1.5B batch=8: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - Qwen/Qwen2-1.5B batch=8: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - Qwen/Qwen2-1.5B batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - Qwen/Qwen2-1.5B batch=8: burn_in_shared_with_previous_run
  - Qwen/Qwen2-1.5B batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - Qwen/Qwen2-1.5B batch=16: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - Qwen/Qwen2-1.5B batch=16: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - Qwen/Qwen2-1.5B batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - Qwen/Qwen2-1.5B batch=16: burn_in_shared_with_previous_run
  - Qwen/Qwen2-1.5B batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - Qwen/Qwen2-1.5B batch=32: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - Qwen/Qwen2-1.5B batch=32: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - Qwen/Qwen2-1.5B batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - Qwen/Qwen2-1.5B batch=32: burn_in_shared_with_previous_run
  - Qwen/Qwen2-1.5B batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - Qwen/Qwen2-1.5B batch=64: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - Qwen/Qwen2-1.5B batch=64: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - Qwen/Qwen2-1.5B batch=64: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - Qwen/Qwen2-1.5B batch=64: burn_in_shared_with_previous_run
  - Qwen/Qwen2-1.5B batch=64: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - Qwen/Qwen2-1.5B batch=128: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - Qwen/Qwen2-1.5B batch=128: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - Qwen/Qwen2-1.5B batch=128: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - Qwen/Qwen2-1.5B batch=128: burn_in_shared_with_previous_run
  - Qwen/Qwen2-1.5B batch=128: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - Qwen/Qwen2-1.5B batch=1: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - Qwen/Qwen2-1.5B batch=1: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - Qwen/Qwen2-1.5B batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - Qwen/Qwen2-1.5B batch=1: burn_in_shared_with_previous_run
  - Qwen/Qwen2-1.5B batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - Qwen/Qwen2-1.5B batch=8: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - Qwen/Qwen2-1.5B batch=8: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - Qwen/Qwen2-1.5B batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - Qwen/Qwen2-1.5B batch=8: burn_in_shared_with_previous_run
  - Qwen/Qwen2-1.5B batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - Qwen/Qwen2-1.5B batch=16: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - Qwen/Qwen2-1.5B batch=16: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - Qwen/Qwen2-1.5B batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - Qwen/Qwen2-1.5B batch=16: burn_in_shared_with_previous_run
  - Qwen/Qwen2-1.5B batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - Qwen/Qwen2-1.5B batch=32: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - Qwen/Qwen2-1.5B batch=32: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - Qwen/Qwen2-1.5B batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - Qwen/Qwen2-1.5B batch=32: burn_in_shared_with_previous_run
  - Qwen/Qwen2-1.5B batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - Qwen/Qwen2-1.5B batch=64: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - Qwen/Qwen2-1.5B batch=64: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - Qwen/Qwen2-1.5B batch=64: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - Qwen/Qwen2-1.5B batch=64: burn_in_shared_with_previous_run
  - Qwen/Qwen2-1.5B batch=64: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - Qwen/Qwen2-1.5B batch=128: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - Qwen/Qwen2-1.5B batch=128: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - Qwen/Qwen2-1.5B batch=128: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - Qwen/Qwen2-1.5B batch=128: burn_in_shared_with_previous_run
  - Qwen/Qwen2-1.5B batch=128: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=1: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=1: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=1: burn_in_shared_with_previous_run
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=8: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=8: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=8: burn_in_shared_with_previous_run
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=16: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=16: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=16: burn_in_shared_with_previous_run
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=32: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=32: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=32: burn_in_shared_with_previous_run
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=64: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=64: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=64: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=64: burn_in_shared_with_previous_run
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=64: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=128: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=128: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=128: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=128: burn_in_shared_with_previous_run
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=128: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=1: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=1: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=8: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=8: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=16: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=16: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=32: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=32: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=64: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=64: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=64: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=64: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=128: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=128: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=128: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=128: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=1: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=1: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=1: burn_in_shared_with_previous_run
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=8: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=8: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=8: burn_in_shared_with_previous_run
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=16: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=16: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=16: burn_in_shared_with_previous_run
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=32: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=32: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=32: burn_in_shared_with_previous_run
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=64: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=64: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=64: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=64: burn_in_shared_with_previous_run
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=64: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=128: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=128: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=128: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=128: burn_in_shared_with_previous_run
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=128: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=1: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=1: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=1: burn_in_shared_with_previous_run
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=8: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=8: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=8: burn_in_shared_with_previous_run
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=16: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=16: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=16: burn_in_shared_with_previous_run
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=32: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=32: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=32: burn_in_shared_with_previous_run
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=64: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=64: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=64: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=64: burn_in_shared_with_previous_run
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=64: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=128: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=128: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=128: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=128: burn_in_shared_with_previous_run
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=128: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=1: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=1: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=1: burn_in_shared_with_previous_run
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=8: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=8: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=8: burn_in_shared_with_previous_run
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=16: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=16: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=16: burn_in_shared_with_previous_run
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=32: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=32: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=32: burn_in_shared_with_previous_run
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=64: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=64: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=64: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=64: burn_in_shared_with_previous_run
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=64: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=128: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=128: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=128: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=128: burn_in_shared_with_previous_run
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=128: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=1: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=1: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=1: burn_in_shared_with_previous_run
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=8: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=8: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=8: burn_in_shared_with_previous_run
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=16: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=16: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=16: burn_in_shared_with_previous_run
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=32: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=32: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=32: burn_in_shared_with_previous_run
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=64: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=64: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=64: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=64: burn_in_shared_with_previous_run
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=64: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=128: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=128: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=128: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=128: burn_in_shared_with_previous_run
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=128: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=1: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=1: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=1: burn_in_shared_with_previous_run
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=8: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=8: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=8: burn_in_shared_with_previous_run
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=16: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=16: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=16: burn_in_shared_with_previous_run
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=32: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=32: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=32: burn_in_shared_with_previous_run
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=64: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=64: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=64: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=64: burn_in_shared_with_previous_run
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=64: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=128: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=128: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=128: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=128: burn_in_shared_with_previous_run
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=128: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=1: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=1: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=1: burn_in_shared_with_previous_run
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=8: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=8: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=8: burn_in_shared_with_previous_run
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=16: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=16: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=16: burn_in_shared_with_previous_run
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=32: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=32: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=32: burn_in_shared_with_previous_run
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=64: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=64: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=64: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=64: burn_in_shared_with_previous_run
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=64: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=128: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=128: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=128: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=128: burn_in_shared_with_previous_run
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=128: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=1: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=1: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=1: burn_in_shared_with_previous_run
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=8: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=8: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=8: burn_in_shared_with_previous_run
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=16: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=16: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=16: burn_in_shared_with_previous_run
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=32: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=32: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=32: burn_in_shared_with_previous_run
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=64: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=64: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=64: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=64: burn_in_shared_with_previous_run
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=64: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=128: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=128: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=128: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=128: burn_in_shared_with_previous_run
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=128: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - facebook/opt-125m batch=1: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - facebook/opt-125m batch=1: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - facebook/opt-125m batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - facebook/opt-125m batch=1: burn_in_shared_with_previous_run
  - facebook/opt-125m batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - facebook/opt-125m batch=8: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - facebook/opt-125m batch=8: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - facebook/opt-125m batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - facebook/opt-125m batch=8: burn_in_shared_with_previous_run
  - facebook/opt-125m batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - facebook/opt-125m batch=16: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - facebook/opt-125m batch=16: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - facebook/opt-125m batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - facebook/opt-125m batch=16: burn_in_shared_with_previous_run
  - facebook/opt-125m batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - facebook/opt-125m batch=32: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - facebook/opt-125m batch=32: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - facebook/opt-125m batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - facebook/opt-125m batch=32: burn_in_shared_with_previous_run
  - facebook/opt-125m batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - facebook/opt-125m batch=64: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - facebook/opt-125m batch=64: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - facebook/opt-125m batch=64: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - facebook/opt-125m batch=64: burn_in_shared_with_previous_run
  - facebook/opt-125m batch=64: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - facebook/opt-125m batch=128: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - facebook/opt-125m batch=128: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - facebook/opt-125m batch=128: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - facebook/opt-125m batch=128: burn_in_shared_with_previous_run
  - facebook/opt-125m batch=128: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - facebook/opt-125m batch=1: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - facebook/opt-125m batch=1: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - facebook/opt-125m batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - facebook/opt-125m batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - facebook/opt-125m batch=8: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - facebook/opt-125m batch=8: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - facebook/opt-125m batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - facebook/opt-125m batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - facebook/opt-125m batch=16: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - facebook/opt-125m batch=16: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - facebook/opt-125m batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - facebook/opt-125m batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - facebook/opt-125m batch=32: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - facebook/opt-125m batch=32: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - facebook/opt-125m batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - facebook/opt-125m batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - facebook/opt-125m batch=64: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - facebook/opt-125m batch=64: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - facebook/opt-125m batch=64: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - facebook/opt-125m batch=64: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - facebook/opt-125m batch=128: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - facebook/opt-125m batch=128: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - facebook/opt-125m batch=128: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - facebook/opt-125m batch=128: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - facebook/opt-125m batch=1: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - facebook/opt-125m batch=1: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - facebook/opt-125m batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - facebook/opt-125m batch=1: burn_in_shared_with_previous_run
  - facebook/opt-125m batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - facebook/opt-125m batch=8: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - facebook/opt-125m batch=8: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - facebook/opt-125m batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - facebook/opt-125m batch=8: burn_in_shared_with_previous_run
  - facebook/opt-125m batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - facebook/opt-125m batch=16: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - facebook/opt-125m batch=16: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - facebook/opt-125m batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - facebook/opt-125m batch=16: burn_in_shared_with_previous_run
  - facebook/opt-125m batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - facebook/opt-125m batch=32: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - facebook/opt-125m batch=32: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - facebook/opt-125m batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - facebook/opt-125m batch=32: burn_in_shared_with_previous_run
  - facebook/opt-125m batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - facebook/opt-125m batch=64: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - facebook/opt-125m batch=64: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - facebook/opt-125m batch=64: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - facebook/opt-125m batch=64: burn_in_shared_with_previous_run
  - facebook/opt-125m batch=64: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - facebook/opt-125m batch=128: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - facebook/opt-125m batch=128: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - facebook/opt-125m batch=128: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - facebook/opt-125m batch=128: burn_in_shared_with_previous_run
  - facebook/opt-125m batch=128: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - facebook/opt-125m batch=1: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - facebook/opt-125m batch=1: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - facebook/opt-125m batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - facebook/opt-125m batch=1: burn_in_shared_with_previous_run
  - facebook/opt-125m batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - facebook/opt-125m batch=8: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - facebook/opt-125m batch=8: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - facebook/opt-125m batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - facebook/opt-125m batch=8: burn_in_shared_with_previous_run
  - facebook/opt-125m batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - facebook/opt-125m batch=16: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - facebook/opt-125m batch=16: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - facebook/opt-125m batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - facebook/opt-125m batch=16: burn_in_shared_with_previous_run
  - facebook/opt-125m batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - facebook/opt-125m batch=32: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - facebook/opt-125m batch=32: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - facebook/opt-125m batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - facebook/opt-125m batch=32: burn_in_shared_with_previous_run
  - facebook/opt-125m batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - facebook/opt-125m batch=64: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - facebook/opt-125m batch=64: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - facebook/opt-125m batch=64: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - facebook/opt-125m batch=64: burn_in_shared_with_previous_run
  - facebook/opt-125m batch=64: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - facebook/opt-125m batch=128: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - facebook/opt-125m batch=128: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - facebook/opt-125m batch=128: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - facebook/opt-125m batch=128: burn_in_shared_with_previous_run
  - facebook/opt-125m batch=128: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - facebook/opt-125m batch=1: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - facebook/opt-125m batch=1: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - facebook/opt-125m batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - facebook/opt-125m batch=1: burn_in_shared_with_previous_run
  - facebook/opt-125m batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - facebook/opt-125m batch=8: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - facebook/opt-125m batch=8: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - facebook/opt-125m batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - facebook/opt-125m batch=8: burn_in_shared_with_previous_run
  - facebook/opt-125m batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - facebook/opt-125m batch=16: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - facebook/opt-125m batch=16: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - facebook/opt-125m batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - facebook/opt-125m batch=16: burn_in_shared_with_previous_run
  - facebook/opt-125m batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - facebook/opt-125m batch=32: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - facebook/opt-125m batch=32: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - facebook/opt-125m batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - facebook/opt-125m batch=32: burn_in_shared_with_previous_run
  - facebook/opt-125m batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - facebook/opt-125m batch=64: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - facebook/opt-125m batch=64: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - facebook/opt-125m batch=64: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - facebook/opt-125m batch=64: burn_in_shared_with_previous_run
  - facebook/opt-125m batch=64: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - facebook/opt-125m batch=128: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - facebook/opt-125m batch=128: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - facebook/opt-125m batch=128: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - facebook/opt-125m batch=128: burn_in_shared_with_previous_run
  - facebook/opt-125m batch=128: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - facebook/opt-125m batch=1: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - facebook/opt-125m batch=1: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - facebook/opt-125m batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - facebook/opt-125m batch=1: burn_in_shared_with_previous_run
  - facebook/opt-125m batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - facebook/opt-125m batch=8: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - facebook/opt-125m batch=8: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - facebook/opt-125m batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - facebook/opt-125m batch=8: burn_in_shared_with_previous_run
  - facebook/opt-125m batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - facebook/opt-125m batch=16: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - facebook/opt-125m batch=16: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - facebook/opt-125m batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - facebook/opt-125m batch=16: burn_in_shared_with_previous_run
  - facebook/opt-125m batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - facebook/opt-125m batch=32: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - facebook/opt-125m batch=32: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - facebook/opt-125m batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - facebook/opt-125m batch=32: burn_in_shared_with_previous_run
  - facebook/opt-125m batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - facebook/opt-125m batch=64: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - facebook/opt-125m batch=64: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - facebook/opt-125m batch=64: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - facebook/opt-125m batch=64: burn_in_shared_with_previous_run
  - facebook/opt-125m batch=64: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - facebook/opt-125m batch=128: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - facebook/opt-125m batch=128: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - facebook/opt-125m batch=128: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - facebook/opt-125m batch=128: burn_in_shared_with_previous_run
  - facebook/opt-125m batch=128: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - facebook/opt-125m batch=1: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - facebook/opt-125m batch=1: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - facebook/opt-125m batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - facebook/opt-125m batch=1: burn_in_shared_with_previous_run
  - facebook/opt-125m batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - facebook/opt-125m batch=8: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - facebook/opt-125m batch=8: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - facebook/opt-125m batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - facebook/opt-125m batch=8: burn_in_shared_with_previous_run
  - facebook/opt-125m batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - facebook/opt-125m batch=16: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - facebook/opt-125m batch=16: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - facebook/opt-125m batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - facebook/opt-125m batch=16: burn_in_shared_with_previous_run
  - facebook/opt-125m batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - facebook/opt-125m batch=32: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - facebook/opt-125m batch=32: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - facebook/opt-125m batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - facebook/opt-125m batch=32: burn_in_shared_with_previous_run
  - facebook/opt-125m batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - facebook/opt-125m batch=64: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - facebook/opt-125m batch=64: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - facebook/opt-125m batch=64: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - facebook/opt-125m batch=64: burn_in_shared_with_previous_run
  - facebook/opt-125m batch=64: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - facebook/opt-125m batch=128: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - facebook/opt-125m batch=128: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - facebook/opt-125m batch=128: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - facebook/opt-125m batch=128: burn_in_shared_with_previous_run
  - facebook/opt-125m batch=128: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - facebook/opt-125m batch=1: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - facebook/opt-125m batch=1: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - facebook/opt-125m batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - facebook/opt-125m batch=1: burn_in_shared_with_previous_run
  - facebook/opt-125m batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - facebook/opt-125m batch=8: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - facebook/opt-125m batch=8: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - facebook/opt-125m batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - facebook/opt-125m batch=8: burn_in_shared_with_previous_run
  - facebook/opt-125m batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - facebook/opt-125m batch=16: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - facebook/opt-125m batch=16: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - facebook/opt-125m batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - facebook/opt-125m batch=16: burn_in_shared_with_previous_run
  - facebook/opt-125m batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - facebook/opt-125m batch=32: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - facebook/opt-125m batch=32: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - facebook/opt-125m batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - facebook/opt-125m batch=32: burn_in_shared_with_previous_run
  - facebook/opt-125m batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - facebook/opt-125m batch=64: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - facebook/opt-125m batch=64: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - facebook/opt-125m batch=64: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - facebook/opt-125m batch=64: burn_in_shared_with_previous_run
  - facebook/opt-125m batch=64: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - facebook/opt-125m batch=128: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - facebook/opt-125m batch=128: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - facebook/opt-125m batch=128: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - facebook/opt-125m batch=128: burn_in_shared_with_previous_run
  - facebook/opt-125m batch=128: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - facebook/opt-125m batch=1: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - facebook/opt-125m batch=1: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - facebook/opt-125m batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - facebook/opt-125m batch=1: burn_in_shared_with_previous_run
  - facebook/opt-125m batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - facebook/opt-125m batch=8: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - facebook/opt-125m batch=8: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - facebook/opt-125m batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - facebook/opt-125m batch=8: burn_in_shared_with_previous_run
  - facebook/opt-125m batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - facebook/opt-125m batch=16: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - facebook/opt-125m batch=16: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - facebook/opt-125m batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - facebook/opt-125m batch=16: burn_in_shared_with_previous_run
  - facebook/opt-125m batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - facebook/opt-125m batch=32: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - facebook/opt-125m batch=32: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - facebook/opt-125m batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - facebook/opt-125m batch=32: burn_in_shared_with_previous_run
  - facebook/opt-125m batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - facebook/opt-125m batch=64: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - facebook/opt-125m batch=64: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - facebook/opt-125m batch=64: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - facebook/opt-125m batch=64: burn_in_shared_with_previous_run
  - facebook/opt-125m batch=64: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - facebook/opt-125m batch=128: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - facebook/opt-125m batch=128: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - facebook/opt-125m batch=128: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - facebook/opt-125m batch=128: burn_in_shared_with_previous_run
  - facebook/opt-125m batch=128: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-3b batch=1: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-3b batch=1: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-3b batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-3b batch=1: burn_in_shared_with_previous_run
  - google-t5/t5-3b batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-3b batch=8: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-3b batch=8: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-3b batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-3b batch=8: burn_in_shared_with_previous_run
  - google-t5/t5-3b batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-3b batch=16: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-3b batch=16: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-3b batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-3b batch=16: burn_in_shared_with_previous_run
  - google-t5/t5-3b batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-3b batch=32: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-3b batch=32: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-3b batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-3b batch=32: burn_in_shared_with_previous_run
  - google-t5/t5-3b batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-3b batch=64: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-3b batch=64: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-3b batch=64: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-3b batch=64: burn_in_shared_with_previous_run
  - google-t5/t5-3b batch=64: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-3b batch=128: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-3b batch=128: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-3b batch=128: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-3b batch=128: burn_in_shared_with_previous_run
  - google-t5/t5-3b batch=128: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-3b batch=1: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-3b batch=1: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-3b batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-3b batch=1: burn_in_shared_with_previous_run
  - google-t5/t5-3b batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-3b batch=8: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-3b batch=8: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-3b batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-3b batch=8: burn_in_shared_with_previous_run
  - google-t5/t5-3b batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-3b batch=16: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-3b batch=16: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-3b batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-3b batch=16: burn_in_shared_with_previous_run
  - google-t5/t5-3b batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-3b batch=32: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-3b batch=32: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-3b batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-3b batch=32: burn_in_shared_with_previous_run
  - google-t5/t5-3b batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-3b batch=64: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-3b batch=64: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-3b batch=64: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-3b batch=64: burn_in_shared_with_previous_run
  - google-t5/t5-3b batch=64: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-3b batch=1: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-3b batch=1: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-3b batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-3b batch=1: burn_in_shared_with_previous_run
  - google-t5/t5-3b batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-3b batch=8: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-3b batch=8: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-3b batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-3b batch=8: burn_in_shared_with_previous_run
  - google-t5/t5-3b batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-3b batch=16: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-3b batch=16: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-3b batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-3b batch=16: burn_in_shared_with_previous_run
  - google-t5/t5-3b batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-3b batch=32: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-3b batch=32: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-3b batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-3b batch=32: burn_in_shared_with_previous_run
  - google-t5/t5-3b batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-3b batch=1: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-3b batch=1: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-3b batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-3b batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-3b batch=8: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-3b batch=8: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-3b batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-3b batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-3b batch=16: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-3b batch=16: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-3b batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-3b batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-3b batch=32: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-3b batch=32: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-3b batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-3b batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-3b batch=64: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-3b batch=64: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-3b batch=64: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-3b batch=64: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-3b batch=1: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-3b batch=1: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-3b batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-3b batch=1: burn_in_shared_with_previous_run
  - google-t5/t5-3b batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-3b batch=8: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-3b batch=8: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-3b batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-3b batch=8: burn_in_shared_with_previous_run
  - google-t5/t5-3b batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-3b batch=16: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-3b batch=16: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-3b batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-3b batch=16: burn_in_shared_with_previous_run
  - google-t5/t5-3b batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-3b batch=32: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-3b batch=32: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-3b batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-3b batch=32: burn_in_shared_with_previous_run
  - google-t5/t5-3b batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-3b batch=64: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-3b batch=64: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-3b batch=64: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-3b batch=64: burn_in_shared_with_previous_run
  - google-t5/t5-3b batch=64: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-3b batch=1: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-3b batch=1: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-3b batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-3b batch=1: burn_in_shared_with_previous_run
  - google-t5/t5-3b batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-3b batch=8: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-3b batch=8: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-3b batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-3b batch=8: burn_in_shared_with_previous_run
  - google-t5/t5-3b batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-3b batch=16: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-3b batch=16: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-3b batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-3b batch=16: burn_in_shared_with_previous_run
  - google-t5/t5-3b batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-3b batch=32: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-3b batch=32: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-3b batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-3b batch=32: burn_in_shared_with_previous_run
  - google-t5/t5-3b batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-3b batch=1: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-3b batch=1: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-3b batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-3b batch=1: burn_in_shared_with_previous_run
  - google-t5/t5-3b batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-3b batch=8: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-3b batch=8: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-3b batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-3b batch=8: burn_in_shared_with_previous_run
  - google-t5/t5-3b batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-3b batch=16: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-3b batch=16: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-3b batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-3b batch=16: burn_in_shared_with_previous_run
  - google-t5/t5-3b batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-3b batch=32: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-3b batch=32: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-3b batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-3b batch=32: burn_in_shared_with_previous_run
  - google-t5/t5-3b batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-3b batch=64: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-3b batch=64: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-3b batch=64: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-3b batch=64: burn_in_shared_with_previous_run
  - google-t5/t5-3b batch=64: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-3b batch=1: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-3b batch=1: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-3b batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-3b batch=1: burn_in_shared_with_previous_run
  - google-t5/t5-3b batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-3b batch=8: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-3b batch=8: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-3b batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-3b batch=8: burn_in_shared_with_previous_run
  - google-t5/t5-3b batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-3b batch=16: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-3b batch=16: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-3b batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-3b batch=16: burn_in_shared_with_previous_run
  - google-t5/t5-3b batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-3b batch=32: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-3b batch=32: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-3b batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-3b batch=32: burn_in_shared_with_previous_run
  - google-t5/t5-3b batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-3b batch=1: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-3b batch=1: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-3b batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-3b batch=1: burn_in_shared_with_previous_run
  - google-t5/t5-3b batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-3b batch=8: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-3b batch=8: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-3b batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-3b batch=8: burn_in_shared_with_previous_run
  - google-t5/t5-3b batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-3b batch=16: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-3b batch=16: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-3b batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-3b batch=16: burn_in_shared_with_previous_run
  - google-t5/t5-3b batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-3b batch=32: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-3b batch=32: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-3b batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-3b batch=32: burn_in_shared_with_previous_run
  - google-t5/t5-3b batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-base batch=1: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-base batch=1: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-base batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-base batch=1: burn_in_shared_with_previous_run
  - google-t5/t5-base batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-base batch=8: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-base batch=8: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-base batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-base batch=8: burn_in_shared_with_previous_run
  - google-t5/t5-base batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-base batch=16: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-base batch=16: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-base batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-base batch=16: burn_in_shared_with_previous_run
  - google-t5/t5-base batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-base batch=32: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-base batch=32: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-base batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-base batch=32: burn_in_shared_with_previous_run
  - google-t5/t5-base batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-base batch=64: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-base batch=64: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-base batch=64: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-base batch=64: burn_in_shared_with_previous_run
  - google-t5/t5-base batch=64: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-base batch=128: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-base batch=128: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-base batch=128: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-base batch=128: burn_in_shared_with_previous_run
  - google-t5/t5-base batch=128: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-base batch=1: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-base batch=1: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-base batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-base batch=1: burn_in_shared_with_previous_run
  - google-t5/t5-base batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-base batch=8: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-base batch=8: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-base batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-base batch=8: burn_in_shared_with_previous_run
  - google-t5/t5-base batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-base batch=16: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-base batch=16: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-base batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-base batch=16: burn_in_shared_with_previous_run
  - google-t5/t5-base batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-base batch=32: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-base batch=32: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-base batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-base batch=32: burn_in_shared_with_previous_run
  - google-t5/t5-base batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-base batch=64: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-base batch=64: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-base batch=64: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-base batch=64: burn_in_shared_with_previous_run
  - google-t5/t5-base batch=64: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-base batch=128: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-base batch=128: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-base batch=128: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-base batch=128: burn_in_shared_with_previous_run
  - google-t5/t5-base batch=128: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-base batch=1: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-base batch=1: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-base batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-base batch=1: burn_in_shared_with_previous_run
  - google-t5/t5-base batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-base batch=8: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-base batch=8: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-base batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-base batch=8: burn_in_shared_with_previous_run
  - google-t5/t5-base batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-base batch=16: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-base batch=16: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-base batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-base batch=16: burn_in_shared_with_previous_run
  - google-t5/t5-base batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-base batch=32: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-base batch=32: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-base batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-base batch=32: burn_in_shared_with_previous_run
  - google-t5/t5-base batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-base batch=64: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-base batch=64: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-base batch=64: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-base batch=64: burn_in_shared_with_previous_run
  - google-t5/t5-base batch=64: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-base batch=128: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-base batch=128: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-base batch=128: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-base batch=128: burn_in_shared_with_previous_run
  - google-t5/t5-base batch=128: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-base batch=1: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-base batch=1: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-base batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-base batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-base batch=8: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-base batch=8: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-base batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-base batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-base batch=16: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-base batch=16: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-base batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-base batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-base batch=32: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-base batch=32: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-base batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-base batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-base batch=64: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-base batch=64: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-base batch=64: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-base batch=64: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-base batch=128: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-base batch=128: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-base batch=128: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-base batch=128: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-base batch=1: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-base batch=1: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-base batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-base batch=1: burn_in_shared_with_previous_run
  - google-t5/t5-base batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-base batch=8: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-base batch=8: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-base batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-base batch=8: burn_in_shared_with_previous_run
  - google-t5/t5-base batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-base batch=16: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-base batch=16: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-base batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-base batch=16: burn_in_shared_with_previous_run
  - google-t5/t5-base batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-base batch=32: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-base batch=32: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-base batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-base batch=32: burn_in_shared_with_previous_run
  - google-t5/t5-base batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-base batch=64: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-base batch=64: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-base batch=64: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-base batch=64: burn_in_shared_with_previous_run
  - google-t5/t5-base batch=64: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-base batch=128: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-base batch=128: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-base batch=128: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-base batch=128: burn_in_shared_with_previous_run
  - google-t5/t5-base batch=128: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-base batch=1: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-base batch=1: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-base batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-base batch=1: burn_in_shared_with_previous_run
  - google-t5/t5-base batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-base batch=8: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-base batch=8: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-base batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-base batch=8: burn_in_shared_with_previous_run
  - google-t5/t5-base batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-base batch=16: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-base batch=16: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-base batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-base batch=16: burn_in_shared_with_previous_run
  - google-t5/t5-base batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-base batch=32: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-base batch=32: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-base batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-base batch=32: burn_in_shared_with_previous_run
  - google-t5/t5-base batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-base batch=64: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-base batch=64: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-base batch=64: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-base batch=64: burn_in_shared_with_previous_run
  - google-t5/t5-base batch=64: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-base batch=128: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-base batch=128: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-base batch=128: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-base batch=128: burn_in_shared_with_previous_run
  - google-t5/t5-base batch=128: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-base batch=1: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-base batch=1: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-base batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-base batch=1: burn_in_shared_with_previous_run
  - google-t5/t5-base batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-base batch=8: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-base batch=8: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-base batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-base batch=8: burn_in_shared_with_previous_run
  - google-t5/t5-base batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-base batch=16: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-base batch=16: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-base batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-base batch=16: burn_in_shared_with_previous_run
  - google-t5/t5-base batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-base batch=32: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-base batch=32: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-base batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-base batch=32: burn_in_shared_with_previous_run
  - google-t5/t5-base batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-base batch=64: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-base batch=64: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-base batch=64: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-base batch=64: burn_in_shared_with_previous_run
  - google-t5/t5-base batch=64: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-base batch=128: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-base batch=128: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-base batch=128: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-base batch=128: burn_in_shared_with_previous_run
  - google-t5/t5-base batch=128: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-base batch=1: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-base batch=1: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-base batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-base batch=1: burn_in_shared_with_previous_run
  - google-t5/t5-base batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-base batch=8: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-base batch=8: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-base batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-base batch=8: burn_in_shared_with_previous_run
  - google-t5/t5-base batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-base batch=16: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-base batch=16: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-base batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-base batch=16: burn_in_shared_with_previous_run
  - google-t5/t5-base batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-base batch=32: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-base batch=32: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-base batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-base batch=32: burn_in_shared_with_previous_run
  - google-t5/t5-base batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-base batch=64: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-base batch=64: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-base batch=64: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-base batch=64: burn_in_shared_with_previous_run
  - google-t5/t5-base batch=64: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-base batch=128: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-base batch=128: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-base batch=128: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-base batch=128: burn_in_shared_with_previous_run
  - google-t5/t5-base batch=128: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-base batch=1: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-base batch=1: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-base batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-base batch=1: burn_in_shared_with_previous_run
  - google-t5/t5-base batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-base batch=8: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-base batch=8: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-base batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-base batch=8: burn_in_shared_with_previous_run
  - google-t5/t5-base batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-base batch=16: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-base batch=16: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-base batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-base batch=16: burn_in_shared_with_previous_run
  - google-t5/t5-base batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-base batch=32: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-base batch=32: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-base batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-base batch=32: burn_in_shared_with_previous_run
  - google-t5/t5-base batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-base batch=64: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-base batch=64: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-base batch=64: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-base batch=64: burn_in_shared_with_previous_run
  - google-t5/t5-base batch=64: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-base batch=128: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-base batch=128: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-base batch=128: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-base batch=128: burn_in_shared_with_previous_run
  - google-t5/t5-base batch=128: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-small batch=1: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-small batch=1: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-small batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-small batch=1: burn_in_shared_with_previous_run
  - google-t5/t5-small batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-small batch=8: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-small batch=8: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-small batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-small batch=8: burn_in_shared_with_previous_run
  - google-t5/t5-small batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-small batch=16: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-small batch=16: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-small batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-small batch=16: burn_in_shared_with_previous_run
  - google-t5/t5-small batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-small batch=32: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-small batch=32: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-small batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-small batch=32: burn_in_shared_with_previous_run
  - google-t5/t5-small batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-small batch=64: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-small batch=64: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-small batch=64: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-small batch=64: burn_in_shared_with_previous_run
  - google-t5/t5-small batch=64: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-small batch=128: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-small batch=128: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-small batch=128: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-small batch=128: burn_in_shared_with_previous_run
  - google-t5/t5-small batch=128: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-small batch=1: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-small batch=1: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-small batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-small batch=1: burn_in_shared_with_previous_run
  - google-t5/t5-small batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-small batch=8: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-small batch=8: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-small batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-small batch=8: burn_in_shared_with_previous_run
  - google-t5/t5-small batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-small batch=16: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-small batch=16: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-small batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-small batch=16: burn_in_shared_with_previous_run
  - google-t5/t5-small batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-small batch=32: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-small batch=32: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-small batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-small batch=32: burn_in_shared_with_previous_run
  - google-t5/t5-small batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-small batch=64: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-small batch=64: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-small batch=64: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-small batch=64: burn_in_shared_with_previous_run
  - google-t5/t5-small batch=64: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-small batch=128: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-small batch=128: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-small batch=128: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-small batch=128: burn_in_shared_with_previous_run
  - google-t5/t5-small batch=128: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-small batch=1: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-small batch=1: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-small batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-small batch=1: burn_in_shared_with_previous_run
  - google-t5/t5-small batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-small batch=8: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-small batch=8: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-small batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-small batch=8: burn_in_shared_with_previous_run
  - google-t5/t5-small batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-small batch=16: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-small batch=16: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-small batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-small batch=16: burn_in_shared_with_previous_run
  - google-t5/t5-small batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-small batch=32: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-small batch=32: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-small batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-small batch=32: burn_in_shared_with_previous_run
  - google-t5/t5-small batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-small batch=64: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-small batch=64: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-small batch=64: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-small batch=64: burn_in_shared_with_previous_run
  - google-t5/t5-small batch=64: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-small batch=128: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-small batch=128: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-small batch=128: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-small batch=128: burn_in_shared_with_previous_run
  - google-t5/t5-small batch=128: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-small batch=1: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-small batch=1: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-small batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-small batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-small batch=8: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-small batch=8: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-small batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-small batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-small batch=16: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-small batch=16: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-small batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-small batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-small batch=32: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-small batch=32: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-small batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-small batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-small batch=64: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-small batch=64: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-small batch=64: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-small batch=64: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-small batch=128: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-small batch=128: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-small batch=128: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-small batch=128: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-small batch=1: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-small batch=1: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-small batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-small batch=1: burn_in_shared_with_previous_run
  - google-t5/t5-small batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-small batch=8: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-small batch=8: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-small batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-small batch=8: burn_in_shared_with_previous_run
  - google-t5/t5-small batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-small batch=16: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-small batch=16: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-small batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-small batch=16: burn_in_shared_with_previous_run
  - google-t5/t5-small batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-small batch=32: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-small batch=32: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-small batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-small batch=32: burn_in_shared_with_previous_run
  - google-t5/t5-small batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-small batch=64: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-small batch=64: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-small batch=64: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-small batch=64: burn_in_shared_with_previous_run
  - google-t5/t5-small batch=64: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-small batch=128: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-small batch=128: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-small batch=128: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-small batch=128: burn_in_shared_with_previous_run
  - google-t5/t5-small batch=128: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-small batch=1: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-small batch=1: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-small batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-small batch=1: burn_in_shared_with_previous_run
  - google-t5/t5-small batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-small batch=8: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-small batch=8: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-small batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-small batch=8: burn_in_shared_with_previous_run
  - google-t5/t5-small batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-small batch=16: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-small batch=16: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-small batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-small batch=16: burn_in_shared_with_previous_run
  - google-t5/t5-small batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-small batch=32: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-small batch=32: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-small batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-small batch=32: burn_in_shared_with_previous_run
  - google-t5/t5-small batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-small batch=64: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-small batch=64: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-small batch=64: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-small batch=64: burn_in_shared_with_previous_run
  - google-t5/t5-small batch=64: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-small batch=128: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-small batch=128: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-small batch=128: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-small batch=128: burn_in_shared_with_previous_run
  - google-t5/t5-small batch=128: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-small batch=1: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-small batch=1: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-small batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-small batch=1: burn_in_shared_with_previous_run
  - google-t5/t5-small batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-small batch=8: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-small batch=8: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-small batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-small batch=8: burn_in_shared_with_previous_run
  - google-t5/t5-small batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-small batch=16: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-small batch=16: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-small batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-small batch=16: burn_in_shared_with_previous_run
  - google-t5/t5-small batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-small batch=32: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-small batch=32: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-small batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-small batch=32: burn_in_shared_with_previous_run
  - google-t5/t5-small batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-small batch=64: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-small batch=64: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-small batch=64: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-small batch=64: burn_in_shared_with_previous_run
  - google-t5/t5-small batch=64: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-small batch=128: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-small batch=128: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-small batch=128: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-small batch=128: burn_in_shared_with_previous_run
  - google-t5/t5-small batch=128: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-small batch=1: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-small batch=1: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-small batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-small batch=1: burn_in_shared_with_previous_run
  - google-t5/t5-small batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-small batch=8: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-small batch=8: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-small batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-small batch=8: burn_in_shared_with_previous_run
  - google-t5/t5-small batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-small batch=16: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-small batch=16: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-small batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-small batch=16: burn_in_shared_with_previous_run
  - google-t5/t5-small batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-small batch=32: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-small batch=32: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-small batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-small batch=32: burn_in_shared_with_previous_run
  - google-t5/t5-small batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-small batch=64: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-small batch=64: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-small batch=64: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-small batch=64: burn_in_shared_with_previous_run
  - google-t5/t5-small batch=64: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-small batch=128: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-small batch=128: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-small batch=128: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-small batch=128: burn_in_shared_with_previous_run
  - google-t5/t5-small batch=128: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-small batch=1: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-small batch=1: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-small batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-small batch=1: burn_in_shared_with_previous_run
  - google-t5/t5-small batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-small batch=8: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-small batch=8: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-small batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-small batch=8: burn_in_shared_with_previous_run
  - google-t5/t5-small batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-small batch=16: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-small batch=16: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-small batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-small batch=16: burn_in_shared_with_previous_run
  - google-t5/t5-small batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-small batch=32: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-small batch=32: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-small batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-small batch=32: burn_in_shared_with_previous_run
  - google-t5/t5-small batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-small batch=64: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-small batch=64: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-small batch=64: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-small batch=64: burn_in_shared_with_previous_run
  - google-t5/t5-small batch=64: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-small batch=128: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-small batch=128: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-small batch=128: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-small batch=128: burn_in_shared_with_previous_run
  - google-t5/t5-small batch=128: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google/mobilenet_v2_1.0_224 batch=1: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google/mobilenet_v2_1.0_224 batch=1: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google/mobilenet_v2_1.0_224 batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google/mobilenet_v2_1.0_224 batch=1: burn_in_shared_with_previous_run
  - google/mobilenet_v2_1.0_224 batch=1: resolution differs from the validated value 224
  - google/mobilenet_v2_1.0_224 batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable
  - google/mobilenet_v2_1.0_224 batch=8: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google/mobilenet_v2_1.0_224 batch=8: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google/mobilenet_v2_1.0_224 batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google/mobilenet_v2_1.0_224 batch=8: burn_in_shared_with_previous_run
  - google/mobilenet_v2_1.0_224 batch=8: resolution differs from the validated value 224
  - google/mobilenet_v2_1.0_224 batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable
  - google/mobilenet_v2_1.0_224 batch=16: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google/mobilenet_v2_1.0_224 batch=16: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google/mobilenet_v2_1.0_224 batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google/mobilenet_v2_1.0_224 batch=16: burn_in_shared_with_previous_run
  - google/mobilenet_v2_1.0_224 batch=16: resolution differs from the validated value 224
  - google/mobilenet_v2_1.0_224 batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable
  - google/mobilenet_v2_1.0_224 batch=32: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google/mobilenet_v2_1.0_224 batch=32: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google/mobilenet_v2_1.0_224 batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google/mobilenet_v2_1.0_224 batch=32: burn_in_shared_with_previous_run
  - google/mobilenet_v2_1.0_224 batch=32: resolution differs from the validated value 224
  - google/mobilenet_v2_1.0_224 batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable
  - google/mobilenet_v2_1.0_224 batch=64: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google/mobilenet_v2_1.0_224 batch=64: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google/mobilenet_v2_1.0_224 batch=64: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google/mobilenet_v2_1.0_224 batch=64: burn_in_shared_with_previous_run
  - google/mobilenet_v2_1.0_224 batch=64: resolution differs from the validated value 224
  - google/mobilenet_v2_1.0_224 batch=64: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable
  - google/mobilenet_v2_1.0_224 batch=128: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google/mobilenet_v2_1.0_224 batch=128: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google/mobilenet_v2_1.0_224 batch=128: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google/mobilenet_v2_1.0_224 batch=128: burn_in_shared_with_previous_run
  - google/mobilenet_v2_1.0_224 batch=128: resolution differs from the validated value 224
  - google/mobilenet_v2_1.0_224 batch=128: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable
  - google/mobilenet_v2_1.0_224 batch=1: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google/mobilenet_v2_1.0_224 batch=1: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google/mobilenet_v2_1.0_224 batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google/mobilenet_v2_1.0_224 batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable
  - google/mobilenet_v2_1.0_224 batch=8: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google/mobilenet_v2_1.0_224 batch=8: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google/mobilenet_v2_1.0_224 batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google/mobilenet_v2_1.0_224 batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable
  - google/mobilenet_v2_1.0_224 batch=16: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google/mobilenet_v2_1.0_224 batch=16: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google/mobilenet_v2_1.0_224 batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google/mobilenet_v2_1.0_224 batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable
  - google/mobilenet_v2_1.0_224 batch=32: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google/mobilenet_v2_1.0_224 batch=32: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google/mobilenet_v2_1.0_224 batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google/mobilenet_v2_1.0_224 batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable
  - google/mobilenet_v2_1.0_224 batch=64: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google/mobilenet_v2_1.0_224 batch=64: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google/mobilenet_v2_1.0_224 batch=64: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google/mobilenet_v2_1.0_224 batch=64: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable
  - google/mobilenet_v2_1.0_224 batch=128: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google/mobilenet_v2_1.0_224 batch=128: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google/mobilenet_v2_1.0_224 batch=128: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google/mobilenet_v2_1.0_224 batch=128: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable
  - google/mobilenet_v2_1.0_224 batch=1: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google/mobilenet_v2_1.0_224 batch=1: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google/mobilenet_v2_1.0_224 batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google/mobilenet_v2_1.0_224 batch=1: burn_in_shared_with_previous_run
  - google/mobilenet_v2_1.0_224 batch=1: resolution differs from the validated value 224
  - google/mobilenet_v2_1.0_224 batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable
  - google/mobilenet_v2_1.0_224 batch=8: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google/mobilenet_v2_1.0_224 batch=8: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google/mobilenet_v2_1.0_224 batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google/mobilenet_v2_1.0_224 batch=8: burn_in_shared_with_previous_run
  - google/mobilenet_v2_1.0_224 batch=8: resolution differs from the validated value 224
  - google/mobilenet_v2_1.0_224 batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable
  - google/mobilenet_v2_1.0_224 batch=16: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google/mobilenet_v2_1.0_224 batch=16: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google/mobilenet_v2_1.0_224 batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google/mobilenet_v2_1.0_224 batch=16: burn_in_shared_with_previous_run
  - google/mobilenet_v2_1.0_224 batch=16: resolution differs from the validated value 224
  - google/mobilenet_v2_1.0_224 batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable
  - google/mobilenet_v2_1.0_224 batch=32: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google/mobilenet_v2_1.0_224 batch=32: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google/mobilenet_v2_1.0_224 batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google/mobilenet_v2_1.0_224 batch=32: burn_in_shared_with_previous_run
  - google/mobilenet_v2_1.0_224 batch=32: resolution differs from the validated value 224
  - google/mobilenet_v2_1.0_224 batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable
  - google/mobilenet_v2_1.0_224 batch=64: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google/mobilenet_v2_1.0_224 batch=64: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google/mobilenet_v2_1.0_224 batch=64: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google/mobilenet_v2_1.0_224 batch=64: burn_in_shared_with_previous_run
  - google/mobilenet_v2_1.0_224 batch=64: resolution differs from the validated value 224
  - google/mobilenet_v2_1.0_224 batch=64: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable
  - google/mobilenet_v2_1.0_224 batch=128: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google/mobilenet_v2_1.0_224 batch=128: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google/mobilenet_v2_1.0_224 batch=128: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google/mobilenet_v2_1.0_224 batch=128: burn_in_shared_with_previous_run
  - google/mobilenet_v2_1.0_224 batch=128: resolution differs from the validated value 224
  - google/mobilenet_v2_1.0_224 batch=128: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable
  - google/mobilenet_v2_1.0_224 batch=1: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google/mobilenet_v2_1.0_224 batch=1: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google/mobilenet_v2_1.0_224 batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google/mobilenet_v2_1.0_224 batch=1: burn_in_shared_with_previous_run
  - google/mobilenet_v2_1.0_224 batch=1: resolution differs from the validated value 224
  - google/mobilenet_v2_1.0_224 batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable
  - google/mobilenet_v2_1.0_224 batch=8: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google/mobilenet_v2_1.0_224 batch=8: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google/mobilenet_v2_1.0_224 batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google/mobilenet_v2_1.0_224 batch=8: burn_in_shared_with_previous_run
  - google/mobilenet_v2_1.0_224 batch=8: resolution differs from the validated value 224
  - google/mobilenet_v2_1.0_224 batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable
  - google/mobilenet_v2_1.0_224 batch=16: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google/mobilenet_v2_1.0_224 batch=16: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google/mobilenet_v2_1.0_224 batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google/mobilenet_v2_1.0_224 batch=16: burn_in_shared_with_previous_run
  - google/mobilenet_v2_1.0_224 batch=16: resolution differs from the validated value 224
  - google/mobilenet_v2_1.0_224 batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable
  - google/mobilenet_v2_1.0_224 batch=32: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google/mobilenet_v2_1.0_224 batch=32: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google/mobilenet_v2_1.0_224 batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google/mobilenet_v2_1.0_224 batch=32: burn_in_shared_with_previous_run
  - google/mobilenet_v2_1.0_224 batch=32: resolution differs from the validated value 224
  - google/mobilenet_v2_1.0_224 batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable
  - google/mobilenet_v2_1.0_224 batch=64: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google/mobilenet_v2_1.0_224 batch=64: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google/mobilenet_v2_1.0_224 batch=64: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google/mobilenet_v2_1.0_224 batch=64: burn_in_shared_with_previous_run
  - google/mobilenet_v2_1.0_224 batch=64: resolution differs from the validated value 224
  - google/mobilenet_v2_1.0_224 batch=64: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable
  - google/mobilenet_v2_1.0_224 batch=128: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google/mobilenet_v2_1.0_224 batch=128: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google/mobilenet_v2_1.0_224 batch=128: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google/mobilenet_v2_1.0_224 batch=128: burn_in_shared_with_previous_run
  - google/mobilenet_v2_1.0_224 batch=128: resolution differs from the validated value 224
  - google/mobilenet_v2_1.0_224 batch=128: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable
  - google/vit-large-patch16-224 batch=1: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google/vit-large-patch16-224 batch=1: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google/vit-large-patch16-224 batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google/vit-large-patch16-224 batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable
  - google/vit-large-patch16-224 batch=8: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google/vit-large-patch16-224 batch=8: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google/vit-large-patch16-224 batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google/vit-large-patch16-224 batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable
  - google/vit-large-patch16-224 batch=16: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google/vit-large-patch16-224 batch=16: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google/vit-large-patch16-224 batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google/vit-large-patch16-224 batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable
  - google/vit-large-patch16-224 batch=32: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google/vit-large-patch16-224 batch=32: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google/vit-large-patch16-224 batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google/vit-large-patch16-224 batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable
  - google/vit-large-patch16-224 batch=32: py_warning:UserWarning:thermal_warm_zone: 75C >= slowdown threshold - 8C = 75C (sustained window 10)
  - google/vit-large-patch16-224 batch=64: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google/vit-large-patch16-224 batch=64: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google/vit-large-patch16-224 batch=64: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google/vit-large-patch16-224 batch=64: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable
  - google/vit-large-patch16-224 batch=128: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google/vit-large-patch16-224 batch=128: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google/vit-large-patch16-224 batch=128: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google/vit-large-patch16-224 batch=128: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable
  - microsoft/resnet-18 batch=1: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - microsoft/resnet-18 batch=1: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - microsoft/resnet-18 batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - microsoft/resnet-18 batch=1: burn_in_shared_with_previous_run
  - microsoft/resnet-18 batch=1: resolution differs from the validated value 224
  - microsoft/resnet-18 batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable
  - microsoft/resnet-18 batch=8: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - microsoft/resnet-18 batch=8: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - microsoft/resnet-18 batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - microsoft/resnet-18 batch=8: burn_in_shared_with_previous_run
  - microsoft/resnet-18 batch=8: resolution differs from the validated value 224
  - microsoft/resnet-18 batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable
  - microsoft/resnet-18 batch=16: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - microsoft/resnet-18 batch=16: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - microsoft/resnet-18 batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - microsoft/resnet-18 batch=16: burn_in_shared_with_previous_run
  - microsoft/resnet-18 batch=16: resolution differs from the validated value 224
  - microsoft/resnet-18 batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable
  - microsoft/resnet-18 batch=32: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - microsoft/resnet-18 batch=32: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - microsoft/resnet-18 batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - microsoft/resnet-18 batch=32: burn_in_shared_with_previous_run
  - microsoft/resnet-18 batch=32: resolution differs from the validated value 224
  - microsoft/resnet-18 batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable
  - microsoft/resnet-18 batch=64: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - microsoft/resnet-18 batch=64: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - microsoft/resnet-18 batch=64: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - microsoft/resnet-18 batch=64: burn_in_shared_with_previous_run
  - microsoft/resnet-18 batch=64: resolution differs from the validated value 224
  - microsoft/resnet-18 batch=64: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable
  - microsoft/resnet-18 batch=128: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - microsoft/resnet-18 batch=128: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - microsoft/resnet-18 batch=128: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - microsoft/resnet-18 batch=128: burn_in_shared_with_previous_run
  - microsoft/resnet-18 batch=128: resolution differs from the validated value 224
  - microsoft/resnet-18 batch=128: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable
  - microsoft/resnet-18 batch=1: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - microsoft/resnet-18 batch=1: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - microsoft/resnet-18 batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - microsoft/resnet-18 batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable
  - microsoft/resnet-18 batch=8: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - microsoft/resnet-18 batch=8: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - microsoft/resnet-18 batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - microsoft/resnet-18 batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable
  - microsoft/resnet-18 batch=16: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - microsoft/resnet-18 batch=16: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - microsoft/resnet-18 batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - microsoft/resnet-18 batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable
  - microsoft/resnet-18 batch=32: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - microsoft/resnet-18 batch=32: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - microsoft/resnet-18 batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - microsoft/resnet-18 batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable
  - microsoft/resnet-18 batch=32: py_warning:UserWarning:thermal_warm_zone: 75C >= slowdown threshold - 8C = 75C (sustained window 9)
  - microsoft/resnet-18 batch=64: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - microsoft/resnet-18 batch=64: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - microsoft/resnet-18 batch=64: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - microsoft/resnet-18 batch=64: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable
  - microsoft/resnet-18 batch=128: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - microsoft/resnet-18 batch=128: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - microsoft/resnet-18 batch=128: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - microsoft/resnet-18 batch=128: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable
  - microsoft/resnet-18 batch=1: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - microsoft/resnet-18 batch=1: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - microsoft/resnet-18 batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - microsoft/resnet-18 batch=1: burn_in_shared_with_previous_run
  - microsoft/resnet-18 batch=1: resolution differs from the validated value 224
  - microsoft/resnet-18 batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable
  - microsoft/resnet-18 batch=8: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - microsoft/resnet-18 batch=8: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - microsoft/resnet-18 batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - microsoft/resnet-18 batch=8: burn_in_shared_with_previous_run
  - microsoft/resnet-18 batch=8: resolution differs from the validated value 224
  - microsoft/resnet-18 batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable
  - microsoft/resnet-18 batch=16: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - microsoft/resnet-18 batch=16: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - microsoft/resnet-18 batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - microsoft/resnet-18 batch=16: burn_in_shared_with_previous_run
  - microsoft/resnet-18 batch=16: resolution differs from the validated value 224
  - microsoft/resnet-18 batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable
  - microsoft/resnet-18 batch=32: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - microsoft/resnet-18 batch=32: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - microsoft/resnet-18 batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - microsoft/resnet-18 batch=32: burn_in_shared_with_previous_run
  - microsoft/resnet-18 batch=32: resolution differs from the validated value 224
  - microsoft/resnet-18 batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable
  - microsoft/resnet-18 batch=64: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - microsoft/resnet-18 batch=64: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - microsoft/resnet-18 batch=64: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - microsoft/resnet-18 batch=64: burn_in_shared_with_previous_run
  - microsoft/resnet-18 batch=64: resolution differs from the validated value 224
  - microsoft/resnet-18 batch=64: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable
  - microsoft/resnet-18 batch=128: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - microsoft/resnet-18 batch=128: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - microsoft/resnet-18 batch=128: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - microsoft/resnet-18 batch=128: burn_in_shared_with_previous_run
  - microsoft/resnet-18 batch=128: resolution differs from the validated value 224
  - microsoft/resnet-18 batch=128: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable
  - microsoft/resnet-18 batch=1: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - microsoft/resnet-18 batch=1: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - microsoft/resnet-18 batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - microsoft/resnet-18 batch=1: burn_in_shared_with_previous_run
  - microsoft/resnet-18 batch=1: resolution differs from the validated value 224
  - microsoft/resnet-18 batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable
  - microsoft/resnet-18 batch=8: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - microsoft/resnet-18 batch=8: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - microsoft/resnet-18 batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - microsoft/resnet-18 batch=8: burn_in_shared_with_previous_run
  - microsoft/resnet-18 batch=8: resolution differs from the validated value 224
  - microsoft/resnet-18 batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable
  - microsoft/resnet-18 batch=16: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - microsoft/resnet-18 batch=16: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - microsoft/resnet-18 batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - microsoft/resnet-18 batch=16: burn_in_shared_with_previous_run
  - microsoft/resnet-18 batch=16: resolution differs from the validated value 224
  - microsoft/resnet-18 batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable
  - microsoft/resnet-18 batch=32: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - microsoft/resnet-18 batch=32: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - microsoft/resnet-18 batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - microsoft/resnet-18 batch=32: burn_in_shared_with_previous_run
  - microsoft/resnet-18 batch=32: resolution differs from the validated value 224
  - microsoft/resnet-18 batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable
  - microsoft/resnet-18 batch=64: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - microsoft/resnet-18 batch=64: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - microsoft/resnet-18 batch=64: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - microsoft/resnet-18 batch=64: burn_in_shared_with_previous_run
  - microsoft/resnet-18 batch=64: resolution differs from the validated value 224
  - microsoft/resnet-18 batch=64: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable
  - microsoft/resnet-18 batch=128: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - microsoft/resnet-18 batch=128: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - microsoft/resnet-18 batch=128: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - microsoft/resnet-18 batch=128: burn_in_shared_with_previous_run
  - microsoft/resnet-18 batch=128: resolution differs from the validated value 224
  - microsoft/resnet-18 batch=128: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable
  - microsoft/resnet-50 batch=1: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - microsoft/resnet-50 batch=1: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - microsoft/resnet-50 batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - microsoft/resnet-50 batch=1: burn_in_shared_with_previous_run
  - microsoft/resnet-50 batch=1: resolution differs from the validated value 224
  - microsoft/resnet-50 batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable
  - microsoft/resnet-50 batch=8: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - microsoft/resnet-50 batch=8: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - microsoft/resnet-50 batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - microsoft/resnet-50 batch=8: burn_in_shared_with_previous_run
  - microsoft/resnet-50 batch=8: resolution differs from the validated value 224
  - microsoft/resnet-50 batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable
  - microsoft/resnet-50 batch=16: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - microsoft/resnet-50 batch=16: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - microsoft/resnet-50 batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - microsoft/resnet-50 batch=16: burn_in_shared_with_previous_run
  - microsoft/resnet-50 batch=16: resolution differs from the validated value 224
  - microsoft/resnet-50 batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable
  - microsoft/resnet-50 batch=32: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - microsoft/resnet-50 batch=32: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - microsoft/resnet-50 batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - microsoft/resnet-50 batch=32: burn_in_shared_with_previous_run
  - microsoft/resnet-50 batch=32: resolution differs from the validated value 224
  - microsoft/resnet-50 batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable
  - microsoft/resnet-50 batch=64: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - microsoft/resnet-50 batch=64: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - microsoft/resnet-50 batch=64: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - microsoft/resnet-50 batch=64: burn_in_shared_with_previous_run
  - microsoft/resnet-50 batch=64: resolution differs from the validated value 224
  - microsoft/resnet-50 batch=64: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable
  - microsoft/resnet-50 batch=128: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - microsoft/resnet-50 batch=128: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - microsoft/resnet-50 batch=128: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - microsoft/resnet-50 batch=128: burn_in_shared_with_previous_run
  - microsoft/resnet-50 batch=128: resolution differs from the validated value 224
  - microsoft/resnet-50 batch=128: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable
  - microsoft/resnet-50 batch=1: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - microsoft/resnet-50 batch=1: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - microsoft/resnet-50 batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - microsoft/resnet-50 batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable
  - microsoft/resnet-50 batch=8: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - microsoft/resnet-50 batch=8: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - microsoft/resnet-50 batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - microsoft/resnet-50 batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable
  - microsoft/resnet-50 batch=16: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - microsoft/resnet-50 batch=16: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - microsoft/resnet-50 batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - microsoft/resnet-50 batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable
  - microsoft/resnet-50 batch=32: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - microsoft/resnet-50 batch=32: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - microsoft/resnet-50 batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - microsoft/resnet-50 batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable
  - microsoft/resnet-50 batch=64: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - microsoft/resnet-50 batch=64: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - microsoft/resnet-50 batch=64: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - microsoft/resnet-50 batch=64: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable
  - microsoft/resnet-50 batch=128: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - microsoft/resnet-50 batch=128: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - microsoft/resnet-50 batch=128: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - microsoft/resnet-50 batch=128: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable
  - microsoft/resnet-50 batch=1: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - microsoft/resnet-50 batch=1: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - microsoft/resnet-50 batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - microsoft/resnet-50 batch=1: burn_in_shared_with_previous_run
  - microsoft/resnet-50 batch=1: resolution differs from the validated value 224
  - microsoft/resnet-50 batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable
  - microsoft/resnet-50 batch=8: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - microsoft/resnet-50 batch=8: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - microsoft/resnet-50 batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - microsoft/resnet-50 batch=8: burn_in_shared_with_previous_run
  - microsoft/resnet-50 batch=8: resolution differs from the validated value 224
  - microsoft/resnet-50 batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable
  - microsoft/resnet-50 batch=16: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - microsoft/resnet-50 batch=16: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - microsoft/resnet-50 batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - microsoft/resnet-50 batch=16: burn_in_shared_with_previous_run
  - microsoft/resnet-50 batch=16: resolution differs from the validated value 224
  - microsoft/resnet-50 batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable
  - microsoft/resnet-50 batch=32: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - microsoft/resnet-50 batch=32: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - microsoft/resnet-50 batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - microsoft/resnet-50 batch=32: burn_in_shared_with_previous_run
  - microsoft/resnet-50 batch=32: resolution differs from the validated value 224
  - microsoft/resnet-50 batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable
  - microsoft/resnet-50 batch=64: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - microsoft/resnet-50 batch=64: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - microsoft/resnet-50 batch=64: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - microsoft/resnet-50 batch=64: burn_in_shared_with_previous_run
  - microsoft/resnet-50 batch=64: resolution differs from the validated value 224
  - microsoft/resnet-50 batch=64: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable
  - microsoft/resnet-50 batch=128: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - microsoft/resnet-50 batch=128: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - microsoft/resnet-50 batch=128: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - microsoft/resnet-50 batch=128: burn_in_shared_with_previous_run
  - microsoft/resnet-50 batch=128: resolution differs from the validated value 224
  - microsoft/resnet-50 batch=128: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable
  - microsoft/resnet-50 batch=1: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - microsoft/resnet-50 batch=1: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - microsoft/resnet-50 batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - microsoft/resnet-50 batch=1: burn_in_shared_with_previous_run
  - microsoft/resnet-50 batch=1: resolution differs from the validated value 224
  - microsoft/resnet-50 batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable
  - microsoft/resnet-50 batch=8: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - microsoft/resnet-50 batch=8: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - microsoft/resnet-50 batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - microsoft/resnet-50 batch=8: burn_in_shared_with_previous_run
  - microsoft/resnet-50 batch=8: resolution differs from the validated value 224
  - microsoft/resnet-50 batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable
  - microsoft/resnet-50 batch=16: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - microsoft/resnet-50 batch=16: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - microsoft/resnet-50 batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - microsoft/resnet-50 batch=16: burn_in_shared_with_previous_run
  - microsoft/resnet-50 batch=16: resolution differs from the validated value 224
  - microsoft/resnet-50 batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable
  - microsoft/resnet-50 batch=32: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - microsoft/resnet-50 batch=32: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - microsoft/resnet-50 batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - microsoft/resnet-50 batch=32: burn_in_shared_with_previous_run
  - microsoft/resnet-50 batch=32: resolution differs from the validated value 224
  - microsoft/resnet-50 batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable
  - microsoft/resnet-50 batch=64: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - microsoft/resnet-50 batch=64: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - microsoft/resnet-50 batch=64: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - microsoft/resnet-50 batch=64: burn_in_shared_with_previous_run
  - microsoft/resnet-50 batch=64: resolution differs from the validated value 224
  - microsoft/resnet-50 batch=64: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable
  - microsoft/resnet-50 batch=128: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - microsoft/resnet-50 batch=128: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - microsoft/resnet-50 batch=128: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - microsoft/resnet-50 batch=128: burn_in_shared_with_previous_run
  - microsoft/resnet-50 batch=128: resolution differs from the validated value 224
  - microsoft/resnet-50 batch=128: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable
  - openai-community/gpt2 batch=1: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2 batch=1: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2 batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2 batch=1: burn_in_shared_with_previous_run
  - openai-community/gpt2 batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2 batch=8: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2 batch=8: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2 batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2 batch=8: burn_in_shared_with_previous_run
  - openai-community/gpt2 batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2 batch=16: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2 batch=16: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2 batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2 batch=16: burn_in_shared_with_previous_run
  - openai-community/gpt2 batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2 batch=32: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2 batch=32: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2 batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2 batch=32: burn_in_shared_with_previous_run
  - openai-community/gpt2 batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2 batch=64: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2 batch=64: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2 batch=64: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2 batch=64: burn_in_shared_with_previous_run
  - openai-community/gpt2 batch=64: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2 batch=128: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2 batch=128: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2 batch=128: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2 batch=128: burn_in_shared_with_previous_run
  - openai-community/gpt2 batch=128: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2 batch=1: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2 batch=1: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2 batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2 batch=1: py_warning:UserWarning:thermal_warm_zone: 75C >= slowdown threshold - 8C = 75C (generate burn-in call 57)
  - openai-community/gpt2 batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2 batch=8: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2 batch=8: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2 batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2 batch=8: py_warning:UserWarning:thermal_warm_zone: 75C >= slowdown threshold - 8C = 75C (generate burn-in call 57)
  - openai-community/gpt2 batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2 batch=16: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2 batch=16: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2 batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2 batch=16: py_warning:UserWarning:thermal_warm_zone: 75C >= slowdown threshold - 8C = 75C (generate burn-in call 57)
  - openai-community/gpt2 batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2 batch=32: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2 batch=32: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2 batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2 batch=32: py_warning:UserWarning:thermal_warm_zone: 75C >= slowdown threshold - 8C = 75C (generate burn-in call 57)
  - openai-community/gpt2 batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2 batch=32: py_warning:UserWarning:thermal_warm_zone: 75C >= slowdown threshold - 8C = 75C (generate sustained call 180)
  - openai-community/gpt2 batch=64: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2 batch=64: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2 batch=64: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2 batch=64: py_warning:UserWarning:thermal_warm_zone: 75C >= slowdown threshold - 8C = 75C (generate burn-in call 57)
  - openai-community/gpt2 batch=64: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2 batch=128: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2 batch=128: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2 batch=128: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2 batch=128: py_warning:UserWarning:thermal_warm_zone: 75C >= slowdown threshold - 8C = 75C (generate burn-in call 57)
  - openai-community/gpt2 batch=128: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2 batch=1: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2 batch=1: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2 batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2 batch=1: burn_in_shared_with_previous_run
  - openai-community/gpt2 batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2 batch=8: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2 batch=8: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2 batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2 batch=8: burn_in_shared_with_previous_run
  - openai-community/gpt2 batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2 batch=16: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2 batch=16: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2 batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2 batch=16: burn_in_shared_with_previous_run
  - openai-community/gpt2 batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2 batch=32: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2 batch=32: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2 batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2 batch=32: burn_in_shared_with_previous_run
  - openai-community/gpt2 batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2 batch=64: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2 batch=64: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2 batch=64: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2 batch=64: burn_in_shared_with_previous_run
  - openai-community/gpt2 batch=64: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2 batch=128: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2 batch=128: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2 batch=128: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2 batch=128: burn_in_shared_with_previous_run
  - openai-community/gpt2 batch=128: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2 batch=1: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2 batch=1: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2 batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2 batch=1: burn_in_shared_with_previous_run
  - openai-community/gpt2 batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2 batch=8: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2 batch=8: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2 batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2 batch=8: burn_in_shared_with_previous_run
  - openai-community/gpt2 batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2 batch=16: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2 batch=16: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2 batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2 batch=16: burn_in_shared_with_previous_run
  - openai-community/gpt2 batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2 batch=32: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2 batch=32: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2 batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2 batch=32: burn_in_shared_with_previous_run
  - openai-community/gpt2 batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2 batch=64: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2 batch=64: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2 batch=64: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2 batch=64: burn_in_shared_with_previous_run
  - openai-community/gpt2 batch=64: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2 batch=128: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2 batch=128: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2 batch=128: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2 batch=128: burn_in_shared_with_previous_run
  - openai-community/gpt2 batch=128: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2 batch=1: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2 batch=1: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2 batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2 batch=1: burn_in_shared_with_previous_run
  - openai-community/gpt2 batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2 batch=8: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2 batch=8: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2 batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2 batch=8: burn_in_shared_with_previous_run
  - openai-community/gpt2 batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2 batch=16: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2 batch=16: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2 batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2 batch=16: burn_in_shared_with_previous_run
  - openai-community/gpt2 batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2 batch=32: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2 batch=32: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2 batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2 batch=32: burn_in_shared_with_previous_run
  - openai-community/gpt2 batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2 batch=64: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2 batch=64: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2 batch=64: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2 batch=64: burn_in_shared_with_previous_run
  - openai-community/gpt2 batch=64: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2 batch=128: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2 batch=128: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2 batch=128: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2 batch=128: burn_in_shared_with_previous_run
  - openai-community/gpt2 batch=128: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2 batch=1: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2 batch=1: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2 batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2 batch=1: burn_in_shared_with_previous_run
  - openai-community/gpt2 batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2 batch=8: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2 batch=8: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2 batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2 batch=8: burn_in_shared_with_previous_run
  - openai-community/gpt2 batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2 batch=16: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2 batch=16: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2 batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2 batch=16: burn_in_shared_with_previous_run
  - openai-community/gpt2 batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2 batch=32: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2 batch=32: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2 batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2 batch=32: burn_in_shared_with_previous_run
  - openai-community/gpt2 batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2 batch=64: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2 batch=64: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2 batch=64: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2 batch=64: burn_in_shared_with_previous_run
  - openai-community/gpt2 batch=64: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2 batch=128: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2 batch=128: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2 batch=128: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2 batch=128: burn_in_shared_with_previous_run
  - openai-community/gpt2 batch=128: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2 batch=1: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2 batch=1: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2 batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2 batch=1: burn_in_shared_with_previous_run
  - openai-community/gpt2 batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2 batch=8: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2 batch=8: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2 batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2 batch=8: burn_in_shared_with_previous_run
  - openai-community/gpt2 batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2 batch=16: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2 batch=16: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2 batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2 batch=16: burn_in_shared_with_previous_run
  - openai-community/gpt2 batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2 batch=32: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2 batch=32: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2 batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2 batch=32: burn_in_shared_with_previous_run
  - openai-community/gpt2 batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2 batch=64: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2 batch=64: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2 batch=64: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2 batch=64: burn_in_shared_with_previous_run
  - openai-community/gpt2 batch=64: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2 batch=128: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2 batch=128: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2 batch=128: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2 batch=128: burn_in_shared_with_previous_run
  - openai-community/gpt2 batch=128: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2 batch=1: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2 batch=1: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2 batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2 batch=1: burn_in_shared_with_previous_run
  - openai-community/gpt2 batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2 batch=8: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2 batch=8: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2 batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2 batch=8: burn_in_shared_with_previous_run
  - openai-community/gpt2 batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2 batch=16: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2 batch=16: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2 batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2 batch=16: burn_in_shared_with_previous_run
  - openai-community/gpt2 batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2 batch=32: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2 batch=32: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2 batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2 batch=32: burn_in_shared_with_previous_run
  - openai-community/gpt2 batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2 batch=64: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2 batch=64: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2 batch=64: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2 batch=64: burn_in_shared_with_previous_run
  - openai-community/gpt2 batch=64: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2 batch=128: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2 batch=128: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2 batch=128: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2 batch=128: burn_in_shared_with_previous_run
  - openai-community/gpt2 batch=128: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2 batch=1: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2 batch=1: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2 batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2 batch=1: burn_in_shared_with_previous_run
  - openai-community/gpt2 batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2 batch=8: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2 batch=8: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2 batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2 batch=8: burn_in_shared_with_previous_run
  - openai-community/gpt2 batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2 batch=16: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2 batch=16: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2 batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2 batch=16: burn_in_shared_with_previous_run
  - openai-community/gpt2 batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2 batch=32: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2 batch=32: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2 batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2 batch=32: burn_in_shared_with_previous_run
  - openai-community/gpt2 batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2 batch=64: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2 batch=64: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2 batch=64: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2 batch=64: burn_in_shared_with_previous_run
  - openai-community/gpt2 batch=64: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2 batch=128: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2 batch=128: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2 batch=128: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2 batch=128: burn_in_shared_with_previous_run
  - openai-community/gpt2 batch=128: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-medium batch=1: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2-medium batch=1: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2-medium batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-medium batch=1: burn_in_shared_with_previous_run
  - openai-community/gpt2-medium batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-medium batch=8: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2-medium batch=8: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2-medium batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-medium batch=8: burn_in_shared_with_previous_run
  - openai-community/gpt2-medium batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-medium batch=16: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2-medium batch=16: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2-medium batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-medium batch=16: burn_in_shared_with_previous_run
  - openai-community/gpt2-medium batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-medium batch=32: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2-medium batch=32: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2-medium batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-medium batch=32: burn_in_shared_with_previous_run
  - openai-community/gpt2-medium batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-medium batch=64: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2-medium batch=64: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2-medium batch=64: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-medium batch=64: burn_in_shared_with_previous_run
  - openai-community/gpt2-medium batch=64: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-medium batch=128: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2-medium batch=128: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2-medium batch=128: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-medium batch=128: burn_in_shared_with_previous_run
  - openai-community/gpt2-medium batch=128: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-medium batch=1: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2-medium batch=1: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2-medium batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-medium batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-medium batch=8: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2-medium batch=8: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2-medium batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-medium batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-medium batch=16: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2-medium batch=16: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2-medium batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-medium batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-medium batch=32: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2-medium batch=32: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2-medium batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-medium batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-medium batch=64: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2-medium batch=64: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2-medium batch=64: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-medium batch=64: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-medium batch=128: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2-medium batch=128: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2-medium batch=128: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-medium batch=128: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-medium batch=1: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2-medium batch=1: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2-medium batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-medium batch=1: burn_in_shared_with_previous_run
  - openai-community/gpt2-medium batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-medium batch=8: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2-medium batch=8: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2-medium batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-medium batch=8: burn_in_shared_with_previous_run
  - openai-community/gpt2-medium batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-medium batch=16: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2-medium batch=16: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2-medium batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-medium batch=16: burn_in_shared_with_previous_run
  - openai-community/gpt2-medium batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-medium batch=32: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2-medium batch=32: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2-medium batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-medium batch=32: burn_in_shared_with_previous_run
  - openai-community/gpt2-medium batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-medium batch=64: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2-medium batch=64: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2-medium batch=64: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-medium batch=64: burn_in_shared_with_previous_run
  - openai-community/gpt2-medium batch=64: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-medium batch=128: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2-medium batch=128: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2-medium batch=128: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-medium batch=128: burn_in_shared_with_previous_run
  - openai-community/gpt2-medium batch=128: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-medium batch=1: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2-medium batch=1: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2-medium batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-medium batch=1: burn_in_shared_with_previous_run
  - openai-community/gpt2-medium batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-medium batch=8: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2-medium batch=8: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2-medium batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-medium batch=8: burn_in_shared_with_previous_run
  - openai-community/gpt2-medium batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-medium batch=16: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2-medium batch=16: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2-medium batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-medium batch=16: burn_in_shared_with_previous_run
  - openai-community/gpt2-medium batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-medium batch=32: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2-medium batch=32: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2-medium batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-medium batch=32: burn_in_shared_with_previous_run
  - openai-community/gpt2-medium batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-medium batch=64: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2-medium batch=64: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2-medium batch=64: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-medium batch=64: burn_in_shared_with_previous_run
  - openai-community/gpt2-medium batch=64: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-medium batch=128: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2-medium batch=128: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2-medium batch=128: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-medium batch=128: burn_in_shared_with_previous_run
  - openai-community/gpt2-medium batch=128: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-medium batch=1: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2-medium batch=1: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2-medium batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-medium batch=1: burn_in_shared_with_previous_run
  - openai-community/gpt2-medium batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-medium batch=8: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2-medium batch=8: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2-medium batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-medium batch=8: burn_in_shared_with_previous_run
  - openai-community/gpt2-medium batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-medium batch=16: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2-medium batch=16: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2-medium batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-medium batch=16: burn_in_shared_with_previous_run
  - openai-community/gpt2-medium batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-medium batch=32: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2-medium batch=32: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2-medium batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-medium batch=32: burn_in_shared_with_previous_run
  - openai-community/gpt2-medium batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-medium batch=64: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2-medium batch=64: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2-medium batch=64: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-medium batch=64: burn_in_shared_with_previous_run
  - openai-community/gpt2-medium batch=64: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-medium batch=128: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2-medium batch=128: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2-medium batch=128: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-medium batch=128: burn_in_shared_with_previous_run
  - openai-community/gpt2-medium batch=128: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-medium batch=1: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2-medium batch=1: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2-medium batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-medium batch=1: burn_in_shared_with_previous_run
  - openai-community/gpt2-medium batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-medium batch=8: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2-medium batch=8: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2-medium batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-medium batch=8: burn_in_shared_with_previous_run
  - openai-community/gpt2-medium batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-medium batch=16: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2-medium batch=16: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2-medium batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-medium batch=16: burn_in_shared_with_previous_run
  - openai-community/gpt2-medium batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-medium batch=32: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2-medium batch=32: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2-medium batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-medium batch=32: burn_in_shared_with_previous_run
  - openai-community/gpt2-medium batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-medium batch=64: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2-medium batch=64: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2-medium batch=64: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-medium batch=64: burn_in_shared_with_previous_run
  - openai-community/gpt2-medium batch=64: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-medium batch=128: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2-medium batch=128: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2-medium batch=128: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-medium batch=128: burn_in_shared_with_previous_run
  - openai-community/gpt2-medium batch=128: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-medium batch=1: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2-medium batch=1: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2-medium batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-medium batch=1: burn_in_shared_with_previous_run
  - openai-community/gpt2-medium batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-medium batch=8: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2-medium batch=8: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2-medium batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-medium batch=8: burn_in_shared_with_previous_run
  - openai-community/gpt2-medium batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-medium batch=16: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2-medium batch=16: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2-medium batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-medium batch=16: burn_in_shared_with_previous_run
  - openai-community/gpt2-medium batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-medium batch=32: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2-medium batch=32: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2-medium batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-medium batch=32: burn_in_shared_with_previous_run
  - openai-community/gpt2-medium batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-medium batch=64: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2-medium batch=64: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2-medium batch=64: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-medium batch=64: burn_in_shared_with_previous_run
  - openai-community/gpt2-medium batch=64: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-medium batch=128: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2-medium batch=128: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2-medium batch=128: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-medium batch=128: burn_in_shared_with_previous_run
  - openai-community/gpt2-medium batch=128: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-medium batch=1: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2-medium batch=1: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2-medium batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-medium batch=1: burn_in_shared_with_previous_run
  - openai-community/gpt2-medium batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-medium batch=8: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2-medium batch=8: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2-medium batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-medium batch=8: burn_in_shared_with_previous_run
  - openai-community/gpt2-medium batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-medium batch=16: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2-medium batch=16: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2-medium batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-medium batch=16: burn_in_shared_with_previous_run
  - openai-community/gpt2-medium batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-medium batch=32: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2-medium batch=32: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2-medium batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-medium batch=32: burn_in_shared_with_previous_run
  - openai-community/gpt2-medium batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-medium batch=64: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2-medium batch=64: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2-medium batch=64: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-medium batch=64: burn_in_shared_with_previous_run
  - openai-community/gpt2-medium batch=64: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-medium batch=128: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2-medium batch=128: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2-medium batch=128: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-medium batch=128: burn_in_shared_with_previous_run
  - openai-community/gpt2-medium batch=128: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-medium batch=1: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2-medium batch=1: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2-medium batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-medium batch=1: burn_in_shared_with_previous_run
  - openai-community/gpt2-medium batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-medium batch=8: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2-medium batch=8: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2-medium batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-medium batch=8: burn_in_shared_with_previous_run
  - openai-community/gpt2-medium batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-medium batch=16: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2-medium batch=16: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2-medium batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-medium batch=16: burn_in_shared_with_previous_run
  - openai-community/gpt2-medium batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-medium batch=32: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2-medium batch=32: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2-medium batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-medium batch=32: burn_in_shared_with_previous_run
  - openai-community/gpt2-medium batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-medium batch=64: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2-medium batch=64: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2-medium batch=64: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-medium batch=64: burn_in_shared_with_previous_run
  - openai-community/gpt2-medium batch=64: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-medium batch=128: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2-medium batch=128: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2-medium batch=128: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-medium batch=128: burn_in_shared_with_previous_run
  - openai-community/gpt2-medium batch=128: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-xl batch=1: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2-xl batch=1: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2-xl batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-xl batch=1: burn_in_shared_with_previous_run
  - openai-community/gpt2-xl batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-xl batch=8: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2-xl batch=8: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2-xl batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-xl batch=8: burn_in_shared_with_previous_run
  - openai-community/gpt2-xl batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-xl batch=16: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2-xl batch=16: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2-xl batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-xl batch=16: burn_in_shared_with_previous_run
  - openai-community/gpt2-xl batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-xl batch=32: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2-xl batch=32: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2-xl batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-xl batch=32: burn_in_shared_with_previous_run
  - openai-community/gpt2-xl batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-xl batch=64: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2-xl batch=64: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2-xl batch=64: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-xl batch=64: burn_in_shared_with_previous_run
  - openai-community/gpt2-xl batch=64: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-xl batch=128: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2-xl batch=128: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2-xl batch=128: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-xl batch=128: burn_in_shared_with_previous_run
  - openai-community/gpt2-xl batch=128: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-xl batch=1: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2-xl batch=1: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2-xl batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-xl batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-xl batch=8: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2-xl batch=8: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2-xl batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-xl batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-xl batch=16: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2-xl batch=16: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2-xl batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-xl batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-xl batch=32: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2-xl batch=32: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2-xl batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-xl batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-xl batch=64: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2-xl batch=64: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2-xl batch=64: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-xl batch=64: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-xl batch=1: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2-xl batch=1: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2-xl batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-xl batch=1: burn_in_shared_with_previous_run
  - openai-community/gpt2-xl batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-xl batch=8: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2-xl batch=8: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2-xl batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-xl batch=8: burn_in_shared_with_previous_run
  - openai-community/gpt2-xl batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-xl batch=16: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2-xl batch=16: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2-xl batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-xl batch=16: burn_in_shared_with_previous_run
  - openai-community/gpt2-xl batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-xl batch=32: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2-xl batch=32: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2-xl batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-xl batch=32: burn_in_shared_with_previous_run
  - openai-community/gpt2-xl batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-xl batch=1: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2-xl batch=1: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2-xl batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-xl batch=1: burn_in_shared_with_previous_run
  - openai-community/gpt2-xl batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-xl batch=8: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2-xl batch=8: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2-xl batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-xl batch=8: burn_in_shared_with_previous_run
  - openai-community/gpt2-xl batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-xl batch=16: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2-xl batch=16: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2-xl batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-xl batch=16: burn_in_shared_with_previous_run
  - openai-community/gpt2-xl batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-xl batch=32: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2-xl batch=32: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2-xl batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-xl batch=32: burn_in_shared_with_previous_run
  - openai-community/gpt2-xl batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-xl batch=64: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2-xl batch=64: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2-xl batch=64: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-xl batch=64: burn_in_shared_with_previous_run
  - openai-community/gpt2-xl batch=64: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-xl batch=1: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2-xl batch=1: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2-xl batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-xl batch=1: burn_in_shared_with_previous_run
  - openai-community/gpt2-xl batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-xl batch=8: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2-xl batch=8: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2-xl batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-xl batch=8: burn_in_shared_with_previous_run
  - openai-community/gpt2-xl batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-xl batch=16: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2-xl batch=16: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2-xl batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-xl batch=16: burn_in_shared_with_previous_run
  - openai-community/gpt2-xl batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-xl batch=32: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2-xl batch=32: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2-xl batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-xl batch=32: burn_in_shared_with_previous_run
  - openai-community/gpt2-xl batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-xl batch=64: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2-xl batch=64: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2-xl batch=64: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-xl batch=64: burn_in_shared_with_previous_run
  - openai-community/gpt2-xl batch=64: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-xl batch=1: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2-xl batch=1: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2-xl batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-xl batch=1: burn_in_shared_with_previous_run
  - openai-community/gpt2-xl batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-xl batch=8: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2-xl batch=8: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2-xl batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-xl batch=8: burn_in_shared_with_previous_run
  - openai-community/gpt2-xl batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-xl batch=16: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2-xl batch=16: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2-xl batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-xl batch=16: burn_in_shared_with_previous_run
  - openai-community/gpt2-xl batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-xl batch=32: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2-xl batch=32: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2-xl batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-xl batch=32: burn_in_shared_with_previous_run
  - openai-community/gpt2-xl batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-xl batch=1: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2-xl batch=1: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2-xl batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-xl batch=1: burn_in_shared_with_previous_run
  - openai-community/gpt2-xl batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-xl batch=8: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2-xl batch=8: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2-xl batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-xl batch=8: burn_in_shared_with_previous_run
  - openai-community/gpt2-xl batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-xl batch=16: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2-xl batch=16: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2-xl batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-xl batch=16: burn_in_shared_with_previous_run
  - openai-community/gpt2-xl batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-xl batch=32: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2-xl batch=32: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2-xl batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-xl batch=32: burn_in_shared_with_previous_run
  - openai-community/gpt2-xl batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-xl batch=64: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2-xl batch=64: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2-xl batch=64: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-xl batch=64: burn_in_shared_with_previous_run
  - openai-community/gpt2-xl batch=64: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-xl batch=1: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2-xl batch=1: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2-xl batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-xl batch=1: burn_in_shared_with_previous_run
  - openai-community/gpt2-xl batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-xl batch=8: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2-xl batch=8: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2-xl batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-xl batch=8: burn_in_shared_with_previous_run
  - openai-community/gpt2-xl batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-xl batch=16: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2-xl batch=16: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2-xl batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-xl batch=16: burn_in_shared_with_previous_run
  - openai-community/gpt2-xl batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-xl batch=32: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2-xl batch=32: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2-xl batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-xl batch=32: burn_in_shared_with_previous_run
  - openai-community/gpt2-xl batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-xl batch=1: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2-xl batch=1: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2-xl batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-xl batch=1: burn_in_shared_with_previous_run
  - openai-community/gpt2-xl batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-xl batch=8: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2-xl batch=8: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2-xl batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-xl batch=8: burn_in_shared_with_previous_run
  - openai-community/gpt2-xl batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-xl batch=16: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2-xl batch=16: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2-xl batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-xl batch=16: burn_in_shared_with_previous_run
  - openai-community/gpt2-xl batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-xl batch=32: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2-xl batch=32: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2-xl batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 92 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-xl batch=32: burn_in_shared_with_previous_run
  - openai-community/gpt2-xl batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
- OOM이 난 배치: 없음
- 예측 실패한 배치: ['google/mobilenet_v2_1.0_224 batch=1 (NotImplementedError: Model MobileNetV2ForImageClassification is not supported yet, supported models: AlbertForMaskedLM, AlbertForMultipleChoice, AlbertForPreTraining, AlbertForQuestionAnswering, AlbertForSequenceClassification, AlbertForTokenClassification, AlbertModel, AltCLIPModel, AltCLIPTextModel, AltCLIPVisionModel, BartForCausalLM, BartForConditionalGeneration, BartForQuestionAnswering, BartForSequenceClassification, BartModel, BertForMaskedLM, BertForMultipleChoice, BertForNextSentencePrediction, BertForPreTraining, BertForQuestionAnswering, BertForSequenceClassification, BertForTokenClassification, BertLMHeadModel, BertModel, BlenderbotForCausalLM, BlenderbotForConditionalGeneration, BlenderbotModel, BlenderbotSmallForCausalLM, BlenderbotSmallForConditionalGeneration, BlenderbotSmallModel, BloomForCausalLM, BloomForQuestionAnswering, BloomForSequenceClassification, BloomForTokenClassification, BloomModel, CLIPForImageClassification, CLIPModel, CLIPTextModel, CLIPTextModelWithProjection, CLIPVisionModel, CLIPVisionModelWithProjection, CohereForCausalLM, CohereModel, ConvNextBackbone, ConvNextForImageClassification, ConvNextModel, DebertaForMaskedLM, DebertaForQuestionAnswering, DebertaForSequenceClassification, DebertaForTokenClassification, DebertaModel, DebertaV2ForMaskedLM, DebertaV2ForMultipleChoice, DebertaV2ForQuestionAnswering, DebertaV2ForSequenceClassification, DebertaV2ForTokenClassification, DebertaV2Model, Dinov2Backbone, Dinov2ForImageClassification, Dinov2Model, DistilBertForMaskedLM, DistilBertForMultipleChoice, DistilBertForQuestionAnswering, DistilBertForSequenceClassification, DistilBertForTokenClassification, DistilBertModel, DonutSwinModel, ElectraForCausalLM, ElectraForMaskedLM, ElectraForMultipleChoice, ElectraForPreTraining, ElectraForQuestionAnswering, ElectraForSequenceClassification, ElectraForTokenClassification, ElectraModel, GPT2DoubleHeadsModel, GPT2ForQuestionAnswering, GPT2ForSequenceClassification, GPT2ForTokenClassification, GPT2LMHeadModel, GPT2Model, GPTJForCausalLM, GPTJForQuestionAnswering, GPTJForSequenceClassification, GPTJModel, GPTNeoForCausalLM, GPTNeoForQuestionAnswering, GPTNeoForSequenceClassification, GPTNeoForTokenClassification, GPTNeoModel, GitVisionModel, HieraBackbone, HieraForImageClassification, HieraForPreTraining, HieraModel, HubertForCTC, HubertForSequenceClassification, HubertModel, LayoutLMForMaskedLM, LayoutLMForQuestionAnswering, LayoutLMForSequenceClassification, LayoutLMForTokenClassification, LayoutLMModel, LlamaForCausalLM, LlamaForQuestionAnswering, LlamaForSequenceClassification, LlamaForTokenClassification, LlamaModel, LxmertForPreTraining, LxmertForQuestionAnswering, LxmertModel, M2M100ForConditionalGeneration, M2M100Model, MBartForCausalLM, MBartForConditionalGeneration, MBartForQuestionAnswering, MBartForSequenceClassification, MBartModel, MT5ForConditionalGeneration, MT5ForQuestionAnswering, MT5ForSequenceClassification, MT5ForTokenClassification, MT5Model, MarianForCausalLM, MarianMTModel, MarianModel, MegatronBertForCausalLM, MegatronBertForMaskedLM, MegatronBertForMultipleChoice, MegatronBertForNextSentencePrediction, MegatronBertForPreTraining, MegatronBertForQuestionAnswering, MegatronBertForSequenceClassification, MegatronBertForTokenClassification, MegatronBertModel, MistralForCausalLM, MistralForSequenceClassification, MistralForTokenClassification, MistralModel, MixtralForCausalLM, MixtralForSequenceClassification, MixtralForTokenClassification, MixtralModel, MobileBertForMaskedLM, MobileBertForMultipleChoice, MobileBertForNextSentencePrediction, MobileBertForPreTraining, MobileBertForQuestionAnswering, MobileBertForSequenceClassification, MobileBertForTokenClassification, MobileBertModel, NezhaForMaskedLM, NezhaForMultipleChoice, NezhaForNextSentencePrediction, NezhaForPreTraining, NezhaForQuestionAnswering, NezhaForSequenceClassification, NezhaForTokenClassification, NezhaModel, OPTForCausalLM, OPTForQuestionAnswering, OPTForSequenceClassification, OPTModel, PLBartForCausalLM, PLBartForConditionalGeneration, PLBartForSequenceClassification, PLBartModel, PeftModelForCausalLM, PeftModelForSeq2SeqLM, PegasusForCausalLM, PegasusForConditionalGeneration, PegasusModel, Qwen2ForCausalLM, Qwen2ForSequenceClassification, Qwen2ForTokenClassification, Qwen2Model, Qwen2MoeForCausalLM, Qwen2MoeForSequenceClassification, Qwen2MoeForTokenClassification, Qwen2MoeModel, ResNetBackbone, ResNetForImageClassification, ResNetModel, RobertaForCausalLM, RobertaForMaskedLM, RobertaForMultipleChoice, RobertaForQuestionAnswering, RobertaForSequenceClassification, RobertaForTokenClassification, RobertaModel, SegformerForImageClassification, SegformerForSemanticSegmentation, SegformerModel, Speech2Text2Decoder, Speech2Text2ForCausalLM, Speech2TextForConditionalGeneration, Speech2TextModel, SwinBackbone, SwinForImageClassification, SwinForMaskedImageModeling, SwinModel, T5ForConditionalGeneration, T5ForQuestionAnswering, T5ForSequenceClassification, T5ForTokenClassification, T5Model, TrOCRDecoder, TrOCRForCausalLM, ViTForImageClassification, ViTForMaskedImageModeling, ViTModel, Wav2Vec2ForCTC, Wav2Vec2ForMaskedLM, Wav2Vec2ForPreTraining, Wav2Vec2ForSequenceClassification, Wav2Vec2Model, XGLMForCausalLM, XGLMModel)', 'google/mobilenet_v2_1.0_224 batch=8 (NotImplementedError: Model MobileNetV2ForImageClassification is not supported yet, supported models: AlbertForMaskedLM, AlbertForMultipleChoice, AlbertForPreTraining, AlbertForQuestionAnswering, AlbertForSequenceClassification, AlbertForTokenClassification, AlbertModel, AltCLIPModel, AltCLIPTextModel, AltCLIPVisionModel, BartForCausalLM, BartForConditionalGeneration, BartForQuestionAnswering, BartForSequenceClassification, BartModel, BertForMaskedLM, BertForMultipleChoice, BertForNextSentencePrediction, BertForPreTraining, BertForQuestionAnswering, BertForSequenceClassification, BertForTokenClassification, BertLMHeadModel, BertModel, BlenderbotForCausalLM, BlenderbotForConditionalGeneration, BlenderbotModel, BlenderbotSmallForCausalLM, BlenderbotSmallForConditionalGeneration, BlenderbotSmallModel, BloomForCausalLM, BloomForQuestionAnswering, BloomForSequenceClassification, BloomForTokenClassification, BloomModel, CLIPForImageClassification, CLIPModel, CLIPTextModel, CLIPTextModelWithProjection, CLIPVisionModel, CLIPVisionModelWithProjection, CohereForCausalLM, CohereModel, ConvNextBackbone, ConvNextForImageClassification, ConvNextModel, DebertaForMaskedLM, DebertaForQuestionAnswering, DebertaForSequenceClassification, DebertaForTokenClassification, DebertaModel, DebertaV2ForMaskedLM, DebertaV2ForMultipleChoice, DebertaV2ForQuestionAnswering, DebertaV2ForSequenceClassification, DebertaV2ForTokenClassification, DebertaV2Model, Dinov2Backbone, Dinov2ForImageClassification, Dinov2Model, DistilBertForMaskedLM, DistilBertForMultipleChoice, DistilBertForQuestionAnswering, DistilBertForSequenceClassification, DistilBertForTokenClassification, DistilBertModel, DonutSwinModel, ElectraForCausalLM, ElectraForMaskedLM, ElectraForMultipleChoice, ElectraForPreTraining, ElectraForQuestionAnswering, ElectraForSequenceClassification, ElectraForTokenClassification, ElectraModel, GPT2DoubleHeadsModel, GPT2ForQuestionAnswering, GPT2ForSequenceClassification, GPT2ForTokenClassification, GPT2LMHeadModel, GPT2Model, GPTJForCausalLM, GPTJForQuestionAnswering, GPTJForSequenceClassification, GPTJModel, GPTNeoForCausalLM, GPTNeoForQuestionAnswering, GPTNeoForSequenceClassification, GPTNeoForTokenClassification, GPTNeoModel, GitVisionModel, HieraBackbone, HieraForImageClassification, HieraForPreTraining, HieraModel, HubertForCTC, HubertForSequenceClassification, HubertModel, LayoutLMForMaskedLM, LayoutLMForQuestionAnswering, LayoutLMForSequenceClassification, LayoutLMForTokenClassification, LayoutLMModel, LlamaForCausalLM, LlamaForQuestionAnswering, LlamaForSequenceClassification, LlamaForTokenClassification, LlamaModel, LxmertForPreTraining, LxmertForQuestionAnswering, LxmertModel, M2M100ForConditionalGeneration, M2M100Model, MBartForCausalLM, MBartForConditionalGeneration, MBartForQuestionAnswering, MBartForSequenceClassification, MBartModel, MT5ForConditionalGeneration, MT5ForQuestionAnswering, MT5ForSequenceClassification, MT5ForTokenClassification, MT5Model, MarianForCausalLM, MarianMTModel, MarianModel, MegatronBertForCausalLM, MegatronBertForMaskedLM, MegatronBertForMultipleChoice, MegatronBertForNextSentencePrediction, MegatronBertForPreTraining, MegatronBertForQuestionAnswering, MegatronBertForSequenceClassification, MegatronBertForTokenClassification, MegatronBertModel, MistralForCausalLM, MistralForSequenceClassification, MistralForTokenClassification, MistralModel, MixtralForCausalLM, MixtralForSequenceClassification, MixtralForTokenClassification, MixtralModel, MobileBertForMaskedLM, MobileBertForMultipleChoice, MobileBertForNextSentencePrediction, MobileBertForPreTraining, MobileBertForQuestionAnswering, MobileBertForSequenceClassification, MobileBertForTokenClassification, MobileBertModel, NezhaForMaskedLM, NezhaForMultipleChoice, NezhaForNextSentencePrediction, NezhaForPreTraining, NezhaForQuestionAnswering, NezhaForSequenceClassification, NezhaForTokenClassification, NezhaModel, OPTForCausalLM, OPTForQuestionAnswering, OPTForSequenceClassification, OPTModel, PLBartForCausalLM, PLBartForConditionalGeneration, PLBartForSequenceClassification, PLBartModel, PeftModelForCausalLM, PeftModelForSeq2SeqLM, PegasusForCausalLM, PegasusForConditionalGeneration, PegasusModel, Qwen2ForCausalLM, Qwen2ForSequenceClassification, Qwen2ForTokenClassification, Qwen2Model, Qwen2MoeForCausalLM, Qwen2MoeForSequenceClassification, Qwen2MoeForTokenClassification, Qwen2MoeModel, ResNetBackbone, ResNetForImageClassification, ResNetModel, RobertaForCausalLM, RobertaForMaskedLM, RobertaForMultipleChoice, RobertaForQuestionAnswering, RobertaForSequenceClassification, RobertaForTokenClassification, RobertaModel, SegformerForImageClassification, SegformerForSemanticSegmentation, SegformerModel, Speech2Text2Decoder, Speech2Text2ForCausalLM, Speech2TextForConditionalGeneration, Speech2TextModel, SwinBackbone, SwinForImageClassification, SwinForMaskedImageModeling, SwinModel, T5ForConditionalGeneration, T5ForQuestionAnswering, T5ForSequenceClassification, T5ForTokenClassification, T5Model, TrOCRDecoder, TrOCRForCausalLM, ViTForImageClassification, ViTForMaskedImageModeling, ViTModel, Wav2Vec2ForCTC, Wav2Vec2ForMaskedLM, Wav2Vec2ForPreTraining, Wav2Vec2ForSequenceClassification, Wav2Vec2Model, XGLMForCausalLM, XGLMModel)', 'google/mobilenet_v2_1.0_224 batch=16 (NotImplementedError: Model MobileNetV2ForImageClassification is not supported yet, supported models: AlbertForMaskedLM, AlbertForMultipleChoice, AlbertForPreTraining, AlbertForQuestionAnswering, AlbertForSequenceClassification, AlbertForTokenClassification, AlbertModel, AltCLIPModel, AltCLIPTextModel, AltCLIPVisionModel, BartForCausalLM, BartForConditionalGeneration, BartForQuestionAnswering, BartForSequenceClassification, BartModel, BertForMaskedLM, BertForMultipleChoice, BertForNextSentencePrediction, BertForPreTraining, BertForQuestionAnswering, BertForSequenceClassification, BertForTokenClassification, BertLMHeadModel, BertModel, BlenderbotForCausalLM, BlenderbotForConditionalGeneration, BlenderbotModel, BlenderbotSmallForCausalLM, BlenderbotSmallForConditionalGeneration, BlenderbotSmallModel, BloomForCausalLM, BloomForQuestionAnswering, BloomForSequenceClassification, BloomForTokenClassification, BloomModel, CLIPForImageClassification, CLIPModel, CLIPTextModel, CLIPTextModelWithProjection, CLIPVisionModel, CLIPVisionModelWithProjection, CohereForCausalLM, CohereModel, ConvNextBackbone, ConvNextForImageClassification, ConvNextModel, DebertaForMaskedLM, DebertaForQuestionAnswering, DebertaForSequenceClassification, DebertaForTokenClassification, DebertaModel, DebertaV2ForMaskedLM, DebertaV2ForMultipleChoice, DebertaV2ForQuestionAnswering, DebertaV2ForSequenceClassification, DebertaV2ForTokenClassification, DebertaV2Model, Dinov2Backbone, Dinov2ForImageClassification, Dinov2Model, DistilBertForMaskedLM, DistilBertForMultipleChoice, DistilBertForQuestionAnswering, DistilBertForSequenceClassification, DistilBertForTokenClassification, DistilBertModel, DonutSwinModel, ElectraForCausalLM, ElectraForMaskedLM, ElectraForMultipleChoice, ElectraForPreTraining, ElectraForQuestionAnswering, ElectraForSequenceClassification, ElectraForTokenClassification, ElectraModel, GPT2DoubleHeadsModel, GPT2ForQuestionAnswering, GPT2ForSequenceClassification, GPT2ForTokenClassification, GPT2LMHeadModel, GPT2Model, GPTJForCausalLM, GPTJForQuestionAnswering, GPTJForSequenceClassification, GPTJModel, GPTNeoForCausalLM, GPTNeoForQuestionAnswering, GPTNeoForSequenceClassification, GPTNeoForTokenClassification, GPTNeoModel, GitVisionModel, HieraBackbone, HieraForImageClassification, HieraForPreTraining, HieraModel, HubertForCTC, HubertForSequenceClassification, HubertModel, LayoutLMForMaskedLM, LayoutLMForQuestionAnswering, LayoutLMForSequenceClassification, LayoutLMForTokenClassification, LayoutLMModel, LlamaForCausalLM, LlamaForQuestionAnswering, LlamaForSequenceClassification, LlamaForTokenClassification, LlamaModel, LxmertForPreTraining, LxmertForQuestionAnswering, LxmertModel, M2M100ForConditionalGeneration, M2M100Model, MBartForCausalLM, MBartForConditionalGeneration, MBartForQuestionAnswering, MBartForSequenceClassification, MBartModel, MT5ForConditionalGeneration, MT5ForQuestionAnswering, MT5ForSequenceClassification, MT5ForTokenClassification, MT5Model, MarianForCausalLM, MarianMTModel, MarianModel, MegatronBertForCausalLM, MegatronBertForMaskedLM, MegatronBertForMultipleChoice, MegatronBertForNextSentencePrediction, MegatronBertForPreTraining, MegatronBertForQuestionAnswering, MegatronBertForSequenceClassification, MegatronBertForTokenClassification, MegatronBertModel, MistralForCausalLM, MistralForSequenceClassification, MistralForTokenClassification, MistralModel, MixtralForCausalLM, MixtralForSequenceClassification, MixtralForTokenClassification, MixtralModel, MobileBertForMaskedLM, MobileBertForMultipleChoice, MobileBertForNextSentencePrediction, MobileBertForPreTraining, MobileBertForQuestionAnswering, MobileBertForSequenceClassification, MobileBertForTokenClassification, MobileBertModel, NezhaForMaskedLM, NezhaForMultipleChoice, NezhaForNextSentencePrediction, NezhaForPreTraining, NezhaForQuestionAnswering, NezhaForSequenceClassification, NezhaForTokenClassification, NezhaModel, OPTForCausalLM, OPTForQuestionAnswering, OPTForSequenceClassification, OPTModel, PLBartForCausalLM, PLBartForConditionalGeneration, PLBartForSequenceClassification, PLBartModel, PeftModelForCausalLM, PeftModelForSeq2SeqLM, PegasusForCausalLM, PegasusForConditionalGeneration, PegasusModel, Qwen2ForCausalLM, Qwen2ForSequenceClassification, Qwen2ForTokenClassification, Qwen2Model, Qwen2MoeForCausalLM, Qwen2MoeForSequenceClassification, Qwen2MoeForTokenClassification, Qwen2MoeModel, ResNetBackbone, ResNetForImageClassification, ResNetModel, RobertaForCausalLM, RobertaForMaskedLM, RobertaForMultipleChoice, RobertaForQuestionAnswering, RobertaForSequenceClassification, RobertaForTokenClassification, RobertaModel, SegformerForImageClassification, SegformerForSemanticSegmentation, SegformerModel, Speech2Text2Decoder, Speech2Text2ForCausalLM, Speech2TextForConditionalGeneration, Speech2TextModel, SwinBackbone, SwinForImageClassification, SwinForMaskedImageModeling, SwinModel, T5ForConditionalGeneration, T5ForQuestionAnswering, T5ForSequenceClassification, T5ForTokenClassification, T5Model, TrOCRDecoder, TrOCRForCausalLM, ViTForImageClassification, ViTForMaskedImageModeling, ViTModel, Wav2Vec2ForCTC, Wav2Vec2ForMaskedLM, Wav2Vec2ForPreTraining, Wav2Vec2ForSequenceClassification, Wav2Vec2Model, XGLMForCausalLM, XGLMModel)', 'google/mobilenet_v2_1.0_224 batch=32 (NotImplementedError: Model MobileNetV2ForImageClassification is not supported yet, supported models: AlbertForMaskedLM, AlbertForMultipleChoice, AlbertForPreTraining, AlbertForQuestionAnswering, AlbertForSequenceClassification, AlbertForTokenClassification, AlbertModel, AltCLIPModel, AltCLIPTextModel, AltCLIPVisionModel, BartForCausalLM, BartForConditionalGeneration, BartForQuestionAnswering, BartForSequenceClassification, BartModel, BertForMaskedLM, BertForMultipleChoice, BertForNextSentencePrediction, BertForPreTraining, BertForQuestionAnswering, BertForSequenceClassification, BertForTokenClassification, BertLMHeadModel, BertModel, BlenderbotForCausalLM, BlenderbotForConditionalGeneration, BlenderbotModel, BlenderbotSmallForCausalLM, BlenderbotSmallForConditionalGeneration, BlenderbotSmallModel, BloomForCausalLM, BloomForQuestionAnswering, BloomForSequenceClassification, BloomForTokenClassification, BloomModel, CLIPForImageClassification, CLIPModel, CLIPTextModel, CLIPTextModelWithProjection, CLIPVisionModel, CLIPVisionModelWithProjection, CohereForCausalLM, CohereModel, ConvNextBackbone, ConvNextForImageClassification, ConvNextModel, DebertaForMaskedLM, DebertaForQuestionAnswering, DebertaForSequenceClassification, DebertaForTokenClassification, DebertaModel, DebertaV2ForMaskedLM, DebertaV2ForMultipleChoice, DebertaV2ForQuestionAnswering, DebertaV2ForSequenceClassification, DebertaV2ForTokenClassification, DebertaV2Model, Dinov2Backbone, Dinov2ForImageClassification, Dinov2Model, DistilBertForMaskedLM, DistilBertForMultipleChoice, DistilBertForQuestionAnswering, DistilBertForSequenceClassification, DistilBertForTokenClassification, DistilBertModel, DonutSwinModel, ElectraForCausalLM, ElectraForMaskedLM, ElectraForMultipleChoice, ElectraForPreTraining, ElectraForQuestionAnswering, ElectraForSequenceClassification, ElectraForTokenClassification, ElectraModel, GPT2DoubleHeadsModel, GPT2ForQuestionAnswering, GPT2ForSequenceClassification, GPT2ForTokenClassification, GPT2LMHeadModel, GPT2Model, GPTJForCausalLM, GPTJForQuestionAnswering, GPTJForSequenceClassification, GPTJModel, GPTNeoForCausalLM, GPTNeoForQuestionAnswering, GPTNeoForSequenceClassification, GPTNeoForTokenClassification, GPTNeoModel, GitVisionModel, HieraBackbone, HieraForImageClassification, HieraForPreTraining, HieraModel, HubertForCTC, HubertForSequenceClassification, HubertModel, LayoutLMForMaskedLM, LayoutLMForQuestionAnswering, LayoutLMForSequenceClassification, LayoutLMForTokenClassification, LayoutLMModel, LlamaForCausalLM, LlamaForQuestionAnswering, LlamaForSequenceClassification, LlamaForTokenClassification, LlamaModel, LxmertForPreTraining, LxmertForQuestionAnswering, LxmertModel, M2M100ForConditionalGeneration, M2M100Model, MBartForCausalLM, MBartForConditionalGeneration, MBartForQuestionAnswering, MBartForSequenceClassification, MBartModel, MT5ForConditionalGeneration, MT5ForQuestionAnswering, MT5ForSequenceClassification, MT5ForTokenClassification, MT5Model, MarianForCausalLM, MarianMTModel, MarianModel, MegatronBertForCausalLM, MegatronBertForMaskedLM, MegatronBertForMultipleChoice, MegatronBertForNextSentencePrediction, MegatronBertForPreTraining, MegatronBertForQuestionAnswering, MegatronBertForSequenceClassification, MegatronBertForTokenClassification, MegatronBertModel, MistralForCausalLM, MistralForSequenceClassification, MistralForTokenClassification, MistralModel, MixtralForCausalLM, MixtralForSequenceClassification, MixtralForTokenClassification, MixtralModel, MobileBertForMaskedLM, MobileBertForMultipleChoice, MobileBertForNextSentencePrediction, MobileBertForPreTraining, MobileBertForQuestionAnswering, MobileBertForSequenceClassification, MobileBertForTokenClassification, MobileBertModel, NezhaForMaskedLM, NezhaForMultipleChoice, NezhaForNextSentencePrediction, NezhaForPreTraining, NezhaForQuestionAnswering, NezhaForSequenceClassification, NezhaForTokenClassification, NezhaModel, OPTForCausalLM, OPTForQuestionAnswering, OPTForSequenceClassification, OPTModel, PLBartForCausalLM, PLBartForConditionalGeneration, PLBartForSequenceClassification, PLBartModel, PeftModelForCausalLM, PeftModelForSeq2SeqLM, PegasusForCausalLM, PegasusForConditionalGeneration, PegasusModel, Qwen2ForCausalLM, Qwen2ForSequenceClassification, Qwen2ForTokenClassification, Qwen2Model, Qwen2MoeForCausalLM, Qwen2MoeForSequenceClassification, Qwen2MoeForTokenClassification, Qwen2MoeModel, ResNetBackbone, ResNetForImageClassification, ResNetModel, RobertaForCausalLM, RobertaForMaskedLM, RobertaForMultipleChoice, RobertaForQuestionAnswering, RobertaForSequenceClassification, RobertaForTokenClassification, RobertaModel, SegformerForImageClassification, SegformerForSemanticSegmentation, SegformerModel, Speech2Text2Decoder, Speech2Text2ForCausalLM, Speech2TextForConditionalGeneration, Speech2TextModel, SwinBackbone, SwinForImageClassification, SwinForMaskedImageModeling, SwinModel, T5ForConditionalGeneration, T5ForQuestionAnswering, T5ForSequenceClassification, T5ForTokenClassification, T5Model, TrOCRDecoder, TrOCRForCausalLM, ViTForImageClassification, ViTForMaskedImageModeling, ViTModel, Wav2Vec2ForCTC, Wav2Vec2ForMaskedLM, Wav2Vec2ForPreTraining, Wav2Vec2ForSequenceClassification, Wav2Vec2Model, XGLMForCausalLM, XGLMModel)', 'google/mobilenet_v2_1.0_224 batch=64 (NotImplementedError: Model MobileNetV2ForImageClassification is not supported yet, supported models: AlbertForMaskedLM, AlbertForMultipleChoice, AlbertForPreTraining, AlbertForQuestionAnswering, AlbertForSequenceClassification, AlbertForTokenClassification, AlbertModel, AltCLIPModel, AltCLIPTextModel, AltCLIPVisionModel, BartForCausalLM, BartForConditionalGeneration, BartForQuestionAnswering, BartForSequenceClassification, BartModel, BertForMaskedLM, BertForMultipleChoice, BertForNextSentencePrediction, BertForPreTraining, BertForQuestionAnswering, BertForSequenceClassification, BertForTokenClassification, BertLMHeadModel, BertModel, BlenderbotForCausalLM, BlenderbotForConditionalGeneration, BlenderbotModel, BlenderbotSmallForCausalLM, BlenderbotSmallForConditionalGeneration, BlenderbotSmallModel, BloomForCausalLM, BloomForQuestionAnswering, BloomForSequenceClassification, BloomForTokenClassification, BloomModel, CLIPForImageClassification, CLIPModel, CLIPTextModel, CLIPTextModelWithProjection, CLIPVisionModel, CLIPVisionModelWithProjection, CohereForCausalLM, CohereModel, ConvNextBackbone, ConvNextForImageClassification, ConvNextModel, DebertaForMaskedLM, DebertaForQuestionAnswering, DebertaForSequenceClassification, DebertaForTokenClassification, DebertaModel, DebertaV2ForMaskedLM, DebertaV2ForMultipleChoice, DebertaV2ForQuestionAnswering, DebertaV2ForSequenceClassification, DebertaV2ForTokenClassification, DebertaV2Model, Dinov2Backbone, Dinov2ForImageClassification, Dinov2Model, DistilBertForMaskedLM, DistilBertForMultipleChoice, DistilBertForQuestionAnswering, DistilBertForSequenceClassification, DistilBertForTokenClassification, DistilBertModel, DonutSwinModel, ElectraForCausalLM, ElectraForMaskedLM, ElectraForMultipleChoice, ElectraForPreTraining, ElectraForQuestionAnswering, ElectraForSequenceClassification, ElectraForTokenClassification, ElectraModel, GPT2DoubleHeadsModel, GPT2ForQuestionAnswering, GPT2ForSequenceClassification, GPT2ForTokenClassification, GPT2LMHeadModel, GPT2Model, GPTJForCausalLM, GPTJForQuestionAnswering, GPTJForSequenceClassification, GPTJModel, GPTNeoForCausalLM, GPTNeoForQuestionAnswering, GPTNeoForSequenceClassification, GPTNeoForTokenClassification, GPTNeoModel, GitVisionModel, HieraBackbone, HieraForImageClassification, HieraForPreTraining, HieraModel, HubertForCTC, HubertForSequenceClassification, HubertModel, LayoutLMForMaskedLM, LayoutLMForQuestionAnswering, LayoutLMForSequenceClassification, LayoutLMForTokenClassification, LayoutLMModel, LlamaForCausalLM, LlamaForQuestionAnswering, LlamaForSequenceClassification, LlamaForTokenClassification, LlamaModel, LxmertForPreTraining, LxmertForQuestionAnswering, LxmertModel, M2M100ForConditionalGeneration, M2M100Model, MBartForCausalLM, MBartForConditionalGeneration, MBartForQuestionAnswering, MBartForSequenceClassification, MBartModel, MT5ForConditionalGeneration, MT5ForQuestionAnswering, MT5ForSequenceClassification, MT5ForTokenClassification, MT5Model, MarianForCausalLM, MarianMTModel, MarianModel, MegatronBertForCausalLM, MegatronBertForMaskedLM, MegatronBertForMultipleChoice, MegatronBertForNextSentencePrediction, MegatronBertForPreTraining, MegatronBertForQuestionAnswering, MegatronBertForSequenceClassification, MegatronBertForTokenClassification, MegatronBertModel, MistralForCausalLM, MistralForSequenceClassification, MistralForTokenClassification, MistralModel, MixtralForCausalLM, MixtralForSequenceClassification, MixtralForTokenClassification, MixtralModel, MobileBertForMaskedLM, MobileBertForMultipleChoice, MobileBertForNextSentencePrediction, MobileBertForPreTraining, MobileBertForQuestionAnswering, MobileBertForSequenceClassification, MobileBertForTokenClassification, MobileBertModel, NezhaForMaskedLM, NezhaForMultipleChoice, NezhaForNextSentencePrediction, NezhaForPreTraining, NezhaForQuestionAnswering, NezhaForSequenceClassification, NezhaForTokenClassification, NezhaModel, OPTForCausalLM, OPTForQuestionAnswering, OPTForSequenceClassification, OPTModel, PLBartForCausalLM, PLBartForConditionalGeneration, PLBartForSequenceClassification, PLBartModel, PeftModelForCausalLM, PeftModelForSeq2SeqLM, PegasusForCausalLM, PegasusForConditionalGeneration, PegasusModel, Qwen2ForCausalLM, Qwen2ForSequenceClassification, Qwen2ForTokenClassification, Qwen2Model, Qwen2MoeForCausalLM, Qwen2MoeForSequenceClassification, Qwen2MoeForTokenClassification, Qwen2MoeModel, ResNetBackbone, ResNetForImageClassification, ResNetModel, RobertaForCausalLM, RobertaForMaskedLM, RobertaForMultipleChoice, RobertaForQuestionAnswering, RobertaForSequenceClassification, RobertaForTokenClassification, RobertaModel, SegformerForImageClassification, SegformerForSemanticSegmentation, SegformerModel, Speech2Text2Decoder, Speech2Text2ForCausalLM, Speech2TextForConditionalGeneration, Speech2TextModel, SwinBackbone, SwinForImageClassification, SwinForMaskedImageModeling, SwinModel, T5ForConditionalGeneration, T5ForQuestionAnswering, T5ForSequenceClassification, T5ForTokenClassification, T5Model, TrOCRDecoder, TrOCRForCausalLM, ViTForImageClassification, ViTForMaskedImageModeling, ViTModel, Wav2Vec2ForCTC, Wav2Vec2ForMaskedLM, Wav2Vec2ForPreTraining, Wav2Vec2ForSequenceClassification, Wav2Vec2Model, XGLMForCausalLM, XGLMModel)', 'google/mobilenet_v2_1.0_224 batch=128 (NotImplementedError: Model MobileNetV2ForImageClassification is not supported yet, supported models: AlbertForMaskedLM, AlbertForMultipleChoice, AlbertForPreTraining, AlbertForQuestionAnswering, AlbertForSequenceClassification, AlbertForTokenClassification, AlbertModel, AltCLIPModel, AltCLIPTextModel, AltCLIPVisionModel, BartForCausalLM, BartForConditionalGeneration, BartForQuestionAnswering, BartForSequenceClassification, BartModel, BertForMaskedLM, BertForMultipleChoice, BertForNextSentencePrediction, BertForPreTraining, BertForQuestionAnswering, BertForSequenceClassification, BertForTokenClassification, BertLMHeadModel, BertModel, BlenderbotForCausalLM, BlenderbotForConditionalGeneration, BlenderbotModel, BlenderbotSmallForCausalLM, BlenderbotSmallForConditionalGeneration, BlenderbotSmallModel, BloomForCausalLM, BloomForQuestionAnswering, BloomForSequenceClassification, BloomForTokenClassification, BloomModel, CLIPForImageClassification, CLIPModel, CLIPTextModel, CLIPTextModelWithProjection, CLIPVisionModel, CLIPVisionModelWithProjection, CohereForCausalLM, CohereModel, ConvNextBackbone, ConvNextForImageClassification, ConvNextModel, DebertaForMaskedLM, DebertaForQuestionAnswering, DebertaForSequenceClassification, DebertaForTokenClassification, DebertaModel, DebertaV2ForMaskedLM, DebertaV2ForMultipleChoice, DebertaV2ForQuestionAnswering, DebertaV2ForSequenceClassification, DebertaV2ForTokenClassification, DebertaV2Model, Dinov2Backbone, Dinov2ForImageClassification, Dinov2Model, DistilBertForMaskedLM, DistilBertForMultipleChoice, DistilBertForQuestionAnswering, DistilBertForSequenceClassification, DistilBertForTokenClassification, DistilBertModel, DonutSwinModel, ElectraForCausalLM, ElectraForMaskedLM, ElectraForMultipleChoice, ElectraForPreTraining, ElectraForQuestionAnswering, ElectraForSequenceClassification, ElectraForTokenClassification, ElectraModel, GPT2DoubleHeadsModel, GPT2ForQuestionAnswering, GPT2ForSequenceClassification, GPT2ForTokenClassification, GPT2LMHeadModel, GPT2Model, GPTJForCausalLM, GPTJForQuestionAnswering, GPTJForSequenceClassification, GPTJModel, GPTNeoForCausalLM, GPTNeoForQuestionAnswering, GPTNeoForSequenceClassification, GPTNeoForTokenClassification, GPTNeoModel, GitVisionModel, HieraBackbone, HieraForImageClassification, HieraForPreTraining, HieraModel, HubertForCTC, HubertForSequenceClassification, HubertModel, LayoutLMForMaskedLM, LayoutLMForQuestionAnswering, LayoutLMForSequenceClassification, LayoutLMForTokenClassification, LayoutLMModel, LlamaForCausalLM, LlamaForQuestionAnswering, LlamaForSequenceClassification, LlamaForTokenClassification, LlamaModel, LxmertForPreTraining, LxmertForQuestionAnswering, LxmertModel, M2M100ForConditionalGeneration, M2M100Model, MBartForCausalLM, MBartForConditionalGeneration, MBartForQuestionAnswering, MBartForSequenceClassification, MBartModel, MT5ForConditionalGeneration, MT5ForQuestionAnswering, MT5ForSequenceClassification, MT5ForTokenClassification, MT5Model, MarianForCausalLM, MarianMTModel, MarianModel, MegatronBertForCausalLM, MegatronBertForMaskedLM, MegatronBertForMultipleChoice, MegatronBertForNextSentencePrediction, MegatronBertForPreTraining, MegatronBertForQuestionAnswering, MegatronBertForSequenceClassification, MegatronBertForTokenClassification, MegatronBertModel, MistralForCausalLM, MistralForSequenceClassification, MistralForTokenClassification, MistralModel, MixtralForCausalLM, MixtralForSequenceClassification, MixtralForTokenClassification, MixtralModel, MobileBertForMaskedLM, MobileBertForMultipleChoice, MobileBertForNextSentencePrediction, MobileBertForPreTraining, MobileBertForQuestionAnswering, MobileBertForSequenceClassification, MobileBertForTokenClassification, MobileBertModel, NezhaForMaskedLM, NezhaForMultipleChoice, NezhaForNextSentencePrediction, NezhaForPreTraining, NezhaForQuestionAnswering, NezhaForSequenceClassification, NezhaForTokenClassification, NezhaModel, OPTForCausalLM, OPTForQuestionAnswering, OPTForSequenceClassification, OPTModel, PLBartForCausalLM, PLBartForConditionalGeneration, PLBartForSequenceClassification, PLBartModel, PeftModelForCausalLM, PeftModelForSeq2SeqLM, PegasusForCausalLM, PegasusForConditionalGeneration, PegasusModel, Qwen2ForCausalLM, Qwen2ForSequenceClassification, Qwen2ForTokenClassification, Qwen2Model, Qwen2MoeForCausalLM, Qwen2MoeForSequenceClassification, Qwen2MoeForTokenClassification, Qwen2MoeModel, ResNetBackbone, ResNetForImageClassification, ResNetModel, RobertaForCausalLM, RobertaForMaskedLM, RobertaForMultipleChoice, RobertaForQuestionAnswering, RobertaForSequenceClassification, RobertaForTokenClassification, RobertaModel, SegformerForImageClassification, SegformerForSemanticSegmentation, SegformerModel, Speech2Text2Decoder, Speech2Text2ForCausalLM, Speech2TextForConditionalGeneration, Speech2TextModel, SwinBackbone, SwinForImageClassification, SwinForMaskedImageModeling, SwinModel, T5ForConditionalGeneration, T5ForQuestionAnswering, T5ForSequenceClassification, T5ForTokenClassification, T5Model, TrOCRDecoder, TrOCRForCausalLM, ViTForImageClassification, ViTForMaskedImageModeling, ViTModel, Wav2Vec2ForCTC, Wav2Vec2ForMaskedLM, Wav2Vec2ForPreTraining, Wav2Vec2ForSequenceClassification, Wav2Vec2Model, XGLMForCausalLM, XGLMModel)', 'google/mobilenet_v2_1.0_224 batch=1 (NotImplementedError: Model MobileNetV2ForImageClassification is not supported yet, supported models: AlbertForMaskedLM, AlbertForMultipleChoice, AlbertForPreTraining, AlbertForQuestionAnswering, AlbertForSequenceClassification, AlbertForTokenClassification, AlbertModel, AltCLIPModel, AltCLIPTextModel, AltCLIPVisionModel, BartForCausalLM, BartForConditionalGeneration, BartForQuestionAnswering, BartForSequenceClassification, BartModel, BertForMaskedLM, BertForMultipleChoice, BertForNextSentencePrediction, BertForPreTraining, BertForQuestionAnswering, BertForSequenceClassification, BertForTokenClassification, BertLMHeadModel, BertModel, BlenderbotForCausalLM, BlenderbotForConditionalGeneration, BlenderbotModel, BlenderbotSmallForCausalLM, BlenderbotSmallForConditionalGeneration, BlenderbotSmallModel, BloomForCausalLM, BloomForQuestionAnswering, BloomForSequenceClassification, BloomForTokenClassification, BloomModel, CLIPForImageClassification, CLIPModel, CLIPTextModel, CLIPTextModelWithProjection, CLIPVisionModel, CLIPVisionModelWithProjection, CohereForCausalLM, CohereModel, ConvNextBackbone, ConvNextForImageClassification, ConvNextModel, DebertaForMaskedLM, DebertaForQuestionAnswering, DebertaForSequenceClassification, DebertaForTokenClassification, DebertaModel, DebertaV2ForMaskedLM, DebertaV2ForMultipleChoice, DebertaV2ForQuestionAnswering, DebertaV2ForSequenceClassification, DebertaV2ForTokenClassification, DebertaV2Model, Dinov2Backbone, Dinov2ForImageClassification, Dinov2Model, DistilBertForMaskedLM, DistilBertForMultipleChoice, DistilBertForQuestionAnswering, DistilBertForSequenceClassification, DistilBertForTokenClassification, DistilBertModel, DonutSwinModel, ElectraForCausalLM, ElectraForMaskedLM, ElectraForMultipleChoice, ElectraForPreTraining, ElectraForQuestionAnswering, ElectraForSequenceClassification, ElectraForTokenClassification, ElectraModel, GPT2DoubleHeadsModel, GPT2ForQuestionAnswering, GPT2ForSequenceClassification, GPT2ForTokenClassification, GPT2LMHeadModel, GPT2Model, GPTJForCausalLM, GPTJForQuestionAnswering, GPTJForSequenceClassification, GPTJModel, GPTNeoForCausalLM, GPTNeoForQuestionAnswering, GPTNeoForSequenceClassification, GPTNeoForTokenClassification, GPTNeoModel, GitVisionModel, HieraBackbone, HieraForImageClassification, HieraForPreTraining, HieraModel, HubertForCTC, HubertForSequenceClassification, HubertModel, LayoutLMForMaskedLM, LayoutLMForQuestionAnswering, LayoutLMForSequenceClassification, LayoutLMForTokenClassification, LayoutLMModel, LlamaForCausalLM, LlamaForQuestionAnswering, LlamaForSequenceClassification, LlamaForTokenClassification, LlamaModel, LxmertForPreTraining, LxmertForQuestionAnswering, LxmertModel, M2M100ForConditionalGeneration, M2M100Model, MBartForCausalLM, MBartForConditionalGeneration, MBartForQuestionAnswering, MBartForSequenceClassification, MBartModel, MT5ForConditionalGeneration, MT5ForQuestionAnswering, MT5ForSequenceClassification, MT5ForTokenClassification, MT5Model, MarianForCausalLM, MarianMTModel, MarianModel, MegatronBertForCausalLM, MegatronBertForMaskedLM, MegatronBertForMultipleChoice, MegatronBertForNextSentencePrediction, MegatronBertForPreTraining, MegatronBertForQuestionAnswering, MegatronBertForSequenceClassification, MegatronBertForTokenClassification, MegatronBertModel, MistralForCausalLM, MistralForSequenceClassification, MistralForTokenClassification, MistralModel, MixtralForCausalLM, MixtralForSequenceClassification, MixtralForTokenClassification, MixtralModel, MobileBertForMaskedLM, MobileBertForMultipleChoice, MobileBertForNextSentencePrediction, MobileBertForPreTraining, MobileBertForQuestionAnswering, MobileBertForSequenceClassification, MobileBertForTokenClassification, MobileBertModel, NezhaForMaskedLM, NezhaForMultipleChoice, NezhaForNextSentencePrediction, NezhaForPreTraining, NezhaForQuestionAnswering, NezhaForSequenceClassification, NezhaForTokenClassification, NezhaModel, OPTForCausalLM, OPTForQuestionAnswering, OPTForSequenceClassification, OPTModel, PLBartForCausalLM, PLBartForConditionalGeneration, PLBartForSequenceClassification, PLBartModel, PeftModelForCausalLM, PeftModelForSeq2SeqLM, PegasusForCausalLM, PegasusForConditionalGeneration, PegasusModel, Qwen2ForCausalLM, Qwen2ForSequenceClassification, Qwen2ForTokenClassification, Qwen2Model, Qwen2MoeForCausalLM, Qwen2MoeForSequenceClassification, Qwen2MoeForTokenClassification, Qwen2MoeModel, ResNetBackbone, ResNetForImageClassification, ResNetModel, RobertaForCausalLM, RobertaForMaskedLM, RobertaForMultipleChoice, RobertaForQuestionAnswering, RobertaForSequenceClassification, RobertaForTokenClassification, RobertaModel, SegformerForImageClassification, SegformerForSemanticSegmentation, SegformerModel, Speech2Text2Decoder, Speech2Text2ForCausalLM, Speech2TextForConditionalGeneration, Speech2TextModel, SwinBackbone, SwinForImageClassification, SwinForMaskedImageModeling, SwinModel, T5ForConditionalGeneration, T5ForQuestionAnswering, T5ForSequenceClassification, T5ForTokenClassification, T5Model, TrOCRDecoder, TrOCRForCausalLM, ViTForImageClassification, ViTForMaskedImageModeling, ViTModel, Wav2Vec2ForCTC, Wav2Vec2ForMaskedLM, Wav2Vec2ForPreTraining, Wav2Vec2ForSequenceClassification, Wav2Vec2Model, XGLMForCausalLM, XGLMModel)', 'google/mobilenet_v2_1.0_224 batch=8 (NotImplementedError: Model MobileNetV2ForImageClassification is not supported yet, supported models: AlbertForMaskedLM, AlbertForMultipleChoice, AlbertForPreTraining, AlbertForQuestionAnswering, AlbertForSequenceClassification, AlbertForTokenClassification, AlbertModel, AltCLIPModel, AltCLIPTextModel, AltCLIPVisionModel, BartForCausalLM, BartForConditionalGeneration, BartForQuestionAnswering, BartForSequenceClassification, BartModel, BertForMaskedLM, BertForMultipleChoice, BertForNextSentencePrediction, BertForPreTraining, BertForQuestionAnswering, BertForSequenceClassification, BertForTokenClassification, BertLMHeadModel, BertModel, BlenderbotForCausalLM, BlenderbotForConditionalGeneration, BlenderbotModel, BlenderbotSmallForCausalLM, BlenderbotSmallForConditionalGeneration, BlenderbotSmallModel, BloomForCausalLM, BloomForQuestionAnswering, BloomForSequenceClassification, BloomForTokenClassification, BloomModel, CLIPForImageClassification, CLIPModel, CLIPTextModel, CLIPTextModelWithProjection, CLIPVisionModel, CLIPVisionModelWithProjection, CohereForCausalLM, CohereModel, ConvNextBackbone, ConvNextForImageClassification, ConvNextModel, DebertaForMaskedLM, DebertaForQuestionAnswering, DebertaForSequenceClassification, DebertaForTokenClassification, DebertaModel, DebertaV2ForMaskedLM, DebertaV2ForMultipleChoice, DebertaV2ForQuestionAnswering, DebertaV2ForSequenceClassification, DebertaV2ForTokenClassification, DebertaV2Model, Dinov2Backbone, Dinov2ForImageClassification, Dinov2Model, DistilBertForMaskedLM, DistilBertForMultipleChoice, DistilBertForQuestionAnswering, DistilBertForSequenceClassification, DistilBertForTokenClassification, DistilBertModel, DonutSwinModel, ElectraForCausalLM, ElectraForMaskedLM, ElectraForMultipleChoice, ElectraForPreTraining, ElectraForQuestionAnswering, ElectraForSequenceClassification, ElectraForTokenClassification, ElectraModel, GPT2DoubleHeadsModel, GPT2ForQuestionAnswering, GPT2ForSequenceClassification, GPT2ForTokenClassification, GPT2LMHeadModel, GPT2Model, GPTJForCausalLM, GPTJForQuestionAnswering, GPTJForSequenceClassification, GPTJModel, GPTNeoForCausalLM, GPTNeoForQuestionAnswering, GPTNeoForSequenceClassification, GPTNeoForTokenClassification, GPTNeoModel, GitVisionModel, HieraBackbone, HieraForImageClassification, HieraForPreTraining, HieraModel, HubertForCTC, HubertForSequenceClassification, HubertModel, LayoutLMForMaskedLM, LayoutLMForQuestionAnswering, LayoutLMForSequenceClassification, LayoutLMForTokenClassification, LayoutLMModel, LlamaForCausalLM, LlamaForQuestionAnswering, LlamaForSequenceClassification, LlamaForTokenClassification, LlamaModel, LxmertForPreTraining, LxmertForQuestionAnswering, LxmertModel, M2M100ForConditionalGeneration, M2M100Model, MBartForCausalLM, MBartForConditionalGeneration, MBartForQuestionAnswering, MBartForSequenceClassification, MBartModel, MT5ForConditionalGeneration, MT5ForQuestionAnswering, MT5ForSequenceClassification, MT5ForTokenClassification, MT5Model, MarianForCausalLM, MarianMTModel, MarianModel, MegatronBertForCausalLM, MegatronBertForMaskedLM, MegatronBertForMultipleChoice, MegatronBertForNextSentencePrediction, MegatronBertForPreTraining, MegatronBertForQuestionAnswering, MegatronBertForSequenceClassification, MegatronBertForTokenClassification, MegatronBertModel, MistralForCausalLM, MistralForSequenceClassification, MistralForTokenClassification, MistralModel, MixtralForCausalLM, MixtralForSequenceClassification, MixtralForTokenClassification, MixtralModel, MobileBertForMaskedLM, MobileBertForMultipleChoice, MobileBertForNextSentencePrediction, MobileBertForPreTraining, MobileBertForQuestionAnswering, MobileBertForSequenceClassification, MobileBertForTokenClassification, MobileBertModel, NezhaForMaskedLM, NezhaForMultipleChoice, NezhaForNextSentencePrediction, NezhaForPreTraining, NezhaForQuestionAnswering, NezhaForSequenceClassification, NezhaForTokenClassification, NezhaModel, OPTForCausalLM, OPTForQuestionAnswering, OPTForSequenceClassification, OPTModel, PLBartForCausalLM, PLBartForConditionalGeneration, PLBartForSequenceClassification, PLBartModel, PeftModelForCausalLM, PeftModelForSeq2SeqLM, PegasusForCausalLM, PegasusForConditionalGeneration, PegasusModel, Qwen2ForCausalLM, Qwen2ForSequenceClassification, Qwen2ForTokenClassification, Qwen2Model, Qwen2MoeForCausalLM, Qwen2MoeForSequenceClassification, Qwen2MoeForTokenClassification, Qwen2MoeModel, ResNetBackbone, ResNetForImageClassification, ResNetModel, RobertaForCausalLM, RobertaForMaskedLM, RobertaForMultipleChoice, RobertaForQuestionAnswering, RobertaForSequenceClassification, RobertaForTokenClassification, RobertaModel, SegformerForImageClassification, SegformerForSemanticSegmentation, SegformerModel, Speech2Text2Decoder, Speech2Text2ForCausalLM, Speech2TextForConditionalGeneration, Speech2TextModel, SwinBackbone, SwinForImageClassification, SwinForMaskedImageModeling, SwinModel, T5ForConditionalGeneration, T5ForQuestionAnswering, T5ForSequenceClassification, T5ForTokenClassification, T5Model, TrOCRDecoder, TrOCRForCausalLM, ViTForImageClassification, ViTForMaskedImageModeling, ViTModel, Wav2Vec2ForCTC, Wav2Vec2ForMaskedLM, Wav2Vec2ForPreTraining, Wav2Vec2ForSequenceClassification, Wav2Vec2Model, XGLMForCausalLM, XGLMModel)', 'google/mobilenet_v2_1.0_224 batch=16 (NotImplementedError: Model MobileNetV2ForImageClassification is not supported yet, supported models: AlbertForMaskedLM, AlbertForMultipleChoice, AlbertForPreTraining, AlbertForQuestionAnswering, AlbertForSequenceClassification, AlbertForTokenClassification, AlbertModel, AltCLIPModel, AltCLIPTextModel, AltCLIPVisionModel, BartForCausalLM, BartForConditionalGeneration, BartForQuestionAnswering, BartForSequenceClassification, BartModel, BertForMaskedLM, BertForMultipleChoice, BertForNextSentencePrediction, BertForPreTraining, BertForQuestionAnswering, BertForSequenceClassification, BertForTokenClassification, BertLMHeadModel, BertModel, BlenderbotForCausalLM, BlenderbotForConditionalGeneration, BlenderbotModel, BlenderbotSmallForCausalLM, BlenderbotSmallForConditionalGeneration, BlenderbotSmallModel, BloomForCausalLM, BloomForQuestionAnswering, BloomForSequenceClassification, BloomForTokenClassification, BloomModel, CLIPForImageClassification, CLIPModel, CLIPTextModel, CLIPTextModelWithProjection, CLIPVisionModel, CLIPVisionModelWithProjection, CohereForCausalLM, CohereModel, ConvNextBackbone, ConvNextForImageClassification, ConvNextModel, DebertaForMaskedLM, DebertaForQuestionAnswering, DebertaForSequenceClassification, DebertaForTokenClassification, DebertaModel, DebertaV2ForMaskedLM, DebertaV2ForMultipleChoice, DebertaV2ForQuestionAnswering, DebertaV2ForSequenceClassification, DebertaV2ForTokenClassification, DebertaV2Model, Dinov2Backbone, Dinov2ForImageClassification, Dinov2Model, DistilBertForMaskedLM, DistilBertForMultipleChoice, DistilBertForQuestionAnswering, DistilBertForSequenceClassification, DistilBertForTokenClassification, DistilBertModel, DonutSwinModel, ElectraForCausalLM, ElectraForMaskedLM, ElectraForMultipleChoice, ElectraForPreTraining, ElectraForQuestionAnswering, ElectraForSequenceClassification, ElectraForTokenClassification, ElectraModel, GPT2DoubleHeadsModel, GPT2ForQuestionAnswering, GPT2ForSequenceClassification, GPT2ForTokenClassification, GPT2LMHeadModel, GPT2Model, GPTJForCausalLM, GPTJForQuestionAnswering, GPTJForSequenceClassification, GPTJModel, GPTNeoForCausalLM, GPTNeoForQuestionAnswering, GPTNeoForSequenceClassification, GPTNeoForTokenClassification, GPTNeoModel, GitVisionModel, HieraBackbone, HieraForImageClassification, HieraForPreTraining, HieraModel, HubertForCTC, HubertForSequenceClassification, HubertModel, LayoutLMForMaskedLM, LayoutLMForQuestionAnswering, LayoutLMForSequenceClassification, LayoutLMForTokenClassification, LayoutLMModel, LlamaForCausalLM, LlamaForQuestionAnswering, LlamaForSequenceClassification, LlamaForTokenClassification, LlamaModel, LxmertForPreTraining, LxmertForQuestionAnswering, LxmertModel, M2M100ForConditionalGeneration, M2M100Model, MBartForCausalLM, MBartForConditionalGeneration, MBartForQuestionAnswering, MBartForSequenceClassification, MBartModel, MT5ForConditionalGeneration, MT5ForQuestionAnswering, MT5ForSequenceClassification, MT5ForTokenClassification, MT5Model, MarianForCausalLM, MarianMTModel, MarianModel, MegatronBertForCausalLM, MegatronBertForMaskedLM, MegatronBertForMultipleChoice, MegatronBertForNextSentencePrediction, MegatronBertForPreTraining, MegatronBertForQuestionAnswering, MegatronBertForSequenceClassification, MegatronBertForTokenClassification, MegatronBertModel, MistralForCausalLM, MistralForSequenceClassification, MistralForTokenClassification, MistralModel, MixtralForCausalLM, MixtralForSequenceClassification, MixtralForTokenClassification, MixtralModel, MobileBertForMaskedLM, MobileBertForMultipleChoice, MobileBertForNextSentencePrediction, MobileBertForPreTraining, MobileBertForQuestionAnswering, MobileBertForSequenceClassification, MobileBertForTokenClassification, MobileBertModel, NezhaForMaskedLM, NezhaForMultipleChoice, NezhaForNextSentencePrediction, NezhaForPreTraining, NezhaForQuestionAnswering, NezhaForSequenceClassification, NezhaForTokenClassification, NezhaModel, OPTForCausalLM, OPTForQuestionAnswering, OPTForSequenceClassification, OPTModel, PLBartForCausalLM, PLBartForConditionalGeneration, PLBartForSequenceClassification, PLBartModel, PeftModelForCausalLM, PeftModelForSeq2SeqLM, PegasusForCausalLM, PegasusForConditionalGeneration, PegasusModel, Qwen2ForCausalLM, Qwen2ForSequenceClassification, Qwen2ForTokenClassification, Qwen2Model, Qwen2MoeForCausalLM, Qwen2MoeForSequenceClassification, Qwen2MoeForTokenClassification, Qwen2MoeModel, ResNetBackbone, ResNetForImageClassification, ResNetModel, RobertaForCausalLM, RobertaForMaskedLM, RobertaForMultipleChoice, RobertaForQuestionAnswering, RobertaForSequenceClassification, RobertaForTokenClassification, RobertaModel, SegformerForImageClassification, SegformerForSemanticSegmentation, SegformerModel, Speech2Text2Decoder, Speech2Text2ForCausalLM, Speech2TextForConditionalGeneration, Speech2TextModel, SwinBackbone, SwinForImageClassification, SwinForMaskedImageModeling, SwinModel, T5ForConditionalGeneration, T5ForQuestionAnswering, T5ForSequenceClassification, T5ForTokenClassification, T5Model, TrOCRDecoder, TrOCRForCausalLM, ViTForImageClassification, ViTForMaskedImageModeling, ViTModel, Wav2Vec2ForCTC, Wav2Vec2ForMaskedLM, Wav2Vec2ForPreTraining, Wav2Vec2ForSequenceClassification, Wav2Vec2Model, XGLMForCausalLM, XGLMModel)', 'google/mobilenet_v2_1.0_224 batch=32 (NotImplementedError: Model MobileNetV2ForImageClassification is not supported yet, supported models: AlbertForMaskedLM, AlbertForMultipleChoice, AlbertForPreTraining, AlbertForQuestionAnswering, AlbertForSequenceClassification, AlbertForTokenClassification, AlbertModel, AltCLIPModel, AltCLIPTextModel, AltCLIPVisionModel, BartForCausalLM, BartForConditionalGeneration, BartForQuestionAnswering, BartForSequenceClassification, BartModel, BertForMaskedLM, BertForMultipleChoice, BertForNextSentencePrediction, BertForPreTraining, BertForQuestionAnswering, BertForSequenceClassification, BertForTokenClassification, BertLMHeadModel, BertModel, BlenderbotForCausalLM, BlenderbotForConditionalGeneration, BlenderbotModel, BlenderbotSmallForCausalLM, BlenderbotSmallForConditionalGeneration, BlenderbotSmallModel, BloomForCausalLM, BloomForQuestionAnswering, BloomForSequenceClassification, BloomForTokenClassification, BloomModel, CLIPForImageClassification, CLIPModel, CLIPTextModel, CLIPTextModelWithProjection, CLIPVisionModel, CLIPVisionModelWithProjection, CohereForCausalLM, CohereModel, ConvNextBackbone, ConvNextForImageClassification, ConvNextModel, DebertaForMaskedLM, DebertaForQuestionAnswering, DebertaForSequenceClassification, DebertaForTokenClassification, DebertaModel, DebertaV2ForMaskedLM, DebertaV2ForMultipleChoice, DebertaV2ForQuestionAnswering, DebertaV2ForSequenceClassification, DebertaV2ForTokenClassification, DebertaV2Model, Dinov2Backbone, Dinov2ForImageClassification, Dinov2Model, DistilBertForMaskedLM, DistilBertForMultipleChoice, DistilBertForQuestionAnswering, DistilBertForSequenceClassification, DistilBertForTokenClassification, DistilBertModel, DonutSwinModel, ElectraForCausalLM, ElectraForMaskedLM, ElectraForMultipleChoice, ElectraForPreTraining, ElectraForQuestionAnswering, ElectraForSequenceClassification, ElectraForTokenClassification, ElectraModel, GPT2DoubleHeadsModel, GPT2ForQuestionAnswering, GPT2ForSequenceClassification, GPT2ForTokenClassification, GPT2LMHeadModel, GPT2Model, GPTJForCausalLM, GPTJForQuestionAnswering, GPTJForSequenceClassification, GPTJModel, GPTNeoForCausalLM, GPTNeoForQuestionAnswering, GPTNeoForSequenceClassification, GPTNeoForTokenClassification, GPTNeoModel, GitVisionModel, HieraBackbone, HieraForImageClassification, HieraForPreTraining, HieraModel, HubertForCTC, HubertForSequenceClassification, HubertModel, LayoutLMForMaskedLM, LayoutLMForQuestionAnswering, LayoutLMForSequenceClassification, LayoutLMForTokenClassification, LayoutLMModel, LlamaForCausalLM, LlamaForQuestionAnswering, LlamaForSequenceClassification, LlamaForTokenClassification, LlamaModel, LxmertForPreTraining, LxmertForQuestionAnswering, LxmertModel, M2M100ForConditionalGeneration, M2M100Model, MBartForCausalLM, MBartForConditionalGeneration, MBartForQuestionAnswering, MBartForSequenceClassification, MBartModel, MT5ForConditionalGeneration, MT5ForQuestionAnswering, MT5ForSequenceClassification, MT5ForTokenClassification, MT5Model, MarianForCausalLM, MarianMTModel, MarianModel, MegatronBertForCausalLM, MegatronBertForMaskedLM, MegatronBertForMultipleChoice, MegatronBertForNextSentencePrediction, MegatronBertForPreTraining, MegatronBertForQuestionAnswering, MegatronBertForSequenceClassification, MegatronBertForTokenClassification, MegatronBertModel, MistralForCausalLM, MistralForSequenceClassification, MistralForTokenClassification, MistralModel, MixtralForCausalLM, MixtralForSequenceClassification, MixtralForTokenClassification, MixtralModel, MobileBertForMaskedLM, MobileBertForMultipleChoice, MobileBertForNextSentencePrediction, MobileBertForPreTraining, MobileBertForQuestionAnswering, MobileBertForSequenceClassification, MobileBertForTokenClassification, MobileBertModel, NezhaForMaskedLM, NezhaForMultipleChoice, NezhaForNextSentencePrediction, NezhaForPreTraining, NezhaForQuestionAnswering, NezhaForSequenceClassification, NezhaForTokenClassification, NezhaModel, OPTForCausalLM, OPTForQuestionAnswering, OPTForSequenceClassification, OPTModel, PLBartForCausalLM, PLBartForConditionalGeneration, PLBartForSequenceClassification, PLBartModel, PeftModelForCausalLM, PeftModelForSeq2SeqLM, PegasusForCausalLM, PegasusForConditionalGeneration, PegasusModel, Qwen2ForCausalLM, Qwen2ForSequenceClassification, Qwen2ForTokenClassification, Qwen2Model, Qwen2MoeForCausalLM, Qwen2MoeForSequenceClassification, Qwen2MoeForTokenClassification, Qwen2MoeModel, ResNetBackbone, ResNetForImageClassification, ResNetModel, RobertaForCausalLM, RobertaForMaskedLM, RobertaForMultipleChoice, RobertaForQuestionAnswering, RobertaForSequenceClassification, RobertaForTokenClassification, RobertaModel, SegformerForImageClassification, SegformerForSemanticSegmentation, SegformerModel, Speech2Text2Decoder, Speech2Text2ForCausalLM, Speech2TextForConditionalGeneration, Speech2TextModel, SwinBackbone, SwinForImageClassification, SwinForMaskedImageModeling, SwinModel, T5ForConditionalGeneration, T5ForQuestionAnswering, T5ForSequenceClassification, T5ForTokenClassification, T5Model, TrOCRDecoder, TrOCRForCausalLM, ViTForImageClassification, ViTForMaskedImageModeling, ViTModel, Wav2Vec2ForCTC, Wav2Vec2ForMaskedLM, Wav2Vec2ForPreTraining, Wav2Vec2ForSequenceClassification, Wav2Vec2Model, XGLMForCausalLM, XGLMModel)', 'google/mobilenet_v2_1.0_224 batch=64 (NotImplementedError: Model MobileNetV2ForImageClassification is not supported yet, supported models: AlbertForMaskedLM, AlbertForMultipleChoice, AlbertForPreTraining, AlbertForQuestionAnswering, AlbertForSequenceClassification, AlbertForTokenClassification, AlbertModel, AltCLIPModel, AltCLIPTextModel, AltCLIPVisionModel, BartForCausalLM, BartForConditionalGeneration, BartForQuestionAnswering, BartForSequenceClassification, BartModel, BertForMaskedLM, BertForMultipleChoice, BertForNextSentencePrediction, BertForPreTraining, BertForQuestionAnswering, BertForSequenceClassification, BertForTokenClassification, BertLMHeadModel, BertModel, BlenderbotForCausalLM, BlenderbotForConditionalGeneration, BlenderbotModel, BlenderbotSmallForCausalLM, BlenderbotSmallForConditionalGeneration, BlenderbotSmallModel, BloomForCausalLM, BloomForQuestionAnswering, BloomForSequenceClassification, BloomForTokenClassification, BloomModel, CLIPForImageClassification, CLIPModel, CLIPTextModel, CLIPTextModelWithProjection, CLIPVisionModel, CLIPVisionModelWithProjection, CohereForCausalLM, CohereModel, ConvNextBackbone, ConvNextForImageClassification, ConvNextModel, DebertaForMaskedLM, DebertaForQuestionAnswering, DebertaForSequenceClassification, DebertaForTokenClassification, DebertaModel, DebertaV2ForMaskedLM, DebertaV2ForMultipleChoice, DebertaV2ForQuestionAnswering, DebertaV2ForSequenceClassification, DebertaV2ForTokenClassification, DebertaV2Model, Dinov2Backbone, Dinov2ForImageClassification, Dinov2Model, DistilBertForMaskedLM, DistilBertForMultipleChoice, DistilBertForQuestionAnswering, DistilBertForSequenceClassification, DistilBertForTokenClassification, DistilBertModel, DonutSwinModel, ElectraForCausalLM, ElectraForMaskedLM, ElectraForMultipleChoice, ElectraForPreTraining, ElectraForQuestionAnswering, ElectraForSequenceClassification, ElectraForTokenClassification, ElectraModel, GPT2DoubleHeadsModel, GPT2ForQuestionAnswering, GPT2ForSequenceClassification, GPT2ForTokenClassification, GPT2LMHeadModel, GPT2Model, GPTJForCausalLM, GPTJForQuestionAnswering, GPTJForSequenceClassification, GPTJModel, GPTNeoForCausalLM, GPTNeoForQuestionAnswering, GPTNeoForSequenceClassification, GPTNeoForTokenClassification, GPTNeoModel, GitVisionModel, HieraBackbone, HieraForImageClassification, HieraForPreTraining, HieraModel, HubertForCTC, HubertForSequenceClassification, HubertModel, LayoutLMForMaskedLM, LayoutLMForQuestionAnswering, LayoutLMForSequenceClassification, LayoutLMForTokenClassification, LayoutLMModel, LlamaForCausalLM, LlamaForQuestionAnswering, LlamaForSequenceClassification, LlamaForTokenClassification, LlamaModel, LxmertForPreTraining, LxmertForQuestionAnswering, LxmertModel, M2M100ForConditionalGeneration, M2M100Model, MBartForCausalLM, MBartForConditionalGeneration, MBartForQuestionAnswering, MBartForSequenceClassification, MBartModel, MT5ForConditionalGeneration, MT5ForQuestionAnswering, MT5ForSequenceClassification, MT5ForTokenClassification, MT5Model, MarianForCausalLM, MarianMTModel, MarianModel, MegatronBertForCausalLM, MegatronBertForMaskedLM, MegatronBertForMultipleChoice, MegatronBertForNextSentencePrediction, MegatronBertForPreTraining, MegatronBertForQuestionAnswering, MegatronBertForSequenceClassification, MegatronBertForTokenClassification, MegatronBertModel, MistralForCausalLM, MistralForSequenceClassification, MistralForTokenClassification, MistralModel, MixtralForCausalLM, MixtralForSequenceClassification, MixtralForTokenClassification, MixtralModel, MobileBertForMaskedLM, MobileBertForMultipleChoice, MobileBertForNextSentencePrediction, MobileBertForPreTraining, MobileBertForQuestionAnswering, MobileBertForSequenceClassification, MobileBertForTokenClassification, MobileBertModel, NezhaForMaskedLM, NezhaForMultipleChoice, NezhaForNextSentencePrediction, NezhaForPreTraining, NezhaForQuestionAnswering, NezhaForSequenceClassification, NezhaForTokenClassification, NezhaModel, OPTForCausalLM, OPTForQuestionAnswering, OPTForSequenceClassification, OPTModel, PLBartForCausalLM, PLBartForConditionalGeneration, PLBartForSequenceClassification, PLBartModel, PeftModelForCausalLM, PeftModelForSeq2SeqLM, PegasusForCausalLM, PegasusForConditionalGeneration, PegasusModel, Qwen2ForCausalLM, Qwen2ForSequenceClassification, Qwen2ForTokenClassification, Qwen2Model, Qwen2MoeForCausalLM, Qwen2MoeForSequenceClassification, Qwen2MoeForTokenClassification, Qwen2MoeModel, ResNetBackbone, ResNetForImageClassification, ResNetModel, RobertaForCausalLM, RobertaForMaskedLM, RobertaForMultipleChoice, RobertaForQuestionAnswering, RobertaForSequenceClassification, RobertaForTokenClassification, RobertaModel, SegformerForImageClassification, SegformerForSemanticSegmentation, SegformerModel, Speech2Text2Decoder, Speech2Text2ForCausalLM, Speech2TextForConditionalGeneration, Speech2TextModel, SwinBackbone, SwinForImageClassification, SwinForMaskedImageModeling, SwinModel, T5ForConditionalGeneration, T5ForQuestionAnswering, T5ForSequenceClassification, T5ForTokenClassification, T5Model, TrOCRDecoder, TrOCRForCausalLM, ViTForImageClassification, ViTForMaskedImageModeling, ViTModel, Wav2Vec2ForCTC, Wav2Vec2ForMaskedLM, Wav2Vec2ForPreTraining, Wav2Vec2ForSequenceClassification, Wav2Vec2Model, XGLMForCausalLM, XGLMModel)', 'google/mobilenet_v2_1.0_224 batch=128 (NotImplementedError: Model MobileNetV2ForImageClassification is not supported yet, supported models: AlbertForMaskedLM, AlbertForMultipleChoice, AlbertForPreTraining, AlbertForQuestionAnswering, AlbertForSequenceClassification, AlbertForTokenClassification, AlbertModel, AltCLIPModel, AltCLIPTextModel, AltCLIPVisionModel, BartForCausalLM, BartForConditionalGeneration, BartForQuestionAnswering, BartForSequenceClassification, BartModel, BertForMaskedLM, BertForMultipleChoice, BertForNextSentencePrediction, BertForPreTraining, BertForQuestionAnswering, BertForSequenceClassification, BertForTokenClassification, BertLMHeadModel, BertModel, BlenderbotForCausalLM, BlenderbotForConditionalGeneration, BlenderbotModel, BlenderbotSmallForCausalLM, BlenderbotSmallForConditionalGeneration, BlenderbotSmallModel, BloomForCausalLM, BloomForQuestionAnswering, BloomForSequenceClassification, BloomForTokenClassification, BloomModel, CLIPForImageClassification, CLIPModel, CLIPTextModel, CLIPTextModelWithProjection, CLIPVisionModel, CLIPVisionModelWithProjection, CohereForCausalLM, CohereModel, ConvNextBackbone, ConvNextForImageClassification, ConvNextModel, DebertaForMaskedLM, DebertaForQuestionAnswering, DebertaForSequenceClassification, DebertaForTokenClassification, DebertaModel, DebertaV2ForMaskedLM, DebertaV2ForMultipleChoice, DebertaV2ForQuestionAnswering, DebertaV2ForSequenceClassification, DebertaV2ForTokenClassification, DebertaV2Model, Dinov2Backbone, Dinov2ForImageClassification, Dinov2Model, DistilBertForMaskedLM, DistilBertForMultipleChoice, DistilBertForQuestionAnswering, DistilBertForSequenceClassification, DistilBertForTokenClassification, DistilBertModel, DonutSwinModel, ElectraForCausalLM, ElectraForMaskedLM, ElectraForMultipleChoice, ElectraForPreTraining, ElectraForQuestionAnswering, ElectraForSequenceClassification, ElectraForTokenClassification, ElectraModel, GPT2DoubleHeadsModel, GPT2ForQuestionAnswering, GPT2ForSequenceClassification, GPT2ForTokenClassification, GPT2LMHeadModel, GPT2Model, GPTJForCausalLM, GPTJForQuestionAnswering, GPTJForSequenceClassification, GPTJModel, GPTNeoForCausalLM, GPTNeoForQuestionAnswering, GPTNeoForSequenceClassification, GPTNeoForTokenClassification, GPTNeoModel, GitVisionModel, HieraBackbone, HieraForImageClassification, HieraForPreTraining, HieraModel, HubertForCTC, HubertForSequenceClassification, HubertModel, LayoutLMForMaskedLM, LayoutLMForQuestionAnswering, LayoutLMForSequenceClassification, LayoutLMForTokenClassification, LayoutLMModel, LlamaForCausalLM, LlamaForQuestionAnswering, LlamaForSequenceClassification, LlamaForTokenClassification, LlamaModel, LxmertForPreTraining, LxmertForQuestionAnswering, LxmertModel, M2M100ForConditionalGeneration, M2M100Model, MBartForCausalLM, MBartForConditionalGeneration, MBartForQuestionAnswering, MBartForSequenceClassification, MBartModel, MT5ForConditionalGeneration, MT5ForQuestionAnswering, MT5ForSequenceClassification, MT5ForTokenClassification, MT5Model, MarianForCausalLM, MarianMTModel, MarianModel, MegatronBertForCausalLM, MegatronBertForMaskedLM, MegatronBertForMultipleChoice, MegatronBertForNextSentencePrediction, MegatronBertForPreTraining, MegatronBertForQuestionAnswering, MegatronBertForSequenceClassification, MegatronBertForTokenClassification, MegatronBertModel, MistralForCausalLM, MistralForSequenceClassification, MistralForTokenClassification, MistralModel, MixtralForCausalLM, MixtralForSequenceClassification, MixtralForTokenClassification, MixtralModel, MobileBertForMaskedLM, MobileBertForMultipleChoice, MobileBertForNextSentencePrediction, MobileBertForPreTraining, MobileBertForQuestionAnswering, MobileBertForSequenceClassification, MobileBertForTokenClassification, MobileBertModel, NezhaForMaskedLM, NezhaForMultipleChoice, NezhaForNextSentencePrediction, NezhaForPreTraining, NezhaForQuestionAnswering, NezhaForSequenceClassification, NezhaForTokenClassification, NezhaModel, OPTForCausalLM, OPTForQuestionAnswering, OPTForSequenceClassification, OPTModel, PLBartForCausalLM, PLBartForConditionalGeneration, PLBartForSequenceClassification, PLBartModel, PeftModelForCausalLM, PeftModelForSeq2SeqLM, PegasusForCausalLM, PegasusForConditionalGeneration, PegasusModel, Qwen2ForCausalLM, Qwen2ForSequenceClassification, Qwen2ForTokenClassification, Qwen2Model, Qwen2MoeForCausalLM, Qwen2MoeForSequenceClassification, Qwen2MoeForTokenClassification, Qwen2MoeModel, ResNetBackbone, ResNetForImageClassification, ResNetModel, RobertaForCausalLM, RobertaForMaskedLM, RobertaForMultipleChoice, RobertaForQuestionAnswering, RobertaForSequenceClassification, RobertaForTokenClassification, RobertaModel, SegformerForImageClassification, SegformerForSemanticSegmentation, SegformerModel, Speech2Text2Decoder, Speech2Text2ForCausalLM, Speech2TextForConditionalGeneration, Speech2TextModel, SwinBackbone, SwinForImageClassification, SwinForMaskedImageModeling, SwinModel, T5ForConditionalGeneration, T5ForQuestionAnswering, T5ForSequenceClassification, T5ForTokenClassification, T5Model, TrOCRDecoder, TrOCRForCausalLM, ViTForImageClassification, ViTForMaskedImageModeling, ViTModel, Wav2Vec2ForCTC, Wav2Vec2ForMaskedLM, Wav2Vec2ForPreTraining, Wav2Vec2ForSequenceClassification, Wav2Vec2Model, XGLMForCausalLM, XGLMModel)', 'google/mobilenet_v2_1.0_224 batch=1 (NotImplementedError: Model MobileNetV2ForImageClassification is not supported yet, supported models: AlbertForMaskedLM, AlbertForMultipleChoice, AlbertForPreTraining, AlbertForQuestionAnswering, AlbertForSequenceClassification, AlbertForTokenClassification, AlbertModel, AltCLIPModel, AltCLIPTextModel, AltCLIPVisionModel, BartForCausalLM, BartForConditionalGeneration, BartForQuestionAnswering, BartForSequenceClassification, BartModel, BertForMaskedLM, BertForMultipleChoice, BertForNextSentencePrediction, BertForPreTraining, BertForQuestionAnswering, BertForSequenceClassification, BertForTokenClassification, BertLMHeadModel, BertModel, BlenderbotForCausalLM, BlenderbotForConditionalGeneration, BlenderbotModel, BlenderbotSmallForCausalLM, BlenderbotSmallForConditionalGeneration, BlenderbotSmallModel, BloomForCausalLM, BloomForQuestionAnswering, BloomForSequenceClassification, BloomForTokenClassification, BloomModel, CLIPForImageClassification, CLIPModel, CLIPTextModel, CLIPTextModelWithProjection, CLIPVisionModel, CLIPVisionModelWithProjection, CohereForCausalLM, CohereModel, ConvNextBackbone, ConvNextForImageClassification, ConvNextModel, DebertaForMaskedLM, DebertaForQuestionAnswering, DebertaForSequenceClassification, DebertaForTokenClassification, DebertaModel, DebertaV2ForMaskedLM, DebertaV2ForMultipleChoice, DebertaV2ForQuestionAnswering, DebertaV2ForSequenceClassification, DebertaV2ForTokenClassification, DebertaV2Model, Dinov2Backbone, Dinov2ForImageClassification, Dinov2Model, DistilBertForMaskedLM, DistilBertForMultipleChoice, DistilBertForQuestionAnswering, DistilBertForSequenceClassification, DistilBertForTokenClassification, DistilBertModel, DonutSwinModel, ElectraForCausalLM, ElectraForMaskedLM, ElectraForMultipleChoice, ElectraForPreTraining, ElectraForQuestionAnswering, ElectraForSequenceClassification, ElectraForTokenClassification, ElectraModel, GPT2DoubleHeadsModel, GPT2ForQuestionAnswering, GPT2ForSequenceClassification, GPT2ForTokenClassification, GPT2LMHeadModel, GPT2Model, GPTJForCausalLM, GPTJForQuestionAnswering, GPTJForSequenceClassification, GPTJModel, GPTNeoForCausalLM, GPTNeoForQuestionAnswering, GPTNeoForSequenceClassification, GPTNeoForTokenClassification, GPTNeoModel, GitVisionModel, HieraBackbone, HieraForImageClassification, HieraForPreTraining, HieraModel, HubertForCTC, HubertForSequenceClassification, HubertModel, LayoutLMForMaskedLM, LayoutLMForQuestionAnswering, LayoutLMForSequenceClassification, LayoutLMForTokenClassification, LayoutLMModel, LlamaForCausalLM, LlamaForQuestionAnswering, LlamaForSequenceClassification, LlamaForTokenClassification, LlamaModel, LxmertForPreTraining, LxmertForQuestionAnswering, LxmertModel, M2M100ForConditionalGeneration, M2M100Model, MBartForCausalLM, MBartForConditionalGeneration, MBartForQuestionAnswering, MBartForSequenceClassification, MBartModel, MT5ForConditionalGeneration, MT5ForQuestionAnswering, MT5ForSequenceClassification, MT5ForTokenClassification, MT5Model, MarianForCausalLM, MarianMTModel, MarianModel, MegatronBertForCausalLM, MegatronBertForMaskedLM, MegatronBertForMultipleChoice, MegatronBertForNextSentencePrediction, MegatronBertForPreTraining, MegatronBertForQuestionAnswering, MegatronBertForSequenceClassification, MegatronBertForTokenClassification, MegatronBertModel, MistralForCausalLM, MistralForSequenceClassification, MistralForTokenClassification, MistralModel, MixtralForCausalLM, MixtralForSequenceClassification, MixtralForTokenClassification, MixtralModel, MobileBertForMaskedLM, MobileBertForMultipleChoice, MobileBertForNextSentencePrediction, MobileBertForPreTraining, MobileBertForQuestionAnswering, MobileBertForSequenceClassification, MobileBertForTokenClassification, MobileBertModel, NezhaForMaskedLM, NezhaForMultipleChoice, NezhaForNextSentencePrediction, NezhaForPreTraining, NezhaForQuestionAnswering, NezhaForSequenceClassification, NezhaForTokenClassification, NezhaModel, OPTForCausalLM, OPTForQuestionAnswering, OPTForSequenceClassification, OPTModel, PLBartForCausalLM, PLBartForConditionalGeneration, PLBartForSequenceClassification, PLBartModel, PeftModelForCausalLM, PeftModelForSeq2SeqLM, PegasusForCausalLM, PegasusForConditionalGeneration, PegasusModel, Qwen2ForCausalLM, Qwen2ForSequenceClassification, Qwen2ForTokenClassification, Qwen2Model, Qwen2MoeForCausalLM, Qwen2MoeForSequenceClassification, Qwen2MoeForTokenClassification, Qwen2MoeModel, ResNetBackbone, ResNetForImageClassification, ResNetModel, RobertaForCausalLM, RobertaForMaskedLM, RobertaForMultipleChoice, RobertaForQuestionAnswering, RobertaForSequenceClassification, RobertaForTokenClassification, RobertaModel, SegformerForImageClassification, SegformerForSemanticSegmentation, SegformerModel, Speech2Text2Decoder, Speech2Text2ForCausalLM, Speech2TextForConditionalGeneration, Speech2TextModel, SwinBackbone, SwinForImageClassification, SwinForMaskedImageModeling, SwinModel, T5ForConditionalGeneration, T5ForQuestionAnswering, T5ForSequenceClassification, T5ForTokenClassification, T5Model, TrOCRDecoder, TrOCRForCausalLM, ViTForImageClassification, ViTForMaskedImageModeling, ViTModel, Wav2Vec2ForCTC, Wav2Vec2ForMaskedLM, Wav2Vec2ForPreTraining, Wav2Vec2ForSequenceClassification, Wav2Vec2Model, XGLMForCausalLM, XGLMModel)', 'google/mobilenet_v2_1.0_224 batch=8 (NotImplementedError: Model MobileNetV2ForImageClassification is not supported yet, supported models: AlbertForMaskedLM, AlbertForMultipleChoice, AlbertForPreTraining, AlbertForQuestionAnswering, AlbertForSequenceClassification, AlbertForTokenClassification, AlbertModel, AltCLIPModel, AltCLIPTextModel, AltCLIPVisionModel, BartForCausalLM, BartForConditionalGeneration, BartForQuestionAnswering, BartForSequenceClassification, BartModel, BertForMaskedLM, BertForMultipleChoice, BertForNextSentencePrediction, BertForPreTraining, BertForQuestionAnswering, BertForSequenceClassification, BertForTokenClassification, BertLMHeadModel, BertModel, BlenderbotForCausalLM, BlenderbotForConditionalGeneration, BlenderbotModel, BlenderbotSmallForCausalLM, BlenderbotSmallForConditionalGeneration, BlenderbotSmallModel, BloomForCausalLM, BloomForQuestionAnswering, BloomForSequenceClassification, BloomForTokenClassification, BloomModel, CLIPForImageClassification, CLIPModel, CLIPTextModel, CLIPTextModelWithProjection, CLIPVisionModel, CLIPVisionModelWithProjection, CohereForCausalLM, CohereModel, ConvNextBackbone, ConvNextForImageClassification, ConvNextModel, DebertaForMaskedLM, DebertaForQuestionAnswering, DebertaForSequenceClassification, DebertaForTokenClassification, DebertaModel, DebertaV2ForMaskedLM, DebertaV2ForMultipleChoice, DebertaV2ForQuestionAnswering, DebertaV2ForSequenceClassification, DebertaV2ForTokenClassification, DebertaV2Model, Dinov2Backbone, Dinov2ForImageClassification, Dinov2Model, DistilBertForMaskedLM, DistilBertForMultipleChoice, DistilBertForQuestionAnswering, DistilBertForSequenceClassification, DistilBertForTokenClassification, DistilBertModel, DonutSwinModel, ElectraForCausalLM, ElectraForMaskedLM, ElectraForMultipleChoice, ElectraForPreTraining, ElectraForQuestionAnswering, ElectraForSequenceClassification, ElectraForTokenClassification, ElectraModel, GPT2DoubleHeadsModel, GPT2ForQuestionAnswering, GPT2ForSequenceClassification, GPT2ForTokenClassification, GPT2LMHeadModel, GPT2Model, GPTJForCausalLM, GPTJForQuestionAnswering, GPTJForSequenceClassification, GPTJModel, GPTNeoForCausalLM, GPTNeoForQuestionAnswering, GPTNeoForSequenceClassification, GPTNeoForTokenClassification, GPTNeoModel, GitVisionModel, HieraBackbone, HieraForImageClassification, HieraForPreTraining, HieraModel, HubertForCTC, HubertForSequenceClassification, HubertModel, LayoutLMForMaskedLM, LayoutLMForQuestionAnswering, LayoutLMForSequenceClassification, LayoutLMForTokenClassification, LayoutLMModel, LlamaForCausalLM, LlamaForQuestionAnswering, LlamaForSequenceClassification, LlamaForTokenClassification, LlamaModel, LxmertForPreTraining, LxmertForQuestionAnswering, LxmertModel, M2M100ForConditionalGeneration, M2M100Model, MBartForCausalLM, MBartForConditionalGeneration, MBartForQuestionAnswering, MBartForSequenceClassification, MBartModel, MT5ForConditionalGeneration, MT5ForQuestionAnswering, MT5ForSequenceClassification, MT5ForTokenClassification, MT5Model, MarianForCausalLM, MarianMTModel, MarianModel, MegatronBertForCausalLM, MegatronBertForMaskedLM, MegatronBertForMultipleChoice, MegatronBertForNextSentencePrediction, MegatronBertForPreTraining, MegatronBertForQuestionAnswering, MegatronBertForSequenceClassification, MegatronBertForTokenClassification, MegatronBertModel, MistralForCausalLM, MistralForSequenceClassification, MistralForTokenClassification, MistralModel, MixtralForCausalLM, MixtralForSequenceClassification, MixtralForTokenClassification, MixtralModel, MobileBertForMaskedLM, MobileBertForMultipleChoice, MobileBertForNextSentencePrediction, MobileBertForPreTraining, MobileBertForQuestionAnswering, MobileBertForSequenceClassification, MobileBertForTokenClassification, MobileBertModel, NezhaForMaskedLM, NezhaForMultipleChoice, NezhaForNextSentencePrediction, NezhaForPreTraining, NezhaForQuestionAnswering, NezhaForSequenceClassification, NezhaForTokenClassification, NezhaModel, OPTForCausalLM, OPTForQuestionAnswering, OPTForSequenceClassification, OPTModel, PLBartForCausalLM, PLBartForConditionalGeneration, PLBartForSequenceClassification, PLBartModel, PeftModelForCausalLM, PeftModelForSeq2SeqLM, PegasusForCausalLM, PegasusForConditionalGeneration, PegasusModel, Qwen2ForCausalLM, Qwen2ForSequenceClassification, Qwen2ForTokenClassification, Qwen2Model, Qwen2MoeForCausalLM, Qwen2MoeForSequenceClassification, Qwen2MoeForTokenClassification, Qwen2MoeModel, ResNetBackbone, ResNetForImageClassification, ResNetModel, RobertaForCausalLM, RobertaForMaskedLM, RobertaForMultipleChoice, RobertaForQuestionAnswering, RobertaForSequenceClassification, RobertaForTokenClassification, RobertaModel, SegformerForImageClassification, SegformerForSemanticSegmentation, SegformerModel, Speech2Text2Decoder, Speech2Text2ForCausalLM, Speech2TextForConditionalGeneration, Speech2TextModel, SwinBackbone, SwinForImageClassification, SwinForMaskedImageModeling, SwinModel, T5ForConditionalGeneration, T5ForQuestionAnswering, T5ForSequenceClassification, T5ForTokenClassification, T5Model, TrOCRDecoder, TrOCRForCausalLM, ViTForImageClassification, ViTForMaskedImageModeling, ViTModel, Wav2Vec2ForCTC, Wav2Vec2ForMaskedLM, Wav2Vec2ForPreTraining, Wav2Vec2ForSequenceClassification, Wav2Vec2Model, XGLMForCausalLM, XGLMModel)', 'google/mobilenet_v2_1.0_224 batch=16 (NotImplementedError: Model MobileNetV2ForImageClassification is not supported yet, supported models: AlbertForMaskedLM, AlbertForMultipleChoice, AlbertForPreTraining, AlbertForQuestionAnswering, AlbertForSequenceClassification, AlbertForTokenClassification, AlbertModel, AltCLIPModel, AltCLIPTextModel, AltCLIPVisionModel, BartForCausalLM, BartForConditionalGeneration, BartForQuestionAnswering, BartForSequenceClassification, BartModel, BertForMaskedLM, BertForMultipleChoice, BertForNextSentencePrediction, BertForPreTraining, BertForQuestionAnswering, BertForSequenceClassification, BertForTokenClassification, BertLMHeadModel, BertModel, BlenderbotForCausalLM, BlenderbotForConditionalGeneration, BlenderbotModel, BlenderbotSmallForCausalLM, BlenderbotSmallForConditionalGeneration, BlenderbotSmallModel, BloomForCausalLM, BloomForQuestionAnswering, BloomForSequenceClassification, BloomForTokenClassification, BloomModel, CLIPForImageClassification, CLIPModel, CLIPTextModel, CLIPTextModelWithProjection, CLIPVisionModel, CLIPVisionModelWithProjection, CohereForCausalLM, CohereModel, ConvNextBackbone, ConvNextForImageClassification, ConvNextModel, DebertaForMaskedLM, DebertaForQuestionAnswering, DebertaForSequenceClassification, DebertaForTokenClassification, DebertaModel, DebertaV2ForMaskedLM, DebertaV2ForMultipleChoice, DebertaV2ForQuestionAnswering, DebertaV2ForSequenceClassification, DebertaV2ForTokenClassification, DebertaV2Model, Dinov2Backbone, Dinov2ForImageClassification, Dinov2Model, DistilBertForMaskedLM, DistilBertForMultipleChoice, DistilBertForQuestionAnswering, DistilBertForSequenceClassification, DistilBertForTokenClassification, DistilBertModel, DonutSwinModel, ElectraForCausalLM, ElectraForMaskedLM, ElectraForMultipleChoice, ElectraForPreTraining, ElectraForQuestionAnswering, ElectraForSequenceClassification, ElectraForTokenClassification, ElectraModel, GPT2DoubleHeadsModel, GPT2ForQuestionAnswering, GPT2ForSequenceClassification, GPT2ForTokenClassification, GPT2LMHeadModel, GPT2Model, GPTJForCausalLM, GPTJForQuestionAnswering, GPTJForSequenceClassification, GPTJModel, GPTNeoForCausalLM, GPTNeoForQuestionAnswering, GPTNeoForSequenceClassification, GPTNeoForTokenClassification, GPTNeoModel, GitVisionModel, HieraBackbone, HieraForImageClassification, HieraForPreTraining, HieraModel, HubertForCTC, HubertForSequenceClassification, HubertModel, LayoutLMForMaskedLM, LayoutLMForQuestionAnswering, LayoutLMForSequenceClassification, LayoutLMForTokenClassification, LayoutLMModel, LlamaForCausalLM, LlamaForQuestionAnswering, LlamaForSequenceClassification, LlamaForTokenClassification, LlamaModel, LxmertForPreTraining, LxmertForQuestionAnswering, LxmertModel, M2M100ForConditionalGeneration, M2M100Model, MBartForCausalLM, MBartForConditionalGeneration, MBartForQuestionAnswering, MBartForSequenceClassification, MBartModel, MT5ForConditionalGeneration, MT5ForQuestionAnswering, MT5ForSequenceClassification, MT5ForTokenClassification, MT5Model, MarianForCausalLM, MarianMTModel, MarianModel, MegatronBertForCausalLM, MegatronBertForMaskedLM, MegatronBertForMultipleChoice, MegatronBertForNextSentencePrediction, MegatronBertForPreTraining, MegatronBertForQuestionAnswering, MegatronBertForSequenceClassification, MegatronBertForTokenClassification, MegatronBertModel, MistralForCausalLM, MistralForSequenceClassification, MistralForTokenClassification, MistralModel, MixtralForCausalLM, MixtralForSequenceClassification, MixtralForTokenClassification, MixtralModel, MobileBertForMaskedLM, MobileBertForMultipleChoice, MobileBertForNextSentencePrediction, MobileBertForPreTraining, MobileBertForQuestionAnswering, MobileBertForSequenceClassification, MobileBertForTokenClassification, MobileBertModel, NezhaForMaskedLM, NezhaForMultipleChoice, NezhaForNextSentencePrediction, NezhaForPreTraining, NezhaForQuestionAnswering, NezhaForSequenceClassification, NezhaForTokenClassification, NezhaModel, OPTForCausalLM, OPTForQuestionAnswering, OPTForSequenceClassification, OPTModel, PLBartForCausalLM, PLBartForConditionalGeneration, PLBartForSequenceClassification, PLBartModel, PeftModelForCausalLM, PeftModelForSeq2SeqLM, PegasusForCausalLM, PegasusForConditionalGeneration, PegasusModel, Qwen2ForCausalLM, Qwen2ForSequenceClassification, Qwen2ForTokenClassification, Qwen2Model, Qwen2MoeForCausalLM, Qwen2MoeForSequenceClassification, Qwen2MoeForTokenClassification, Qwen2MoeModel, ResNetBackbone, ResNetForImageClassification, ResNetModel, RobertaForCausalLM, RobertaForMaskedLM, RobertaForMultipleChoice, RobertaForQuestionAnswering, RobertaForSequenceClassification, RobertaForTokenClassification, RobertaModel, SegformerForImageClassification, SegformerForSemanticSegmentation, SegformerModel, Speech2Text2Decoder, Speech2Text2ForCausalLM, Speech2TextForConditionalGeneration, Speech2TextModel, SwinBackbone, SwinForImageClassification, SwinForMaskedImageModeling, SwinModel, T5ForConditionalGeneration, T5ForQuestionAnswering, T5ForSequenceClassification, T5ForTokenClassification, T5Model, TrOCRDecoder, TrOCRForCausalLM, ViTForImageClassification, ViTForMaskedImageModeling, ViTModel, Wav2Vec2ForCTC, Wav2Vec2ForMaskedLM, Wav2Vec2ForPreTraining, Wav2Vec2ForSequenceClassification, Wav2Vec2Model, XGLMForCausalLM, XGLMModel)', 'google/mobilenet_v2_1.0_224 batch=32 (NotImplementedError: Model MobileNetV2ForImageClassification is not supported yet, supported models: AlbertForMaskedLM, AlbertForMultipleChoice, AlbertForPreTraining, AlbertForQuestionAnswering, AlbertForSequenceClassification, AlbertForTokenClassification, AlbertModel, AltCLIPModel, AltCLIPTextModel, AltCLIPVisionModel, BartForCausalLM, BartForConditionalGeneration, BartForQuestionAnswering, BartForSequenceClassification, BartModel, BertForMaskedLM, BertForMultipleChoice, BertForNextSentencePrediction, BertForPreTraining, BertForQuestionAnswering, BertForSequenceClassification, BertForTokenClassification, BertLMHeadModel, BertModel, BlenderbotForCausalLM, BlenderbotForConditionalGeneration, BlenderbotModel, BlenderbotSmallForCausalLM, BlenderbotSmallForConditionalGeneration, BlenderbotSmallModel, BloomForCausalLM, BloomForQuestionAnswering, BloomForSequenceClassification, BloomForTokenClassification, BloomModel, CLIPForImageClassification, CLIPModel, CLIPTextModel, CLIPTextModelWithProjection, CLIPVisionModel, CLIPVisionModelWithProjection, CohereForCausalLM, CohereModel, ConvNextBackbone, ConvNextForImageClassification, ConvNextModel, DebertaForMaskedLM, DebertaForQuestionAnswering, DebertaForSequenceClassification, DebertaForTokenClassification, DebertaModel, DebertaV2ForMaskedLM, DebertaV2ForMultipleChoice, DebertaV2ForQuestionAnswering, DebertaV2ForSequenceClassification, DebertaV2ForTokenClassification, DebertaV2Model, Dinov2Backbone, Dinov2ForImageClassification, Dinov2Model, DistilBertForMaskedLM, DistilBertForMultipleChoice, DistilBertForQuestionAnswering, DistilBertForSequenceClassification, DistilBertForTokenClassification, DistilBertModel, DonutSwinModel, ElectraForCausalLM, ElectraForMaskedLM, ElectraForMultipleChoice, ElectraForPreTraining, ElectraForQuestionAnswering, ElectraForSequenceClassification, ElectraForTokenClassification, ElectraModel, GPT2DoubleHeadsModel, GPT2ForQuestionAnswering, GPT2ForSequenceClassification, GPT2ForTokenClassification, GPT2LMHeadModel, GPT2Model, GPTJForCausalLM, GPTJForQuestionAnswering, GPTJForSequenceClassification, GPTJModel, GPTNeoForCausalLM, GPTNeoForQuestionAnswering, GPTNeoForSequenceClassification, GPTNeoForTokenClassification, GPTNeoModel, GitVisionModel, HieraBackbone, HieraForImageClassification, HieraForPreTraining, HieraModel, HubertForCTC, HubertForSequenceClassification, HubertModel, LayoutLMForMaskedLM, LayoutLMForQuestionAnswering, LayoutLMForSequenceClassification, LayoutLMForTokenClassification, LayoutLMModel, LlamaForCausalLM, LlamaForQuestionAnswering, LlamaForSequenceClassification, LlamaForTokenClassification, LlamaModel, LxmertForPreTraining, LxmertForQuestionAnswering, LxmertModel, M2M100ForConditionalGeneration, M2M100Model, MBartForCausalLM, MBartForConditionalGeneration, MBartForQuestionAnswering, MBartForSequenceClassification, MBartModel, MT5ForConditionalGeneration, MT5ForQuestionAnswering, MT5ForSequenceClassification, MT5ForTokenClassification, MT5Model, MarianForCausalLM, MarianMTModel, MarianModel, MegatronBertForCausalLM, MegatronBertForMaskedLM, MegatronBertForMultipleChoice, MegatronBertForNextSentencePrediction, MegatronBertForPreTraining, MegatronBertForQuestionAnswering, MegatronBertForSequenceClassification, MegatronBertForTokenClassification, MegatronBertModel, MistralForCausalLM, MistralForSequenceClassification, MistralForTokenClassification, MistralModel, MixtralForCausalLM, MixtralForSequenceClassification, MixtralForTokenClassification, MixtralModel, MobileBertForMaskedLM, MobileBertForMultipleChoice, MobileBertForNextSentencePrediction, MobileBertForPreTraining, MobileBertForQuestionAnswering, MobileBertForSequenceClassification, MobileBertForTokenClassification, MobileBertModel, NezhaForMaskedLM, NezhaForMultipleChoice, NezhaForNextSentencePrediction, NezhaForPreTraining, NezhaForQuestionAnswering, NezhaForSequenceClassification, NezhaForTokenClassification, NezhaModel, OPTForCausalLM, OPTForQuestionAnswering, OPTForSequenceClassification, OPTModel, PLBartForCausalLM, PLBartForConditionalGeneration, PLBartForSequenceClassification, PLBartModel, PeftModelForCausalLM, PeftModelForSeq2SeqLM, PegasusForCausalLM, PegasusForConditionalGeneration, PegasusModel, Qwen2ForCausalLM, Qwen2ForSequenceClassification, Qwen2ForTokenClassification, Qwen2Model, Qwen2MoeForCausalLM, Qwen2MoeForSequenceClassification, Qwen2MoeForTokenClassification, Qwen2MoeModel, ResNetBackbone, ResNetForImageClassification, ResNetModel, RobertaForCausalLM, RobertaForMaskedLM, RobertaForMultipleChoice, RobertaForQuestionAnswering, RobertaForSequenceClassification, RobertaForTokenClassification, RobertaModel, SegformerForImageClassification, SegformerForSemanticSegmentation, SegformerModel, Speech2Text2Decoder, Speech2Text2ForCausalLM, Speech2TextForConditionalGeneration, Speech2TextModel, SwinBackbone, SwinForImageClassification, SwinForMaskedImageModeling, SwinModel, T5ForConditionalGeneration, T5ForQuestionAnswering, T5ForSequenceClassification, T5ForTokenClassification, T5Model, TrOCRDecoder, TrOCRForCausalLM, ViTForImageClassification, ViTForMaskedImageModeling, ViTModel, Wav2Vec2ForCTC, Wav2Vec2ForMaskedLM, Wav2Vec2ForPreTraining, Wav2Vec2ForSequenceClassification, Wav2Vec2Model, XGLMForCausalLM, XGLMModel)', 'google/mobilenet_v2_1.0_224 batch=64 (NotImplementedError: Model MobileNetV2ForImageClassification is not supported yet, supported models: AlbertForMaskedLM, AlbertForMultipleChoice, AlbertForPreTraining, AlbertForQuestionAnswering, AlbertForSequenceClassification, AlbertForTokenClassification, AlbertModel, AltCLIPModel, AltCLIPTextModel, AltCLIPVisionModel, BartForCausalLM, BartForConditionalGeneration, BartForQuestionAnswering, BartForSequenceClassification, BartModel, BertForMaskedLM, BertForMultipleChoice, BertForNextSentencePrediction, BertForPreTraining, BertForQuestionAnswering, BertForSequenceClassification, BertForTokenClassification, BertLMHeadModel, BertModel, BlenderbotForCausalLM, BlenderbotForConditionalGeneration, BlenderbotModel, BlenderbotSmallForCausalLM, BlenderbotSmallForConditionalGeneration, BlenderbotSmallModel, BloomForCausalLM, BloomForQuestionAnswering, BloomForSequenceClassification, BloomForTokenClassification, BloomModel, CLIPForImageClassification, CLIPModel, CLIPTextModel, CLIPTextModelWithProjection, CLIPVisionModel, CLIPVisionModelWithProjection, CohereForCausalLM, CohereModel, ConvNextBackbone, ConvNextForImageClassification, ConvNextModel, DebertaForMaskedLM, DebertaForQuestionAnswering, DebertaForSequenceClassification, DebertaForTokenClassification, DebertaModel, DebertaV2ForMaskedLM, DebertaV2ForMultipleChoice, DebertaV2ForQuestionAnswering, DebertaV2ForSequenceClassification, DebertaV2ForTokenClassification, DebertaV2Model, Dinov2Backbone, Dinov2ForImageClassification, Dinov2Model, DistilBertForMaskedLM, DistilBertForMultipleChoice, DistilBertForQuestionAnswering, DistilBertForSequenceClassification, DistilBertForTokenClassification, DistilBertModel, DonutSwinModel, ElectraForCausalLM, ElectraForMaskedLM, ElectraForMultipleChoice, ElectraForPreTraining, ElectraForQuestionAnswering, ElectraForSequenceClassification, ElectraForTokenClassification, ElectraModel, GPT2DoubleHeadsModel, GPT2ForQuestionAnswering, GPT2ForSequenceClassification, GPT2ForTokenClassification, GPT2LMHeadModel, GPT2Model, GPTJForCausalLM, GPTJForQuestionAnswering, GPTJForSequenceClassification, GPTJModel, GPTNeoForCausalLM, GPTNeoForQuestionAnswering, GPTNeoForSequenceClassification, GPTNeoForTokenClassification, GPTNeoModel, GitVisionModel, HieraBackbone, HieraForImageClassification, HieraForPreTraining, HieraModel, HubertForCTC, HubertForSequenceClassification, HubertModel, LayoutLMForMaskedLM, LayoutLMForQuestionAnswering, LayoutLMForSequenceClassification, LayoutLMForTokenClassification, LayoutLMModel, LlamaForCausalLM, LlamaForQuestionAnswering, LlamaForSequenceClassification, LlamaForTokenClassification, LlamaModel, LxmertForPreTraining, LxmertForQuestionAnswering, LxmertModel, M2M100ForConditionalGeneration, M2M100Model, MBartForCausalLM, MBartForConditionalGeneration, MBartForQuestionAnswering, MBartForSequenceClassification, MBartModel, MT5ForConditionalGeneration, MT5ForQuestionAnswering, MT5ForSequenceClassification, MT5ForTokenClassification, MT5Model, MarianForCausalLM, MarianMTModel, MarianModel, MegatronBertForCausalLM, MegatronBertForMaskedLM, MegatronBertForMultipleChoice, MegatronBertForNextSentencePrediction, MegatronBertForPreTraining, MegatronBertForQuestionAnswering, MegatronBertForSequenceClassification, MegatronBertForTokenClassification, MegatronBertModel, MistralForCausalLM, MistralForSequenceClassification, MistralForTokenClassification, MistralModel, MixtralForCausalLM, MixtralForSequenceClassification, MixtralForTokenClassification, MixtralModel, MobileBertForMaskedLM, MobileBertForMultipleChoice, MobileBertForNextSentencePrediction, MobileBertForPreTraining, MobileBertForQuestionAnswering, MobileBertForSequenceClassification, MobileBertForTokenClassification, MobileBertModel, NezhaForMaskedLM, NezhaForMultipleChoice, NezhaForNextSentencePrediction, NezhaForPreTraining, NezhaForQuestionAnswering, NezhaForSequenceClassification, NezhaForTokenClassification, NezhaModel, OPTForCausalLM, OPTForQuestionAnswering, OPTForSequenceClassification, OPTModel, PLBartForCausalLM, PLBartForConditionalGeneration, PLBartForSequenceClassification, PLBartModel, PeftModelForCausalLM, PeftModelForSeq2SeqLM, PegasusForCausalLM, PegasusForConditionalGeneration, PegasusModel, Qwen2ForCausalLM, Qwen2ForSequenceClassification, Qwen2ForTokenClassification, Qwen2Model, Qwen2MoeForCausalLM, Qwen2MoeForSequenceClassification, Qwen2MoeForTokenClassification, Qwen2MoeModel, ResNetBackbone, ResNetForImageClassification, ResNetModel, RobertaForCausalLM, RobertaForMaskedLM, RobertaForMultipleChoice, RobertaForQuestionAnswering, RobertaForSequenceClassification, RobertaForTokenClassification, RobertaModel, SegformerForImageClassification, SegformerForSemanticSegmentation, SegformerModel, Speech2Text2Decoder, Speech2Text2ForCausalLM, Speech2TextForConditionalGeneration, Speech2TextModel, SwinBackbone, SwinForImageClassification, SwinForMaskedImageModeling, SwinModel, T5ForConditionalGeneration, T5ForQuestionAnswering, T5ForSequenceClassification, T5ForTokenClassification, T5Model, TrOCRDecoder, TrOCRForCausalLM, ViTForImageClassification, ViTForMaskedImageModeling, ViTModel, Wav2Vec2ForCTC, Wav2Vec2ForMaskedLM, Wav2Vec2ForPreTraining, Wav2Vec2ForSequenceClassification, Wav2Vec2Model, XGLMForCausalLM, XGLMModel)', 'google/mobilenet_v2_1.0_224 batch=128 (NotImplementedError: Model MobileNetV2ForImageClassification is not supported yet, supported models: AlbertForMaskedLM, AlbertForMultipleChoice, AlbertForPreTraining, AlbertForQuestionAnswering, AlbertForSequenceClassification, AlbertForTokenClassification, AlbertModel, AltCLIPModel, AltCLIPTextModel, AltCLIPVisionModel, BartForCausalLM, BartForConditionalGeneration, BartForQuestionAnswering, BartForSequenceClassification, BartModel, BertForMaskedLM, BertForMultipleChoice, BertForNextSentencePrediction, BertForPreTraining, BertForQuestionAnswering, BertForSequenceClassification, BertForTokenClassification, BertLMHeadModel, BertModel, BlenderbotForCausalLM, BlenderbotForConditionalGeneration, BlenderbotModel, BlenderbotSmallForCausalLM, BlenderbotSmallForConditionalGeneration, BlenderbotSmallModel, BloomForCausalLM, BloomForQuestionAnswering, BloomForSequenceClassification, BloomForTokenClassification, BloomModel, CLIPForImageClassification, CLIPModel, CLIPTextModel, CLIPTextModelWithProjection, CLIPVisionModel, CLIPVisionModelWithProjection, CohereForCausalLM, CohereModel, ConvNextBackbone, ConvNextForImageClassification, ConvNextModel, DebertaForMaskedLM, DebertaForQuestionAnswering, DebertaForSequenceClassification, DebertaForTokenClassification, DebertaModel, DebertaV2ForMaskedLM, DebertaV2ForMultipleChoice, DebertaV2ForQuestionAnswering, DebertaV2ForSequenceClassification, DebertaV2ForTokenClassification, DebertaV2Model, Dinov2Backbone, Dinov2ForImageClassification, Dinov2Model, DistilBertForMaskedLM, DistilBertForMultipleChoice, DistilBertForQuestionAnswering, DistilBertForSequenceClassification, DistilBertForTokenClassification, DistilBertModel, DonutSwinModel, ElectraForCausalLM, ElectraForMaskedLM, ElectraForMultipleChoice, ElectraForPreTraining, ElectraForQuestionAnswering, ElectraForSequenceClassification, ElectraForTokenClassification, ElectraModel, GPT2DoubleHeadsModel, GPT2ForQuestionAnswering, GPT2ForSequenceClassification, GPT2ForTokenClassification, GPT2LMHeadModel, GPT2Model, GPTJForCausalLM, GPTJForQuestionAnswering, GPTJForSequenceClassification, GPTJModel, GPTNeoForCausalLM, GPTNeoForQuestionAnswering, GPTNeoForSequenceClassification, GPTNeoForTokenClassification, GPTNeoModel, GitVisionModel, HieraBackbone, HieraForImageClassification, HieraForPreTraining, HieraModel, HubertForCTC, HubertForSequenceClassification, HubertModel, LayoutLMForMaskedLM, LayoutLMForQuestionAnswering, LayoutLMForSequenceClassification, LayoutLMForTokenClassification, LayoutLMModel, LlamaForCausalLM, LlamaForQuestionAnswering, LlamaForSequenceClassification, LlamaForTokenClassification, LlamaModel, LxmertForPreTraining, LxmertForQuestionAnswering, LxmertModel, M2M100ForConditionalGeneration, M2M100Model, MBartForCausalLM, MBartForConditionalGeneration, MBartForQuestionAnswering, MBartForSequenceClassification, MBartModel, MT5ForConditionalGeneration, MT5ForQuestionAnswering, MT5ForSequenceClassification, MT5ForTokenClassification, MT5Model, MarianForCausalLM, MarianMTModel, MarianModel, MegatronBertForCausalLM, MegatronBertForMaskedLM, MegatronBertForMultipleChoice, MegatronBertForNextSentencePrediction, MegatronBertForPreTraining, MegatronBertForQuestionAnswering, MegatronBertForSequenceClassification, MegatronBertForTokenClassification, MegatronBertModel, MistralForCausalLM, MistralForSequenceClassification, MistralForTokenClassification, MistralModel, MixtralForCausalLM, MixtralForSequenceClassification, MixtralForTokenClassification, MixtralModel, MobileBertForMaskedLM, MobileBertForMultipleChoice, MobileBertForNextSentencePrediction, MobileBertForPreTraining, MobileBertForQuestionAnswering, MobileBertForSequenceClassification, MobileBertForTokenClassification, MobileBertModel, NezhaForMaskedLM, NezhaForMultipleChoice, NezhaForNextSentencePrediction, NezhaForPreTraining, NezhaForQuestionAnswering, NezhaForSequenceClassification, NezhaForTokenClassification, NezhaModel, OPTForCausalLM, OPTForQuestionAnswering, OPTForSequenceClassification, OPTModel, PLBartForCausalLM, PLBartForConditionalGeneration, PLBartForSequenceClassification, PLBartModel, PeftModelForCausalLM, PeftModelForSeq2SeqLM, PegasusForCausalLM, PegasusForConditionalGeneration, PegasusModel, Qwen2ForCausalLM, Qwen2ForSequenceClassification, Qwen2ForTokenClassification, Qwen2Model, Qwen2MoeForCausalLM, Qwen2MoeForSequenceClassification, Qwen2MoeForTokenClassification, Qwen2MoeModel, ResNetBackbone, ResNetForImageClassification, ResNetModel, RobertaForCausalLM, RobertaForMaskedLM, RobertaForMultipleChoice, RobertaForQuestionAnswering, RobertaForSequenceClassification, RobertaForTokenClassification, RobertaModel, SegformerForImageClassification, SegformerForSemanticSegmentation, SegformerModel, Speech2Text2Decoder, Speech2Text2ForCausalLM, Speech2TextForConditionalGeneration, Speech2TextModel, SwinBackbone, SwinForImageClassification, SwinForMaskedImageModeling, SwinModel, T5ForConditionalGeneration, T5ForQuestionAnswering, T5ForSequenceClassification, T5ForTokenClassification, T5Model, TrOCRDecoder, TrOCRForCausalLM, ViTForImageClassification, ViTForMaskedImageModeling, ViTModel, Wav2Vec2ForCTC, Wav2Vec2ForMaskedLM, Wav2Vec2ForPreTraining, Wav2Vec2ForSequenceClassification, Wav2Vec2Model, XGLMForCausalLM, XGLMModel)', 'google/mobilenet_v2_1.0_224 batch=1 (NotImplementedError: Model MobileNetV2ForImageClassification is not supported yet, supported models: AlbertForMaskedLM, AlbertForMultipleChoice, AlbertForPreTraining, AlbertForQuestionAnswering, AlbertForSequenceClassification, AlbertForTokenClassification, AlbertModel, AltCLIPModel, AltCLIPTextModel, AltCLIPVisionModel, BartForCausalLM, BartForConditionalGeneration, BartForQuestionAnswering, BartForSequenceClassification, BartModel, BertForMaskedLM, BertForMultipleChoice, BertForNextSentencePrediction, BertForPreTraining, BertForQuestionAnswering, BertForSequenceClassification, BertForTokenClassification, BertLMHeadModel, BertModel, BlenderbotForCausalLM, BlenderbotForConditionalGeneration, BlenderbotModel, BlenderbotSmallForCausalLM, BlenderbotSmallForConditionalGeneration, BlenderbotSmallModel, BloomForCausalLM, BloomForQuestionAnswering, BloomForSequenceClassification, BloomForTokenClassification, BloomModel, CLIPForImageClassification, CLIPModel, CLIPTextModel, CLIPTextModelWithProjection, CLIPVisionModel, CLIPVisionModelWithProjection, CohereForCausalLM, CohereModel, ConvNextBackbone, ConvNextForImageClassification, ConvNextModel, DebertaForMaskedLM, DebertaForQuestionAnswering, DebertaForSequenceClassification, DebertaForTokenClassification, DebertaModel, DebertaV2ForMaskedLM, DebertaV2ForMultipleChoice, DebertaV2ForQuestionAnswering, DebertaV2ForSequenceClassification, DebertaV2ForTokenClassification, DebertaV2Model, Dinov2Backbone, Dinov2ForImageClassification, Dinov2Model, DistilBertForMaskedLM, DistilBertForMultipleChoice, DistilBertForQuestionAnswering, DistilBertForSequenceClassification, DistilBertForTokenClassification, DistilBertModel, DonutSwinModel, ElectraForCausalLM, ElectraForMaskedLM, ElectraForMultipleChoice, ElectraForPreTraining, ElectraForQuestionAnswering, ElectraForSequenceClassification, ElectraForTokenClassification, ElectraModel, GPT2DoubleHeadsModel, GPT2ForQuestionAnswering, GPT2ForSequenceClassification, GPT2ForTokenClassification, GPT2LMHeadModel, GPT2Model, GPTJForCausalLM, GPTJForQuestionAnswering, GPTJForSequenceClassification, GPTJModel, GPTNeoForCausalLM, GPTNeoForQuestionAnswering, GPTNeoForSequenceClassification, GPTNeoForTokenClassification, GPTNeoModel, GitVisionModel, HieraBackbone, HieraForImageClassification, HieraForPreTraining, HieraModel, HubertForCTC, HubertForSequenceClassification, HubertModel, LayoutLMForMaskedLM, LayoutLMForQuestionAnswering, LayoutLMForSequenceClassification, LayoutLMForTokenClassification, LayoutLMModel, LlamaForCausalLM, LlamaForQuestionAnswering, LlamaForSequenceClassification, LlamaForTokenClassification, LlamaModel, LxmertForPreTraining, LxmertForQuestionAnswering, LxmertModel, M2M100ForConditionalGeneration, M2M100Model, MBartForCausalLM, MBartForConditionalGeneration, MBartForQuestionAnswering, MBartForSequenceClassification, MBartModel, MT5ForConditionalGeneration, MT5ForQuestionAnswering, MT5ForSequenceClassification, MT5ForTokenClassification, MT5Model, MarianForCausalLM, MarianMTModel, MarianModel, MegatronBertForCausalLM, MegatronBertForMaskedLM, MegatronBertForMultipleChoice, MegatronBertForNextSentencePrediction, MegatronBertForPreTraining, MegatronBertForQuestionAnswering, MegatronBertForSequenceClassification, MegatronBertForTokenClassification, MegatronBertModel, MistralForCausalLM, MistralForSequenceClassification, MistralForTokenClassification, MistralModel, MixtralForCausalLM, MixtralForSequenceClassification, MixtralForTokenClassification, MixtralModel, MobileBertForMaskedLM, MobileBertForMultipleChoice, MobileBertForNextSentencePrediction, MobileBertForPreTraining, MobileBertForQuestionAnswering, MobileBertForSequenceClassification, MobileBertForTokenClassification, MobileBertModel, NezhaForMaskedLM, NezhaForMultipleChoice, NezhaForNextSentencePrediction, NezhaForPreTraining, NezhaForQuestionAnswering, NezhaForSequenceClassification, NezhaForTokenClassification, NezhaModel, OPTForCausalLM, OPTForQuestionAnswering, OPTForSequenceClassification, OPTModel, PLBartForCausalLM, PLBartForConditionalGeneration, PLBartForSequenceClassification, PLBartModel, PeftModelForCausalLM, PeftModelForSeq2SeqLM, PegasusForCausalLM, PegasusForConditionalGeneration, PegasusModel, Qwen2ForCausalLM, Qwen2ForSequenceClassification, Qwen2ForTokenClassification, Qwen2Model, Qwen2MoeForCausalLM, Qwen2MoeForSequenceClassification, Qwen2MoeForTokenClassification, Qwen2MoeModel, ResNetBackbone, ResNetForImageClassification, ResNetModel, RobertaForCausalLM, RobertaForMaskedLM, RobertaForMultipleChoice, RobertaForQuestionAnswering, RobertaForSequenceClassification, RobertaForTokenClassification, RobertaModel, SegformerForImageClassification, SegformerForSemanticSegmentation, SegformerModel, Speech2Text2Decoder, Speech2Text2ForCausalLM, Speech2TextForConditionalGeneration, Speech2TextModel, SwinBackbone, SwinForImageClassification, SwinForMaskedImageModeling, SwinModel, T5ForConditionalGeneration, T5ForQuestionAnswering, T5ForSequenceClassification, T5ForTokenClassification, T5Model, TrOCRDecoder, TrOCRForCausalLM, ViTForImageClassification, ViTForMaskedImageModeling, ViTModel, Wav2Vec2ForCTC, Wav2Vec2ForMaskedLM, Wav2Vec2ForPreTraining, Wav2Vec2ForSequenceClassification, Wav2Vec2Model, XGLMForCausalLM, XGLMModel)', 'google/mobilenet_v2_1.0_224 batch=8 (NotImplementedError: Model MobileNetV2ForImageClassification is not supported yet, supported models: AlbertForMaskedLM, AlbertForMultipleChoice, AlbertForPreTraining, AlbertForQuestionAnswering, AlbertForSequenceClassification, AlbertForTokenClassification, AlbertModel, AltCLIPModel, AltCLIPTextModel, AltCLIPVisionModel, BartForCausalLM, BartForConditionalGeneration, BartForQuestionAnswering, BartForSequenceClassification, BartModel, BertForMaskedLM, BertForMultipleChoice, BertForNextSentencePrediction, BertForPreTraining, BertForQuestionAnswering, BertForSequenceClassification, BertForTokenClassification, BertLMHeadModel, BertModel, BlenderbotForCausalLM, BlenderbotForConditionalGeneration, BlenderbotModel, BlenderbotSmallForCausalLM, BlenderbotSmallForConditionalGeneration, BlenderbotSmallModel, BloomForCausalLM, BloomForQuestionAnswering, BloomForSequenceClassification, BloomForTokenClassification, BloomModel, CLIPForImageClassification, CLIPModel, CLIPTextModel, CLIPTextModelWithProjection, CLIPVisionModel, CLIPVisionModelWithProjection, CohereForCausalLM, CohereModel, ConvNextBackbone, ConvNextForImageClassification, ConvNextModel, DebertaForMaskedLM, DebertaForQuestionAnswering, DebertaForSequenceClassification, DebertaForTokenClassification, DebertaModel, DebertaV2ForMaskedLM, DebertaV2ForMultipleChoice, DebertaV2ForQuestionAnswering, DebertaV2ForSequenceClassification, DebertaV2ForTokenClassification, DebertaV2Model, Dinov2Backbone, Dinov2ForImageClassification, Dinov2Model, DistilBertForMaskedLM, DistilBertForMultipleChoice, DistilBertForQuestionAnswering, DistilBertForSequenceClassification, DistilBertForTokenClassification, DistilBertModel, DonutSwinModel, ElectraForCausalLM, ElectraForMaskedLM, ElectraForMultipleChoice, ElectraForPreTraining, ElectraForQuestionAnswering, ElectraForSequenceClassification, ElectraForTokenClassification, ElectraModel, GPT2DoubleHeadsModel, GPT2ForQuestionAnswering, GPT2ForSequenceClassification, GPT2ForTokenClassification, GPT2LMHeadModel, GPT2Model, GPTJForCausalLM, GPTJForQuestionAnswering, GPTJForSequenceClassification, GPTJModel, GPTNeoForCausalLM, GPTNeoForQuestionAnswering, GPTNeoForSequenceClassification, GPTNeoForTokenClassification, GPTNeoModel, GitVisionModel, HieraBackbone, HieraForImageClassification, HieraForPreTraining, HieraModel, HubertForCTC, HubertForSequenceClassification, HubertModel, LayoutLMForMaskedLM, LayoutLMForQuestionAnswering, LayoutLMForSequenceClassification, LayoutLMForTokenClassification, LayoutLMModel, LlamaForCausalLM, LlamaForQuestionAnswering, LlamaForSequenceClassification, LlamaForTokenClassification, LlamaModel, LxmertForPreTraining, LxmertForQuestionAnswering, LxmertModel, M2M100ForConditionalGeneration, M2M100Model, MBartForCausalLM, MBartForConditionalGeneration, MBartForQuestionAnswering, MBartForSequenceClassification, MBartModel, MT5ForConditionalGeneration, MT5ForQuestionAnswering, MT5ForSequenceClassification, MT5ForTokenClassification, MT5Model, MarianForCausalLM, MarianMTModel, MarianModel, MegatronBertForCausalLM, MegatronBertForMaskedLM, MegatronBertForMultipleChoice, MegatronBertForNextSentencePrediction, MegatronBertForPreTraining, MegatronBertForQuestionAnswering, MegatronBertForSequenceClassification, MegatronBertForTokenClassification, MegatronBertModel, MistralForCausalLM, MistralForSequenceClassification, MistralForTokenClassification, MistralModel, MixtralForCausalLM, MixtralForSequenceClassification, MixtralForTokenClassification, MixtralModel, MobileBertForMaskedLM, MobileBertForMultipleChoice, MobileBertForNextSentencePrediction, MobileBertForPreTraining, MobileBertForQuestionAnswering, MobileBertForSequenceClassification, MobileBertForTokenClassification, MobileBertModel, NezhaForMaskedLM, NezhaForMultipleChoice, NezhaForNextSentencePrediction, NezhaForPreTraining, NezhaForQuestionAnswering, NezhaForSequenceClassification, NezhaForTokenClassification, NezhaModel, OPTForCausalLM, OPTForQuestionAnswering, OPTForSequenceClassification, OPTModel, PLBartForCausalLM, PLBartForConditionalGeneration, PLBartForSequenceClassification, PLBartModel, PeftModelForCausalLM, PeftModelForSeq2SeqLM, PegasusForCausalLM, PegasusForConditionalGeneration, PegasusModel, Qwen2ForCausalLM, Qwen2ForSequenceClassification, Qwen2ForTokenClassification, Qwen2Model, Qwen2MoeForCausalLM, Qwen2MoeForSequenceClassification, Qwen2MoeForTokenClassification, Qwen2MoeModel, ResNetBackbone, ResNetForImageClassification, ResNetModel, RobertaForCausalLM, RobertaForMaskedLM, RobertaForMultipleChoice, RobertaForQuestionAnswering, RobertaForSequenceClassification, RobertaForTokenClassification, RobertaModel, SegformerForImageClassification, SegformerForSemanticSegmentation, SegformerModel, Speech2Text2Decoder, Speech2Text2ForCausalLM, Speech2TextForConditionalGeneration, Speech2TextModel, SwinBackbone, SwinForImageClassification, SwinForMaskedImageModeling, SwinModel, T5ForConditionalGeneration, T5ForQuestionAnswering, T5ForSequenceClassification, T5ForTokenClassification, T5Model, TrOCRDecoder, TrOCRForCausalLM, ViTForImageClassification, ViTForMaskedImageModeling, ViTModel, Wav2Vec2ForCTC, Wav2Vec2ForMaskedLM, Wav2Vec2ForPreTraining, Wav2Vec2ForSequenceClassification, Wav2Vec2Model, XGLMForCausalLM, XGLMModel)', 'google/mobilenet_v2_1.0_224 batch=16 (NotImplementedError: Model MobileNetV2ForImageClassification is not supported yet, supported models: AlbertForMaskedLM, AlbertForMultipleChoice, AlbertForPreTraining, AlbertForQuestionAnswering, AlbertForSequenceClassification, AlbertForTokenClassification, AlbertModel, AltCLIPModel, AltCLIPTextModel, AltCLIPVisionModel, BartForCausalLM, BartForConditionalGeneration, BartForQuestionAnswering, BartForSequenceClassification, BartModel, BertForMaskedLM, BertForMultipleChoice, BertForNextSentencePrediction, BertForPreTraining, BertForQuestionAnswering, BertForSequenceClassification, BertForTokenClassification, BertLMHeadModel, BertModel, BlenderbotForCausalLM, BlenderbotForConditionalGeneration, BlenderbotModel, BlenderbotSmallForCausalLM, BlenderbotSmallForConditionalGeneration, BlenderbotSmallModel, BloomForCausalLM, BloomForQuestionAnswering, BloomForSequenceClassification, BloomForTokenClassification, BloomModel, CLIPForImageClassification, CLIPModel, CLIPTextModel, CLIPTextModelWithProjection, CLIPVisionModel, CLIPVisionModelWithProjection, CohereForCausalLM, CohereModel, ConvNextBackbone, ConvNextForImageClassification, ConvNextModel, DebertaForMaskedLM, DebertaForQuestionAnswering, DebertaForSequenceClassification, DebertaForTokenClassification, DebertaModel, DebertaV2ForMaskedLM, DebertaV2ForMultipleChoice, DebertaV2ForQuestionAnswering, DebertaV2ForSequenceClassification, DebertaV2ForTokenClassification, DebertaV2Model, Dinov2Backbone, Dinov2ForImageClassification, Dinov2Model, DistilBertForMaskedLM, DistilBertForMultipleChoice, DistilBertForQuestionAnswering, DistilBertForSequenceClassification, DistilBertForTokenClassification, DistilBertModel, DonutSwinModel, ElectraForCausalLM, ElectraForMaskedLM, ElectraForMultipleChoice, ElectraForPreTraining, ElectraForQuestionAnswering, ElectraForSequenceClassification, ElectraForTokenClassification, ElectraModel, GPT2DoubleHeadsModel, GPT2ForQuestionAnswering, GPT2ForSequenceClassification, GPT2ForTokenClassification, GPT2LMHeadModel, GPT2Model, GPTJForCausalLM, GPTJForQuestionAnswering, GPTJForSequenceClassification, GPTJModel, GPTNeoForCausalLM, GPTNeoForQuestionAnswering, GPTNeoForSequenceClassification, GPTNeoForTokenClassification, GPTNeoModel, GitVisionModel, HieraBackbone, HieraForImageClassification, HieraForPreTraining, HieraModel, HubertForCTC, HubertForSequenceClassification, HubertModel, LayoutLMForMaskedLM, LayoutLMForQuestionAnswering, LayoutLMForSequenceClassification, LayoutLMForTokenClassification, LayoutLMModel, LlamaForCausalLM, LlamaForQuestionAnswering, LlamaForSequenceClassification, LlamaForTokenClassification, LlamaModel, LxmertForPreTraining, LxmertForQuestionAnswering, LxmertModel, M2M100ForConditionalGeneration, M2M100Model, MBartForCausalLM, MBartForConditionalGeneration, MBartForQuestionAnswering, MBartForSequenceClassification, MBartModel, MT5ForConditionalGeneration, MT5ForQuestionAnswering, MT5ForSequenceClassification, MT5ForTokenClassification, MT5Model, MarianForCausalLM, MarianMTModel, MarianModel, MegatronBertForCausalLM, MegatronBertForMaskedLM, MegatronBertForMultipleChoice, MegatronBertForNextSentencePrediction, MegatronBertForPreTraining, MegatronBertForQuestionAnswering, MegatronBertForSequenceClassification, MegatronBertForTokenClassification, MegatronBertModel, MistralForCausalLM, MistralForSequenceClassification, MistralForTokenClassification, MistralModel, MixtralForCausalLM, MixtralForSequenceClassification, MixtralForTokenClassification, MixtralModel, MobileBertForMaskedLM, MobileBertForMultipleChoice, MobileBertForNextSentencePrediction, MobileBertForPreTraining, MobileBertForQuestionAnswering, MobileBertForSequenceClassification, MobileBertForTokenClassification, MobileBertModel, NezhaForMaskedLM, NezhaForMultipleChoice, NezhaForNextSentencePrediction, NezhaForPreTraining, NezhaForQuestionAnswering, NezhaForSequenceClassification, NezhaForTokenClassification, NezhaModel, OPTForCausalLM, OPTForQuestionAnswering, OPTForSequenceClassification, OPTModel, PLBartForCausalLM, PLBartForConditionalGeneration, PLBartForSequenceClassification, PLBartModel, PeftModelForCausalLM, PeftModelForSeq2SeqLM, PegasusForCausalLM, PegasusForConditionalGeneration, PegasusModel, Qwen2ForCausalLM, Qwen2ForSequenceClassification, Qwen2ForTokenClassification, Qwen2Model, Qwen2MoeForCausalLM, Qwen2MoeForSequenceClassification, Qwen2MoeForTokenClassification, Qwen2MoeModel, ResNetBackbone, ResNetForImageClassification, ResNetModel, RobertaForCausalLM, RobertaForMaskedLM, RobertaForMultipleChoice, RobertaForQuestionAnswering, RobertaForSequenceClassification, RobertaForTokenClassification, RobertaModel, SegformerForImageClassification, SegformerForSemanticSegmentation, SegformerModel, Speech2Text2Decoder, Speech2Text2ForCausalLM, Speech2TextForConditionalGeneration, Speech2TextModel, SwinBackbone, SwinForImageClassification, SwinForMaskedImageModeling, SwinModel, T5ForConditionalGeneration, T5ForQuestionAnswering, T5ForSequenceClassification, T5ForTokenClassification, T5Model, TrOCRDecoder, TrOCRForCausalLM, ViTForImageClassification, ViTForMaskedImageModeling, ViTModel, Wav2Vec2ForCTC, Wav2Vec2ForMaskedLM, Wav2Vec2ForPreTraining, Wav2Vec2ForSequenceClassification, Wav2Vec2Model, XGLMForCausalLM, XGLMModel)', 'google/mobilenet_v2_1.0_224 batch=32 (NotImplementedError: Model MobileNetV2ForImageClassification is not supported yet, supported models: AlbertForMaskedLM, AlbertForMultipleChoice, AlbertForPreTraining, AlbertForQuestionAnswering, AlbertForSequenceClassification, AlbertForTokenClassification, AlbertModel, AltCLIPModel, AltCLIPTextModel, AltCLIPVisionModel, BartForCausalLM, BartForConditionalGeneration, BartForQuestionAnswering, BartForSequenceClassification, BartModel, BertForMaskedLM, BertForMultipleChoice, BertForNextSentencePrediction, BertForPreTraining, BertForQuestionAnswering, BertForSequenceClassification, BertForTokenClassification, BertLMHeadModel, BertModel, BlenderbotForCausalLM, BlenderbotForConditionalGeneration, BlenderbotModel, BlenderbotSmallForCausalLM, BlenderbotSmallForConditionalGeneration, BlenderbotSmallModel, BloomForCausalLM, BloomForQuestionAnswering, BloomForSequenceClassification, BloomForTokenClassification, BloomModel, CLIPForImageClassification, CLIPModel, CLIPTextModel, CLIPTextModelWithProjection, CLIPVisionModel, CLIPVisionModelWithProjection, CohereForCausalLM, CohereModel, ConvNextBackbone, ConvNextForImageClassification, ConvNextModel, DebertaForMaskedLM, DebertaForQuestionAnswering, DebertaForSequenceClassification, DebertaForTokenClassification, DebertaModel, DebertaV2ForMaskedLM, DebertaV2ForMultipleChoice, DebertaV2ForQuestionAnswering, DebertaV2ForSequenceClassification, DebertaV2ForTokenClassification, DebertaV2Model, Dinov2Backbone, Dinov2ForImageClassification, Dinov2Model, DistilBertForMaskedLM, DistilBertForMultipleChoice, DistilBertForQuestionAnswering, DistilBertForSequenceClassification, DistilBertForTokenClassification, DistilBertModel, DonutSwinModel, ElectraForCausalLM, ElectraForMaskedLM, ElectraForMultipleChoice, ElectraForPreTraining, ElectraForQuestionAnswering, ElectraForSequenceClassification, ElectraForTokenClassification, ElectraModel, GPT2DoubleHeadsModel, GPT2ForQuestionAnswering, GPT2ForSequenceClassification, GPT2ForTokenClassification, GPT2LMHeadModel, GPT2Model, GPTJForCausalLM, GPTJForQuestionAnswering, GPTJForSequenceClassification, GPTJModel, GPTNeoForCausalLM, GPTNeoForQuestionAnswering, GPTNeoForSequenceClassification, GPTNeoForTokenClassification, GPTNeoModel, GitVisionModel, HieraBackbone, HieraForImageClassification, HieraForPreTraining, HieraModel, HubertForCTC, HubertForSequenceClassification, HubertModel, LayoutLMForMaskedLM, LayoutLMForQuestionAnswering, LayoutLMForSequenceClassification, LayoutLMForTokenClassification, LayoutLMModel, LlamaForCausalLM, LlamaForQuestionAnswering, LlamaForSequenceClassification, LlamaForTokenClassification, LlamaModel, LxmertForPreTraining, LxmertForQuestionAnswering, LxmertModel, M2M100ForConditionalGeneration, M2M100Model, MBartForCausalLM, MBartForConditionalGeneration, MBartForQuestionAnswering, MBartForSequenceClassification, MBartModel, MT5ForConditionalGeneration, MT5ForQuestionAnswering, MT5ForSequenceClassification, MT5ForTokenClassification, MT5Model, MarianForCausalLM, MarianMTModel, MarianModel, MegatronBertForCausalLM, MegatronBertForMaskedLM, MegatronBertForMultipleChoice, MegatronBertForNextSentencePrediction, MegatronBertForPreTraining, MegatronBertForQuestionAnswering, MegatronBertForSequenceClassification, MegatronBertForTokenClassification, MegatronBertModel, MistralForCausalLM, MistralForSequenceClassification, MistralForTokenClassification, MistralModel, MixtralForCausalLM, MixtralForSequenceClassification, MixtralForTokenClassification, MixtralModel, MobileBertForMaskedLM, MobileBertForMultipleChoice, MobileBertForNextSentencePrediction, MobileBertForPreTraining, MobileBertForQuestionAnswering, MobileBertForSequenceClassification, MobileBertForTokenClassification, MobileBertModel, NezhaForMaskedLM, NezhaForMultipleChoice, NezhaForNextSentencePrediction, NezhaForPreTraining, NezhaForQuestionAnswering, NezhaForSequenceClassification, NezhaForTokenClassification, NezhaModel, OPTForCausalLM, OPTForQuestionAnswering, OPTForSequenceClassification, OPTModel, PLBartForCausalLM, PLBartForConditionalGeneration, PLBartForSequenceClassification, PLBartModel, PeftModelForCausalLM, PeftModelForSeq2SeqLM, PegasusForCausalLM, PegasusForConditionalGeneration, PegasusModel, Qwen2ForCausalLM, Qwen2ForSequenceClassification, Qwen2ForTokenClassification, Qwen2Model, Qwen2MoeForCausalLM, Qwen2MoeForSequenceClassification, Qwen2MoeForTokenClassification, Qwen2MoeModel, ResNetBackbone, ResNetForImageClassification, ResNetModel, RobertaForCausalLM, RobertaForMaskedLM, RobertaForMultipleChoice, RobertaForQuestionAnswering, RobertaForSequenceClassification, RobertaForTokenClassification, RobertaModel, SegformerForImageClassification, SegformerForSemanticSegmentation, SegformerModel, Speech2Text2Decoder, Speech2Text2ForCausalLM, Speech2TextForConditionalGeneration, Speech2TextModel, SwinBackbone, SwinForImageClassification, SwinForMaskedImageModeling, SwinModel, T5ForConditionalGeneration, T5ForQuestionAnswering, T5ForSequenceClassification, T5ForTokenClassification, T5Model, TrOCRDecoder, TrOCRForCausalLM, ViTForImageClassification, ViTForMaskedImageModeling, ViTModel, Wav2Vec2ForCTC, Wav2Vec2ForMaskedLM, Wav2Vec2ForPreTraining, Wav2Vec2ForSequenceClassification, Wav2Vec2Model, XGLMForCausalLM, XGLMModel)', 'google/mobilenet_v2_1.0_224 batch=64 (NotImplementedError: Model MobileNetV2ForImageClassification is not supported yet, supported models: AlbertForMaskedLM, AlbertForMultipleChoice, AlbertForPreTraining, AlbertForQuestionAnswering, AlbertForSequenceClassification, AlbertForTokenClassification, AlbertModel, AltCLIPModel, AltCLIPTextModel, AltCLIPVisionModel, BartForCausalLM, BartForConditionalGeneration, BartForQuestionAnswering, BartForSequenceClassification, BartModel, BertForMaskedLM, BertForMultipleChoice, BertForNextSentencePrediction, BertForPreTraining, BertForQuestionAnswering, BertForSequenceClassification, BertForTokenClassification, BertLMHeadModel, BertModel, BlenderbotForCausalLM, BlenderbotForConditionalGeneration, BlenderbotModel, BlenderbotSmallForCausalLM, BlenderbotSmallForConditionalGeneration, BlenderbotSmallModel, BloomForCausalLM, BloomForQuestionAnswering, BloomForSequenceClassification, BloomForTokenClassification, BloomModel, CLIPForImageClassification, CLIPModel, CLIPTextModel, CLIPTextModelWithProjection, CLIPVisionModel, CLIPVisionModelWithProjection, CohereForCausalLM, CohereModel, ConvNextBackbone, ConvNextForImageClassification, ConvNextModel, DebertaForMaskedLM, DebertaForQuestionAnswering, DebertaForSequenceClassification, DebertaForTokenClassification, DebertaModel, DebertaV2ForMaskedLM, DebertaV2ForMultipleChoice, DebertaV2ForQuestionAnswering, DebertaV2ForSequenceClassification, DebertaV2ForTokenClassification, DebertaV2Model, Dinov2Backbone, Dinov2ForImageClassification, Dinov2Model, DistilBertForMaskedLM, DistilBertForMultipleChoice, DistilBertForQuestionAnswering, DistilBertForSequenceClassification, DistilBertForTokenClassification, DistilBertModel, DonutSwinModel, ElectraForCausalLM, ElectraForMaskedLM, ElectraForMultipleChoice, ElectraForPreTraining, ElectraForQuestionAnswering, ElectraForSequenceClassification, ElectraForTokenClassification, ElectraModel, GPT2DoubleHeadsModel, GPT2ForQuestionAnswering, GPT2ForSequenceClassification, GPT2ForTokenClassification, GPT2LMHeadModel, GPT2Model, GPTJForCausalLM, GPTJForQuestionAnswering, GPTJForSequenceClassification, GPTJModel, GPTNeoForCausalLM, GPTNeoForQuestionAnswering, GPTNeoForSequenceClassification, GPTNeoForTokenClassification, GPTNeoModel, GitVisionModel, HieraBackbone, HieraForImageClassification, HieraForPreTraining, HieraModel, HubertForCTC, HubertForSequenceClassification, HubertModel, LayoutLMForMaskedLM, LayoutLMForQuestionAnswering, LayoutLMForSequenceClassification, LayoutLMForTokenClassification, LayoutLMModel, LlamaForCausalLM, LlamaForQuestionAnswering, LlamaForSequenceClassification, LlamaForTokenClassification, LlamaModel, LxmertForPreTraining, LxmertForQuestionAnswering, LxmertModel, M2M100ForConditionalGeneration, M2M100Model, MBartForCausalLM, MBartForConditionalGeneration, MBartForQuestionAnswering, MBartForSequenceClassification, MBartModel, MT5ForConditionalGeneration, MT5ForQuestionAnswering, MT5ForSequenceClassification, MT5ForTokenClassification, MT5Model, MarianForCausalLM, MarianMTModel, MarianModel, MegatronBertForCausalLM, MegatronBertForMaskedLM, MegatronBertForMultipleChoice, MegatronBertForNextSentencePrediction, MegatronBertForPreTraining, MegatronBertForQuestionAnswering, MegatronBertForSequenceClassification, MegatronBertForTokenClassification, MegatronBertModel, MistralForCausalLM, MistralForSequenceClassification, MistralForTokenClassification, MistralModel, MixtralForCausalLM, MixtralForSequenceClassification, MixtralForTokenClassification, MixtralModel, MobileBertForMaskedLM, MobileBertForMultipleChoice, MobileBertForNextSentencePrediction, MobileBertForPreTraining, MobileBertForQuestionAnswering, MobileBertForSequenceClassification, MobileBertForTokenClassification, MobileBertModel, NezhaForMaskedLM, NezhaForMultipleChoice, NezhaForNextSentencePrediction, NezhaForPreTraining, NezhaForQuestionAnswering, NezhaForSequenceClassification, NezhaForTokenClassification, NezhaModel, OPTForCausalLM, OPTForQuestionAnswering, OPTForSequenceClassification, OPTModel, PLBartForCausalLM, PLBartForConditionalGeneration, PLBartForSequenceClassification, PLBartModel, PeftModelForCausalLM, PeftModelForSeq2SeqLM, PegasusForCausalLM, PegasusForConditionalGeneration, PegasusModel, Qwen2ForCausalLM, Qwen2ForSequenceClassification, Qwen2ForTokenClassification, Qwen2Model, Qwen2MoeForCausalLM, Qwen2MoeForSequenceClassification, Qwen2MoeForTokenClassification, Qwen2MoeModel, ResNetBackbone, ResNetForImageClassification, ResNetModel, RobertaForCausalLM, RobertaForMaskedLM, RobertaForMultipleChoice, RobertaForQuestionAnswering, RobertaForSequenceClassification, RobertaForTokenClassification, RobertaModel, SegformerForImageClassification, SegformerForSemanticSegmentation, SegformerModel, Speech2Text2Decoder, Speech2Text2ForCausalLM, Speech2TextForConditionalGeneration, Speech2TextModel, SwinBackbone, SwinForImageClassification, SwinForMaskedImageModeling, SwinModel, T5ForConditionalGeneration, T5ForQuestionAnswering, T5ForSequenceClassification, T5ForTokenClassification, T5Model, TrOCRDecoder, TrOCRForCausalLM, ViTForImageClassification, ViTForMaskedImageModeling, ViTModel, Wav2Vec2ForCTC, Wav2Vec2ForMaskedLM, Wav2Vec2ForPreTraining, Wav2Vec2ForSequenceClassification, Wav2Vec2Model, XGLMForCausalLM, XGLMModel)', 'google/mobilenet_v2_1.0_224 batch=128 (NotImplementedError: Model MobileNetV2ForImageClassification is not supported yet, supported models: AlbertForMaskedLM, AlbertForMultipleChoice, AlbertForPreTraining, AlbertForQuestionAnswering, AlbertForSequenceClassification, AlbertForTokenClassification, AlbertModel, AltCLIPModel, AltCLIPTextModel, AltCLIPVisionModel, BartForCausalLM, BartForConditionalGeneration, BartForQuestionAnswering, BartForSequenceClassification, BartModel, BertForMaskedLM, BertForMultipleChoice, BertForNextSentencePrediction, BertForPreTraining, BertForQuestionAnswering, BertForSequenceClassification, BertForTokenClassification, BertLMHeadModel, BertModel, BlenderbotForCausalLM, BlenderbotForConditionalGeneration, BlenderbotModel, BlenderbotSmallForCausalLM, BlenderbotSmallForConditionalGeneration, BlenderbotSmallModel, BloomForCausalLM, BloomForQuestionAnswering, BloomForSequenceClassification, BloomForTokenClassification, BloomModel, CLIPForImageClassification, CLIPModel, CLIPTextModel, CLIPTextModelWithProjection, CLIPVisionModel, CLIPVisionModelWithProjection, CohereForCausalLM, CohereModel, ConvNextBackbone, ConvNextForImageClassification, ConvNextModel, DebertaForMaskedLM, DebertaForQuestionAnswering, DebertaForSequenceClassification, DebertaForTokenClassification, DebertaModel, DebertaV2ForMaskedLM, DebertaV2ForMultipleChoice, DebertaV2ForQuestionAnswering, DebertaV2ForSequenceClassification, DebertaV2ForTokenClassification, DebertaV2Model, Dinov2Backbone, Dinov2ForImageClassification, Dinov2Model, DistilBertForMaskedLM, DistilBertForMultipleChoice, DistilBertForQuestionAnswering, DistilBertForSequenceClassification, DistilBertForTokenClassification, DistilBertModel, DonutSwinModel, ElectraForCausalLM, ElectraForMaskedLM, ElectraForMultipleChoice, ElectraForPreTraining, ElectraForQuestionAnswering, ElectraForSequenceClassification, ElectraForTokenClassification, ElectraModel, GPT2DoubleHeadsModel, GPT2ForQuestionAnswering, GPT2ForSequenceClassification, GPT2ForTokenClassification, GPT2LMHeadModel, GPT2Model, GPTJForCausalLM, GPTJForQuestionAnswering, GPTJForSequenceClassification, GPTJModel, GPTNeoForCausalLM, GPTNeoForQuestionAnswering, GPTNeoForSequenceClassification, GPTNeoForTokenClassification, GPTNeoModel, GitVisionModel, HieraBackbone, HieraForImageClassification, HieraForPreTraining, HieraModel, HubertForCTC, HubertForSequenceClassification, HubertModel, LayoutLMForMaskedLM, LayoutLMForQuestionAnswering, LayoutLMForSequenceClassification, LayoutLMForTokenClassification, LayoutLMModel, LlamaForCausalLM, LlamaForQuestionAnswering, LlamaForSequenceClassification, LlamaForTokenClassification, LlamaModel, LxmertForPreTraining, LxmertForQuestionAnswering, LxmertModel, M2M100ForConditionalGeneration, M2M100Model, MBartForCausalLM, MBartForConditionalGeneration, MBartForQuestionAnswering, MBartForSequenceClassification, MBartModel, MT5ForConditionalGeneration, MT5ForQuestionAnswering, MT5ForSequenceClassification, MT5ForTokenClassification, MT5Model, MarianForCausalLM, MarianMTModel, MarianModel, MegatronBertForCausalLM, MegatronBertForMaskedLM, MegatronBertForMultipleChoice, MegatronBertForNextSentencePrediction, MegatronBertForPreTraining, MegatronBertForQuestionAnswering, MegatronBertForSequenceClassification, MegatronBertForTokenClassification, MegatronBertModel, MistralForCausalLM, MistralForSequenceClassification, MistralForTokenClassification, MistralModel, MixtralForCausalLM, MixtralForSequenceClassification, MixtralForTokenClassification, MixtralModel, MobileBertForMaskedLM, MobileBertForMultipleChoice, MobileBertForNextSentencePrediction, MobileBertForPreTraining, MobileBertForQuestionAnswering, MobileBertForSequenceClassification, MobileBertForTokenClassification, MobileBertModel, NezhaForMaskedLM, NezhaForMultipleChoice, NezhaForNextSentencePrediction, NezhaForPreTraining, NezhaForQuestionAnswering, NezhaForSequenceClassification, NezhaForTokenClassification, NezhaModel, OPTForCausalLM, OPTForQuestionAnswering, OPTForSequenceClassification, OPTModel, PLBartForCausalLM, PLBartForConditionalGeneration, PLBartForSequenceClassification, PLBartModel, PeftModelForCausalLM, PeftModelForSeq2SeqLM, PegasusForCausalLM, PegasusForConditionalGeneration, PegasusModel, Qwen2ForCausalLM, Qwen2ForSequenceClassification, Qwen2ForTokenClassification, Qwen2Model, Qwen2MoeForCausalLM, Qwen2MoeForSequenceClassification, Qwen2MoeForTokenClassification, Qwen2MoeModel, ResNetBackbone, ResNetForImageClassification, ResNetModel, RobertaForCausalLM, RobertaForMaskedLM, RobertaForMultipleChoice, RobertaForQuestionAnswering, RobertaForSequenceClassification, RobertaForTokenClassification, RobertaModel, SegformerForImageClassification, SegformerForSemanticSegmentation, SegformerModel, Speech2Text2Decoder, Speech2Text2ForCausalLM, Speech2TextForConditionalGeneration, Speech2TextModel, SwinBackbone, SwinForImageClassification, SwinForMaskedImageModeling, SwinModel, T5ForConditionalGeneration, T5ForQuestionAnswering, T5ForSequenceClassification, T5ForTokenClassification, T5Model, TrOCRDecoder, TrOCRForCausalLM, ViTForImageClassification, ViTForMaskedImageModeling, ViTModel, Wav2Vec2ForCTC, Wav2Vec2ForMaskedLM, Wav2Vec2ForPreTraining, Wav2Vec2ForSequenceClassification, Wav2Vec2Model, XGLMForCausalLM, XGLMModel)']

## 6. 2라운드 대조 (schema v7)

오차 = (예측 − 실측) ÷ 실측. 처리량 오차는 **측정 기준(`measured_basis`)** 에 따른다: `single` = 2라운드 그 외 조건(A, 측정 5회 중앙값), `steady` = C 를 잰 대표 조건. 2라운드의 처리량 오차는 single 기준이다 — 1라운드에서 C/A ≈ 1 을 확인했기 때문 (대표 조건 C/A 는 `analyze` 의 `representative_ca.md`). p90 오차는 기록만 하고 요약 판정에 쓰지 않는다 (예측기가 `p90_status=diagnostic_uncalibrated` 로 표시).
지연은 배치 하나의 처리 시간이다. 요청이 대기열에서 기다리는 시간은 포함하지 않는다.

### 6.1 generate — 요청 지연·prefill·decode 상세

| model | batch | 기준 | 예측 지연 | 실측 지연 | 지연 오차 | prefill 예측/실측 | prefill 오차 | decode 예측/실측 | decode 오차 | TPOT 오차 | 처리량 오차 | 비고 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=128] | 1 | single | 2130.9 | 1749.3 | +21.8% | 15.4/14.0 | +10.4% | 2115.4/1735.1 | +21.9% | +21.9% | -17.9% |  |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=128] | 8 | single | 2242.6 | 1826.7 | +22.8% | 31.5/31.3 | +0.7% | 2211.1/1795.1 | +23.2% | +23.2% | -18.5% |  |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=128] | 16 | single | 2268.0 | 1873.2 | +21.1% | 57.2/56.1 | +1.8% | 2210.8/1816.7 | +21.7% | +21.7% | -17.4% |  |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=128] | 32 | single | 2303.7 | 1961.2 | +17.5% | 110.8/113.6 | -2.5% | 2192.9/1847.3 | +18.7% | +18.7% | -14.9% |  |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=128] | 64 | single | 2593.8 | 2480.6 | +4.6% | 235.7/247.0 | -4.6% | 2358.1/2233.3 | +5.6% | +5.6% | -4.4% |  |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=128] | 128 | single | 3318.7 | 4296.8 | -22.8% | 498.4/524.7 | -5.0% | 2820.3/3771.7 | -25.2% | -25.2% | +29.5% |  |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=256] | 1 | single | 2110.7 | 1761.6 | +19.8% | 15.4/14.1 | +9.2% | 2095.3/1747.3 | +19.9% | +19.9% | -16.5% |  |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=256] | 8 | single | 2242.7 | 1981.1 | +13.2% | 58.2/56.5 | +2.9% | 2184.5/1924.2 | +13.5% | +13.5% | -11.7% |  |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=256] | 16 | single | 2299.5 | 1952.0 | +17.8% | 116.0/113.8 | +1.9% | 2183.5/1838.0 | +18.8% | +18.8% | -15.1% |  |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=256] | 32 | steady | 2461.4 | 2138.8 | +15.1% | 252.2/245.9 | +2.5% | 2209.2/1892.7 | +16.7% | +16.7% | -13.1% |  |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=256] | 64 | single | 3209.7 | 3551.7 | -9.6% | 524.0/525.7 | -0.3% | 2685.7/3025.6 | -11.2% | -11.2% | +10.7% |  |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=256] | 128 | single | 4802.7 | 6395.3 | -24.9% | 1052.6/1055.0 | -0.2% | 3750.0/5340.1 | -29.8% | -29.8% | +33.2% |  |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=512] | 1 | single | 2071.7 | 1771.4 | +17.0% | 20.9/18.4 | +13.3% | 2050.8/1752.7 | +17.0% | +17.0% | -14.5% |  |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=512] | 8 | single | 2271.6 | 1944.6 | +16.8% | 132.5/114.2 | +16.1% | 2139.1/1830.2 | +16.9% | +16.9% | -14.4% |  |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=512] | 16 | single | 2446.5 | 2041.2 | +19.9% | 280.1/244.3 | +14.6% | 2166.4/1796.5 | +20.6% | +20.6% | -16.6% |  |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=512] | 32 | single | 2934.0 | 3145.9 | -6.7% | 576.9/523.8 | +10.1% | 2357.1/2621.7 | -10.1% | -10.1% | +7.2% |  |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=512] | 64 | single | 4574.6 | 5605.6 | -18.4% | 1157.5/1053.9 | +9.8% | 3417.0/4551.4 | -24.9% | -24.9% | +22.5% |  |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=512] | 128 | single | 7900.7 | 10405.2 | -24.1% | 2384.0/2117.7 | +12.6% | 5516.6/8287.0 | -33.4% | -33.4% | +31.7% |  |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=128] | 1 | single | 4254.5 | 3530.5 | +20.5% | 15.4/14.3 | +8.0% | 4239.1/3515.8 | +20.6% | +20.6% | -17.0% |  |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=128] | 8 | single | 4457.4 | 3690.4 | +20.8% | 31.5/31.3 | +0.7% | 4425.9/3658.7 | +21.0% | +21.0% | -17.2% |  |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=128] | 16 | single | 4481.7 | 3759.4 | +19.2% | 57.2/56.1 | +1.9% | 4424.6/3703.0 | +19.5% | +19.5% | -16.1% |  |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=128] | 32 | single | 4536.6 | 3855.5 | +17.7% | 110.8/113.9 | -2.8% | 4425.8/3741.3 | +18.3% | +18.3% | -15.0% |  |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=128] | 64 | single | 5305.8 | 5500.5 | -3.5% | 235.7/246.8 | -4.5% | 5070.1/5253.3 | -3.5% | -3.5% | +3.7% |  |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=128] | 128 | single | 7094.6 | 9663.4 | -26.6% | 498.4/525.3 | -5.1% | 6596.2/9137.5 | -27.8% | -27.8% | +36.2% |  |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=256] | 1 | single | 4214.1 | 3533.5 | +19.3% | 15.4/14.3 | +7.1% | 4198.7/3519.0 | +19.3% | +19.3% | -16.2% |  |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=256] | 8 | single | 4430.9 | 3752.8 | +18.1% | 58.2/56.3 | +3.4% | 4372.7/3696.1 | +18.3% | +18.3% | -15.3% |  |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=256] | 16 | single | 4485.9 | 3809.3 | +17.8% | 116.0/113.3 | +2.4% | 4369.9/3695.6 | +18.2% | +18.2% | -15.1% |  |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=256] | 32 | single | 4715.0 | 4393.9 | +7.3% | 252.2/246.0 | +2.5% | 4462.8/4147.5 | +7.6% | +7.6% | -6.8% |  |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=256] | 64 | single | 6256.0 | 7342.1 | -14.8% | 524.0/523.4 | +0.1% | 5732.0/6818.3 | -15.9% | -15.9% | +17.4% |  |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=256] | 128 | single | 9515.7 | 13248.9 | -28.2% | 1052.6/1053.9 | -0.1% | 8463.0/12194.5 | -30.6% | -30.6% | +39.2% |  |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=512] | 1 | single | 4141.8 | 3562.1 | +16.3% | 20.9/18.5 | +12.8% | 4120.9/3543.3 | +16.3% | +16.3% | -14.0% |  |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=512] | 8 | single | 4440.2 | 3830.7 | +15.9% | 132.5/114.1 | +16.2% | 4307.6/3716.2 | +15.9% | +15.9% | -13.7% |  |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=512] | 16 | single | 4693.0 | 3992.2 | +17.6% | 280.1/244.7 | +14.5% | 4412.9/3747.8 | +17.7% | +17.7% | -14.9% |  |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=512] | 32 | single | 5528.7 | 6207.6 | -10.9% | 576.9/524.7 | +10.0% | 4951.8/5682.5 | -12.9% | -12.9% | +12.3% |  |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=512] | 64 | single | 8470.3 | 11017.4 | -23.1% | 1157.5/1057.3 | +9.5% | 7312.8/9959.5 | -26.6% | -26.6% | +30.1% |  |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=512] | 128 | single | 14204.8 | 20399.2 | -30.4% | 2384.0/2118.8 | +12.5% | 11820.7/18280.1 | -35.3% | -35.3% | +43.6% |  |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=128] | 1 | single | 8482.0 | 7111.5 | +19.3% | 15.4/14.5 | +6.2% | 8466.6/7096.7 | +19.3% | +19.3% | -16.2% |  |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=128] | 8 | single | 8856.8 | 7400.9 | +19.7% | 31.5/31.3 | +0.6% | 8825.3/7369.2 | +19.8% | +19.8% | -16.4% |  |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=128] | 16 | single | 8902.1 | 7415.0 | +20.1% | 57.2/56.5 | +1.2% | 8844.9/7358.1 | +20.2% | +20.2% | -16.7% |  |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=128] | 32 | single | 9167.2 | 8764.8 | +4.6% | 110.8/115.1 | -3.8% | 9056.4/8649.5 | +4.7% | +4.7% | -4.4% |  |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=128] | 64 | single | 11796.4 | 13940.6 | -15.4% | 235.7/248.9 | -5.3% | 11560.7/13691.0 | -15.6% | -15.6% | +18.2% |  |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=128] | 128 | single | 17364.8 | 24968.1 | -30.5% | 498.4/527.1 | -5.4% | 16866.3/24440.3 | -31.0% | -31.0% | +43.8% |  |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=256] | 1 | single | 8418.0 | 7112.5 | +18.4% | 15.4/14.4 | +7.0% | 8402.6/7097.8 | +18.4% | +18.4% | -15.5% |  |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=256] | 8 | single | 8813.2 | 7467.2 | +18.0% | 58.2/56.4 | +3.1% | 8755.0/7410.4 | +18.1% | +18.1% | -15.3% |  |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=256] | 16 | single | 8964.8 | 7609.9 | +17.8% | 116.0/113.5 | +2.2% | 8848.8/7495.8 | +18.1% | +18.1% | -15.1% |  |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=256] | 32 | single | 9684.5 | 10112.2 | -4.2% | 252.2/247.6 | +1.8% | 9432.3/9864.1 | -4.4% | -4.4% | +4.4% |  |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=256] | 64 | single | 13594.0 | 17382.0 | -21.8% | 524.0/525.8 | -0.4% | 13070.0/16855.6 | -22.5% | -22.5% | +27.9% |  |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=256] | 128 | single | 21376.9 | 31650.7 | -32.5% | 1052.6/1054.9 | -0.2% | 20324.3/30595.3 | -33.6% | -33.6% | +48.1% |  |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=512] | 1 | single | 8291.3 | 7141.0 | +16.1% | 20.9/18.6 | +12.3% | 8270.5/7122.0 | +16.1% | +16.1% | -13.9% |  |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=512] | 8 | single | 8815.2 | 7586.9 | +16.2% | 132.5/114.1 | +16.2% | 8682.7/7472.4 | +16.2% | +16.2% | -13.9% |  |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=512] | 16 | single | 9375.9 | 8437.4 | +11.1% | 280.1/245.7 | +14.0% | 9095.8/8191.3 | +11.0% | +11.0% | -10.0% |  |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=512] | 32 | single | 11377.8 | 13484.6 | -15.6% | 576.9/526.5 | +9.6% | 10800.8/12957.6 | -16.6% | -16.6% | +18.5% |  |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=512] | 64 | single | 17622.8 | 24093.5 | -26.9% | 1157.5/1056.7 | +9.5% | 16465.2/23036.0 | -28.5% | -28.5% | +36.7% |  |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=512] | 128 | single | 29053.6 | 44777.3 | -35.1% | 2384.0/2119.7 | +12.5% | 26669.5/42654.3 | -37.5% | -37.5% | +54.1% |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=128] | 1 | single | 1679.3 | 1371.0 | +22.5% | 12.5/11.1 | +12.4% | 1666.8/1359.5 | +22.6% | +22.6% | -18.4% |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=128] | 8 | single | 1704.8 | 1448.4 | +17.7% | 25.3/25.0 | +0.9% | 1679.5/1423.0 | +18.0% | +18.0% | -15.0% |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=128] | 16 | single | 1737.6 | 1467.5 | +18.4% | 46.8/43.4 | +7.8% | 1690.7/1423.7 | +18.8% | +18.8% | -15.5% |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=128] | 32 | single | 1821.8 | 1477.7 | +23.3% | 98.4/86.1 | +14.3% | 1723.3/1391.3 | +23.9% | +23.9% | -18.9% |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=128] | 64 | single | 2038.1 | 2178.7 | -6.4% | 209.2/199.1 | +5.1% | 1828.9/1979.2 | -7.6% | -7.6% | +6.9% |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=128] | 128 | single | 2718.7 | 3989.2 | -31.8% | 427.8/406.6 | +5.2% | 2291.0/3582.2 | -36.0% | -36.0% | +46.7% |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=256] | 1 | single | 1671.2 | 1414.1 | +18.2% | 12.7/11.2 | +12.9% | 1658.5/1402.5 | +18.3% | +18.3% | -15.4% |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=256] | 8 | single | 1727.6 | 1496.2 | +15.5% | 52.8/43.6 | +20.9% | 1674.8/1452.2 | +15.3% | +15.3% | -13.4% |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=256] | 16 | single | 1796.4 | 1529.1 | +17.5% | 114.3/86.3 | +32.3% | 1682.1/1442.4 | +16.6% | +16.6% | -14.9% |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=256] | 32 | steady | 1987.0 | 1841.8 | +7.9% | 234.9/197.9 | +18.7% | 1752.1/1643.6 | +6.6% | +6.6% | -7.3% |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=256] | 64 | single | 2563.8 | 3163.2 | -18.9% | 477.6/408.5 | +16.9% | 2086.1/2754.2 | -24.3% | -24.3% | +23.4% |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=256] | 128 | single | 4069.3 | 5941.7 | -31.5% | 948.2/815.7 | +16.2% | 3121.1/5125.5 | -39.1% | -39.1% | +46.0% |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=512] | 1 | single | 1648.4 | 1386.9 | +18.9% | 17.7/14.4 | +22.9% | 1630.6/1371.9 | +18.9% | +18.9% | -15.9% |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=512] | 8 | single | 1795.9 | 1496.4 | +20.0% | 139.7/86.4 | +61.6% | 1656.2/1409.6 | +17.5% | +17.5% | -16.7% |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=512] | 16 | single | 1976.6 | 1678.0 | +17.8% | 286.7/196.9 | +45.6% | 1689.9/1480.6 | +14.1% | +14.1% | -15.1% |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=512] | 32 | single | 2489.2 | 2800.7 | -11.1% | 580.7/407.5 | +42.5% | 1908.5/2393.2 | -20.3% | -20.3% | +12.5% |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=512] | 64 | single | 3804.9 | 5092.7 | -25.3% | 1148.4/816.2 | +40.7% | 2656.6/4276.2 | -37.9% | -37.9% | +33.8% |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=512] | 128 | single | 7020.7 | 9752.6 | -28.0% | 2320.0/1638.6 | +41.6% | 4700.7/8114.6 | -42.1% | -42.1% | +38.9% |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=128] | 1 | single | 3361.0 | 2746.9 | +22.4% | 12.5/11.0 | +13.0% | 3348.5/2735.4 | +22.4% | +22.4% | -18.3% |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=128] | 8 | single | 3403.1 | 2872.2 | +18.5% | 25.3/25.0 | +0.9% | 3377.8/2846.8 | +18.7% | +18.7% | -15.6% |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=128] | 16 | single | 3443.5 | 2879.9 | +19.6% | 46.8/43.4 | +7.9% | 3396.7/2836.0 | +19.8% | +19.8% | -16.4% |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=128] | 32 | single | 3593.3 | 3118.2 | +15.2% | 98.4/86.5 | +13.8% | 3494.8/3031.0 | +15.3% | +15.3% | -13.2% |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=128] | 64 | single | 4144.9 | 4936.8 | -16.0% | 209.2/198.9 | +5.2% | 3935.7/4737.6 | -16.9% | -16.9% | +19.1% |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=128] | 128 | single | 5861.5 | 9150.4 | -35.9% | 427.8/407.4 | +5.0% | 5433.7/8742.5 | -37.8% | -37.8% | +56.1% |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=256] | 1 | single | 3344.7 | 2773.3 | +20.6% | 12.7/11.1 | +14.1% | 3332.0/2761.9 | +20.6% | +20.6% | -17.1% |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=256] | 8 | single | 3421.4 | 2884.9 | +18.6% | 52.8/43.5 | +21.2% | 3368.6/2841.0 | +18.6% | +18.6% | -15.7% |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=256] | 16 | single | 3494.0 | 2848.2 | +22.7% | 114.3/85.7 | +33.3% | 3379.7/2762.2 | +22.4% | +22.4% | -18.5% |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=256] | 32 | single | 3791.1 | 3861.4 | -1.8% | 234.9/198.2 | +18.5% | 3556.2/3662.9 | -2.9% | -2.9% | +1.9% |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=256] | 64 | single | 4933.1 | 6673.5 | -26.1% | 477.6/406.5 | +17.5% | 4455.4/6266.7 | -28.9% | -28.9% | +35.3% |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=256] | 128 | single | 8048.7 | 12604.1 | -36.1% | 948.2/814.4 | +16.4% | 7100.5/11789.2 | -39.8% | -39.8% | +56.6% |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=512] | 1 | single | 3291.8 | 2802.5 | +17.5% | 17.7/14.5 | +22.6% | 3274.1/2787.7 | +17.4% | +17.4% | -14.9% |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=512] | 8 | single | 3465.7 | 2958.2 | +17.2% | 139.7/86.5 | +61.5% | 3326.0/2871.3 | +15.8% | +15.8% | -14.6% |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=512] | 16 | single | 3745.1 | 3359.5 | +11.5% | 286.7/197.7 | +45.0% | 3458.4/3161.4 | +9.4% | +9.4% | -10.3% |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=512] | 32 | single | 4616.1 | 5603.9 | -17.6% | 580.7/407.9 | +42.4% | 4035.3/5195.4 | -22.3% | -22.3% | +21.4% |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=512] | 64 | single | 6830.3 | 10179.2 | -32.9% | 1148.4/818.2 | +40.3% | 5681.9/9359.8 | -39.3% | -39.3% | +49.0% |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=512] | 128 | single | 12427.7 | 19468.9 | -36.2% | 2320.0/1641.0 | +41.4% | 10107.6/17827.1 | -43.3% | -43.3% | +56.7% |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=128] | 1 | single | 6728.6 | 5565.0 | +20.9% | 12.5/11.3 | +10.4% | 6716.2/5553.3 | +20.9% | +20.9% | -17.3% |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=128] | 8 | single | 6814.0 | 5745.9 | +18.6% | 25.3/25.2 | +0.4% | 6788.7/5720.2 | +18.7% | +18.7% | -15.7% |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=128] | 16 | single | 6890.9 | 5753.6 | +19.8% | 46.8/43.5 | +7.6% | 6844.0/5709.7 | +19.9% | +19.9% | -16.5% |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=128] | 32 | single | 7323.4 | 7565.5 | -3.2% | 98.4/87.7 | +12.3% | 7225.0/7477.5 | -3.4% | -3.4% | +3.3% |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=128] | 64 | single | 9193.5 | 12835.9 | -28.4% | 209.2/200.5 | +4.4% | 8984.2/12634.9 | -28.9% | -28.9% | +39.6% |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=128] | 128 | single | 14577.4 | 24088.1 | -39.5% | 427.8/408.5 | +4.7% | 14149.6/23678.7 | -40.2% | -40.2% | +65.2% |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=256] | 1 | single | 6693.9 | 5594.7 | +19.6% | 12.7/11.3 | +12.3% | 6681.2/5582.9 | +19.7% | +19.7% | -16.4% |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=256] | 8 | single | 6815.4 | 5753.4 | +18.5% | 52.8/43.8 | +20.5% | 6762.7/5709.2 | +18.5% | +18.5% | -15.6% |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=256] | 16 | single | 7016.8 | 6043.4 | +16.1% | 114.3/85.9 | +33.0% | 6902.5/5957.0 | +15.9% | +15.9% | -13.9% |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=256] | 32 | single | 7842.2 | 9100.1 | -13.8% | 234.9/199.7 | +17.6% | 7607.3/8899.9 | -14.5% | -14.5% | +16.0% |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=256] | 64 | single | 10636.1 | 16129.6 | -34.1% | 477.6/408.5 | +16.9% | 10158.5/15720.3 | -35.4% | -35.4% | +51.6% |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=256] | 128 | single | 18192.3 | 30561.0 | -40.5% | 948.2/815.9 | +16.2% | 17244.1/29744.1 | -42.0% | -42.0% | +68.0% |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=512] | 1 | single | 6578.8 | 5597.1 | +17.5% | 17.7/14.6 | +21.6% | 6561.1/5582.1 | +17.5% | +17.5% | -14.9% |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=512] | 8 | single | 6807.1 | 5704.3 | +19.3% | 139.7/86.6 | +61.3% | 6667.4/5617.3 | +18.7% | +18.7% | -16.2% |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=512] | 16 | single | 7478.9 | 7325.7 | +2.1% | 286.7/198.7 | +44.3% | 7192.2/7126.6 | +0.9% | +0.9% | -2.0% |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=512] | 32 | single | 9482.3 | 12409.9 | -23.6% | 580.7/409.9 | +41.7% | 8901.6/11999.3 | -25.8% | -25.8% | +30.9% |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=512] | 64 | single | 13928.8 | 22652.6 | -38.5% | 1148.4/819.2 | +40.2% | 12780.4/21833.1 | -41.5% | -41.5% | +62.6% |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=512] | 128 | single | 25257.4 | 43437.4 | -41.9% | 2320.0/1643.6 | +41.2% | 22937.3/41792.6 | -45.1% | -45.1% | +72.0% |  |
| facebook/opt-125m [max_new_tokens=128, seq_len=128] | 1 | single | 467.4 | 530.5 | -11.9% | 4.1/5.3 | -22.2% | 463.2/524.9 | -11.7% | -11.7% | +13.5% |  |
| facebook/opt-125m [max_new_tokens=128, seq_len=128] | 8 | single | 475.1 | 545.9 | -13.0% | 5.6/6.5 | -14.0% | 469.5/539.1 | -12.9% | -12.9% | +14.9% |  |
| facebook/opt-125m [max_new_tokens=128, seq_len=128] | 16 | single | 502.0 | 558.2 | -10.1% | 7.7/8.8 | -12.4% | 494.2/549.0 | -10.0% | -10.0% | +11.2% |  |
| facebook/opt-125m [max_new_tokens=128, seq_len=128] | 32 | single | 535.1 | 618.2 | -13.4% | 13.1/15.1 | -13.7% | 522.0/602.6 | -13.4% | -13.4% | +15.5% |  |
| facebook/opt-125m [max_new_tokens=128, seq_len=128] | 64 | single | 746.9 | 756.9 | -1.3% | 25.2/28.5 | -11.9% | 721.7/728.0 | -0.9% | -0.9% | +1.3% |  |
| facebook/opt-125m [max_new_tokens=128, seq_len=128] | 128 | single | 1066.4 | 1031.4 | +3.4% | 54.2/59.2 | -8.6% | 1012.2/971.9 | +4.1% | +4.1% | -3.3% |  |
| facebook/opt-125m [max_new_tokens=128, seq_len=256] | 1 | single | 469.0 | 535.7 | -12.4% | 4.2/5.4 | -23.4% | 464.8/530.0 | -12.3% | -12.3% | +14.2% |  |
| facebook/opt-125m [max_new_tokens=128, seq_len=256] | 8 | single | 478.6 | 554.2 | -13.6% | 8.2/9.6 | -15.1% | 470.4/544.3 | -13.6% | -13.6% | +15.8% |  |
| facebook/opt-125m [max_new_tokens=128, seq_len=256] | 16 | single | 550.1 | 597.8 | -8.0% | 14.7/17.0 | -13.1% | 535.4/580.5 | -7.8% | -7.8% | +8.7% |  |
| facebook/opt-125m [max_new_tokens=128, seq_len=256] | 32 | steady | 645.1 | 712.7 | -9.5% | 32.6/35.6 | -8.3% | 612.4/676.8 | -9.5% | -9.5% | +10.5% |  |
| facebook/opt-125m [max_new_tokens=128, seq_len=256] | 64 | single | 1032.1 | 996.3 | +3.6% | 64.4/70.5 | -8.6% | 967.7/925.4 | +4.6% | +4.6% | -3.5% |  |
| facebook/opt-125m [max_new_tokens=128, seq_len=256] | 128 | single | 1684.9 | 1439.8 | +17.0% | 135.4/146.4 | -7.5% | 1549.5/1293.1 | +19.8% | +19.8% | -14.5% |  |
| facebook/opt-125m [max_new_tokens=128, seq_len=512] | 1 | single | 471.7 | 533.0 | -11.5% | 5.0/5.5 | -8.7% | 466.7/527.2 | -11.5% | -11.5% | +13.0% |  |
| facebook/opt-125m [max_new_tokens=128, seq_len=512] | 8 | single | 505.9 | 595.0 | -15.0% | 21.4/24.0 | -10.8% | 484.5/570.6 | -15.1% | -15.1% | +17.6% |  |
| facebook/opt-125m [max_new_tokens=128, seq_len=512] | 16 | single | 667.9 | 701.4 | -4.8% | 43.1/47.0 | -8.5% | 624.8/654.0 | -4.5% | -4.5% | +5.0% |  |
| facebook/opt-125m [max_new_tokens=128, seq_len=512] | 32 | single | 900.0 | 941.0 | -4.4% | 85.5/92.5 | -7.6% | 814.5/848.1 | -4.0% | -4.0% | +4.6% |  |
| facebook/opt-125m [max_new_tokens=128, seq_len=512] | 64 | single | 1637.5 | 1403.6 | +16.7% | 177.4/192.4 | -7.8% | 1460.1/1211.0 | +20.6% | +20.6% | -14.3% |  |
| facebook/opt-125m [max_new_tokens=128, seq_len=512] | 128 | single | 2954.9 | 2387.7 | +23.8% | 358.9/393.0 | -8.7% | 2595.9/1994.4 | +30.2% | +30.2% | -19.2% |  |
| facebook/opt-125m [max_new_tokens=256, seq_len=128] | 1 | single | 935.8 | 1056.8 | -11.4% | 4.1/5.3 | -21.8% | 931.7/1051.2 | -11.4% | -11.4% | +12.9% |  |
| facebook/opt-125m [max_new_tokens=256, seq_len=128] | 8 | single | 949.6 | 1083.3 | -12.3% | 5.6/6.5 | -14.4% | 944.0/1076.5 | -12.3% | -12.3% | +14.1% |  |
| facebook/opt-125m [max_new_tokens=256, seq_len=128] | 16 | single | 1041.7 | 1134.3 | -8.2% | 7.7/8.9 | -12.5% | 1033.9/1125.1 | -8.1% | -8.1% | +8.9% |  |
| facebook/opt-125m [max_new_tokens=256, seq_len=128] | 32 | single | 1152.3 | 1282.2 | -10.1% | 13.1/15.1 | -13.4% | 1139.2/1266.8 | -10.1% | -10.1% | +11.3% |  |
| facebook/opt-125m [max_new_tokens=256, seq_len=128] | 64 | single | 1721.5 | 1634.1 | +5.3% | 25.2/28.6 | -12.2% | 1696.3/1605.1 | +5.7% | +5.7% | -5.1% |  |
| facebook/opt-125m [max_new_tokens=256, seq_len=128] | 128 | single | 2625.9 | 2313.7 | +13.5% | 54.2/59.4 | -8.8% | 2571.7/2254.0 | +14.1% | +14.1% | -11.9% |  |
| facebook/opt-125m [max_new_tokens=256, seq_len=256] | 1 | single | 939.1 | 1062.0 | -11.6% | 4.2/5.4 | -22.6% | 934.9/1056.3 | -11.5% | -11.5% | +13.1% |  |
| facebook/opt-125m [max_new_tokens=256, seq_len=256] | 8 | single | 954.0 | 1113.3 | -14.3% | 8.2/9.7 | -15.7% | 945.8/1103.3 | -14.3% | -14.3% | +16.7% |  |
| facebook/opt-125m [max_new_tokens=256, seq_len=256] | 16 | single | 1131.6 | 1219.1 | -7.2% | 14.7/17.1 | -13.7% | 1116.8/1201.7 | -7.1% | -7.1% | +7.7% |  |
| facebook/opt-125m [max_new_tokens=256, seq_len=256] | 32 | single | 1353.5 | 1482.3 | -8.7% | 32.6/35.8 | -8.8% | 1320.9/1446.1 | -8.7% | -8.7% | +9.5% |  |
| facebook/opt-125m [max_new_tokens=256, seq_len=256] | 64 | single | 2254.8 | 2011.7 | +12.1% | 64.4/70.4 | -8.5% | 2190.3/1940.9 | +12.8% | +12.8% | -10.8% |  |
| facebook/opt-125m [max_new_tokens=256, seq_len=256] | 128 | single | 3786.0 | 3076.0 | +23.1% | 135.4/147.6 | -8.2% | 3650.5/2928.2 | +24.7% | +24.7% | -18.8% |  |
| facebook/opt-125m [max_new_tokens=256, seq_len=512] | 1 | single | 941.6 | 1069.0 | -11.9% | 5.0/5.5 | -9.0% | 936.6/1063.1 | -11.9% | -11.9% | +13.5% |  |
| facebook/opt-125m [max_new_tokens=256, seq_len=512] | 8 | single | 1019.9 | 1189.4 | -14.2% | 21.4/24.1 | -11.1% | 998.5/1164.9 | -14.3% | -14.3% | +16.6% |  |
| facebook/opt-125m [max_new_tokens=256, seq_len=512] | 16 | single | 1358.8 | 1406.5 | -3.4% | 43.1/47.2 | -8.7% | 1315.7/1359.0 | -3.2% | -3.2% | +3.5% |  |
| facebook/opt-125m [max_new_tokens=256, seq_len=512] | 32 | single | 1856.4 | 1876.0 | -1.0% | 85.5/92.6 | -7.7% | 1770.9/1783.0 | -0.7% | -0.7% | +1.1% |  |
| facebook/opt-125m [max_new_tokens=256, seq_len=512] | 64 | single | 3358.3 | 2791.1 | +20.3% | 177.4/193.1 | -8.1% | 3180.9/2597.7 | +22.4% | +22.4% | -16.9% |  |
| facebook/opt-125m [max_new_tokens=256, seq_len=512] | 128 | single | 6055.6 | 4787.0 | +26.5% | 358.9/395.1 | -9.2% | 5696.6/4391.4 | +29.7% | +29.7% | -20.9% |  |
| facebook/opt-125m [max_new_tokens=512, seq_len=128] | 1 | single | 1876.6 | 2126.7 | -11.8% | 4.1/5.5 | -25.0% | 1872.4/2120.8 | -11.7% | -11.7% | +13.3% |  |
| facebook/opt-125m [max_new_tokens=512, seq_len=128] | 8 | single | 1914.4 | 2226.3 | -14.0% | 5.6/6.7 | -16.2% | 1908.8/2219.4 | -14.0% | -14.0% | +16.3% |  |
| facebook/opt-125m [max_new_tokens=512, seq_len=128] | 16 | single | 2256.1 | 2425.7 | -7.0% | 7.7/9.0 | -14.3% | 2248.3/2416.3 | -7.0% | -7.0% | +7.5% |  |
| facebook/opt-125m [max_new_tokens=512, seq_len=128] | 32 | single | 2682.6 | 2929.5 | -8.4% | 13.1/15.3 | -14.7% | 2669.5/2913.8 | -8.4% | -8.4% | +9.2% |  |
| facebook/opt-125m [max_new_tokens=512, seq_len=128] | 64 | single | 4416.0 | 3924.5 | +12.5% | 25.2/28.8 | -12.6% | 4390.9/3895.4 | +12.7% | +12.7% | -11.1% |  |
| facebook/opt-125m [max_new_tokens=512, seq_len=128] | 128 | single | 7342.5 | 5985.3 | +22.7% | 54.2/60.9 | -11.0% | 7288.3/5924.3 | +23.0% | +23.0% | -18.5% |  |
| facebook/opt-125m [max_new_tokens=512, seq_len=256] | 1 | single | 1880.1 | 2156.0 | -12.8% | 4.2/5.7 | -26.7% | 1875.9/2150.0 | -12.7% | -12.7% | +14.7% |  |
| facebook/opt-125m [max_new_tokens=512, seq_len=256] | 8 | single | 1957.6 | 2309.9 | -15.3% | 8.2/9.8 | -16.8% | 1949.4/2299.7 | -15.2% | -15.2% | +18.0% |  |
| facebook/opt-125m [max_new_tokens=512, seq_len=256] | 16 | single | 2458.5 | 2608.2 | -5.7% | 14.7/17.3 | -14.6% | 2443.7/2590.5 | -5.7% | -5.7% | +6.1% |  |
| facebook/opt-125m [max_new_tokens=512, seq_len=256] | 32 | single | 3133.1 | 3298.1 | -5.0% | 32.6/35.9 | -9.1% | 3100.4/3261.8 | -4.9% | -4.9% | +5.3% |  |
| facebook/opt-125m [max_new_tokens=512, seq_len=256] | 64 | single | 5448.7 | 4644.5 | +17.3% | 64.4/70.7 | -8.9% | 5384.2/4573.4 | +17.7% | +17.7% | -14.8% |  |
| facebook/opt-125m [max_new_tokens=512, seq_len=256] | 128 | single | 9503.3 | 7504.8 | +26.6% | 135.4/149.6 | -9.5% | 9367.8/7354.7 | +27.4% | +27.4% | -21.0% |  |
| facebook/opt-125m [max_new_tokens=512, seq_len=512] | 1 | single | 1880.3 | 2137.1 | -12.0% | 5.0/5.7 | -11.7% | 1875.3/2131.1 | -12.0% | -12.0% | +13.7% |  |
| facebook/opt-125m [max_new_tokens=512, seq_len=512] | 8 | single | 2125.4 | 2441.0 | -12.9% | 21.4/24.3 | -11.8% | 2104.0/2416.4 | -12.9% | -12.9% | +14.8% |  |
| facebook/opt-125m [max_new_tokens=512, seq_len=512] | 16 | single | 2924.8 | 2957.5 | -1.1% | 43.1/47.4 | -9.1% | 2881.7/2909.7 | -1.0% | -1.0% | +1.1% |  |
| facebook/opt-125m [max_new_tokens=512, seq_len=512] | 32 | single | 4177.4 | 3998.6 | +4.5% | 85.5/93.0 | -8.0% | 4091.8/3905.1 | +4.8% | +4.8% | -4.3% |  |
| facebook/opt-125m [max_new_tokens=512, seq_len=512] | 64 | single | 7550.5 | 6071.7 | +24.4% | 177.4/194.9 | -9.0% | 7373.1/5876.4 | +25.5% | +25.5% | -19.6% |  |
| facebook/opt-125m [max_new_tokens=512, seq_len=512] | 128 | single | 13715.4 | 10740.9 | +27.7% | 358.9/396.8 | -9.5% | 13356.4/10343.6 | +29.1% | +29.1% | -21.7% |  |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=128] | 1 | single | 2301.2 | 2386.3 | -3.6% | 24.8/32.8 | -24.2% | 2276.4/2353.1 | -3.3% | -3.3% | +3.7% |  |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=128] | 8 | single | 2415.5 | 2739.3 | -11.8% | 45.2/44.6 | +1.2% | 2370.3/2694.1 | -12.0% | -12.0% | +13.4% |  |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=128] | 16 | single | 2453.0 | 2556.4 | -4.0% | 76.4/80.9 | -5.6% | 2376.7/2475.1 | -4.0% | -4.0% | +4.2% |  |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=128] | 32 | single | 2864.4 | 2956.8 | -3.1% | 143.3/162.3 | -11.7% | 2721.1/2794.1 | -2.6% | -2.6% | +3.2% |  |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=128] | 64 | single | 3883.0 | 5422.4 | -28.4% | 278.9/325.3 | -14.3% | 3604.1/5096.6 | -29.3% | -29.3% | +39.6% |  |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=128] | 128 | single | 6167.9 | 9900.2 | -37.7% | 532.6/677.5 | -21.4% | 5635.3/9222.6 | -38.9% | -38.9% | +60.5% |  |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=256] | 1 | single | 4614.6 | 4751.4 | -2.9% | 24.8/32.6 | -23.7% | 4589.7/4718.3 | -2.7% | -2.7% | +3.0% |  |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=256] | 8 | single | 4848.9 | 5082.5 | -4.6% | 45.2/44.7 | +1.1% | 4803.7/5037.3 | -4.6% | -4.6% | +4.8% |  |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=256] | 16 | single | 5166.7 | 5054.8 | +2.2% | 76.4/80.8 | -5.5% | 5090.3/4973.5 | +2.3% | +2.3% | -2.2% |  |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=256] | 32 | single | 6702.4 | 6852.0 | -2.2% | 143.3/163.2 | -12.2% | 6559.1/6689.2 | -1.9% | -1.9% | +2.2% |  |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=256] | 64 | single | 10103.6 | 12643.2 | -20.1% | 278.9/326.0 | -14.4% | 9824.7/12316.6 | -20.2% | -20.2% | +25.1% |  |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=512] | 1 | single | 9242.4 | 9495.4 | -2.7% | 24.8/32.7 | -24.0% | 9217.5/9462.2 | -2.6% | -2.6% | +2.7% |  |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=512] | 8 | single | 9950.3 | 10025.2 | -0.7% | 45.2/44.8 | +0.7% | 9905.1/9979.8 | -0.7% | -0.7% | +0.8% |  |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=512] | 16 | single | 12482.5 | 11332.9 | +10.1% | 76.4/81.2 | -5.9% | 12406.1/11251.2 | +10.3% | +10.3% | -9.2% |  |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=512] | 32 | single | 18811.7 | 17821.2 | +5.6% | 143.3/164.5 | -12.9% | 18668.3/17656.0 | +5.7% | +5.7% | -5.3% |  |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=128] | 1 | single | 2289.3 | 2396.2 | -4.5% | 24.8/31.9 | -22.4% | 2264.5/2363.9 | -4.2% | -4.2% | +4.7% |  |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=128] | 8 | single | 2443.1 | 2569.6 | -4.9% | 85.2/92.4 | -7.8% | 2357.8/2476.7 | -4.8% | -4.8% | +5.2% |  |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=128] | 16 | single | 2522.1 | 2661.7 | -5.2% | 160.4/180.5 | -11.2% | 2361.7/2480.7 | -4.8% | -4.8% | +5.5% |  |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=128] | 32 | steady | 3232.3 | 4692.7 | -31.1% | 314.7/363.9 | -13.5% | 2917.6/4328.2 | -32.6% | -32.6% | +45.2% |  |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=128] | 64 | single | 4776.5 | 8678.2 | -45.0% | 600.8/764.3 | -21.4% | 4175.7/7913.3 | -47.2% | -47.2% | +81.7% |  |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=256] | 1 | single | 4591.0 | 4800.9 | -4.4% | 24.8/32.2 | -23.2% | 4566.2/4768.2 | -4.2% | -4.2% | +4.6% |  |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=256] | 8 | single | 4876.9 | 5064.2 | -3.7% | 85.2/92.3 | -7.6% | 4791.7/4971.3 | -3.6% | -3.6% | +3.8% |  |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=256] | 16 | single | 5253.7 | 5631.9 | -6.7% | 160.4/180.9 | -11.3% | 5093.3/5450.5 | -6.6% | -6.6% | +7.2% |  |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=256] | 32 | single | 7471.1 | 10165.6 | -26.5% | 314.7/365.7 | -13.9% | 7156.4/9799.4 | -27.0% | -27.0% | +36.1% |  |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=256] | 64 | single | 11649.8 | 18700.1 | -37.7% | 600.8/763.3 | -21.3% | 11049.0/17936.0 | -38.4% | -38.4% | +60.5% |  |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=512] | 1 | single | 9195.4 | 9617.4 | -4.4% | 24.8/32.6 | -24.0% | 9170.6/9584.2 | -4.3% | -4.3% | +4.6% |  |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=512] | 8 | single | 10058.8 | 10080.4 | -0.2% | 85.2/92.4 | -7.8% | 9973.6/9987.4 | -0.1% | -0.1% | +0.2% |  |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=512] | 16 | single | 12790.8 | 13345.7 | -4.2% | 160.4/183.4 | -12.6% | 12630.5/13161.7 | -4.0% | -4.0% | +4.3% |  |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=512] | 32 | single | 20382.2 | 24243.8 | -15.9% | 314.7/367.5 | -14.4% | 20067.5/23875.4 | -15.9% | -15.9% | +18.9% |  |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=128] | 1 | single | 2268.9 | 2372.4 | -4.4% | 32.2/30.3 | +6.2% | 2236.7/2341.6 | -4.5% | -4.5% | +4.6% |  |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=128] | 8 | single | 2525.8 | 2597.0 | -2.7% | 196.3/225.6 | -13.0% | 2329.5/2371.0 | -1.8% | -1.8% | +2.8% |  |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=128] | 16 | single | 2796.7 | 4282.0 | -34.7% | 385.8/447.9 | -13.9% | 2410.9/3833.7 | -37.1% | -37.1% | +53.1% |  |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=128] | 32 | single | 4423.0 | 7682.6 | -42.4% | 747.4/940.0 | -20.5% | 3675.6/6741.5 | -45.5% | -45.5% | +73.7% |  |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=128] | 64 | single | 7010.2 | 14523.6 | -51.7% | 1499.4/1885.8 | -20.5% | 5510.7/12637.1 | -56.4% | -56.4% | +107.2% |  |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=256] | 1 | single | 4541.8 | 4773.7 | -4.9% | 32.2/30.6 | +5.1% | 4509.5/4742.6 | -4.9% | -4.9% | +5.1% |  |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=256] | 8 | single | 4965.8 | 5101.0 | -2.7% | 196.3/225.0 | -12.7% | 4769.5/4875.6 | -2.2% | -2.2% | +2.7% |  |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=256] | 16 | single | 5693.0 | 8629.2 | -34.0% | 385.8/448.3 | -13.9% | 5307.2/8180.3 | -35.1% | -35.1% | +51.6% |  |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=256] | 32 | single | 9470.3 | 15590.8 | -39.3% | 747.4/941.4 | -20.6% | 8722.9/14648.7 | -40.5% | -40.5% | +64.6% |  |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=512] | 1 | single | 9088.5 | 9475.0 | -4.1% | 32.2/30.5 | +5.7% | 9056.3/9443.9 | -4.1% | -4.1% | +4.3% |  |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=512] | 8 | single | 10358.3 | 10785.8 | -4.0% | 196.3/225.2 | -12.8% | 10162.0/10560.1 | -3.8% | -3.8% | +4.1% |  |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=512] | 16 | single | 13826.4 | 19088.7 | -27.6% | 385.8/449.9 | -14.2% | 13440.5/18638.0 | -27.9% | -27.9% | +38.1% |  |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=512] | 32 | single | 23999.2 | 34550.8 | -30.5% | 747.4/942.8 | -20.7% | 23251.8/33606.9 | -30.8% | -30.8% | +44.0% |  |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=128] | 1 | single | 1142.4 | 1283.5 | -11.0% | 15.3/17.1 | -10.6% | 1127.0/1266.0 | -11.0% | -11.0% | +12.4% |  |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=128] | 8 | single | 1201.8 | 1340.0 | -10.3% | 16.1/17.9 | -9.9% | 1185.6/1321.6 | -10.3% | -10.3% | +11.5% |  |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=128] | 16 | single | 1203.3 | 1348.0 | -10.7% | 16.3/17.5 | -6.9% | 1186.9/1330.0 | -10.8% | -10.8% | +12.0% |  |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=128] | 32 | single | 1217.0 | 1353.4 | -10.1% | 17.5/17.8 | -1.6% | 1199.5/1335.2 | -10.2% | -10.2% | +11.2% |  |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=128] | 64 | single | 1262.5 | 1379.2 | -8.5% | 31.5/32.8 | -3.9% | 1231.0/1346.1 | -8.6% | -8.6% | +9.2% |  |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=128] | 128 | single | 1315.8 | 1396.3 | -5.8% | 67.1/69.8 | -3.8% | 1248.7/1326.2 | -5.8% | -5.8% | +6.1% |  |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=256] | 1 | single | 2308.8 | 2535.0 | -8.9% | 15.3/17.1 | -10.4% | 2293.5/2517.5 | -8.9% | -8.9% | +9.8% |  |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=256] | 8 | single | 2398.1 | 2647.7 | -9.4% | 16.1/17.9 | -9.8% | 2382.0/2629.2 | -9.4% | -9.4% | +10.4% |  |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=256] | 16 | single | 2409.1 | 2663.9 | -9.6% | 16.3/17.5 | -6.6% | 2392.7/2646.0 | -9.6% | -9.6% | +10.6% |  |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=256] | 32 | single | 2444.9 | 2682.4 | -8.9% | 17.5/17.9 | -1.8% | 2427.3/2664.2 | -8.9% | -8.9% | +9.7% |  |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=256] | 64 | single | 2587.5 | 2720.1 | -4.9% | 31.5/33.2 | -5.0% | 2556.0/2686.6 | -4.9% | -4.9% | +5.1% |  |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=256] | 128 | single | 2825.8 | 2833.1 | -0.3% | 67.1/69.8 | -3.8% | 2758.7/2762.9 | -0.2% | -0.2% | +0.3% |  |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=512] | 1 | single | 4645.0 | 5100.0 | -8.9% | 15.3/17.4 | -11.9% | 4629.7/5082.1 | -8.9% | -8.9% | +9.8% |  |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=512] | 8 | single | 4817.5 | 5348.5 | -9.9% | 16.1/18.3 | -11.7% | 4801.4/5329.9 | -9.9% | -9.9% | +11.0% |  |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=512] | 16 | single | 4881.2 | 5404.3 | -9.7% | 16.3/17.9 | -8.7% | 4864.8/5386.0 | -9.7% | -9.7% | +10.7% |  |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=512] | 32 | single | 4935.7 | 5415.6 | -8.9% | 17.5/17.9 | -2.3% | 4918.1/5397.2 | -8.9% | -8.9% | +9.7% |  |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=512] | 64 | single | 5639.3 | 5400.5 | +4.4% | 31.5/33.3 | -5.3% | 5607.8/5366.9 | +4.5% | +4.5% | -4.2% |  |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=512] | 128 | single | 7367.0 | 6870.8 | +7.2% | 67.1/70.4 | -4.7% | 7299.8/6800.0 | +7.4% | +7.4% | -6.7% |  |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=128] | 1 | single | 1139.4 | 1291.7 | -11.8% | 15.2/17.4 | -12.4% | 1124.2/1274.0 | -11.8% | -11.8% | +13.4% |  |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=128] | 8 | single | 1191.9 | 1350.8 | -11.8% | 16.1/17.6 | -8.2% | 1175.7/1332.9 | -11.8% | -11.8% | +13.3% |  |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=128] | 16 | single | 1199.0 | 1356.6 | -11.6% | 19.9/21.0 | -5.1% | 1179.0/1335.2 | -11.7% | -11.7% | +13.1% |  |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=128] | 32 | steady | 1248.7 | 1378.9 | -9.4% | 39.9/41.1 | -2.9% | 1208.8/1337.5 | -9.6% | -9.6% | +10.4% |  |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=128] | 64 | single | 1320.1 | 1407.3 | -6.2% | 79.1/83.0 | -4.8% | 1241.0/1324.0 | -6.3% | -6.3% | +6.6% |  |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=128] | 128 | single | 1427.7 | 1711.9 | -16.6% | 163.3/179.8 | -9.2% | 1264.4/1531.8 | -17.5% | -17.5% | +19.9% |  |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=256] | 1 | single | 2298.3 | 2562.7 | -10.3% | 15.2/17.3 | -12.2% | 2283.1/2545.1 | -10.3% | -10.3% | +11.5% |  |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=256] | 8 | single | 2380.5 | 2686.1 | -11.4% | 16.1/17.7 | -8.7% | 2364.3/2668.0 | -11.4% | -11.4% | +12.8% |  |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=256] | 16 | single | 2397.1 | 2697.3 | -11.1% | 19.9/21.0 | -4.9% | 2377.1/2676.0 | -11.2% | -11.2% | +12.5% |  |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=256] | 32 | single | 2497.8 | 2751.8 | -9.2% | 39.9/41.1 | -2.9% | 2458.0/2710.3 | -9.3% | -9.3% | +10.2% |  |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=256] | 64 | single | 2648.1 | 2764.2 | -4.2% | 79.1/82.8 | -4.5% | 2569.0/2681.0 | -4.2% | -4.2% | +4.4% |  |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=256] | 128 | single | 2991.8 | 3678.2 | -18.7% | 163.3/180.4 | -9.4% | 2828.5/3497.4 | -19.1% | -19.1% | +22.9% |  |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=512] | 1 | single | 4619.8 | 5136.1 | -10.1% | 15.2/17.7 | -14.1% | 4604.6/5118.0 | -10.0% | -10.0% | +11.2% |  |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=512] | 8 | single | 4783.4 | 5431.9 | -11.9% | 16.1/18.0 | -10.2% | 4767.3/5413.4 | -11.9% | -11.9% | +13.6% |  |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=512] | 16 | single | 4854.5 | 5458.3 | -11.1% | 19.9/21.2 | -5.8% | 4834.5/5436.6 | -11.1% | -11.1% | +12.4% |  |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=512] | 32 | single | 4997.1 | 5482.0 | -8.8% | 39.9/41.3 | -3.4% | 4957.2/5440.3 | -8.9% | -8.9% | +9.7% |  |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=512] | 64 | single | 5771.2 | 5581.2 | +3.4% | 79.1/83.5 | -5.3% | 5692.1/5497.3 | +3.5% | +3.5% | -3.3% |  |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=512] | 128 | single | 7727.4 | 8842.2 | -12.6% | 163.3/182.4 | -10.5% | 7564.0/8659.3 | -12.6% | -12.6% | +14.4% |  |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=128] | 1 | single | 1134.7 | 1296.6 | -12.5% | 15.2/17.9 | -15.5% | 1119.6/1278.3 | -12.4% | -12.4% | +14.3% |  |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=128] | 8 | single | 1198.7 | 1375.0 | -12.8% | 27.2/29.1 | -6.5% | 1171.5/1345.6 | -12.9% | -12.9% | +14.7% |  |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=128] | 16 | single | 1230.3 | 1406.8 | -12.5% | 52.0/55.3 | -6.0% | 1178.2/1351.1 | -12.8% | -12.8% | +14.3% |  |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=128] | 32 | single | 1321.8 | 1437.5 | -8.1% | 104.7/110.7 | -5.4% | 1217.0/1326.5 | -8.3% | -8.3% | +8.8% |  |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=128] | 64 | single | 1431.4 | 1589.0 | -9.9% | 212.6/236.2 | -10.0% | 1218.8/1352.5 | -9.9% | -9.9% | +11.0% |  |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=128] | 128 | single | 1839.6 | 3021.2 | -39.1% | 429.6/480.3 | -10.5% | 1409.9/2540.5 | -44.5% | -44.5% | +64.2% |  |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=256] | 1 | single | 2289.5 | 2571.3 | -11.0% | 15.2/17.7 | -14.4% | 2274.4/2553.2 | -10.9% | -10.9% | +12.3% |  |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=256] | 8 | single | 2380.2 | 2716.1 | -12.4% | 27.2/29.1 | -6.6% | 2352.9/2686.6 | -12.4% | -12.4% | +14.1% |  |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=256] | 16 | single | 2427.9 | 2757.1 | -11.9% | 52.0/55.3 | -6.0% | 2375.8/2701.5 | -12.1% | -12.1% | +13.6% |  |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=256] | 32 | single | 2548.4 | 2765.1 | -7.8% | 104.7/110.6 | -5.3% | 2443.6/2654.2 | -7.9% | -7.9% | +8.5% |  |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=256] | 64 | single | 2766.8 | 3102.6 | -10.8% | 212.6/236.1 | -9.9% | 2554.2/2866.2 | -10.9% | -10.9% | +12.1% |  |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=256] | 128 | single | 3699.0 | 5983.8 | -38.2% | 429.6/481.2 | -10.7% | 3269.3/5502.2 | -40.6% | -40.6% | +61.8% |  |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=512] | 1 | single | 4601.9 | 5134.7 | -10.4% | 15.2/18.0 | -15.6% | 4586.7/5116.3 | -10.4% | -10.4% | +11.6% |  |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=512] | 8 | single | 4752.2 | 5427.9 | -12.4% | 27.2/29.2 | -6.8% | 4724.9/5398.2 | -12.5% | -12.5% | +14.2% |  |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=512] | 16 | single | 4857.8 | 5505.3 | -11.8% | 52.0/55.5 | -6.3% | 4805.7/5449.4 | -11.8% | -11.8% | +13.3% |  |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=512] | 32 | single | 5002.5 | 5453.2 | -8.3% | 104.7/110.9 | -5.5% | 4897.8/5342.0 | -8.3% | -8.3% | +9.0% |  |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=512] | 64 | single | 6085.7 | 6791.6 | -10.4% | 212.6/236.7 | -10.2% | 5873.1/6554.4 | -10.4% | -10.4% | +11.6% |  |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=512] | 128 | single | 9042.8 | 13135.3 | -31.2% | 429.6/482.9 | -11.0% | 8613.1/12651.8 | -31.9% | -31.9% | +45.3% |  |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=128] | 1 | single | 575.8 | 723.2 | -20.4% | 7.9/10.1 | -22.1% | 567.9/712.8 | -20.3% | -20.3% | +25.6% |  |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=128] | 8 | single | 580.2 | 814.9 | -28.8% | 8.3/11.3 | -26.8% | 571.9/803.3 | -28.8% | -28.8% | +40.5% |  |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=128] | 16 | single | 584.2 | 761.3 | -23.3% | 8.3/10.5 | -21.6% | 575.9/750.4 | -23.2% | -23.2% | +30.3% |  |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=128] | 32 | single | 590.3 | 767.8 | -23.1% | 8.5/10.4 | -18.2% | 581.8/757.0 | -23.2% | -23.2% | +30.1% |  |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=128] | 64 | single | 595.1 | 770.3 | -22.7% | 9.6/10.2 | -5.8% | 585.4/759.8 | -22.9% | -22.9% | +29.4% |  |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=128] | 128 | single | 649.8 | 783.8 | -17.1% | 19.0/20.7 | -8.2% | 630.8/762.7 | -17.3% | -17.3% | +20.6% |  |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=256] | 1 | single | 1148.5 | 1436.4 | -20.0% | 7.9/10.1 | -22.3% | 1140.6/1425.9 | -20.0% | -20.0% | +25.1% |  |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=256] | 8 | single | 1159.4 | 1508.4 | -23.1% | 8.3/10.6 | -22.0% | 1151.1/1497.4 | -23.1% | -23.1% | +30.1% |  |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=256] | 16 | single | 1165.6 | 1513.0 | -23.0% | 8.3/10.6 | -22.3% | 1157.3/1502.0 | -22.9% | -22.9% | +29.8% |  |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=256] | 32 | single | 1179.1 | 1529.5 | -22.9% | 8.5/10.4 | -18.1% | 1170.5/1518.7 | -22.9% | -22.9% | +29.7% |  |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=256] | 64 | single | 1212.8 | 1536.8 | -21.1% | 9.6/10.4 | -7.4% | 1203.1/1526.0 | -21.2% | -21.2% | +26.7% |  |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=256] | 128 | single | 1397.4 | 1544.5 | -9.5% | 19.0/20.9 | -8.8% | 1378.4/1523.4 | -9.5% | -9.5% | +10.5% |  |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=512] | 1 | single | 2296.7 | 2889.4 | -20.5% | 7.9/10.3 | -23.3% | 2288.8/2878.9 | -20.5% | -20.5% | +25.8% |  |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=512] | 8 | single | 2323.5 | 3042.6 | -23.6% | 8.3/10.8 | -23.7% | 2315.2/3031.2 | -23.6% | -23.6% | +30.9% |  |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=512] | 16 | single | 2336.1 | 3061.8 | -23.7% | 8.3/10.9 | -24.0% | 2327.9/3050.5 | -23.7% | -23.7% | +31.1% |  |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=512] | 32 | single | 2361.6 | 3079.8 | -23.3% | 8.5/10.7 | -20.1% | 2353.1/3068.7 | -23.3% | -23.3% | +30.4% |  |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=512] | 64 | single | 2596.0 | 3084.8 | -15.8% | 9.6/10.5 | -8.6% | 2586.3/3073.8 | -15.9% | -15.9% | +18.8% |  |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=512] | 128 | single | 3286.9 | 3139.2 | +4.7% | 19.0/21.0 | -9.4% | 3267.8/3118.0 | +4.8% | +4.8% | -4.5% |  |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=128] | 1 | single | 575.9 | 730.5 | -21.2% | 7.9/10.2 | -22.2% | 567.9/719.9 | -21.1% | -21.1% | +26.9% |  |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=128] | 8 | single | 580.2 | 766.3 | -24.3% | 8.3/10.5 | -21.1% | 571.9/755.5 | -24.3% | -24.3% | +32.1% |  |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=128] | 16 | single | 586.3 | 812.9 | -27.9% | 8.5/10.4 | -18.6% | 577.8/802.2 | -28.0% | -28.0% | +38.6% |  |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=128] | 32 | steady | 593.5 | 776.0 | -23.5% | 11.8/12.8 | -7.7% | 581.6/762.9 | -23.8% | -23.8% | +30.8% |  |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=128] | 64 | single | 608.5 | 784.0 | -22.4% | 23.7/25.5 | -7.1% | 584.8/758.1 | -22.9% | -22.9% | +28.8% |  |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=128] | 128 | single | 700.0 | 806.6 | -13.2% | 48.8/53.9 | -9.5% | 651.2/752.4 | -13.5% | -13.5% | +15.2% |  |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=256] | 1 | single | 1149.4 | 1453.5 | -20.9% | 7.9/10.3 | -22.9% | 1141.4/1442.8 | -20.9% | -20.9% | +26.5% |  |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=256] | 8 | single | 1159.5 | 1590.3 | -27.1% | 8.3/11.4 | -27.3% | 1151.1/1578.6 | -27.1% | -27.1% | +37.2% |  |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=256] | 16 | single | 1171.1 | 1529.7 | -23.4% | 8.5/10.4 | -18.8% | 1162.6/1519.0 | -23.5% | -23.5% | +30.6% |  |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=256] | 32 | single | 1185.4 | 1543.2 | -23.2% | 11.8/12.9 | -8.0% | 1173.6/1530.0 | -23.3% | -23.3% | +30.2% |  |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=256] | 64 | single | 1225.8 | 1549.7 | -20.9% | 23.7/25.6 | -7.5% | 1202.0/1523.7 | -21.1% | -21.1% | +26.4% |  |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=256] | 128 | single | 1487.0 | 1569.1 | -5.2% | 48.8/54.0 | -9.6% | 1438.2/1514.9 | -5.1% | -5.1% | +5.5% |  |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=512] | 1 | single | 2303.7 | 2883.6 | -20.1% | 7.9/10.4 | -23.3% | 2295.7/2872.9 | -20.1% | -20.1% | +25.2% |  |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=512] | 8 | single | 2323.5 | 3021.9 | -23.1% | 8.3/10.7 | -22.6% | 2315.2/3010.8 | -23.1% | -23.1% | +30.1% |  |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=512] | 16 | single | 2345.1 | 3031.7 | -22.6% | 8.5/10.5 | -19.2% | 2336.6/3020.8 | -22.7% | -22.7% | +29.3% |  |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=512] | 32 | single | 2397.6 | 3066.1 | -21.8% | 11.8/13.0 | -9.2% | 2385.8/3052.7 | -21.8% | -21.8% | +27.9% |  |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=512] | 64 | single | 2608.9 | 3053.0 | -14.5% | 23.7/25.8 | -8.0% | 2585.2/3026.9 | -14.6% | -14.6% | +17.0% |  |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=512] | 128 | single | 3460.8 | 3376.3 | +2.5% | 48.8/54.1 | -9.9% | 3412.0/3321.8 | +2.7% | +2.7% | -2.4% |  |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=128] | 1 | single | 575.8 | 724.4 | -20.5% | 8.0/10.2 | -21.7% | 567.8/714.0 | -20.5% | -20.5% | +25.8% |  |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=128] | 8 | single | 582.7 | 762.4 | -23.6% | 8.8/10.6 | -16.8% | 573.9/751.5 | -23.6% | -23.6% | +30.8% |  |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=128] | 16 | single | 594.2 | 770.9 | -22.9% | 16.6/17.7 | -5.9% | 577.5/752.9 | -23.3% | -23.3% | +29.7% |  |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=128] | 32 | single | 613.5 | 790.4 | -22.4% | 32.3/34.6 | -6.7% | 581.2/755.4 | -23.1% | -23.1% | +28.8% |  |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=128] | 64 | single | 693.4 | 874.6 | -20.7% | 65.2/71.5 | -8.8% | 628.2/802.8 | -21.7% | -21.7% | +26.1% |  |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=128] | 128 | single | 849.3 | 1079.6 | -21.3% | 134.1/145.7 | -7.9% | 715.1/933.6 | -23.4% | -23.4% | +27.1% |  |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=256] | 1 | single | 1148.4 | 1454.9 | -21.1% | 8.0/10.3 | -22.7% | 1140.4/1444.3 | -21.0% | -21.0% | +26.7% |  |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=256] | 8 | single | 1161.2 | 1527.5 | -24.0% | 8.8/10.7 | -17.6% | 1152.4/1516.4 | -24.0% | -24.0% | +31.5% |  |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=256] | 16 | single | 1178.5 | 1544.0 | -23.7% | 16.6/17.7 | -6.3% | 1161.9/1525.9 | -23.9% | -23.9% | +31.0% |  |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=256] | 32 | single | 1205.4 | 1556.1 | -22.5% | 32.3/34.7 | -6.9% | 1173.0/1521.0 | -22.9% | -22.9% | +29.1% |  |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=256] | 64 | single | 1380.9 | 1573.0 | -12.2% | 65.2/71.5 | -8.9% | 1315.7/1501.2 | -12.4% | -12.4% | +13.9% |  |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=256] | 128 | single | 1657.1 | 2145.3 | -22.8% | 134.1/146.0 | -8.1% | 1522.9/1998.7 | -23.8% | -23.8% | +29.5% |  |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=512] | 1 | single | 2296.3 | 2878.6 | -20.2% | 8.0/10.3 | -22.8% | 2288.3/2868.0 | -20.2% | -20.2% | +25.4% |  |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=512] | 8 | single | 2321.9 | 3017.6 | -23.1% | 8.8/10.8 | -18.3% | 2313.0/3006.4 | -23.1% | -23.1% | +30.0% |  |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=512] | 16 | single | 2351.4 | 3039.5 | -22.6% | 16.6/17.9 | -7.0% | 2334.8/3021.2 | -22.7% | -22.7% | +29.3% |  |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=512] | 32 | single | 2414.4 | 3066.7 | -21.3% | 32.3/34.9 | -7.4% | 2382.1/3031.4 | -21.4% | -21.4% | +27.0% |  |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=512] | 64 | single | 2812.6 | 3049.2 | -7.8% | 65.2/71.7 | -9.1% | 2747.4/2977.1 | -7.7% | -7.7% | +8.4% |  |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=512] | 128 | single | 3780.6 | 4627.8 | -18.3% | 134.1/146.5 | -8.4% | 3646.4/4480.9 | -18.6% | -18.6% | +22.4% |  |
| openai-community/gpt2 [max_new_tokens=128, seq_len=128] | 1 | single | 447.9 | 475.5 | -5.8% | 3.7/4.4 | -15.3% | 444.2/470.8 | -5.7% | -5.7% | +6.2% | ⚠예측기 미검증 구조 |
| openai-community/gpt2 [max_new_tokens=128, seq_len=128] | 8 | single | 450.7 | 499.4 | -9.7% | 5.0/5.8 | -14.3% | 445.7/493.2 | -9.6% | -9.6% | +10.8% | ⚠예측기 미검증 구조 |
| openai-community/gpt2 [max_new_tokens=128, seq_len=128] | 16 | single | 464.6 | 505.8 | -8.1% | 5.8/9.1 | -36.0% | 458.8/496.3 | -7.6% | -7.6% | +8.9% | ⚠예측기 미검증 구조 |
| openai-community/gpt2 [max_new_tokens=128, seq_len=128] | 32 | single | 486.6 | 510.3 | -4.6% | 10.3/17.1 | -39.7% | 476.3/492.8 | -3.4% | -3.4% | +4.9% | ⚠예측기 미검증 구조 |
| openai-community/gpt2 [max_new_tokens=128, seq_len=128] | 64 | single | 656.4 | 618.5 | +6.1% | 24.5/39.9 | -38.7% | 631.9/578.4 | +9.3% | +9.3% | -5.8% | ⚠예측기 미검증 구조 |
| openai-community/gpt2 [max_new_tokens=128, seq_len=128] | 128 | single | 910.2 | 1130.2 | -19.5% | 56.1/82.6 | -32.0% | 854.1/1047.5 | -18.5% | -18.5% | +24.2% | ⚠예측기 미검증 구조 |
| openai-community/gpt2 [max_new_tokens=128, seq_len=256] | 1 | single | 448.8 | 499.7 | -10.2% | 3.7/4.5 | -16.7% | 445.1/494.9 | -10.1% | -10.1% | +11.3% | ⚠예측기 미검증 구조 |
| openai-community/gpt2 [max_new_tokens=128, seq_len=256] | 8 | single | 453.7 | 517.1 | -12.3% | 5.9/9.2 | -35.9% | 447.7/507.5 | -11.8% | -11.8% | +14.0% | ⚠예측기 미검증 구조 |
| openai-community/gpt2 [max_new_tokens=128, seq_len=256] | 16 | single | 493.9 | 525.4 | -6.0% | 12.5/17.3 | -27.4% | 481.3/507.9 | -5.2% | -5.2% | +6.4% | ⚠예측기 미검증 구조 |
| openai-community/gpt2 [max_new_tokens=128, seq_len=256] | 32 | steady | 555.8 | 541.8 | +2.6% | 33.9/39.6 | -14.4% | 521.8/501.9 | +4.0% | +4.0% | -2.5% | ⚠예측기 미검증 구조 |
| openai-community/gpt2 [max_new_tokens=128, seq_len=256] | 64 | single | 925.5 | 943.5 | -1.9% | 68.8/82.8 | -16.8% | 856.7/860.4 | -0.4% | -0.4% | +1.9% | ⚠예측기 미검증 구조 |
| openai-community/gpt2 [max_new_tokens=128, seq_len=256] | 128 | single | 1533.1 | 1758.2 | -12.8% | 142.0/170.0 | -16.5% | 1391.0/1588.2 | -12.4% | -12.4% | +14.7% | ⚠예측기 미검증 구조 |
| openai-community/gpt2 [max_new_tokens=128, seq_len=512] | 1 | single | 2.9 | 493.0 | — | —/4.8 | — | —/487.9 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2 [max_new_tokens=128, seq_len=512] | 8 | single | 13.9 | 531.0 | — | —/17.3 | — | —/513.4 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2 [max_new_tokens=128, seq_len=512] | 16 | single | 31.0 | 527.6 | — | —/39.7 | — | —/487.5 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2 [max_new_tokens=128, seq_len=512] | 32 | single | 61.5 | 838.4 | — | —/82.2 | — | —/755.7 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2 [max_new_tokens=128, seq_len=512] | 64 | single | 127.9 | 1562.8 | — | —/168.8 | — | —/1393.7 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2 [max_new_tokens=128, seq_len=512] | 128 | single | 256.4 | 2979.9 | — | —/339.6 | — | —/2640.1 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2 [max_new_tokens=256, seq_len=128] | 1 | single | 896.5 | 973.9 | -8.0% | 3.7/4.6 | -19.7% | 892.7/969.0 | -7.9% | -7.9% | +8.6% | ⚠예측기 미검증 구조 |
| openai-community/gpt2 [max_new_tokens=256, seq_len=128] | 8 | single | 902.1 | 1015.4 | -11.2% | 5.0/5.8 | -15.2% | 897.1/1009.2 | -11.1% | -11.1% | +12.6% | ⚠예측기 미검증 구조 |
| openai-community/gpt2 [max_new_tokens=256, seq_len=128] | 16 | single | 949.9 | 1021.6 | -7.0% | 5.8/9.2 | -36.5% | 944.0/1012.1 | -6.7% | -6.7% | +7.6% | ⚠예측기 미검증 구조 |
| openai-community/gpt2 [max_new_tokens=256, seq_len=128] | 32 | single | 1012.5 | 1019.0 | -0.6% | 10.3/17.2 | -39.8% | 1002.2/1001.5 | +0.1% | +0.1% | +0.6% | ⚠예측기 미검증 구조 |
| openai-community/gpt2 [max_new_tokens=256, seq_len=128] | 64 | single | 1519.3 | 1472.3 | +3.2% | 24.5/40.2 | -39.0% | 1494.8/1431.8 | +4.4% | +4.4% | -3.1% | ⚠예측기 미검증 구조 |
| openai-community/gpt2 [max_new_tokens=256, seq_len=128] | 128 | single | 2310.2 | 2712.6 | -14.8% | 56.1/82.5 | -32.0% | 2254.1/2630.0 | -14.3% | -14.3% | +17.4% | ⚠예측기 미검증 구조 |
| openai-community/gpt2 [max_new_tokens=256, seq_len=256] | 1 | single | 898.3 | 983.9 | -8.7% | 3.7/4.6 | -18.2% | 894.5/978.9 | -8.6% | -8.6% | +9.5% | ⚠예측기 미검증 구조 |
| openai-community/gpt2 [max_new_tokens=256, seq_len=256] | 8 | single | 907.1 | 1026.1 | -11.6% | 5.9/9.2 | -35.5% | 901.2/1016.5 | -11.3% | -11.3% | +13.1% | ⚠예측기 미검증 구조 |
| openai-community/gpt2 [max_new_tokens=256, seq_len=256] | 16 | single | 1002.0 | 1021.9 | -1.9% | 12.5/17.2 | -27.3% | 989.4/1004.3 | -1.5% | -1.5% | +2.0% | ⚠예측기 미검증 구조 |
| openai-community/gpt2 [max_new_tokens=256, seq_len=256] | 32 | single | 1127.7 | 1151.8 | -2.1% | 33.9/39.7 | -14.6% | 1093.8/1111.8 | -1.6% | -1.6% | +2.1% | ⚠예측기 미검증 구조 |
| openai-community/gpt2 [max_new_tokens=256, seq_len=256] | 64 | single | 2015.1 | 2058.6 | -2.1% | 68.8/82.4 | -16.4% | 1946.3/1975.9 | -1.5% | -1.5% | +2.2% | ⚠예측기 미검증 구조 |
| openai-community/gpt2 [max_new_tokens=256, seq_len=256] | 128 | single | 3474.4 | 3862.9 | -10.1% | 142.0/168.7 | -15.8% | 3332.3/3693.9 | -9.8% | -9.8% | +11.2% | ⚠예측기 미검증 구조 |
| openai-community/gpt2 [max_new_tokens=256, seq_len=512] | 1 | single | 2.9 | 973.5 | — | —/4.8 | — | —/968.4 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2 [max_new_tokens=256, seq_len=512] | 8 | single | 13.9 | 1037.4 | — | —/17.3 | — | —/1019.7 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2 [max_new_tokens=256, seq_len=512] | 16 | single | 31.0 | 1029.6 | — | —/39.8 | — | —/989.5 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2 [max_new_tokens=256, seq_len=512] | 32 | single | 61.5 | 1741.9 | — | —/82.2 | — | —/1659.4 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2 [max_new_tokens=256, seq_len=512] | 64 | single | 127.9 | 3234.0 | — | —/169.1 | — | —/3064.5 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2 [max_new_tokens=256, seq_len=512] | 128 | single | 256.4 | 6166.7 | — | —/339.7 | — | —/5826.6 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2 [max_new_tokens=512, seq_len=128] | 1 | single | 2.2 | 1942.3 | — | —/4.7 | — | —/1937.3 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2 [max_new_tokens=512, seq_len=128] | 8 | single | 3.8 | 2013.2 | — | —/6.0 | — | —/2006.9 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2 [max_new_tokens=512, seq_len=128] | 16 | single | 6.9 | 1987.9 | — | —/9.3 | — | —/1978.2 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2 [max_new_tokens=512, seq_len=128] | 32 | single | 12.6 | 2381.1 | — | —/17.8 | — | —/2363.0 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2 [max_new_tokens=512, seq_len=128] | 64 | single | 28.6 | 4005.3 | — | —/40.6 | — | —/3964.4 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2 [max_new_tokens=512, seq_len=128] | 128 | single | 57.2 | 7515.6 | — | —/83.0 | — | —/7432.1 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2 [max_new_tokens=512, seq_len=256] | 1 | single | 2.4 | 1962.2 | — | —/4.7 | — | —/1957.1 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2 [max_new_tokens=512, seq_len=256] | 8 | single | 7.1 | 2045.2 | — | —/9.3 | — | —/2035.5 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2 [max_new_tokens=512, seq_len=256] | 16 | single | 13.1 | 2014.6 | — | —/17.3 | — | —/1996.9 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2 [max_new_tokens=512, seq_len=256] | 32 | single | 29.3 | 2820.8 | — | —/40.3 | — | —/2780.1 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2 [max_new_tokens=512, seq_len=256] | 64 | single | 58.6 | 5147.9 | — | —/82.6 | — | —/5064.8 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2 [max_new_tokens=512, seq_len=256] | 128 | single | 121.9 | 9744.6 | — | —/169.4 | — | —/9574.6 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2 [max_new_tokens=512, seq_len=512] | 1 | single | 2.9 | 1945.2 | — | —/4.9 | — | —/1940.0 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2 [max_new_tokens=512, seq_len=512] | 8 | single | 13.9 | 2046.5 | — | —/17.5 | — | —/2028.6 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2 [max_new_tokens=512, seq_len=512] | 16 | single | 31.0 | 2242.9 | — | —/40.0 | — | —/2202.6 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2 [max_new_tokens=512, seq_len=512] | 32 | single | 61.5 | 3993.0 | — | —/82.9 | — | —/3909.7 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2 [max_new_tokens=512, seq_len=512] | 64 | single | 127.9 | 7419.7 | — | —/169.6 | — | —/7249.6 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2 [max_new_tokens=512, seq_len=512] | 128 | single | 256.4 | 14182.0 | — | —/341.9 | — | —/13839.5 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=128] | 1 | single | 748.0 | 826.1 | -9.5% | 6.6/7.0 | -6.0% | 741.4/818.8 | -9.4% | -9.4% | +10.4% | ⚠예측기 미검증 구조 |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=128] | 8 | single | 824.2 | 874.4 | -5.7% | 7.6/11.4 | -33.2% | 816.6/862.6 | -5.3% | -5.3% | +6.1% | ⚠예측기 미검증 구조 |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=128] | 16 | single | 892.1 | 889.7 | +0.3% | 8.8/19.4 | -54.3% | 883.2/870.0 | +1.5% | +1.5% | -0.3% | ⚠예측기 미검증 구조 |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=128] | 32 | single | 1011.8 | 921.7 | +9.8% | 24.8/42.0 | -41.0% | 987.0/879.2 | +12.3% | +12.3% | -8.9% | ⚠예측기 미검증 구조 |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=128] | 64 | single | 1322.1 | 1564.5 | -15.5% | 61.5/98.9 | -37.8% | 1260.6/1465.3 | -14.0% | -14.0% | +18.3% | ⚠예측기 미검증 구조 |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=128] | 128 | single | 2313.0 | 2841.7 | -18.6% | 138.8/202.0 | -31.3% | 2174.1/2639.3 | -17.6% | -17.6% | +22.9% | ⚠예측기 미검증 구조 |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=256] | 1 | single | 744.3 | 868.3 | -14.3% | 6.6/7.2 | -7.8% | 737.7/860.8 | -14.3% | -14.3% | +16.7% | ⚠예측기 미검증 구조 |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=256] | 8 | single | 855.1 | 905.9 | -5.6% | 10.9/19.5 | -44.0% | 844.1/886.0 | -4.7% | -4.7% | +5.9% | ⚠예측기 미검증 구조 |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=256] | 16 | single | 919.4 | 910.2 | +1.0% | 32.9/41.6 | -20.9% | 886.4/868.1 | +2.1% | +2.1% | -1.0% | ⚠예측기 미검증 구조 |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=256] | 32 | steady | 1282.5 | 1312.3 | -2.3% | 83.3/99.2 | -16.0% | 1199.2/1212.8 | -1.1% | -1.1% | +2.3% | ⚠예측기 미검증 구조 |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=256] | 64 | single | 2153.0 | 2399.4 | -10.3% | 173.0/203.3 | -14.9% | 1979.9/2195.8 | -9.8% | -9.8% | +11.4% | ⚠예측기 미검증 구조 |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=256] | 128 | single | 3897.7 | 4478.4 | -13.0% | 352.4/411.0 | -14.3% | 3545.2/4066.7 | -12.8% | -12.8% | +14.9% | ⚠예측기 미검증 구조 |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=512] | 1 | single | 6.9 | 845.4 | — | —/7.5 | — | —/837.7 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=512] | 8 | single | 42.2 | 899.8 | — | —/42.1 | — | —/857.4 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=512] | 16 | single | 95.8 | 1174.7 | — | —/98.9 | — | —/1075.4 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=512] | 32 | single | 186.2 | 2148.8 | — | —/202.7 | — | —/1945.9 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=512] | 64 | single | 381.9 | 4019.4 | — | —/411.0 | — | —/3608.0 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=512] | 128 | single | 762.8 | 7711.2 | — | —/826.8 | — | —/6883.9 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=128] | 1 | single | 1494.6 | 1683.2 | -11.2% | 6.6/7.1 | -7.8% | 1488.0/1675.7 | -11.2% | -11.2% | +12.6% | ⚠예측기 미검증 구조 |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=128] | 8 | single | 1678.6 | 1767.9 | -5.1% | 7.6/11.4 | -33.7% | 1671.0/1756.1 | -4.8% | -4.8% | +5.3% | ⚠예측기 미검증 구조 |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=128] | 16 | single | 1789.5 | 1766.5 | +1.3% | 8.8/19.4 | -54.5% | 1780.7/1746.6 | +1.9% | +1.9% | -1.3% | ⚠예측기 미검증 구조 |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=128] | 32 | single | 2221.7 | 2137.5 | +3.9% | 24.8/42.5 | -41.6% | 2196.8/2094.7 | +4.9% | +4.9% | -3.8% | ⚠예측기 미검증 구조 |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=128] | 64 | single | 3317.0 | 3756.4 | -11.7% | 61.5/99.0 | -37.8% | 3255.4/3657.0 | -11.0% | -11.0% | +13.2% | ⚠예측기 미검증 구조 |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=128] | 128 | single | 5880.7 | 6924.0 | -15.1% | 138.8/202.3 | -31.4% | 5741.9/6721.2 | -14.6% | -14.6% | +17.7% | ⚠예측기 미검증 구조 |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=256] | 1 | single | 1487.3 | 1709.6 | -13.0% | 6.6/7.1 | -7.0% | 1480.7/1702.0 | -13.0% | -13.0% | +14.9% | ⚠예측기 미검증 구조 |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=256] | 8 | single | 1737.4 | 1832.9 | -5.2% | 10.9/19.7 | -44.6% | 1726.5/1812.9 | -4.8% | -4.8% | +5.5% | ⚠예측기 미검증 구조 |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=256] | 16 | single | 1820.2 | 1798.5 | +1.2% | 32.9/41.7 | -21.1% | 1787.3/1756.4 | +1.8% | +1.8% | -1.2% | ⚠예측기 미검증 구조 |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=256] | 32 | single | 2707.6 | 2899.2 | -6.6% | 83.3/99.1 | -15.9% | 2624.3/2799.8 | -6.3% | -6.3% | +7.1% | ⚠예측기 미검증 구조 |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=256] | 64 | single | 4874.3 | 5296.5 | -8.0% | 173.0/202.1 | -14.4% | 4701.2/5093.9 | -7.7% | -7.7% | +8.7% | ⚠예측기 미검증 구조 |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=256] | 128 | single | 8847.2 | 9982.1 | -11.4% | 352.4/409.8 | -14.0% | 8494.7/9571.6 | -11.3% | -11.3% | +12.8% | ⚠예측기 미검증 구조 |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=512] | 1 | single | 6.9 | 1705.7 | — | —/7.5 | — | —/1697.6 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=512] | 8 | single | 42.2 | 1774.3 | — | —/42.2 | — | —/1731.7 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=512] | 16 | single | 95.8 | 2456.8 | — | —/99.5 | — | —/2356.8 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=512] | 32 | single | 186.2 | 4488.3 | — | —/203.2 | — | —/4284.7 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=512] | 64 | single | 381.9 | 8394.4 | — | —/412.3 | — | —/7981.5 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=512] | 128 | single | 762.8 | 16088.0 | — | —/827.8 | — | —/15259.2 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=128] | 1 | single | 4.9 | 3407.9 | — | —/7.3 | — | —/3400.2 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=128] | 8 | single | 11.1 | 3514.0 | — | —/11.6 | — | —/3502.1 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=128] | 16 | single | 19.0 | 3748.5 | — | —/19.9 | — | —/3728.1 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=128] | 32 | single | 39.0 | 5718.2 | — | —/42.5 | — | —/5675.2 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=128] | 64 | single | 89.3 | 10354.4 | — | —/99.5 | — | —/10254.4 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=128] | 128 | single | 174.4 | 19456.6 | — | —/203.3 | — | —/19252.6 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=256] | 1 | single | 5.1 | 3426.4 | — | —/7.3 | — | —/3418.6 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=256] | 8 | single | 19.4 | 3474.1 | — | —/19.7 | — | —/3453.9 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=256] | 16 | single | 40.3 | 4152.5 | — | —/42.5 | — | —/4109.5 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=256] | 32 | single | 91.4 | 7209.9 | — | —/99.6 | — | —/7109.8 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=256] | 64 | single | 178.6 | 13355.7 | — | —/202.9 | — | —/13152.2 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=256] | 128 | single | 365.6 | 25351.3 | — | —/411.0 | — | —/24939.4 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=512] | 1 | single | 6.9 | 3401.0 | — | —/7.6 | — | —/3393.0 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=512] | 8 | single | 42.2 | 3551.8 | — | —/42.3 | — | —/3509.1 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=512] | 16 | single | 95.8 | 5588.4 | — | —/100.0 | — | —/5488.2 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=512] | 32 | single | 186.2 | 10280.7 | — | —/204.3 | — | —/10075.7 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=512] | 64 | single | 381.9 | 19286.1 | — | —/413.3 | — | —/18871.8 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=512] | 128 | single | 762.8 | 37093.3 | — | —/828.8 | — | —/36263.3 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=128] | 1 | single | 1794.7 | 1610.8 | +11.4% | 13.2/12.5 | +5.9% | 1781.5/1597.8 | +11.5% | +11.5% | -10.2% | ⚠예측기 미검증 구조 |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=128] | 8 | single | 1793.1 | 1652.2 | +8.5% | 14.1/35.8 | -60.7% | 1779.0/1616.0 | +10.1% | +10.1% | -7.9% | ⚠예측기 미검증 구조 |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=128] | 16 | single | 1909.7 | 2002.7 | -4.6% | 37.3/70.9 | -47.4% | 1872.4/1931.3 | -3.0% | -3.0% | +4.9% | ⚠예측기 미검증 구조 |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=128] | 32 | single | 2376.0 | 2874.7 | -17.3% | 87.2/173.3 | -49.7% | 2288.8/2700.6 | -15.3% | -15.3% | +21.0% | ⚠예측기 미검증 구조 |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=128] | 64 | single | 3615.2 | 4911.9 | -26.4% | 204.4/362.9 | -43.7% | 3410.7/4548.4 | -25.0% | -25.0% | +35.9% | ⚠예측기 미검증 구조 |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=128] | 128 | single | 7197.7 | 8898.7 | -19.1% | 427.0/741.0 | -42.4% | 6770.7/8156.3 | -17.0% | -17.0% | +23.6% | ⚠예측기 미검증 구조 |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=256] | 1 | single | 1785.3 | 1682.3 | +6.1% | 13.0/13.0 | +0.6% | 1772.2/1668.8 | +6.2% | +6.2% | -5.8% | ⚠예측기 미검증 구조 |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=256] | 8 | single | 1807.2 | 1765.3 | +2.4% | 46.0/71.3 | -35.5% | 1761.2/1693.6 | +4.0% | +4.0% | -2.3% | ⚠예측기 미검증 구조 |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=256] | 16 | single | 2161.1 | 2630.9 | -17.9% | 126.3/173.2 | -27.1% | 2034.8/2456.7 | -17.2% | -17.2% | +21.7% | ⚠예측기 미검증 구조 |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=256] | 32 | steady | 3598.4 | 4156.2 | -13.4% | 258.9/363.8 | -28.9% | 3339.5/3792.2 | -11.9% | -11.9% | +15.5% | ⚠예측기 미검증 구조 |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=256] | 64 | single | 6209.0 | 7486.9 | -17.1% | 532.3/742.5 | -28.3% | 5676.7/6743.7 | -15.8% | -15.8% | +20.6% | ⚠예측기 미검증 구조 |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=512] | 1 | single | 23.1 | 1643.2 | — | —/20.6 | — | —/1622.2 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=512] | 8 | single | 176.4 | 2406.0 | — | —/172.6 | — | —/2233.2 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=512] | 16 | single | 340.8 | 3962.3 | — | —/364.3 | — | —/3597.5 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=512] | 32 | single | 692.0 | 6734.1 | — | —/745.0 | — | —/5988.6 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=128] | 1 | single | 3591.3 | 3266.0 | +10.0% | 13.2/12.7 | +4.5% | 3578.1/3252.9 | +10.0% | +10.0% | -9.1% | ⚠예측기 미검증 구조 |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=128] | 8 | single | 3578.5 | 3363.2 | +6.4% | 14.1/35.9 | -60.8% | 3564.4/3326.9 | +7.1% | +7.1% | -6.0% | ⚠예측기 미검증 구조 |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=128] | 16 | single | 3965.5 | 4461.6 | -11.1% | 37.3/72.3 | -48.4% | 3928.2/4388.8 | -10.5% | -10.5% | +12.5% | ⚠예측기 미검증 구조 |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=128] | 32 | single | 5742.6 | 6690.1 | -14.2% | 87.2/173.8 | -49.9% | 5655.4/6515.8 | -13.2% | -13.2% | +16.5% | ⚠예측기 미검증 구조 |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=128] | 64 | single | 9327.6 | 11702.1 | -20.3% | 204.4/362.8 | -43.7% | 9123.2/11338.6 | -19.5% | -19.5% | +25.5% | ⚠예측기 미검증 구조 |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=256] | 1 | single | 3572.9 | 3310.1 | +7.9% | 13.0/13.0 | +0.4% | 3559.8/3296.6 | +8.0% | +8.0% | -7.4% | ⚠예측기 미검증 구조 |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=256] | 8 | single | 3575.0 | 3727.3 | -4.1% | 46.0/71.2 | -35.4% | 3528.9/3655.6 | -3.5% | -3.5% | +4.3% | ⚠예측기 미검증 구조 |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=256] | 16 | single | 4384.3 | 5670.9 | -22.7% | 126.3/173.5 | -27.2% | 4258.1/5496.7 | -22.5% | -22.5% | +29.3% | ⚠예측기 미검증 구조 |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=256] | 32 | single | 8027.3 | 9068.3 | -11.5% | 258.9/363.4 | -28.8% | 7768.4/8704.4 | -10.8% | -10.8% | +13.0% | ⚠예측기 미검증 구조 |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=256] | 64 | single | 14205.3 | 16507.0 | -13.9% | 532.3/741.4 | -28.2% | 13672.9/15764.9 | -13.3% | -13.3% | +16.2% | ⚠예측기 미검증 구조 |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=512] | 1 | single | 23.1 | 3304.5 | — | —/20.7 | — | —/3283.4 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=512] | 8 | single | 176.4 | 4954.2 | — | —/174.3 | — | —/4779.5 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=512] | 16 | single | 340.8 | 8182.2 | — | —/364.8 | — | —/7816.9 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=512] | 32 | single | 692.0 | 13902.1 | — | —/745.7 | — | —/13155.7 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=128] | 1 | single | 11.7 | 6620.1 | — | —/12.8 | — | —/6606.7 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=128] | 8 | single | 38.6 | 7578.5 | — | —/36.2 | — | —/7541.7 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=128] | 16 | single | 75.5 | 11160.4 | — | —/73.1 | — | —/11086.7 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=128] | 32 | single | 166.5 | 17684.9 | — | —/174.0 | — | —/17509.9 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=128] | 64 | single | 321.3 | 32063.4 | — | —/364.2 | — | —/31697.0 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=256] | 1 | single | 13.9 | 6678.7 | — | —/13.1 | — | —/6664.9 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=256] | 8 | single | 76.9 | 8523.2 | — | —/72.7 | — | —/8449.9 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=256] | 16 | single | 170.4 | 13548.4 | — | —/174.2 | — | —/13373.7 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=256] | 32 | single | 327.3 | 22344.5 | — | —/364.7 | — | —/21978.7 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=512] | 1 | single | 23.1 | 6759.4 | — | —/20.8 | — | —/6738.0 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=512] | 8 | single | 176.4 | 10914.9 | — | —/175.2 | — | —/10739.1 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=512] | 16 | single | 340.8 | 18434.8 | — | —/365.5 | — | —/18068.5 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=512] | 32 | single | 692.0 | 31680.2 | — | —/746.2 | — | —/30933.2 | — | — | — | 제외: prefill_fallback |

### 6.2 generate — 모델별 평균 절대오차 (범위), 배치 1 과 배치 8 이상

| model | 구분 | n | 요청 지연 | prefill | decode(토큰당 TPOT) |
|---|---|---|---|---|---|
| Qwen/Qwen2-1.5B | 배치 1 | 9 | 18.7% (16.1~21.8) | 9.6% (6.2~13.3) | 18.8% (16.1~21.9) |
| Qwen/Qwen2-1.5B | 배치 ≥ 8 | 45 | 18.1% (3.5~35.1) | 5.7% (0.1~16.2) | 19.5% (3.5~37.5) |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 | 배치 1 | 9 | 19.8% (17.5~22.5) | 15.8% (10.4~22.9) | 19.8% (17.4~22.6) |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 | 배치 ≥ 8 | 45 | 21.7% (1.8~41.9) | 24.5% (0.4~61.6) | 23.5% (0.9~45.1) |
| facebook/opt-125m | 배치 1 | 9 | 11.9% (11.4~12.8) | 19.0% (8.7~26.7) | 11.9% (11.4~12.7) |
| facebook/opt-125m | 배치 ≥ 8 | 45 | 12.1% (1.0~27.7) | 10.9% (7.5~16.8) | 12.6% (0.7~30.2) |
| google-t5/t5-3b | 배치 1 | 9 | 4.0% (2.7~4.9) | 17.6% (5.1~24.2) | 3.9% (2.6~4.9) |
| google-t5/t5-3b | 배치 ≥ 8 | 33 | 17.6% (0.2~51.7) | 12.5% (0.7~21.4) | 18.1% (0.1~56.4) |
| google-t5/t5-base | 배치 1 | 9 | 10.5% (8.9~12.5) | 13.0% (10.4~15.6) | 10.5% (8.9~12.4) |
| google-t5/t5-base | 배치 ≥ 8 | 45 | 11.4% (0.3~39.1) | 6.6% (1.6~11.7) | 11.7% (0.2~44.5) |
| google-t5/t5-small | 배치 1 | 9 | 20.5% (20.0~21.2) | 22.6% (21.7~23.3) | 20.5% (20.0~21.1) |
| google-t5/t5-small | 배치 ≥ 8 | 45 | 20.2% (2.5~28.8) | 13.2% (5.8~27.3) | 20.4% (2.7~28.8) |
| openai-community/gpt2 | 배치 1 | 4 | 8.2% (5.8~10.2) | 17.5% (15.3~19.7) | 8.1% (5.7~10.1) |
| openai-community/gpt2 | 배치 ≥ 8 | 20 | 7.4% (0.6~19.5) | 27.2% (14.3~39.8) | 7.2% (0.1~18.5) |
| openai-community/gpt2-medium | 배치 1 | 4 | 12.0% (9.5~14.3) | 7.1% (6.0~7.8) | 12.0% (9.4~14.3) |
| openai-community/gpt2-medium | 배치 ≥ 8 | 20 | 7.6% (0.3~18.6) | 30.8% (14.0~54.5) | 7.5% (1.1~17.6) |
| openai-community/gpt2-xl | 배치 1 | 4 | 8.9% (6.1~11.4) | 2.9% (0.4~5.9) | 8.9% (6.2~11.5) |
| openai-community/gpt2-xl | 배치 ≥ 8 | 17 | 13.6% (2.4~26.4) | 40.3% (27.1~60.8) | 12.9% (3.0~25.0) |

### 6.3 오차가 어디서 나나 — prefill vs decode (부호 있는 오차의 중앙값)

| model | n | prefill 오차 중앙값 | decode 오차 중앙값 | 더 큰 쪽 |
|---|---|---|---|---|
| Qwen/Qwen2-1.5B | 54 | +2.7% | +16.0% | decode |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 | 54 | +17.6% | +11.8% | prefill |
| facebook/opt-125m | 54 | -11.1% | -7.0% | prefill |
| google-t5/t5-3b | 42 | -13.3% | -4.6% | prefill |
| google-t5/t5-base | 54 | -6.7% | -10.3% | decode |
| google-t5/t5-small | 54 | -13.4% | -22.8% | decode |
| openai-community/gpt2 | 24 | -23.5% | -7.1% | prefill |
| openai-community/gpt2-medium | 24 | -26.2% | -7.0% | prefill |
| openai-community/gpt2-xl | 21 | -35.4% | -10.8% | prefill |

→ 예측기 담당에게 넘길 근거다. 부호가 +면 예측이 실측보다 크다 (과대 예측).

### 6.4 이미지 — 해상도별 처리량 오차 (예측 vs A)

| model | 해상도 | n | 평균 절대오차 (범위) | 비고 |
|---|---|---|---|---|
| microsoft/resnet-18 | 128 | 6 | 41.0% (13.7~70.5) | 224 외 해상도는 예측기 미검증 구간 (예측기는 경고만 낸다) |
| microsoft/resnet-18 | 224 | 6 | 32.9% (14.9~66.7) |  |
| microsoft/resnet-18 | 256 | 6 | 29.5% (15.8~65.0) | 224 외 해상도는 예측기 미검증 구간 (예측기는 경고만 낸다) |
| microsoft/resnet-18 | 512 | 6 | 33.0% (24.9~53.7) | 224 외 해상도는 예측기 미검증 구간 (예측기는 경고만 낸다) |
| microsoft/resnet-50 | 128 | 6 | 53.8% (24.2~81.1) | 224 외 해상도는 예측기 미검증 구간 (예측기는 경고만 낸다) |
| microsoft/resnet-50 | 224 | 6 | 41.9% (27.2~72.6) |  |
| microsoft/resnet-50 | 256 | 6 | 38.4% (20.9~76.3) | 224 외 해상도는 예측기 미검증 구간 (예측기는 경고만 낸다) |
| microsoft/resnet-50 | 512 | 6 | 39.1% (32.7~64.5) | 224 외 해상도는 예측기 미검증 구간 (예측기는 경고만 낸다) |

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
- openai-community/gpt2-medium [max_new_tokens=128, seq_len=512] b128: prefill_fallback
- openai-community/gpt2-medium [max_new_tokens=256, seq_len=512] b1: prefill_fallback
- openai-community/gpt2-medium [max_new_tokens=256, seq_len=512] b8: prefill_fallback
- openai-community/gpt2-medium [max_new_tokens=256, seq_len=512] b16: prefill_fallback
- openai-community/gpt2-medium [max_new_tokens=256, seq_len=512] b32: prefill_fallback
- openai-community/gpt2-medium [max_new_tokens=256, seq_len=512] b64: prefill_fallback
- openai-community/gpt2-medium [max_new_tokens=256, seq_len=512] b128: prefill_fallback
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
- openai-community/gpt2-medium [max_new_tokens=512, seq_len=512] b128: prefill_fallback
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
- openai-community/gpt2-xl [max_new_tokens=512, seq_len=128] b64: prefill_fallback
- openai-community/gpt2-xl [max_new_tokens=512, seq_len=256] b1: prefill_fallback
- openai-community/gpt2-xl [max_new_tokens=512, seq_len=256] b8: prefill_fallback
- openai-community/gpt2-xl [max_new_tokens=512, seq_len=256] b16: prefill_fallback
- openai-community/gpt2-xl [max_new_tokens=512, seq_len=256] b32: prefill_fallback
- openai-community/gpt2-xl [max_new_tokens=512, seq_len=512] b1: prefill_fallback
- openai-community/gpt2-xl [max_new_tokens=512, seq_len=512] b8: prefill_fallback
- openai-community/gpt2-xl [max_new_tokens=512, seq_len=512] b16: prefill_fallback
- openai-community/gpt2-xl [max_new_tokens=512, seq_len=512] b32: prefill_fallback
- 실측 `oom` 행 16개 (대조 대상 아님): google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=256] b128, google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=512] b64, google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=128] b128, google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=256] b128, google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=512] b64, google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=128] b128, google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=256] b64, google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=512] b64, openai-community/gpt2-xl [max_new_tokens=128, seq_len=256] b128, openai-community/gpt2-xl [max_new_tokens=128, seq_len=512] b64, openai-community/gpt2-xl [max_new_tokens=256, seq_len=128] b128, openai-community/gpt2-xl [max_new_tokens=256, seq_len=256] b128, openai-community/gpt2-xl [max_new_tokens=256, seq_len=512] b64, openai-community/gpt2-xl [max_new_tokens=512, seq_len=128] b128, openai-community/gpt2-xl [max_new_tokens=512, seq_len=256] b64, openai-community/gpt2-xl [max_new_tokens=512, seq_len=512] b64
- 실측 `skipped_oom` 행 8개 (대조 대상 아님): google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=512] b128, google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=512] b128, google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=256] b128, google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=512] b128, openai-community/gpt2-xl [max_new_tokens=128, seq_len=512] b128, openai-community/gpt2-xl [max_new_tokens=256, seq_len=512] b128, openai-community/gpt2-xl [max_new_tokens=512, seq_len=256] b128, openai-community/gpt2-xl [max_new_tokens=512, seq_len=512] b128

