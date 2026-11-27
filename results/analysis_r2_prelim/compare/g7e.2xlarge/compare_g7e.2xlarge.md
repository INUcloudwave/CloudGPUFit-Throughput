# 예측 처리량 vs 실측 처리량 — 예측 타깃 g7e.2xlarge (NVIDIA RTX PRO 6000 Blackwell Server Edition) / 실측 g7e.2xlarge (NVIDIA RTX PRO 6000 Blackwell Server Edition)

> 처리량 정의: 초당 처리 건수(rps) = batch ÷ 1회 forward 벽시계 시간 (H2D·D2H 포함).  
> 한 건 = 입력 1개 (이미지 1장 / 128토큰 문장 1개 / 오디오 2초). 토큰/초가 아니며, 디코딩(generate)은 포함하지 않는다.  
> 오차율 = |예측 − 실측| ÷ 실측. 실측 = 평형 지속 처리량 C (thermal_mode=warm, 평형 판정 통과).  
> 오차율은 예측기 출력과 실제 인스턴스 실측의 차이이며, 예측기 내부 ML 모델의 학습 오차가 아니다.

측정: 2026-11-16T17:34:45.728461+00:00, torch 2.7.1+cu128, driver 595.112.07
실측 행 564개 (ok 564 / oom 0 / error 0 / dry_run 0), 예측 성공 540개
중복으로 버린 실측 행: 0

## 1. 처리량 ★
| model | batch | n | 예측 P | A 중앙값 | C 중앙값 | C 평균 ± 표준편차 | C CV | P/C | 오차율(%) | 평형 판정 |
|---|---|---|---|---|---|---|---|---|---|---|
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=128] | 1 | 1 | 0.56 | 0.60 | — | — | - | — | — | - |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=128] | 8 | 1 | 4.30 | 4.66 | — | — | - | — | — | - |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=128] | 16 | 1 | 8.56 | 9.37 | — | — | - | — | — | - |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=128] | 32 | 1 | 17.24 | 18.40 | — | — | - | — | — | - |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=128] | 64 | 1 | 33.37 | 35.94 | — | — | - | — | — | - |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=128] | 128 | 1 | 59.57 | 59.90 | — | — | - | — | — | - |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=256] | 1 | 1 | 0.56 | 0.61 | — | — | - | — | — | - |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=256] | 8 | 1 | 4.31 | 4.64 | — | — | - | — | — | - |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=256] | 16 | 1 | 8.52 | 9.09 | — | — | - | — | — | - |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=256] | 32 | 1 | 16.82 | 17.92 | 17.90 | 17.90 ± - | - | 0.939 | 6.1 | 통과 |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=256] | 64 | 1 | 31.07 | 34.67 | — | — | - | — | — | - |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=256] | 128 | 1 | 48.51 | 42.13 | — | — | - | — | — | - |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=512] | 1 | 1 | 0.57 | 0.61 | — | — | - | — | — | - |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=512] | 8 | 1 | 4.37 | 4.65 | — | — | - | — | — | - |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=512] | 16 | 1 | 8.45 | 8.98 | — | — | - | — | — | - |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=512] | 32 | 1 | 15.64 | 17.69 | — | — | - | — | — | - |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=512] | 64 | 1 | 26.16 | 24.43 | — | — | - | — | — | - |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=512] | 128 | 1 | 34.49 | 26.39 | — | — | - | — | — | - |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=128] | 1 | 1 | 0.28 | 0.30 | — | — | - | — | — | - |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=128] | 8 | 1 | 2.16 | 2.35 | — | — | - | — | — | - |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=128] | 16 | 1 | 4.31 | 4.71 | — | — | - | — | — | - |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=128] | 32 | 1 | 8.70 | 9.30 | — | — | - | — | — | - |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=128] | 64 | 1 | 16.92 | 18.51 | — | — | - | — | — | - |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=128] | 128 | 1 | 29.26 | 26.82 | — | — | - | — | — | - |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=256] | 1 | 1 | 0.28 | 0.30 | — | — | - | — | — | - |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=256] | 8 | 1 | 2.17 | 2.34 | — | — | - | — | — | - |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=256] | 16 | 1 | 4.32 | 4.62 | — | — | - | — | — | - |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=256] | 32 | 1 | 8.59 | 9.26 | — | — | - | — | — | - |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=256] | 64 | 1 | 16.22 | 17.21 | — | — | - | — | — | - |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=256] | 128 | 1 | 24.98 | 19.92 | — | — | - | — | — | - |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=512] | 1 | 1 | 0.28 | 0.30 | — | — | - | — | — | - |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=512] | 8 | 1 | 2.21 | 2.34 | — | — | - | — | — | - |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=512] | 16 | 1 | 4.32 | 4.55 | — | — | - | — | — | - |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=512] | 32 | 1 | 8.11 | 9.16 | — | — | - | — | — | - |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=512] | 64 | 1 | 13.85 | 12.26 | — | — | - | — | — | - |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=512] | 128 | 1 | 18.69 | 13.30 | — | — | - | — | — | - |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=128] | 1 | 1 | 0.14 | 0.15 | — | — | - | — | — | - |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=128] | 8 | 1 | 1.09 | 1.17 | — | — | - | — | — | - |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=128] | 16 | 1 | 2.17 | 2.35 | — | — | - | — | — | - |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=128] | 32 | 1 | 4.35 | 4.71 | — | — | - | — | — | - |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=128] | 64 | 1 | 8.36 | 8.46 | — | — | - | — | — | - |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=128] | 128 | 1 | 13.27 | 10.43 | — | — | - | — | — | - |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=256] | 1 | 1 | 0.14 | 0.15 | — | — | - | — | — | - |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=256] | 8 | 1 | 1.09 | 1.17 | — | — | - | — | — | - |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=256] | 16 | 1 | 2.17 | 2.32 | — | — | - | — | — | - |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=256] | 32 | 1 | 4.27 | 4.73 | — | — | - | — | — | - |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=256] | 64 | 1 | 7.89 | 7.48 | — | — | - | — | — | - |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=256] | 128 | 1 | 11.58 | 8.37 | — | — | - | — | — | - |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=512] | 1 | 1 | 0.14 | 0.15 | — | — | - | — | — | - |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=512] | 8 | 1 | 1.11 | 1.17 | — | — | - | — | — | - |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=512] | 16 | 1 | 2.18 | 2.28 | — | — | - | — | — | - |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=512] | 32 | 1 | 4.03 | 4.49 | — | — | - | — | — | - |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=512] | 64 | 1 | 6.72 | 5.55 | — | — | - | — | — | - |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=512] | 128 | 1 | 9.03 | 6.04 | — | — | - | — | — | - |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=128] | 1 | 1 | 0.70 | 0.79 | — | — | - | — | — | - |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=128] | 8 | 1 | 5.52 | 6.05 | — | — | - | — | — | - |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=128] | 16 | 1 | 11.04 | 12.06 | — | — | - | — | — | - |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=128] | 32 | 1 | 21.47 | 23.25 | — | — | - | — | — | - |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=128] | 64 | 1 | 42.25 | 47.10 | — | — | - | — | — | - |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=128] | 128 | 1 | 73.20 | 74.83 | — | — | - | — | — | - |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=256] | 1 | 1 | 0.70 | 0.78 | — | — | - | — | — | - |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=256] | 8 | 1 | 5.45 | 6.08 | — | — | - | — | — | - |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=256] | 16 | 1 | 10.89 | 11.96 | — | — | - | — | — | - |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=256] | 32 | 1 | 20.88 | 22.93 | 22.77 | 22.77 ± - | - | 0.917 | 8.3 | 통과 |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=256] | 64 | 1 | 38.39 | 42.87 | — | — | - | — | — | - |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=256] | 128 | 1 | 57.22 | 49.81 | — | — | - | — | — | - |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=512] | 1 | 1 | 0.71 | 0.78 | — | — | - | — | — | - |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=512] | 8 | 1 | 5.36 | 6.00 | — | — | - | — | — | - |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=512] | 16 | 1 | 10.54 | 11.68 | — | — | - | — | — | - |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=512] | 32 | 1 | 19.12 | 22.45 | — | — | - | — | — | - |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=512] | 64 | 1 | 30.56 | 27.26 | — | — | - | — | — | - |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=512] | 128 | 1 | 37.88 | 30.18 | — | — | - | — | — | - |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=128] | 1 | 1 | 0.35 | 0.39 | — | — | - | — | — | - |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=128] | 8 | 1 | 2.75 | 3.06 | — | — | - | — | — | - |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=128] | 16 | 1 | 5.54 | 6.07 | — | — | - | — | — | - |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=128] | 32 | 1 | 10.86 | 11.83 | — | — | - | — | — | - |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=128] | 64 | 1 | 21.34 | 23.70 | — | — | - | — | — | - |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=128] | 128 | 1 | 35.50 | 32.15 | — | — | - | — | — | - |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=256] | 1 | 1 | 0.35 | 0.39 | — | — | - | — | — | - |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=256] | 8 | 1 | 2.72 | 3.04 | — | — | - | — | — | - |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=256] | 16 | 1 | 5.51 | 6.00 | — | — | - | — | — | - |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=256] | 32 | 1 | 10.75 | 11.72 | — | — | - | — | — | - |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=256] | 64 | 1 | 20.09 | 20.04 | — | — | - | — | — | - |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=256] | 128 | 1 | 29.33 | 23.12 | — | — | - | — | — | - |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=512] | 1 | 1 | 0.36 | 0.39 | — | — | - | — | — | - |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=512] | 8 | 1 | 2.72 | 3.04 | — | — | - | — | — | - |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=512] | 16 | 1 | 5.43 | 6.01 | — | — | - | — | — | - |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=512] | 32 | 1 | 10.06 | 11.43 | — | — | - | — | — | - |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=512] | 64 | 1 | 16.43 | 13.49 | — | — | - | — | — | - |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=512] | 128 | 1 | 20.82 | 14.97 | — | — | - | — | — | - |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=128] | 1 | 1 | 0.17 | 0.19 | — | — | - | — | — | - |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=128] | 8 | 1 | 1.37 | 1.51 | — | — | - | — | — | - |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=128] | 16 | 1 | 2.78 | 3.01 | — | — | - | — | — | - |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=128] | 32 | 1 | 5.46 | 5.98 | — | — | - | — | — | - |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=128] | 64 | 1 | 10.42 | 9.89 | — | — | - | — | — | - |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=128] | 128 | 1 | 15.68 | 12.07 | — | — | - | — | — | - |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=256] | 1 | 1 | 0.17 | 0.20 | — | — | - | — | — | - |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=256] | 8 | 1 | 1.36 | 1.53 | — | — | - | — | — | - |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=256] | 16 | 1 | 2.76 | 3.05 | — | — | - | — | — | - |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=256] | 32 | 1 | 5.36 | 5.97 | — | — | - | — | — | - |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=256] | 64 | 1 | 9.68 | 8.38 | — | — | - | — | — | - |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=256] | 128 | 1 | 13.38 | 9.48 | — | — | - | — | — | - |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=512] | 1 | 1 | 0.18 | 0.19 | — | — | - | — | — | - |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=512] | 8 | 1 | 1.37 | 1.50 | — | — | - | — | — | - |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=512] | 16 | 1 | 2.74 | 3.02 | — | — | - | — | — | - |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=512] | 32 | 1 | 5.02 | 5.24 | — | — | - | — | — | - |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=512] | 64 | 1 | 7.96 | 6.06 | — | — | - | — | — | - |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=512] | 128 | 1 | 10.08 | 6.68 | — | — | - | — | — | - |
| facebook/opt-125m [max_new_tokens=128, seq_len=128] | 1 | 1 | 2.46 | 2.04 | — | — | - | — | — | - |
| facebook/opt-125m [max_new_tokens=128, seq_len=128] | 8 | 1 | 19.03 | 16.08 | — | — | - | — | — | - |
| facebook/opt-125m [max_new_tokens=128, seq_len=128] | 16 | 1 | 38.11 | 31.91 | — | — | - | — | — | - |
| facebook/opt-125m [max_new_tokens=128, seq_len=128] | 32 | 1 | 72.79 | 63.05 | — | — | - | — | — | - |
| facebook/opt-125m [max_new_tokens=128, seq_len=128] | 64 | 1 | 135.01 | 111.41 | — | — | - | — | — | - |
| facebook/opt-125m [max_new_tokens=128, seq_len=128] | 128 | 1 | 220.95 | 181.81 | — | — | - | — | — | - |
| facebook/opt-125m [max_new_tokens=128, seq_len=256] | 1 | 1 | 2.46 | 1.99 | — | — | - | — | — | - |
| facebook/opt-125m [max_new_tokens=128, seq_len=256] | 8 | 1 | 18.99 | 15.67 | — | — | - | — | — | - |
| facebook/opt-125m [max_new_tokens=128, seq_len=256] | 16 | 1 | 37.35 | 31.14 | — | — | - | — | — | - |
| facebook/opt-125m [max_new_tokens=128, seq_len=256] | 32 | 1 | 70.25 | 56.98 | 57.21 | 57.21 ± - | - | 1.228 | 22.8 | 통과 |
| facebook/opt-125m [max_new_tokens=128, seq_len=256] | 64 | 1 | 115.54 | 95.06 | — | — | - | — | — | - |
| facebook/opt-125m [max_new_tokens=128, seq_len=256] | 128 | 1 | 156.20 | 139.13 | — | — | - | — | — | - |
| facebook/opt-125m [max_new_tokens=128, seq_len=512] | 1 | 1 | 2.45 | 2.01 | — | — | - | — | — | - |
| facebook/opt-125m [max_new_tokens=128, seq_len=512] | 8 | 1 | 18.75 | 15.58 | — | — | - | — | — | - |
| facebook/opt-125m [max_new_tokens=128, seq_len=512] | 16 | 1 | 34.98 | 28.68 | — | — | - | — | — | - |
| facebook/opt-125m [max_new_tokens=128, seq_len=512] | 32 | 1 | 62.04 | 48.57 | — | — | - | — | — | - |
| facebook/opt-125m [max_new_tokens=128, seq_len=512] | 64 | 1 | 85.50 | 71.75 | — | — | - | — | — | - |
| facebook/opt-125m [max_new_tokens=128, seq_len=512] | 128 | 1 | 96.84 | 95.70 | — | — | - | — | — | - |
| facebook/opt-125m [max_new_tokens=256, seq_len=128] | 1 | 1 | 1.23 | 1.01 | — | — | - | — | — | - |
| facebook/opt-125m [max_new_tokens=256, seq_len=128] | 8 | 1 | 9.53 | 7.92 | — | — | - | — | — | - |
| facebook/opt-125m [max_new_tokens=256, seq_len=128] | 16 | 1 | 18.95 | 15.65 | — | — | - | — | — | - |
| facebook/opt-125m [max_new_tokens=256, seq_len=128] | 32 | 1 | 36.16 | 29.81 | — | — | - | — | — | - |
| facebook/opt-125m [max_new_tokens=256, seq_len=128] | 64 | 1 | 63.68 | 51.90 | — | — | - | — | — | - |
| facebook/opt-125m [max_new_tokens=256, seq_len=128] | 128 | 1 | 94.88 | 81.04 | — | — | - | — | — | - |
| facebook/opt-125m [max_new_tokens=256, seq_len=256] | 1 | 1 | 1.23 | 1.00 | — | — | - | — | — | - |
| facebook/opt-125m [max_new_tokens=256, seq_len=256] | 8 | 1 | 9.51 | 7.89 | — | — | - | — | — | - |
| facebook/opt-125m [max_new_tokens=256, seq_len=256] | 16 | 1 | 18.63 | 15.43 | — | — | - | — | — | - |
| facebook/opt-125m [max_new_tokens=256, seq_len=256] | 32 | 1 | 35.15 | 27.93 | — | — | - | — | — | - |
| facebook/opt-125m [max_new_tokens=256, seq_len=256] | 64 | 1 | 55.64 | 45.42 | — | — | - | — | — | - |
| facebook/opt-125m [max_new_tokens=256, seq_len=256] | 128 | 1 | 71.25 | 66.08 | — | — | - | — | — | - |
| facebook/opt-125m [max_new_tokens=256, seq_len=512] | 1 | 1 | 1.23 | 1.01 | — | — | - | — | — | - |
| facebook/opt-125m [max_new_tokens=256, seq_len=512] | 8 | 1 | 9.41 | 7.87 | — | — | - | — | — | - |
| facebook/opt-125m [max_new_tokens=256, seq_len=512] | 16 | 1 | 17.46 | 14.48 | — | — | - | — | — | - |
| facebook/opt-125m [max_new_tokens=256, seq_len=512] | 32 | 1 | 30.43 | 24.44 | — | — | - | — | — | - |
| facebook/opt-125m [max_new_tokens=256, seq_len=512] | 64 | 1 | 41.76 | 36.10 | — | — | - | — | — | - |
| facebook/opt-125m [max_new_tokens=256, seq_len=512] | 128 | 1 | 47.49 | 47.99 | — | — | - | — | — | - |
| facebook/opt-125m [max_new_tokens=512, seq_len=128] | 1 | 1 | 0.62 | 0.50 | — | — | - | — | — | - |
| facebook/opt-125m [max_new_tokens=512, seq_len=128] | 8 | 1 | 4.76 | 3.91 | — | — | - | — | — | - |
| facebook/opt-125m [max_new_tokens=512, seq_len=128] | 16 | 1 | 9.33 | 7.57 | — | — | - | — | — | - |
| facebook/opt-125m [max_new_tokens=512, seq_len=128] | 32 | 1 | 17.55 | 13.90 | — | — | - | — | — | - |
| facebook/opt-125m [max_new_tokens=512, seq_len=128] | 64 | 1 | 28.04 | 22.83 | — | — | - | — | — | - |
| facebook/opt-125m [max_new_tokens=512, seq_len=128] | 128 | 1 | 36.52 | 33.71 | — | — | - | — | — | - |
| facebook/opt-125m [max_new_tokens=512, seq_len=256] | 1 | 1 | 0.61 | 0.50 | — | — | - | — | — | - |
| facebook/opt-125m [max_new_tokens=512, seq_len=256] | 8 | 1 | 4.74 | 3.94 | — | — | - | — | — | - |
| facebook/opt-125m [max_new_tokens=512, seq_len=256] | 16 | 1 | 9.09 | 7.44 | — | — | - | — | — | - |
| facebook/opt-125m [max_new_tokens=512, seq_len=256] | 32 | 1 | 16.56 | 13.11 | — | — | - | — | — | - |
| facebook/opt-125m [max_new_tokens=512, seq_len=256] | 64 | 1 | 24.46 | 20.65 | — | — | - | — | — | - |
| facebook/opt-125m [max_new_tokens=512, seq_len=256] | 128 | 1 | 29.43 | 28.75 | — | — | - | — | — | - |
| facebook/opt-125m [max_new_tokens=512, seq_len=512] | 1 | 1 | 0.61 | 0.51 | — | — | - | — | — | - |
| facebook/opt-125m [max_new_tokens=512, seq_len=512] | 8 | 1 | 4.69 | 3.92 | — | — | - | — | — | - |
| facebook/opt-125m [max_new_tokens=512, seq_len=512] | 16 | 1 | 8.49 | 7.04 | — | — | - | — | — | - |
| facebook/opt-125m [max_new_tokens=512, seq_len=512] | 32 | 1 | 14.03 | 11.58 | — | — | - | — | — | - |
| facebook/opt-125m [max_new_tokens=512, seq_len=512] | 64 | 1 | 18.74 | 16.93 | — | — | - | — | — | - |
| facebook/opt-125m [max_new_tokens=512, seq_len=512] | 128 | 1 | 21.23 | 21.84 | — | — | - | — | — | - |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=128] | 1 | 1 | 0.50 | 0.46 | — | — | - | — | — | - |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=128] | 8 | 1 | 3.90 | 3.48 | — | — | - | — | — | - |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=128] | 16 | 1 | 7.77 | 6.92 | — | — | - | — | — | - |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=128] | 32 | 1 | 15.37 | 13.77 | — | — | - | — | — | - |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=128] | 64 | 1 | 25.96 | 24.09 | — | — | - | — | — | - |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=128] | 128 | 1 | 38.30 | 25.84 | — | — | - | — | — | - |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=256] | 1 | 1 | 0.25 | 0.23 | — | — | - | — | — | - |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=256] | 8 | 1 | 1.96 | 1.72 | — | — | - | — | — | - |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=256] | 16 | 1 | 3.85 | 3.41 | — | — | - | — | — | - |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=256] | 32 | 1 | 7.28 | 6.85 | — | — | - | — | — | - |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=256] | 64 | 1 | 11.12 | 10.45 | — | — | - | — | — | - |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=256] | 128 | 1 | 14.72 | 10.95 | — | — | - | — | — | - |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=512] | 1 | 1 | 0.12 | 0.11 | — | — | - | — | — | - |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=512] | 8 | 1 | 0.98 | 0.86 | — | — | - | — | — | - |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=512] | 16 | 1 | 1.84 | 1.73 | — | — | - | — | — | - |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=512] | 32 | 1 | 3.00 | 3.06 | — | — | - | — | — | - |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=512] | 64 | 1 | 4.06 | 3.97 | — | — | - | — | — | - |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=512] | 128 | 1 | 4.91 | 4.12 | — | — | - | — | — | - |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=128] | 1 | 1 | 0.50 | 0.46 | — | — | - | — | — | - |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=128] | 8 | 1 | 3.88 | 3.44 | — | — | - | — | — | - |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=128] | 16 | 1 | 7.66 | 6.84 | — | — | - | — | — | - |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=128] | 32 | 1 | 14.90 | 13.03 | 13.37 | 13.37 ± - | - | 1.115 | 11.5 | 통과 |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=128] | 64 | 1 | 23.23 | 15.12 | — | — | - | — | — | - |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=128] | 128 | 1 | 30.39 | 16.01 | — | — | - | — | — | - |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=256] | 1 | 1 | 0.25 | 0.23 | — | — | - | — | — | - |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=256] | 8 | 1 | 1.95 | 1.73 | — | — | - | — | — | - |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=256] | 16 | 1 | 3.82 | 3.49 | — | — | - | — | — | - |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=256] | 32 | 1 | 7.14 | 6.32 | — | — | - | — | — | - |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=256] | 64 | 1 | 10.09 | 6.91 | — | — | - | — | — | - |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=256] | 128 | 1 | 12.59 | 7.33 | — | — | - | — | — | - |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=512] | 1 | 1 | 0.12 | 0.11 | — | — | - | — | — | - |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=512] | 8 | 1 | 0.98 | 0.86 | — | — | - | — | — | - |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=512] | 16 | 1 | 1.82 | 1.73 | — | — | - | — | — | - |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=512] | 32 | 1 | 2.93 | 2.64 | — | — | - | — | — | - |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=512] | 64 | 1 | 3.77 | 2.87 | — | — | - | — | — | - |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=512] | 128 | 1 | 4.45 | 3.02 | — | — | - | — | — | - |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=128] | 1 | 1 | 0.50 | 0.45 | — | — | - | — | — | - |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=128] | 8 | 1 | 3.84 | 3.38 | — | — | - | — | — | - |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=128] | 16 | 1 | 7.43 | 6.67 | — | — | - | — | — | - |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=128] | 32 | 1 | 13.04 | 8.21 | — | — | - | — | — | - |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=128] | 64 | 1 | 17.27 | 9.06 | — | — | - | — | — | - |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=128] | 128 | 1 | 21.24 | 9.47 | — | — | - | — | — | - |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=256] | 1 | 1 | 0.25 | 0.23 | — | — | - | — | — | - |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=256] | 8 | 1 | 1.95 | 1.73 | — | — | - | — | — | - |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=256] | 16 | 1 | 3.76 | 3.43 | — | — | - | — | — | - |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=256] | 32 | 1 | 6.31 | 4.04 | — | — | - | — | — | - |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=256] | 64 | 1 | 8.11 | 4.41 | — | — | - | — | — | - |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=256] | 128 | 1 | 9.79 | 4.63 | — | — | - | — | — | - |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=512] | 1 | 1 | 0.13 | 0.11 | — | — | - | — | — | - |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=512] | 8 | 1 | 0.98 | 0.87 | — | — | - | — | — | - |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=512] | 16 | 1 | 1.78 | 1.63 | — | — | - | — | — | - |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=512] | 32 | 1 | 2.65 | 1.81 | — | — | - | — | — | - |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=512] | 64 | 1 | 3.25 | 1.98 | — | — | - | — | — | - |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=512] | 128 | 1 | 3.78 | 2.07 | — | — | - | — | — | - |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=128] | 1 | 1 | 1.05 | 0.86 | — | — | - | — | — | - |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=128] | 8 | 1 | 7.99 | 6.60 | — | — | - | — | — | - |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=128] | 16 | 1 | 15.78 | 13.22 | — | — | - | — | — | - |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=128] | 32 | 1 | 31.57 | 26.37 | — | — | - | — | — | - |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=128] | 64 | 1 | 62.89 | 52.33 | — | — | - | — | — | - |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=128] | 128 | 1 | 124.32 | 104.12 | — | — | - | — | — | - |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=256] | 1 | 1 | 0.52 | 0.43 | — | — | - | — | — | - |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=256] | 8 | 1 | 3.98 | 3.27 | — | — | - | — | — | - |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=256] | 16 | 1 | 7.91 | 6.52 | — | — | - | — | — | - |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=256] | 32 | 1 | 15.83 | 12.97 | — | — | - | — | — | - |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=256] | 64 | 1 | 31.52 | 25.93 | — | — | - | — | — | - |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=256] | 128 | 1 | 60.93 | 51.90 | — | — | - | — | — | - |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=512] | 1 | 1 | 0.26 | 0.21 | — | — | - | — | — | - |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=512] | 8 | 1 | 1.98 | 1.65 | — | — | - | — | — | - |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=512] | 16 | 1 | 3.96 | 3.29 | — | — | - | — | — | - |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=512] | 32 | 1 | 7.92 | 6.54 | — | — | - | — | — | - |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=512] | 64 | 1 | 15.69 | 13.05 | — | — | - | — | — | - |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=512] | 128 | 1 | 27.75 | 25.77 | — | — | - | — | — | - |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=128] | 1 | 1 | 1.04 | 0.85 | — | — | - | — | — | - |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=128] | 8 | 1 | 8.00 | 6.53 | — | — | - | — | — | - |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=128] | 16 | 1 | 15.77 | 13.01 | — | — | - | — | — | - |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=128] | 32 | 1 | 31.34 | 25.79 | 25.82 | 25.82 ± - | - | 1.214 | 21.4 | 통과 |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=128] | 64 | 1 | 61.76 | 51.27 | — | — | - | — | — | - |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=128] | 128 | 1 | 117.93 | 101.04 | — | — | - | — | — | - |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=256] | 1 | 1 | 0.52 | 0.42 | — | — | - | — | — | - |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=256] | 8 | 1 | 3.98 | 3.27 | — | — | - | — | — | - |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=256] | 16 | 1 | 7.90 | 6.52 | — | — | - | — | — | - |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=256] | 32 | 1 | 15.76 | 12.92 | — | — | - | — | — | - |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=256] | 64 | 1 | 31.22 | 25.79 | — | — | - | — | — | - |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=256] | 128 | 1 | 58.62 | 51.75 | — | — | - | — | — | - |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=512] | 1 | 1 | 0.26 | 0.21 | — | — | - | — | — | - |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=512] | 8 | 1 | 1.98 | 1.65 | — | — | - | — | — | - |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=512] | 16 | 1 | 3.96 | 3.27 | — | — | - | — | — | - |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=512] | 32 | 1 | 7.90 | 6.50 | — | — | - | — | — | - |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=512] | 64 | 1 | 15.61 | 13.06 | — | — | - | — | — | - |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=512] | 128 | 1 | 26.83 | 23.99 | — | — | - | — | — | - |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=128] | 1 | 1 | 1.05 | 0.85 | — | — | - | — | — | - |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=128] | 8 | 1 | 8.10 | 6.50 | — | — | - | — | — | - |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=128] | 16 | 1 | 15.81 | 12.71 | — | — | - | — | — | - |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=128] | 32 | 1 | 30.97 | 25.05 | — | — | - | — | — | - |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=128] | 64 | 1 | 59.09 | 49.18 | — | — | - | — | — | - |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=128] | 128 | 1 | 107.79 | 75.02 | — | — | - | — | — | - |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=256] | 1 | 1 | 0.52 | 0.43 | — | — | - | — | — | - |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=256] | 8 | 1 | 4.03 | 3.30 | — | — | - | — | — | - |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=256] | 16 | 1 | 7.97 | 6.52 | — | — | - | — | — | - |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=256] | 32 | 1 | 15.77 | 13.00 | — | — | - | — | — | - |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=256] | 64 | 1 | 30.69 | 25.85 | — | — | - | — | — | - |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=256] | 128 | 1 | 56.17 | 38.07 | — | — | - | — | — | - |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=512] | 1 | 1 | 0.26 | 0.21 | — | — | - | — | — | - |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=512] | 8 | 1 | 2.01 | 1.63 | — | — | - | — | — | - |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=512] | 16 | 1 | 4.00 | 3.21 | — | — | - | — | — | - |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=512] | 32 | 1 | 7.96 | 6.41 | — | — | - | — | — | - |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=512] | 64 | 1 | 15.58 | 12.89 | — | — | - | — | — | - |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=512] | 128 | 1 | 25.59 | 17.71 | — | — | - | — | — | - |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=128] | 1 | 1 | 2.04 | 1.53 | — | — | - | — | — | - |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=128] | 8 | 1 | 16.07 | 11.66 | — | — | - | — | — | - |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=128] | 16 | 1 | 31.95 | 23.27 | — | — | - | — | — | - |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=128] | 32 | 1 | 63.51 | 46.36 | — | — | - | — | — | - |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=128] | 64 | 1 | 125.89 | 91.97 | — | — | - | — | — | - |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=128] | 128 | 1 | 250.99 | 183.79 | — | — | - | — | — | - |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=256] | 1 | 1 | 1.03 | 0.76 | — | — | - | — | — | - |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=256] | 8 | 1 | 8.06 | 5.79 | — | — | - | — | — | - |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=256] | 16 | 1 | 16.03 | 11.59 | — | — | - | — | — | - |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=256] | 32 | 1 | 31.78 | 23.03 | — | — | - | — | — | - |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=256] | 64 | 1 | 62.75 | 45.78 | — | — | - | — | — | - |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=256] | 128 | 1 | 124.02 | 90.65 | — | — | - | — | — | - |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=512] | 1 | 1 | 0.51 | 0.38 | — | — | - | — | — | - |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=512] | 8 | 1 | 4.03 | 2.91 | — | — | - | — | — | - |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=512] | 16 | 1 | 8.01 | 5.80 | — | — | - | — | — | - |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=512] | 32 | 1 | 15.82 | 11.52 | — | — | - | — | — | - |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=512] | 64 | 1 | 31.31 | 22.87 | — | — | - | — | — | - |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=512] | 128 | 1 | 59.77 | 45.91 | — | — | - | — | — | - |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=128] | 1 | 1 | 2.04 | 1.51 | — | — | - | — | — | - |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=128] | 8 | 1 | 15.99 | 11.43 | — | — | - | — | — | - |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=128] | 16 | 1 | 31.79 | 22.93 | — | — | - | — | — | - |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=128] | 32 | 1 | 63.60 | 45.30 | 45.98 | 45.98 ± - | - | 1.383 | 38.3 | 통과 |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=128] | 64 | 1 | 125.26 | 90.93 | — | — | - | — | — | - |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=128] | 128 | 1 | 244.36 | 179.86 | — | — | - | — | — | - |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=256] | 1 | 1 | 1.02 | 0.76 | — | — | - | — | — | - |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=256] | 8 | 1 | 8.04 | 5.83 | — | — | - | — | — | - |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=256] | 16 | 1 | 15.89 | 11.63 | — | — | - | — | — | - |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=256] | 32 | 1 | 31.84 | 23.05 | — | — | - | — | — | - |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=256] | 64 | 1 | 62.59 | 46.03 | — | — | - | — | — | - |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=256] | 128 | 1 | 121.99 | 91.88 | — | — | - | — | — | - |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=512] | 1 | 1 | 0.51 | 0.38 | — | — | - | — | — | - |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=512] | 8 | 1 | 4.02 | 2.92 | — | — | - | — | — | - |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=512] | 16 | 1 | 7.91 | 5.83 | — | — | - | — | — | - |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=512] | 32 | 1 | 15.84 | 11.59 | — | — | - | — | — | - |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=512] | 64 | 1 | 31.26 | 23.04 | — | — | - | — | — | - |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=512] | 128 | 1 | 58.91 | 46.44 | — | — | - | — | — | - |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=128] | 1 | 1 | 2.04 | 1.51 | — | — | - | — | — | - |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=128] | 8 | 1 | 15.97 | 11.56 | — | — | - | — | — | - |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=128] | 16 | 1 | 31.91 | 23.02 | — | — | - | — | — | - |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=128] | 32 | 1 | 62.73 | 45.23 | — | — | - | — | — | - |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=128] | 64 | 1 | 120.85 | 88.75 | — | — | - | — | — | - |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=128] | 128 | 1 | 225.14 | 171.44 | — | — | - | — | — | - |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=256] | 1 | 1 | 1.02 | 0.76 | — | — | - | — | — | - |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=256] | 8 | 1 | 8.02 | 5.84 | — | — | - | — | — | - |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=256] | 16 | 1 | 16.00 | 11.61 | — | — | - | — | — | - |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=256] | 32 | 1 | 31.61 | 22.98 | — | — | - | — | — | - |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=256] | 64 | 1 | 61.35 | 45.69 | — | — | - | — | — | - |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=256] | 128 | 1 | 116.51 | 90.65 | — | — | - | — | — | - |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=512] | 1 | 1 | 0.51 | 0.38 | — | — | - | — | — | - |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=512] | 8 | 1 | 4.02 | 2.91 | — | — | - | — | — | - |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=512] | 16 | 1 | 7.95 | 5.79 | — | — | - | — | — | - |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=512] | 32 | 1 | 15.78 | 11.49 | — | — | - | — | — | - |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=512] | 64 | 1 | 30.70 | 22.88 | — | — | - | — | — | - |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=512] | 128 | 1 | 56.66 | 44.96 | — | — | - | — | — | - |
| google/mobilenet_v2_1.0_224 [resolution=128] | 1 | 1 | — | 273.04 | — | — | - | — | — | - |
| google/mobilenet_v2_1.0_224 [resolution=128] | 8 | 1 | — | 2202.91 | — | — | - | — | — | - |
| google/mobilenet_v2_1.0_224 [resolution=128] | 16 | 1 | — | 4378.08 | — | — | - | — | — | - |
| google/mobilenet_v2_1.0_224 [resolution=128] | 32 | 1 | — | 8713.25 | — | — | - | — | — | - |
| google/mobilenet_v2_1.0_224 [resolution=128] | 64 | 1 | — | 17112.46 | — | — | - | — | — | - |
| google/mobilenet_v2_1.0_224 [resolution=128] | 128 | 1 | — | 33941.03 | — | — | - | — | — | - |
| google/mobilenet_v2_1.0_224 [resolution=224] | 1 | 1 | — | 280.49 | — | — | - | — | — | - |
| google/mobilenet_v2_1.0_224 [resolution=224] | 8 | 1 | — | 2244.49 | — | — | - | — | — | - |
| google/mobilenet_v2_1.0_224 [resolution=224] | 16 | 1 | — | 4414.47 | — | — | - | — | — | - |
| google/mobilenet_v2_1.0_224 [resolution=224] | 32 | 1 | — | 8814.40 | 9196.77 | 9196.77 ± - | - | — | — | 통과 |
| google/mobilenet_v2_1.0_224 [resolution=224] | 64 | 1 | — | 13703.80 | — | — | - | — | — | - |
| google/mobilenet_v2_1.0_224 [resolution=224] | 128 | 1 | — | 11803.45 | — | — | - | — | — | - |
| google/mobilenet_v2_1.0_224 [resolution=256] | 1 | 1 | — | 282.16 | — | — | - | — | — | - |
| google/mobilenet_v2_1.0_224 [resolution=256] | 8 | 1 | — | 2266.02 | — | — | - | — | — | - |
| google/mobilenet_v2_1.0_224 [resolution=256] | 16 | 1 | — | 4457.09 | — | — | - | — | — | - |
| google/mobilenet_v2_1.0_224 [resolution=256] | 32 | 1 | — | 9283.92 | — | — | - | — | — | - |
| google/mobilenet_v2_1.0_224 [resolution=256] | 64 | 1 | — | 10338.28 | — | — | - | — | — | - |
| google/mobilenet_v2_1.0_224 [resolution=256] | 128 | 1 | — | 9189.98 | — | — | - | — | — | - |
| google/mobilenet_v2_1.0_224 [resolution=512] | 1 | 1 | — | 282.04 | — | — | - | — | — | - |
| google/mobilenet_v2_1.0_224 [resolution=512] | 8 | 1 | — | 2289.54 | — | — | - | — | — | - |
| google/mobilenet_v2_1.0_224 [resolution=512] | 16 | 1 | — | 2788.13 | — | — | - | — | — | - |
| google/mobilenet_v2_1.0_224 [resolution=512] | 32 | 1 | — | 2518.69 | — | — | - | — | — | - |
| google/mobilenet_v2_1.0_224 [resolution=512] | 64 | 1 | — | 2212.41 | — | — | - | — | — | - |
| google/mobilenet_v2_1.0_224 [resolution=512] | 128 | 1 | — | 1942.20 | — | — | - | — | — | - |
| google/vit-large-patch16-224 | 1 | 1 | 233.19 | 229.53 | — | — | - | — | — | - |
| google/vit-large-patch16-224 | 8 | 1 | 1138.48 | 1337.91 | — | — | - | — | — | - |
| google/vit-large-patch16-224 | 16 | 1 | 1539.96 | 1504.19 | — | — | - | — | — | - |
| google/vit-large-patch16-224 | 32 | 1 | 1838.93 | 1861.31 | 1862.88 | 1862.88 ± - | - | 0.987 | 1.3 | 통과 |
| google/vit-large-patch16-224 | 64 | 1 | 2068.58 | 1932.97 | — | — | - | — | — | - |
| google/vit-large-patch16-224 | 128 | 1 | 2008.56 | 2071.67 | — | — | - | — | — | - |
| microsoft/resnet-18 [resolution=128] | 1 | 1 | 1229.73 | 732.29 | — | — | - | — | — | - |
| microsoft/resnet-18 [resolution=128] | 8 | 1 | 9573.14 | 5697.13 | — | — | - | — | — | - |
| microsoft/resnet-18 [resolution=128] | 16 | 1 | 18550.23 | 11577.57 | — | — | - | — | — | - |
| microsoft/resnet-18 [resolution=128] | 32 | 1 | 32826.38 | 23474.82 | — | — | - | — | — | - |
| microsoft/resnet-18 [resolution=128] | 64 | 1 | 49305.42 | 45438.41 | — | — | - | — | — | - |
| microsoft/resnet-18 [resolution=128] | 128 | 1 | 59533.67 | 56240.97 | — | — | - | — | — | - |
| microsoft/resnet-18 [resolution=224] | 1 | 1 | 1162.27 | 718.32 | — | — | - | — | — | - |
| microsoft/resnet-18 [resolution=224] | 8 | 1 | 8304.80 | 5628.77 | — | — | - | — | — | - |
| microsoft/resnet-18 [resolution=224] | 16 | 1 | 13464.87 | 11228.75 | — | — | - | — | — | - |
| microsoft/resnet-18 [resolution=224] | 32 | 1 | 18464.71 | 17814.82 | 18028.09 | 18028.09 ± - | - | 1.024 | 2.4 | 통과 |
| microsoft/resnet-18 [resolution=224] | 64 | 1 | 20877.16 | 18669.23 | — | — | - | — | — | - |
| microsoft/resnet-18 [resolution=224] | 128 | 1 | 21766.92 | 20035.60 | — | — | - | — | — | - |
| microsoft/resnet-18 [resolution=256] | 1 | 1 | 1226.42 | 726.38 | — | — | - | — | — | - |
| microsoft/resnet-18 [resolution=256] | 8 | 1 | 8195.18 | 5753.62 | — | — | - | — | — | - |
| microsoft/resnet-18 [resolution=256] | 16 | 1 | 12437.35 | 11414.59 | — | — | - | — | — | - |
| microsoft/resnet-18 [resolution=256] | 32 | 1 | 15262.98 | 14647.41 | — | — | - | — | — | - |
| microsoft/resnet-18 [resolution=256] | 64 | 1 | 16771.78 | 14922.44 | — | — | - | — | — | - |
| microsoft/resnet-18 [resolution=256] | 128 | 1 | 16486.25 | 15392.69 | — | — | - | — | — | - |
| microsoft/resnet-18 [resolution=512] | 1 | 1 | 1159.42 | 728.34 | — | — | - | — | — | - |
| microsoft/resnet-18 [resolution=512] | 8 | 1 | 3798.25 | 3616.33 | — | — | - | — | — | - |
| microsoft/resnet-18 [resolution=512] | 16 | 1 | 4198.43 | 3768.56 | — | — | - | — | — | - |
| microsoft/resnet-18 [resolution=512] | 32 | 1 | 4170.53 | 3858.63 | — | — | - | — | — | - |
| microsoft/resnet-18 [resolution=512] | 64 | 1 | 4033.72 | 3526.95 | — | — | - | — | — | - |
| microsoft/resnet-18 [resolution=512] | 128 | 1 | 3921.57 | 3394.18 | — | — | - | — | — | - |
| microsoft/resnet-50 [resolution=128] | 1 | 1 | 570.85 | 312.96 | — | — | - | — | — | - |
| microsoft/resnet-50 [resolution=128] | 8 | 1 | 4378.35 | 2476.64 | — | — | - | — | — | - |
| microsoft/resnet-50 [resolution=128] | 16 | 1 | 8348.02 | 4987.25 | — | — | - | — | — | - |
| microsoft/resnet-50 [resolution=128] | 32 | 1 | 14994.43 | 9959.00 | — | — | - | — | — | - |
| microsoft/resnet-50 [resolution=128] | 64 | 1 | 22509.60 | 18604.98 | — | — | - | — | — | - |
| microsoft/resnet-50 [resolution=128] | 128 | 1 | 25642.34 | 19668.20 | — | — | - | — | — | - |
| microsoft/resnet-50 [resolution=224] | 1 | 1 | 521.30 | 313.14 | — | — | - | — | — | - |
| microsoft/resnet-50 [resolution=224] | 8 | 1 | 3787.70 | 2491.81 | — | — | - | — | — | - |
| microsoft/resnet-50 [resolution=224] | 16 | 1 | 6276.29 | 5030.77 | — | — | - | — | — | - |
| microsoft/resnet-50 [resolution=224] | 32 | 1 | 8143.87 | 6884.35 | 6916.30 | 6916.30 ± - | - | 1.177 | 17.7 | 통과 |
| microsoft/resnet-50 [resolution=224] | 64 | 1 | 8173.64 | 6248.28 | — | — | - | — | — | - |
| microsoft/resnet-50 [resolution=224] | 128 | 1 | 7636.92 | 5841.32 | — | — | - | — | — | - |
| microsoft/resnet-50 [resolution=256] | 1 | 1 | 552.61 | 314.22 | — | — | - | — | — | - |
| microsoft/resnet-50 [resolution=256] | 8 | 1 | 3748.51 | 2434.42 | — | — | - | — | — | - |
| microsoft/resnet-50 [resolution=256] | 16 | 1 | 5688.18 | 5207.22 | — | — | - | — | — | - |
| microsoft/resnet-50 [resolution=256] | 32 | 1 | 6603.28 | 5587.29 | — | — | - | — | — | - |
| microsoft/resnet-50 [resolution=256] | 64 | 1 | 6239.62 | 5019.15 | — | — | - | — | — | - |
| microsoft/resnet-50 [resolution=256] | 128 | 1 | 5720.12 | 4522.57 | — | — | - | — | — | - |
| microsoft/resnet-50 [resolution=512] | 1 | 1 | 523.01 | 315.82 | — | — | - | — | — | - |
| microsoft/resnet-50 [resolution=512] | 8 | 1 | 1635.51 | 1415.32 | — | — | - | — | — | - |
| microsoft/resnet-50 [resolution=512] | 16 | 1 | 1552.97 | 1279.29 | — | — | - | — | — | - |
| microsoft/resnet-50 [resolution=512] | 32 | 1 | 1447.19 | 1150.20 | — | — | - | — | — | - |
| microsoft/resnet-50 [resolution=512] | 64 | 1 | 1373.00 | 1052.67 | — | — | - | — | — | - |
| microsoft/resnet-50 [resolution=512] | 128 | 1 | 1345.44 | 1019.53 | — | — | - | — | — | - |
| openai-community/gpt2 [max_new_tokens=128, seq_len=128] | 1 | 1 | 2.73 | 2.26 | — | — | - | — | — | - |
| openai-community/gpt2 [max_new_tokens=128, seq_len=128] | 8 | 1 | 21.71 | 17.81 | — | — | - | — | — | - |
| openai-community/gpt2 [max_new_tokens=128, seq_len=128] | 16 | 1 | 43.35 | 35.49 | — | — | - | — | — | - |
| openai-community/gpt2 [max_new_tokens=128, seq_len=128] | 32 | 1 | 86.45 | 69.89 | — | — | - | — | — | - |
| openai-community/gpt2 [max_new_tokens=128, seq_len=128] | 64 | 1 | 161.14 | 135.75 | — | — | - | — | — | - |
| openai-community/gpt2 [max_new_tokens=128, seq_len=128] | 128 | 1 | 264.41 | 229.68 | — | — | - | — | — | - |
| openai-community/gpt2 [max_new_tokens=128, seq_len=256] | 1 | 1 | 2.73 | 2.23 | — | — | - | — | — | - |
| openai-community/gpt2 [max_new_tokens=128, seq_len=256] | 8 | 1 | 21.66 | 17.20 | — | — | - | — | — | - |
| openai-community/gpt2 [max_new_tokens=128, seq_len=256] | 16 | 1 | 43.22 | 34.50 | — | — | - | — | — | - |
| openai-community/gpt2 [max_new_tokens=128, seq_len=256] | 32 | 1 | 84.63 | 68.29 | 68.76 | 68.76 ± - | - | 1.231 | 23.1 | 통과 (연장 1) |
| openai-community/gpt2 [max_new_tokens=128, seq_len=256] | 64 | 1 | 138.97 | 127.52 | — | — | - | — | — | - |
| openai-community/gpt2 [max_new_tokens=128, seq_len=256] | 128 | 1 | 179.59 | 157.59 | — | — | - | — | — | - |
| openai-community/gpt2 [max_new_tokens=128, seq_len=512] | 1 | 1 | 427.83 | 2.26 | — | — | - | — | — | - |
| openai-community/gpt2 [max_new_tokens=128, seq_len=512] | 8 | 1 | 1420.61 | 17.25 | — | — | - | — | — | - |
| openai-community/gpt2 [max_new_tokens=128, seq_len=512] | 16 | 1 | 1309.59 | 33.74 | — | — | - | — | — | - |
| openai-community/gpt2 [max_new_tokens=128, seq_len=512] | 32 | 1 | 1242.16 | 67.30 | — | — | - | — | — | - |
| openai-community/gpt2 [max_new_tokens=128, seq_len=512] | 64 | 1 | 1207.30 | 83.85 | — | — | - | — | — | - |
| openai-community/gpt2 [max_new_tokens=128, seq_len=512] | 128 | 1 | 1173.70 | 93.97 | — | — | - | — | — | - |
| openai-community/gpt2 [max_new_tokens=256, seq_len=128] | 1 | 1 | 1.37 | 1.13 | — | — | - | — | — | - |
| openai-community/gpt2 [max_new_tokens=256, seq_len=128] | 8 | 1 | 10.86 | 8.73 | — | — | - | — | — | - |
| openai-community/gpt2 [max_new_tokens=256, seq_len=128] | 16 | 1 | 21.69 | 17.55 | — | — | - | — | — | - |
| openai-community/gpt2 [max_new_tokens=256, seq_len=128] | 32 | 1 | 43.29 | 34.87 | — | — | - | — | — | - |
| openai-community/gpt2 [max_new_tokens=256, seq_len=128] | 64 | 1 | 77.16 | 68.18 | — | — | - | — | — | - |
| openai-community/gpt2 [max_new_tokens=256, seq_len=128] | 128 | 1 | 112.73 | 97.97 | — | — | - | — | — | - |
| openai-community/gpt2 [max_new_tokens=256, seq_len=256] | 1 | 1 | 1.37 | 1.13 | — | — | - | — | — | - |
| openai-community/gpt2 [max_new_tokens=256, seq_len=256] | 8 | 1 | 10.84 | 8.74 | — | — | - | — | — | - |
| openai-community/gpt2 [max_new_tokens=256, seq_len=256] | 16 | 1 | 21.65 | 17.50 | — | — | - | — | — | - |
| openai-community/gpt2 [max_new_tokens=256, seq_len=256] | 32 | 1 | 42.79 | 35.02 | — | — | - | — | — | - |
| openai-community/gpt2 [max_new_tokens=256, seq_len=256] | 64 | 1 | 68.44 | 59.59 | — | — | - | — | — | - |
| openai-community/gpt2 [max_new_tokens=256, seq_len=256] | 128 | 1 | 82.47 | 70.52 | — | — | - | — | — | - |
| openai-community/gpt2 [max_new_tokens=256, seq_len=512] | 1 | 1 | 427.83 | 1.11 | — | — | - | — | — | - |
| openai-community/gpt2 [max_new_tokens=256, seq_len=512] | 8 | 1 | 1420.61 | 8.55 | — | — | - | — | — | - |
| openai-community/gpt2 [max_new_tokens=256, seq_len=512] | 16 | 1 | 1309.59 | 17.00 | — | — | - | — | — | - |
| openai-community/gpt2 [max_new_tokens=256, seq_len=512] | 32 | 1 | 1242.16 | 33.96 | — | — | - | — | — | - |
| openai-community/gpt2 [max_new_tokens=256, seq_len=512] | 64 | 1 | 1207.30 | 40.92 | — | — | - | — | — | - |
| openai-community/gpt2 [max_new_tokens=256, seq_len=512] | 128 | 1 | 1173.70 | 45.38 | — | — | - | — | — | - |
| openai-community/gpt2 [max_new_tokens=512, seq_len=128] | 1 | 1 | 520.11 | 0.56 | — | — | - | — | — | - |
| openai-community/gpt2 [max_new_tokens=512, seq_len=128] | 8 | 1 | 3302.65 | 4.34 | — | — | - | — | — | - |
| openai-community/gpt2 [max_new_tokens=512, seq_len=128] | 16 | 1 | 5145.85 | 8.66 | — | — | - | — | — | - |
| openai-community/gpt2 [max_new_tokens=512, seq_len=128] | 32 | 1 | 6510.67 | 17.52 | — | — | - | — | — | - |
| openai-community/gpt2 [max_new_tokens=512, seq_len=128] | 64 | 1 | 5808.46 | 29.20 | — | — | - | — | — | - |
| openai-community/gpt2 [max_new_tokens=512, seq_len=128] | 128 | 1 | 5330.46 | 36.45 | — | — | - | — | — | - |
| openai-community/gpt2 [max_new_tokens=512, seq_len=256] | 1 | 1 | 511.77 | 0.56 | — | — | - | — | — | - |
| openai-community/gpt2 [max_new_tokens=512, seq_len=256] | 8 | 1 | 2442.97 | 4.37 | — | — | - | — | — | - |
| openai-community/gpt2 [max_new_tokens=512, seq_len=256] | 16 | 1 | 3125.55 | 8.75 | — | — | - | — | — | - |
| openai-community/gpt2 [max_new_tokens=512, seq_len=256] | 32 | 1 | 2807.46 | 17.71 | — | — | - | — | — | - |
| openai-community/gpt2 [max_new_tokens=512, seq_len=256] | 64 | 1 | 2611.91 | 25.09 | — | — | - | — | — | - |
| openai-community/gpt2 [max_new_tokens=512, seq_len=256] | 128 | 1 | 2517.58 | 28.55 | — | — | - | — | — | - |
| openai-community/gpt2 [max_new_tokens=512, seq_len=512] | 1 | 1 | 427.83 | 0.56 | — | — | - | — | — | - |
| openai-community/gpt2 [max_new_tokens=512, seq_len=512] | 8 | 1 | 1420.61 | 4.33 | — | — | - | — | — | - |
| openai-community/gpt2 [max_new_tokens=512, seq_len=512] | 16 | 1 | 1309.59 | 8.70 | — | — | - | — | — | - |
| openai-community/gpt2 [max_new_tokens=512, seq_len=512] | 32 | 1 | 1242.16 | 16.00 | — | — | - | — | — | - |
| openai-community/gpt2 [max_new_tokens=512, seq_len=512] | 64 | 1 | 1207.30 | 18.08 | — | — | - | — | — | - |
| openai-community/gpt2 [max_new_tokens=512, seq_len=512] | 128 | 1 | 1173.70 | 19.95 | — | — | - | — | — | - |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=128] | 1 | 1 | 1.60 | 1.29 | — | — | - | — | — | - |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=128] | 8 | 1 | 12.40 | 9.98 | — | — | - | — | — | - |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=128] | 16 | 1 | 24.64 | 19.73 | — | — | - | — | — | - |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=128] | 32 | 1 | 47.29 | 39.05 | — | — | - | — | — | - |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=128] | 64 | 1 | 80.68 | 75.73 | — | — | - | — | — | - |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=128] | 128 | 1 | 124.56 | 98.82 | — | — | - | — | — | - |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=256] | 1 | 1 | 1.59 | 1.26 | — | — | - | — | — | - |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=256] | 8 | 1 | 12.13 | 9.74 | — | — | - | — | — | - |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=256] | 16 | 1 | 23.87 | 19.52 | — | — | - | — | — | - |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=256] | 32 | 1 | 44.91 | 38.93 | 39.03 | 39.03 ± - | - | 1.150 | 15.0 | 통과 |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=256] | 64 | 1 | 61.59 | 57.26 | — | — | - | — | — | - |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=256] | 128 | 1 | 76.46 | 63.61 | — | — | - | — | — | - |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=512] | 1 | 1 | 197.64 | 1.28 | — | — | - | — | — | - |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=512] | 8 | 1 | 500.48 | 9.50 | — | — | - | — | — | - |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=512] | 16 | 1 | 454.54 | 19.19 | — | — | - | — | — | - |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=512] | 32 | 1 | 424.75 | 32.87 | — | — | - | — | — | - |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=512] | 64 | 1 | 425.89 | 34.81 | — | — | - | — | — | - |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=512] | 128 | 1 | 414.12 | 37.77 | — | — | - | — | — | - |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=128] | 1 | 1 | 0.80 | 0.64 | — | — | - | — | — | - |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=128] | 8 | 1 | 6.14 | 4.92 | — | — | - | — | — | - |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=128] | 16 | 1 | 12.17 | 9.88 | — | — | - | — | — | - |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=128] | 32 | 1 | 23.48 | 19.82 | — | — | - | — | — | - |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=128] | 64 | 1 | 36.39 | 33.75 | — | — | - | — | — | - |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=128] | 128 | 1 | 50.28 | 40.62 | — | — | - | — | — | - |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=256] | 1 | 1 | 0.80 | 0.63 | — | — | - | — | — | - |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=256] | 8 | 1 | 6.01 | 4.86 | — | — | - | — | — | - |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=256] | 16 | 1 | 11.83 | 9.82 | — | — | - | — | — | - |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=256] | 32 | 1 | 22.69 | 19.79 | — | — | - | — | — | - |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=256] | 64 | 1 | 29.13 | 25.89 | — | — | - | — | — | - |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=256] | 128 | 1 | 34.25 | 28.54 | — | — | - | — | — | - |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=512] | 1 | 1 | 197.64 | 0.64 | — | — | - | — | — | - |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=512] | 8 | 1 | 500.48 | 4.81 | — | — | - | — | — | - |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=512] | 16 | 1 | 454.54 | 9.80 | — | — | - | — | — | - |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=512] | 32 | 1 | 424.75 | 15.86 | — | — | - | — | — | - |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=512] | 64 | 1 | 425.89 | 16.68 | — | — | - | — | — | - |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=512] | 128 | 1 | 414.12 | 18.12 | — | — | - | — | — | - |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=128] | 1 | 1 | 269.94 | 0.32 | — | — | - | — | — | - |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=128] | 8 | 1 | 1365.23 | 2.45 | — | — | - | — | — | - |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=128] | 16 | 1 | 1966.98 | 4.95 | — | — | - | — | — | - |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=128] | 32 | 1 | 2238.79 | 9.63 | — | — | - | — | — | - |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=128] | 64 | 1 | 2038.04 | 13.02 | — | — | - | — | — | - |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=128] | 128 | 1 | 1822.87 | 14.71 | — | — | - | — | — | - |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=256] | 1 | 1 | 234.43 | 0.31 | — | — | - | — | — | - |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=256] | 8 | 1 | 936.90 | 2.41 | — | — | - | — | — | - |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=256] | 16 | 1 | 1075.58 | 4.92 | — | — | - | — | — | - |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=256] | 32 | 1 | 987.67 | 8.93 | — | — | - | — | — | - |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=256] | 64 | 1 | 888.82 | 10.39 | — | — | - | — | — | - |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=256] | 128 | 1 | 884.09 | 11.39 | — | — | - | — | — | - |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=512] | 1 | 1 | 197.64 | 0.32 | — | — | - | — | — | - |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=512] | 8 | 1 | 500.48 | 2.40 | — | — | - | — | — | - |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=512] | 16 | 1 | 454.54 | 4.94 | — | — | - | — | — | - |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=512] | 32 | 1 | 424.75 | 6.89 | — | — | - | — | — | - |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=512] | 64 | 1 | 425.89 | 7.30 | — | — | - | — | — | - |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=512] | 128 | 1 | 414.12 | 7.89 | — | — | - | — | — | - |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=128] | 1 | 1 | 0.65 | 0.68 | — | — | - | — | — | - |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=128] | 8 | 1 | 5.14 | 5.39 | — | — | - | — | — | - |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=128] | 16 | 1 | 10.30 | 10.59 | — | — | - | — | — | - |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=128] | 32 | 1 | 19.72 | 20.38 | — | — | - | — | — | - |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=128] | 64 | 1 | 32.42 | 27.92 | — | — | - | — | — | - |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=128] | 128 | 1 | 42.49 | 32.20 | — | — | - | — | — | - |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=256] | 1 | 1 | 0.65 | 0.65 | — | — | - | — | — | - |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=256] | 8 | 1 | 5.18 | 5.19 | — | — | - | — | — | - |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=256] | 16 | 1 | 10.15 | 10.26 | — | — | - | — | — | - |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=256] | 32 | 1 | 17.27 | 15.93 | 15.94 | 15.94 ± - | - | 1.083 | 8.3 | 통과 |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=256] | 64 | 1 | 22.16 | 18.80 | — | — | - | — | — | - |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=256] | 128 | 1 | 25.41 | 20.81 | — | — | - | — | — | - |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=512] | 1 | 1 | 70.94 | 0.66 | — | — | - | — | — | - |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=512] | 8 | 1 | 119.15 | 5.12 | — | — | - | — | — | - |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=512] | 16 | 1 | 116.53 | 8.60 | — | — | - | — | — | - |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=512] | 32 | 1 | 117.49 | 10.26 | — | — | - | — | — | - |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=512] | 64 | 1 | 115.45 | 11.38 | — | — | - | — | — | - |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=512] | 128 | 1 | 115.95 | 12.26 | — | — | - | — | — | - |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=128] | 1 | 1 | 0.33 | 0.33 | — | — | - | — | — | - |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=128] | 8 | 1 | 2.58 | 2.69 | — | — | - | — | — | - |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=128] | 16 | 1 | 5.17 | 5.36 | — | — | - | — | — | - |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=128] | 32 | 1 | 9.50 | 9.28 | — | — | - | — | — | - |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=128] | 64 | 1 | 13.82 | 11.78 | — | — | - | — | — | - |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=128] | 128 | 1 | 16.92 | 13.35 | — | — | - | — | — | - |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=256] | 1 | 1 | 0.33 | 0.33 | — | — | - | — | — | - |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=256] | 8 | 1 | 2.60 | 2.65 | — | — | - | — | — | - |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=256] | 16 | 1 | 5.15 | 5.26 | — | — | - | — | — | - |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=256] | 32 | 1 | 8.54 | 7.36 | — | — | - | — | — | - |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=256] | 64 | 1 | 10.15 | 8.50 | — | — | - | — | — | - |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=256] | 128 | 1 | 11.31 | 9.39 | — | — | - | — | — | - |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=512] | 1 | 1 | 70.94 | 0.33 | — | — | - | — | — | - |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=512] | 8 | 1 | 119.15 | 2.59 | — | — | - | — | — | - |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=512] | 16 | 1 | 116.53 | 4.18 | — | — | - | — | — | - |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=512] | 32 | 1 | 117.49 | 4.92 | — | — | - | — | — | - |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=512] | 64 | 1 | 115.45 | 5.49 | — | — | - | — | — | - |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=512] | 128 | 1 | 115.95 | 5.91 | — | — | - | — | — | - |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=128] | 1 | 1 | 115.25 | 0.17 | — | — | - | — | — | - |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=128] | 8 | 1 | 422.96 | 1.34 | — | — | - | — | — | - |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=128] | 16 | 1 | 570.61 | 2.56 | — | — | - | — | — | - |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=128] | 32 | 1 | 527.62 | 3.70 | — | — | - | — | — | - |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=128] | 64 | 1 | 502.90 | 4.37 | — | — | - | — | — | - |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=128] | 128 | 1 | 498.76 | 4.84 | — | — | - | — | — | - |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=256] | 1 | 1 | 96.88 | 0.16 | — | — | - | — | — | - |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=256] | 8 | 1 | 272.66 | 1.32 | — | — | - | — | — | - |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=256] | 16 | 1 | 252.59 | 2.37 | — | — | - | — | — | - |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=256] | 32 | 1 | 243.88 | 3.02 | — | — | - | — | — | - |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=256] | 64 | 1 | 244.03 | 3.43 | — | — | - | — | — | - |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=256] | 128 | 1 | 238.57 | 3.74 | — | — | - | — | — | - |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=512] | 1 | 1 | 70.94 | 0.16 | — | — | - | — | — | - |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=512] | 8 | 1 | 119.15 | 1.30 | — | — | - | — | — | - |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=512] | 16 | 1 | 116.53 | 1.88 | — | — | - | — | — | - |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=512] | 32 | 1 | 117.49 | 2.17 | — | — | - | — | — | - |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=512] | 64 | 1 | 115.45 | 2.41 | — | — | - | — | — | - |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=512] | 128 | 1 | 115.95 | 2.58 | — | — | - | — | — | - |

요약 [Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=128]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +6.4% / MPE -6.4% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=256]]: 오차율(|P−C|/C) 평균 ± 표준편차 6.1% ± - (n=1 조건)
      예측 vs A → MAPE +9.0% / MPE -3.9% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 -6.1% 낮다
요약 [Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=512]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +11.5% / MPE +1.1% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=128]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +8.2% / MPE -5.1% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=256]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +9.9% / MPE -1.5% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=512]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +13.8% / MPE +4.0% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=128]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +9.7% / MPE -0.6% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=256]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +12.4% / MPE +2.2% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=512]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +16.1% / MPE +7.4% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=128]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +8.1% / MPE -8.1% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=256]]: 오차율(|P−C|/C) 평균 ± 표준편차 8.3% ± - (n=1 조건)
      예측 vs A → MAPE +10.7% / MPE -5.7% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 -8.3% 낮다
요약 [TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=512]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +13.7% / MPE -1.1% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=128]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +9.7% / MPE -6.2% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=256]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +10.7% / MPE -1.7% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=512]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +17.1% / MPE +3.2% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=128]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +11.8% / MPE +0.0% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=256]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +16.3% / MPE +2.6% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=512]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +18.7% / MPE +8.7% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [facebook/opt-125m [max_new_tokens=128, seq_len=128]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +19.5% / MPE +19.5% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [facebook/opt-125m [max_new_tokens=128, seq_len=256]]: 오차율(|P−C|/C) 평균 ± 표준편차 22.8% ± - (n=1 조건)
      예측 vs A → MAPE +20.3% / MPE +20.3% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 +22.8% 높다
요약 [facebook/opt-125m [max_new_tokens=128, seq_len=512]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +18.8% / MPE +18.8% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [facebook/opt-125m [max_new_tokens=256, seq_len=128]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +20.8% / MPE +20.8% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [facebook/opt-125m [max_new_tokens=256, seq_len=256]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +20.0% / MPE +20.0% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [facebook/opt-125m [max_new_tokens=256, seq_len=512]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +17.0% / MPE +16.7% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [facebook/opt-125m [max_new_tokens=512, seq_len=128]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +21.0% / MPE +21.0% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [facebook/opt-125m [max_new_tokens=512, seq_len=256]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +18.6% / MPE +18.6% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [facebook/opt-125m [max_new_tokens=512, seq_len=512]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +15.8% / MPE +14.9% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=128]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +16.7% / MPE +16.7% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=256]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +13.9% / MPE +13.9% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=512]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +9.0% / MPE +8.3% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=128]]: 오차율(|P−C|/C) 평균 ± 표준편차 11.5% ± - (n=1 조건)
      예측 vs A → MAPE +31.9% / MPE +31.9% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 +11.5% 높다
요약 [google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=256]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +26.9% / MPE +26.9% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=512]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +19.6% / MPE +19.6% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=128]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +51.5% / MPE +51.5% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=256]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +47.2% / MPE +47.2% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=512]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +37.4% / MPE +37.4% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [google-t5/t5-base [encoder_seq_len=128, max_new_tokens=128]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +20.4% / MPE +20.4% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [google-t5/t5-base [encoder_seq_len=128, max_new_tokens=256]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +21.1% / MPE +21.1% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [google-t5/t5-base [encoder_seq_len=128, max_new_tokens=512]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +18.6% / MPE +18.6% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [google-t5/t5-base [encoder_seq_len=256, max_new_tokens=128]]: 오차율(|P−C|/C) 평균 ± 표준편차 21.4% ± - (n=1 조건)
      예측 vs A → MAPE +20.9% / MPE +20.9% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 +21.4% 높다
요약 [google-t5/t5-base [encoder_seq_len=256, max_new_tokens=256]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +20.2% / MPE +20.2% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [google-t5/t5-base [encoder_seq_len=256, max_new_tokens=512]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +19.1% / MPE +19.1% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [google-t5/t5-base [encoder_seq_len=512, max_new_tokens=128]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +26.8% / MPE +26.8% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [google-t5/t5-base [encoder_seq_len=512, max_new_tokens=256]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +25.7% / MPE +25.7% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [google-t5/t5-base [encoder_seq_len=512, max_new_tokens=512]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +26.8% / MPE +26.8% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [google-t5/t5-small [encoder_seq_len=128, max_new_tokens=128]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +36.6% / MPE +36.6% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [google-t5/t5-small [encoder_seq_len=128, max_new_tokens=256]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +37.4% / MPE +37.4% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [google-t5/t5-small [encoder_seq_len=128, max_new_tokens=512]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +36.1% / MPE +36.1% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [google-t5/t5-small [encoder_seq_len=256, max_new_tokens=128]]: 오차율(|P−C|/C) 평균 ± 표준편차 38.3% ± - (n=1 조건)
      예측 vs A → MAPE +37.9% / MPE +37.9% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 +38.3% 높다
요약 [google-t5/t5-small [encoder_seq_len=256, max_new_tokens=256]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +35.9% / MPE +35.9% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [google-t5/t5-small [encoder_seq_len=256, max_new_tokens=512]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +34.5% / MPE +34.5% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [google-t5/t5-small [encoder_seq_len=512, max_new_tokens=128]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +36.3% / MPE +36.3% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [google-t5/t5-small [encoder_seq_len=512, max_new_tokens=256]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +35.0% / MPE +35.0% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [google-t5/t5-small [encoder_seq_len=512, max_new_tokens=512]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +34.7% / MPE +34.7% (n=6/6)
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
요약 [google/vit-large-patch16-224]: 오차율(|P−C|/C) 평균 ± 표준편차 1.3% ± - (n=1 조건)
      예측 vs A → MAPE +5.0% / MPE -1.4% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 -1.3% 낮다
요약 [microsoft/resnet-18 [resolution=128]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +41.7% / MPE +41.7% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [microsoft/resnet-18 [resolution=224]]: 오차율(|P−C|/C) 평균 ± 표준편차 2.4% ± - (n=1 조건)
      예측 vs A → MAPE +25.6% / MPE +25.6% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 +2.4% 높다
요약 [microsoft/resnet-18 [resolution=256]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +24.0% / MPE +24.0% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [microsoft/resnet-18 [resolution=512]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +18.9% / MPE +18.9% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [microsoft/resnet-50 [resolution=128]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +54.7% / MPE +54.7% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [microsoft/resnet-50 [resolution=224]]: 오차율(|P−C|/C) 평균 ± 표준편차 17.7% ± - (n=1 조건)
      예측 vs A → MAPE +37.2% / MPE +37.2% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 +17.7% 높다
요약 [microsoft/resnet-50 [resolution=256]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +34.7% / MPE +34.7% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [microsoft/resnet-50 [resolution=512]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +31.8% / MPE +31.8% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [openai-community/gpt2 [max_new_tokens=128, seq_len=128]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +20.4% / MPE +20.4% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [openai-community/gpt2 [max_new_tokens=128, seq_len=256]]: 오차율(|P−C|/C) 평균 ± 표준편차 23.1% ± - (n=1 조건)
      예측 vs A → MAPE +20.1% / MPE +20.1% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 +23.1% 높다
요약 [openai-community/gpt2 [max_new_tokens=128, seq_len=512]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE — / MPE — (n=0/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [openai-community/gpt2 [max_new_tokens=256, seq_len=128]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +20.3% / MPE +20.3% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [openai-community/gpt2 [max_new_tokens=256, seq_len=256]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +20.5% / MPE +20.5% (n=6/6)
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
      예측 vs A → MAPE +21.0% / MPE +21.0% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [openai-community/gpt2-medium [max_new_tokens=128, seq_len=256]]: 오차율(|P−C|/C) 평균 ± 표준편차 15.0% ± - (n=1 조건)
      예측 vs A → MAPE +19.4% / MPE +19.4% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 +15.0% 높다
요약 [openai-community/gpt2-medium [max_new_tokens=128, seq_len=512]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE — / MPE — (n=0/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [openai-community/gpt2-medium [max_new_tokens=256, seq_len=128]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +20.4% / MPE +20.4% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [openai-community/gpt2-medium [max_new_tokens=256, seq_len=256]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +19.6% / MPE +19.6% (n=6/6)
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
      예측 vs A → MAPE +10.3% / MPE +5.7% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [openai-community/gpt2-xl [max_new_tokens=128, seq_len=256]]: 오차율(|P−C|/C) 평균 ± 표준편차 8.3% ± - (n=1 조건)
      예측 vs A → MAPE +8.5% / MPE +8.1% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 +8.3% 높다
요약 [openai-community/gpt2-xl [max_new_tokens=128, seq_len=512]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE — / MPE — (n=0/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [openai-community/gpt2-xl [max_new_tokens=256, seq_len=128]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +9.3% / MPE +6.2% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [openai-community/gpt2-xl [max_new_tokens=256, seq_len=256]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +10.1% / MPE +8.6% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [openai-community/gpt2-xl [max_new_tokens=256, seq_len=512]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE — / MPE — (n=0/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [openai-community/gpt2-xl [max_new_tokens=512, seq_len=128]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE — / MPE — (n=0/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [openai-community/gpt2-xl [max_new_tokens=512, seq_len=256]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE — / MPE — (n=0/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [openai-community/gpt2-xl [max_new_tokens=512, seq_len=512]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE — / MPE — (n=0/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [전체]: 오차율(|P−C|/C) 평균 ± 표준편차 14.7% ± 10.6% (n=12 조건)
      예측 vs A → MAPE +21.8% / MPE +18.6% (n=450/564)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 +12.1% 높다

→ "예측 vs A" 가 유도식의 정확도.
→ "예측 vs C" 가 제품 사용자가 실제로 겪는 괴리.

## 2. 지연시간 (처리량 오차의 원인 진단)
| model | batch | pred_median | meas_median | err% | pred_p90 | meas_p90 | err% |
|---|---|---|---|---|---|---|---|
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=128] | 1 | 1799.06 | 1657.32 | +8.6% | 1823.21 | 1658.16 | +10.0% |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=128] | 8 | 1861.00 | 1714.92 | +8.5% | 1876.93 | 1718.99 | +9.2% |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=128] | 16 | 1868.31 | 1707.75 | +9.4% | 1934.76 | 1709.46 | +13.2% |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=128] | 32 | 1856.07 | 1739.19 | +6.7% | 1990.33 | 1741.32 | +14.3% |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=128] | 64 | 1918.04 | 1780.63 | +7.7% | 2338.07 | 1782.97 | +31.1% |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=128] | 128 | 2148.89 | 2136.76 | +0.6% | 3378.58 | 2137.67 | +58.0% |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=256] | 1 | 1796.49 | 1637.03 | +9.7% | 1825.74 | 1637.10 | +11.5% |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=256] | 8 | 1855.65 | 1723.42 | +7.7% | 1871.39 | 1724.24 | +8.5% |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=256] | 16 | 1876.92 | 1760.74 | +6.6% | 2040.69 | 1762.15 | +15.8% |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=256] | 32 | 1902.90 | 1785.70 | +6.6% | 2275.07 | 1800.55 | +26.4% |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=256] | 64 | 2059.71 | 1846.10 | +11.6% | 2966.25 | 1846.68 | +60.6% |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=256] | 128 | 2638.57 | 3038.16 | -13.2% | 4688.09 | 3038.46 | +54.3% |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=512] | 1 | 1768.70 | 1634.70 | +8.2% | 1806.84 | 1638.08 | +10.3% |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=512] | 8 | 1832.49 | 1719.77 | +6.6% | 1884.94 | 1720.02 | +9.6% |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=512] | 16 | 1893.56 | 1781.11 | +6.3% | 2300.96 | 1783.70 | +29.0% |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=512] | 32 | 2046.11 | 1809.35 | +13.1% | 2904.63 | 1811.80 | +60.3% |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=512] | 64 | 2446.48 | 2620.24 | -6.6% | 4221.24 | 2620.25 | +61.1% |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=512] | 128 | 3710.86 | 4849.45 | -23.5% | 7277.84 | 4849.90 | +50.1% |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=128] | 1 | 3596.69 | 3295.12 | +9.2% | 3650.21 | 3301.10 | +10.6% |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=128] | 8 | 3703.95 | 3405.42 | +8.8% | 3734.49 | 3406.39 | +9.6% |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=128] | 16 | 3709.66 | 3399.60 | +9.1% | 3937.89 | 3403.62 | +15.7% |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=128] | 32 | 3677.96 | 3442.67 | +6.8% | 4178.07 | 3445.14 | +21.3% |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=128] | 64 | 3782.15 | 3457.04 | +9.4% | 5099.59 | 3457.27 | +47.5% |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=128] | 128 | 4374.64 | 4773.19 | -8.3% | 7636.86 | 4775.78 | +59.9% |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=256] | 1 | 3591.53 | 3319.11 | +8.2% | 3655.25 | 3324.40 | +10.0% |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=256] | 8 | 3682.97 | 3421.30 | +7.6% | 3713.26 | 3422.50 | +8.5% |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=256] | 16 | 3703.22 | 3463.06 | +6.9% | 4125.15 | 3467.30 | +19.0% |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=256] | 32 | 3724.34 | 3455.71 | +7.8% | 4697.05 | 3456.14 | +35.9% |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=256] | 64 | 3946.90 | 3718.08 | +6.2% | 6233.02 | 3724.81 | +67.3% |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=256] | 128 | 5123.64 | 6427.00 | -20.3% | 10014.88 | 6427.12 | +55.8% |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=512] | 1 | 3538.86 | 3287.48 | +7.6% | 3613.93 | 3287.99 | +9.9% |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=512] | 8 | 3624.98 | 3418.05 | +6.1% | 3792.90 | 3428.45 | +10.6% |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=512] | 16 | 3701.08 | 3515.96 | +5.3% | 4650.41 | 3524.36 | +32.0% |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=512] | 32 | 3943.51 | 3493.26 | +12.9% | 5856.58 | 3493.57 | +67.6% |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=512] | 64 | 4621.50 | 5220.12 | -11.5% | 8414.21 | 5220.52 | +61.2% |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=512] | 128 | 6847.92 | 9622.04 | -28.8% | 14427.36 | 9622.83 | +49.9% |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=128] | 1 | 7185.90 | 6643.77 | +8.2% | 7311.29 | 6654.24 | +9.9% |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=128] | 8 | 7350.55 | 6815.21 | +7.9% | 7442.02 | 6829.59 | +9.0% |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=128] | 16 | 7358.50 | 6815.05 | +8.0% | 8221.71 | 6837.36 | +20.2% |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=128] | 32 | 7353.16 | 6799.50 | +8.1% | 9276.44 | 6803.46 | +36.3% |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=128] | 64 | 7658.92 | 7567.97 | +1.2% | 12110.71 | 7571.71 | +59.9% |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=128] | 128 | 9647.87 | 12267.08 | -21.4% | 19255.85 | 12267.50 | +57.0% |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=256] | 1 | 7182.04 | 6624.35 | +8.4% | 7320.06 | 6626.34 | +10.5% |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=256] | 8 | 7321.47 | 6826.18 | +7.3% | 7509.69 | 6828.82 | +10.0% |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=256] | 16 | 7356.38 | 6890.28 | +6.8% | 8673.98 | 6890.49 | +25.9% |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=256] | 32 | 7498.56 | 6767.24 | +10.8% | 10325.41 | 6767.85 | +52.6% |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=256] | 64 | 8111.52 | 8551.94 | -5.1% | 14170.37 | 8561.40 | +65.5% |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=256] | 128 | 11048.88 | 15296.01 | -27.8% | 23456.62 | 15297.75 | +53.3% |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=512] | 1 | 7083.85 | 6618.55 | +7.0% | 7232.86 | 6622.40 | +9.2% |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=512] | 8 | 7209.79 | 6863.34 | +5.0% | 7810.70 | 6863.45 | +13.8% |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=512] | 16 | 7346.92 | 7009.90 | +4.8% | 9799.63 | 7027.20 | +39.5% |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=512] | 32 | 7944.94 | 7130.94 | +11.4% | 12587.19 | 7167.20 | +75.6% |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=512] | 64 | 9527.97 | 11524.69 | -17.3% | 18146.01 | 11524.97 | +57.4% |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=512] | 128 | 14168.81 | 21186.40 | -33.1% | 31298.46 | 21186.66 | +47.7% |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=128] | 1 | 1428.41 | 1273.57 | +12.2% | 1440.42 | 1274.07 | +13.1% |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=128] | 8 | 1450.47 | 1322.87 | +9.6% | 1458.14 | 1324.14 | +10.1% |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=128] | 16 | 1449.60 | 1326.44 | +9.3% | 1499.27 | 1326.60 | +13.0% |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=128] | 32 | 1490.63 | 1376.05 | +8.3% | 1617.89 | 1376.11 | +17.6% |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=128] | 64 | 1514.93 | 1358.70 | +11.5% | 1867.19 | 1359.43 | +37.4% |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=128] | 128 | 1748.66 | 1710.63 | +2.2% | 2795.40 | 1710.69 | +63.4% |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=256] | 1 | 1429.61 | 1281.51 | +11.6% | 1441.64 | 1281.91 | +12.5% |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=256] | 8 | 1468.33 | 1315.00 | +11.7% | 1483.70 | 1315.50 | +12.8% |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=256] | 16 | 1468.82 | 1337.74 | +9.8% | 1576.65 | 1340.90 | +17.6% |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=256] | 32 | 1532.79 | 1395.85 | +9.8% | 1871.80 | 1396.86 | +34.0% |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=256] | 64 | 1667.27 | 1492.79 | +11.7% | 2490.19 | 1492.91 | +66.8% |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=256] | 128 | 2236.86 | 2569.90 | -13.0% | 3963.89 | 2570.14 | +54.2% |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=512] | 1 | 1408.33 | 1277.91 | +10.2% | 1421.27 | 1279.67 | +11.1% |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=512] | 8 | 1492.79 | 1334.36 | +11.9% | 1549.30 | 1335.51 | +16.0% |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=512] | 16 | 1518.53 | 1370.04 | +10.8% | 1793.61 | 1370.56 | +30.9% |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=512] | 32 | 1673.80 | 1425.60 | +17.4% | 2441.86 | 1426.27 | +71.2% |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=512] | 64 | 2094.04 | 2347.83 | -10.8% | 3762.99 | 2348.86 | +60.2% |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=512] | 128 | 3379.25 | 4241.70 | -20.3% | 6394.61 | 4241.97 | +50.7% |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=128] | 1 | 2857.91 | 2551.76 | +12.0% | 2881.91 | 2552.95 | +12.9% |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=128] | 8 | 2908.61 | 2617.52 | +11.1% | 2929.75 | 2620.97 | +11.8% |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=128] | 16 | 2887.64 | 2635.13 | +9.6% | 3041.07 | 2635.14 | +15.4% |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=128] | 32 | 2945.55 | 2705.89 | +8.9% | 3403.84 | 2706.06 | +25.8% |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=128] | 64 | 2999.44 | 2700.54 | +11.1% | 4164.32 | 2702.55 | +54.1% |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=128] | 128 | 3605.93 | 3981.54 | -9.4% | 6355.17 | 3981.86 | +59.6% |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=256] | 1 | 2860.22 | 2567.92 | +11.4% | 2884.24 | 2569.85 | +12.2% |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=256] | 8 | 2936.41 | 2629.69 | +11.7% | 2971.71 | 2629.78 | +13.0% |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=256] | 16 | 2904.14 | 2668.40 | +8.8% | 3171.08 | 2668.71 | +18.8% |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=256] | 32 | 2976.37 | 2729.28 | +9.1% | 3853.49 | 2733.35 | +41.0% |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=256] | 64 | 3184.91 | 3192.91 | -0.3% | 5288.74 | 3192.94 | +65.6% |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=256] | 128 | 4364.25 | 5535.26 | -21.2% | 8456.04 | 5535.61 | +52.8% |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=512] | 1 | 2816.73 | 2547.27 | +10.6% | 2841.67 | 2547.60 | +11.5% |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=512] | 8 | 2939.33 | 2632.57 | +11.7% | 3105.58 | 2633.05 | +17.9% |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=512] | 16 | 2945.91 | 2664.21 | +10.6% | 3605.01 | 2664.84 | +35.3% |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=512] | 32 | 3180.41 | 2799.37 | +13.6% | 4880.51 | 2800.33 | +74.3% |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=512] | 64 | 3895.99 | 4742.75 | -17.9% | 7425.53 | 4742.78 | +56.6% |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=512] | 128 | 6147.49 | 8551.31 | -28.1% | 12568.25 | 8553.39 | +46.9% |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=128] | 1 | 5717.68 | 5163.83 | +10.7% | 5765.67 | 5170.09 | +11.5% |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=128] | 8 | 5848.43 | 5300.92 | +10.3% | 5940.33 | 5305.93 | +12.0% |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=128] | 16 | 5760.78 | 5323.03 | +8.2% | 6319.22 | 5324.64 | +18.7% |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=128] | 32 | 5855.81 | 5354.96 | +9.4% | 7584.71 | 5360.23 | +41.5% |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=128] | 64 | 6139.60 | 6473.40 | -5.2% | 10217.54 | 6473.75 | +57.8% |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=128] | 128 | 8164.09 | 10603.57 | -23.0% | 16211.97 | 10604.64 | +52.9% |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=256] | 1 | 5721.70 | 5118.83 | +11.8% | 5769.71 | 5120.47 | +12.7% |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=256] | 8 | 5878.62 | 5219.88 | +12.6% | 6071.44 | 5241.01 | +15.8% |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=256] | 16 | 5789.35 | 5247.24 | +10.3% | 6667.08 | 5254.20 | +26.9% |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=256] | 32 | 5969.66 | 5360.75 | +11.4% | 8492.06 | 5362.03 | +58.4% |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=256] | 64 | 6610.16 | 7639.66 | -13.5% | 12206.70 | 7642.20 | +59.7% |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=256] | 128 | 9564.00 | 13501.23 | -29.2% | 19995.08 | 13501.85 | +48.1% |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=512] | 1 | 5633.48 | 5180.11 | +8.8% | 5682.41 | 5187.25 | +9.5% |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=512] | 8 | 5827.08 | 5332.00 | +9.3% | 6386.78 | 5334.68 | +19.7% |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=512] | 16 | 5833.13 | 5294.35 | +10.2% | 7612.77 | 5298.12 | +43.7% |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=512] | 32 | 6377.99 | 6108.37 | +4.4% | 10478.49 | 6108.55 | +71.5% |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=512] | 64 | 8040.42 | 10564.88 | -23.9% | 15976.49 | 10565.56 | +51.2% |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=512] | 128 | 12698.64 | 19150.41 | -33.7% | 27344.76 | 19152.34 | +42.8% |
| facebook/opt-125m [max_new_tokens=128, seq_len=128] | 1 | 405.76 | 490.39 | -17.3% | 442.56 | 490.73 | -9.8% |
| facebook/opt-125m [max_new_tokens=128, seq_len=128] | 8 | 420.28 | 497.46 | -15.5% | 462.05 | 498.71 | -7.4% |
| facebook/opt-125m [max_new_tokens=128, seq_len=128] | 16 | 419.88 | 501.45 | -16.3% | 454.38 | 503.52 | -9.8% |
| facebook/opt-125m [max_new_tokens=128, seq_len=128] | 32 | 439.61 | 507.54 | -13.4% | 494.99 | 510.05 | -3.0% |
| facebook/opt-125m [max_new_tokens=128, seq_len=128] | 64 | 474.05 | 574.46 | -17.5% | 612.46 | 575.17 | +6.5% |
| facebook/opt-125m [max_new_tokens=128, seq_len=128] | 128 | 579.33 | 704.03 | -17.7% | 915.01 | 704.05 | +30.0% |
| facebook/opt-125m [max_new_tokens=128, seq_len=256] | 1 | 406.47 | 502.36 | -19.1% | 442.83 | 502.55 | -11.9% |
| facebook/opt-125m [max_new_tokens=128, seq_len=256] | 8 | 421.26 | 510.38 | -17.5% | 459.55 | 510.65 | -10.0% |
| facebook/opt-125m [max_new_tokens=128, seq_len=256] | 16 | 428.36 | 513.77 | -16.6% | 492.06 | 515.12 | -4.5% |
| facebook/opt-125m [max_new_tokens=128, seq_len=256] | 32 | 455.52 | 561.61 | -18.9% | 583.80 | 561.69 | +3.9% |
| facebook/opt-125m [max_new_tokens=128, seq_len=256] | 64 | 553.90 | 673.29 | -17.7% | 815.30 | 673.71 | +21.0% |
| facebook/opt-125m [max_new_tokens=128, seq_len=256] | 128 | 819.47 | 919.98 | -10.9% | 1361.77 | 920.33 | +48.0% |
| facebook/opt-125m [max_new_tokens=128, seq_len=512] | 1 | 407.57 | 497.60 | -18.1% | 442.56 | 500.11 | -11.5% |
| facebook/opt-125m [max_new_tokens=128, seq_len=512] | 8 | 426.56 | 513.42 | -16.9% | 469.04 | 513.84 | -8.7% |
| facebook/opt-125m [max_new_tokens=128, seq_len=512] | 16 | 457.42 | 557.92 | -18.0% | 581.51 | 558.02 | +4.2% |
| facebook/opt-125m [max_new_tokens=128, seq_len=512] | 32 | 515.82 | 658.85 | -21.7% | 781.27 | 659.77 | +18.4% |
| facebook/opt-125m [max_new_tokens=128, seq_len=512] | 64 | 748.50 | 891.94 | -16.1% | 1237.10 | 893.41 | +38.5% |
| facebook/opt-125m [max_new_tokens=128, seq_len=512] | 128 | 1321.79 | 1337.53 | -1.2% | 2244.43 | 1338.42 | +67.7% |
| facebook/opt-125m [max_new_tokens=256, seq_len=128] | 1 | 811.66 | 994.90 | -18.4% | 885.06 | 995.66 | -11.1% |
| facebook/opt-125m [max_new_tokens=256, seq_len=128] | 8 | 839.89 | 1010.25 | -16.9% | 919.51 | 1011.60 | -9.1% |
| facebook/opt-125m [max_new_tokens=256, seq_len=128] | 16 | 844.28 | 1022.40 | -17.4% | 942.29 | 1023.24 | -7.9% |
| facebook/opt-125m [max_new_tokens=256, seq_len=128] | 32 | 885.04 | 1073.63 | -17.6% | 1068.79 | 1073.68 | -0.5% |
| facebook/opt-125m [max_new_tokens=256, seq_len=128] | 64 | 1005.09 | 1233.11 | -18.5% | 1405.74 | 1233.41 | +14.0% |
| facebook/opt-125m [max_new_tokens=256, seq_len=128] | 128 | 1349.10 | 1579.54 | -14.6% | 2229.26 | 1581.74 | +40.9% |
| facebook/opt-125m [max_new_tokens=256, seq_len=256] | 1 | 813.02 | 995.20 | -18.3% | 885.55 | 995.71 | -11.1% |
| facebook/opt-125m [max_new_tokens=256, seq_len=256] | 8 | 841.47 | 1014.54 | -17.1% | 913.55 | 1014.99 | -10.0% |
| facebook/opt-125m [max_new_tokens=256, seq_len=256] | 16 | 858.97 | 1037.08 | -17.2% | 1015.00 | 1037.32 | -2.2% |
| facebook/opt-125m [max_new_tokens=256, seq_len=256] | 32 | 910.32 | 1145.81 | -20.6% | 1240.08 | 1146.32 | +8.2% |
| facebook/opt-125m [max_new_tokens=256, seq_len=256] | 64 | 1150.31 | 1409.19 | -18.4% | 1797.29 | 1409.37 | +27.5% |
| facebook/opt-125m [max_new_tokens=256, seq_len=256] | 128 | 1796.46 | 1936.99 | -7.3% | 3090.79 | 1937.63 | +59.5% |
| facebook/opt-125m [max_new_tokens=256, seq_len=512] | 1 | 815.12 | 985.67 | -17.3% | 883.34 | 985.90 | -10.4% |
| facebook/opt-125m [max_new_tokens=256, seq_len=512] | 8 | 850.40 | 1016.30 | -16.3% | 954.70 | 1016.56 | -6.1% |
| facebook/opt-125m [max_new_tokens=256, seq_len=512] | 16 | 916.27 | 1104.84 | -17.1% | 1200.68 | 1109.62 | +8.2% |
| facebook/opt-125m [max_new_tokens=256, seq_len=512] | 32 | 1051.60 | 1309.43 | -19.7% | 1636.64 | 1309.81 | +25.0% |
| facebook/opt-125m [max_new_tokens=256, seq_len=512] | 64 | 1532.74 | 1773.08 | -13.6% | 2597.34 | 1773.30 | +46.5% |
| facebook/opt-125m [max_new_tokens=256, seq_len=512] | 128 | 2695.42 | 2666.99 | +1.1% | 4663.38 | 2669.18 | +74.7% |
| facebook/opt-125m [max_new_tokens=512, seq_len=128] | 1 | 1625.11 | 2008.63 | -19.1% | 1769.72 | 2011.03 | -12.0% |
| facebook/opt-125m [max_new_tokens=512, seq_len=128] | 8 | 1680.43 | 2047.43 | -17.9% | 1835.43 | 2052.51 | -10.6% |
| facebook/opt-125m [max_new_tokens=512, seq_len=128] | 16 | 1715.78 | 2113.60 | -18.8% | 2031.90 | 2113.70 | -3.9% |
| facebook/opt-125m [max_new_tokens=512, seq_len=128] | 32 | 1823.66 | 2302.72 | -20.8% | 2475.03 | 2305.34 | +7.4% |
| facebook/opt-125m [max_new_tokens=512, seq_len=128] | 64 | 2282.08 | 2803.58 | -18.6% | 3558.96 | 2804.61 | +26.9% |
| facebook/opt-125m [max_new_tokens=512, seq_len=128] | 128 | 3504.52 | 3796.92 | -7.7% | 6056.52 | 3805.22 | +59.2% |
| facebook/opt-125m [max_new_tokens=512, seq_len=256] | 1 | 1627.64 | 1985.25 | -18.0% | 1768.44 | 2007.34 | -11.9% |
| facebook/opt-125m [max_new_tokens=512, seq_len=256] | 8 | 1686.78 | 2030.14 | -16.9% | 1862.55 | 2043.62 | -8.9% |
| facebook/opt-125m [max_new_tokens=512, seq_len=256] | 16 | 1759.86 | 2149.58 | -18.1% | 2201.85 | 2150.01 | +2.4% |
| facebook/opt-125m [max_new_tokens=512, seq_len=256] | 32 | 1932.57 | 2441.60 | -20.8% | 2846.46 | 2442.52 | +16.5% |
| facebook/opt-125m [max_new_tokens=512, seq_len=256] | 64 | 2616.23 | 3098.95 | -15.6% | 4329.77 | 3122.40 | +38.7% |
| facebook/opt-125m [max_new_tokens=512, seq_len=256] | 128 | 4349.58 | 4452.61 | -2.3% | 7608.95 | 4454.64 | +70.8% |
| facebook/opt-125m [max_new_tokens=512, seq_len=512] | 1 | 1631.70 | 1960.15 | -16.8% | 1760.88 | 1963.55 | -10.3% |
| facebook/opt-125m [max_new_tokens=512, seq_len=512] | 8 | 1705.21 | 2041.75 | -16.5% | 1994.19 | 2049.87 | -2.7% |
| facebook/opt-125m [max_new_tokens=512, seq_len=512] | 16 | 1884.93 | 2271.31 | -17.0% | 2598.81 | 2271.50 | +14.4% |
| facebook/opt-125m [max_new_tokens=512, seq_len=512] | 32 | 2280.65 | 2763.25 | -17.5% | 3665.73 | 2764.44 | +32.6% |
| facebook/opt-125m [max_new_tokens=512, seq_len=512] | 64 | 3414.64 | 3781.22 | -9.7% | 5887.58 | 3782.42 | +55.7% |
| facebook/opt-125m [max_new_tokens=512, seq_len=512] | 128 | 6030.61 | 5860.80 | +2.9% | 10466.07 | 5861.46 | +78.6% |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=128] | 1 | 2013.14 | 2180.07 | -7.7% | 2019.27 | 2180.95 | -7.4% |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=128] | 8 | 2050.31 | 2295.62 | -10.7% | 2094.31 | 2297.21 | -8.8% |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=128] | 16 | 2058.39 | 2311.88 | -11.0% | 2182.27 | 2312.34 | -5.6% |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=128] | 32 | 2081.37 | 2324.29 | -10.5% | 2624.93 | 2326.39 | +12.8% |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=128] | 64 | 2465.48 | 2656.53 | -7.2% | 3660.22 | 2657.43 | +37.7% |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=128] | 128 | 3342.37 | 4953.16 | -32.5% | 5746.64 | 4953.29 | +16.0% |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=256] | 1 | 4021.45 | 4397.62 | -8.6% | 4033.32 | 4398.92 | -8.3% |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=256] | 8 | 4089.91 | 4650.84 | -12.1% | 4299.51 | 4656.20 | -7.7% |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=256] | 16 | 4153.74 | 4695.49 | -11.5% | 4704.19 | 4698.83 | +0.1% |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=256] | 32 | 4393.41 | 4668.53 | -5.9% | 6117.88 | 4670.17 | +31.0% |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=256] | 64 | 5752.81 | 6123.45 | -6.1% | 9142.27 | 6233.69 | +46.7% |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=256] | 128 | 8696.70 | 11686.62 | -25.6% | 14920.85 | 11687.50 | +27.7% |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=512] | 1 | 8038.06 | 8812.91 | -8.8% | 8062.72 | 8818.88 | -8.6% |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=512] | 8 | 8167.75 | 9329.79 | -12.5% | 9226.22 | 9331.66 | -1.1% |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=512] | 16 | 8698.92 | 9266.76 | -6.1% | 11224.68 | 9274.14 | +21.0% |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=512] | 32 | 10680.45 | 10473.53 | +2.0% | 16236.17 | 10484.20 | +54.9% |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=512] | 64 | 15777.52 | 16126.32 | -2.2% | 25996.08 | 16131.51 | +61.2% |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=512] | 128 | 26084.78 | 31097.12 | -16.1% | 43358.13 | 31097.39 | +39.4% |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=128] | 1 | 2012.38 | 2191.44 | -8.2% | 2019.98 | 2191.70 | -7.8% |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=128] | 8 | 2063.22 | 2322.66 | -11.2% | 2129.97 | 2322.73 | -8.3% |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=128] | 16 | 2088.20 | 2340.23 | -10.8% | 2355.39 | 2340.42 | +0.6% |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=128] | 32 | 2147.31 | 2455.81 | -12.6% | 3246.28 | 2457.44 | +32.1% |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=128] | 64 | 2755.30 | 4232.12 | -34.9% | 4777.02 | 4232.35 | +12.9% |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=128] | 128 | 4211.71 | 7996.23 | -47.3% | 8045.05 | 7996.35 | +0.6% |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=256] | 1 | 4020.69 | 4362.48 | -7.8% | 4035.12 | 4368.13 | -7.6% |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=256] | 8 | 4102.83 | 4612.64 | -11.1% | 4379.09 | 4613.68 | -5.1% |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=256] | 16 | 4190.85 | 4583.91 | -8.6% | 5118.44 | 4599.80 | +11.3% |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=256] | 32 | 4480.15 | 5066.73 | -11.6% | 7292.02 | 5170.13 | +41.0% |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=256] | 64 | 6342.78 | 9261.02 | -31.5% | 11233.79 | 9262.26 | +21.3% |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=256] | 128 | 10165.55 | 17456.35 | -41.8% | 19225.73 | 17457.71 | +10.1% |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=512] | 1 | 8037.30 | 8779.78 | -8.5% | 8065.40 | 8781.30 | -8.2% |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=512] | 8 | 8180.66 | 9328.81 | -12.3% | 9395.87 | 9329.29 | +0.7% |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=512] | 16 | 8794.71 | 9226.09 | -4.7% | 12121.43 | 9230.28 | +31.3% |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=512] | 32 | 10934.54 | 12122.47 | -9.8% | 18516.00 | 12132.11 | +52.6% |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=512] | 64 | 16967.91 | 22290.81 | -23.9% | 30037.17 | 22291.14 | +34.7% |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=512] | 128 | 28752.79 | 42321.80 | -32.1% | 51676.06 | 42322.93 | +22.1% |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=128] | 1 | 1992.58 | 2206.86 | -9.7% | 2001.19 | 2207.48 | -9.3% |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=128] | 8 | 2085.75 | 2367.01 | -11.9% | 2338.35 | 2369.28 | -1.3% |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=128] | 16 | 2153.61 | 2397.87 | -10.2% | 2984.76 | 2398.37 | +24.4% |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=128] | 32 | 2454.68 | 3896.05 | -37.0% | 4417.92 | 3896.85 | +13.4% |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=128] | 64 | 3706.32 | 7066.62 | -47.6% | 7184.94 | 7067.45 | +1.7% |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=128] | 128 | 6025.42 | 13509.37 | -55.4% | 11068.73 | 13509.74 | -18.1% |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=256] | 1 | 3979.14 | 4374.32 | -9.0% | 3994.59 | 4374.86 | -8.7% |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=256] | 8 | 4101.61 | 4616.88 | -11.2% | 4822.81 | 4622.59 | +4.3% |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=256] | 16 | 4257.43 | 4664.21 | -8.7% | 6286.77 | 4670.67 | +34.6% |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=256] | 32 | 5067.43 | 7915.37 | -36.0% | 9445.95 | 7916.75 | +19.3% |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=256] | 64 | 7892.70 | 14507.83 | -45.6% | 15660.54 | 14508.01 | +7.9% |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=256] | 128 | 13081.04 | 27646.10 | -52.7% | 24488.53 | 27648.32 | -11.4% |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=512] | 1 | 7952.25 | 8723.80 | -8.8% | 7981.37 | 8724.28 | -8.5% |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=512] | 8 | 8133.33 | 9183.10 | -11.4% | 10311.46 | 9192.09 | +12.2% |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=512] | 16 | 9007.16 | 9843.16 | -8.5% | 14367.98 | 9878.58 | +45.4% |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=512] | 32 | 12092.24 | 17648.24 | -31.5% | 22634.80 | 17652.67 | +28.2% |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=512] | 64 | 19715.87 | 32363.35 | -39.1% | 38501.85 | 32378.68 | +18.9% |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=512] | 128 | 33872.06 | 61875.95 | -45.3% | 61417.40 | 61877.66 | -0.7% |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=128] | 1 | 950.74 | 1164.31 | -18.3% | 997.92 | 1164.40 | -14.3% |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=128] | 8 | 1000.72 | 1212.04 | -17.4% | 1018.94 | 1212.45 | -16.0% |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=128] | 16 | 1013.70 | 1209.87 | -16.2% | 1016.19 | 1210.29 | -16.0% |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=128] | 32 | 1013.61 | 1213.53 | -16.5% | 1015.86 | 1214.33 | -16.3% |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=128] | 64 | 1017.61 | 1223.04 | -16.8% | 1022.52 | 1223.36 | -16.4% |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=128] | 128 | 1029.61 | 1229.35 | -16.2% | 1165.30 | 1229.74 | -5.2% |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=256] | 1 | 1912.14 | 2347.19 | -18.5% | 2005.94 | 2347.67 | -14.6% |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=256] | 8 | 2011.03 | 2444.48 | -17.7% | 2031.16 | 2445.52 | -16.9% |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=256] | 16 | 2022.63 | 2454.66 | -17.6% | 2027.59 | 2455.85 | -17.4% |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=256] | 32 | 2021.85 | 2467.35 | -18.1% | 2041.09 | 2467.49 | -17.3% |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=256] | 64 | 2030.74 | 2468.10 | -17.7% | 2120.62 | 2468.37 | -14.1% |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=256] | 128 | 2100.93 | 2466.28 | -14.8% | 2641.39 | 2466.56 | +7.1% |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=512] | 1 | 3835.49 | 4670.55 | -17.9% | 4022.56 | 4672.35 | -13.9% |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=512] | 8 | 4031.27 | 4853.00 | -16.9% | 4055.22 | 4853.91 | -16.5% |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=512] | 16 | 4039.58 | 4864.47 | -17.0% | 4049.48 | 4865.69 | -16.8% |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=512] | 32 | 4038.51 | 4891.91 | -17.4% | 4180.92 | 4892.26 | -14.5% |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=512] | 64 | 4078.90 | 4903.77 | -16.8% | 4836.68 | 4910.09 | -1.5% |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=512] | 128 | 4613.08 | 4966.39 | -7.1% | 6843.00 | 4973.15 | +37.6% |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=128] | 1 | 957.49 | 1178.59 | -18.8% | 998.54 | 1179.74 | -15.4% |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=128] | 8 | 1000.53 | 1224.75 | -18.3% | 1018.77 | 1224.98 | -16.8% |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=128] | 16 | 1014.74 | 1229.96 | -17.5% | 1017.27 | 1230.23 | -17.3% |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=128] | 32 | 1021.01 | 1240.63 | -17.7% | 1026.80 | 1242.47 | -17.4% |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=128] | 64 | 1036.27 | 1248.24 | -17.0% | 1079.84 | 1248.66 | -13.5% |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=128] | 128 | 1085.38 | 1266.76 | -14.3% | 1402.61 | 1267.24 | +10.7% |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=256] | 1 | 1930.94 | 2355.69 | -18.0% | 2007.16 | 2356.59 | -14.8% |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=256] | 8 | 2011.65 | 2444.10 | -17.7% | 2031.80 | 2444.18 | -16.9% |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=256] | 16 | 2024.65 | 2455.38 | -17.5% | 2029.66 | 2457.84 | -17.4% |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=256] | 32 | 2030.83 | 2476.96 | -18.0% | 2065.12 | 2477.36 | -16.6% |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=256] | 64 | 2050.29 | 2481.68 | -17.4% | 2258.21 | 2482.91 | -9.1% |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=256] | 128 | 2183.43 | 2473.37 | -11.7% | 3101.91 | 2473.92 | +25.4% |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=512] | 1 | 3878.34 | 4666.06 | -16.9% | 4024.93 | 4668.21 | -13.8% |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=512] | 8 | 4032.38 | 4854.07 | -16.9% | 4056.35 | 4860.45 | -16.5% |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=512] | 16 | 4043.54 | 4889.71 | -17.3% | 4053.48 | 4890.87 | -17.1% |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=512] | 32 | 4049.89 | 4922.34 | -17.7% | 4299.92 | 4924.74 | -12.7% |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=512] | 64 | 4099.47 | 4901.37 | -16.4% | 5183.76 | 4901.55 | +5.8% |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=512] | 128 | 4771.17 | 5334.49 | -10.6% | 7749.27 | 5334.56 | +45.3% |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=128] | 1 | 950.02 | 1181.51 | -19.6% | 984.55 | 1181.89 | -16.7% |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=128] | 8 | 987.64 | 1231.44 | -19.8% | 1007.40 | 1233.78 | -18.3% |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=128] | 16 | 1012.32 | 1258.40 | -19.6% | 1018.33 | 1259.21 | -19.1% |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=128] | 32 | 1033.10 | 1277.68 | -19.1% | 1059.76 | 1277.90 | -17.1% |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=128] | 64 | 1083.12 | 1301.42 | -16.8% | 1304.99 | 1303.19 | +0.1% |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=128] | 128 | 1187.50 | 1706.11 | -30.4% | 1959.68 | 1706.48 | +14.8% |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=256] | 1 | 1909.91 | 2325.36 | -17.9% | 1979.10 | 2325.53 | -14.9% |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=256] | 8 | 1984.59 | 2427.68 | -18.3% | 2006.26 | 2429.79 | -17.4% |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=256] | 16 | 2007.23 | 2455.82 | -18.3% | 2015.71 | 2456.87 | -18.0% |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=256] | 32 | 2028.80 | 2461.18 | -17.6% | 2134.11 | 2465.42 | -13.4% |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=256] | 64 | 2085.54 | 2475.74 | -15.8% | 2692.33 | 2478.69 | +8.6% |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=256] | 128 | 2278.79 | 3362.28 | -32.2% | 4085.32 | 3363.98 | +21.4% |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=512] | 1 | 3829.22 | 4710.53 | -18.7% | 3967.76 | 4714.66 | -15.8% |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=512] | 8 | 3977.05 | 4915.23 | -19.1% | 4002.53 | 4917.95 | -18.6% |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=512] | 16 | 3997.18 | 4992.14 | -19.9% | 4010.60 | 4996.52 | -19.7% |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=512] | 32 | 4019.64 | 4993.72 | -19.5% | 4546.88 | 5007.86 | -9.2% |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=512] | 64 | 4107.67 | 4964.15 | -17.3% | 6035.58 | 4966.05 | +21.5% |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=512] | 128 | 5002.45 | 7228.84 | -30.8% | 9586.02 | 7231.69 | +32.6% |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=128] | 1 | 489.47 | 654.94 | -25.3% | 494.92 | 655.00 | -24.4% |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=128] | 8 | 497.75 | 686.36 | -27.5% | 511.54 | 687.70 | -25.6% |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=128] | 16 | 500.81 | 687.72 | -27.2% | 512.61 | 687.81 | -25.5% |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=128] | 32 | 503.86 | 690.32 | -27.0% | 519.13 | 691.15 | -24.9% |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=128] | 64 | 508.39 | 695.89 | -26.9% | 528.92 | 696.13 | -24.0% |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=128] | 128 | 509.98 | 696.43 | -26.8% | 557.77 | 696.56 | -19.9% |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=256] | 1 | 975.50 | 1320.46 | -26.1% | 987.53 | 1321.58 | -25.3% |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=256] | 8 | 993.00 | 1380.87 | -28.1% | 1028.00 | 1381.72 | -25.6% |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=256] | 16 | 998.31 | 1380.63 | -27.7% | 1029.18 | 1381.97 | -25.5% |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=256] | 32 | 1007.03 | 1389.58 | -27.5% | 1038.86 | 1390.73 | -25.3% |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=256] | 64 | 1019.87 | 1397.87 | -27.0% | 1075.94 | 1399.67 | -23.1% |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=256] | 128 | 1032.12 | 1412.00 | -26.9% | 1193.36 | 1412.71 | -15.5% |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=512] | 1 | 1952.77 | 2637.23 | -26.0% | 1977.12 | 2639.59 | -25.1% |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=512] | 8 | 1985.01 | 2750.80 | -27.8% | 2059.91 | 2750.88 | -25.1% |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=512] | 16 | 1996.38 | 2760.18 | -27.7% | 2074.27 | 2761.16 | -24.9% |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=512] | 32 | 2022.33 | 2778.47 | -27.2% | 2104.16 | 2779.56 | -24.3% |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=512] | 64 | 2044.07 | 2798.16 | -26.9% | 2243.45 | 2798.63 | -19.8% |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=512] | 128 | 2141.69 | 2788.04 | -23.2% | 2839.92 | 2788.22 | +1.9% |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=128] | 1 | 490.01 | 661.53 | -25.9% | 496.06 | 666.79 | -25.6% |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=128] | 8 | 500.18 | 699.72 | -28.5% | 511.57 | 700.03 | -26.9% |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=128] | 16 | 503.32 | 697.73 | -27.9% | 512.59 | 698.04 | -26.6% |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=128] | 32 | 503.13 | 706.41 | -28.8% | 531.68 | 706.65 | -24.8% |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=128] | 64 | 510.93 | 703.87 | -27.4% | 536.97 | 704.53 | -23.8% |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=128] | 128 | 523.83 | 711.65 | -26.4% | 609.05 | 711.72 | -14.4% |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=256] | 1 | 976.56 | 1310.87 | -25.5% | 990.39 | 1311.98 | -24.5% |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=256] | 8 | 995.59 | 1372.45 | -27.5% | 1027.18 | 1372.49 | -25.2% |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=256] | 16 | 1006.80 | 1375.67 | -26.8% | 1029.17 | 1376.55 | -25.2% |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=256] | 32 | 1004.98 | 1388.19 | -27.6% | 1062.13 | 1388.42 | -23.5% |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=256] | 64 | 1022.55 | 1390.45 | -26.5% | 1096.26 | 1390.70 | -21.2% |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=256] | 128 | 1049.31 | 1393.06 | -24.7% | 1299.59 | 1393.07 | -6.7% |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=512] | 1 | 1954.68 | 2621.45 | -25.4% | 1982.40 | 2622.53 | -24.4% |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=512] | 8 | 1987.75 | 2741.82 | -27.5% | 2058.45 | 2743.09 | -25.0% |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=512] | 16 | 2023.38 | 2742.08 | -26.2% | 2075.06 | 2748.07 | -24.5% |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=512] | 32 | 2019.84 | 2761.62 | -26.9% | 2146.23 | 2763.12 | -22.3% |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=512] | 64 | 2047.48 | 2777.93 | -26.3% | 2315.04 | 2779.17 | -16.7% |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=512] | 128 | 2172.99 | 2756.02 | -21.2% | 3062.46 | 2756.72 | +11.1% |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=128] | 1 | 489.87 | 661.66 | -26.0% | 495.40 | 661.72 | -25.1% |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=128] | 8 | 500.82 | 692.24 | -27.7% | 511.47 | 692.25 | -26.1% |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=128] | 16 | 501.43 | 695.09 | -27.9% | 527.18 | 695.26 | -24.2% |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=128] | 32 | 510.13 | 707.52 | -27.9% | 546.15 | 707.97 | -22.9% |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=128] | 64 | 529.58 | 721.11 | -26.6% | 581.27 | 721.27 | -19.4% |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=128] | 128 | 568.53 | 746.60 | -23.9% | 778.87 | 746.60 | +4.3% |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=256] | 1 | 976.31 | 1310.48 | -25.5% | 988.40 | 1311.40 | -24.6% |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=256] | 8 | 997.24 | 1369.90 | -27.2% | 1026.80 | 1370.44 | -25.1% |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=256] | 16 | 999.78 | 1377.61 | -27.4% | 1055.07 | 1378.27 | -23.4% |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=256] | 32 | 1012.30 | 1392.46 | -27.3% | 1085.30 | 1392.50 | -22.1% |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=256] | 64 | 1043.24 | 1400.86 | -25.5% | 1170.66 | 1404.81 | -16.7% |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=256] | 128 | 1098.62 | 1411.97 | -22.2% | 1609.85 | 1413.94 | +13.9% |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=512] | 1 | 1954.35 | 2632.38 | -25.8% | 1978.67 | 2632.44 | -24.8% |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=512] | 8 | 1989.56 | 2753.09 | -27.7% | 2055.74 | 2754.28 | -25.4% |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=512] | 16 | 2012.24 | 2765.65 | -27.2% | 2117.01 | 2766.67 | -23.5% |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=512] | 32 | 2027.40 | 2786.19 | -27.2% | 2199.81 | 2787.18 | -21.1% |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=512] | 64 | 2084.88 | 2796.77 | -25.5% | 2482.81 | 2800.81 | -11.4% |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=512] | 128 | 2259.05 | 2846.75 | -20.6% | 3654.54 | 2846.97 | +28.4% |
| google/mobilenet_v2_1.0_224 [resolution=128] | 1 | — | 3.66 | — | — | 3.92 | — |
| google/mobilenet_v2_1.0_224 [resolution=128] | 8 | — | 3.63 | — | — | 3.67 | — |
| google/mobilenet_v2_1.0_224 [resolution=128] | 16 | — | 3.65 | — | — | 3.70 | — |
| google/mobilenet_v2_1.0_224 [resolution=128] | 32 | — | 3.67 | — | — | 3.72 | — |
| google/mobilenet_v2_1.0_224 [resolution=128] | 64 | — | 3.74 | — | — | 3.76 | — |
| google/mobilenet_v2_1.0_224 [resolution=128] | 128 | — | 3.77 | — | — | 3.78 | — |
| google/mobilenet_v2_1.0_224 [resolution=224] | 1 | — | 3.57 | — | — | 3.59 | — |
| google/mobilenet_v2_1.0_224 [resolution=224] | 8 | — | 3.56 | — | — | 3.58 | — |
| google/mobilenet_v2_1.0_224 [resolution=224] | 16 | — | 3.62 | — | — | 3.66 | — |
| google/mobilenet_v2_1.0_224 [resolution=224] | 32 | — | 3.63 | — | — | 3.64 | — |
| google/mobilenet_v2_1.0_224 [resolution=224] | 64 | — | 4.67 | — | — | 4.68 | — |
| google/mobilenet_v2_1.0_224 [resolution=224] | 128 | — | 10.84 | — | — | 10.86 | — |
| google/mobilenet_v2_1.0_224 [resolution=256] | 1 | — | 3.54 | — | — | 3.55 | — |
| google/mobilenet_v2_1.0_224 [resolution=256] | 8 | — | 3.53 | — | — | 3.60 | — |
| google/mobilenet_v2_1.0_224 [resolution=256] | 16 | — | 3.59 | — | — | 3.63 | — |
| google/mobilenet_v2_1.0_224 [resolution=256] | 32 | — | 3.45 | — | — | 3.48 | — |
| google/mobilenet_v2_1.0_224 [resolution=256] | 64 | — | 6.19 | — | — | 6.20 | — |
| google/mobilenet_v2_1.0_224 [resolution=256] | 128 | — | 13.93 | — | — | 13.93 | — |
| google/mobilenet_v2_1.0_224 [resolution=512] | 1 | — | 3.55 | — | — | 3.58 | — |
| google/mobilenet_v2_1.0_224 [resolution=512] | 8 | — | 3.49 | — | — | 3.49 | — |
| google/mobilenet_v2_1.0_224 [resolution=512] | 16 | — | 5.74 | — | — | 5.77 | — |
| google/mobilenet_v2_1.0_224 [resolution=512] | 32 | — | 12.71 | — | — | 12.71 | — |
| google/mobilenet_v2_1.0_224 [resolution=512] | 64 | — | 28.93 | — | — | 28.94 | — |
| google/mobilenet_v2_1.0_224 [resolution=512] | 128 | — | 65.90 | — | — | 65.96 | — |
| google/vit-large-patch16-224 | 1 | 4.29 | 4.36 | -1.6% | 4.72 | 4.36 | +8.2% |
| google/vit-large-patch16-224 | 8 | 7.03 | 5.98 | +17.5% | 7.80 | 5.99 | +30.3% |
| google/vit-large-patch16-224 | 16 | 10.39 | 10.64 | -2.3% | 11.43 | 10.65 | +7.4% |
| google/vit-large-patch16-224 | 32 | 17.40 | 17.19 | +1.2% | 19.14 | 17.22 | +11.2% |
| google/vit-large-patch16-224 | 64 | 30.94 | 33.11 | -6.6% | 34.03 | 33.11 | +2.8% |
| google/vit-large-patch16-224 | 128 | 63.73 | 61.79 | +3.1% | 70.10 | 61.82 | +13.4% |
| microsoft/resnet-18 [resolution=128] | 1 | 0.81 | 1.37 | -40.5% | 0.93 | 1.37 | -32.5% |
| microsoft/resnet-18 [resolution=128] | 8 | 0.84 | 1.40 | -40.5% | 0.97 | 1.60 | -39.7% |
| microsoft/resnet-18 [resolution=128] | 16 | 0.86 | 1.38 | -37.6% | 1.03 | 1.42 | -27.5% |
| microsoft/resnet-18 [resolution=128] | 32 | 0.97 | 1.36 | -28.5% | 1.26 | 1.39 | -9.3% |
| microsoft/resnet-18 [resolution=128] | 64 | 1.30 | 1.41 | -7.8% | 1.73 | 1.59 | +8.5% |
| microsoft/resnet-18 [resolution=128] | 128 | 2.15 | 2.28 | -5.5% | 2.75 | 2.28 | +20.9% |
| microsoft/resnet-18 [resolution=224] | 1 | 0.86 | 1.39 | -38.2% | 0.97 | 1.45 | -33.4% |
| microsoft/resnet-18 [resolution=224] | 8 | 0.96 | 1.42 | -32.2% | 1.18 | 1.47 | -20.1% |
| microsoft/resnet-18 [resolution=224] | 16 | 1.19 | 1.42 | -16.6% | 1.52 | 1.44 | +5.8% |
| microsoft/resnet-18 [resolution=224] | 32 | 1.73 | 1.80 | -3.5% | 2.17 | 1.80 | +20.5% |
| microsoft/resnet-18 [resolution=224] | 64 | 3.07 | 3.43 | -10.6% | 4.03 | 3.43 | +17.3% |
| microsoft/resnet-18 [resolution=224] | 128 | 5.88 | 6.39 | -8.0% | 7.56 | 6.40 | +18.2% |
| microsoft/resnet-18 [resolution=256] | 1 | 0.82 | 1.38 | -40.8% | 0.92 | 1.41 | -34.9% |
| microsoft/resnet-18 [resolution=256] | 8 | 0.98 | 1.39 | -29.8% | 1.26 | 1.40 | -9.4% |
| microsoft/resnet-18 [resolution=256] | 16 | 1.29 | 1.40 | -8.2% | 1.69 | 1.58 | +6.5% |
| microsoft/resnet-18 [resolution=256] | 32 | 2.10 | 2.18 | -4.0% | 2.67 | 2.20 | +21.4% |
| microsoft/resnet-18 [resolution=256] | 64 | 3.82 | 4.29 | -11.0% | 5.07 | 4.31 | +17.6% |
| microsoft/resnet-18 [resolution=256] | 128 | 7.76 | 8.32 | -6.6% | 9.94 | 8.33 | +19.4% |
| microsoft/resnet-18 [resolution=512] | 1 | 0.86 | 1.37 | -37.2% | 1.04 | 1.40 | -25.5% |
| microsoft/resnet-18 [resolution=512] | 8 | 2.11 | 2.21 | -4.8% | 2.66 | 2.22 | +20.2% |
| microsoft/resnet-18 [resolution=512] | 16 | 3.81 | 4.25 | -10.2% | 4.95 | 4.26 | +16.1% |
| microsoft/resnet-18 [resolution=512] | 32 | 7.67 | 8.29 | -7.5% | 9.72 | 8.30 | +17.1% |
| microsoft/resnet-18 [resolution=512] | 64 | 15.87 | 18.15 | -12.6% | 20.75 | 18.21 | +14.0% |
| microsoft/resnet-18 [resolution=512] | 128 | 32.64 | 37.71 | -13.4% | 42.06 | 37.72 | +11.5% |
| microsoft/resnet-50 [resolution=128] | 1 | 1.75 | 3.20 | -45.2% | 2.03 | 3.23 | -37.1% |
| microsoft/resnet-50 [resolution=128] | 8 | 1.83 | 3.23 | -43.4% | 2.24 | 3.44 | -34.8% |
| microsoft/resnet-50 [resolution=128] | 16 | 1.92 | 3.21 | -40.3% | 2.39 | 3.23 | -26.0% |
| microsoft/resnet-50 [resolution=128] | 32 | 2.13 | 3.21 | -33.6% | 2.77 | 3.22 | -13.9% |
| microsoft/resnet-50 [resolution=128] | 64 | 2.84 | 3.44 | -17.3% | 3.88 | 3.47 | +12.0% |
| microsoft/resnet-50 [resolution=128] | 128 | 4.99 | 6.51 | -23.3% | 6.48 | 6.51 | -0.5% |
| microsoft/resnet-50 [resolution=224] | 1 | 1.92 | 3.19 | -39.9% | 2.21 | 3.20 | -30.8% |
| microsoft/resnet-50 [resolution=224] | 8 | 2.11 | 3.21 | -34.2% | 2.61 | 3.23 | -19.3% |
| microsoft/resnet-50 [resolution=224] | 16 | 2.55 | 3.18 | -19.8% | 3.23 | 3.22 | +0.3% |
| microsoft/resnet-50 [resolution=224] | 32 | 3.93 | 4.65 | -15.5% | 4.88 | 4.67 | +4.5% |
| microsoft/resnet-50 [resolution=224] | 64 | 7.83 | 10.24 | -23.6% | 9.92 | 10.26 | -3.4% |
| microsoft/resnet-50 [resolution=224] | 128 | 16.76 | 21.91 | -23.5% | 19.88 | 21.92 | -9.3% |
| microsoft/resnet-50 [resolution=256] | 1 | 1.81 | 3.18 | -43.1% | 2.13 | 3.21 | -33.6% |
| microsoft/resnet-50 [resolution=256] | 8 | 2.13 | 3.29 | -35.1% | 2.75 | 3.30 | -16.7% |
| microsoft/resnet-50 [resolution=256] | 16 | 2.81 | 3.07 | -8.5% | 3.65 | 3.12 | +16.8% |
| microsoft/resnet-50 [resolution=256] | 32 | 4.85 | 5.73 | -15.4% | 6.09 | 5.84 | +4.3% |
| microsoft/resnet-50 [resolution=256] | 64 | 10.26 | 12.75 | -19.6% | 12.86 | 12.75 | +0.8% |
| microsoft/resnet-50 [resolution=256] | 128 | 22.38 | 28.30 | -20.9% | 26.49 | 28.32 | -6.5% |
| microsoft/resnet-50 [resolution=512] | 1 | 1.91 | 3.17 | -39.6% | 2.39 | 3.22 | -25.6% |
| microsoft/resnet-50 [resolution=512] | 8 | 4.89 | 5.65 | -13.5% | 6.04 | 5.65 | +6.8% |
| microsoft/resnet-50 [resolution=512] | 16 | 10.30 | 12.51 | -17.6% | 12.36 | 12.51 | -1.2% |
| microsoft/resnet-50 [resolution=512] | 32 | 22.11 | 27.82 | -20.5% | 25.57 | 27.82 | -8.1% |
| microsoft/resnet-50 [resolution=512] | 64 | 46.61 | 60.80 | -23.3% | 54.14 | 60.81 | -11.0% |
| microsoft/resnet-50 [resolution=512] | 128 | 95.14 | 125.55 | -24.2% | 110.73 | 125.55 | -11.8% |
| openai-community/gpt2 [max_new_tokens=128, seq_len=128] | 1 | 365.99 | 441.97 | -17.2% | 374.62 | 442.58 | -15.4% |
| openai-community/gpt2 [max_new_tokens=128, seq_len=128] | 8 | 368.52 | 449.21 | -18.0% | 371.83 | 452.42 | -17.8% |
| openai-community/gpt2 [max_new_tokens=128, seq_len=128] | 16 | 369.09 | 450.87 | -18.1% | 375.86 | 453.65 | -17.1% |
| openai-community/gpt2 [max_new_tokens=128, seq_len=128] | 32 | 370.17 | 457.86 | -19.2% | 401.20 | 463.02 | -13.4% |
| openai-community/gpt2 [max_new_tokens=128, seq_len=128] | 64 | 397.18 | 471.45 | -15.8% | 485.50 | 472.02 | +2.9% |
| openai-community/gpt2 [max_new_tokens=128, seq_len=128] | 128 | 484.10 | 557.31 | -13.1% | 779.73 | 561.60 | +38.8% |
| openai-community/gpt2 [max_new_tokens=128, seq_len=256] | 1 | 366.20 | 449.37 | -18.5% | 374.81 | 449.51 | -16.6% |
| openai-community/gpt2 [max_new_tokens=128, seq_len=256] | 8 | 369.29 | 465.23 | -20.6% | 372.82 | 465.41 | -19.9% |
| openai-community/gpt2 [max_new_tokens=128, seq_len=256] | 16 | 370.23 | 463.72 | -20.2% | 384.16 | 463.93 | -17.2% |
| openai-community/gpt2 [max_new_tokens=128, seq_len=256] | 32 | 378.13 | 468.58 | -19.3% | 466.84 | 469.77 | -0.6% |
| openai-community/gpt2 [max_new_tokens=128, seq_len=256] | 64 | 460.54 | 501.89 | -8.2% | 689.20 | 503.42 | +36.9% |
| openai-community/gpt2 [max_new_tokens=128, seq_len=256] | 128 | 712.74 | 812.22 | -12.2% | 1236.93 | 813.14 | +52.1% |
| openai-community/gpt2 [max_new_tokens=128, seq_len=512] | 1 | 2.34 | 443.28 | — | 2.57 | 444.14 | — |
| openai-community/gpt2 [max_new_tokens=128, seq_len=512] | 8 | 5.63 | 463.71 | — | 6.57 | 463.75 | — |
| openai-community/gpt2 [max_new_tokens=128, seq_len=512] | 16 | 12.22 | 474.23 | — | 14.13 | 474.45 | — |
| openai-community/gpt2 [max_new_tokens=128, seq_len=512] | 32 | 25.76 | 475.51 | — | 29.44 | 477.07 | — |
| openai-community/gpt2 [max_new_tokens=128, seq_len=512] | 64 | 53.01 | 763.28 | — | 60.08 | 763.45 | — |
| openai-community/gpt2 [max_new_tokens=128, seq_len=512] | 128 | 109.06 | 1362.13 | — | 122.84 | 1362.15 | — |
| openai-community/gpt2 [max_new_tokens=256, seq_len=128] | 1 | 732.03 | 886.98 | -17.5% | 749.32 | 887.74 | -15.6% |
| openai-community/gpt2 [max_new_tokens=256, seq_len=128] | 8 | 736.86 | 916.22 | -19.6% | 743.46 | 918.47 | -19.1% |
| openai-community/gpt2 [max_new_tokens=256, seq_len=128] | 16 | 737.56 | 911.80 | -19.1% | 757.83 | 912.42 | -16.9% |
| openai-community/gpt2 [max_new_tokens=256, seq_len=128] | 32 | 739.24 | 917.76 | -19.5% | 857.79 | 918.26 | -6.6% |
| openai-community/gpt2 [max_new_tokens=256, seq_len=128] | 64 | 829.49 | 938.74 | -11.6% | 1145.47 | 939.02 | +22.0% |
| openai-community/gpt2 [max_new_tokens=256, seq_len=128] | 128 | 1135.44 | 1306.53 | -13.1% | 1954.71 | 1313.63 | +48.8% |
| openai-community/gpt2 [max_new_tokens=256, seq_len=256] | 1 | 732.42 | 887.64 | -17.5% | 749.69 | 891.89 | -15.9% |
| openai-community/gpt2 [max_new_tokens=256, seq_len=256] | 8 | 738.12 | 915.39 | -19.4% | 744.96 | 916.25 | -18.7% |
| openai-community/gpt2 [max_new_tokens=256, seq_len=256] | 16 | 739.03 | 914.14 | -19.2% | 772.99 | 915.78 | -15.6% |
| openai-community/gpt2 [max_new_tokens=256, seq_len=256] | 32 | 747.89 | 913.67 | -18.1% | 980.38 | 913.76 | +7.3% |
| openai-community/gpt2 [max_new_tokens=256, seq_len=256] | 64 | 935.14 | 1074.03 | -12.9% | 1531.58 | 1074.15 | +42.6% |
| openai-community/gpt2 [max_new_tokens=256, seq_len=256] | 128 | 1552.12 | 1815.21 | -14.5% | 2827.18 | 1815.54 | +55.7% |
| openai-community/gpt2 [max_new_tokens=256, seq_len=512] | 1 | 2.34 | 897.87 | — | 2.57 | 898.06 | — |
| openai-community/gpt2 [max_new_tokens=256, seq_len=512] | 8 | 5.63 | 935.24 | — | 6.57 | 936.42 | — |
| openai-community/gpt2 [max_new_tokens=256, seq_len=512] | 16 | 12.22 | 940.96 | — | 14.13 | 943.01 | — |
| openai-community/gpt2 [max_new_tokens=256, seq_len=512] | 32 | 25.76 | 942.37 | — | 29.44 | 943.84 | — |
| openai-community/gpt2 [max_new_tokens=256, seq_len=512] | 64 | 53.01 | 1564.17 | — | 60.08 | 1564.44 | — |
| openai-community/gpt2 [max_new_tokens=256, seq_len=512] | 128 | 109.06 | 2820.90 | — | 122.84 | 2820.93 | — |
| openai-community/gpt2 [max_new_tokens=512, seq_len=128] | 1 | 1.92 | 1786.97 | — | 2.11 | 1787.53 | — |
| openai-community/gpt2 [max_new_tokens=512, seq_len=128] | 8 | 2.42 | 1845.21 | — | 2.75 | 1847.33 | — |
| openai-community/gpt2 [max_new_tokens=512, seq_len=128] | 16 | 3.11 | 1847.33 | — | 3.63 | 1850.30 | — |
| openai-community/gpt2 [max_new_tokens=512, seq_len=128] | 32 | 4.92 | 1826.74 | — | 5.90 | 1827.53 | — |
| openai-community/gpt2 [max_new_tokens=512, seq_len=128] | 64 | 11.02 | 2191.75 | — | 13.15 | 2201.39 | — |
| openai-community/gpt2 [max_new_tokens=512, seq_len=128] | 128 | 24.01 | 3511.80 | — | 27.59 | 3512.24 | — |
| openai-community/gpt2 [max_new_tokens=512, seq_len=256] | 1 | 1.95 | 1773.56 | — | 2.18 | 1773.56 | — |
| openai-community/gpt2 [max_new_tokens=512, seq_len=256] | 8 | 3.27 | 1832.43 | — | 3.77 | 1833.07 | — |
| openai-community/gpt2 [max_new_tokens=512, seq_len=256] | 16 | 5.12 | 1828.38 | — | 6.09 | 1830.21 | — |
| openai-community/gpt2 [max_new_tokens=512, seq_len=256] | 32 | 11.40 | 1806.92 | — | 13.49 | 1809.81 | — |
| openai-community/gpt2 [max_new_tokens=512, seq_len=256] | 64 | 24.50 | 2550.91 | — | 28.37 | 2554.40 | — |
| openai-community/gpt2 [max_new_tokens=512, seq_len=256] | 128 | 50.84 | 4483.91 | — | 58.04 | 4484.95 | — |
| openai-community/gpt2 [max_new_tokens=512, seq_len=512] | 1 | 2.34 | 1775.85 | — | 2.57 | 1777.06 | — |
| openai-community/gpt2 [max_new_tokens=512, seq_len=512] | 8 | 5.63 | 1848.72 | — | 6.57 | 1849.71 | — |
| openai-community/gpt2 [max_new_tokens=512, seq_len=512] | 16 | 12.22 | 1839.46 | — | 14.13 | 1841.15 | — |
| openai-community/gpt2 [max_new_tokens=512, seq_len=512] | 32 | 25.76 | 2000.42 | — | 29.44 | 2007.11 | — |
| openai-community/gpt2 [max_new_tokens=512, seq_len=512] | 64 | 53.01 | 3540.52 | — | 60.08 | 3540.64 | — |
| openai-community/gpt2 [max_new_tokens=512, seq_len=512] | 128 | 109.06 | 6415.04 | — | 122.84 | 6415.42 | — |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=128] | 1 | 626.30 | 772.62 | -18.9% | 682.74 | 772.90 | -11.7% |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=128] | 8 | 645.24 | 801.80 | -19.5% | 689.33 | 802.30 | -14.1% |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=128] | 16 | 649.35 | 810.76 | -19.9% | 705.80 | 810.88 | -13.0% |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=128] | 32 | 676.70 | 819.43 | -17.4% | 775.56 | 819.67 | -5.4% |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=128] | 64 | 793.22 | 845.11 | -6.1% | 1102.38 | 847.63 | +30.1% |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=128] | 128 | 1027.63 | 1295.27 | -20.7% | 1784.51 | 1295.37 | +37.8% |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=256] | 1 | 627.22 | 790.94 | -20.7% | 680.73 | 793.50 | -14.2% |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=256] | 8 | 659.29 | 821.63 | -19.8% | 705.01 | 822.20 | -14.3% |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=256] | 16 | 670.25 | 819.85 | -18.2% | 778.35 | 821.99 | -5.3% |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=256] | 32 | 712.58 | 822.03 | -13.3% | 958.58 | 822.84 | +16.5% |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=256] | 64 | 1039.09 | 1117.79 | -7.0% | 1650.24 | 1118.21 | +47.6% |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=256] | 128 | 1674.06 | 2012.17 | -16.8% | 2960.59 | 2012.23 | +47.1% |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=512] | 1 | 5.06 | 780.91 | — | 5.59 | 780.92 | — |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=512] | 8 | 15.98 | 841.81 | — | 18.82 | 841.87 | — |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=512] | 16 | 35.20 | 833.98 | — | 40.96 | 834.41 | — |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=512] | 32 | 75.34 | 973.49 | — | 83.22 | 978.86 | — |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=512] | 64 | 150.27 | 1838.80 | — | 169.93 | 1838.87 | — |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=512] | 128 | 309.09 | 3388.93 | — | 348.59 | 3389.07 | — |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=128] | 1 | 1252.84 | 1556.49 | -19.5% | 1362.96 | 1561.38 | -12.7% |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=128] | 8 | 1303.05 | 1625.71 | -19.8% | 1393.05 | 1626.66 | -14.4% |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=128] | 16 | 1314.60 | 1619.34 | -18.8% | 1477.68 | 1620.34 | -8.8% |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=128] | 32 | 1362.60 | 1614.63 | -15.6% | 1701.39 | 1617.59 | +5.2% |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=128] | 64 | 1758.88 | 1896.02 | -7.2% | 2673.74 | 1896.30 | +41.0% |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=128] | 128 | 2545.80 | 3151.40 | -19.2% | 4577.80 | 3151.97 | +45.2% |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=256] | 1 | 1254.53 | 1586.61 | -20.9% | 1358.76 | 1587.57 | -14.4% |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=256] | 8 | 1330.81 | 1645.75 | -19.1% | 1423.63 | 1647.55 | -13.6% |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=256] | 16 | 1352.87 | 1629.81 | -17.0% | 1617.16 | 1630.12 | -0.8% |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=256] | 32 | 1410.61 | 1616.83 | -12.8% | 2038.91 | 1617.60 | +26.0% |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=256] | 64 | 2197.31 | 2471.58 | -11.1% | 3714.29 | 2472.04 | +50.3% |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=256] | 128 | 3737.73 | 4484.88 | -16.7% | 6819.62 | 4485.04 | +52.1% |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=512] | 1 | 5.06 | 1562.60 | — | 5.59 | 1562.90 | — |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=512] | 8 | 15.98 | 1663.79 | — | 18.82 | 1669.73 | — |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=512] | 16 | 35.20 | 1632.66 | — | 40.96 | 1633.83 | — |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=512] | 32 | 75.34 | 2017.87 | — | 83.22 | 2018.32 | — |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=512] | 64 | 150.27 | 3837.97 | — | 169.93 | 3838.36 | — |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=512] | 128 | 309.09 | 7062.87 | — | 348.59 | 7062.96 | — |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=128] | 1 | 3.70 | 3130.11 | — | 4.10 | 3135.66 | — |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=128] | 8 | 5.86 | 3264.63 | — | 6.45 | 3267.80 | — |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=128] | 16 | 8.13 | 3234.77 | — | 9.10 | 3240.44 | — |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=128] | 32 | 14.29 | 3322.45 | — | 17.18 | 3324.50 | — |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=128] | 64 | 31.40 | 4916.26 | — | 38.45 | 4924.83 | — |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=128] | 128 | 70.22 | 8704.05 | — | 78.72 | 8705.76 | — |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=256] | 1 | 4.27 | 3175.77 | — | 4.69 | 3176.69 | — |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=256] | 8 | 8.54 | 3313.16 | — | 9.44 | 3314.98 | — |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=256] | 16 | 14.88 | 3250.62 | — | 17.77 | 3254.35 | — |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=256] | 32 | 32.40 | 3582.14 | — | 39.26 | 3588.92 | — |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=256] | 64 | 72.01 | 6157.31 | — | 80.89 | 6157.52 | — |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=256] | 128 | 144.78 | 11235.92 | — | 164.63 | 11236.60 | — |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=512] | 1 | 5.06 | 3133.34 | — | 5.59 | 3137.94 | — |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=512] | 8 | 15.98 | 3339.65 | — | 18.82 | 3346.00 | — |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=512] | 16 | 35.20 | 3237.85 | — | 40.96 | 3238.29 | — |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=512] | 32 | 75.34 | 4642.58 | — | 83.22 | 4642.58 | — |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=512] | 64 | 150.27 | 8763.42 | — | 169.93 | 8763.58 | — |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=512] | 128 | 309.09 | 16216.24 | — | 348.59 | 16216.99 | — |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=128] | 1 | 1527.98 | 1477.11 | +3.4% | 1542.30 | 1479.33 | +4.3% |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=128] | 8 | 1554.96 | 1483.12 | +4.8% | 1561.62 | 1483.47 | +5.3% |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=128] | 16 | 1553.18 | 1510.97 | +2.8% | 1638.33 | 1511.51 | +8.4% |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=128] | 32 | 1622.98 | 1570.33 | +3.4% | 1930.56 | 1571.15 | +22.9% |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=128] | 64 | 1974.23 | 2292.52 | -13.9% | 2956.95 | 2293.00 | +29.0% |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=128] | 128 | 3012.45 | 3974.65 | -24.2% | 5454.82 | 3974.96 | +37.2% |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=256] | 1 | 1529.11 | 1550.33 | -1.4% | 1543.43 | 1550.57 | -0.5% |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=256] | 8 | 1545.47 | 1542.09 | +0.2% | 1556.26 | 1543.70 | +0.8% |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=256] | 16 | 1576.27 | 1560.09 | +1.0% | 1825.21 | 1560.28 | +17.0% |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=256] | 32 | 1852.93 | 2008.34 | -7.7% | 2758.30 | 2008.76 | +37.3% |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=256] | 64 | 2888.07 | 3404.19 | -15.2% | 4801.97 | 3404.63 | +41.0% |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=256] | 128 | 5036.66 | 6150.68 | -18.1% | 8800.37 | 6151.00 | +43.1% |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=512] | 1 | 14.10 | 1504.16 | — | 15.51 | 1504.57 | — |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=512] | 8 | 67.14 | 1561.45 | — | 76.84 | 1564.25 | — |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=512] | 16 | 137.31 | 1859.63 | — | 152.63 | 1860.59 | — |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=512] | 32 | 272.37 | 3118.70 | — | 307.46 | 3118.73 | — |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=512] | 64 | 554.35 | 5625.37 | — | 622.27 | 5625.37 | — |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=512] | 128 | 1103.94 | 10437.44 | — | 1232.54 | 10437.47 | — |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=128] | 1 | 3057.53 | 3004.55 | +1.8% | 3086.22 | 3007.28 | +2.6% |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=128] | 8 | 3098.52 | 2972.07 | +4.3% | 3113.19 | 2977.67 | +4.6% |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=128] | 16 | 3094.98 | 2985.66 | +3.7% | 3421.80 | 2987.17 | +14.5% |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=128] | 32 | 3369.07 | 3446.89 | -2.3% | 4572.46 | 3450.61 | +32.5% |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=128] | 64 | 4631.93 | 5433.24 | -14.7% | 7510.61 | 5433.24 | +38.2% |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=128] | 128 | 7566.33 | 9584.57 | -21.1% | 13732.02 | 9584.67 | +43.3% |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=256] | 1 | 3059.87 | 3045.90 | +0.5% | 3088.56 | 3049.65 | +1.3% |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=256] | 8 | 3076.82 | 3013.49 | +2.1% | 3096.95 | 3013.98 | +2.8% |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=256] | 16 | 3106.45 | 3042.37 | +2.1% | 3754.94 | 3042.99 | +23.4% |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=256] | 32 | 3747.94 | 4347.26 | -13.8% | 6143.31 | 4347.41 | +41.3% |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=256] | 64 | 6303.32 | 7530.60 | -16.3% | 11033.08 | 7530.63 | +46.5% |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=256] | 128 | 11315.00 | 13635.43 | -17.0% | 20093.84 | 13635.95 | +47.4% |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=512] | 1 | 14.10 | 3021.04 | — | 15.51 | 3028.46 | — |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=512] | 8 | 67.14 | 3083.52 | — | 76.84 | 3086.12 | — |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=512] | 16 | 137.31 | 3824.78 | — | 152.63 | 3824.81 | — |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=512] | 32 | 272.37 | 6503.36 | — | 307.46 | 6503.82 | — |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=512] | 64 | 554.35 | 11666.86 | — | 622.27 | 11667.03 | — |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=512] | 128 | 1103.94 | 21656.58 | — | 1232.54 | 21656.92 | — |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=128] | 1 | 8.68 | 6018.34 | — | 10.70 | 6022.12 | — |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=128] | 8 | 18.91 | 5982.83 | — | 20.81 | 5984.28 | — |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=128] | 16 | 28.04 | 6254.13 | — | 32.74 | 6256.43 | — |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=128] | 32 | 60.65 | 8638.71 | — | 71.86 | 8639.49 | — |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=128] | 64 | 127.26 | 14645.20 | — | 145.03 | 14645.73 | — |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=128] | 128 | 256.64 | 26419.34 | — | 293.52 | 26419.50 | — |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=256] | 1 | 10.32 | 6076.70 | — | 12.31 | 6077.50 | — |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=256] | 8 | 29.34 | 6055.49 | — | 33.90 | 6086.79 | — |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=256] | 16 | 63.34 | 6743.05 | — | 73.59 | 6764.08 | — |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=256] | 32 | 131.21 | 10590.41 | — | 148.27 | 10590.57 | — |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=256] | 64 | 262.26 | 18657.42 | — | 298.14 | 18657.42 | — |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=256] | 128 | 536.52 | 34212.13 | — | 604.03 | 34212.70 | — |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=512] | 1 | 14.10 | 6065.88 | — | 15.51 | 6067.76 | — |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=512] | 8 | 67.14 | 6139.97 | — | 76.84 | 6140.65 | — |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=512] | 16 | 137.31 | 8489.32 | — | 152.63 | 8489.42 | — |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=512] | 32 | 272.37 | 14779.96 | — | 307.46 | 14782.05 | — |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=512] | 64 | 554.35 | 26584.20 | — | 622.27 | 26585.29 | — |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=512] | 128 | 1103.94 | 49697.32 | — | 1232.54 | 49697.87 | — |

## 3. 구간별 비율 (predicted / measured)
| model | batch | h2d | compute | d2h | host_gap (실측) | sync_ms (예측) | 비율 | 비고 |
|---|---|---|---|---|---|---|---|---|
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=128] | 1 | 0.054 | — | 0.015 | 0.05 | — | — |  |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=128] | 8 | 0.057 | — | 0.020 | 0.04 | — | — |  |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=128] | 16 | 0.055 | — | 0.027 | 0.04 | — | — |  |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=128] | 32 | 0.077 | — | 0.041 | 0.04 | — | — |  |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=128] | 64 | 0.108 | — | 0.065 | 0.04 | — | — |  |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=128] | 128 | 0.161 | — | 0.097 | 0.05 | — | — |  |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=256] | 1 | 0.059 | — | 0.015 | 0.04 | — | — |  |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=256] | 8 | 0.053 | — | 0.022 | 0.04 | — | — |  |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=256] | 16 | 0.078 | — | 0.028 | 0.04 | — | — |  |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=256] | 32 | 0.104 | — | 0.042 | 0.04 | — | — |  |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=256] | 64 | 0.144 | — | 0.071 | 0.04 | — | — |  |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=256] | 128 | 0.274 | — | 0.095 | 0.05 | — | — |  |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=512] | 1 | 0.055 | — | 0.016 | 0.04 | — | — |  |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=512] | 8 | 0.081 | — | 0.021 | 0.04 | — | — |  |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=512] | 16 | 0.113 | — | 0.028 | 0.04 | — | — |  |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=512] | 32 | 0.145 | — | 0.042 | 0.04 | — | — |  |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=512] | 64 | 0.265 | — | 0.056 | 0.05 | — | — |  |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=512] | 128 | 0.421 | — | 0.094 | 0.06 | — | — |  |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=128] | 1 | 0.057 | — | 0.016 | 0.05 | — | — |  |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=128] | 8 | 0.057 | — | 0.027 | 0.05 | — | — |  |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=128] | 16 | 0.061 | — | 0.042 | 0.05 | — | — |  |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=128] | 32 | 0.086 | — | 0.066 | 0.05 | — | — |  |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=128] | 64 | 0.105 | — | 0.123 | 0.05 | — | — |  |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=128] | 128 | 0.169 | — | 0.186 | 0.06 | — | — |  |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=256] | 1 | 0.055 | — | 0.016 | 0.05 | — | — |  |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=256] | 8 | 0.056 | — | 0.028 | 0.05 | — | — |  |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=256] | 16 | 0.082 | — | 0.043 | 0.05 | — | — |  |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=256] | 32 | 0.108 | — | 0.066 | 0.05 | — | — |  |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=256] | 64 | 0.162 | — | 0.100 | 0.05 | — | — |  |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=256] | 128 | 0.272 | — | 0.173 | 0.07 | — | — |  |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=512] | 1 | 0.057 | — | 0.016 | 0.05 | — | — |  |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=512] | 8 | 0.078 | — | 0.029 | 0.05 | — | — |  |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=512] | 16 | 0.110 | — | 0.042 | 0.05 | — | — |  |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=512] | 32 | 0.158 | — | 0.072 | 0.05 | — | — |  |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=512] | 64 | 0.280 | — | 0.097 | 0.06 | — | — |  |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=512] | 128 | 0.443 | — | 0.179 | 0.10 | — | — |  |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=128] | 1 | 0.056 | — | 0.017 | 0.07 | — | — |  |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=128] | 8 | 0.058 | — | 0.040 | 0.06 | — | — |  |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=128] | 16 | 0.060 | — | 0.066 | 0.05 | — | — |  |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=128] | 32 | 0.079 | — | 0.122 | 0.06 | — | — |  |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=128] | 64 | 0.111 | — | 0.184 | 0.07 | — | — |  |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=128] | 128 | 0.158 | — | 0.339 | 0.11 | — | — |  |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=256] | 1 | 0.057 | — | 0.018 | 0.07 | — | — |  |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=256] | 8 | 0.062 | — | 0.041 | 0.06 | — | — |  |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=256] | 16 | 0.081 | — | 0.071 | 0.06 | — | — |  |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=256] | 32 | 0.110 | — | 0.117 | 0.06 | — | — |  |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=256] | 64 | 0.160 | — | 0.180 | 0.08 | — | — |  |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=256] | 128 | 0.280 | — | 0.282 | 0.13 | — | — |  |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=512] | 1 | 0.055 | — | 0.016 | 0.07 | — | — |  |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=512] | 8 | 0.075 | — | 0.040 | 0.06 | — | — |  |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=512] | 16 | 0.085 | — | 0.063 | 0.06 | — | — |  |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=512] | 32 | 0.151 | — | 0.092 | 0.07 | — | — |  |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=512] | 64 | 0.244 | — | 0.166 | 0.11 | — | — |  |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=512] | 128 | 0.414 | — | 0.317 | 0.17 | — | — |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=128] | 1 | 0.055 | — | 0.015 | 0.04 | — | — |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=128] | 8 | 0.056 | — | 0.013 | 0.05 | — | — |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=128] | 16 | 0.058 | — | 0.028 | 0.04 | — | — |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=128] | 32 | 0.081 | — | 0.043 | 0.04 | — | — |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=128] | 64 | 0.106 | — | 0.071 | 0.04 | — | — |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=128] | 128 | 0.152 | — | 0.096 | 0.04 | — | — |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=256] | 1 | 0.055 | — | 0.015 | 0.04 | — | — |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=256] | 8 | 0.062 | — | 0.022 | 0.04 | — | — |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=256] | 16 | 0.082 | — | 0.028 | 0.04 | — | — |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=256] | 32 | 0.110 | — | 0.043 | 0.04 | — | — |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=256] | 64 | 0.154 | — | 0.056 | 0.04 | — | — |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=256] | 128 | 0.267 | — | 0.095 | 0.05 | — | — |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=512] | 1 | 0.055 | — | 0.015 | 0.04 | — | — |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=512] | 8 | 0.077 | — | 0.021 | 0.04 | — | — |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=512] | 16 | 0.100 | — | 0.029 | 0.04 | — | — |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=512] | 32 | 0.151 | — | 0.044 | 0.04 | — | — |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=512] | 64 | 0.271 | — | 0.055 | 0.05 | — | — |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=512] | 128 | 0.430 | — | 0.096 | 0.06 | — | — |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=128] | 1 | 0.054 | — | 0.016 | 0.05 | — | — |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=128] | 8 | 0.051 | — | 0.027 | 0.05 | — | — |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=128] | 16 | 0.057 | — | 0.041 | 0.05 | — | — |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=128] | 32 | 0.080 | — | 0.066 | 0.04 | — | — |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=128] | 64 | 0.100 | — | 0.093 | 0.05 | — | — |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=128] | 128 | 0.167 | — | 0.178 | 0.06 | — | — |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=256] | 1 | 0.057 | — | 0.016 | 0.05 | — | — |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=256] | 8 | 0.059 | — | 0.025 | 0.05 | — | — |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=256] | 16 | 0.082 | — | 0.041 | 0.04 | — | — |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=256] | 32 | 0.106 | — | 0.073 | 0.04 | — | — |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=256] | 64 | 0.162 | — | 0.100 | 0.05 | — | — |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=256] | 128 | 0.270 | — | 0.181 | 0.07 | — | — |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=512] | 1 | 0.052 | — | 0.017 | 0.05 | — | — |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=512] | 8 | 0.075 | — | 0.028 | 0.05 | — | — |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=512] | 16 | 0.104 | — | 0.043 | 0.05 | — | — |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=512] | 32 | 0.162 | — | 0.069 | 0.05 | — | — |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=512] | 64 | 0.248 | — | 0.092 | 0.06 | — | — |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=512] | 128 | 0.413 | — | 0.184 | 0.09 | — | — |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=128] | 1 | 0.050 | — | 0.017 | 0.07 | — | — |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=128] | 8 | 0.055 | — | 0.039 | 0.06 | — | — |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=128] | 16 | 0.060 | — | 0.060 | 0.05 | — | — |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=128] | 32 | 0.080 | — | 0.122 | 0.06 | — | — |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=128] | 64 | 0.104 | — | 0.174 | 0.07 | — | — |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=128] | 128 | 0.155 | — | 0.330 | 0.10 | — | — |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=256] | 1 | 0.054 | — | 0.018 | 0.06 | — | — |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=256] | 8 | 0.059 | — | 0.042 | 0.06 | — | — |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=256] | 16 | 0.082 | — | 0.071 | 0.06 | — | — |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=256] | 32 | 0.107 | — | 0.119 | 0.06 | — | — |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=256] | 64 | 0.149 | — | 0.172 | 0.08 | — | — |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=256] | 128 | 0.269 | — | 0.342 | 0.12 | — | — |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=512] | 1 | 0.057 | — | 0.017 | 0.06 | — | — |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=512] | 8 | 0.078 | — | 0.042 | 0.06 | — | — |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=512] | 16 | 0.103 | — | 0.070 | 0.06 | — | — |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=512] | 32 | 0.158 | — | 0.096 | 0.07 | — | — |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=512] | 64 | 0.265 | — | 0.173 | 0.10 | — | — |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=512] | 128 | 0.398 | — | 0.327 | 0.17 | — | — |  |
| facebook/opt-125m [max_new_tokens=128, seq_len=128] | 1 | 0.057 | — | 0.017 | 0.04 | — | — |  |
| facebook/opt-125m [max_new_tokens=128, seq_len=128] | 8 | 0.058 | — | 0.022 | 0.03 | — | — |  |
| facebook/opt-125m [max_new_tokens=128, seq_len=128] | 16 | 0.060 | — | 0.030 | 0.03 | — | — |  |
| facebook/opt-125m [max_new_tokens=128, seq_len=128] | 32 | 0.073 | — | 0.045 | 0.04 | — | — |  |
| facebook/opt-125m [max_new_tokens=128, seq_len=128] | 64 | 0.094 | — | 0.075 | 0.04 | — | — |  |
| facebook/opt-125m [max_new_tokens=128, seq_len=128] | 128 | 0.164 | — | 0.136 | 0.03 | — | — |  |
| facebook/opt-125m [max_new_tokens=128, seq_len=256] | 1 | 0.055 | — | 0.016 | 0.04 | — | — |  |
| facebook/opt-125m [max_new_tokens=128, seq_len=256] | 8 | 0.060 | — | 0.022 | 0.03 | — | — |  |
| facebook/opt-125m [max_new_tokens=128, seq_len=256] | 16 | 0.079 | — | 0.030 | 0.03 | — | — |  |
| facebook/opt-125m [max_new_tokens=128, seq_len=256] | 32 | 0.102 | — | 0.045 | 0.03 | — | — |  |
| facebook/opt-125m [max_new_tokens=128, seq_len=256] | 64 | 0.152 | — | 0.073 | 0.03 | — | — |  |
| facebook/opt-125m [max_new_tokens=128, seq_len=256] | 128 | 0.268 | — | 0.135 | 0.03 | — | — |  |
| facebook/opt-125m [max_new_tokens=128, seq_len=512] | 1 | 0.056 | — | 0.016 | 0.04 | — | — |  |
| facebook/opt-125m [max_new_tokens=128, seq_len=512] | 8 | 0.080 | — | 0.024 | 0.03 | — | — |  |
| facebook/opt-125m [max_new_tokens=128, seq_len=512] | 16 | 0.107 | — | 0.030 | 0.03 | — | — |  |
| facebook/opt-125m [max_new_tokens=128, seq_len=512] | 32 | 0.143 | — | 0.045 | 0.04 | — | — |  |
| facebook/opt-125m [max_new_tokens=128, seq_len=512] | 64 | 0.240 | — | 0.072 | 0.04 | — | — |  |
| facebook/opt-125m [max_new_tokens=128, seq_len=512] | 128 | 0.394 | — | 0.127 | 0.04 | — | — |  |
| facebook/opt-125m [max_new_tokens=256, seq_len=128] | 1 | 0.052 | — | 0.016 | 0.04 | — | — |  |
| facebook/opt-125m [max_new_tokens=256, seq_len=128] | 8 | 0.057 | — | 0.027 | 0.04 | — | — |  |
| facebook/opt-125m [max_new_tokens=256, seq_len=128] | 16 | 0.055 | — | 0.043 | 0.04 | — | — |  |
| facebook/opt-125m [max_new_tokens=256, seq_len=128] | 32 | 0.076 | — | 0.070 | 0.04 | — | — |  |
| facebook/opt-125m [max_new_tokens=256, seq_len=128] | 64 | 0.097 | — | 0.127 | 0.04 | — | — |  |
| facebook/opt-125m [max_new_tokens=256, seq_len=128] | 128 | 0.151 | — | 0.225 | 0.04 | — | — |  |
| facebook/opt-125m [max_new_tokens=256, seq_len=256] | 1 | 0.052 | — | 0.016 | 0.04 | — | — |  |
| facebook/opt-125m [max_new_tokens=256, seq_len=256] | 8 | 0.058 | — | 0.028 | 0.04 | — | — |  |
| facebook/opt-125m [max_new_tokens=256, seq_len=256] | 16 | 0.077 | — | 0.037 | 0.03 | — | — |  |
| facebook/opt-125m [max_new_tokens=256, seq_len=256] | 32 | 0.107 | — | 0.070 | 0.04 | — | — |  |
| facebook/opt-125m [max_new_tokens=256, seq_len=256] | 64 | 0.153 | — | 0.124 | 0.04 | — | — |  |
| facebook/opt-125m [max_new_tokens=256, seq_len=256] | 128 | 0.248 | — | 0.215 | 0.04 | — | — |  |
| facebook/opt-125m [max_new_tokens=256, seq_len=512] | 1 | 0.053 | — | 0.016 | 0.04 | — | — |  |
| facebook/opt-125m [max_new_tokens=256, seq_len=512] | 8 | 0.079 | — | 0.030 | 0.04 | — | — |  |
| facebook/opt-125m [max_new_tokens=256, seq_len=512] | 16 | 0.098 | — | 0.044 | 0.04 | — | — |  |
| facebook/opt-125m [max_new_tokens=256, seq_len=512] | 32 | 0.154 | — | 0.070 | 0.04 | — | — |  |
| facebook/opt-125m [max_new_tokens=256, seq_len=512] | 64 | 0.240 | — | 0.127 | 0.04 | — | — |  |
| facebook/opt-125m [max_new_tokens=256, seq_len=512] | 128 | 0.411 | — | 0.235 | 0.05 | — | — |  |
| facebook/opt-125m [max_new_tokens=512, seq_len=128] | 1 | 0.050 | — | 0.016 | 0.05 | — | — |  |
| facebook/opt-125m [max_new_tokens=512, seq_len=128] | 8 | 0.052 | — | 0.041 | 0.05 | — | — |  |
| facebook/opt-125m [max_new_tokens=512, seq_len=128] | 16 | 0.057 | — | 0.054 | 0.04 | — | — |  |
| facebook/opt-125m [max_new_tokens=512, seq_len=128] | 32 | 0.080 | — | 0.114 | 0.04 | — | — |  |
| facebook/opt-125m [max_new_tokens=512, seq_len=128] | 64 | 0.105 | — | 0.226 | 0.04 | — | — |  |
| facebook/opt-125m [max_new_tokens=512, seq_len=128] | 128 | 0.141 | — | 0.383 | 0.05 | — | — |  |
| facebook/opt-125m [max_new_tokens=512, seq_len=256] | 1 | 0.049 | — | 0.017 | 0.05 | — | — |  |
| facebook/opt-125m [max_new_tokens=512, seq_len=256] | 8 | 0.053 | — | 0.040 | 0.04 | — | — |  |
| facebook/opt-125m [max_new_tokens=512, seq_len=256] | 16 | 0.070 | — | 0.068 | 0.04 | — | — |  |
| facebook/opt-125m [max_new_tokens=512, seq_len=256] | 32 | 0.094 | — | 0.114 | 0.04 | — | — |  |
| facebook/opt-125m [max_new_tokens=512, seq_len=256] | 64 | 0.142 | — | 0.165 | 0.05 | — | — |  |
| facebook/opt-125m [max_new_tokens=512, seq_len=256] | 128 | 0.239 | — | 0.395 | 0.05 | — | — |  |
| facebook/opt-125m [max_new_tokens=512, seq_len=512] | 1 | 0.051 | — | 0.018 | 0.04 | — | — |  |
| facebook/opt-125m [max_new_tokens=512, seq_len=512] | 8 | 0.079 | — | 0.043 | 0.05 | — | — |  |
| facebook/opt-125m [max_new_tokens=512, seq_len=512] | 16 | 0.104 | — | 0.065 | 0.04 | — | — |  |
| facebook/opt-125m [max_new_tokens=512, seq_len=512] | 32 | 0.153 | — | 0.124 | 0.04 | — | — |  |
| facebook/opt-125m [max_new_tokens=512, seq_len=512] | 64 | 0.253 | — | 0.231 | 0.05 | — | — |  |
| facebook/opt-125m [max_new_tokens=512, seq_len=512] | 128 | 0.389 | — | 0.421 | 0.06 | — | — |  |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=128] | 1 | 0.054 | — | 0.014 | 0.05 | — | — |  |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=128] | 8 | 0.053 | — | 0.017 | 0.06 | — | — |  |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=128] | 16 | 0.057 | — | 0.026 | 0.05 | — | — |  |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=128] | 32 | 0.077 | — | 0.039 | 0.04 | — | — |  |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=128] | 64 | 0.107 | — | 0.050 | 0.05 | — | — |  |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=128] | 128 | 0.145 | — | 0.091 | 0.06 | — | — |  |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=256] | 1 | 0.053 | — | 0.014 | 0.06 | — | — |  |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=256] | 8 | 0.054 | — | 0.025 | 0.05 | — | — |  |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=256] | 16 | 0.060 | — | 0.038 | 0.05 | — | — |  |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=256] | 32 | 0.074 | — | 0.061 | 0.05 | — | — |  |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=256] | 64 | 0.091 | — | 0.088 | 0.07 | — | — |  |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=256] | 128 | 0.137 | — | 0.164 | 0.11 | — | — |  |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=512] | 1 | 0.052 | — | 0.016 | 0.08 | — | — |  |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=512] | 8 | 0.057 | — | 0.039 | 0.06 | — | — |  |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=512] | 16 | 0.054 | — | 0.064 | 0.07 | — | — |  |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=512] | 32 | 0.069 | — | 0.090 | 0.09 | — | — |  |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=512] | 64 | 0.092 | — | 0.171 | 0.13 | — | — |  |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=512] | 128 | 0.135 | — | 0.312 | 0.23 | — | — |  |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=128] | 1 | 0.053 | — | 0.014 | 0.05 | — | — |  |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=128] | 8 | 0.059 | — | 0.019 | 0.05 | — | — |  |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=128] | 16 | 0.081 | — | 0.026 | 0.05 | — | — |  |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=128] | 32 | 0.105 | — | 0.032 | 0.05 | — | — |  |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=128] | 64 | 0.154 | — | 0.050 | 0.06 | — | — |  |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=128] | 128 | 0.261 | — | 0.085 | 0.09 | — | — |  |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=256] | 1 | 0.047 | — | 0.015 | 0.06 | — | — |  |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=256] | 8 | 0.056 | — | 0.023 | 0.06 | — | — |  |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=256] | 16 | 0.078 | — | 0.040 | 0.05 | — | — |  |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=256] | 32 | 0.099 | — | 0.051 | 0.06 | — | — |  |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=256] | 64 | 0.155 | — | 0.089 | 0.09 | — | — |  |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=256] | 128 | 0.258 | — | 0.166 | 0.14 | — | — |  |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=512] | 1 | 0.053 | — | 0.015 | 0.08 | — | — |  |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=512] | 8 | 0.060 | — | 0.038 | 0.07 | — | — |  |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=512] | 16 | 0.077 | — | 0.062 | 0.08 | — | — |  |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=512] | 32 | 0.093 | — | 0.092 | 0.11 | — | — |  |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=512] | 64 | 0.135 | — | 0.163 | 0.18 | — | — |  |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=512] | 128 | 0.226 | — | 0.322 | 0.30 | — | — |  |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=128] | 1 | 0.055 | — | 0.014 | 0.05 | — | — |  |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=128] | 8 | 0.075 | — | 0.019 | 0.05 | — | — |  |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=128] | 16 | 0.107 | — | 0.024 | 0.05 | — | — |  |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=128] | 32 | 0.151 | — | 0.030 | 0.06 | — | — |  |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=128] | 64 | 0.264 | — | 0.052 | 0.08 | — | — |  |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=128] | 128 | 0.394 | — | 0.086 | 0.13 | — | — |  |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=256] | 1 | 0.052 | — | 0.015 | 0.06 | — | — |  |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=256] | 8 | 0.075 | — | 0.026 | 0.06 | — | — |  |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=256] | 16 | 0.107 | — | 0.037 | 0.06 | — | — |  |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=256] | 32 | 0.148 | — | 0.053 | 0.08 | — | — |  |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=256] | 64 | 0.262 | — | 0.085 | 0.13 | — | — |  |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=256] | 128 | 0.395 | — | 0.162 | 0.23 | — | — |  |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=512] | 1 | 0.054 | — | 0.017 | 0.08 | — | — |  |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=512] | 8 | 0.077 | — | 0.035 | 0.07 | — | — |  |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=512] | 16 | 0.102 | — | 0.052 | 0.09 | — | — |  |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=512] | 32 | 0.159 | — | 0.093 | 0.15 | — | — |  |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=512] | 64 | 0.249 | — | 0.168 | 0.24 | — | — |  |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=512] | 128 | 0.401 | — | 0.312 | 0.45 | — | — |  |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=128] | 1 | 0.053 | — | 0.014 | 0.04 | — | — |  |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=128] | 8 | 0.056 | — | 0.021 | 0.04 | — | — |  |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=128] | 16 | 0.063 | — | 0.027 | 0.03 | — | — |  |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=128] | 32 | 0.083 | — | 0.043 | 0.04 | — | — |  |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=128] | 64 | 0.093 | — | 0.072 | 0.04 | — | — |  |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=128] | 128 | 0.161 | — | 0.122 | 0.04 | — | — |  |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=256] | 1 | 0.055 | — | 0.014 | 0.04 | — | — |  |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=256] | 8 | 0.059 | — | 0.025 | 0.04 | — | — |  |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=256] | 16 | 0.061 | — | 0.041 | 0.04 | — | — |  |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=256] | 32 | 0.082 | — | 0.067 | 0.04 | — | — |  |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=256] | 64 | 0.110 | — | 0.124 | 0.04 | — | — |  |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=256] | 128 | 0.156 | — | 0.226 | 0.04 | — | — |  |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=512] | 1 | 0.056 | — | 0.016 | 0.05 | — | — |  |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=512] | 8 | 0.057 | — | 0.039 | 0.04 | — | — |  |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=512] | 16 | 0.060 | — | 0.067 | 0.04 | — | — |  |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=512] | 32 | 0.079 | — | 0.113 | 0.04 | — | — |  |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=512] | 64 | 0.101 | — | 0.220 | 0.04 | — | — |  |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=512] | 128 | 0.139 | — | 0.382 | 0.05 | — | — |  |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=128] | 1 | 0.052 | — | 0.015 | 0.04 | — | — |  |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=128] | 8 | 0.061 | — | 0.022 | 0.04 | — | — |  |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=128] | 16 | 0.077 | — | 0.030 | 0.04 | — | — |  |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=128] | 32 | 0.095 | — | 0.045 | 0.04 | — | — |  |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=128] | 64 | 0.163 | — | 0.075 | 0.04 | — | — |  |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=128] | 128 | 0.277 | — | 0.129 | 0.04 | — | — |  |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=256] | 1 | 0.055 | — | 0.015 | 0.04 | — | — |  |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=256] | 8 | 0.061 | — | 0.027 | 0.04 | — | — |  |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=256] | 16 | 0.079 | — | 0.041 | 0.04 | — | — |  |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=256] | 32 | 0.105 | — | 0.069 | 0.04 | — | — |  |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=256] | 64 | 0.154 | — | 0.122 | 0.04 | — | — |  |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=256] | 128 | 0.253 | — | 0.230 | 0.04 | — | — |  |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=512] | 1 | 0.057 | — | 0.017 | 0.05 | — | — |  |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=512] | 8 | 0.060 | — | 0.040 | 0.04 | — | — |  |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=512] | 16 | 0.082 | — | 0.068 | 0.04 | — | — |  |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=512] | 32 | 0.105 | — | 0.113 | 0.04 | — | — |  |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=512] | 64 | 0.155 | — | 0.215 | 0.05 | — | — |  |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=512] | 128 | 0.271 | — | 0.340 | 0.05 | — | — |  |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=128] | 1 | 0.060 | — | 0.015 | 0.04 | — | — |  |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=128] | 8 | 0.080 | — | 0.020 | 0.04 | — | — |  |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=128] | 16 | 0.101 | — | 0.028 | 0.04 | — | — |  |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=128] | 32 | 0.163 | — | 0.041 | 0.04 | — | — |  |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=128] | 64 | 0.280 | — | 0.059 | 0.04 | — | — |  |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=128] | 128 | 0.439 | — | 0.099 | 0.04 | — | — |  |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=256] | 1 | 0.058 | — | 0.016 | 0.04 | — | — |  |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=256] | 8 | 0.081 | — | 0.026 | 0.04 | — | — |  |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=256] | 16 | 0.110 | — | 0.043 | 0.04 | — | — |  |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=256] | 32 | 0.160 | — | 0.069 | 0.04 | — | — |  |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=256] | 64 | 0.274 | — | 0.129 | 0.04 | — | — |  |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=256] | 128 | 0.415 | — | 0.182 | 0.05 | — | — |  |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=512] | 1 | 0.057 | — | 0.017 | 0.05 | — | — |  |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=512] | 8 | 0.076 | — | 0.040 | 0.05 | — | — |  |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=512] | 16 | 0.100 | — | 0.066 | 0.05 | — | — |  |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=512] | 32 | 0.156 | — | 0.117 | 0.05 | — | — |  |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=512] | 64 | 0.243 | — | 0.225 | 0.05 | — | — |  |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=512] | 128 | 0.404 | — | 0.321 | 0.07 | — | — |  |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=128] | 1 | 0.058 | — | 0.016 | 0.03 | — | — |  |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=128] | 8 | 0.061 | — | 0.023 | 0.03 | — | — |  |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=128] | 16 | 0.067 | — | 0.027 | 0.03 | — | — |  |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=128] | 32 | 0.085 | — | 0.043 | 0.03 | — | — |  |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=128] | 64 | 0.107 | — | 0.075 | 0.03 | — | — |  |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=128] | 128 | 0.169 | — | 0.141 | 0.03 | — | — |  |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=256] | 1 | 0.056 | — | 0.016 | 0.04 | — | — |  |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=256] | 8 | 0.056 | — | 0.028 | 0.04 | — | — |  |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=256] | 16 | 0.060 | — | 0.042 | 0.04 | — | — |  |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=256] | 32 | 0.083 | — | 0.071 | 0.04 | — | — |  |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=256] | 64 | 0.112 | — | 0.129 | 0.04 | — | — |  |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=256] | 128 | 0.160 | — | 0.238 | 0.04 | — | — |  |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=512] | 1 | 0.054 | — | 0.018 | 0.04 | — | — |  |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=512] | 8 | 0.057 | — | 0.041 | 0.04 | — | — |  |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=512] | 16 | 0.059 | — | 0.069 | 0.04 | — | — |  |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=512] | 32 | 0.077 | — | 0.102 | 0.04 | — | — |  |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=512] | 64 | 0.103 | — | 0.231 | 0.04 | — | — |  |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=512] | 128 | 0.150 | — | 0.412 | 0.04 | — | — |  |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=128] | 1 | 0.060 | — | 0.016 | 0.03 | — | — |  |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=128] | 8 | 0.060 | — | 0.021 | 0.03 | — | — |  |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=128] | 16 | 0.081 | — | 0.029 | 0.03 | — | — |  |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=128] | 32 | 0.110 | — | 0.045 | 0.03 | — | — |  |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=128] | 64 | 0.155 | — | 0.072 | 0.04 | — | — |  |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=128] | 128 | 0.250 | — | 0.132 | 0.03 | — | — |  |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=256] | 1 | 0.057 | — | 0.017 | 0.04 | — | — |  |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=256] | 8 | 0.060 | — | 0.030 | 0.04 | — | — |  |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=256] | 16 | 0.077 | — | 0.045 | 0.04 | — | — |  |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=256] | 32 | 0.103 | — | 0.072 | 0.04 | — | — |  |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=256] | 64 | 0.162 | — | 0.132 | 0.04 | — | — |  |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=256] | 128 | 0.275 | — | 0.248 | 0.03 | — | — |  |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=512] | 1 | 0.056 | — | 0.018 | 0.04 | — | — |  |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=512] | 8 | 0.057 | — | 0.042 | 0.04 | — | — |  |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=512] | 16 | 0.073 | — | 0.067 | 0.04 | — | — |  |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=512] | 32 | 0.107 | — | 0.125 | 0.04 | — | — |  |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=512] | 64 | 0.158 | — | 0.234 | 0.04 | — | — |  |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=512] | 128 | 0.251 | — | 0.419 | 0.04 | — | — |  |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=128] | 1 | 0.058 | — | 0.016 | 0.04 | — | — |  |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=128] | 8 | 0.086 | — | 0.024 | 0.03 | — | — |  |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=128] | 16 | 0.114 | — | 0.031 | 0.03 | — | — |  |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=128] | 32 | 0.172 | — | 0.048 | 0.03 | — | — |  |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=128] | 64 | 0.280 | — | 0.077 | 0.03 | — | — |  |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=128] | 128 | 0.408 | — | 0.136 | 0.03 | — | — |  |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=256] | 1 | 0.056 | — | 0.017 | 0.04 | — | — |  |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=256] | 8 | 0.080 | — | 0.030 | 0.04 | — | — |  |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=256] | 16 | 0.103 | — | 0.043 | 0.04 | — | — |  |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=256] | 32 | 0.161 | — | 0.072 | 0.04 | — | — |  |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=256] | 64 | 0.260 | — | 0.131 | 0.04 | — | — |  |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=256] | 128 | 0.429 | — | 0.242 | 0.04 | — | — |  |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=512] | 1 | 0.051 | — | 0.017 | 0.04 | — | — |  |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=512] | 8 | 0.076 | — | 0.042 | 0.04 | — | — |  |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=512] | 16 | 0.106 | — | 0.071 | 0.04 | — | — |  |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=512] | 32 | 0.148 | — | 0.118 | 0.04 | — | — |  |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=512] | 64 | 0.263 | — | 0.220 | 0.04 | — | — |  |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=512] | 128 | 0.416 | — | 0.404 | 0.04 | — | — |  |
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
| google/vit-large-patch16-224 | 1 | 0.460 | 0.999 | 0.008 | 0.02 | 0.00 | 0.152 | host_schedule_scale=1.000(vision_conv2d) |
| google/vit-large-patch16-224 | 8 | 0.770 | 1.182 | 0.155 | 0.02 | 0.00 | 0.173 | host_schedule_scale=1.000(vision_conv2d) |
| google/vit-large-patch16-224 | 16 | 0.820 | 0.981 | 0.109 | 0.02 | 0.00 | 0.152 | host_schedule_scale=1.000(vision_conv2d) |
| google/vit-large-patch16-224 | 32 | 0.901 | 1.015 | 0.226 | 0.02 | 0.00 | 0.148 | host_schedule_scale=1.000(vision_conv2d) |
| google/vit-large-patch16-224 | 64 | 0.947 | 0.935 | 0.419 | 0.02 | 0.00 | 0.152 | host_schedule_scale=1.000(vision_conv2d) |
| google/vit-large-patch16-224 | 128 | 0.971 | 1.032 | 0.736 | 0.02 | 0.00 | 0.139 | host_schedule_scale=1.000(vision_conv2d) |
| microsoft/resnet-18 [resolution=128] | 1 | 0.288 | 0.618 | 0.011 | 0.02 | 0.00 | 0.171 | host_schedule_scale=1.000(vision_conv2d) |
| microsoft/resnet-18 [resolution=128] | 8 | 0.702 | 0.613 | 0.018 | 0.02 | 0.00 | 0.158 | host_schedule_scale=1.000(vision_conv2d) |
| microsoft/resnet-18 [resolution=128] | 16 | 0.819 | 0.638 | 0.028 | 0.02 | 0.00 | 0.174 | host_schedule_scale=1.000(vision_conv2d) |
| microsoft/resnet-18 [resolution=128] | 32 | 0.898 | 0.728 | 0.049 | 0.02 | 0.00 | 0.170 | host_schedule_scale=1.000(vision_conv2d) |
| microsoft/resnet-18 [resolution=128] | 64 | 0.936 | 0.958 | 0.074 | 0.02 | 0.00 | 0.169 | host_schedule_scale=1.000(vision_conv2d) |
| microsoft/resnet-18 [resolution=128] | 128 | 0.960 | 0.950 | 0.564 | 0.01 | 0.00 | 0.202 | host_schedule_scale=1.000(vision_conv2d) |
| microsoft/resnet-18 [resolution=224] | 1 | 0.507 | 0.641 | 0.010 | 0.02 | 0.00 | 0.161 | host_schedule_scale=1.000(vision_conv2d) |
| microsoft/resnet-18 [resolution=224] | 8 | 0.875 | 0.693 | 0.018 | 0.02 | 0.00 | 0.155 | host_schedule_scale=1.000(vision_conv2d) |
| microsoft/resnet-18 [resolution=224] | 16 | 0.935 | 0.855 | 0.026 | 0.02 | 0.00 | 0.179 | host_schedule_scale=1.000(vision_conv2d) |
| microsoft/resnet-18 [resolution=224] | 32 | 0.954 | 0.978 | 0.231 | 0.02 | 0.00 | 0.193 | host_schedule_scale=1.000(vision_conv2d) |
| microsoft/resnet-18 [resolution=224] | 64 | 0.966 | 0.891 | 0.310 | 0.02 | 0.00 | 0.181 | host_schedule_scale=1.000(vision_conv2d) |
| microsoft/resnet-18 [resolution=224] | 128 | 0.979 | 0.916 | 0.736 | 0.02 | 0.00 | 0.167 | host_schedule_scale=1.000(vision_conv2d) |
| microsoft/resnet-18 [resolution=256] | 1 | 0.552 | 0.613 | 0.010 | 0.02 | 0.00 | 0.165 | host_schedule_scale=1.000(vision_conv2d) |
| microsoft/resnet-18 [resolution=256] | 8 | 0.894 | 0.716 | 0.019 | 0.02 | 0.00 | 0.174 | host_schedule_scale=1.000(vision_conv2d) |
| microsoft/resnet-18 [resolution=256] | 16 | 0.932 | 0.950 | 0.026 | 0.02 | 0.00 | 0.165 | host_schedule_scale=1.000(vision_conv2d) |
| microsoft/resnet-18 [resolution=256] | 32 | 0.969 | 0.967 | 0.276 | 0.01 | 0.00 | 0.199 | host_schedule_scale=1.000(vision_conv2d) |
| microsoft/resnet-18 [resolution=256] | 64 | 0.971 | 0.884 | 0.275 | 0.02 | 0.00 | 0.171 | host_schedule_scale=1.000(vision_conv2d) |
| microsoft/resnet-18 [resolution=256] | 128 | 0.984 | 0.930 | 0.482 | 0.02 | 0.00 | 0.161 | host_schedule_scale=1.000(vision_conv2d) |
| microsoft/resnet-18 [resolution=512] | 1 | 0.806 | 0.642 | 0.012 | 0.02 | 0.00 | 0.176 | host_schedule_scale=1.000(vision_conv2d) |
| microsoft/resnet-18 [resolution=512] | 8 | 0.965 | 0.959 | 0.153 | 0.02 | 0.00 | 0.192 | host_schedule_scale=1.000(vision_conv2d) |
| microsoft/resnet-18 [resolution=512] | 16 | 0.974 | 0.892 | 0.148 | 0.02 | 0.00 | 0.171 | host_schedule_scale=1.000(vision_conv2d) |
| microsoft/resnet-18 [resolution=512] | 32 | 0.986 | 0.920 | 0.455 | 0.02 | 0.00 | 0.160 | host_schedule_scale=1.000(vision_conv2d) |
| microsoft/resnet-18 [resolution=512] | 64 | 0.993 | 0.862 | 0.404 | 0.02 | 0.00 | 0.157 | host_schedule_scale=1.000(vision_conv2d) |
| microsoft/resnet-18 [resolution=512] | 128 | 0.995 | 0.852 | 0.577 | 0.02 | 0.00 | 0.156 | host_schedule_scale=1.000(vision_conv2d) |
| microsoft/resnet-50 [resolution=128] | 1 | 0.253 | 0.559 | 0.009 | 0.02 | 0.00 | 0.150 | host_schedule_scale=1.000(vision_conv2d) |
| microsoft/resnet-50 [resolution=128] | 8 | 0.671 | 0.574 | 0.015 | 0.02 | 0.00 | 0.147 | host_schedule_scale=1.000(vision_conv2d) |
| microsoft/resnet-50 [resolution=128] | 16 | 0.806 | 0.604 | 0.024 | 0.02 | 0.00 | 0.152 | host_schedule_scale=1.000(vision_conv2d) |
| microsoft/resnet-50 [resolution=128] | 32 | 0.872 | 0.670 | 0.038 | 0.02 | 0.00 | 0.154 | host_schedule_scale=1.000(vision_conv2d) |
| microsoft/resnet-50 [resolution=128] | 64 | 0.928 | 0.826 | 0.417 | 0.01 | 0.00 | 0.199 | host_schedule_scale=1.000(vision_conv2d) |
| microsoft/resnet-50 [resolution=128] | 128 | 0.943 | 0.762 | 0.564 | 0.02 | 0.00 | 0.168 | host_schedule_scale=1.000(vision_conv2d) |
| microsoft/resnet-50 [resolution=224] | 1 | 0.494 | 0.611 | 0.009 | 0.02 | 0.00 | 0.158 | host_schedule_scale=1.000(vision_conv2d) |
| microsoft/resnet-50 [resolution=224] | 8 | 0.857 | 0.664 | 0.017 | 0.02 | 0.00 | 0.162 | host_schedule_scale=1.000(vision_conv2d) |
| microsoft/resnet-50 [resolution=224] | 16 | 0.921 | 0.811 | 0.024 | 0.02 | 0.00 | 0.161 | host_schedule_scale=1.000(vision_conv2d) |
| microsoft/resnet-50 [resolution=224] | 32 | 0.939 | 0.846 | 0.175 | 0.02 | 0.00 | 0.172 | host_schedule_scale=1.000(vision_conv2d) |
| microsoft/resnet-50 [resolution=224] | 64 | 0.960 | 0.758 | 0.583 | 0.02 | 0.00 | 0.162 | host_schedule_scale=1.000(vision_conv2d) |
| microsoft/resnet-50 [resolution=224] | 128 | 0.980 | 0.758 | 0.562 | 0.02 | 0.00 | 0.166 | host_schedule_scale=1.000(vision_conv2d) |
| microsoft/resnet-50 [resolution=256] | 1 | 0.552 | 0.578 | 0.009 | 0.02 | 0.00 | 0.161 | host_schedule_scale=1.000(vision_conv2d) |
| microsoft/resnet-50 [resolution=256] | 8 | 0.872 | 0.655 | 0.016 | 0.02 | 0.00 | 0.153 | host_schedule_scale=1.000(vision_conv2d) |
| microsoft/resnet-50 [resolution=256] | 16 | 0.935 | 0.921 | 0.181 | 0.02 | 0.00 | 0.185 | host_schedule_scale=1.000(vision_conv2d) |
| microsoft/resnet-50 [resolution=256] | 32 | 0.963 | 0.843 | 0.455 | 0.02 | 0.00 | 0.180 | host_schedule_scale=1.000(vision_conv2d) |
| microsoft/resnet-50 [resolution=256] | 64 | 0.969 | 0.799 | 0.600 | 0.02 | 0.00 | 0.167 | host_schedule_scale=1.000(vision_conv2d) |
| microsoft/resnet-50 [resolution=256] | 128 | 0.984 | 0.785 | 0.378 | 0.02 | 0.00 | 0.159 | host_schedule_scale=1.000(vision_conv2d) |
| microsoft/resnet-50 [resolution=512] | 1 | 0.782 | 0.611 | 0.009 | 0.02 | 0.00 | 0.154 | host_schedule_scale=1.000(vision_conv2d) |
| microsoft/resnet-50 [resolution=512] | 8 | 0.943 | 0.865 | 0.063 | 0.02 | 0.00 | 0.181 | host_schedule_scale=1.000(vision_conv2d) |
| microsoft/resnet-50 [resolution=512] | 16 | 0.969 | 0.819 | 0.230 | 0.02 | 0.00 | 0.162 | host_schedule_scale=1.000(vision_conv2d) |
| microsoft/resnet-50 [resolution=512] | 32 | 0.983 | 0.789 | 0.281 | 0.02 | 0.00 | 0.150 | host_schedule_scale=1.000(vision_conv2d) |
| microsoft/resnet-50 [resolution=512] | 64 | 0.993 | 0.760 | 0.305 | 0.02 | 0.00 | 0.156 | host_schedule_scale=1.000(vision_conv2d) |
| microsoft/resnet-50 [resolution=512] | 128 | 0.996 | 0.751 | 0.661 | 0.02 | 0.00 | 0.149 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2 [max_new_tokens=128, seq_len=128] | 1 | 0.053 | — | 0.015 | 0.04 | — | — |  |
| openai-community/gpt2 [max_new_tokens=128, seq_len=128] | 8 | 0.055 | — | 0.023 | 0.03 | — | — |  |
| openai-community/gpt2 [max_new_tokens=128, seq_len=128] | 16 | 0.060 | — | 0.030 | 0.03 | — | — |  |
| openai-community/gpt2 [max_new_tokens=128, seq_len=128] | 32 | 0.079 | — | 0.047 | 0.03 | — | — |  |
| openai-community/gpt2 [max_new_tokens=128, seq_len=128] | 64 | 0.102 | — | 0.070 | 0.03 | — | — |  |
| openai-community/gpt2 [max_new_tokens=128, seq_len=128] | 128 | 0.154 | — | 0.117 | 0.03 | — | — |  |
| openai-community/gpt2 [max_new_tokens=128, seq_len=256] | 1 | 0.053 | — | 0.015 | 0.03 | — | — |  |
| openai-community/gpt2 [max_new_tokens=128, seq_len=256] | 8 | 0.059 | — | 0.022 | 0.03 | — | — |  |
| openai-community/gpt2 [max_new_tokens=128, seq_len=256] | 16 | 0.078 | — | 0.030 | 0.03 | — | — |  |
| openai-community/gpt2 [max_new_tokens=128, seq_len=256] | 32 | 0.104 | — | 0.044 | 0.03 | — | — |  |
| openai-community/gpt2 [max_new_tokens=128, seq_len=256] | 64 | 0.155 | — | 0.069 | 0.03 | — | — |  |
| openai-community/gpt2 [max_new_tokens=128, seq_len=256] | 128 | 0.263 | — | 0.102 | 0.04 | — | — |  |
| openai-community/gpt2 [max_new_tokens=128, seq_len=512] | 1 | — | — | — | 0.03 | 0.00 | 0.087 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2 [max_new_tokens=128, seq_len=512] | 8 | — | — | — | 0.04 | 0.00 | 0.083 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2 [max_new_tokens=128, seq_len=512] | 16 | — | — | — | 0.03 | 0.00 | 0.089 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2 [max_new_tokens=128, seq_len=512] | 32 | — | — | — | 0.03 | 0.00 | 0.086 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2 [max_new_tokens=128, seq_len=512] | 64 | — | — | — | 0.04 | 0.00 | 0.079 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2 [max_new_tokens=128, seq_len=512] | 128 | — | — | — | 0.04 | 0.00 | 0.074 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2 [max_new_tokens=256, seq_len=128] | 1 | 0.048 | — | 0.016 | 0.04 | — | — |  |
| openai-community/gpt2 [max_new_tokens=256, seq_len=128] | 8 | 0.057 | — | 0.028 | 0.04 | — | — |  |
| openai-community/gpt2 [max_new_tokens=256, seq_len=128] | 16 | 0.058 | — | 0.044 | 0.04 | — | — |  |
| openai-community/gpt2 [max_new_tokens=256, seq_len=128] | 32 | 0.077 | — | 0.069 | 0.04 | — | — |  |
| openai-community/gpt2 [max_new_tokens=256, seq_len=128] | 64 | 0.102 | — | 0.125 | 0.04 | — | — |  |
| openai-community/gpt2 [max_new_tokens=256, seq_len=128] | 128 | 0.152 | — | 0.183 | 0.04 | — | — |  |
| openai-community/gpt2 [max_new_tokens=256, seq_len=256] | 1 | 0.051 | — | 0.016 | 0.04 | — | — |  |
| openai-community/gpt2 [max_new_tokens=256, seq_len=256] | 8 | 0.059 | — | 0.031 | 0.04 | — | — |  |
| openai-community/gpt2 [max_new_tokens=256, seq_len=256] | 16 | 0.078 | — | 0.046 | 0.04 | — | — |  |
| openai-community/gpt2 [max_new_tokens=256, seq_len=256] | 32 | 0.093 | — | 0.076 | 0.04 | — | — |  |
| openai-community/gpt2 [max_new_tokens=256, seq_len=256] | 64 | 0.158 | — | 0.122 | 0.04 | — | — |  |
| openai-community/gpt2 [max_new_tokens=256, seq_len=256] | 128 | 0.251 | — | 0.187 | 0.04 | — | — |  |
| openai-community/gpt2 [max_new_tokens=256, seq_len=512] | 1 | — | — | — | 0.04 | 0.00 | 0.078 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2 [max_new_tokens=256, seq_len=512] | 8 | — | — | — | 0.04 | 0.00 | 0.082 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2 [max_new_tokens=256, seq_len=512] | 16 | — | — | — | 0.04 | 0.00 | 0.077 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2 [max_new_tokens=256, seq_len=512] | 32 | — | — | — | 0.04 | 0.00 | 0.083 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2 [max_new_tokens=256, seq_len=512] | 64 | — | — | — | 0.04 | 0.00 | 0.069 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2 [max_new_tokens=256, seq_len=512] | 128 | — | — | — | 0.05 | 0.00 | 0.058 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2 [max_new_tokens=512, seq_len=128] | 1 | — | — | — | 0.05 | 0.00 | 0.064 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2 [max_new_tokens=512, seq_len=128] | 8 | — | — | — | 0.04 | 0.00 | 0.071 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2 [max_new_tokens=512, seq_len=128] | 16 | — | — | — | 0.04 | 0.00 | 0.067 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2 [max_new_tokens=512, seq_len=128] | 32 | — | — | — | 0.04 | 0.00 | 0.068 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2 [max_new_tokens=512, seq_len=128] | 64 | — | — | — | 0.05 | 0.00 | 0.064 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2 [max_new_tokens=512, seq_len=128] | 128 | — | — | — | 0.05 | 0.00 | 0.054 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2 [max_new_tokens=512, seq_len=256] | 1 | — | — | — | 0.05 | 0.00 | 0.061 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2 [max_new_tokens=512, seq_len=256] | 8 | — | — | — | 0.04 | 0.00 | 0.067 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2 [max_new_tokens=512, seq_len=256] | 16 | — | — | — | 0.04 | 0.00 | 0.071 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2 [max_new_tokens=512, seq_len=256] | 32 | — | — | — | 0.04 | 0.00 | 0.069 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2 [max_new_tokens=512, seq_len=256] | 64 | — | — | — | 0.05 | 0.00 | 0.060 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2 [max_new_tokens=512, seq_len=256] | 128 | — | — | — | 0.06 | 0.00 | 0.047 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2 [max_new_tokens=512, seq_len=512] | 1 | — | — | — | 0.05 | 0.00 | 0.063 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2 [max_new_tokens=512, seq_len=512] | 8 | — | — | — | 0.04 | 0.00 | 0.066 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2 [max_new_tokens=512, seq_len=512] | 16 | — | — | — | 0.04 | 0.00 | 0.066 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2 [max_new_tokens=512, seq_len=512] | 32 | — | — | — | 0.04 | 0.00 | 0.067 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2 [max_new_tokens=512, seq_len=512] | 64 | — | — | — | 0.06 | 0.00 | 0.053 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2 [max_new_tokens=512, seq_len=512] | 128 | — | — | — | 0.07 | 0.00 | 0.040 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=128] | 1 | 0.048 | — | 0.015 | 0.04 | — | — |  |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=128] | 8 | 0.054 | — | 0.021 | 0.04 | — | — |  |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=128] | 16 | 0.056 | — | 0.027 | 0.04 | — | — |  |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=128] | 32 | 0.075 | — | 0.040 | 0.04 | — | — |  |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=128] | 64 | 0.096 | — | 0.063 | 0.04 | — | — |  |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=128] | 128 | 0.148 | — | 0.085 | 0.04 | — | — |  |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=256] | 1 | 0.052 | — | 0.016 | 0.04 | — | — |  |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=256] | 8 | 0.060 | — | 0.020 | 0.04 | — | — |  |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=256] | 16 | 0.071 | — | 0.027 | 0.04 | — | — |  |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=256] | 32 | 0.099 | — | 0.041 | 0.04 | — | — |  |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=256] | 64 | 0.149 | — | 0.051 | 0.04 | — | — |  |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=256] | 128 | 0.242 | — | 0.091 | 0.05 | — | — |  |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=512] | 1 | — | — | — | 0.04 | 0.00 | 0.076 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=512] | 8 | — | — | — | 0.04 | 0.00 | 0.074 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=512] | 16 | — | — | — | 0.04 | 0.00 | 0.078 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=512] | 32 | — | — | — | 0.04 | 0.00 | 0.074 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=512] | 64 | — | — | — | 0.05 | 0.00 | 0.060 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=512] | 128 | — | — | — | 0.06 | 0.00 | 0.052 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=128] | 1 | 0.049 | — | 0.015 | 0.05 | — | — |  |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=128] | 8 | 0.053 | — | 0.024 | 0.05 | — | — |  |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=128] | 16 | 0.057 | — | 0.039 | 0.04 | — | — |  |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=128] | 32 | 0.073 | — | 0.059 | 0.04 | — | — |  |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=128] | 64 | 0.098 | — | 0.097 | 0.05 | — | — |  |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=128] | 128 | 0.150 | — | 0.163 | 0.05 | — | — |  |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=256] | 1 | 0.050 | — | 0.014 | 0.05 | — | — |  |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=256] | 8 | 0.057 | — | 0.026 | 0.04 | — | — |  |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=256] | 16 | 0.075 | — | 0.035 | 0.04 | — | — |  |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=256] | 32 | 0.094 | — | 0.066 | 0.04 | — | — |  |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=256] | 64 | 0.148 | — | 0.093 | 0.05 | — | — |  |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=256] | 128 | 0.238 | — | 0.164 | 0.06 | — | — |  |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=512] | 1 | — | — | — | 0.05 | 0.00 | 0.061 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=512] | 8 | — | — | — | 0.05 | 0.00 | 0.065 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=512] | 16 | — | — | — | 0.04 | 0.00 | 0.068 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=512] | 32 | — | — | — | 0.05 | 0.00 | 0.061 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=512] | 64 | — | — | — | 0.06 | 0.00 | 0.049 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=512] | 128 | — | — | — | 0.08 | 0.00 | 0.036 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=128] | 1 | — | — | — | 0.06 | 0.00 | 0.053 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=128] | 8 | — | — | — | 0.05 | 0.00 | 0.055 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=128] | 16 | — | — | — | 0.05 | 0.00 | 0.058 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=128] | 32 | — | — | — | 0.05 | 0.00 | 0.055 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=128] | 64 | — | — | — | 0.07 | 0.00 | 0.045 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=128] | 128 | — | — | — | 0.09 | 0.00 | 0.032 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=256] | 1 | — | — | — | 0.06 | 0.00 | 0.053 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=256] | 8 | — | — | — | 0.05 | 0.00 | 0.057 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=256] | 16 | — | — | — | 0.05 | 0.00 | 0.060 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=256] | 32 | — | — | — | 0.05 | 0.00 | 0.054 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=256] | 64 | — | — | — | 0.07 | 0.00 | 0.040 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=256] | 128 | — | — | — | 0.11 | 0.00 | 0.027 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=512] | 1 | — | — | — | 0.06 | 0.00 | 0.052 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=512] | 8 | — | — | — | 0.06 | 0.00 | 0.051 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=512] | 16 | — | — | — | 0.05 | 0.00 | 0.057 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=512] | 32 | — | — | — | 0.06 | 0.00 | 0.047 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=512] | 64 | — | — | — | 0.10 | 0.00 | 0.031 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=512] | 128 | — | — | — | 0.14 | 0.00 | 0.021 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=128] | 1 | 0.050 | — | 0.014 | 0.05 | — | — |  |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=128] | 8 | 0.059 | — | 0.020 | 0.04 | — | — |  |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=128] | 16 | 0.059 | — | 0.024 | 0.04 | — | — |  |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=128] | 32 | 0.079 | — | 0.040 | 0.04 | — | — |  |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=128] | 64 | 0.103 | — | 0.046 | 0.05 | — | — |  |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=128] | 128 | 0.142 | — | 0.079 | 0.06 | — | — |  |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=256] | 1 | 0.051 | — | 0.014 | 0.05 | — | — |  |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=256] | 8 | 0.056 | — | 0.017 | 0.05 | — | — |  |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=256] | 16 | 0.073 | — | 0.027 | 0.05 | — | — |  |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=256] | 32 | 0.095 | — | 0.029 | 0.05 | — | — |  |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=256] | 64 | 0.135 | — | 0.048 | 0.06 | — | — |  |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=256] | 128 | 0.233 | — | 0.088 | 0.08 | — | — |  |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=512] | 1 | — | — | — | 0.05 | 0.00 | 0.062 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=512] | 8 | — | — | — | 0.04 | 0.00 | 0.069 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=512] | 16 | — | — | — | 0.05 | 0.00 | 0.058 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=512] | 32 | — | — | — | 0.05 | 0.00 | 0.054 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=512] | 64 | — | — | — | 0.08 | 0.00 | 0.039 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=512] | 128 | — | — | — | 0.10 | 0.00 | 0.028 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=128] | 1 | 0.050 | — | 0.015 | 0.06 | — | — |  |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=128] | 8 | 0.054 | — | 0.025 | 0.05 | — | — |  |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=128] | 16 | 0.056 | — | 0.034 | 0.05 | — | — |  |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=128] | 32 | 0.078 | — | 0.052 | 0.06 | — | — |  |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=128] | 64 | 0.096 | — | 0.084 | 0.07 | — | — |  |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=128] | 128 | 0.151 | — | 0.163 | 0.09 | — | — |  |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=256] | 1 | 0.049 | — | 0.015 | 0.06 | — | — |  |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=256] | 8 | 0.052 | — | 0.025 | 0.05 | — | — |  |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=256] | 16 | 0.067 | — | 0.033 | 0.05 | — | — |  |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=256] | 32 | 0.104 | — | 0.051 | 0.06 | — | — |  |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=256] | 64 | 0.146 | — | 0.076 | 0.08 | — | — |  |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=256] | 128 | 0.257 | — | 0.148 | 0.12 | — | — |  |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=512] | 1 | — | — | — | 0.06 | 0.00 | 0.051 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=512] | 8 | — | — | — | 0.05 | 0.00 | 0.055 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=512] | 16 | — | — | — | 0.06 | 0.00 | 0.050 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=512] | 32 | — | — | — | 0.08 | 0.00 | 0.039 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=512] | 64 | — | — | — | 0.11 | 0.00 | 0.027 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=512] | 128 | — | — | — | 0.18 | 0.00 | 0.016 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=128] | 1 | — | — | — | 0.07 | 0.00 | 0.042 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=128] | 8 | — | — | — | 0.06 | 0.00 | 0.046 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=128] | 16 | — | — | — | 0.07 | 0.00 | 0.043 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=128] | 32 | — | — | — | 0.09 | 0.00 | 0.034 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=128] | 64 | — | — | — | 0.13 | 0.00 | 0.023 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=128] | 128 | — | — | — | 0.20 | 0.00 | 0.015 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=256] | 1 | — | — | — | 0.07 | 0.00 | 0.043 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=256] | 8 | — | — | — | 0.06 | 0.00 | 0.046 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=256] | 16 | — | — | — | 0.07 | 0.00 | 0.040 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=256] | 32 | — | — | — | 0.10 | 0.00 | 0.030 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=256] | 64 | — | — | — | 0.16 | 0.00 | 0.019 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=256] | 128 | — | — | — | 0.25 | 0.00 | 0.012 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=512] | 1 | — | — | — | 0.07 | 0.00 | 0.043 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=512] | 8 | — | — | — | 0.07 | 0.00 | 0.045 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=512] | 16 | — | — | — | 0.08 | 0.00 | 0.039 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=512] | 32 | — | — | — | 0.13 | 0.00 | 0.023 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=512] | 64 | — | — | — | 0.20 | 0.00 | 0.015 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=512] | 128 | — | — | — | 0.37 | 0.00 | 0.008 | host_schedule_scale=1.000(vision_conv2d) |

→ compute 열이 1.0에서 크게 벗어나면 host_schedule_scale 을 의심한다.
→ h2d/d2h 열이 벗어나면 bytes 정의 또는 대역폭 상수를 의심한다.
→ host_gap/sync_ms는 09부터 근사 대조가 가능하다 (04 트랩 D 갱신) — **MAPE에는 넣지 않는다**: host_gap엔 sync 반환 말고도 Python 루프 비용이 섞여 있어 정의가 정확히 같지 않다.

## 4. 정의 간 격차 (예측기에 대응값 없음)
| model | batch | A(단일) | B(버스트) | B_cold | C(지속) | pipelining_gain | throttle_ratio | throttle_ratio_cold | 예측기 오차 P/A−1 | 지속 하락 C/A |
|---|---|---|---|---|---|---|---|---|---|---|
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=128] | 1 | 0.60 | — | — | — | — | — | — | -7.9% | — |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=128] | 8 | 4.66 | — | — | — | — | — | — | -7.8% | — |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=128] | 16 | 9.37 | — | — | — | — | — | — | -8.6% | — |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=128] | 32 | 18.40 | — | — | — | — | — | — | -6.3% | — |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=128] | 64 | 35.94 | — | — | — | — | — | — | -7.2% | — |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=128] | 128 | 59.90 | — | — | — | — | — | — | -0.6% | — |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=256] | 1 | 0.61 | — | — | — | — | — | — | -8.9% | — |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=256] | 8 | 4.64 | — | — | — | — | — | — | -7.1% | — |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=256] | 16 | 9.09 | — | — | — | — | — | — | -6.2% | — |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=256] | 32 | 17.92 | 17.88 | — | 17.90 | 0.998 | 1.001 | — | -6.2% | 0.999 |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=256] | 64 | 34.67 | — | — | — | — | — | — | -10.4% | — |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=256] | 128 | 42.13 | — | — | — | — | — | — | +15.1% | — |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=512] | 1 | 0.61 | — | — | — | — | — | — | -7.6% | — |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=512] | 8 | 4.65 | — | — | — | — | — | — | -6.2% | — |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=512] | 16 | 8.98 | — | — | — | — | — | — | -5.9% | — |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=512] | 32 | 17.69 | — | — | — | — | — | — | -11.6% | — |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=512] | 64 | 24.43 | — | — | — | — | — | — | +7.1% | — |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=512] | 128 | 26.39 | — | — | — | — | — | — | +30.7% | — |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=128] | 1 | 0.30 | — | — | — | — | — | — | -8.4% | — |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=128] | 8 | 2.35 | — | — | — | — | — | — | -8.1% | — |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=128] | 16 | 4.71 | — | — | — | — | — | — | -8.4% | — |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=128] | 32 | 9.30 | — | — | — | — | — | — | -6.4% | — |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=128] | 64 | 18.51 | — | — | — | — | — | — | -8.6% | — |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=128] | 128 | 26.82 | — | — | — | — | — | — | +9.1% | — |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=256] | 1 | 0.30 | — | — | — | — | — | — | -7.6% | — |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=256] | 8 | 2.34 | — | — | — | — | — | — | -7.1% | — |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=256] | 16 | 4.62 | — | — | — | — | — | — | -6.5% | — |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=256] | 32 | 9.26 | — | — | — | — | — | — | -7.2% | — |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=256] | 64 | 17.21 | — | — | — | — | — | — | -5.8% | — |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=256] | 128 | 19.92 | — | — | — | — | — | — | +25.4% | — |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=512] | 1 | 0.30 | — | — | — | — | — | — | -7.1% | — |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=512] | 8 | 2.34 | — | — | — | — | — | — | -5.7% | — |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=512] | 16 | 4.55 | — | — | — | — | — | — | -5.0% | — |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=512] | 32 | 9.16 | — | — | — | — | — | — | -11.4% | — |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=512] | 64 | 12.26 | — | — | — | — | — | — | +13.0% | — |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=512] | 128 | 13.30 | — | — | — | — | — | — | +40.5% | — |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=128] | 1 | 0.15 | — | — | — | — | — | — | -7.5% | — |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=128] | 8 | 1.17 | — | — | — | — | — | — | -7.3% | — |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=128] | 16 | 2.35 | — | — | — | — | — | — | -7.4% | — |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=128] | 32 | 4.71 | — | — | — | — | — | — | -7.5% | — |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=128] | 64 | 8.46 | — | — | — | — | — | — | -1.2% | — |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=128] | 128 | 10.43 | — | — | — | — | — | — | +27.1% | — |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=256] | 1 | 0.15 | — | — | — | — | — | — | -7.8% | — |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=256] | 8 | 1.17 | — | — | — | — | — | — | -6.8% | — |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=256] | 16 | 2.32 | — | — | — | — | — | — | -6.3% | — |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=256] | 32 | 4.73 | — | — | — | — | — | — | -9.8% | — |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=256] | 64 | 7.48 | — | — | — | — | — | — | +5.4% | — |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=256] | 128 | 8.37 | — | — | — | — | — | — | +38.4% | — |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=512] | 1 | 0.15 | — | — | — | — | — | — | -6.6% | — |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=512] | 8 | 1.17 | — | — | — | — | — | — | -4.8% | — |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=512] | 16 | 2.28 | — | — | — | — | — | — | -4.6% | — |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=512] | 32 | 4.49 | — | — | — | — | — | — | -10.2% | — |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=512] | 64 | 5.55 | — | — | — | — | — | — | +21.0% | — |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=512] | 128 | 6.04 | — | — | — | — | — | — | +49.5% | — |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=128] | 1 | 0.79 | — | — | — | — | — | — | -10.8% | — |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=128] | 8 | 6.05 | — | — | — | — | — | — | -8.8% | — |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=128] | 16 | 12.06 | — | — | — | — | — | — | -8.5% | — |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=128] | 32 | 23.25 | — | — | — | — | — | — | -7.7% | — |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=128] | 64 | 47.10 | — | — | — | — | — | — | -10.3% | — |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=128] | 128 | 74.83 | — | — | — | — | — | — | -2.2% | — |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=256] | 1 | 0.78 | — | — | — | — | — | — | -10.4% | — |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=256] | 8 | 6.08 | — | — | — | — | — | — | -10.4% | — |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=256] | 16 | 11.96 | — | — | — | — | — | — | -8.9% | — |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=256] | 32 | 22.93 | 23.05 | — | 22.77 | 1.005 | 0.988 | — | -8.9% | 0.993 |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=256] | 64 | 42.87 | — | — | — | — | — | — | -10.5% | — |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=256] | 128 | 49.81 | — | — | — | — | — | — | +14.9% | — |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=512] | 1 | 0.78 | — | — | — | — | — | — | -9.3% | — |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=512] | 8 | 6.00 | — | — | — | — | — | — | -10.6% | — |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=512] | 16 | 11.68 | — | — | — | — | — | — | -9.8% | — |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=512] | 32 | 22.45 | — | — | — | — | — | — | -14.8% | — |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=512] | 64 | 27.26 | — | — | — | — | — | — | +12.1% | — |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=512] | 128 | 30.18 | — | — | — | — | — | — | +25.5% | — |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=128] | 1 | 0.39 | — | — | — | — | — | — | -10.7% | — |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=128] | 8 | 3.06 | — | — | — | — | — | — | -10.0% | — |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=128] | 16 | 6.07 | — | — | — | — | — | — | -8.7% | — |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=128] | 32 | 11.83 | — | — | — | — | — | — | -8.1% | — |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=128] | 64 | 23.70 | — | — | — | — | — | — | -10.0% | — |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=128] | 128 | 32.15 | — | — | — | — | — | — | +10.4% | — |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=256] | 1 | 0.39 | — | — | — | — | — | — | -10.2% | — |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=256] | 8 | 3.04 | — | — | — | — | — | — | -10.4% | — |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=256] | 16 | 6.00 | — | — | — | — | — | — | -8.1% | — |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=256] | 32 | 11.72 | — | — | — | — | — | — | -8.3% | — |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=256] | 64 | 20.04 | — | — | — | — | — | — | +0.3% | — |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=256] | 128 | 23.12 | — | — | — | — | — | — | +26.8% | — |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=512] | 1 | 0.39 | — | — | — | — | — | — | -9.6% | — |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=512] | 8 | 3.04 | — | — | — | — | — | — | -10.4% | — |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=512] | 16 | 6.01 | — | — | — | — | — | — | -9.6% | — |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=512] | 32 | 11.43 | — | — | — | — | — | — | -12.0% | — |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=512] | 64 | 13.49 | — | — | — | — | — | — | +21.7% | — |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=512] | 128 | 14.97 | — | — | — | — | — | — | +39.1% | — |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=128] | 1 | 0.19 | — | — | — | — | — | — | -9.7% | — |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=128] | 8 | 1.51 | — | — | — | — | — | — | -9.4% | — |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=128] | 16 | 3.01 | — | — | — | — | — | — | -7.6% | — |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=128] | 32 | 5.98 | — | — | — | — | — | — | -8.6% | — |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=128] | 64 | 9.89 | — | — | — | — | — | — | +5.4% | — |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=128] | 128 | 12.07 | — | — | — | — | — | — | +29.9% | — |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=256] | 1 | 0.20 | — | — | — | — | — | — | -10.5% | — |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=256] | 8 | 1.53 | — | — | — | — | — | — | -11.2% | — |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=256] | 16 | 3.05 | — | — | — | — | — | — | -9.4% | — |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=256] | 32 | 5.97 | — | — | — | — | — | — | -10.2% | — |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=256] | 64 | 8.38 | — | — | — | — | — | — | +15.6% | — |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=256] | 128 | 9.48 | — | — | — | — | — | — | +41.2% | — |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=512] | 1 | 0.19 | — | — | — | — | — | — | -8.0% | — |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=512] | 8 | 1.50 | — | — | — | — | — | — | -8.5% | — |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=512] | 16 | 3.02 | — | — | — | — | — | — | -9.2% | — |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=512] | 32 | 5.24 | — | — | — | — | — | — | -4.2% | — |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=512] | 64 | 6.06 | — | — | — | — | — | — | +31.4% | — |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=512] | 128 | 6.68 | — | — | — | — | — | — | +50.8% | — |
| facebook/opt-125m [max_new_tokens=128, seq_len=128] | 1 | 2.04 | — | — | — | — | — | — | +20.9% | — |
| facebook/opt-125m [max_new_tokens=128, seq_len=128] | 8 | 16.08 | — | — | — | — | — | — | +18.4% | — |
| facebook/opt-125m [max_new_tokens=128, seq_len=128] | 16 | 31.91 | — | — | — | — | — | — | +19.4% | — |
| facebook/opt-125m [max_new_tokens=128, seq_len=128] | 32 | 63.05 | — | — | — | — | — | — | +15.5% | — |
| facebook/opt-125m [max_new_tokens=128, seq_len=128] | 64 | 111.41 | — | — | — | — | — | — | +21.2% | — |
| facebook/opt-125m [max_new_tokens=128, seq_len=128] | 128 | 181.81 | — | — | — | — | — | — | +21.5% | — |
| facebook/opt-125m [max_new_tokens=128, seq_len=256] | 1 | 1.99 | — | — | — | — | — | — | +23.6% | — |
| facebook/opt-125m [max_new_tokens=128, seq_len=256] | 8 | 15.67 | — | — | — | — | — | — | +21.2% | — |
| facebook/opt-125m [max_new_tokens=128, seq_len=256] | 16 | 31.14 | — | — | — | — | — | — | +19.9% | — |
| facebook/opt-125m [max_new_tokens=128, seq_len=256] | 32 | 56.98 | 57.95 | — | 57.21 | 1.017 | 0.987 | — | +23.3% | 1.004 |
| facebook/opt-125m [max_new_tokens=128, seq_len=256] | 64 | 95.06 | — | — | — | — | — | — | +21.6% | — |
| facebook/opt-125m [max_new_tokens=128, seq_len=256] | 128 | 139.13 | — | — | — | — | — | — | +12.3% | — |
| facebook/opt-125m [max_new_tokens=128, seq_len=512] | 1 | 2.01 | — | — | — | — | — | — | +22.1% | — |
| facebook/opt-125m [max_new_tokens=128, seq_len=512] | 8 | 15.58 | — | — | — | — | — | — | +20.4% | — |
| facebook/opt-125m [max_new_tokens=128, seq_len=512] | 16 | 28.68 | — | — | — | — | — | — | +22.0% | — |
| facebook/opt-125m [max_new_tokens=128, seq_len=512] | 32 | 48.57 | — | — | — | — | — | — | +27.7% | — |
| facebook/opt-125m [max_new_tokens=128, seq_len=512] | 64 | 71.75 | — | — | — | — | — | — | +19.2% | — |
| facebook/opt-125m [max_new_tokens=128, seq_len=512] | 128 | 95.70 | — | — | — | — | — | — | +1.2% | — |
| facebook/opt-125m [max_new_tokens=256, seq_len=128] | 1 | 1.01 | — | — | — | — | — | — | +22.6% | — |
| facebook/opt-125m [max_new_tokens=256, seq_len=128] | 8 | 7.92 | — | — | — | — | — | — | +20.3% | — |
| facebook/opt-125m [max_new_tokens=256, seq_len=128] | 16 | 15.65 | — | — | — | — | — | — | +21.1% | — |
| facebook/opt-125m [max_new_tokens=256, seq_len=128] | 32 | 29.81 | — | — | — | — | — | — | +21.3% | — |
| facebook/opt-125m [max_new_tokens=256, seq_len=128] | 64 | 51.90 | — | — | — | — | — | — | +22.7% | — |
| facebook/opt-125m [max_new_tokens=256, seq_len=128] | 128 | 81.04 | — | — | — | — | — | — | +17.1% | — |
| facebook/opt-125m [max_new_tokens=256, seq_len=256] | 1 | 1.00 | — | — | — | — | — | — | +22.4% | — |
| facebook/opt-125m [max_new_tokens=256, seq_len=256] | 8 | 7.89 | — | — | — | — | — | — | +20.6% | — |
| facebook/opt-125m [max_new_tokens=256, seq_len=256] | 16 | 15.43 | — | — | — | — | — | — | +20.7% | — |
| facebook/opt-125m [max_new_tokens=256, seq_len=256] | 32 | 27.93 | — | — | — | — | — | — | +25.9% | — |
| facebook/opt-125m [max_new_tokens=256, seq_len=256] | 64 | 45.42 | — | — | — | — | — | — | +22.5% | — |
| facebook/opt-125m [max_new_tokens=256, seq_len=256] | 128 | 66.08 | — | — | — | — | — | — | +7.8% | — |
| facebook/opt-125m [max_new_tokens=256, seq_len=512] | 1 | 1.01 | — | — | — | — | — | — | +20.9% | — |
| facebook/opt-125m [max_new_tokens=256, seq_len=512] | 8 | 7.87 | — | — | — | — | — | — | +19.5% | — |
| facebook/opt-125m [max_new_tokens=256, seq_len=512] | 16 | 14.48 | — | — | — | — | — | — | +20.6% | — |
| facebook/opt-125m [max_new_tokens=256, seq_len=512] | 32 | 24.44 | — | — | — | — | — | — | +24.5% | — |
| facebook/opt-125m [max_new_tokens=256, seq_len=512] | 64 | 36.10 | — | — | — | — | — | — | +15.7% | — |
| facebook/opt-125m [max_new_tokens=256, seq_len=512] | 128 | 47.99 | — | — | — | — | — | — | -1.1% | — |
| facebook/opt-125m [max_new_tokens=512, seq_len=128] | 1 | 0.50 | — | — | — | — | — | — | +23.6% | — |
| facebook/opt-125m [max_new_tokens=512, seq_len=128] | 8 | 3.91 | — | — | — | — | — | — | +21.8% | — |
| facebook/opt-125m [max_new_tokens=512, seq_len=128] | 16 | 7.57 | — | — | — | — | — | — | +23.2% | — |
| facebook/opt-125m [max_new_tokens=512, seq_len=128] | 32 | 13.90 | — | — | — | — | — | — | +26.3% | — |
| facebook/opt-125m [max_new_tokens=512, seq_len=128] | 64 | 22.83 | — | — | — | — | — | — | +22.9% | — |
| facebook/opt-125m [max_new_tokens=512, seq_len=128] | 128 | 33.71 | — | — | — | — | — | — | +8.3% | — |
| facebook/opt-125m [max_new_tokens=512, seq_len=256] | 1 | 0.50 | — | — | — | — | — | — | +22.0% | — |
| facebook/opt-125m [max_new_tokens=512, seq_len=256] | 8 | 3.94 | — | — | — | — | — | — | +20.4% | — |
| facebook/opt-125m [max_new_tokens=512, seq_len=256] | 16 | 7.44 | — | — | — | — | — | — | +22.1% | — |
| facebook/opt-125m [max_new_tokens=512, seq_len=256] | 32 | 13.11 | — | — | — | — | — | — | +26.3% | — |
| facebook/opt-125m [max_new_tokens=512, seq_len=256] | 64 | 20.65 | — | — | — | — | — | — | +18.5% | — |
| facebook/opt-125m [max_new_tokens=512, seq_len=256] | 128 | 28.75 | — | — | — | — | — | — | +2.4% | — |
| facebook/opt-125m [max_new_tokens=512, seq_len=512] | 1 | 0.51 | — | — | — | — | — | — | +20.1% | — |
| facebook/opt-125m [max_new_tokens=512, seq_len=512] | 8 | 3.92 | — | — | — | — | — | — | +19.7% | — |
| facebook/opt-125m [max_new_tokens=512, seq_len=512] | 16 | 7.04 | — | — | — | — | — | — | +20.5% | — |
| facebook/opt-125m [max_new_tokens=512, seq_len=512] | 32 | 11.58 | — | — | — | — | — | — | +21.2% | — |
| facebook/opt-125m [max_new_tokens=512, seq_len=512] | 64 | 16.93 | — | — | — | — | — | — | +10.7% | — |
| facebook/opt-125m [max_new_tokens=512, seq_len=512] | 128 | 21.84 | — | — | — | — | — | — | -2.8% | — |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=128] | 1 | 0.46 | — | — | — | — | — | — | +8.3% | — |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=128] | 8 | 3.48 | — | — | — | — | — | — | +12.0% | — |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=128] | 16 | 6.92 | — | — | — | — | — | — | +12.3% | — |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=128] | 32 | 13.77 | — | — | — | — | — | — | +11.7% | — |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=128] | 64 | 24.09 | — | — | — | — | — | — | +7.7% | — |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=128] | 128 | 25.84 | — | — | — | — | — | — | +48.2% | — |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=256] | 1 | 0.23 | — | — | — | — | — | — | +9.4% | — |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=256] | 8 | 1.72 | — | — | — | — | — | — | +13.7% | — |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=256] | 16 | 3.41 | — | — | — | — | — | — | +13.0% | — |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=256] | 32 | 6.85 | — | — | — | — | — | — | +6.3% | — |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=256] | 64 | 10.45 | — | — | — | — | — | — | +6.4% | — |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=256] | 128 | 10.95 | — | — | — | — | — | — | +34.4% | — |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=512] | 1 | 0.11 | — | — | — | — | — | — | +9.6% | — |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=512] | 8 | 0.86 | — | — | — | — | — | — | +14.2% | — |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=512] | 16 | 1.73 | — | — | — | — | — | — | +6.5% | — |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=512] | 32 | 3.06 | — | — | — | — | — | — | -1.9% | — |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=512] | 64 | 3.97 | — | — | — | — | — | — | +2.2% | — |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=512] | 128 | 4.12 | — | — | — | — | — | — | +19.2% | — |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=128] | 1 | 0.46 | — | — | — | — | — | — | +8.9% | — |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=128] | 8 | 3.44 | — | — | — | — | — | — | +12.6% | — |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=128] | 16 | 6.84 | — | — | — | — | — | — | +12.1% | — |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=128] | 32 | 13.03 | 13.11 | — | 13.37 | 1.006 | 1.020 | — | +14.4% | 1.026 |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=128] | 64 | 15.12 | — | — | — | — | — | — | +53.6% | — |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=128] | 128 | 16.01 | — | — | — | — | — | — | +89.9% | — |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=256] | 1 | 0.23 | — | — | — | — | — | — | +8.5% | — |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=256] | 8 | 1.73 | — | — | — | — | — | — | +12.4% | — |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=256] | 16 | 3.49 | — | — | — | — | — | — | +9.4% | — |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=256] | 32 | 6.32 | — | — | — | — | — | — | +13.1% | — |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=256] | 64 | 6.91 | — | — | — | — | — | — | +46.0% | — |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=256] | 128 | 7.33 | — | — | — | — | — | — | +71.7% | — |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=512] | 1 | 0.11 | — | — | — | — | — | — | +9.2% | — |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=512] | 8 | 0.86 | — | — | — | — | — | — | +14.0% | — |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=512] | 16 | 1.73 | — | — | — | — | — | — | +4.9% | — |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=512] | 32 | 2.64 | — | — | — | — | — | — | +10.9% | — |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=512] | 64 | 2.87 | — | — | — | — | — | — | +31.4% | — |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=512] | 128 | 3.02 | — | — | — | — | — | — | +47.2% | — |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=128] | 1 | 0.45 | — | — | — | — | — | — | +10.8% | — |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=128] | 8 | 3.38 | — | — | — | — | — | — | +13.5% | — |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=128] | 16 | 6.67 | — | — | — | — | — | — | +11.3% | — |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=128] | 32 | 8.21 | — | — | — | — | — | — | +58.7% | — |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=128] | 64 | 9.06 | — | — | — | — | — | — | +90.7% | — |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=128] | 128 | 9.47 | — | — | — | — | — | — | +124.2% | — |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=256] | 1 | 0.23 | — | — | — | — | — | — | +9.9% | — |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=256] | 8 | 1.73 | — | — | — | — | — | — | +12.6% | — |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=256] | 16 | 3.43 | — | — | — | — | — | — | +9.6% | — |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=256] | 32 | 4.04 | — | — | — | — | — | — | +56.2% | — |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=256] | 64 | 4.41 | — | — | — | — | — | — | +83.8% | — |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=256] | 128 | 4.63 | — | — | — | — | — | — | +111.3% | — |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=512] | 1 | 0.11 | — | — | — | — | — | — | +9.7% | — |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=512] | 8 | 0.87 | — | — | — | — | — | — | +12.9% | — |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=512] | 16 | 1.63 | — | — | — | — | — | — | +9.3% | — |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=512] | 32 | 1.81 | — | — | — | — | — | — | +45.9% | — |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=512] | 64 | 1.98 | — | — | — | — | — | — | +64.1% | — |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=512] | 128 | 2.07 | — | — | — | — | — | — | +82.7% | — |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=128] | 1 | 0.86 | — | — | — | — | — | — | +22.5% | — |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=128] | 8 | 6.60 | — | — | — | — | — | — | +21.1% | — |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=128] | 16 | 13.22 | — | — | — | — | — | — | +19.4% | — |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=128] | 32 | 26.37 | — | — | — | — | — | — | +19.7% | — |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=128] | 64 | 52.33 | — | — | — | — | — | — | +20.2% | — |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=128] | 128 | 104.12 | — | — | — | — | — | — | +19.4% | — |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=256] | 1 | 0.43 | — | — | — | — | — | — | +22.8% | — |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=256] | 8 | 3.27 | — | — | — | — | — | — | +21.6% | — |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=256] | 16 | 6.52 | — | — | — | — | — | — | +21.4% | — |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=256] | 32 | 12.97 | — | — | — | — | — | — | +22.0% | — |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=256] | 64 | 25.93 | — | — | — | — | — | — | +21.5% | — |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=256] | 128 | 51.90 | — | — | — | — | — | — | +17.4% | — |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=512] | 1 | 0.21 | — | — | — | — | — | — | +21.8% | — |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=512] | 8 | 1.65 | — | — | — | — | — | — | +20.4% | — |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=512] | 16 | 3.29 | — | — | — | — | — | — | +20.4% | — |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=512] | 32 | 6.54 | — | — | — | — | — | — | +21.1% | — |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=512] | 64 | 13.05 | — | — | — | — | — | — | +20.2% | — |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=512] | 128 | 25.77 | — | — | — | — | — | — | +7.7% | — |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=128] | 1 | 0.85 | — | — | — | — | — | — | +23.1% | — |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=128] | 8 | 6.53 | — | — | — | — | — | — | +22.4% | — |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=128] | 16 | 13.01 | — | — | — | — | — | — | +21.2% | — |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=128] | 32 | 25.79 | 25.91 | — | 25.82 | 1.005 | 0.997 | — | +21.5% | 1.001 |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=128] | 64 | 51.27 | — | — | — | — | — | — | +20.5% | — |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=128] | 128 | 101.04 | — | — | — | — | — | — | +16.7% | — |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=256] | 1 | 0.42 | — | — | — | — | — | — | +22.0% | — |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=256] | 8 | 3.27 | — | — | — | — | — | — | +21.5% | — |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=256] | 16 | 6.52 | — | — | — | — | — | — | +21.3% | — |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=256] | 32 | 12.92 | — | — | — | — | — | — | +22.0% | — |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=256] | 64 | 25.79 | — | — | — | — | — | — | +21.0% | — |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=256] | 128 | 51.75 | — | — | — | — | — | — | +13.3% | — |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=512] | 1 | 0.21 | — | — | — | — | — | — | +20.3% | — |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=512] | 8 | 1.65 | — | — | — | — | — | — | +20.4% | — |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=512] | 16 | 3.27 | — | — | — | — | — | — | +20.9% | — |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=512] | 32 | 6.50 | — | — | — | — | — | — | +21.5% | — |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=512] | 64 | 13.06 | — | — | — | — | — | — | +19.6% | — |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=512] | 128 | 23.99 | — | — | — | — | — | — | +11.8% | — |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=128] | 1 | 0.85 | — | — | — | — | — | — | +24.4% | — |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=128] | 8 | 6.50 | — | — | — | — | — | — | +24.7% | — |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=128] | 16 | 12.71 | — | — | — | — | — | — | +24.3% | — |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=128] | 32 | 25.05 | — | — | — | — | — | — | +23.7% | — |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=128] | 64 | 49.18 | — | — | — | — | — | — | +20.2% | — |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=128] | 128 | 75.02 | — | — | — | — | — | — | +43.7% | — |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=256] | 1 | 0.43 | — | — | — | — | — | — | +21.8% | — |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=256] | 8 | 3.30 | — | — | — | — | — | — | +22.3% | — |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=256] | 16 | 6.52 | — | — | — | — | — | — | +22.3% | — |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=256] | 32 | 13.00 | — | — | — | — | — | — | +21.3% | — |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=256] | 64 | 25.85 | — | — | — | — | — | — | +18.7% | — |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=256] | 128 | 38.07 | — | — | — | — | — | — | +47.5% | — |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=512] | 1 | 0.21 | — | — | — | — | — | — | +23.0% | — |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=512] | 8 | 1.63 | — | — | — | — | — | — | +23.6% | — |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=512] | 16 | 3.21 | — | — | — | — | — | — | +24.9% | — |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=512] | 32 | 6.41 | — | — | — | — | — | — | +24.2% | — |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=512] | 64 | 12.89 | — | — | — | — | — | — | +20.9% | — |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=512] | 128 | 17.71 | — | — | — | — | — | — | +44.5% | — |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=128] | 1 | 1.53 | — | — | — | — | — | — | +33.8% | — |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=128] | 8 | 11.66 | — | — | — | — | — | — | +37.9% | — |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=128] | 16 | 23.27 | — | — | — | — | — | — | +37.3% | — |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=128] | 32 | 46.36 | — | — | — | — | — | — | +37.0% | — |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=128] | 64 | 91.97 | — | — | — | — | — | — | +36.9% | — |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=128] | 128 | 183.79 | — | — | — | — | — | — | +36.6% | — |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=256] | 1 | 0.76 | — | — | — | — | — | — | +35.4% | — |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=256] | 8 | 5.79 | — | — | — | — | — | — | +39.1% | — |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=256] | 16 | 11.59 | — | — | — | — | — | — | +38.3% | — |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=256] | 32 | 23.03 | — | — | — | — | — | — | +38.0% | — |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=256] | 64 | 45.78 | — | — | — | — | — | — | +37.1% | — |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=256] | 128 | 90.65 | — | — | — | — | — | — | +36.8% | — |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=512] | 1 | 0.38 | — | — | — | — | — | — | +35.1% | — |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=512] | 8 | 2.91 | — | — | — | — | — | — | +38.6% | — |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=512] | 16 | 5.80 | — | — | — | — | — | — | +38.3% | — |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=512] | 32 | 11.52 | — | — | — | — | — | — | +37.4% | — |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=512] | 64 | 22.87 | — | — | — | — | — | — | +36.9% | — |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=512] | 128 | 45.91 | — | — | — | — | — | — | +30.2% | — |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=128] | 1 | 1.51 | — | — | — | — | — | — | +35.0% | — |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=128] | 8 | 11.43 | — | — | — | — | — | — | +39.9% | — |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=128] | 16 | 22.93 | — | — | — | — | — | — | +38.6% | — |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=128] | 32 | 45.30 | 45.58 | — | 45.98 | 1.006 | 1.009 | — | +40.4% | 1.015 |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=128] | 64 | 90.93 | — | — | — | — | — | — | +37.8% | — |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=128] | 128 | 179.86 | — | — | — | — | — | — | +35.9% | — |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=256] | 1 | 0.76 | — | — | — | — | — | — | +34.2% | — |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=256] | 8 | 5.83 | — | — | — | — | — | — | +37.9% | — |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=256] | 16 | 11.63 | — | — | — | — | — | — | +36.6% | — |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=256] | 32 | 23.05 | — | — | — | — | — | — | +38.1% | — |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=256] | 64 | 46.03 | — | — | — | — | — | — | +36.0% | — |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=256] | 128 | 91.88 | — | — | — | — | — | — | +32.8% | — |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=512] | 1 | 0.38 | — | — | — | — | — | — | +34.1% | — |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=512] | 8 | 2.92 | — | — | — | — | — | — | +37.9% | — |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=512] | 16 | 5.83 | — | — | — | — | — | — | +35.5% | — |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=512] | 32 | 11.59 | — | — | — | — | — | — | +36.7% | — |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=512] | 64 | 23.04 | — | — | — | — | — | — | +35.7% | — |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=512] | 128 | 46.44 | — | — | — | — | — | — | +26.8% | — |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=128] | 1 | 1.51 | — | — | — | — | — | — | +35.1% | — |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=128] | 8 | 11.56 | — | — | — | — | — | — | +38.2% | — |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=128] | 16 | 23.02 | — | — | — | — | — | — | +38.6% | — |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=128] | 32 | 45.23 | — | — | — | — | — | — | +38.7% | — |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=128] | 64 | 88.75 | — | — | — | — | — | — | +36.2% | — |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=128] | 128 | 171.44 | — | — | — | — | — | — | +31.3% | — |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=256] | 1 | 0.76 | — | — | — | — | — | — | +34.2% | — |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=256] | 8 | 5.84 | — | — | — | — | — | — | +37.4% | — |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=256] | 16 | 11.61 | — | — | — | — | — | — | +37.8% | — |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=256] | 32 | 22.98 | — | — | — | — | — | — | +37.6% | — |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=256] | 64 | 45.69 | — | — | — | — | — | — | +34.3% | — |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=256] | 128 | 90.65 | — | — | — | — | — | — | +28.5% | — |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=512] | 1 | 0.38 | — | — | — | — | — | — | +34.7% | — |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=512] | 8 | 2.91 | — | — | — | — | — | — | +38.4% | — |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=512] | 16 | 5.79 | — | — | — | — | — | — | +37.4% | — |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=512] | 32 | 11.49 | — | — | — | — | — | — | +37.4% | — |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=512] | 64 | 22.88 | — | — | — | — | — | — | +34.1% | — |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=512] | 128 | 44.96 | — | — | — | — | — | — | +26.0% | — |
| google/mobilenet_v2_1.0_224 [resolution=128] | 1 | 273.04 | — | — | — | — | — | — | — | — |
| google/mobilenet_v2_1.0_224 [resolution=128] | 8 | 2202.91 | — | — | — | — | — | — | — | — |
| google/mobilenet_v2_1.0_224 [resolution=128] | 16 | 4378.08 | — | — | — | — | — | — | — | — |
| google/mobilenet_v2_1.0_224 [resolution=128] | 32 | 8713.25 | — | — | — | — | — | — | — | — |
| google/mobilenet_v2_1.0_224 [resolution=128] | 64 | 17112.46 | — | — | — | — | — | — | — | — |
| google/mobilenet_v2_1.0_224 [resolution=128] | 128 | 33941.03 | — | — | — | — | — | — | — | — |
| google/mobilenet_v2_1.0_224 [resolution=224] | 1 | 280.49 | — | — | — | — | — | — | — | — |
| google/mobilenet_v2_1.0_224 [resolution=224] | 8 | 2244.49 | — | — | — | — | — | — | — | — |
| google/mobilenet_v2_1.0_224 [resolution=224] | 16 | 4414.47 | — | — | — | — | — | — | — | — |
| google/mobilenet_v2_1.0_224 [resolution=224] | 32 | 8814.40 | 9199.16 | — | 9196.77 | 1.044 | 1.000 | — | — | 1.043 |
| google/mobilenet_v2_1.0_224 [resolution=224] | 64 | 13703.80 | — | — | — | — | — | — | — | — |
| google/mobilenet_v2_1.0_224 [resolution=224] | 128 | 11803.45 | — | — | — | — | — | — | — | — |
| google/mobilenet_v2_1.0_224 [resolution=256] | 1 | 282.16 | — | — | — | — | — | — | — | — |
| google/mobilenet_v2_1.0_224 [resolution=256] | 8 | 2266.02 | — | — | — | — | — | — | — | — |
| google/mobilenet_v2_1.0_224 [resolution=256] | 16 | 4457.09 | — | — | — | — | — | — | — | — |
| google/mobilenet_v2_1.0_224 [resolution=256] | 32 | 9283.92 | — | — | — | — | — | — | — | — |
| google/mobilenet_v2_1.0_224 [resolution=256] | 64 | 10338.28 | — | — | — | — | — | — | — | — |
| google/mobilenet_v2_1.0_224 [resolution=256] | 128 | 9189.98 | — | — | — | — | — | — | — | — |
| google/mobilenet_v2_1.0_224 [resolution=512] | 1 | 282.04 | — | — | — | — | — | — | — | — |
| google/mobilenet_v2_1.0_224 [resolution=512] | 8 | 2289.54 | — | — | — | — | — | — | — | — |
| google/mobilenet_v2_1.0_224 [resolution=512] | 16 | 2788.13 | — | — | — | — | — | — | — | — |
| google/mobilenet_v2_1.0_224 [resolution=512] | 32 | 2518.69 | — | — | — | — | — | — | — | — |
| google/mobilenet_v2_1.0_224 [resolution=512] | 64 | 2212.41 | — | — | — | — | — | — | — | — |
| google/mobilenet_v2_1.0_224 [resolution=512] | 128 | 1942.20 | — | — | — | — | — | — | — | — |
| google/vit-large-patch16-224 | 1 | 229.53 | — | — | — | — | — | — | +1.6% | — |
| google/vit-large-patch16-224 | 8 | 1337.91 | — | — | — | — | — | — | -14.9% | — |
| google/vit-large-patch16-224 | 16 | 1504.19 | — | — | — | — | — | — | +2.4% | — |
| google/vit-large-patch16-224 | 32 | 1861.31 | 1863.78 | — | 1862.88 | 1.001 | 1.000 | — | -1.2% | 1.001 |
| google/vit-large-patch16-224 | 64 | 1932.97 | — | — | — | — | — | — | +7.0% | — |
| google/vit-large-patch16-224 | 128 | 2071.67 | — | — | — | — | — | — | -3.0% | — |
| microsoft/resnet-18 [resolution=128] | 1 | 732.29 | — | — | — | — | — | — | +67.9% | — |
| microsoft/resnet-18 [resolution=128] | 8 | 5697.13 | — | — | — | — | — | — | +68.0% | — |
| microsoft/resnet-18 [resolution=128] | 16 | 11577.57 | — | — | — | — | — | — | +60.2% | — |
| microsoft/resnet-18 [resolution=128] | 32 | 23474.82 | — | — | — | — | — | — | +39.8% | — |
| microsoft/resnet-18 [resolution=128] | 64 | 45438.41 | — | — | — | — | — | — | +8.5% | — |
| microsoft/resnet-18 [resolution=128] | 128 | 56240.97 | — | — | — | — | — | — | +5.9% | — |
| microsoft/resnet-18 [resolution=224] | 1 | 718.32 | — | — | — | — | — | — | +61.8% | — |
| microsoft/resnet-18 [resolution=224] | 8 | 5628.77 | — | — | — | — | — | — | +47.5% | — |
| microsoft/resnet-18 [resolution=224] | 16 | 11228.75 | — | — | — | — | — | — | +19.9% | — |
| microsoft/resnet-18 [resolution=224] | 32 | 17814.82 | 18028.93 | — | 18028.09 | 1.012 | 1.000 | — | +3.6% | 1.012 |
| microsoft/resnet-18 [resolution=224] | 64 | 18669.23 | — | — | — | — | — | — | +11.8% | — |
| microsoft/resnet-18 [resolution=224] | 128 | 20035.60 | — | — | — | — | — | — | +8.6% | — |
| microsoft/resnet-18 [resolution=256] | 1 | 726.38 | — | — | — | — | — | — | +68.8% | — |
| microsoft/resnet-18 [resolution=256] | 8 | 5753.62 | — | — | — | — | — | — | +42.4% | — |
| microsoft/resnet-18 [resolution=256] | 16 | 11414.59 | — | — | — | — | — | — | +9.0% | — |
| microsoft/resnet-18 [resolution=256] | 32 | 14647.41 | — | — | — | — | — | — | +4.2% | — |
| microsoft/resnet-18 [resolution=256] | 64 | 14922.44 | — | — | — | — | — | — | +12.4% | — |
| microsoft/resnet-18 [resolution=256] | 128 | 15392.69 | — | — | — | — | — | — | +7.1% | — |
| microsoft/resnet-18 [resolution=512] | 1 | 728.34 | — | — | — | — | — | — | +59.2% | — |
| microsoft/resnet-18 [resolution=512] | 8 | 3616.33 | — | — | — | — | — | — | +5.0% | — |
| microsoft/resnet-18 [resolution=512] | 16 | 3768.56 | — | — | — | — | — | — | +11.4% | — |
| microsoft/resnet-18 [resolution=512] | 32 | 3858.63 | — | — | — | — | — | — | +8.1% | — |
| microsoft/resnet-18 [resolution=512] | 64 | 3526.95 | — | — | — | — | — | — | +14.4% | — |
| microsoft/resnet-18 [resolution=512] | 128 | 3394.18 | — | — | — | — | — | — | +15.5% | — |
| microsoft/resnet-50 [resolution=128] | 1 | 312.96 | — | — | — | — | — | — | +82.4% | — |
| microsoft/resnet-50 [resolution=128] | 8 | 2476.64 | — | — | — | — | — | — | +76.8% | — |
| microsoft/resnet-50 [resolution=128] | 16 | 4987.25 | — | — | — | — | — | — | +67.4% | — |
| microsoft/resnet-50 [resolution=128] | 32 | 9959.00 | — | — | — | — | — | — | +50.6% | — |
| microsoft/resnet-50 [resolution=128] | 64 | 18604.98 | — | — | — | — | — | — | +21.0% | — |
| microsoft/resnet-50 [resolution=128] | 128 | 19668.20 | — | — | — | — | — | — | +30.4% | — |
| microsoft/resnet-50 [resolution=224] | 1 | 313.14 | — | — | — | — | — | — | +66.5% | — |
| microsoft/resnet-50 [resolution=224] | 8 | 2491.81 | — | — | — | — | — | — | +52.0% | — |
| microsoft/resnet-50 [resolution=224] | 16 | 5030.77 | — | — | — | — | — | — | +24.8% | — |
| microsoft/resnet-50 [resolution=224] | 32 | 6884.35 | 6917.07 | — | 6916.30 | 1.005 | 1.000 | — | +18.3% | 1.005 |
| microsoft/resnet-50 [resolution=224] | 64 | 6248.28 | — | — | — | — | — | — | +30.8% | — |
| microsoft/resnet-50 [resolution=224] | 128 | 5841.32 | — | — | — | — | — | — | +30.7% | — |
| microsoft/resnet-50 [resolution=256] | 1 | 314.22 | — | — | — | — | — | — | +75.9% | — |
| microsoft/resnet-50 [resolution=256] | 8 | 2434.42 | — | — | — | — | — | — | +54.0% | — |
| microsoft/resnet-50 [resolution=256] | 16 | 5207.22 | — | — | — | — | — | — | +9.2% | — |
| microsoft/resnet-50 [resolution=256] | 32 | 5587.29 | — | — | — | — | — | — | +18.2% | — |
| microsoft/resnet-50 [resolution=256] | 64 | 5019.15 | — | — | — | — | — | — | +24.3% | — |
| microsoft/resnet-50 [resolution=256] | 128 | 4522.57 | — | — | — | — | — | — | +26.5% | — |
| microsoft/resnet-50 [resolution=512] | 1 | 315.82 | — | — | — | — | — | — | +65.6% | — |
| microsoft/resnet-50 [resolution=512] | 8 | 1415.32 | — | — | — | — | — | — | +15.6% | — |
| microsoft/resnet-50 [resolution=512] | 16 | 1279.29 | — | — | — | — | — | — | +21.4% | — |
| microsoft/resnet-50 [resolution=512] | 32 | 1150.20 | — | — | — | — | — | — | +25.8% | — |
| microsoft/resnet-50 [resolution=512] | 64 | 1052.67 | — | — | — | — | — | — | +30.4% | — |
| microsoft/resnet-50 [resolution=512] | 128 | 1019.53 | — | — | — | — | — | — | +32.0% | — |
| openai-community/gpt2 [max_new_tokens=128, seq_len=128] | 1 | 2.26 | — | — | — | — | — | — | +20.8% | — |
| openai-community/gpt2 [max_new_tokens=128, seq_len=128] | 8 | 17.81 | — | — | — | — | — | — | +21.9% | — |
| openai-community/gpt2 [max_new_tokens=128, seq_len=128] | 16 | 35.49 | — | — | — | — | — | — | +22.2% | — |
| openai-community/gpt2 [max_new_tokens=128, seq_len=128] | 32 | 69.89 | — | — | — | — | — | — | +23.7% | — |
| openai-community/gpt2 [max_new_tokens=128, seq_len=128] | 64 | 135.75 | — | — | — | — | — | — | +18.7% | — |
| openai-community/gpt2 [max_new_tokens=128, seq_len=128] | 128 | 229.68 | — | — | — | — | — | — | +15.1% | — |
| openai-community/gpt2 [max_new_tokens=128, seq_len=256] | 1 | 2.23 | — | — | — | — | — | — | +22.7% | — |
| openai-community/gpt2 [max_new_tokens=128, seq_len=256] | 8 | 17.20 | — | — | — | — | — | — | +26.0% | — |
| openai-community/gpt2 [max_new_tokens=128, seq_len=256] | 16 | 34.50 | — | — | — | — | — | — | +25.3% | — |
| openai-community/gpt2 [max_new_tokens=128, seq_len=256] | 32 | 68.29 | 68.75 | — | 68.76 | 1.007 | 1.000 | — | +23.9% | 1.007 |
| openai-community/gpt2 [max_new_tokens=128, seq_len=256] | 64 | 127.52 | — | — | — | — | — | — | +9.0% | — |
| openai-community/gpt2 [max_new_tokens=128, seq_len=256] | 128 | 157.59 | — | — | — | — | — | — | +14.0% | — |
| openai-community/gpt2 [max_new_tokens=128, seq_len=512] | 1 | 2.26 | — | — | — | — | — | — | — | — |
| openai-community/gpt2 [max_new_tokens=128, seq_len=512] | 8 | 17.25 | — | — | — | — | — | — | — | — |
| openai-community/gpt2 [max_new_tokens=128, seq_len=512] | 16 | 33.74 | — | — | — | — | — | — | — | — |
| openai-community/gpt2 [max_new_tokens=128, seq_len=512] | 32 | 67.30 | — | — | — | — | — | — | — | — |
| openai-community/gpt2 [max_new_tokens=128, seq_len=512] | 64 | 83.85 | — | — | — | — | — | — | — | — |
| openai-community/gpt2 [max_new_tokens=128, seq_len=512] | 128 | 93.97 | — | — | — | — | — | — | — | — |
| openai-community/gpt2 [max_new_tokens=256, seq_len=128] | 1 | 1.13 | — | — | — | — | — | — | +21.2% | — |
| openai-community/gpt2 [max_new_tokens=256, seq_len=128] | 8 | 8.73 | — | — | — | — | — | — | +24.3% | — |
| openai-community/gpt2 [max_new_tokens=256, seq_len=128] | 16 | 17.55 | — | — | — | — | — | — | +23.6% | — |
| openai-community/gpt2 [max_new_tokens=256, seq_len=128] | 32 | 34.87 | — | — | — | — | — | — | +24.2% | — |
| openai-community/gpt2 [max_new_tokens=256, seq_len=128] | 64 | 68.18 | — | — | — | — | — | — | +13.2% | — |
| openai-community/gpt2 [max_new_tokens=256, seq_len=128] | 128 | 97.97 | — | — | — | — | — | — | +15.1% | — |
| openai-community/gpt2 [max_new_tokens=256, seq_len=256] | 1 | 1.13 | — | — | — | — | — | — | +21.2% | — |
| openai-community/gpt2 [max_new_tokens=256, seq_len=256] | 8 | 8.74 | — | — | — | — | — | — | +24.0% | — |
| openai-community/gpt2 [max_new_tokens=256, seq_len=256] | 16 | 17.50 | — | — | — | — | — | — | +23.7% | — |
| openai-community/gpt2 [max_new_tokens=256, seq_len=256] | 32 | 35.02 | — | — | — | — | — | — | +22.2% | — |
| openai-community/gpt2 [max_new_tokens=256, seq_len=256] | 64 | 59.59 | — | — | — | — | — | — | +14.9% | — |
| openai-community/gpt2 [max_new_tokens=256, seq_len=256] | 128 | 70.52 | — | — | — | — | — | — | +17.0% | — |
| openai-community/gpt2 [max_new_tokens=256, seq_len=512] | 1 | 1.11 | — | — | — | — | — | — | — | — |
| openai-community/gpt2 [max_new_tokens=256, seq_len=512] | 8 | 8.55 | — | — | — | — | — | — | — | — |
| openai-community/gpt2 [max_new_tokens=256, seq_len=512] | 16 | 17.00 | — | — | — | — | — | — | — | — |
| openai-community/gpt2 [max_new_tokens=256, seq_len=512] | 32 | 33.96 | — | — | — | — | — | — | — | — |
| openai-community/gpt2 [max_new_tokens=256, seq_len=512] | 64 | 40.92 | — | — | — | — | — | — | — | — |
| openai-community/gpt2 [max_new_tokens=256, seq_len=512] | 128 | 45.38 | — | — | — | — | — | — | — | — |
| openai-community/gpt2 [max_new_tokens=512, seq_len=128] | 1 | 0.56 | — | — | — | — | — | — | — | — |
| openai-community/gpt2 [max_new_tokens=512, seq_len=128] | 8 | 4.34 | — | — | — | — | — | — | — | — |
| openai-community/gpt2 [max_new_tokens=512, seq_len=128] | 16 | 8.66 | — | — | — | — | — | — | — | — |
| openai-community/gpt2 [max_new_tokens=512, seq_len=128] | 32 | 17.52 | — | — | — | — | — | — | — | — |
| openai-community/gpt2 [max_new_tokens=512, seq_len=128] | 64 | 29.20 | — | — | — | — | — | — | — | — |
| openai-community/gpt2 [max_new_tokens=512, seq_len=128] | 128 | 36.45 | — | — | — | — | — | — | — | — |
| openai-community/gpt2 [max_new_tokens=512, seq_len=256] | 1 | 0.56 | — | — | — | — | — | — | — | — |
| openai-community/gpt2 [max_new_tokens=512, seq_len=256] | 8 | 4.37 | — | — | — | — | — | — | — | — |
| openai-community/gpt2 [max_new_tokens=512, seq_len=256] | 16 | 8.75 | — | — | — | — | — | — | — | — |
| openai-community/gpt2 [max_new_tokens=512, seq_len=256] | 32 | 17.71 | — | — | — | — | — | — | — | — |
| openai-community/gpt2 [max_new_tokens=512, seq_len=256] | 64 | 25.09 | — | — | — | — | — | — | — | — |
| openai-community/gpt2 [max_new_tokens=512, seq_len=256] | 128 | 28.55 | — | — | — | — | — | — | — | — |
| openai-community/gpt2 [max_new_tokens=512, seq_len=512] | 1 | 0.56 | — | — | — | — | — | — | — | — |
| openai-community/gpt2 [max_new_tokens=512, seq_len=512] | 8 | 4.33 | — | — | — | — | — | — | — | — |
| openai-community/gpt2 [max_new_tokens=512, seq_len=512] | 16 | 8.70 | — | — | — | — | — | — | — | — |
| openai-community/gpt2 [max_new_tokens=512, seq_len=512] | 32 | 16.00 | — | — | — | — | — | — | — | — |
| openai-community/gpt2 [max_new_tokens=512, seq_len=512] | 64 | 18.08 | — | — | — | — | — | — | — | — |
| openai-community/gpt2 [max_new_tokens=512, seq_len=512] | 128 | 19.95 | — | — | — | — | — | — | — | — |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=128] | 1 | 1.29 | — | — | — | — | — | — | +23.4% | — |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=128] | 8 | 9.98 | — | — | — | — | — | — | +24.3% | — |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=128] | 16 | 19.73 | — | — | — | — | — | — | +24.9% | — |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=128] | 32 | 39.05 | — | — | — | — | — | — | +21.1% | — |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=128] | 64 | 75.73 | — | — | — | — | — | — | +6.5% | — |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=128] | 128 | 98.82 | — | — | — | — | — | — | +26.0% | — |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=256] | 1 | 1.26 | — | — | — | — | — | — | +26.1% | — |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=256] | 8 | 9.74 | — | — | — | — | — | — | +24.6% | — |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=256] | 16 | 19.52 | — | — | — | — | — | — | +22.3% | — |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=256] | 32 | 38.93 | 39.02 | — | 39.03 | 1.002 | 1.000 | — | +15.4% | 1.003 |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=256] | 64 | 57.26 | — | — | — | — | — | — | +7.6% | — |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=256] | 128 | 63.61 | — | — | — | — | — | — | +20.2% | — |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=512] | 1 | 1.28 | — | — | — | — | — | — | — | — |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=512] | 8 | 9.50 | — | — | — | — | — | — | — | — |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=512] | 16 | 19.19 | — | — | — | — | — | — | — | — |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=512] | 32 | 32.87 | — | — | — | — | — | — | — | — |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=512] | 64 | 34.81 | — | — | — | — | — | — | — | — |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=512] | 128 | 37.77 | — | — | — | — | — | — | — | — |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=128] | 1 | 0.64 | — | — | — | — | — | — | +24.2% | — |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=128] | 8 | 4.92 | — | — | — | — | — | — | +24.8% | — |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=128] | 16 | 9.88 | — | — | — | — | — | — | +23.2% | — |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=128] | 32 | 19.82 | — | — | — | — | — | — | +18.5% | — |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=128] | 64 | 33.75 | — | — | — | — | — | — | +7.8% | — |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=128] | 128 | 40.62 | — | — | — | — | — | — | +23.8% | — |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=256] | 1 | 0.63 | — | — | — | — | — | — | +26.5% | — |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=256] | 8 | 4.86 | — | — | — | — | — | — | +23.7% | — |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=256] | 16 | 9.82 | — | — | — | — | — | — | +20.5% | — |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=256] | 32 | 19.79 | — | — | — | — | — | — | +14.6% | — |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=256] | 64 | 25.89 | — | — | — | — | — | — | +12.5% | — |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=256] | 128 | 28.54 | — | — | — | — | — | — | +20.0% | — |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=512] | 1 | 0.64 | — | — | — | — | — | — | — | — |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=512] | 8 | 4.81 | — | — | — | — | — | — | — | — |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=512] | 16 | 9.80 | — | — | — | — | — | — | — | — |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=512] | 32 | 15.86 | — | — | — | — | — | — | — | — |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=512] | 64 | 16.68 | — | — | — | — | — | — | — | — |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=512] | 128 | 18.12 | — | — | — | — | — | — | — | — |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=128] | 1 | 0.32 | — | — | — | — | — | — | — | — |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=128] | 8 | 2.45 | — | — | — | — | — | — | — | — |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=128] | 16 | 4.95 | — | — | — | — | — | — | — | — |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=128] | 32 | 9.63 | — | — | — | — | — | — | — | — |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=128] | 64 | 13.02 | — | — | — | — | — | — | — | — |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=128] | 128 | 14.71 | — | — | — | — | — | — | — | — |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=256] | 1 | 0.31 | — | — | — | — | — | — | — | — |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=256] | 8 | 2.41 | — | — | — | — | — | — | — | — |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=256] | 16 | 4.92 | — | — | — | — | — | — | — | — |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=256] | 32 | 8.93 | — | — | — | — | — | — | — | — |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=256] | 64 | 10.39 | — | — | — | — | — | — | — | — |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=256] | 128 | 11.39 | — | — | — | — | — | — | — | — |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=512] | 1 | 0.32 | — | — | — | — | — | — | — | — |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=512] | 8 | 2.40 | — | — | — | — | — | — | — | — |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=512] | 16 | 4.94 | — | — | — | — | — | — | — | — |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=512] | 32 | 6.89 | — | — | — | — | — | — | — | — |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=512] | 64 | 7.30 | — | — | — | — | — | — | — | — |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=512] | 128 | 7.89 | — | — | — | — | — | — | — | — |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=128] | 1 | 0.68 | — | — | — | — | — | — | -3.3% | — |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=128] | 8 | 5.39 | — | — | — | — | — | — | -4.6% | — |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=128] | 16 | 10.59 | — | — | — | — | — | — | -2.7% | — |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=128] | 32 | 20.38 | — | — | — | — | — | — | -3.2% | — |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=128] | 64 | 27.92 | — | — | — | — | — | — | +16.1% | — |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=128] | 128 | 32.20 | — | — | — | — | — | — | +31.9% | — |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=256] | 1 | 0.65 | — | — | — | — | — | — | +1.4% | — |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=256] | 8 | 5.19 | — | — | — | — | — | — | -0.2% | — |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=256] | 16 | 10.26 | — | — | — | — | — | — | -1.0% | — |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=256] | 32 | 15.93 | 15.94 | — | 15.94 | 1.000 | 1.000 | — | +8.4% | 1.001 |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=256] | 64 | 18.80 | — | — | — | — | — | — | +17.9% | — |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=256] | 128 | 20.81 | — | — | — | — | — | — | +22.1% | — |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=512] | 1 | 0.66 | — | — | — | — | — | — | — | — |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=512] | 8 | 5.12 | — | — | — | — | — | — | — | — |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=512] | 16 | 8.60 | — | — | — | — | — | — | — | — |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=512] | 32 | 10.26 | — | — | — | — | — | — | — | — |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=512] | 64 | 11.38 | — | — | — | — | — | — | — | — |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=512] | 128 | 12.26 | — | — | — | — | — | — | — | — |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=128] | 1 | 0.33 | — | — | — | — | — | — | -1.7% | — |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=128] | 8 | 2.69 | — | — | — | — | — | — | -4.1% | — |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=128] | 16 | 5.36 | — | — | — | — | — | — | -3.5% | — |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=128] | 32 | 9.28 | — | — | — | — | — | — | +2.3% | — |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=128] | 64 | 11.78 | — | — | — | — | — | — | +17.3% | — |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=128] | 128 | 13.35 | — | — | — | — | — | — | +26.7% | — |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=256] | 1 | 0.33 | — | — | — | — | — | — | -0.5% | — |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=256] | 8 | 2.65 | — | — | — | — | — | — | -2.1% | — |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=256] | 16 | 5.26 | — | — | — | — | — | — | -2.1% | — |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=256] | 32 | 7.36 | — | — | — | — | — | — | +16.0% | — |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=256] | 64 | 8.50 | — | — | — | — | — | — | +19.5% | — |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=256] | 128 | 9.39 | — | — | — | — | — | — | +20.5% | — |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=512] | 1 | 0.33 | — | — | — | — | — | — | — | — |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=512] | 8 | 2.59 | — | — | — | — | — | — | — | — |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=512] | 16 | 4.18 | — | — | — | — | — | — | — | — |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=512] | 32 | 4.92 | — | — | — | — | — | — | — | — |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=512] | 64 | 5.49 | — | — | — | — | — | — | — | — |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=512] | 128 | 5.91 | — | — | — | — | — | — | — | — |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=128] | 1 | 0.17 | — | — | — | — | — | — | — | — |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=128] | 8 | 1.34 | — | — | — | — | — | — | — | — |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=128] | 16 | 2.56 | — | — | — | — | — | — | — | — |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=128] | 32 | 3.70 | — | — | — | — | — | — | — | — |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=128] | 64 | 4.37 | — | — | — | — | — | — | — | — |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=128] | 128 | 4.84 | — | — | — | — | — | — | — | — |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=256] | 1 | 0.16 | — | — | — | — | — | — | — | — |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=256] | 8 | 1.32 | — | — | — | — | — | — | — | — |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=256] | 16 | 2.37 | — | — | — | — | — | — | — | — |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=256] | 32 | 3.02 | — | — | — | — | — | — | — | — |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=256] | 64 | 3.43 | — | — | — | — | — | — | — | — |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=256] | 128 | 3.74 | — | — | — | — | — | — | — | — |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=512] | 1 | 0.16 | — | — | — | — | — | — | — | — |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=512] | 8 | 1.30 | — | — | — | — | — | — | — | — |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=512] | 16 | 1.88 | — | — | — | — | — | — | — | — |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=512] | 32 | 2.17 | — | — | — | — | — | — | — | — |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=512] | 64 | 2.41 | — | — | — | — | — | — | — | — |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=512] | 128 | 2.58 | — | — | — | — | — | — | — | — |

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
  - google-t5/t5-3b batch=128: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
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
  - google-t5/t5-3b batch=128: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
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
  - google-t5/t5-3b batch=128: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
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
  - google-t5/t5-3b batch=128: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - google-t5/t5-3b batch=1: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - google-t5/t5-3b batch=8: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - google-t5/t5-3b batch=16: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - google-t5/t5-3b batch=32: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - google-t5/t5-3b batch=64: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - google-t5/t5-3b batch=128: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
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
  - openai-community/gpt2-xl batch=128: Generate prediction succeeded, but this architecture has not been validated against measured runtime.
  - openai-community/gpt2-xl batch=128: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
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
  - openai-community/gpt2-xl batch=128: Generate graph extraction failed; only Prefill latency is predicted (Decode and max_new_tokens are not reflected).
  - openai-community/gpt2-xl batch=128: decoder_llm predicts prompt processing plus an LM head over only the final hidden-state position; autoregressive decode repetition is not included
  - openai-community/gpt2-xl batch=128: Eager P90 for this target has no E2E calibration data yet (identity factor); use predicted_median_ms.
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
  - openai-community/gpt2-xl batch=128: Generate prediction succeeded, but this architecture has not been validated against measured runtime.
  - openai-community/gpt2-xl batch=128: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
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
  - openai-community/gpt2-xl batch=128: Generate graph extraction failed; only Prefill latency is predicted (Decode and max_new_tokens are not reflected).
  - openai-community/gpt2-xl batch=128: decoder_llm predicts prompt processing plus an LM head over only the final hidden-state position; autoregressive decode repetition is not included
  - openai-community/gpt2-xl batch=128: Eager P90 for this target has no E2E calibration data yet (identity factor); use predicted_median_ms.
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
  - openai-community/gpt2-xl batch=128: Generate graph extraction failed; only Prefill latency is predicted (Decode and max_new_tokens are not reflected).
  - openai-community/gpt2-xl batch=128: decoder_llm predicts prompt processing plus an LM head over only the final hidden-state position; autoregressive decode repetition is not included
  - openai-community/gpt2-xl batch=128: Eager P90 for this target has no E2E calibration data yet (identity factor); use predicted_median_ms.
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
  - openai-community/gpt2-xl batch=128: Generate graph extraction failed; only Prefill latency is predicted (Decode and max_new_tokens are not reflected).
  - openai-community/gpt2-xl batch=128: decoder_llm predicts prompt processing plus an LM head over only the final hidden-state position; autoregressive decode repetition is not included
  - openai-community/gpt2-xl batch=128: Eager P90 for this target has no E2E calibration data yet (identity factor); use predicted_median_ms.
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
  - openai-community/gpt2-xl batch=128: Generate graph extraction failed; only Prefill latency is predicted (Decode and max_new_tokens are not reflected).
  - openai-community/gpt2-xl batch=128: decoder_llm predicts prompt processing plus an LM head over only the final hidden-state position; autoregressive decode repetition is not included
  - openai-community/gpt2-xl batch=128: Eager P90 for this target has no E2E calibration data yet (identity factor); use predicted_median_ms.
- 실측 warnings 원문:
  - Qwen/Qwen2-1.5B batch=1: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - Qwen/Qwen2-1.5B batch=1: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - Qwen/Qwen2-1.5B batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - Qwen/Qwen2-1.5B batch=1: burn_in_shared_with_previous_run
  - Qwen/Qwen2-1.5B batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - Qwen/Qwen2-1.5B batch=8: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - Qwen/Qwen2-1.5B batch=8: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - Qwen/Qwen2-1.5B batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - Qwen/Qwen2-1.5B batch=8: burn_in_shared_with_previous_run
  - Qwen/Qwen2-1.5B batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - Qwen/Qwen2-1.5B batch=16: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - Qwen/Qwen2-1.5B batch=16: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - Qwen/Qwen2-1.5B batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - Qwen/Qwen2-1.5B batch=16: burn_in_shared_with_previous_run
  - Qwen/Qwen2-1.5B batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - Qwen/Qwen2-1.5B batch=32: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - Qwen/Qwen2-1.5B batch=32: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - Qwen/Qwen2-1.5B batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - Qwen/Qwen2-1.5B batch=32: burn_in_shared_with_previous_run
  - Qwen/Qwen2-1.5B batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - Qwen/Qwen2-1.5B batch=64: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - Qwen/Qwen2-1.5B batch=64: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - Qwen/Qwen2-1.5B batch=64: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - Qwen/Qwen2-1.5B batch=64: burn_in_shared_with_previous_run
  - Qwen/Qwen2-1.5B batch=64: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - Qwen/Qwen2-1.5B batch=128: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - Qwen/Qwen2-1.5B batch=128: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - Qwen/Qwen2-1.5B batch=128: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - Qwen/Qwen2-1.5B batch=128: burn_in_shared_with_previous_run
  - Qwen/Qwen2-1.5B batch=128: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - Qwen/Qwen2-1.5B batch=1: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - Qwen/Qwen2-1.5B batch=1: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - Qwen/Qwen2-1.5B batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - Qwen/Qwen2-1.5B batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - Qwen/Qwen2-1.5B batch=8: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - Qwen/Qwen2-1.5B batch=8: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - Qwen/Qwen2-1.5B batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - Qwen/Qwen2-1.5B batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - Qwen/Qwen2-1.5B batch=16: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - Qwen/Qwen2-1.5B batch=16: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - Qwen/Qwen2-1.5B batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - Qwen/Qwen2-1.5B batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - Qwen/Qwen2-1.5B batch=32: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - Qwen/Qwen2-1.5B batch=32: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - Qwen/Qwen2-1.5B batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - Qwen/Qwen2-1.5B batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - Qwen/Qwen2-1.5B batch=64: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - Qwen/Qwen2-1.5B batch=64: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - Qwen/Qwen2-1.5B batch=64: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - Qwen/Qwen2-1.5B batch=64: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - Qwen/Qwen2-1.5B batch=128: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - Qwen/Qwen2-1.5B batch=128: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - Qwen/Qwen2-1.5B batch=128: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - Qwen/Qwen2-1.5B batch=128: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - Qwen/Qwen2-1.5B batch=1: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - Qwen/Qwen2-1.5B batch=1: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - Qwen/Qwen2-1.5B batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - Qwen/Qwen2-1.5B batch=1: burn_in_shared_with_previous_run
  - Qwen/Qwen2-1.5B batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - Qwen/Qwen2-1.5B batch=8: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - Qwen/Qwen2-1.5B batch=8: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - Qwen/Qwen2-1.5B batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - Qwen/Qwen2-1.5B batch=8: burn_in_shared_with_previous_run
  - Qwen/Qwen2-1.5B batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - Qwen/Qwen2-1.5B batch=16: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - Qwen/Qwen2-1.5B batch=16: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - Qwen/Qwen2-1.5B batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - Qwen/Qwen2-1.5B batch=16: burn_in_shared_with_previous_run
  - Qwen/Qwen2-1.5B batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - Qwen/Qwen2-1.5B batch=32: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - Qwen/Qwen2-1.5B batch=32: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - Qwen/Qwen2-1.5B batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - Qwen/Qwen2-1.5B batch=32: burn_in_shared_with_previous_run
  - Qwen/Qwen2-1.5B batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - Qwen/Qwen2-1.5B batch=64: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - Qwen/Qwen2-1.5B batch=64: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - Qwen/Qwen2-1.5B batch=64: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - Qwen/Qwen2-1.5B batch=64: burn_in_shared_with_previous_run
  - Qwen/Qwen2-1.5B batch=64: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - Qwen/Qwen2-1.5B batch=128: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - Qwen/Qwen2-1.5B batch=128: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - Qwen/Qwen2-1.5B batch=128: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - Qwen/Qwen2-1.5B batch=128: burn_in_shared_with_previous_run
  - Qwen/Qwen2-1.5B batch=128: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - Qwen/Qwen2-1.5B batch=1: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - Qwen/Qwen2-1.5B batch=1: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - Qwen/Qwen2-1.5B batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - Qwen/Qwen2-1.5B batch=1: burn_in_shared_with_previous_run
  - Qwen/Qwen2-1.5B batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - Qwen/Qwen2-1.5B batch=8: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - Qwen/Qwen2-1.5B batch=8: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - Qwen/Qwen2-1.5B batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - Qwen/Qwen2-1.5B batch=8: burn_in_shared_with_previous_run
  - Qwen/Qwen2-1.5B batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - Qwen/Qwen2-1.5B batch=16: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - Qwen/Qwen2-1.5B batch=16: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - Qwen/Qwen2-1.5B batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - Qwen/Qwen2-1.5B batch=16: burn_in_shared_with_previous_run
  - Qwen/Qwen2-1.5B batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - Qwen/Qwen2-1.5B batch=32: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - Qwen/Qwen2-1.5B batch=32: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - Qwen/Qwen2-1.5B batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - Qwen/Qwen2-1.5B batch=32: burn_in_shared_with_previous_run
  - Qwen/Qwen2-1.5B batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - Qwen/Qwen2-1.5B batch=64: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - Qwen/Qwen2-1.5B batch=64: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - Qwen/Qwen2-1.5B batch=64: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - Qwen/Qwen2-1.5B batch=64: burn_in_shared_with_previous_run
  - Qwen/Qwen2-1.5B batch=64: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - Qwen/Qwen2-1.5B batch=128: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - Qwen/Qwen2-1.5B batch=128: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - Qwen/Qwen2-1.5B batch=128: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - Qwen/Qwen2-1.5B batch=128: burn_in_shared_with_previous_run
  - Qwen/Qwen2-1.5B batch=128: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - Qwen/Qwen2-1.5B batch=1: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - Qwen/Qwen2-1.5B batch=1: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - Qwen/Qwen2-1.5B batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - Qwen/Qwen2-1.5B batch=1: burn_in_shared_with_previous_run
  - Qwen/Qwen2-1.5B batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - Qwen/Qwen2-1.5B batch=8: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - Qwen/Qwen2-1.5B batch=8: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - Qwen/Qwen2-1.5B batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - Qwen/Qwen2-1.5B batch=8: burn_in_shared_with_previous_run
  - Qwen/Qwen2-1.5B batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - Qwen/Qwen2-1.5B batch=16: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - Qwen/Qwen2-1.5B batch=16: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - Qwen/Qwen2-1.5B batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - Qwen/Qwen2-1.5B batch=16: burn_in_shared_with_previous_run
  - Qwen/Qwen2-1.5B batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - Qwen/Qwen2-1.5B batch=32: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - Qwen/Qwen2-1.5B batch=32: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - Qwen/Qwen2-1.5B batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - Qwen/Qwen2-1.5B batch=32: burn_in_shared_with_previous_run
  - Qwen/Qwen2-1.5B batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - Qwen/Qwen2-1.5B batch=64: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - Qwen/Qwen2-1.5B batch=64: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - Qwen/Qwen2-1.5B batch=64: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - Qwen/Qwen2-1.5B batch=64: burn_in_shared_with_previous_run
  - Qwen/Qwen2-1.5B batch=64: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - Qwen/Qwen2-1.5B batch=128: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - Qwen/Qwen2-1.5B batch=128: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - Qwen/Qwen2-1.5B batch=128: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - Qwen/Qwen2-1.5B batch=128: burn_in_shared_with_previous_run
  - Qwen/Qwen2-1.5B batch=128: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - Qwen/Qwen2-1.5B batch=1: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - Qwen/Qwen2-1.5B batch=1: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - Qwen/Qwen2-1.5B batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - Qwen/Qwen2-1.5B batch=1: burn_in_shared_with_previous_run
  - Qwen/Qwen2-1.5B batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - Qwen/Qwen2-1.5B batch=8: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - Qwen/Qwen2-1.5B batch=8: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - Qwen/Qwen2-1.5B batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - Qwen/Qwen2-1.5B batch=8: burn_in_shared_with_previous_run
  - Qwen/Qwen2-1.5B batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - Qwen/Qwen2-1.5B batch=16: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - Qwen/Qwen2-1.5B batch=16: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - Qwen/Qwen2-1.5B batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - Qwen/Qwen2-1.5B batch=16: burn_in_shared_with_previous_run
  - Qwen/Qwen2-1.5B batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - Qwen/Qwen2-1.5B batch=32: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - Qwen/Qwen2-1.5B batch=32: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - Qwen/Qwen2-1.5B batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - Qwen/Qwen2-1.5B batch=32: burn_in_shared_with_previous_run
  - Qwen/Qwen2-1.5B batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - Qwen/Qwen2-1.5B batch=64: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - Qwen/Qwen2-1.5B batch=64: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - Qwen/Qwen2-1.5B batch=64: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - Qwen/Qwen2-1.5B batch=64: burn_in_shared_with_previous_run
  - Qwen/Qwen2-1.5B batch=64: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - Qwen/Qwen2-1.5B batch=128: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - Qwen/Qwen2-1.5B batch=128: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - Qwen/Qwen2-1.5B batch=128: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - Qwen/Qwen2-1.5B batch=128: burn_in_shared_with_previous_run
  - Qwen/Qwen2-1.5B batch=128: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - Qwen/Qwen2-1.5B batch=1: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - Qwen/Qwen2-1.5B batch=1: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - Qwen/Qwen2-1.5B batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - Qwen/Qwen2-1.5B batch=1: burn_in_shared_with_previous_run
  - Qwen/Qwen2-1.5B batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - Qwen/Qwen2-1.5B batch=8: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - Qwen/Qwen2-1.5B batch=8: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - Qwen/Qwen2-1.5B batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - Qwen/Qwen2-1.5B batch=8: burn_in_shared_with_previous_run
  - Qwen/Qwen2-1.5B batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - Qwen/Qwen2-1.5B batch=16: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - Qwen/Qwen2-1.5B batch=16: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - Qwen/Qwen2-1.5B batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - Qwen/Qwen2-1.5B batch=16: burn_in_shared_with_previous_run
  - Qwen/Qwen2-1.5B batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - Qwen/Qwen2-1.5B batch=32: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - Qwen/Qwen2-1.5B batch=32: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - Qwen/Qwen2-1.5B batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - Qwen/Qwen2-1.5B batch=32: burn_in_shared_with_previous_run
  - Qwen/Qwen2-1.5B batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - Qwen/Qwen2-1.5B batch=64: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - Qwen/Qwen2-1.5B batch=64: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - Qwen/Qwen2-1.5B batch=64: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - Qwen/Qwen2-1.5B batch=64: burn_in_shared_with_previous_run
  - Qwen/Qwen2-1.5B batch=64: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - Qwen/Qwen2-1.5B batch=128: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - Qwen/Qwen2-1.5B batch=128: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - Qwen/Qwen2-1.5B batch=128: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - Qwen/Qwen2-1.5B batch=128: burn_in_shared_with_previous_run
  - Qwen/Qwen2-1.5B batch=128: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - Qwen/Qwen2-1.5B batch=1: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - Qwen/Qwen2-1.5B batch=1: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - Qwen/Qwen2-1.5B batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - Qwen/Qwen2-1.5B batch=1: burn_in_shared_with_previous_run
  - Qwen/Qwen2-1.5B batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - Qwen/Qwen2-1.5B batch=8: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - Qwen/Qwen2-1.5B batch=8: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - Qwen/Qwen2-1.5B batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - Qwen/Qwen2-1.5B batch=8: burn_in_shared_with_previous_run
  - Qwen/Qwen2-1.5B batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - Qwen/Qwen2-1.5B batch=16: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - Qwen/Qwen2-1.5B batch=16: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - Qwen/Qwen2-1.5B batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - Qwen/Qwen2-1.5B batch=16: burn_in_shared_with_previous_run
  - Qwen/Qwen2-1.5B batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - Qwen/Qwen2-1.5B batch=32: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - Qwen/Qwen2-1.5B batch=32: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - Qwen/Qwen2-1.5B batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - Qwen/Qwen2-1.5B batch=32: burn_in_shared_with_previous_run
  - Qwen/Qwen2-1.5B batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - Qwen/Qwen2-1.5B batch=64: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - Qwen/Qwen2-1.5B batch=64: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - Qwen/Qwen2-1.5B batch=64: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - Qwen/Qwen2-1.5B batch=64: burn_in_shared_with_previous_run
  - Qwen/Qwen2-1.5B batch=64: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - Qwen/Qwen2-1.5B batch=128: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - Qwen/Qwen2-1.5B batch=128: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - Qwen/Qwen2-1.5B batch=128: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - Qwen/Qwen2-1.5B batch=128: burn_in_shared_with_previous_run
  - Qwen/Qwen2-1.5B batch=128: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - Qwen/Qwen2-1.5B batch=1: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - Qwen/Qwen2-1.5B batch=1: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - Qwen/Qwen2-1.5B batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - Qwen/Qwen2-1.5B batch=1: burn_in_shared_with_previous_run
  - Qwen/Qwen2-1.5B batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - Qwen/Qwen2-1.5B batch=8: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - Qwen/Qwen2-1.5B batch=8: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - Qwen/Qwen2-1.5B batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - Qwen/Qwen2-1.5B batch=8: burn_in_shared_with_previous_run
  - Qwen/Qwen2-1.5B batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - Qwen/Qwen2-1.5B batch=16: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - Qwen/Qwen2-1.5B batch=16: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - Qwen/Qwen2-1.5B batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - Qwen/Qwen2-1.5B batch=16: burn_in_shared_with_previous_run
  - Qwen/Qwen2-1.5B batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - Qwen/Qwen2-1.5B batch=32: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - Qwen/Qwen2-1.5B batch=32: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - Qwen/Qwen2-1.5B batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - Qwen/Qwen2-1.5B batch=32: burn_in_shared_with_previous_run
  - Qwen/Qwen2-1.5B batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - Qwen/Qwen2-1.5B batch=64: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - Qwen/Qwen2-1.5B batch=64: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - Qwen/Qwen2-1.5B batch=64: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - Qwen/Qwen2-1.5B batch=64: burn_in_shared_with_previous_run
  - Qwen/Qwen2-1.5B batch=64: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - Qwen/Qwen2-1.5B batch=128: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - Qwen/Qwen2-1.5B batch=128: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - Qwen/Qwen2-1.5B batch=128: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - Qwen/Qwen2-1.5B batch=128: burn_in_shared_with_previous_run
  - Qwen/Qwen2-1.5B batch=128: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=1: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=1: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=1: burn_in_shared_with_previous_run
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=8: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=8: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=8: burn_in_shared_with_previous_run
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=16: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=16: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=16: burn_in_shared_with_previous_run
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=32: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=32: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=32: burn_in_shared_with_previous_run
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=64: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=64: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=64: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=64: burn_in_shared_with_previous_run
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=64: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=128: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=128: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=128: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=128: burn_in_shared_with_previous_run
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=128: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=1: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=1: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=8: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=8: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=16: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=16: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=32: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=32: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=64: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=64: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=64: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=64: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=128: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=128: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=128: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=128: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=1: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=1: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=1: burn_in_shared_with_previous_run
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=8: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=8: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=8: burn_in_shared_with_previous_run
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=16: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=16: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=16: burn_in_shared_with_previous_run
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=32: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=32: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=32: burn_in_shared_with_previous_run
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=64: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=64: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=64: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=64: burn_in_shared_with_previous_run
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=64: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=128: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=128: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=128: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=128: burn_in_shared_with_previous_run
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=128: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=1: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=1: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=1: burn_in_shared_with_previous_run
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=8: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=8: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=8: burn_in_shared_with_previous_run
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=16: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=16: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=16: burn_in_shared_with_previous_run
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=32: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=32: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=32: burn_in_shared_with_previous_run
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=64: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=64: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=64: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=64: burn_in_shared_with_previous_run
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=64: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=128: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=128: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=128: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=128: burn_in_shared_with_previous_run
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=128: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=1: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=1: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=1: burn_in_shared_with_previous_run
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=8: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=8: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=8: burn_in_shared_with_previous_run
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=16: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=16: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=16: burn_in_shared_with_previous_run
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=32: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=32: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=32: burn_in_shared_with_previous_run
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=64: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=64: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=64: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=64: burn_in_shared_with_previous_run
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=64: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=128: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=128: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=128: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=128: burn_in_shared_with_previous_run
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=128: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=1: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=1: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=1: burn_in_shared_with_previous_run
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=8: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=8: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=8: burn_in_shared_with_previous_run
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=16: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=16: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=16: burn_in_shared_with_previous_run
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=32: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=32: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=32: burn_in_shared_with_previous_run
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=64: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=64: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=64: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=64: burn_in_shared_with_previous_run
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=64: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=128: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=128: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=128: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=128: burn_in_shared_with_previous_run
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=128: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=1: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=1: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=1: burn_in_shared_with_previous_run
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=8: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=8: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=8: burn_in_shared_with_previous_run
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=16: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=16: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=16: burn_in_shared_with_previous_run
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=32: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=32: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=32: burn_in_shared_with_previous_run
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=64: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=64: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=64: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=64: burn_in_shared_with_previous_run
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=64: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=128: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=128: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=128: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=128: burn_in_shared_with_previous_run
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=128: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=1: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=1: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=1: burn_in_shared_with_previous_run
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=8: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=8: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=8: burn_in_shared_with_previous_run
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=16: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=16: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=16: burn_in_shared_with_previous_run
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=32: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=32: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=32: burn_in_shared_with_previous_run
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=64: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=64: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=64: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=64: burn_in_shared_with_previous_run
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=64: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=128: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=128: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=128: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=128: burn_in_shared_with_previous_run
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=128: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=1: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=1: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=1: burn_in_shared_with_previous_run
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=8: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=8: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=8: burn_in_shared_with_previous_run
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=16: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=16: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=16: burn_in_shared_with_previous_run
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=32: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=32: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=32: burn_in_shared_with_previous_run
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=64: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=64: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=64: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=64: burn_in_shared_with_previous_run
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=64: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=128: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=128: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=128: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=128: burn_in_shared_with_previous_run
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=128: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - facebook/opt-125m batch=1: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - facebook/opt-125m batch=1: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - facebook/opt-125m batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - facebook/opt-125m batch=1: burn_in_shared_with_previous_run
  - facebook/opt-125m batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - facebook/opt-125m batch=8: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - facebook/opt-125m batch=8: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - facebook/opt-125m batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - facebook/opt-125m batch=8: burn_in_shared_with_previous_run
  - facebook/opt-125m batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - facebook/opt-125m batch=16: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - facebook/opt-125m batch=16: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - facebook/opt-125m batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - facebook/opt-125m batch=16: burn_in_shared_with_previous_run
  - facebook/opt-125m batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - facebook/opt-125m batch=32: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - facebook/opt-125m batch=32: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - facebook/opt-125m batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - facebook/opt-125m batch=32: burn_in_shared_with_previous_run
  - facebook/opt-125m batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - facebook/opt-125m batch=64: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - facebook/opt-125m batch=64: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - facebook/opt-125m batch=64: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - facebook/opt-125m batch=64: burn_in_shared_with_previous_run
  - facebook/opt-125m batch=64: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - facebook/opt-125m batch=128: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - facebook/opt-125m batch=128: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - facebook/opt-125m batch=128: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - facebook/opt-125m batch=128: burn_in_shared_with_previous_run
  - facebook/opt-125m batch=128: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - facebook/opt-125m batch=1: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - facebook/opt-125m batch=1: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - facebook/opt-125m batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - facebook/opt-125m batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - facebook/opt-125m batch=8: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - facebook/opt-125m batch=8: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - facebook/opt-125m batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - facebook/opt-125m batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - facebook/opt-125m batch=16: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - facebook/opt-125m batch=16: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - facebook/opt-125m batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - facebook/opt-125m batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - facebook/opt-125m batch=32: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - facebook/opt-125m batch=32: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - facebook/opt-125m batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - facebook/opt-125m batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - facebook/opt-125m batch=64: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - facebook/opt-125m batch=64: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - facebook/opt-125m batch=64: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - facebook/opt-125m batch=64: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - facebook/opt-125m batch=128: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - facebook/opt-125m batch=128: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - facebook/opt-125m batch=128: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - facebook/opt-125m batch=128: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - facebook/opt-125m batch=1: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - facebook/opt-125m batch=1: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - facebook/opt-125m batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - facebook/opt-125m batch=1: burn_in_shared_with_previous_run
  - facebook/opt-125m batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - facebook/opt-125m batch=8: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - facebook/opt-125m batch=8: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - facebook/opt-125m batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - facebook/opt-125m batch=8: burn_in_shared_with_previous_run
  - facebook/opt-125m batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - facebook/opt-125m batch=16: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - facebook/opt-125m batch=16: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - facebook/opt-125m batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - facebook/opt-125m batch=16: burn_in_shared_with_previous_run
  - facebook/opt-125m batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - facebook/opt-125m batch=32: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - facebook/opt-125m batch=32: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - facebook/opt-125m batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - facebook/opt-125m batch=32: burn_in_shared_with_previous_run
  - facebook/opt-125m batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - facebook/opt-125m batch=64: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - facebook/opt-125m batch=64: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - facebook/opt-125m batch=64: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - facebook/opt-125m batch=64: burn_in_shared_with_previous_run
  - facebook/opt-125m batch=64: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - facebook/opt-125m batch=128: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - facebook/opt-125m batch=128: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - facebook/opt-125m batch=128: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - facebook/opt-125m batch=128: burn_in_shared_with_previous_run
  - facebook/opt-125m batch=128: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - facebook/opt-125m batch=1: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - facebook/opt-125m batch=1: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - facebook/opt-125m batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - facebook/opt-125m batch=1: burn_in_shared_with_previous_run
  - facebook/opt-125m batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - facebook/opt-125m batch=8: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - facebook/opt-125m batch=8: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - facebook/opt-125m batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - facebook/opt-125m batch=8: burn_in_shared_with_previous_run
  - facebook/opt-125m batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - facebook/opt-125m batch=16: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - facebook/opt-125m batch=16: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - facebook/opt-125m batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - facebook/opt-125m batch=16: burn_in_shared_with_previous_run
  - facebook/opt-125m batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - facebook/opt-125m batch=32: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - facebook/opt-125m batch=32: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - facebook/opt-125m batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - facebook/opt-125m batch=32: burn_in_shared_with_previous_run
  - facebook/opt-125m batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - facebook/opt-125m batch=64: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - facebook/opt-125m batch=64: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - facebook/opt-125m batch=64: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - facebook/opt-125m batch=64: burn_in_shared_with_previous_run
  - facebook/opt-125m batch=64: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - facebook/opt-125m batch=128: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - facebook/opt-125m batch=128: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - facebook/opt-125m batch=128: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - facebook/opt-125m batch=128: burn_in_shared_with_previous_run
  - facebook/opt-125m batch=128: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - facebook/opt-125m batch=1: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - facebook/opt-125m batch=1: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - facebook/opt-125m batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - facebook/opt-125m batch=1: burn_in_shared_with_previous_run
  - facebook/opt-125m batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - facebook/opt-125m batch=8: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - facebook/opt-125m batch=8: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - facebook/opt-125m batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - facebook/opt-125m batch=8: burn_in_shared_with_previous_run
  - facebook/opt-125m batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - facebook/opt-125m batch=16: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - facebook/opt-125m batch=16: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - facebook/opt-125m batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - facebook/opt-125m batch=16: burn_in_shared_with_previous_run
  - facebook/opt-125m batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - facebook/opt-125m batch=32: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - facebook/opt-125m batch=32: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - facebook/opt-125m batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - facebook/opt-125m batch=32: burn_in_shared_with_previous_run
  - facebook/opt-125m batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - facebook/opt-125m batch=64: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - facebook/opt-125m batch=64: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - facebook/opt-125m batch=64: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - facebook/opt-125m batch=64: burn_in_shared_with_previous_run
  - facebook/opt-125m batch=64: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - facebook/opt-125m batch=128: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - facebook/opt-125m batch=128: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - facebook/opt-125m batch=128: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - facebook/opt-125m batch=128: burn_in_shared_with_previous_run
  - facebook/opt-125m batch=128: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - facebook/opt-125m batch=1: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - facebook/opt-125m batch=1: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - facebook/opt-125m batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - facebook/opt-125m batch=1: burn_in_shared_with_previous_run
  - facebook/opt-125m batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - facebook/opt-125m batch=8: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - facebook/opt-125m batch=8: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - facebook/opt-125m batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - facebook/opt-125m batch=8: burn_in_shared_with_previous_run
  - facebook/opt-125m batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - facebook/opt-125m batch=16: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - facebook/opt-125m batch=16: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - facebook/opt-125m batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - facebook/opt-125m batch=16: burn_in_shared_with_previous_run
  - facebook/opt-125m batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - facebook/opt-125m batch=32: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - facebook/opt-125m batch=32: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - facebook/opt-125m batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - facebook/opt-125m batch=32: burn_in_shared_with_previous_run
  - facebook/opt-125m batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - facebook/opt-125m batch=64: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - facebook/opt-125m batch=64: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - facebook/opt-125m batch=64: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - facebook/opt-125m batch=64: burn_in_shared_with_previous_run
  - facebook/opt-125m batch=64: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - facebook/opt-125m batch=128: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - facebook/opt-125m batch=128: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - facebook/opt-125m batch=128: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - facebook/opt-125m batch=128: burn_in_shared_with_previous_run
  - facebook/opt-125m batch=128: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - facebook/opt-125m batch=1: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - facebook/opt-125m batch=1: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - facebook/opt-125m batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - facebook/opt-125m batch=1: burn_in_shared_with_previous_run
  - facebook/opt-125m batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - facebook/opt-125m batch=8: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - facebook/opt-125m batch=8: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - facebook/opt-125m batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - facebook/opt-125m batch=8: burn_in_shared_with_previous_run
  - facebook/opt-125m batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - facebook/opt-125m batch=16: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - facebook/opt-125m batch=16: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - facebook/opt-125m batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - facebook/opt-125m batch=16: burn_in_shared_with_previous_run
  - facebook/opt-125m batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - facebook/opt-125m batch=32: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - facebook/opt-125m batch=32: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - facebook/opt-125m batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - facebook/opt-125m batch=32: burn_in_shared_with_previous_run
  - facebook/opt-125m batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - facebook/opt-125m batch=64: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - facebook/opt-125m batch=64: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - facebook/opt-125m batch=64: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - facebook/opt-125m batch=64: burn_in_shared_with_previous_run
  - facebook/opt-125m batch=64: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - facebook/opt-125m batch=128: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - facebook/opt-125m batch=128: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - facebook/opt-125m batch=128: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - facebook/opt-125m batch=128: burn_in_shared_with_previous_run
  - facebook/opt-125m batch=128: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - facebook/opt-125m batch=1: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - facebook/opt-125m batch=1: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - facebook/opt-125m batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - facebook/opt-125m batch=1: burn_in_shared_with_previous_run
  - facebook/opt-125m batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - facebook/opt-125m batch=8: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - facebook/opt-125m batch=8: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - facebook/opt-125m batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - facebook/opt-125m batch=8: burn_in_shared_with_previous_run
  - facebook/opt-125m batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - facebook/opt-125m batch=16: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - facebook/opt-125m batch=16: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - facebook/opt-125m batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - facebook/opt-125m batch=16: burn_in_shared_with_previous_run
  - facebook/opt-125m batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - facebook/opt-125m batch=32: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - facebook/opt-125m batch=32: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - facebook/opt-125m batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - facebook/opt-125m batch=32: burn_in_shared_with_previous_run
  - facebook/opt-125m batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - facebook/opt-125m batch=64: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - facebook/opt-125m batch=64: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - facebook/opt-125m batch=64: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - facebook/opt-125m batch=64: burn_in_shared_with_previous_run
  - facebook/opt-125m batch=64: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - facebook/opt-125m batch=128: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - facebook/opt-125m batch=128: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - facebook/opt-125m batch=128: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - facebook/opt-125m batch=128: burn_in_shared_with_previous_run
  - facebook/opt-125m batch=128: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - facebook/opt-125m batch=1: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - facebook/opt-125m batch=1: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - facebook/opt-125m batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - facebook/opt-125m batch=1: burn_in_shared_with_previous_run
  - facebook/opt-125m batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - facebook/opt-125m batch=8: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - facebook/opt-125m batch=8: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - facebook/opt-125m batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - facebook/opt-125m batch=8: burn_in_shared_with_previous_run
  - facebook/opt-125m batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - facebook/opt-125m batch=16: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - facebook/opt-125m batch=16: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - facebook/opt-125m batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - facebook/opt-125m batch=16: burn_in_shared_with_previous_run
  - facebook/opt-125m batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - facebook/opt-125m batch=32: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - facebook/opt-125m batch=32: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - facebook/opt-125m batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - facebook/opt-125m batch=32: burn_in_shared_with_previous_run
  - facebook/opt-125m batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - facebook/opt-125m batch=64: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - facebook/opt-125m batch=64: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - facebook/opt-125m batch=64: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - facebook/opt-125m batch=64: burn_in_shared_with_previous_run
  - facebook/opt-125m batch=64: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - facebook/opt-125m batch=128: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - facebook/opt-125m batch=128: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - facebook/opt-125m batch=128: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - facebook/opt-125m batch=128: burn_in_shared_with_previous_run
  - facebook/opt-125m batch=128: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-3b batch=1: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-3b batch=1: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-3b batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-3b batch=1: burn_in_shared_with_previous_run
  - google-t5/t5-3b batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-3b batch=8: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-3b batch=8: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-3b batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-3b batch=8: burn_in_shared_with_previous_run
  - google-t5/t5-3b batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-3b batch=16: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-3b batch=16: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-3b batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-3b batch=16: burn_in_shared_with_previous_run
  - google-t5/t5-3b batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-3b batch=32: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-3b batch=32: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-3b batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-3b batch=32: burn_in_shared_with_previous_run
  - google-t5/t5-3b batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-3b batch=64: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-3b batch=64: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-3b batch=64: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-3b batch=64: burn_in_shared_with_previous_run
  - google-t5/t5-3b batch=64: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-3b batch=128: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-3b batch=128: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-3b batch=128: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-3b batch=128: burn_in_shared_with_previous_run
  - google-t5/t5-3b batch=128: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-3b batch=1: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-3b batch=1: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-3b batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-3b batch=1: burn_in_shared_with_previous_run
  - google-t5/t5-3b batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-3b batch=8: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-3b batch=8: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-3b batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-3b batch=8: burn_in_shared_with_previous_run
  - google-t5/t5-3b batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-3b batch=16: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-3b batch=16: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-3b batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-3b batch=16: burn_in_shared_with_previous_run
  - google-t5/t5-3b batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-3b batch=32: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-3b batch=32: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-3b batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-3b batch=32: burn_in_shared_with_previous_run
  - google-t5/t5-3b batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-3b batch=64: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-3b batch=64: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-3b batch=64: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-3b batch=64: burn_in_shared_with_previous_run
  - google-t5/t5-3b batch=64: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-3b batch=128: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-3b batch=128: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-3b batch=128: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-3b batch=128: burn_in_shared_with_previous_run
  - google-t5/t5-3b batch=128: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-3b batch=1: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-3b batch=1: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-3b batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-3b batch=1: burn_in_shared_with_previous_run
  - google-t5/t5-3b batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-3b batch=8: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-3b batch=8: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-3b batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-3b batch=8: burn_in_shared_with_previous_run
  - google-t5/t5-3b batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-3b batch=16: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-3b batch=16: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-3b batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-3b batch=16: burn_in_shared_with_previous_run
  - google-t5/t5-3b batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-3b batch=32: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-3b batch=32: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-3b batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-3b batch=32: burn_in_shared_with_previous_run
  - google-t5/t5-3b batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-3b batch=64: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-3b batch=64: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-3b batch=64: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-3b batch=64: burn_in_shared_with_previous_run
  - google-t5/t5-3b batch=64: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-3b batch=128: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-3b batch=128: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-3b batch=128: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-3b batch=128: burn_in_shared_with_previous_run
  - google-t5/t5-3b batch=128: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-3b batch=1: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-3b batch=1: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-3b batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-3b batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-3b batch=8: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-3b batch=8: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-3b batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-3b batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-3b batch=16: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-3b batch=16: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-3b batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-3b batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-3b batch=32: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-3b batch=32: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-3b batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-3b batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-3b batch=64: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-3b batch=64: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-3b batch=64: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-3b batch=64: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-3b batch=128: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-3b batch=128: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-3b batch=128: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-3b batch=128: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-3b batch=1: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-3b batch=1: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-3b batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-3b batch=1: burn_in_shared_with_previous_run
  - google-t5/t5-3b batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-3b batch=8: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-3b batch=8: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-3b batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-3b batch=8: burn_in_shared_with_previous_run
  - google-t5/t5-3b batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-3b batch=16: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-3b batch=16: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-3b batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-3b batch=16: burn_in_shared_with_previous_run
  - google-t5/t5-3b batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-3b batch=32: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-3b batch=32: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-3b batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-3b batch=32: burn_in_shared_with_previous_run
  - google-t5/t5-3b batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-3b batch=64: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-3b batch=64: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-3b batch=64: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-3b batch=64: burn_in_shared_with_previous_run
  - google-t5/t5-3b batch=64: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-3b batch=128: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-3b batch=128: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-3b batch=128: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-3b batch=128: burn_in_shared_with_previous_run
  - google-t5/t5-3b batch=128: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-3b batch=1: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-3b batch=1: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-3b batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-3b batch=1: burn_in_shared_with_previous_run
  - google-t5/t5-3b batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-3b batch=8: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-3b batch=8: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-3b batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-3b batch=8: burn_in_shared_with_previous_run
  - google-t5/t5-3b batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-3b batch=16: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-3b batch=16: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-3b batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-3b batch=16: burn_in_shared_with_previous_run
  - google-t5/t5-3b batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-3b batch=32: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-3b batch=32: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-3b batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-3b batch=32: burn_in_shared_with_previous_run
  - google-t5/t5-3b batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-3b batch=64: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-3b batch=64: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-3b batch=64: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-3b batch=64: burn_in_shared_with_previous_run
  - google-t5/t5-3b batch=64: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-3b batch=128: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-3b batch=128: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-3b batch=128: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-3b batch=128: burn_in_shared_with_previous_run
  - google-t5/t5-3b batch=128: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-3b batch=1: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-3b batch=1: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-3b batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-3b batch=1: burn_in_shared_with_previous_run
  - google-t5/t5-3b batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-3b batch=8: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-3b batch=8: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-3b batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-3b batch=8: burn_in_shared_with_previous_run
  - google-t5/t5-3b batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-3b batch=16: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-3b batch=16: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-3b batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-3b batch=16: burn_in_shared_with_previous_run
  - google-t5/t5-3b batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-3b batch=32: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-3b batch=32: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-3b batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-3b batch=32: burn_in_shared_with_previous_run
  - google-t5/t5-3b batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-3b batch=64: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-3b batch=64: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-3b batch=64: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-3b batch=64: burn_in_shared_with_previous_run
  - google-t5/t5-3b batch=64: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-3b batch=128: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-3b batch=128: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-3b batch=128: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-3b batch=128: burn_in_shared_with_previous_run
  - google-t5/t5-3b batch=128: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-3b batch=1: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-3b batch=1: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-3b batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-3b batch=1: burn_in_shared_with_previous_run
  - google-t5/t5-3b batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-3b batch=8: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-3b batch=8: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-3b batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-3b batch=8: burn_in_shared_with_previous_run
  - google-t5/t5-3b batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-3b batch=16: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-3b batch=16: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-3b batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-3b batch=16: burn_in_shared_with_previous_run
  - google-t5/t5-3b batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-3b batch=32: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-3b batch=32: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-3b batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-3b batch=32: burn_in_shared_with_previous_run
  - google-t5/t5-3b batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-3b batch=64: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-3b batch=64: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-3b batch=64: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-3b batch=64: burn_in_shared_with_previous_run
  - google-t5/t5-3b batch=64: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-3b batch=128: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-3b batch=128: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-3b batch=128: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-3b batch=128: burn_in_shared_with_previous_run
  - google-t5/t5-3b batch=128: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-3b batch=1: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-3b batch=1: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-3b batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-3b batch=1: burn_in_shared_with_previous_run
  - google-t5/t5-3b batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-3b batch=8: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-3b batch=8: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-3b batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-3b batch=8: burn_in_shared_with_previous_run
  - google-t5/t5-3b batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-3b batch=16: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-3b batch=16: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-3b batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-3b batch=16: burn_in_shared_with_previous_run
  - google-t5/t5-3b batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-3b batch=32: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-3b batch=32: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-3b batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-3b batch=32: burn_in_shared_with_previous_run
  - google-t5/t5-3b batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-3b batch=64: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-3b batch=64: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-3b batch=64: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-3b batch=64: burn_in_shared_with_previous_run
  - google-t5/t5-3b batch=64: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-3b batch=128: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-3b batch=128: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-3b batch=128: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-3b batch=128: burn_in_shared_with_previous_run
  - google-t5/t5-3b batch=128: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-base batch=1: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-base batch=1: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-base batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-base batch=1: burn_in_shared_with_previous_run
  - google-t5/t5-base batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-base batch=8: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-base batch=8: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-base batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-base batch=8: burn_in_shared_with_previous_run
  - google-t5/t5-base batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-base batch=16: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-base batch=16: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-base batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-base batch=16: burn_in_shared_with_previous_run
  - google-t5/t5-base batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-base batch=32: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-base batch=32: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-base batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-base batch=32: burn_in_shared_with_previous_run
  - google-t5/t5-base batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-base batch=64: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-base batch=64: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-base batch=64: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-base batch=64: burn_in_shared_with_previous_run
  - google-t5/t5-base batch=64: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-base batch=128: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-base batch=128: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-base batch=128: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-base batch=128: burn_in_shared_with_previous_run
  - google-t5/t5-base batch=128: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-base batch=1: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-base batch=1: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-base batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-base batch=1: burn_in_shared_with_previous_run
  - google-t5/t5-base batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-base batch=8: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-base batch=8: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-base batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-base batch=8: burn_in_shared_with_previous_run
  - google-t5/t5-base batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-base batch=16: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-base batch=16: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-base batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-base batch=16: burn_in_shared_with_previous_run
  - google-t5/t5-base batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-base batch=32: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-base batch=32: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-base batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-base batch=32: burn_in_shared_with_previous_run
  - google-t5/t5-base batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-base batch=64: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-base batch=64: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-base batch=64: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-base batch=64: burn_in_shared_with_previous_run
  - google-t5/t5-base batch=64: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-base batch=128: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-base batch=128: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-base batch=128: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-base batch=128: burn_in_shared_with_previous_run
  - google-t5/t5-base batch=128: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-base batch=1: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-base batch=1: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-base batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-base batch=1: burn_in_shared_with_previous_run
  - google-t5/t5-base batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-base batch=8: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-base batch=8: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-base batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-base batch=8: burn_in_shared_with_previous_run
  - google-t5/t5-base batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-base batch=16: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-base batch=16: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-base batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-base batch=16: burn_in_shared_with_previous_run
  - google-t5/t5-base batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-base batch=32: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-base batch=32: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-base batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-base batch=32: burn_in_shared_with_previous_run
  - google-t5/t5-base batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-base batch=64: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-base batch=64: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-base batch=64: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-base batch=64: burn_in_shared_with_previous_run
  - google-t5/t5-base batch=64: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-base batch=128: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-base batch=128: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-base batch=128: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-base batch=128: burn_in_shared_with_previous_run
  - google-t5/t5-base batch=128: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-base batch=1: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-base batch=1: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-base batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-base batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-base batch=8: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-base batch=8: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-base batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-base batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-base batch=16: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-base batch=16: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-base batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-base batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-base batch=32: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-base batch=32: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-base batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-base batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-base batch=64: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-base batch=64: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-base batch=64: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-base batch=64: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-base batch=128: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-base batch=128: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-base batch=128: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-base batch=128: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-base batch=1: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-base batch=1: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-base batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-base batch=1: burn_in_shared_with_previous_run
  - google-t5/t5-base batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-base batch=8: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-base batch=8: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-base batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-base batch=8: burn_in_shared_with_previous_run
  - google-t5/t5-base batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-base batch=16: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-base batch=16: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-base batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-base batch=16: burn_in_shared_with_previous_run
  - google-t5/t5-base batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-base batch=32: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-base batch=32: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-base batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-base batch=32: burn_in_shared_with_previous_run
  - google-t5/t5-base batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-base batch=64: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-base batch=64: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-base batch=64: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-base batch=64: burn_in_shared_with_previous_run
  - google-t5/t5-base batch=64: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-base batch=128: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-base batch=128: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-base batch=128: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-base batch=128: burn_in_shared_with_previous_run
  - google-t5/t5-base batch=128: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-base batch=1: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-base batch=1: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-base batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-base batch=1: burn_in_shared_with_previous_run
  - google-t5/t5-base batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-base batch=8: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-base batch=8: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-base batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-base batch=8: burn_in_shared_with_previous_run
  - google-t5/t5-base batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-base batch=16: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-base batch=16: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-base batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-base batch=16: burn_in_shared_with_previous_run
  - google-t5/t5-base batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-base batch=32: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-base batch=32: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-base batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-base batch=32: burn_in_shared_with_previous_run
  - google-t5/t5-base batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-base batch=64: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-base batch=64: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-base batch=64: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-base batch=64: burn_in_shared_with_previous_run
  - google-t5/t5-base batch=64: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-base batch=128: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-base batch=128: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-base batch=128: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-base batch=128: burn_in_shared_with_previous_run
  - google-t5/t5-base batch=128: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-base batch=1: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-base batch=1: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-base batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-base batch=1: burn_in_shared_with_previous_run
  - google-t5/t5-base batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-base batch=8: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-base batch=8: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-base batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-base batch=8: burn_in_shared_with_previous_run
  - google-t5/t5-base batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-base batch=16: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-base batch=16: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-base batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-base batch=16: burn_in_shared_with_previous_run
  - google-t5/t5-base batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-base batch=32: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-base batch=32: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-base batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-base batch=32: burn_in_shared_with_previous_run
  - google-t5/t5-base batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-base batch=64: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-base batch=64: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-base batch=64: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-base batch=64: burn_in_shared_with_previous_run
  - google-t5/t5-base batch=64: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-base batch=128: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-base batch=128: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-base batch=128: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-base batch=128: burn_in_shared_with_previous_run
  - google-t5/t5-base batch=128: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-base batch=1: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-base batch=1: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-base batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-base batch=1: burn_in_shared_with_previous_run
  - google-t5/t5-base batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-base batch=8: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-base batch=8: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-base batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-base batch=8: burn_in_shared_with_previous_run
  - google-t5/t5-base batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-base batch=16: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-base batch=16: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-base batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-base batch=16: burn_in_shared_with_previous_run
  - google-t5/t5-base batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-base batch=32: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-base batch=32: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-base batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-base batch=32: burn_in_shared_with_previous_run
  - google-t5/t5-base batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-base batch=64: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-base batch=64: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-base batch=64: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-base batch=64: burn_in_shared_with_previous_run
  - google-t5/t5-base batch=64: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-base batch=128: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-base batch=128: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-base batch=128: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-base batch=128: burn_in_shared_with_previous_run
  - google-t5/t5-base batch=128: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-base batch=1: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-base batch=1: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-base batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-base batch=1: burn_in_shared_with_previous_run
  - google-t5/t5-base batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-base batch=8: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-base batch=8: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-base batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-base batch=8: burn_in_shared_with_previous_run
  - google-t5/t5-base batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-base batch=16: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-base batch=16: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-base batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-base batch=16: burn_in_shared_with_previous_run
  - google-t5/t5-base batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-base batch=32: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-base batch=32: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-base batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-base batch=32: burn_in_shared_with_previous_run
  - google-t5/t5-base batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-base batch=64: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-base batch=64: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-base batch=64: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-base batch=64: burn_in_shared_with_previous_run
  - google-t5/t5-base batch=64: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-base batch=128: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-base batch=128: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-base batch=128: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-base batch=128: burn_in_shared_with_previous_run
  - google-t5/t5-base batch=128: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-small batch=1: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-small batch=1: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-small batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-small batch=1: burn_in_shared_with_previous_run
  - google-t5/t5-small batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-small batch=8: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-small batch=8: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-small batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-small batch=8: burn_in_shared_with_previous_run
  - google-t5/t5-small batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-small batch=16: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-small batch=16: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-small batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-small batch=16: burn_in_shared_with_previous_run
  - google-t5/t5-small batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-small batch=32: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-small batch=32: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-small batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-small batch=32: burn_in_shared_with_previous_run
  - google-t5/t5-small batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-small batch=64: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-small batch=64: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-small batch=64: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-small batch=64: burn_in_shared_with_previous_run
  - google-t5/t5-small batch=64: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-small batch=128: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-small batch=128: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-small batch=128: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-small batch=128: burn_in_shared_with_previous_run
  - google-t5/t5-small batch=128: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-small batch=1: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-small batch=1: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-small batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-small batch=1: burn_in_shared_with_previous_run
  - google-t5/t5-small batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-small batch=8: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-small batch=8: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-small batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-small batch=8: burn_in_shared_with_previous_run
  - google-t5/t5-small batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-small batch=16: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-small batch=16: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-small batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-small batch=16: burn_in_shared_with_previous_run
  - google-t5/t5-small batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-small batch=32: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-small batch=32: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-small batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-small batch=32: burn_in_shared_with_previous_run
  - google-t5/t5-small batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-small batch=64: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-small batch=64: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-small batch=64: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-small batch=64: burn_in_shared_with_previous_run
  - google-t5/t5-small batch=64: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-small batch=128: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-small batch=128: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-small batch=128: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-small batch=128: burn_in_shared_with_previous_run
  - google-t5/t5-small batch=128: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-small batch=1: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-small batch=1: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-small batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-small batch=1: burn_in_shared_with_previous_run
  - google-t5/t5-small batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-small batch=8: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-small batch=8: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-small batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-small batch=8: burn_in_shared_with_previous_run
  - google-t5/t5-small batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-small batch=16: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-small batch=16: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-small batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-small batch=16: burn_in_shared_with_previous_run
  - google-t5/t5-small batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-small batch=32: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-small batch=32: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-small batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-small batch=32: burn_in_shared_with_previous_run
  - google-t5/t5-small batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-small batch=64: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-small batch=64: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-small batch=64: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-small batch=64: burn_in_shared_with_previous_run
  - google-t5/t5-small batch=64: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-small batch=128: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-small batch=128: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-small batch=128: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-small batch=128: burn_in_shared_with_previous_run
  - google-t5/t5-small batch=128: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-small batch=1: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-small batch=1: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-small batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-small batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-small batch=8: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-small batch=8: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-small batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-small batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-small batch=16: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-small batch=16: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-small batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-small batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-small batch=32: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-small batch=32: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-small batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-small batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-small batch=64: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-small batch=64: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-small batch=64: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-small batch=64: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-small batch=128: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-small batch=128: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-small batch=128: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-small batch=128: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-small batch=1: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-small batch=1: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-small batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-small batch=1: burn_in_shared_with_previous_run
  - google-t5/t5-small batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-small batch=8: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-small batch=8: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-small batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-small batch=8: burn_in_shared_with_previous_run
  - google-t5/t5-small batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-small batch=16: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-small batch=16: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-small batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-small batch=16: burn_in_shared_with_previous_run
  - google-t5/t5-small batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-small batch=32: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-small batch=32: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-small batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-small batch=32: burn_in_shared_with_previous_run
  - google-t5/t5-small batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-small batch=64: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-small batch=64: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-small batch=64: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-small batch=64: burn_in_shared_with_previous_run
  - google-t5/t5-small batch=64: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-small batch=128: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-small batch=128: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-small batch=128: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-small batch=128: burn_in_shared_with_previous_run
  - google-t5/t5-small batch=128: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-small batch=1: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-small batch=1: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-small batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-small batch=1: burn_in_shared_with_previous_run
  - google-t5/t5-small batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-small batch=8: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-small batch=8: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-small batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-small batch=8: burn_in_shared_with_previous_run
  - google-t5/t5-small batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-small batch=16: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-small batch=16: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-small batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-small batch=16: burn_in_shared_with_previous_run
  - google-t5/t5-small batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-small batch=32: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-small batch=32: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-small batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-small batch=32: burn_in_shared_with_previous_run
  - google-t5/t5-small batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-small batch=64: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-small batch=64: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-small batch=64: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-small batch=64: burn_in_shared_with_previous_run
  - google-t5/t5-small batch=64: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-small batch=128: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-small batch=128: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-small batch=128: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-small batch=128: burn_in_shared_with_previous_run
  - google-t5/t5-small batch=128: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-small batch=1: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-small batch=1: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-small batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-small batch=1: burn_in_shared_with_previous_run
  - google-t5/t5-small batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-small batch=8: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-small batch=8: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-small batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-small batch=8: burn_in_shared_with_previous_run
  - google-t5/t5-small batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-small batch=16: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-small batch=16: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-small batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-small batch=16: burn_in_shared_with_previous_run
  - google-t5/t5-small batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-small batch=32: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-small batch=32: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-small batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-small batch=32: burn_in_shared_with_previous_run
  - google-t5/t5-small batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-small batch=64: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-small batch=64: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-small batch=64: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-small batch=64: burn_in_shared_with_previous_run
  - google-t5/t5-small batch=64: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-small batch=128: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-small batch=128: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-small batch=128: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-small batch=128: burn_in_shared_with_previous_run
  - google-t5/t5-small batch=128: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-small batch=1: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-small batch=1: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-small batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-small batch=1: burn_in_shared_with_previous_run
  - google-t5/t5-small batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-small batch=8: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-small batch=8: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-small batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-small batch=8: burn_in_shared_with_previous_run
  - google-t5/t5-small batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-small batch=16: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-small batch=16: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-small batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-small batch=16: burn_in_shared_with_previous_run
  - google-t5/t5-small batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-small batch=32: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-small batch=32: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-small batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-small batch=32: burn_in_shared_with_previous_run
  - google-t5/t5-small batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-small batch=64: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-small batch=64: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-small batch=64: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-small batch=64: burn_in_shared_with_previous_run
  - google-t5/t5-small batch=64: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-small batch=128: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-small batch=128: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-small batch=128: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-small batch=128: burn_in_shared_with_previous_run
  - google-t5/t5-small batch=128: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-small batch=1: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-small batch=1: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-small batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-small batch=1: burn_in_shared_with_previous_run
  - google-t5/t5-small batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-small batch=8: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-small batch=8: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-small batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-small batch=8: burn_in_shared_with_previous_run
  - google-t5/t5-small batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-small batch=16: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-small batch=16: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-small batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-small batch=16: burn_in_shared_with_previous_run
  - google-t5/t5-small batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-small batch=32: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-small batch=32: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-small batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-small batch=32: burn_in_shared_with_previous_run
  - google-t5/t5-small batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-small batch=64: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-small batch=64: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-small batch=64: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-small batch=64: burn_in_shared_with_previous_run
  - google-t5/t5-small batch=64: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-small batch=128: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google-t5/t5-small batch=128: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google-t5/t5-small batch=128: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google-t5/t5-small batch=128: burn_in_shared_with_previous_run
  - google-t5/t5-small batch=128: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google/mobilenet_v2_1.0_224 batch=1: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google/mobilenet_v2_1.0_224 batch=1: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google/mobilenet_v2_1.0_224 batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google/mobilenet_v2_1.0_224 batch=1: burn_in_shared_with_previous_run
  - google/mobilenet_v2_1.0_224 batch=1: resolution differs from the validated value 224
  - google/mobilenet_v2_1.0_224 batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable
  - google/mobilenet_v2_1.0_224 batch=8: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google/mobilenet_v2_1.0_224 batch=8: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google/mobilenet_v2_1.0_224 batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google/mobilenet_v2_1.0_224 batch=8: burn_in_shared_with_previous_run
  - google/mobilenet_v2_1.0_224 batch=8: resolution differs from the validated value 224
  - google/mobilenet_v2_1.0_224 batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable
  - google/mobilenet_v2_1.0_224 batch=16: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google/mobilenet_v2_1.0_224 batch=16: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google/mobilenet_v2_1.0_224 batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google/mobilenet_v2_1.0_224 batch=16: burn_in_shared_with_previous_run
  - google/mobilenet_v2_1.0_224 batch=16: resolution differs from the validated value 224
  - google/mobilenet_v2_1.0_224 batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable
  - google/mobilenet_v2_1.0_224 batch=32: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google/mobilenet_v2_1.0_224 batch=32: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google/mobilenet_v2_1.0_224 batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google/mobilenet_v2_1.0_224 batch=32: burn_in_shared_with_previous_run
  - google/mobilenet_v2_1.0_224 batch=32: resolution differs from the validated value 224
  - google/mobilenet_v2_1.0_224 batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable
  - google/mobilenet_v2_1.0_224 batch=64: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google/mobilenet_v2_1.0_224 batch=64: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google/mobilenet_v2_1.0_224 batch=64: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google/mobilenet_v2_1.0_224 batch=64: burn_in_shared_with_previous_run
  - google/mobilenet_v2_1.0_224 batch=64: resolution differs from the validated value 224
  - google/mobilenet_v2_1.0_224 batch=64: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable
  - google/mobilenet_v2_1.0_224 batch=128: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google/mobilenet_v2_1.0_224 batch=128: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google/mobilenet_v2_1.0_224 batch=128: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google/mobilenet_v2_1.0_224 batch=128: burn_in_shared_with_previous_run
  - google/mobilenet_v2_1.0_224 batch=128: resolution differs from the validated value 224
  - google/mobilenet_v2_1.0_224 batch=128: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable
  - google/mobilenet_v2_1.0_224 batch=1: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google/mobilenet_v2_1.0_224 batch=1: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google/mobilenet_v2_1.0_224 batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google/mobilenet_v2_1.0_224 batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable
  - google/mobilenet_v2_1.0_224 batch=8: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google/mobilenet_v2_1.0_224 batch=8: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google/mobilenet_v2_1.0_224 batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google/mobilenet_v2_1.0_224 batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable
  - google/mobilenet_v2_1.0_224 batch=16: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google/mobilenet_v2_1.0_224 batch=16: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google/mobilenet_v2_1.0_224 batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google/mobilenet_v2_1.0_224 batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable
  - google/mobilenet_v2_1.0_224 batch=32: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google/mobilenet_v2_1.0_224 batch=32: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google/mobilenet_v2_1.0_224 batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google/mobilenet_v2_1.0_224 batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable
  - google/mobilenet_v2_1.0_224 batch=64: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google/mobilenet_v2_1.0_224 batch=64: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google/mobilenet_v2_1.0_224 batch=64: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google/mobilenet_v2_1.0_224 batch=64: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable
  - google/mobilenet_v2_1.0_224 batch=128: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google/mobilenet_v2_1.0_224 batch=128: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google/mobilenet_v2_1.0_224 batch=128: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google/mobilenet_v2_1.0_224 batch=128: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable
  - google/mobilenet_v2_1.0_224 batch=1: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google/mobilenet_v2_1.0_224 batch=1: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google/mobilenet_v2_1.0_224 batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google/mobilenet_v2_1.0_224 batch=1: burn_in_shared_with_previous_run
  - google/mobilenet_v2_1.0_224 batch=1: resolution differs from the validated value 224
  - google/mobilenet_v2_1.0_224 batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable
  - google/mobilenet_v2_1.0_224 batch=8: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google/mobilenet_v2_1.0_224 batch=8: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google/mobilenet_v2_1.0_224 batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google/mobilenet_v2_1.0_224 batch=8: burn_in_shared_with_previous_run
  - google/mobilenet_v2_1.0_224 batch=8: resolution differs from the validated value 224
  - google/mobilenet_v2_1.0_224 batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable
  - google/mobilenet_v2_1.0_224 batch=16: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google/mobilenet_v2_1.0_224 batch=16: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google/mobilenet_v2_1.0_224 batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google/mobilenet_v2_1.0_224 batch=16: burn_in_shared_with_previous_run
  - google/mobilenet_v2_1.0_224 batch=16: resolution differs from the validated value 224
  - google/mobilenet_v2_1.0_224 batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable
  - google/mobilenet_v2_1.0_224 batch=32: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google/mobilenet_v2_1.0_224 batch=32: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google/mobilenet_v2_1.0_224 batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google/mobilenet_v2_1.0_224 batch=32: burn_in_shared_with_previous_run
  - google/mobilenet_v2_1.0_224 batch=32: resolution differs from the validated value 224
  - google/mobilenet_v2_1.0_224 batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable
  - google/mobilenet_v2_1.0_224 batch=64: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google/mobilenet_v2_1.0_224 batch=64: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google/mobilenet_v2_1.0_224 batch=64: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google/mobilenet_v2_1.0_224 batch=64: burn_in_shared_with_previous_run
  - google/mobilenet_v2_1.0_224 batch=64: resolution differs from the validated value 224
  - google/mobilenet_v2_1.0_224 batch=64: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable
  - google/mobilenet_v2_1.0_224 batch=128: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google/mobilenet_v2_1.0_224 batch=128: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google/mobilenet_v2_1.0_224 batch=128: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google/mobilenet_v2_1.0_224 batch=128: burn_in_shared_with_previous_run
  - google/mobilenet_v2_1.0_224 batch=128: resolution differs from the validated value 224
  - google/mobilenet_v2_1.0_224 batch=128: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable
  - google/mobilenet_v2_1.0_224 batch=1: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google/mobilenet_v2_1.0_224 batch=1: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google/mobilenet_v2_1.0_224 batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google/mobilenet_v2_1.0_224 batch=1: burn_in_shared_with_previous_run
  - google/mobilenet_v2_1.0_224 batch=1: resolution differs from the validated value 224
  - google/mobilenet_v2_1.0_224 batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable
  - google/mobilenet_v2_1.0_224 batch=8: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google/mobilenet_v2_1.0_224 batch=8: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google/mobilenet_v2_1.0_224 batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google/mobilenet_v2_1.0_224 batch=8: burn_in_shared_with_previous_run
  - google/mobilenet_v2_1.0_224 batch=8: resolution differs from the validated value 224
  - google/mobilenet_v2_1.0_224 batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable
  - google/mobilenet_v2_1.0_224 batch=16: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google/mobilenet_v2_1.0_224 batch=16: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google/mobilenet_v2_1.0_224 batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google/mobilenet_v2_1.0_224 batch=16: burn_in_shared_with_previous_run
  - google/mobilenet_v2_1.0_224 batch=16: resolution differs from the validated value 224
  - google/mobilenet_v2_1.0_224 batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable
  - google/mobilenet_v2_1.0_224 batch=32: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google/mobilenet_v2_1.0_224 batch=32: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google/mobilenet_v2_1.0_224 batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google/mobilenet_v2_1.0_224 batch=32: burn_in_shared_with_previous_run
  - google/mobilenet_v2_1.0_224 batch=32: resolution differs from the validated value 224
  - google/mobilenet_v2_1.0_224 batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable
  - google/mobilenet_v2_1.0_224 batch=64: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google/mobilenet_v2_1.0_224 batch=64: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google/mobilenet_v2_1.0_224 batch=64: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google/mobilenet_v2_1.0_224 batch=64: burn_in_shared_with_previous_run
  - google/mobilenet_v2_1.0_224 batch=64: resolution differs from the validated value 224
  - google/mobilenet_v2_1.0_224 batch=64: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable
  - google/mobilenet_v2_1.0_224 batch=128: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google/mobilenet_v2_1.0_224 batch=128: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google/mobilenet_v2_1.0_224 batch=128: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google/mobilenet_v2_1.0_224 batch=128: burn_in_shared_with_previous_run
  - google/mobilenet_v2_1.0_224 batch=128: resolution differs from the validated value 224
  - google/mobilenet_v2_1.0_224 batch=128: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable
  - google/vit-large-patch16-224 batch=1: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google/vit-large-patch16-224 batch=1: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google/vit-large-patch16-224 batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google/vit-large-patch16-224 batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable
  - google/vit-large-patch16-224 batch=8: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google/vit-large-patch16-224 batch=8: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google/vit-large-patch16-224 batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google/vit-large-patch16-224 batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable
  - google/vit-large-patch16-224 batch=16: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google/vit-large-patch16-224 batch=16: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google/vit-large-patch16-224 batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google/vit-large-patch16-224 batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable
  - google/vit-large-patch16-224 batch=32: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google/vit-large-patch16-224 batch=32: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google/vit-large-patch16-224 batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google/vit-large-patch16-224 batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable
  - google/vit-large-patch16-224 batch=64: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google/vit-large-patch16-224 batch=64: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google/vit-large-patch16-224 batch=64: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google/vit-large-patch16-224 batch=64: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable
  - google/vit-large-patch16-224 batch=128: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - google/vit-large-patch16-224 batch=128: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - google/vit-large-patch16-224 batch=128: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - google/vit-large-patch16-224 batch=128: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable
  - microsoft/resnet-18 batch=1: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - microsoft/resnet-18 batch=1: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - microsoft/resnet-18 batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - microsoft/resnet-18 batch=1: burn_in_shared_with_previous_run
  - microsoft/resnet-18 batch=1: resolution differs from the validated value 224
  - microsoft/resnet-18 batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable
  - microsoft/resnet-18 batch=8: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - microsoft/resnet-18 batch=8: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - microsoft/resnet-18 batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - microsoft/resnet-18 batch=8: burn_in_shared_with_previous_run
  - microsoft/resnet-18 batch=8: resolution differs from the validated value 224
  - microsoft/resnet-18 batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable
  - microsoft/resnet-18 batch=16: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - microsoft/resnet-18 batch=16: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - microsoft/resnet-18 batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - microsoft/resnet-18 batch=16: burn_in_shared_with_previous_run
  - microsoft/resnet-18 batch=16: resolution differs from the validated value 224
  - microsoft/resnet-18 batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable
  - microsoft/resnet-18 batch=32: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - microsoft/resnet-18 batch=32: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - microsoft/resnet-18 batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - microsoft/resnet-18 batch=32: burn_in_shared_with_previous_run
  - microsoft/resnet-18 batch=32: resolution differs from the validated value 224
  - microsoft/resnet-18 batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable
  - microsoft/resnet-18 batch=64: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - microsoft/resnet-18 batch=64: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - microsoft/resnet-18 batch=64: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - microsoft/resnet-18 batch=64: burn_in_shared_with_previous_run
  - microsoft/resnet-18 batch=64: resolution differs from the validated value 224
  - microsoft/resnet-18 batch=64: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable
  - microsoft/resnet-18 batch=128: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - microsoft/resnet-18 batch=128: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - microsoft/resnet-18 batch=128: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - microsoft/resnet-18 batch=128: burn_in_shared_with_previous_run
  - microsoft/resnet-18 batch=128: resolution differs from the validated value 224
  - microsoft/resnet-18 batch=128: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable
  - microsoft/resnet-18 batch=1: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - microsoft/resnet-18 batch=1: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - microsoft/resnet-18 batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - microsoft/resnet-18 batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable
  - microsoft/resnet-18 batch=8: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - microsoft/resnet-18 batch=8: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - microsoft/resnet-18 batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - microsoft/resnet-18 batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable
  - microsoft/resnet-18 batch=16: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - microsoft/resnet-18 batch=16: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - microsoft/resnet-18 batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - microsoft/resnet-18 batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable
  - microsoft/resnet-18 batch=32: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - microsoft/resnet-18 batch=32: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - microsoft/resnet-18 batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - microsoft/resnet-18 batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable
  - microsoft/resnet-18 batch=64: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - microsoft/resnet-18 batch=64: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - microsoft/resnet-18 batch=64: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - microsoft/resnet-18 batch=64: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable
  - microsoft/resnet-18 batch=128: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - microsoft/resnet-18 batch=128: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - microsoft/resnet-18 batch=128: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - microsoft/resnet-18 batch=128: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable
  - microsoft/resnet-18 batch=1: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - microsoft/resnet-18 batch=1: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - microsoft/resnet-18 batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - microsoft/resnet-18 batch=1: burn_in_shared_with_previous_run
  - microsoft/resnet-18 batch=1: resolution differs from the validated value 224
  - microsoft/resnet-18 batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable
  - microsoft/resnet-18 batch=8: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - microsoft/resnet-18 batch=8: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - microsoft/resnet-18 batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - microsoft/resnet-18 batch=8: burn_in_shared_with_previous_run
  - microsoft/resnet-18 batch=8: resolution differs from the validated value 224
  - microsoft/resnet-18 batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable
  - microsoft/resnet-18 batch=16: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - microsoft/resnet-18 batch=16: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - microsoft/resnet-18 batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - microsoft/resnet-18 batch=16: burn_in_shared_with_previous_run
  - microsoft/resnet-18 batch=16: resolution differs from the validated value 224
  - microsoft/resnet-18 batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable
  - microsoft/resnet-18 batch=32: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - microsoft/resnet-18 batch=32: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - microsoft/resnet-18 batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - microsoft/resnet-18 batch=32: burn_in_shared_with_previous_run
  - microsoft/resnet-18 batch=32: resolution differs from the validated value 224
  - microsoft/resnet-18 batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable
  - microsoft/resnet-18 batch=64: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - microsoft/resnet-18 batch=64: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - microsoft/resnet-18 batch=64: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - microsoft/resnet-18 batch=64: burn_in_shared_with_previous_run
  - microsoft/resnet-18 batch=64: resolution differs from the validated value 224
  - microsoft/resnet-18 batch=64: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable
  - microsoft/resnet-18 batch=128: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - microsoft/resnet-18 batch=128: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - microsoft/resnet-18 batch=128: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - microsoft/resnet-18 batch=128: burn_in_shared_with_previous_run
  - microsoft/resnet-18 batch=128: resolution differs from the validated value 224
  - microsoft/resnet-18 batch=128: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable
  - microsoft/resnet-18 batch=1: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - microsoft/resnet-18 batch=1: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - microsoft/resnet-18 batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - microsoft/resnet-18 batch=1: burn_in_shared_with_previous_run
  - microsoft/resnet-18 batch=1: resolution differs from the validated value 224
  - microsoft/resnet-18 batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable
  - microsoft/resnet-18 batch=8: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - microsoft/resnet-18 batch=8: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - microsoft/resnet-18 batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - microsoft/resnet-18 batch=8: burn_in_shared_with_previous_run
  - microsoft/resnet-18 batch=8: resolution differs from the validated value 224
  - microsoft/resnet-18 batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable
  - microsoft/resnet-18 batch=16: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - microsoft/resnet-18 batch=16: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - microsoft/resnet-18 batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - microsoft/resnet-18 batch=16: burn_in_shared_with_previous_run
  - microsoft/resnet-18 batch=16: resolution differs from the validated value 224
  - microsoft/resnet-18 batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable
  - microsoft/resnet-18 batch=32: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - microsoft/resnet-18 batch=32: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - microsoft/resnet-18 batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - microsoft/resnet-18 batch=32: burn_in_shared_with_previous_run
  - microsoft/resnet-18 batch=32: resolution differs from the validated value 224
  - microsoft/resnet-18 batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable
  - microsoft/resnet-18 batch=64: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - microsoft/resnet-18 batch=64: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - microsoft/resnet-18 batch=64: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - microsoft/resnet-18 batch=64: burn_in_shared_with_previous_run
  - microsoft/resnet-18 batch=64: resolution differs from the validated value 224
  - microsoft/resnet-18 batch=64: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable
  - microsoft/resnet-18 batch=128: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - microsoft/resnet-18 batch=128: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - microsoft/resnet-18 batch=128: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - microsoft/resnet-18 batch=128: burn_in_shared_with_previous_run
  - microsoft/resnet-18 batch=128: resolution differs from the validated value 224
  - microsoft/resnet-18 batch=128: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable
  - microsoft/resnet-50 batch=1: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - microsoft/resnet-50 batch=1: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - microsoft/resnet-50 batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - microsoft/resnet-50 batch=1: burn_in_shared_with_previous_run
  - microsoft/resnet-50 batch=1: resolution differs from the validated value 224
  - microsoft/resnet-50 batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable
  - microsoft/resnet-50 batch=8: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - microsoft/resnet-50 batch=8: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - microsoft/resnet-50 batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - microsoft/resnet-50 batch=8: burn_in_shared_with_previous_run
  - microsoft/resnet-50 batch=8: resolution differs from the validated value 224
  - microsoft/resnet-50 batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable
  - microsoft/resnet-50 batch=16: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - microsoft/resnet-50 batch=16: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - microsoft/resnet-50 batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - microsoft/resnet-50 batch=16: burn_in_shared_with_previous_run
  - microsoft/resnet-50 batch=16: resolution differs from the validated value 224
  - microsoft/resnet-50 batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable
  - microsoft/resnet-50 batch=32: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - microsoft/resnet-50 batch=32: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - microsoft/resnet-50 batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - microsoft/resnet-50 batch=32: burn_in_shared_with_previous_run
  - microsoft/resnet-50 batch=32: resolution differs from the validated value 224
  - microsoft/resnet-50 batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable
  - microsoft/resnet-50 batch=64: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - microsoft/resnet-50 batch=64: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - microsoft/resnet-50 batch=64: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - microsoft/resnet-50 batch=64: burn_in_shared_with_previous_run
  - microsoft/resnet-50 batch=64: resolution differs from the validated value 224
  - microsoft/resnet-50 batch=64: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable
  - microsoft/resnet-50 batch=128: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - microsoft/resnet-50 batch=128: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - microsoft/resnet-50 batch=128: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - microsoft/resnet-50 batch=128: burn_in_shared_with_previous_run
  - microsoft/resnet-50 batch=128: resolution differs from the validated value 224
  - microsoft/resnet-50 batch=128: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable
  - microsoft/resnet-50 batch=1: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - microsoft/resnet-50 batch=1: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - microsoft/resnet-50 batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - microsoft/resnet-50 batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable
  - microsoft/resnet-50 batch=8: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - microsoft/resnet-50 batch=8: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - microsoft/resnet-50 batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - microsoft/resnet-50 batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable
  - microsoft/resnet-50 batch=16: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - microsoft/resnet-50 batch=16: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - microsoft/resnet-50 batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - microsoft/resnet-50 batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable
  - microsoft/resnet-50 batch=32: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - microsoft/resnet-50 batch=32: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - microsoft/resnet-50 batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - microsoft/resnet-50 batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable
  - microsoft/resnet-50 batch=64: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - microsoft/resnet-50 batch=64: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - microsoft/resnet-50 batch=64: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - microsoft/resnet-50 batch=64: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable
  - microsoft/resnet-50 batch=128: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - microsoft/resnet-50 batch=128: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - microsoft/resnet-50 batch=128: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - microsoft/resnet-50 batch=128: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable
  - microsoft/resnet-50 batch=1: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - microsoft/resnet-50 batch=1: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - microsoft/resnet-50 batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - microsoft/resnet-50 batch=1: burn_in_shared_with_previous_run
  - microsoft/resnet-50 batch=1: resolution differs from the validated value 224
  - microsoft/resnet-50 batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable
  - microsoft/resnet-50 batch=8: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - microsoft/resnet-50 batch=8: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - microsoft/resnet-50 batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - microsoft/resnet-50 batch=8: burn_in_shared_with_previous_run
  - microsoft/resnet-50 batch=8: resolution differs from the validated value 224
  - microsoft/resnet-50 batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable
  - microsoft/resnet-50 batch=16: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - microsoft/resnet-50 batch=16: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - microsoft/resnet-50 batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - microsoft/resnet-50 batch=16: burn_in_shared_with_previous_run
  - microsoft/resnet-50 batch=16: resolution differs from the validated value 224
  - microsoft/resnet-50 batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable
  - microsoft/resnet-50 batch=32: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - microsoft/resnet-50 batch=32: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - microsoft/resnet-50 batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - microsoft/resnet-50 batch=32: burn_in_shared_with_previous_run
  - microsoft/resnet-50 batch=32: resolution differs from the validated value 224
  - microsoft/resnet-50 batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable
  - microsoft/resnet-50 batch=64: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - microsoft/resnet-50 batch=64: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - microsoft/resnet-50 batch=64: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - microsoft/resnet-50 batch=64: burn_in_shared_with_previous_run
  - microsoft/resnet-50 batch=64: resolution differs from the validated value 224
  - microsoft/resnet-50 batch=64: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable
  - microsoft/resnet-50 batch=128: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - microsoft/resnet-50 batch=128: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - microsoft/resnet-50 batch=128: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - microsoft/resnet-50 batch=128: burn_in_shared_with_previous_run
  - microsoft/resnet-50 batch=128: resolution differs from the validated value 224
  - microsoft/resnet-50 batch=128: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable
  - microsoft/resnet-50 batch=1: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - microsoft/resnet-50 batch=1: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - microsoft/resnet-50 batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - microsoft/resnet-50 batch=1: burn_in_shared_with_previous_run
  - microsoft/resnet-50 batch=1: resolution differs from the validated value 224
  - microsoft/resnet-50 batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable
  - microsoft/resnet-50 batch=8: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - microsoft/resnet-50 batch=8: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - microsoft/resnet-50 batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - microsoft/resnet-50 batch=8: burn_in_shared_with_previous_run
  - microsoft/resnet-50 batch=8: resolution differs from the validated value 224
  - microsoft/resnet-50 batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable
  - microsoft/resnet-50 batch=16: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - microsoft/resnet-50 batch=16: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - microsoft/resnet-50 batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - microsoft/resnet-50 batch=16: burn_in_shared_with_previous_run
  - microsoft/resnet-50 batch=16: resolution differs from the validated value 224
  - microsoft/resnet-50 batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable
  - microsoft/resnet-50 batch=32: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - microsoft/resnet-50 batch=32: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - microsoft/resnet-50 batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - microsoft/resnet-50 batch=32: burn_in_shared_with_previous_run
  - microsoft/resnet-50 batch=32: resolution differs from the validated value 224
  - microsoft/resnet-50 batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable
  - microsoft/resnet-50 batch=64: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - microsoft/resnet-50 batch=64: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - microsoft/resnet-50 batch=64: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - microsoft/resnet-50 batch=64: burn_in_shared_with_previous_run
  - microsoft/resnet-50 batch=64: resolution differs from the validated value 224
  - microsoft/resnet-50 batch=64: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable
  - microsoft/resnet-50 batch=128: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - microsoft/resnet-50 batch=128: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - microsoft/resnet-50 batch=128: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - microsoft/resnet-50 batch=128: burn_in_shared_with_previous_run
  - microsoft/resnet-50 batch=128: resolution differs from the validated value 224
  - microsoft/resnet-50 batch=128: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable
  - openai-community/gpt2 batch=1: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2 batch=1: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2 batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2 batch=1: burn_in_shared_with_previous_run
  - openai-community/gpt2 batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2 batch=8: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2 batch=8: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2 batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2 batch=8: burn_in_shared_with_previous_run
  - openai-community/gpt2 batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2 batch=16: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2 batch=16: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2 batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2 batch=16: burn_in_shared_with_previous_run
  - openai-community/gpt2 batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2 batch=32: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2 batch=32: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2 batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2 batch=32: burn_in_shared_with_previous_run
  - openai-community/gpt2 batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2 batch=64: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2 batch=64: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2 batch=64: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2 batch=64: burn_in_shared_with_previous_run
  - openai-community/gpt2 batch=64: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2 batch=128: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2 batch=128: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2 batch=128: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2 batch=128: burn_in_shared_with_previous_run
  - openai-community/gpt2 batch=128: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2 batch=1: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2 batch=1: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2 batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2 batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2 batch=8: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2 batch=8: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2 batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2 batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2 batch=16: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2 batch=16: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2 batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2 batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2 batch=32: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2 batch=32: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2 batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2 batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2 batch=64: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2 batch=64: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2 batch=64: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2 batch=64: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2 batch=128: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2 batch=128: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2 batch=128: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2 batch=128: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2 batch=1: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2 batch=1: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2 batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2 batch=1: burn_in_shared_with_previous_run
  - openai-community/gpt2 batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2 batch=8: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2 batch=8: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2 batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2 batch=8: burn_in_shared_with_previous_run
  - openai-community/gpt2 batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2 batch=16: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2 batch=16: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2 batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2 batch=16: burn_in_shared_with_previous_run
  - openai-community/gpt2 batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2 batch=32: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2 batch=32: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2 batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2 batch=32: burn_in_shared_with_previous_run
  - openai-community/gpt2 batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2 batch=64: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2 batch=64: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2 batch=64: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2 batch=64: burn_in_shared_with_previous_run
  - openai-community/gpt2 batch=64: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2 batch=128: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2 batch=128: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2 batch=128: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2 batch=128: burn_in_shared_with_previous_run
  - openai-community/gpt2 batch=128: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2 batch=1: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2 batch=1: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2 batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2 batch=1: burn_in_shared_with_previous_run
  - openai-community/gpt2 batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2 batch=8: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2 batch=8: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2 batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2 batch=8: burn_in_shared_with_previous_run
  - openai-community/gpt2 batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2 batch=16: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2 batch=16: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2 batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2 batch=16: burn_in_shared_with_previous_run
  - openai-community/gpt2 batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2 batch=32: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2 batch=32: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2 batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2 batch=32: burn_in_shared_with_previous_run
  - openai-community/gpt2 batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2 batch=64: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2 batch=64: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2 batch=64: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2 batch=64: burn_in_shared_with_previous_run
  - openai-community/gpt2 batch=64: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2 batch=128: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2 batch=128: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2 batch=128: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2 batch=128: burn_in_shared_with_previous_run
  - openai-community/gpt2 batch=128: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2 batch=1: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2 batch=1: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2 batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2 batch=1: burn_in_shared_with_previous_run
  - openai-community/gpt2 batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2 batch=8: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2 batch=8: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2 batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2 batch=8: burn_in_shared_with_previous_run
  - openai-community/gpt2 batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2 batch=16: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2 batch=16: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2 batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2 batch=16: burn_in_shared_with_previous_run
  - openai-community/gpt2 batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2 batch=32: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2 batch=32: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2 batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2 batch=32: burn_in_shared_with_previous_run
  - openai-community/gpt2 batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2 batch=64: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2 batch=64: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2 batch=64: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2 batch=64: burn_in_shared_with_previous_run
  - openai-community/gpt2 batch=64: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2 batch=128: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2 batch=128: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2 batch=128: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2 batch=128: burn_in_shared_with_previous_run
  - openai-community/gpt2 batch=128: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2 batch=1: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2 batch=1: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2 batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2 batch=1: burn_in_shared_with_previous_run
  - openai-community/gpt2 batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2 batch=8: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2 batch=8: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2 batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2 batch=8: burn_in_shared_with_previous_run
  - openai-community/gpt2 batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2 batch=16: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2 batch=16: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2 batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2 batch=16: burn_in_shared_with_previous_run
  - openai-community/gpt2 batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2 batch=32: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2 batch=32: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2 batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2 batch=32: burn_in_shared_with_previous_run
  - openai-community/gpt2 batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2 batch=64: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2 batch=64: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2 batch=64: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2 batch=64: burn_in_shared_with_previous_run
  - openai-community/gpt2 batch=64: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2 batch=128: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2 batch=128: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2 batch=128: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2 batch=128: burn_in_shared_with_previous_run
  - openai-community/gpt2 batch=128: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2 batch=1: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2 batch=1: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2 batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2 batch=1: burn_in_shared_with_previous_run
  - openai-community/gpt2 batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2 batch=8: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2 batch=8: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2 batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2 batch=8: burn_in_shared_with_previous_run
  - openai-community/gpt2 batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2 batch=16: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2 batch=16: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2 batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2 batch=16: burn_in_shared_with_previous_run
  - openai-community/gpt2 batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2 batch=32: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2 batch=32: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2 batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2 batch=32: burn_in_shared_with_previous_run
  - openai-community/gpt2 batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2 batch=64: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2 batch=64: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2 batch=64: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2 batch=64: burn_in_shared_with_previous_run
  - openai-community/gpt2 batch=64: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2 batch=128: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2 batch=128: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2 batch=128: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2 batch=128: burn_in_shared_with_previous_run
  - openai-community/gpt2 batch=128: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2 batch=1: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2 batch=1: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2 batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2 batch=1: burn_in_shared_with_previous_run
  - openai-community/gpt2 batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2 batch=8: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2 batch=8: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2 batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2 batch=8: burn_in_shared_with_previous_run
  - openai-community/gpt2 batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2 batch=16: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2 batch=16: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2 batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2 batch=16: burn_in_shared_with_previous_run
  - openai-community/gpt2 batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2 batch=32: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2 batch=32: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2 batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2 batch=32: burn_in_shared_with_previous_run
  - openai-community/gpt2 batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2 batch=64: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2 batch=64: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2 batch=64: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2 batch=64: burn_in_shared_with_previous_run
  - openai-community/gpt2 batch=64: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2 batch=128: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2 batch=128: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2 batch=128: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2 batch=128: burn_in_shared_with_previous_run
  - openai-community/gpt2 batch=128: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2 batch=1: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2 batch=1: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2 batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2 batch=1: burn_in_shared_with_previous_run
  - openai-community/gpt2 batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2 batch=8: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2 batch=8: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2 batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2 batch=8: burn_in_shared_with_previous_run
  - openai-community/gpt2 batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2 batch=16: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2 batch=16: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2 batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2 batch=16: burn_in_shared_with_previous_run
  - openai-community/gpt2 batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2 batch=32: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2 batch=32: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2 batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2 batch=32: burn_in_shared_with_previous_run
  - openai-community/gpt2 batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2 batch=64: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2 batch=64: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2 batch=64: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2 batch=64: burn_in_shared_with_previous_run
  - openai-community/gpt2 batch=64: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2 batch=128: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2 batch=128: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2 batch=128: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2 batch=128: burn_in_shared_with_previous_run
  - openai-community/gpt2 batch=128: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-medium batch=1: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2-medium batch=1: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2-medium batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-medium batch=1: burn_in_shared_with_previous_run
  - openai-community/gpt2-medium batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-medium batch=8: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2-medium batch=8: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2-medium batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-medium batch=8: burn_in_shared_with_previous_run
  - openai-community/gpt2-medium batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-medium batch=16: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2-medium batch=16: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2-medium batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-medium batch=16: burn_in_shared_with_previous_run
  - openai-community/gpt2-medium batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-medium batch=32: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2-medium batch=32: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2-medium batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-medium batch=32: burn_in_shared_with_previous_run
  - openai-community/gpt2-medium batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-medium batch=64: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2-medium batch=64: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2-medium batch=64: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-medium batch=64: burn_in_shared_with_previous_run
  - openai-community/gpt2-medium batch=64: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-medium batch=128: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2-medium batch=128: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2-medium batch=128: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-medium batch=128: burn_in_shared_with_previous_run
  - openai-community/gpt2-medium batch=128: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-medium batch=1: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2-medium batch=1: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2-medium batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-medium batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-medium batch=8: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2-medium batch=8: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2-medium batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-medium batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-medium batch=16: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2-medium batch=16: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2-medium batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-medium batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-medium batch=32: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2-medium batch=32: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2-medium batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-medium batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-medium batch=64: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2-medium batch=64: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2-medium batch=64: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-medium batch=64: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-medium batch=128: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2-medium batch=128: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2-medium batch=128: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-medium batch=128: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-medium batch=1: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2-medium batch=1: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2-medium batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-medium batch=1: burn_in_shared_with_previous_run
  - openai-community/gpt2-medium batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-medium batch=8: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2-medium batch=8: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2-medium batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-medium batch=8: burn_in_shared_with_previous_run
  - openai-community/gpt2-medium batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-medium batch=16: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2-medium batch=16: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2-medium batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-medium batch=16: burn_in_shared_with_previous_run
  - openai-community/gpt2-medium batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-medium batch=32: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2-medium batch=32: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2-medium batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-medium batch=32: burn_in_shared_with_previous_run
  - openai-community/gpt2-medium batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-medium batch=64: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2-medium batch=64: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2-medium batch=64: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-medium batch=64: burn_in_shared_with_previous_run
  - openai-community/gpt2-medium batch=64: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-medium batch=128: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2-medium batch=128: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2-medium batch=128: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-medium batch=128: burn_in_shared_with_previous_run
  - openai-community/gpt2-medium batch=128: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-medium batch=1: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2-medium batch=1: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2-medium batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-medium batch=1: burn_in_shared_with_previous_run
  - openai-community/gpt2-medium batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-medium batch=8: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2-medium batch=8: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2-medium batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-medium batch=8: burn_in_shared_with_previous_run
  - openai-community/gpt2-medium batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-medium batch=16: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2-medium batch=16: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2-medium batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-medium batch=16: burn_in_shared_with_previous_run
  - openai-community/gpt2-medium batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-medium batch=32: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2-medium batch=32: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2-medium batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-medium batch=32: burn_in_shared_with_previous_run
  - openai-community/gpt2-medium batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-medium batch=64: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2-medium batch=64: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2-medium batch=64: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-medium batch=64: burn_in_shared_with_previous_run
  - openai-community/gpt2-medium batch=64: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-medium batch=128: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2-medium batch=128: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2-medium batch=128: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-medium batch=128: burn_in_shared_with_previous_run
  - openai-community/gpt2-medium batch=128: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-medium batch=1: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2-medium batch=1: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2-medium batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-medium batch=1: burn_in_shared_with_previous_run
  - openai-community/gpt2-medium batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-medium batch=8: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2-medium batch=8: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2-medium batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-medium batch=8: burn_in_shared_with_previous_run
  - openai-community/gpt2-medium batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-medium batch=16: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2-medium batch=16: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2-medium batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-medium batch=16: burn_in_shared_with_previous_run
  - openai-community/gpt2-medium batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-medium batch=32: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2-medium batch=32: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2-medium batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-medium batch=32: burn_in_shared_with_previous_run
  - openai-community/gpt2-medium batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-medium batch=64: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2-medium batch=64: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2-medium batch=64: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-medium batch=64: burn_in_shared_with_previous_run
  - openai-community/gpt2-medium batch=64: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-medium batch=128: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2-medium batch=128: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2-medium batch=128: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-medium batch=128: burn_in_shared_with_previous_run
  - openai-community/gpt2-medium batch=128: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-medium batch=1: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2-medium batch=1: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2-medium batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-medium batch=1: burn_in_shared_with_previous_run
  - openai-community/gpt2-medium batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-medium batch=8: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2-medium batch=8: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2-medium batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-medium batch=8: burn_in_shared_with_previous_run
  - openai-community/gpt2-medium batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-medium batch=16: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2-medium batch=16: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2-medium batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-medium batch=16: burn_in_shared_with_previous_run
  - openai-community/gpt2-medium batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-medium batch=32: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2-medium batch=32: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2-medium batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-medium batch=32: burn_in_shared_with_previous_run
  - openai-community/gpt2-medium batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-medium batch=64: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2-medium batch=64: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2-medium batch=64: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-medium batch=64: burn_in_shared_with_previous_run
  - openai-community/gpt2-medium batch=64: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-medium batch=128: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2-medium batch=128: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2-medium batch=128: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-medium batch=128: burn_in_shared_with_previous_run
  - openai-community/gpt2-medium batch=128: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-medium batch=1: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2-medium batch=1: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2-medium batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-medium batch=1: burn_in_shared_with_previous_run
  - openai-community/gpt2-medium batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-medium batch=8: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2-medium batch=8: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2-medium batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-medium batch=8: burn_in_shared_with_previous_run
  - openai-community/gpt2-medium batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-medium batch=16: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2-medium batch=16: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2-medium batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-medium batch=16: burn_in_shared_with_previous_run
  - openai-community/gpt2-medium batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-medium batch=32: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2-medium batch=32: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2-medium batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-medium batch=32: burn_in_shared_with_previous_run
  - openai-community/gpt2-medium batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-medium batch=64: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2-medium batch=64: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2-medium batch=64: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-medium batch=64: burn_in_shared_with_previous_run
  - openai-community/gpt2-medium batch=64: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-medium batch=128: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2-medium batch=128: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2-medium batch=128: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-medium batch=128: burn_in_shared_with_previous_run
  - openai-community/gpt2-medium batch=128: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-medium batch=1: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2-medium batch=1: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2-medium batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-medium batch=1: burn_in_shared_with_previous_run
  - openai-community/gpt2-medium batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-medium batch=8: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2-medium batch=8: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2-medium batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-medium batch=8: burn_in_shared_with_previous_run
  - openai-community/gpt2-medium batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-medium batch=16: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2-medium batch=16: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2-medium batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-medium batch=16: burn_in_shared_with_previous_run
  - openai-community/gpt2-medium batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-medium batch=32: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2-medium batch=32: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2-medium batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-medium batch=32: burn_in_shared_with_previous_run
  - openai-community/gpt2-medium batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-medium batch=64: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2-medium batch=64: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2-medium batch=64: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-medium batch=64: burn_in_shared_with_previous_run
  - openai-community/gpt2-medium batch=64: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-medium batch=128: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2-medium batch=128: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2-medium batch=128: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-medium batch=128: burn_in_shared_with_previous_run
  - openai-community/gpt2-medium batch=128: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-medium batch=1: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2-medium batch=1: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2-medium batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-medium batch=1: burn_in_shared_with_previous_run
  - openai-community/gpt2-medium batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-medium batch=8: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2-medium batch=8: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2-medium batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-medium batch=8: burn_in_shared_with_previous_run
  - openai-community/gpt2-medium batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-medium batch=16: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2-medium batch=16: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2-medium batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-medium batch=16: burn_in_shared_with_previous_run
  - openai-community/gpt2-medium batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-medium batch=32: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2-medium batch=32: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2-medium batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-medium batch=32: burn_in_shared_with_previous_run
  - openai-community/gpt2-medium batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-medium batch=64: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2-medium batch=64: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2-medium batch=64: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-medium batch=64: burn_in_shared_with_previous_run
  - openai-community/gpt2-medium batch=64: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-medium batch=128: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2-medium batch=128: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2-medium batch=128: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-medium batch=128: burn_in_shared_with_previous_run
  - openai-community/gpt2-medium batch=128: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-xl batch=1: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2-xl batch=1: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2-xl batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-xl batch=1: burn_in_shared_with_previous_run
  - openai-community/gpt2-xl batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-xl batch=8: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2-xl batch=8: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2-xl batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-xl batch=8: burn_in_shared_with_previous_run
  - openai-community/gpt2-xl batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-xl batch=16: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2-xl batch=16: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2-xl batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-xl batch=16: burn_in_shared_with_previous_run
  - openai-community/gpt2-xl batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-xl batch=32: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2-xl batch=32: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2-xl batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-xl batch=32: burn_in_shared_with_previous_run
  - openai-community/gpt2-xl batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-xl batch=64: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2-xl batch=64: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2-xl batch=64: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-xl batch=64: burn_in_shared_with_previous_run
  - openai-community/gpt2-xl batch=64: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-xl batch=128: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2-xl batch=128: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2-xl batch=128: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-xl batch=128: burn_in_shared_with_previous_run
  - openai-community/gpt2-xl batch=128: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-xl batch=1: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2-xl batch=1: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2-xl batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-xl batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-xl batch=8: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2-xl batch=8: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2-xl batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-xl batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-xl batch=16: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2-xl batch=16: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2-xl batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-xl batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-xl batch=32: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2-xl batch=32: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2-xl batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-xl batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-xl batch=64: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2-xl batch=64: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2-xl batch=64: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-xl batch=64: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-xl batch=128: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2-xl batch=128: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2-xl batch=128: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-xl batch=128: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-xl batch=1: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2-xl batch=1: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2-xl batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-xl batch=1: burn_in_shared_with_previous_run
  - openai-community/gpt2-xl batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-xl batch=8: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2-xl batch=8: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2-xl batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-xl batch=8: burn_in_shared_with_previous_run
  - openai-community/gpt2-xl batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-xl batch=16: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2-xl batch=16: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2-xl batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-xl batch=16: burn_in_shared_with_previous_run
  - openai-community/gpt2-xl batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-xl batch=32: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2-xl batch=32: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2-xl batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-xl batch=32: burn_in_shared_with_previous_run
  - openai-community/gpt2-xl batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-xl batch=64: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2-xl batch=64: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2-xl batch=64: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-xl batch=64: burn_in_shared_with_previous_run
  - openai-community/gpt2-xl batch=64: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-xl batch=128: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2-xl batch=128: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2-xl batch=128: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-xl batch=128: burn_in_shared_with_previous_run
  - openai-community/gpt2-xl batch=128: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-xl batch=1: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2-xl batch=1: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2-xl batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-xl batch=1: burn_in_shared_with_previous_run
  - openai-community/gpt2-xl batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-xl batch=8: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2-xl batch=8: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2-xl batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-xl batch=8: burn_in_shared_with_previous_run
  - openai-community/gpt2-xl batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-xl batch=16: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2-xl batch=16: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2-xl batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-xl batch=16: burn_in_shared_with_previous_run
  - openai-community/gpt2-xl batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-xl batch=32: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2-xl batch=32: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2-xl batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-xl batch=32: burn_in_shared_with_previous_run
  - openai-community/gpt2-xl batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-xl batch=64: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2-xl batch=64: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2-xl batch=64: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-xl batch=64: burn_in_shared_with_previous_run
  - openai-community/gpt2-xl batch=64: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-xl batch=128: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2-xl batch=128: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2-xl batch=128: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-xl batch=128: burn_in_shared_with_previous_run
  - openai-community/gpt2-xl batch=128: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-xl batch=1: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2-xl batch=1: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2-xl batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-xl batch=1: burn_in_shared_with_previous_run
  - openai-community/gpt2-xl batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-xl batch=8: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2-xl batch=8: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2-xl batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-xl batch=8: burn_in_shared_with_previous_run
  - openai-community/gpt2-xl batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-xl batch=16: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2-xl batch=16: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2-xl batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-xl batch=16: burn_in_shared_with_previous_run
  - openai-community/gpt2-xl batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-xl batch=32: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2-xl batch=32: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2-xl batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-xl batch=32: burn_in_shared_with_previous_run
  - openai-community/gpt2-xl batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-xl batch=64: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2-xl batch=64: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2-xl batch=64: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-xl batch=64: burn_in_shared_with_previous_run
  - openai-community/gpt2-xl batch=64: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-xl batch=128: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2-xl batch=128: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2-xl batch=128: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-xl batch=128: burn_in_shared_with_previous_run
  - openai-community/gpt2-xl batch=128: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-xl batch=1: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2-xl batch=1: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2-xl batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-xl batch=1: burn_in_shared_with_previous_run
  - openai-community/gpt2-xl batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-xl batch=8: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2-xl batch=8: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2-xl batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-xl batch=8: burn_in_shared_with_previous_run
  - openai-community/gpt2-xl batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-xl batch=16: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2-xl batch=16: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2-xl batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-xl batch=16: burn_in_shared_with_previous_run
  - openai-community/gpt2-xl batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-xl batch=32: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2-xl batch=32: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2-xl batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-xl batch=32: burn_in_shared_with_previous_run
  - openai-community/gpt2-xl batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-xl batch=64: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2-xl batch=64: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2-xl batch=64: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-xl batch=64: burn_in_shared_with_previous_run
  - openai-community/gpt2-xl batch=64: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-xl batch=128: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2-xl batch=128: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2-xl batch=128: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-xl batch=128: burn_in_shared_with_previous_run
  - openai-community/gpt2-xl batch=128: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-xl batch=1: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2-xl batch=1: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2-xl batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-xl batch=1: burn_in_shared_with_previous_run
  - openai-community/gpt2-xl batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-xl batch=8: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2-xl batch=8: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2-xl batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-xl batch=8: burn_in_shared_with_previous_run
  - openai-community/gpt2-xl batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-xl batch=16: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2-xl batch=16: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2-xl batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-xl batch=16: burn_in_shared_with_previous_run
  - openai-community/gpt2-xl batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-xl batch=32: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2-xl batch=32: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2-xl batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-xl batch=32: burn_in_shared_with_previous_run
  - openai-community/gpt2-xl batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-xl batch=64: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2-xl batch=64: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2-xl batch=64: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-xl batch=64: burn_in_shared_with_previous_run
  - openai-community/gpt2-xl batch=64: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-xl batch=128: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2-xl batch=128: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2-xl batch=128: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-xl batch=128: burn_in_shared_with_previous_run
  - openai-community/gpt2-xl batch=128: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-xl batch=1: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2-xl batch=1: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2-xl batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-xl batch=1: burn_in_shared_with_previous_run
  - openai-community/gpt2-xl batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-xl batch=8: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2-xl batch=8: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2-xl batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-xl batch=8: burn_in_shared_with_previous_run
  - openai-community/gpt2-xl batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-xl batch=16: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2-xl batch=16: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2-xl batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-xl batch=16: burn_in_shared_with_previous_run
  - openai-community/gpt2-xl batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-xl batch=32: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2-xl batch=32: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2-xl batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-xl batch=32: burn_in_shared_with_previous_run
  - openai-community/gpt2-xl batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-xl batch=64: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2-xl batch=64: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2-xl batch=64: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-xl batch=64: burn_in_shared_with_previous_run
  - openai-community/gpt2-xl batch=64: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-xl batch=128: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2-xl batch=128: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2-xl batch=128: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-xl batch=128: burn_in_shared_with_previous_run
  - openai-community/gpt2-xl batch=128: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-xl batch=1: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2-xl batch=1: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2-xl batch=1: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-xl batch=1: burn_in_shared_with_previous_run
  - openai-community/gpt2-xl batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-xl batch=8: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2-xl batch=8: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2-xl batch=8: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-xl batch=8: burn_in_shared_with_previous_run
  - openai-community/gpt2-xl batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-xl batch=16: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2-xl batch=16: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2-xl batch=16: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-xl batch=16: burn_in_shared_with_previous_run
  - openai-community/gpt2-xl batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-xl batch=32: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2-xl batch=32: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2-xl batch=32: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-xl batch=32: burn_in_shared_with_previous_run
  - openai-community/gpt2-xl batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-xl batch=64: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2-xl batch=64: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2-xl batch=64: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-xl batch=64: burn_in_shared_with_previous_run
  - openai-community/gpt2-xl batch=64: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-xl batch=128: env_pin_mismatch:torch=2.7.1(pin 2.6.0)
  - openai-community/gpt2-xl batch=128: env_pin_mismatch:torch_cuda_build=cu128(pin cu124)
  - openai-community/gpt2-xl batch=128: thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c 85 를 검증하지 못했다(참고: fallback_table 값 87℃). GPU 자체의 하드웨어 보호는 별개로 동작한다
  - openai-community/gpt2-xl batch=128: burn_in_shared_with_previous_run
  - openai-community/gpt2-xl batch=128: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
- OOM이 난 배치: 없음
- 예측 실패한 배치: ['google/mobilenet_v2_1.0_224 batch=1 (NotImplementedError: Model MobileNetV2ForImageClassification is not supported yet, supported models: AlbertForMaskedLM, AlbertForMultipleChoice, AlbertForPreTraining, AlbertForQuestionAnswering, AlbertForSequenceClassification, AlbertForTokenClassification, AlbertModel, AltCLIPModel, AltCLIPTextModel, AltCLIPVisionModel, BartForCausalLM, BartForConditionalGeneration, BartForQuestionAnswering, BartForSequenceClassification, BartModel, BertForMaskedLM, BertForMultipleChoice, BertForNextSentencePrediction, BertForPreTraining, BertForQuestionAnswering, BertForSequenceClassification, BertForTokenClassification, BertLMHeadModel, BertModel, BlenderbotForCausalLM, BlenderbotForConditionalGeneration, BlenderbotModel, BlenderbotSmallForCausalLM, BlenderbotSmallForConditionalGeneration, BlenderbotSmallModel, BloomForCausalLM, BloomForQuestionAnswering, BloomForSequenceClassification, BloomForTokenClassification, BloomModel, CLIPForImageClassification, CLIPModel, CLIPTextModel, CLIPTextModelWithProjection, CLIPVisionModel, CLIPVisionModelWithProjection, CohereForCausalLM, CohereModel, ConvNextBackbone, ConvNextForImageClassification, ConvNextModel, DebertaForMaskedLM, DebertaForQuestionAnswering, DebertaForSequenceClassification, DebertaForTokenClassification, DebertaModel, DebertaV2ForMaskedLM, DebertaV2ForMultipleChoice, DebertaV2ForQuestionAnswering, DebertaV2ForSequenceClassification, DebertaV2ForTokenClassification, DebertaV2Model, Dinov2Backbone, Dinov2ForImageClassification, Dinov2Model, DistilBertForMaskedLM, DistilBertForMultipleChoice, DistilBertForQuestionAnswering, DistilBertForSequenceClassification, DistilBertForTokenClassification, DistilBertModel, DonutSwinModel, ElectraForCausalLM, ElectraForMaskedLM, ElectraForMultipleChoice, ElectraForPreTraining, ElectraForQuestionAnswering, ElectraForSequenceClassification, ElectraForTokenClassification, ElectraModel, GPT2DoubleHeadsModel, GPT2ForQuestionAnswering, GPT2ForSequenceClassification, GPT2ForTokenClassification, GPT2LMHeadModel, GPT2Model, GPTJForCausalLM, GPTJForQuestionAnswering, GPTJForSequenceClassification, GPTJModel, GPTNeoForCausalLM, GPTNeoForQuestionAnswering, GPTNeoForSequenceClassification, GPTNeoForTokenClassification, GPTNeoModel, GitVisionModel, HieraBackbone, HieraForImageClassification, HieraForPreTraining, HieraModel, HubertForCTC, HubertForSequenceClassification, HubertModel, LayoutLMForMaskedLM, LayoutLMForQuestionAnswering, LayoutLMForSequenceClassification, LayoutLMForTokenClassification, LayoutLMModel, LlamaForCausalLM, LlamaForQuestionAnswering, LlamaForSequenceClassification, LlamaForTokenClassification, LlamaModel, LxmertForPreTraining, LxmertForQuestionAnswering, LxmertModel, M2M100ForConditionalGeneration, M2M100Model, MBartForCausalLM, MBartForConditionalGeneration, MBartForQuestionAnswering, MBartForSequenceClassification, MBartModel, MT5ForConditionalGeneration, MT5ForQuestionAnswering, MT5ForSequenceClassification, MT5ForTokenClassification, MT5Model, MarianForCausalLM, MarianMTModel, MarianModel, MegatronBertForCausalLM, MegatronBertForMaskedLM, MegatronBertForMultipleChoice, MegatronBertForNextSentencePrediction, MegatronBertForPreTraining, MegatronBertForQuestionAnswering, MegatronBertForSequenceClassification, MegatronBertForTokenClassification, MegatronBertModel, MistralForCausalLM, MistralForSequenceClassification, MistralForTokenClassification, MistralModel, MixtralForCausalLM, MixtralForSequenceClassification, MixtralForTokenClassification, MixtralModel, MobileBertForMaskedLM, MobileBertForMultipleChoice, MobileBertForNextSentencePrediction, MobileBertForPreTraining, MobileBertForQuestionAnswering, MobileBertForSequenceClassification, MobileBertForTokenClassification, MobileBertModel, NezhaForMaskedLM, NezhaForMultipleChoice, NezhaForNextSentencePrediction, NezhaForPreTraining, NezhaForQuestionAnswering, NezhaForSequenceClassification, NezhaForTokenClassification, NezhaModel, OPTForCausalLM, OPTForQuestionAnswering, OPTForSequenceClassification, OPTModel, PLBartForCausalLM, PLBartForConditionalGeneration, PLBartForSequenceClassification, PLBartModel, PeftModelForCausalLM, PeftModelForSeq2SeqLM, PegasusForCausalLM, PegasusForConditionalGeneration, PegasusModel, Qwen2ForCausalLM, Qwen2ForSequenceClassification, Qwen2ForTokenClassification, Qwen2Model, Qwen2MoeForCausalLM, Qwen2MoeForSequenceClassification, Qwen2MoeForTokenClassification, Qwen2MoeModel, ResNetBackbone, ResNetForImageClassification, ResNetModel, RobertaForCausalLM, RobertaForMaskedLM, RobertaForMultipleChoice, RobertaForQuestionAnswering, RobertaForSequenceClassification, RobertaForTokenClassification, RobertaModel, SegformerForImageClassification, SegformerForSemanticSegmentation, SegformerModel, Speech2Text2Decoder, Speech2Text2ForCausalLM, Speech2TextForConditionalGeneration, Speech2TextModel, SwinBackbone, SwinForImageClassification, SwinForMaskedImageModeling, SwinModel, T5ForConditionalGeneration, T5ForQuestionAnswering, T5ForSequenceClassification, T5ForTokenClassification, T5Model, TrOCRDecoder, TrOCRForCausalLM, ViTForImageClassification, ViTForMaskedImageModeling, ViTModel, Wav2Vec2ForCTC, Wav2Vec2ForMaskedLM, Wav2Vec2ForPreTraining, Wav2Vec2ForSequenceClassification, Wav2Vec2Model, XGLMForCausalLM, XGLMModel)', 'google/mobilenet_v2_1.0_224 batch=8 (NotImplementedError: Model MobileNetV2ForImageClassification is not supported yet, supported models: AlbertForMaskedLM, AlbertForMultipleChoice, AlbertForPreTraining, AlbertForQuestionAnswering, AlbertForSequenceClassification, AlbertForTokenClassification, AlbertModel, AltCLIPModel, AltCLIPTextModel, AltCLIPVisionModel, BartForCausalLM, BartForConditionalGeneration, BartForQuestionAnswering, BartForSequenceClassification, BartModel, BertForMaskedLM, BertForMultipleChoice, BertForNextSentencePrediction, BertForPreTraining, BertForQuestionAnswering, BertForSequenceClassification, BertForTokenClassification, BertLMHeadModel, BertModel, BlenderbotForCausalLM, BlenderbotForConditionalGeneration, BlenderbotModel, BlenderbotSmallForCausalLM, BlenderbotSmallForConditionalGeneration, BlenderbotSmallModel, BloomForCausalLM, BloomForQuestionAnswering, BloomForSequenceClassification, BloomForTokenClassification, BloomModel, CLIPForImageClassification, CLIPModel, CLIPTextModel, CLIPTextModelWithProjection, CLIPVisionModel, CLIPVisionModelWithProjection, CohereForCausalLM, CohereModel, ConvNextBackbone, ConvNextForImageClassification, ConvNextModel, DebertaForMaskedLM, DebertaForQuestionAnswering, DebertaForSequenceClassification, DebertaForTokenClassification, DebertaModel, DebertaV2ForMaskedLM, DebertaV2ForMultipleChoice, DebertaV2ForQuestionAnswering, DebertaV2ForSequenceClassification, DebertaV2ForTokenClassification, DebertaV2Model, Dinov2Backbone, Dinov2ForImageClassification, Dinov2Model, DistilBertForMaskedLM, DistilBertForMultipleChoice, DistilBertForQuestionAnswering, DistilBertForSequenceClassification, DistilBertForTokenClassification, DistilBertModel, DonutSwinModel, ElectraForCausalLM, ElectraForMaskedLM, ElectraForMultipleChoice, ElectraForPreTraining, ElectraForQuestionAnswering, ElectraForSequenceClassification, ElectraForTokenClassification, ElectraModel, GPT2DoubleHeadsModel, GPT2ForQuestionAnswering, GPT2ForSequenceClassification, GPT2ForTokenClassification, GPT2LMHeadModel, GPT2Model, GPTJForCausalLM, GPTJForQuestionAnswering, GPTJForSequenceClassification, GPTJModel, GPTNeoForCausalLM, GPTNeoForQuestionAnswering, GPTNeoForSequenceClassification, GPTNeoForTokenClassification, GPTNeoModel, GitVisionModel, HieraBackbone, HieraForImageClassification, HieraForPreTraining, HieraModel, HubertForCTC, HubertForSequenceClassification, HubertModel, LayoutLMForMaskedLM, LayoutLMForQuestionAnswering, LayoutLMForSequenceClassification, LayoutLMForTokenClassification, LayoutLMModel, LlamaForCausalLM, LlamaForQuestionAnswering, LlamaForSequenceClassification, LlamaForTokenClassification, LlamaModel, LxmertForPreTraining, LxmertForQuestionAnswering, LxmertModel, M2M100ForConditionalGeneration, M2M100Model, MBartForCausalLM, MBartForConditionalGeneration, MBartForQuestionAnswering, MBartForSequenceClassification, MBartModel, MT5ForConditionalGeneration, MT5ForQuestionAnswering, MT5ForSequenceClassification, MT5ForTokenClassification, MT5Model, MarianForCausalLM, MarianMTModel, MarianModel, MegatronBertForCausalLM, MegatronBertForMaskedLM, MegatronBertForMultipleChoice, MegatronBertForNextSentencePrediction, MegatronBertForPreTraining, MegatronBertForQuestionAnswering, MegatronBertForSequenceClassification, MegatronBertForTokenClassification, MegatronBertModel, MistralForCausalLM, MistralForSequenceClassification, MistralForTokenClassification, MistralModel, MixtralForCausalLM, MixtralForSequenceClassification, MixtralForTokenClassification, MixtralModel, MobileBertForMaskedLM, MobileBertForMultipleChoice, MobileBertForNextSentencePrediction, MobileBertForPreTraining, MobileBertForQuestionAnswering, MobileBertForSequenceClassification, MobileBertForTokenClassification, MobileBertModel, NezhaForMaskedLM, NezhaForMultipleChoice, NezhaForNextSentencePrediction, NezhaForPreTraining, NezhaForQuestionAnswering, NezhaForSequenceClassification, NezhaForTokenClassification, NezhaModel, OPTForCausalLM, OPTForQuestionAnswering, OPTForSequenceClassification, OPTModel, PLBartForCausalLM, PLBartForConditionalGeneration, PLBartForSequenceClassification, PLBartModel, PeftModelForCausalLM, PeftModelForSeq2SeqLM, PegasusForCausalLM, PegasusForConditionalGeneration, PegasusModel, Qwen2ForCausalLM, Qwen2ForSequenceClassification, Qwen2ForTokenClassification, Qwen2Model, Qwen2MoeForCausalLM, Qwen2MoeForSequenceClassification, Qwen2MoeForTokenClassification, Qwen2MoeModel, ResNetBackbone, ResNetForImageClassification, ResNetModel, RobertaForCausalLM, RobertaForMaskedLM, RobertaForMultipleChoice, RobertaForQuestionAnswering, RobertaForSequenceClassification, RobertaForTokenClassification, RobertaModel, SegformerForImageClassification, SegformerForSemanticSegmentation, SegformerModel, Speech2Text2Decoder, Speech2Text2ForCausalLM, Speech2TextForConditionalGeneration, Speech2TextModel, SwinBackbone, SwinForImageClassification, SwinForMaskedImageModeling, SwinModel, T5ForConditionalGeneration, T5ForQuestionAnswering, T5ForSequenceClassification, T5ForTokenClassification, T5Model, TrOCRDecoder, TrOCRForCausalLM, ViTForImageClassification, ViTForMaskedImageModeling, ViTModel, Wav2Vec2ForCTC, Wav2Vec2ForMaskedLM, Wav2Vec2ForPreTraining, Wav2Vec2ForSequenceClassification, Wav2Vec2Model, XGLMForCausalLM, XGLMModel)', 'google/mobilenet_v2_1.0_224 batch=16 (NotImplementedError: Model MobileNetV2ForImageClassification is not supported yet, supported models: AlbertForMaskedLM, AlbertForMultipleChoice, AlbertForPreTraining, AlbertForQuestionAnswering, AlbertForSequenceClassification, AlbertForTokenClassification, AlbertModel, AltCLIPModel, AltCLIPTextModel, AltCLIPVisionModel, BartForCausalLM, BartForConditionalGeneration, BartForQuestionAnswering, BartForSequenceClassification, BartModel, BertForMaskedLM, BertForMultipleChoice, BertForNextSentencePrediction, BertForPreTraining, BertForQuestionAnswering, BertForSequenceClassification, BertForTokenClassification, BertLMHeadModel, BertModel, BlenderbotForCausalLM, BlenderbotForConditionalGeneration, BlenderbotModel, BlenderbotSmallForCausalLM, BlenderbotSmallForConditionalGeneration, BlenderbotSmallModel, BloomForCausalLM, BloomForQuestionAnswering, BloomForSequenceClassification, BloomForTokenClassification, BloomModel, CLIPForImageClassification, CLIPModel, CLIPTextModel, CLIPTextModelWithProjection, CLIPVisionModel, CLIPVisionModelWithProjection, CohereForCausalLM, CohereModel, ConvNextBackbone, ConvNextForImageClassification, ConvNextModel, DebertaForMaskedLM, DebertaForQuestionAnswering, DebertaForSequenceClassification, DebertaForTokenClassification, DebertaModel, DebertaV2ForMaskedLM, DebertaV2ForMultipleChoice, DebertaV2ForQuestionAnswering, DebertaV2ForSequenceClassification, DebertaV2ForTokenClassification, DebertaV2Model, Dinov2Backbone, Dinov2ForImageClassification, Dinov2Model, DistilBertForMaskedLM, DistilBertForMultipleChoice, DistilBertForQuestionAnswering, DistilBertForSequenceClassification, DistilBertForTokenClassification, DistilBertModel, DonutSwinModel, ElectraForCausalLM, ElectraForMaskedLM, ElectraForMultipleChoice, ElectraForPreTraining, ElectraForQuestionAnswering, ElectraForSequenceClassification, ElectraForTokenClassification, ElectraModel, GPT2DoubleHeadsModel, GPT2ForQuestionAnswering, GPT2ForSequenceClassification, GPT2ForTokenClassification, GPT2LMHeadModel, GPT2Model, GPTJForCausalLM, GPTJForQuestionAnswering, GPTJForSequenceClassification, GPTJModel, GPTNeoForCausalLM, GPTNeoForQuestionAnswering, GPTNeoForSequenceClassification, GPTNeoForTokenClassification, GPTNeoModel, GitVisionModel, HieraBackbone, HieraForImageClassification, HieraForPreTraining, HieraModel, HubertForCTC, HubertForSequenceClassification, HubertModel, LayoutLMForMaskedLM, LayoutLMForQuestionAnswering, LayoutLMForSequenceClassification, LayoutLMForTokenClassification, LayoutLMModel, LlamaForCausalLM, LlamaForQuestionAnswering, LlamaForSequenceClassification, LlamaForTokenClassification, LlamaModel, LxmertForPreTraining, LxmertForQuestionAnswering, LxmertModel, M2M100ForConditionalGeneration, M2M100Model, MBartForCausalLM, MBartForConditionalGeneration, MBartForQuestionAnswering, MBartForSequenceClassification, MBartModel, MT5ForConditionalGeneration, MT5ForQuestionAnswering, MT5ForSequenceClassification, MT5ForTokenClassification, MT5Model, MarianForCausalLM, MarianMTModel, MarianModel, MegatronBertForCausalLM, MegatronBertForMaskedLM, MegatronBertForMultipleChoice, MegatronBertForNextSentencePrediction, MegatronBertForPreTraining, MegatronBertForQuestionAnswering, MegatronBertForSequenceClassification, MegatronBertForTokenClassification, MegatronBertModel, MistralForCausalLM, MistralForSequenceClassification, MistralForTokenClassification, MistralModel, MixtralForCausalLM, MixtralForSequenceClassification, MixtralForTokenClassification, MixtralModel, MobileBertForMaskedLM, MobileBertForMultipleChoice, MobileBertForNextSentencePrediction, MobileBertForPreTraining, MobileBertForQuestionAnswering, MobileBertForSequenceClassification, MobileBertForTokenClassification, MobileBertModel, NezhaForMaskedLM, NezhaForMultipleChoice, NezhaForNextSentencePrediction, NezhaForPreTraining, NezhaForQuestionAnswering, NezhaForSequenceClassification, NezhaForTokenClassification, NezhaModel, OPTForCausalLM, OPTForQuestionAnswering, OPTForSequenceClassification, OPTModel, PLBartForCausalLM, PLBartForConditionalGeneration, PLBartForSequenceClassification, PLBartModel, PeftModelForCausalLM, PeftModelForSeq2SeqLM, PegasusForCausalLM, PegasusForConditionalGeneration, PegasusModel, Qwen2ForCausalLM, Qwen2ForSequenceClassification, Qwen2ForTokenClassification, Qwen2Model, Qwen2MoeForCausalLM, Qwen2MoeForSequenceClassification, Qwen2MoeForTokenClassification, Qwen2MoeModel, ResNetBackbone, ResNetForImageClassification, ResNetModel, RobertaForCausalLM, RobertaForMaskedLM, RobertaForMultipleChoice, RobertaForQuestionAnswering, RobertaForSequenceClassification, RobertaForTokenClassification, RobertaModel, SegformerForImageClassification, SegformerForSemanticSegmentation, SegformerModel, Speech2Text2Decoder, Speech2Text2ForCausalLM, Speech2TextForConditionalGeneration, Speech2TextModel, SwinBackbone, SwinForImageClassification, SwinForMaskedImageModeling, SwinModel, T5ForConditionalGeneration, T5ForQuestionAnswering, T5ForSequenceClassification, T5ForTokenClassification, T5Model, TrOCRDecoder, TrOCRForCausalLM, ViTForImageClassification, ViTForMaskedImageModeling, ViTModel, Wav2Vec2ForCTC, Wav2Vec2ForMaskedLM, Wav2Vec2ForPreTraining, Wav2Vec2ForSequenceClassification, Wav2Vec2Model, XGLMForCausalLM, XGLMModel)', 'google/mobilenet_v2_1.0_224 batch=32 (NotImplementedError: Model MobileNetV2ForImageClassification is not supported yet, supported models: AlbertForMaskedLM, AlbertForMultipleChoice, AlbertForPreTraining, AlbertForQuestionAnswering, AlbertForSequenceClassification, AlbertForTokenClassification, AlbertModel, AltCLIPModel, AltCLIPTextModel, AltCLIPVisionModel, BartForCausalLM, BartForConditionalGeneration, BartForQuestionAnswering, BartForSequenceClassification, BartModel, BertForMaskedLM, BertForMultipleChoice, BertForNextSentencePrediction, BertForPreTraining, BertForQuestionAnswering, BertForSequenceClassification, BertForTokenClassification, BertLMHeadModel, BertModel, BlenderbotForCausalLM, BlenderbotForConditionalGeneration, BlenderbotModel, BlenderbotSmallForCausalLM, BlenderbotSmallForConditionalGeneration, BlenderbotSmallModel, BloomForCausalLM, BloomForQuestionAnswering, BloomForSequenceClassification, BloomForTokenClassification, BloomModel, CLIPForImageClassification, CLIPModel, CLIPTextModel, CLIPTextModelWithProjection, CLIPVisionModel, CLIPVisionModelWithProjection, CohereForCausalLM, CohereModel, ConvNextBackbone, ConvNextForImageClassification, ConvNextModel, DebertaForMaskedLM, DebertaForQuestionAnswering, DebertaForSequenceClassification, DebertaForTokenClassification, DebertaModel, DebertaV2ForMaskedLM, DebertaV2ForMultipleChoice, DebertaV2ForQuestionAnswering, DebertaV2ForSequenceClassification, DebertaV2ForTokenClassification, DebertaV2Model, Dinov2Backbone, Dinov2ForImageClassification, Dinov2Model, DistilBertForMaskedLM, DistilBertForMultipleChoice, DistilBertForQuestionAnswering, DistilBertForSequenceClassification, DistilBertForTokenClassification, DistilBertModel, DonutSwinModel, ElectraForCausalLM, ElectraForMaskedLM, ElectraForMultipleChoice, ElectraForPreTraining, ElectraForQuestionAnswering, ElectraForSequenceClassification, ElectraForTokenClassification, ElectraModel, GPT2DoubleHeadsModel, GPT2ForQuestionAnswering, GPT2ForSequenceClassification, GPT2ForTokenClassification, GPT2LMHeadModel, GPT2Model, GPTJForCausalLM, GPTJForQuestionAnswering, GPTJForSequenceClassification, GPTJModel, GPTNeoForCausalLM, GPTNeoForQuestionAnswering, GPTNeoForSequenceClassification, GPTNeoForTokenClassification, GPTNeoModel, GitVisionModel, HieraBackbone, HieraForImageClassification, HieraForPreTraining, HieraModel, HubertForCTC, HubertForSequenceClassification, HubertModel, LayoutLMForMaskedLM, LayoutLMForQuestionAnswering, LayoutLMForSequenceClassification, LayoutLMForTokenClassification, LayoutLMModel, LlamaForCausalLM, LlamaForQuestionAnswering, LlamaForSequenceClassification, LlamaForTokenClassification, LlamaModel, LxmertForPreTraining, LxmertForQuestionAnswering, LxmertModel, M2M100ForConditionalGeneration, M2M100Model, MBartForCausalLM, MBartForConditionalGeneration, MBartForQuestionAnswering, MBartForSequenceClassification, MBartModel, MT5ForConditionalGeneration, MT5ForQuestionAnswering, MT5ForSequenceClassification, MT5ForTokenClassification, MT5Model, MarianForCausalLM, MarianMTModel, MarianModel, MegatronBertForCausalLM, MegatronBertForMaskedLM, MegatronBertForMultipleChoice, MegatronBertForNextSentencePrediction, MegatronBertForPreTraining, MegatronBertForQuestionAnswering, MegatronBertForSequenceClassification, MegatronBertForTokenClassification, MegatronBertModel, MistralForCausalLM, MistralForSequenceClassification, MistralForTokenClassification, MistralModel, MixtralForCausalLM, MixtralForSequenceClassification, MixtralForTokenClassification, MixtralModel, MobileBertForMaskedLM, MobileBertForMultipleChoice, MobileBertForNextSentencePrediction, MobileBertForPreTraining, MobileBertForQuestionAnswering, MobileBertForSequenceClassification, MobileBertForTokenClassification, MobileBertModel, NezhaForMaskedLM, NezhaForMultipleChoice, NezhaForNextSentencePrediction, NezhaForPreTraining, NezhaForQuestionAnswering, NezhaForSequenceClassification, NezhaForTokenClassification, NezhaModel, OPTForCausalLM, OPTForQuestionAnswering, OPTForSequenceClassification, OPTModel, PLBartForCausalLM, PLBartForConditionalGeneration, PLBartForSequenceClassification, PLBartModel, PeftModelForCausalLM, PeftModelForSeq2SeqLM, PegasusForCausalLM, PegasusForConditionalGeneration, PegasusModel, Qwen2ForCausalLM, Qwen2ForSequenceClassification, Qwen2ForTokenClassification, Qwen2Model, Qwen2MoeForCausalLM, Qwen2MoeForSequenceClassification, Qwen2MoeForTokenClassification, Qwen2MoeModel, ResNetBackbone, ResNetForImageClassification, ResNetModel, RobertaForCausalLM, RobertaForMaskedLM, RobertaForMultipleChoice, RobertaForQuestionAnswering, RobertaForSequenceClassification, RobertaForTokenClassification, RobertaModel, SegformerForImageClassification, SegformerForSemanticSegmentation, SegformerModel, Speech2Text2Decoder, Speech2Text2ForCausalLM, Speech2TextForConditionalGeneration, Speech2TextModel, SwinBackbone, SwinForImageClassification, SwinForMaskedImageModeling, SwinModel, T5ForConditionalGeneration, T5ForQuestionAnswering, T5ForSequenceClassification, T5ForTokenClassification, T5Model, TrOCRDecoder, TrOCRForCausalLM, ViTForImageClassification, ViTForMaskedImageModeling, ViTModel, Wav2Vec2ForCTC, Wav2Vec2ForMaskedLM, Wav2Vec2ForPreTraining, Wav2Vec2ForSequenceClassification, Wav2Vec2Model, XGLMForCausalLM, XGLMModel)', 'google/mobilenet_v2_1.0_224 batch=64 (NotImplementedError: Model MobileNetV2ForImageClassification is not supported yet, supported models: AlbertForMaskedLM, AlbertForMultipleChoice, AlbertForPreTraining, AlbertForQuestionAnswering, AlbertForSequenceClassification, AlbertForTokenClassification, AlbertModel, AltCLIPModel, AltCLIPTextModel, AltCLIPVisionModel, BartForCausalLM, BartForConditionalGeneration, BartForQuestionAnswering, BartForSequenceClassification, BartModel, BertForMaskedLM, BertForMultipleChoice, BertForNextSentencePrediction, BertForPreTraining, BertForQuestionAnswering, BertForSequenceClassification, BertForTokenClassification, BertLMHeadModel, BertModel, BlenderbotForCausalLM, BlenderbotForConditionalGeneration, BlenderbotModel, BlenderbotSmallForCausalLM, BlenderbotSmallForConditionalGeneration, BlenderbotSmallModel, BloomForCausalLM, BloomForQuestionAnswering, BloomForSequenceClassification, BloomForTokenClassification, BloomModel, CLIPForImageClassification, CLIPModel, CLIPTextModel, CLIPTextModelWithProjection, CLIPVisionModel, CLIPVisionModelWithProjection, CohereForCausalLM, CohereModel, ConvNextBackbone, ConvNextForImageClassification, ConvNextModel, DebertaForMaskedLM, DebertaForQuestionAnswering, DebertaForSequenceClassification, DebertaForTokenClassification, DebertaModel, DebertaV2ForMaskedLM, DebertaV2ForMultipleChoice, DebertaV2ForQuestionAnswering, DebertaV2ForSequenceClassification, DebertaV2ForTokenClassification, DebertaV2Model, Dinov2Backbone, Dinov2ForImageClassification, Dinov2Model, DistilBertForMaskedLM, DistilBertForMultipleChoice, DistilBertForQuestionAnswering, DistilBertForSequenceClassification, DistilBertForTokenClassification, DistilBertModel, DonutSwinModel, ElectraForCausalLM, ElectraForMaskedLM, ElectraForMultipleChoice, ElectraForPreTraining, ElectraForQuestionAnswering, ElectraForSequenceClassification, ElectraForTokenClassification, ElectraModel, GPT2DoubleHeadsModel, GPT2ForQuestionAnswering, GPT2ForSequenceClassification, GPT2ForTokenClassification, GPT2LMHeadModel, GPT2Model, GPTJForCausalLM, GPTJForQuestionAnswering, GPTJForSequenceClassification, GPTJModel, GPTNeoForCausalLM, GPTNeoForQuestionAnswering, GPTNeoForSequenceClassification, GPTNeoForTokenClassification, GPTNeoModel, GitVisionModel, HieraBackbone, HieraForImageClassification, HieraForPreTraining, HieraModel, HubertForCTC, HubertForSequenceClassification, HubertModel, LayoutLMForMaskedLM, LayoutLMForQuestionAnswering, LayoutLMForSequenceClassification, LayoutLMForTokenClassification, LayoutLMModel, LlamaForCausalLM, LlamaForQuestionAnswering, LlamaForSequenceClassification, LlamaForTokenClassification, LlamaModel, LxmertForPreTraining, LxmertForQuestionAnswering, LxmertModel, M2M100ForConditionalGeneration, M2M100Model, MBartForCausalLM, MBartForConditionalGeneration, MBartForQuestionAnswering, MBartForSequenceClassification, MBartModel, MT5ForConditionalGeneration, MT5ForQuestionAnswering, MT5ForSequenceClassification, MT5ForTokenClassification, MT5Model, MarianForCausalLM, MarianMTModel, MarianModel, MegatronBertForCausalLM, MegatronBertForMaskedLM, MegatronBertForMultipleChoice, MegatronBertForNextSentencePrediction, MegatronBertForPreTraining, MegatronBertForQuestionAnswering, MegatronBertForSequenceClassification, MegatronBertForTokenClassification, MegatronBertModel, MistralForCausalLM, MistralForSequenceClassification, MistralForTokenClassification, MistralModel, MixtralForCausalLM, MixtralForSequenceClassification, MixtralForTokenClassification, MixtralModel, MobileBertForMaskedLM, MobileBertForMultipleChoice, MobileBertForNextSentencePrediction, MobileBertForPreTraining, MobileBertForQuestionAnswering, MobileBertForSequenceClassification, MobileBertForTokenClassification, MobileBertModel, NezhaForMaskedLM, NezhaForMultipleChoice, NezhaForNextSentencePrediction, NezhaForPreTraining, NezhaForQuestionAnswering, NezhaForSequenceClassification, NezhaForTokenClassification, NezhaModel, OPTForCausalLM, OPTForQuestionAnswering, OPTForSequenceClassification, OPTModel, PLBartForCausalLM, PLBartForConditionalGeneration, PLBartForSequenceClassification, PLBartModel, PeftModelForCausalLM, PeftModelForSeq2SeqLM, PegasusForCausalLM, PegasusForConditionalGeneration, PegasusModel, Qwen2ForCausalLM, Qwen2ForSequenceClassification, Qwen2ForTokenClassification, Qwen2Model, Qwen2MoeForCausalLM, Qwen2MoeForSequenceClassification, Qwen2MoeForTokenClassification, Qwen2MoeModel, ResNetBackbone, ResNetForImageClassification, ResNetModel, RobertaForCausalLM, RobertaForMaskedLM, RobertaForMultipleChoice, RobertaForQuestionAnswering, RobertaForSequenceClassification, RobertaForTokenClassification, RobertaModel, SegformerForImageClassification, SegformerForSemanticSegmentation, SegformerModel, Speech2Text2Decoder, Speech2Text2ForCausalLM, Speech2TextForConditionalGeneration, Speech2TextModel, SwinBackbone, SwinForImageClassification, SwinForMaskedImageModeling, SwinModel, T5ForConditionalGeneration, T5ForQuestionAnswering, T5ForSequenceClassification, T5ForTokenClassification, T5Model, TrOCRDecoder, TrOCRForCausalLM, ViTForImageClassification, ViTForMaskedImageModeling, ViTModel, Wav2Vec2ForCTC, Wav2Vec2ForMaskedLM, Wav2Vec2ForPreTraining, Wav2Vec2ForSequenceClassification, Wav2Vec2Model, XGLMForCausalLM, XGLMModel)', 'google/mobilenet_v2_1.0_224 batch=128 (NotImplementedError: Model MobileNetV2ForImageClassification is not supported yet, supported models: AlbertForMaskedLM, AlbertForMultipleChoice, AlbertForPreTraining, AlbertForQuestionAnswering, AlbertForSequenceClassification, AlbertForTokenClassification, AlbertModel, AltCLIPModel, AltCLIPTextModel, AltCLIPVisionModel, BartForCausalLM, BartForConditionalGeneration, BartForQuestionAnswering, BartForSequenceClassification, BartModel, BertForMaskedLM, BertForMultipleChoice, BertForNextSentencePrediction, BertForPreTraining, BertForQuestionAnswering, BertForSequenceClassification, BertForTokenClassification, BertLMHeadModel, BertModel, BlenderbotForCausalLM, BlenderbotForConditionalGeneration, BlenderbotModel, BlenderbotSmallForCausalLM, BlenderbotSmallForConditionalGeneration, BlenderbotSmallModel, BloomForCausalLM, BloomForQuestionAnswering, BloomForSequenceClassification, BloomForTokenClassification, BloomModel, CLIPForImageClassification, CLIPModel, CLIPTextModel, CLIPTextModelWithProjection, CLIPVisionModel, CLIPVisionModelWithProjection, CohereForCausalLM, CohereModel, ConvNextBackbone, ConvNextForImageClassification, ConvNextModel, DebertaForMaskedLM, DebertaForQuestionAnswering, DebertaForSequenceClassification, DebertaForTokenClassification, DebertaModel, DebertaV2ForMaskedLM, DebertaV2ForMultipleChoice, DebertaV2ForQuestionAnswering, DebertaV2ForSequenceClassification, DebertaV2ForTokenClassification, DebertaV2Model, Dinov2Backbone, Dinov2ForImageClassification, Dinov2Model, DistilBertForMaskedLM, DistilBertForMultipleChoice, DistilBertForQuestionAnswering, DistilBertForSequenceClassification, DistilBertForTokenClassification, DistilBertModel, DonutSwinModel, ElectraForCausalLM, ElectraForMaskedLM, ElectraForMultipleChoice, ElectraForPreTraining, ElectraForQuestionAnswering, ElectraForSequenceClassification, ElectraForTokenClassification, ElectraModel, GPT2DoubleHeadsModel, GPT2ForQuestionAnswering, GPT2ForSequenceClassification, GPT2ForTokenClassification, GPT2LMHeadModel, GPT2Model, GPTJForCausalLM, GPTJForQuestionAnswering, GPTJForSequenceClassification, GPTJModel, GPTNeoForCausalLM, GPTNeoForQuestionAnswering, GPTNeoForSequenceClassification, GPTNeoForTokenClassification, GPTNeoModel, GitVisionModel, HieraBackbone, HieraForImageClassification, HieraForPreTraining, HieraModel, HubertForCTC, HubertForSequenceClassification, HubertModel, LayoutLMForMaskedLM, LayoutLMForQuestionAnswering, LayoutLMForSequenceClassification, LayoutLMForTokenClassification, LayoutLMModel, LlamaForCausalLM, LlamaForQuestionAnswering, LlamaForSequenceClassification, LlamaForTokenClassification, LlamaModel, LxmertForPreTraining, LxmertForQuestionAnswering, LxmertModel, M2M100ForConditionalGeneration, M2M100Model, MBartForCausalLM, MBartForConditionalGeneration, MBartForQuestionAnswering, MBartForSequenceClassification, MBartModel, MT5ForConditionalGeneration, MT5ForQuestionAnswering, MT5ForSequenceClassification, MT5ForTokenClassification, MT5Model, MarianForCausalLM, MarianMTModel, MarianModel, MegatronBertForCausalLM, MegatronBertForMaskedLM, MegatronBertForMultipleChoice, MegatronBertForNextSentencePrediction, MegatronBertForPreTraining, MegatronBertForQuestionAnswering, MegatronBertForSequenceClassification, MegatronBertForTokenClassification, MegatronBertModel, MistralForCausalLM, MistralForSequenceClassification, MistralForTokenClassification, MistralModel, MixtralForCausalLM, MixtralForSequenceClassification, MixtralForTokenClassification, MixtralModel, MobileBertForMaskedLM, MobileBertForMultipleChoice, MobileBertForNextSentencePrediction, MobileBertForPreTraining, MobileBertForQuestionAnswering, MobileBertForSequenceClassification, MobileBertForTokenClassification, MobileBertModel, NezhaForMaskedLM, NezhaForMultipleChoice, NezhaForNextSentencePrediction, NezhaForPreTraining, NezhaForQuestionAnswering, NezhaForSequenceClassification, NezhaForTokenClassification, NezhaModel, OPTForCausalLM, OPTForQuestionAnswering, OPTForSequenceClassification, OPTModel, PLBartForCausalLM, PLBartForConditionalGeneration, PLBartForSequenceClassification, PLBartModel, PeftModelForCausalLM, PeftModelForSeq2SeqLM, PegasusForCausalLM, PegasusForConditionalGeneration, PegasusModel, Qwen2ForCausalLM, Qwen2ForSequenceClassification, Qwen2ForTokenClassification, Qwen2Model, Qwen2MoeForCausalLM, Qwen2MoeForSequenceClassification, Qwen2MoeForTokenClassification, Qwen2MoeModel, ResNetBackbone, ResNetForImageClassification, ResNetModel, RobertaForCausalLM, RobertaForMaskedLM, RobertaForMultipleChoice, RobertaForQuestionAnswering, RobertaForSequenceClassification, RobertaForTokenClassification, RobertaModel, SegformerForImageClassification, SegformerForSemanticSegmentation, SegformerModel, Speech2Text2Decoder, Speech2Text2ForCausalLM, Speech2TextForConditionalGeneration, Speech2TextModel, SwinBackbone, SwinForImageClassification, SwinForMaskedImageModeling, SwinModel, T5ForConditionalGeneration, T5ForQuestionAnswering, T5ForSequenceClassification, T5ForTokenClassification, T5Model, TrOCRDecoder, TrOCRForCausalLM, ViTForImageClassification, ViTForMaskedImageModeling, ViTModel, Wav2Vec2ForCTC, Wav2Vec2ForMaskedLM, Wav2Vec2ForPreTraining, Wav2Vec2ForSequenceClassification, Wav2Vec2Model, XGLMForCausalLM, XGLMModel)', 'google/mobilenet_v2_1.0_224 batch=1 (NotImplementedError: Model MobileNetV2ForImageClassification is not supported yet, supported models: AlbertForMaskedLM, AlbertForMultipleChoice, AlbertForPreTraining, AlbertForQuestionAnswering, AlbertForSequenceClassification, AlbertForTokenClassification, AlbertModel, AltCLIPModel, AltCLIPTextModel, AltCLIPVisionModel, BartForCausalLM, BartForConditionalGeneration, BartForQuestionAnswering, BartForSequenceClassification, BartModel, BertForMaskedLM, BertForMultipleChoice, BertForNextSentencePrediction, BertForPreTraining, BertForQuestionAnswering, BertForSequenceClassification, BertForTokenClassification, BertLMHeadModel, BertModel, BlenderbotForCausalLM, BlenderbotForConditionalGeneration, BlenderbotModel, BlenderbotSmallForCausalLM, BlenderbotSmallForConditionalGeneration, BlenderbotSmallModel, BloomForCausalLM, BloomForQuestionAnswering, BloomForSequenceClassification, BloomForTokenClassification, BloomModel, CLIPForImageClassification, CLIPModel, CLIPTextModel, CLIPTextModelWithProjection, CLIPVisionModel, CLIPVisionModelWithProjection, CohereForCausalLM, CohereModel, ConvNextBackbone, ConvNextForImageClassification, ConvNextModel, DebertaForMaskedLM, DebertaForQuestionAnswering, DebertaForSequenceClassification, DebertaForTokenClassification, DebertaModel, DebertaV2ForMaskedLM, DebertaV2ForMultipleChoice, DebertaV2ForQuestionAnswering, DebertaV2ForSequenceClassification, DebertaV2ForTokenClassification, DebertaV2Model, Dinov2Backbone, Dinov2ForImageClassification, Dinov2Model, DistilBertForMaskedLM, DistilBertForMultipleChoice, DistilBertForQuestionAnswering, DistilBertForSequenceClassification, DistilBertForTokenClassification, DistilBertModel, DonutSwinModel, ElectraForCausalLM, ElectraForMaskedLM, ElectraForMultipleChoice, ElectraForPreTraining, ElectraForQuestionAnswering, ElectraForSequenceClassification, ElectraForTokenClassification, ElectraModel, GPT2DoubleHeadsModel, GPT2ForQuestionAnswering, GPT2ForSequenceClassification, GPT2ForTokenClassification, GPT2LMHeadModel, GPT2Model, GPTJForCausalLM, GPTJForQuestionAnswering, GPTJForSequenceClassification, GPTJModel, GPTNeoForCausalLM, GPTNeoForQuestionAnswering, GPTNeoForSequenceClassification, GPTNeoForTokenClassification, GPTNeoModel, GitVisionModel, HieraBackbone, HieraForImageClassification, HieraForPreTraining, HieraModel, HubertForCTC, HubertForSequenceClassification, HubertModel, LayoutLMForMaskedLM, LayoutLMForQuestionAnswering, LayoutLMForSequenceClassification, LayoutLMForTokenClassification, LayoutLMModel, LlamaForCausalLM, LlamaForQuestionAnswering, LlamaForSequenceClassification, LlamaForTokenClassification, LlamaModel, LxmertForPreTraining, LxmertForQuestionAnswering, LxmertModel, M2M100ForConditionalGeneration, M2M100Model, MBartForCausalLM, MBartForConditionalGeneration, MBartForQuestionAnswering, MBartForSequenceClassification, MBartModel, MT5ForConditionalGeneration, MT5ForQuestionAnswering, MT5ForSequenceClassification, MT5ForTokenClassification, MT5Model, MarianForCausalLM, MarianMTModel, MarianModel, MegatronBertForCausalLM, MegatronBertForMaskedLM, MegatronBertForMultipleChoice, MegatronBertForNextSentencePrediction, MegatronBertForPreTraining, MegatronBertForQuestionAnswering, MegatronBertForSequenceClassification, MegatronBertForTokenClassification, MegatronBertModel, MistralForCausalLM, MistralForSequenceClassification, MistralForTokenClassification, MistralModel, MixtralForCausalLM, MixtralForSequenceClassification, MixtralForTokenClassification, MixtralModel, MobileBertForMaskedLM, MobileBertForMultipleChoice, MobileBertForNextSentencePrediction, MobileBertForPreTraining, MobileBertForQuestionAnswering, MobileBertForSequenceClassification, MobileBertForTokenClassification, MobileBertModel, NezhaForMaskedLM, NezhaForMultipleChoice, NezhaForNextSentencePrediction, NezhaForPreTraining, NezhaForQuestionAnswering, NezhaForSequenceClassification, NezhaForTokenClassification, NezhaModel, OPTForCausalLM, OPTForQuestionAnswering, OPTForSequenceClassification, OPTModel, PLBartForCausalLM, PLBartForConditionalGeneration, PLBartForSequenceClassification, PLBartModel, PeftModelForCausalLM, PeftModelForSeq2SeqLM, PegasusForCausalLM, PegasusForConditionalGeneration, PegasusModel, Qwen2ForCausalLM, Qwen2ForSequenceClassification, Qwen2ForTokenClassification, Qwen2Model, Qwen2MoeForCausalLM, Qwen2MoeForSequenceClassification, Qwen2MoeForTokenClassification, Qwen2MoeModel, ResNetBackbone, ResNetForImageClassification, ResNetModel, RobertaForCausalLM, RobertaForMaskedLM, RobertaForMultipleChoice, RobertaForQuestionAnswering, RobertaForSequenceClassification, RobertaForTokenClassification, RobertaModel, SegformerForImageClassification, SegformerForSemanticSegmentation, SegformerModel, Speech2Text2Decoder, Speech2Text2ForCausalLM, Speech2TextForConditionalGeneration, Speech2TextModel, SwinBackbone, SwinForImageClassification, SwinForMaskedImageModeling, SwinModel, T5ForConditionalGeneration, T5ForQuestionAnswering, T5ForSequenceClassification, T5ForTokenClassification, T5Model, TrOCRDecoder, TrOCRForCausalLM, ViTForImageClassification, ViTForMaskedImageModeling, ViTModel, Wav2Vec2ForCTC, Wav2Vec2ForMaskedLM, Wav2Vec2ForPreTraining, Wav2Vec2ForSequenceClassification, Wav2Vec2Model, XGLMForCausalLM, XGLMModel)', 'google/mobilenet_v2_1.0_224 batch=8 (NotImplementedError: Model MobileNetV2ForImageClassification is not supported yet, supported models: AlbertForMaskedLM, AlbertForMultipleChoice, AlbertForPreTraining, AlbertForQuestionAnswering, AlbertForSequenceClassification, AlbertForTokenClassification, AlbertModel, AltCLIPModel, AltCLIPTextModel, AltCLIPVisionModel, BartForCausalLM, BartForConditionalGeneration, BartForQuestionAnswering, BartForSequenceClassification, BartModel, BertForMaskedLM, BertForMultipleChoice, BertForNextSentencePrediction, BertForPreTraining, BertForQuestionAnswering, BertForSequenceClassification, BertForTokenClassification, BertLMHeadModel, BertModel, BlenderbotForCausalLM, BlenderbotForConditionalGeneration, BlenderbotModel, BlenderbotSmallForCausalLM, BlenderbotSmallForConditionalGeneration, BlenderbotSmallModel, BloomForCausalLM, BloomForQuestionAnswering, BloomForSequenceClassification, BloomForTokenClassification, BloomModel, CLIPForImageClassification, CLIPModel, CLIPTextModel, CLIPTextModelWithProjection, CLIPVisionModel, CLIPVisionModelWithProjection, CohereForCausalLM, CohereModel, ConvNextBackbone, ConvNextForImageClassification, ConvNextModel, DebertaForMaskedLM, DebertaForQuestionAnswering, DebertaForSequenceClassification, DebertaForTokenClassification, DebertaModel, DebertaV2ForMaskedLM, DebertaV2ForMultipleChoice, DebertaV2ForQuestionAnswering, DebertaV2ForSequenceClassification, DebertaV2ForTokenClassification, DebertaV2Model, Dinov2Backbone, Dinov2ForImageClassification, Dinov2Model, DistilBertForMaskedLM, DistilBertForMultipleChoice, DistilBertForQuestionAnswering, DistilBertForSequenceClassification, DistilBertForTokenClassification, DistilBertModel, DonutSwinModel, ElectraForCausalLM, ElectraForMaskedLM, ElectraForMultipleChoice, ElectraForPreTraining, ElectraForQuestionAnswering, ElectraForSequenceClassification, ElectraForTokenClassification, ElectraModel, GPT2DoubleHeadsModel, GPT2ForQuestionAnswering, GPT2ForSequenceClassification, GPT2ForTokenClassification, GPT2LMHeadModel, GPT2Model, GPTJForCausalLM, GPTJForQuestionAnswering, GPTJForSequenceClassification, GPTJModel, GPTNeoForCausalLM, GPTNeoForQuestionAnswering, GPTNeoForSequenceClassification, GPTNeoForTokenClassification, GPTNeoModel, GitVisionModel, HieraBackbone, HieraForImageClassification, HieraForPreTraining, HieraModel, HubertForCTC, HubertForSequenceClassification, HubertModel, LayoutLMForMaskedLM, LayoutLMForQuestionAnswering, LayoutLMForSequenceClassification, LayoutLMForTokenClassification, LayoutLMModel, LlamaForCausalLM, LlamaForQuestionAnswering, LlamaForSequenceClassification, LlamaForTokenClassification, LlamaModel, LxmertForPreTraining, LxmertForQuestionAnswering, LxmertModel, M2M100ForConditionalGeneration, M2M100Model, MBartForCausalLM, MBartForConditionalGeneration, MBartForQuestionAnswering, MBartForSequenceClassification, MBartModel, MT5ForConditionalGeneration, MT5ForQuestionAnswering, MT5ForSequenceClassification, MT5ForTokenClassification, MT5Model, MarianForCausalLM, MarianMTModel, MarianModel, MegatronBertForCausalLM, MegatronBertForMaskedLM, MegatronBertForMultipleChoice, MegatronBertForNextSentencePrediction, MegatronBertForPreTraining, MegatronBertForQuestionAnswering, MegatronBertForSequenceClassification, MegatronBertForTokenClassification, MegatronBertModel, MistralForCausalLM, MistralForSequenceClassification, MistralForTokenClassification, MistralModel, MixtralForCausalLM, MixtralForSequenceClassification, MixtralForTokenClassification, MixtralModel, MobileBertForMaskedLM, MobileBertForMultipleChoice, MobileBertForNextSentencePrediction, MobileBertForPreTraining, MobileBertForQuestionAnswering, MobileBertForSequenceClassification, MobileBertForTokenClassification, MobileBertModel, NezhaForMaskedLM, NezhaForMultipleChoice, NezhaForNextSentencePrediction, NezhaForPreTraining, NezhaForQuestionAnswering, NezhaForSequenceClassification, NezhaForTokenClassification, NezhaModel, OPTForCausalLM, OPTForQuestionAnswering, OPTForSequenceClassification, OPTModel, PLBartForCausalLM, PLBartForConditionalGeneration, PLBartForSequenceClassification, PLBartModel, PeftModelForCausalLM, PeftModelForSeq2SeqLM, PegasusForCausalLM, PegasusForConditionalGeneration, PegasusModel, Qwen2ForCausalLM, Qwen2ForSequenceClassification, Qwen2ForTokenClassification, Qwen2Model, Qwen2MoeForCausalLM, Qwen2MoeForSequenceClassification, Qwen2MoeForTokenClassification, Qwen2MoeModel, ResNetBackbone, ResNetForImageClassification, ResNetModel, RobertaForCausalLM, RobertaForMaskedLM, RobertaForMultipleChoice, RobertaForQuestionAnswering, RobertaForSequenceClassification, RobertaForTokenClassification, RobertaModel, SegformerForImageClassification, SegformerForSemanticSegmentation, SegformerModel, Speech2Text2Decoder, Speech2Text2ForCausalLM, Speech2TextForConditionalGeneration, Speech2TextModel, SwinBackbone, SwinForImageClassification, SwinForMaskedImageModeling, SwinModel, T5ForConditionalGeneration, T5ForQuestionAnswering, T5ForSequenceClassification, T5ForTokenClassification, T5Model, TrOCRDecoder, TrOCRForCausalLM, ViTForImageClassification, ViTForMaskedImageModeling, ViTModel, Wav2Vec2ForCTC, Wav2Vec2ForMaskedLM, Wav2Vec2ForPreTraining, Wav2Vec2ForSequenceClassification, Wav2Vec2Model, XGLMForCausalLM, XGLMModel)', 'google/mobilenet_v2_1.0_224 batch=16 (NotImplementedError: Model MobileNetV2ForImageClassification is not supported yet, supported models: AlbertForMaskedLM, AlbertForMultipleChoice, AlbertForPreTraining, AlbertForQuestionAnswering, AlbertForSequenceClassification, AlbertForTokenClassification, AlbertModel, AltCLIPModel, AltCLIPTextModel, AltCLIPVisionModel, BartForCausalLM, BartForConditionalGeneration, BartForQuestionAnswering, BartForSequenceClassification, BartModel, BertForMaskedLM, BertForMultipleChoice, BertForNextSentencePrediction, BertForPreTraining, BertForQuestionAnswering, BertForSequenceClassification, BertForTokenClassification, BertLMHeadModel, BertModel, BlenderbotForCausalLM, BlenderbotForConditionalGeneration, BlenderbotModel, BlenderbotSmallForCausalLM, BlenderbotSmallForConditionalGeneration, BlenderbotSmallModel, BloomForCausalLM, BloomForQuestionAnswering, BloomForSequenceClassification, BloomForTokenClassification, BloomModel, CLIPForImageClassification, CLIPModel, CLIPTextModel, CLIPTextModelWithProjection, CLIPVisionModel, CLIPVisionModelWithProjection, CohereForCausalLM, CohereModel, ConvNextBackbone, ConvNextForImageClassification, ConvNextModel, DebertaForMaskedLM, DebertaForQuestionAnswering, DebertaForSequenceClassification, DebertaForTokenClassification, DebertaModel, DebertaV2ForMaskedLM, DebertaV2ForMultipleChoice, DebertaV2ForQuestionAnswering, DebertaV2ForSequenceClassification, DebertaV2ForTokenClassification, DebertaV2Model, Dinov2Backbone, Dinov2ForImageClassification, Dinov2Model, DistilBertForMaskedLM, DistilBertForMultipleChoice, DistilBertForQuestionAnswering, DistilBertForSequenceClassification, DistilBertForTokenClassification, DistilBertModel, DonutSwinModel, ElectraForCausalLM, ElectraForMaskedLM, ElectraForMultipleChoice, ElectraForPreTraining, ElectraForQuestionAnswering, ElectraForSequenceClassification, ElectraForTokenClassification, ElectraModel, GPT2DoubleHeadsModel, GPT2ForQuestionAnswering, GPT2ForSequenceClassification, GPT2ForTokenClassification, GPT2LMHeadModel, GPT2Model, GPTJForCausalLM, GPTJForQuestionAnswering, GPTJForSequenceClassification, GPTJModel, GPTNeoForCausalLM, GPTNeoForQuestionAnswering, GPTNeoForSequenceClassification, GPTNeoForTokenClassification, GPTNeoModel, GitVisionModel, HieraBackbone, HieraForImageClassification, HieraForPreTraining, HieraModel, HubertForCTC, HubertForSequenceClassification, HubertModel, LayoutLMForMaskedLM, LayoutLMForQuestionAnswering, LayoutLMForSequenceClassification, LayoutLMForTokenClassification, LayoutLMModel, LlamaForCausalLM, LlamaForQuestionAnswering, LlamaForSequenceClassification, LlamaForTokenClassification, LlamaModel, LxmertForPreTraining, LxmertForQuestionAnswering, LxmertModel, M2M100ForConditionalGeneration, M2M100Model, MBartForCausalLM, MBartForConditionalGeneration, MBartForQuestionAnswering, MBartForSequenceClassification, MBartModel, MT5ForConditionalGeneration, MT5ForQuestionAnswering, MT5ForSequenceClassification, MT5ForTokenClassification, MT5Model, MarianForCausalLM, MarianMTModel, MarianModel, MegatronBertForCausalLM, MegatronBertForMaskedLM, MegatronBertForMultipleChoice, MegatronBertForNextSentencePrediction, MegatronBertForPreTraining, MegatronBertForQuestionAnswering, MegatronBertForSequenceClassification, MegatronBertForTokenClassification, MegatronBertModel, MistralForCausalLM, MistralForSequenceClassification, MistralForTokenClassification, MistralModel, MixtralForCausalLM, MixtralForSequenceClassification, MixtralForTokenClassification, MixtralModel, MobileBertForMaskedLM, MobileBertForMultipleChoice, MobileBertForNextSentencePrediction, MobileBertForPreTraining, MobileBertForQuestionAnswering, MobileBertForSequenceClassification, MobileBertForTokenClassification, MobileBertModel, NezhaForMaskedLM, NezhaForMultipleChoice, NezhaForNextSentencePrediction, NezhaForPreTraining, NezhaForQuestionAnswering, NezhaForSequenceClassification, NezhaForTokenClassification, NezhaModel, OPTForCausalLM, OPTForQuestionAnswering, OPTForSequenceClassification, OPTModel, PLBartForCausalLM, PLBartForConditionalGeneration, PLBartForSequenceClassification, PLBartModel, PeftModelForCausalLM, PeftModelForSeq2SeqLM, PegasusForCausalLM, PegasusForConditionalGeneration, PegasusModel, Qwen2ForCausalLM, Qwen2ForSequenceClassification, Qwen2ForTokenClassification, Qwen2Model, Qwen2MoeForCausalLM, Qwen2MoeForSequenceClassification, Qwen2MoeForTokenClassification, Qwen2MoeModel, ResNetBackbone, ResNetForImageClassification, ResNetModel, RobertaForCausalLM, RobertaForMaskedLM, RobertaForMultipleChoice, RobertaForQuestionAnswering, RobertaForSequenceClassification, RobertaForTokenClassification, RobertaModel, SegformerForImageClassification, SegformerForSemanticSegmentation, SegformerModel, Speech2Text2Decoder, Speech2Text2ForCausalLM, Speech2TextForConditionalGeneration, Speech2TextModel, SwinBackbone, SwinForImageClassification, SwinForMaskedImageModeling, SwinModel, T5ForConditionalGeneration, T5ForQuestionAnswering, T5ForSequenceClassification, T5ForTokenClassification, T5Model, TrOCRDecoder, TrOCRForCausalLM, ViTForImageClassification, ViTForMaskedImageModeling, ViTModel, Wav2Vec2ForCTC, Wav2Vec2ForMaskedLM, Wav2Vec2ForPreTraining, Wav2Vec2ForSequenceClassification, Wav2Vec2Model, XGLMForCausalLM, XGLMModel)', 'google/mobilenet_v2_1.0_224 batch=32 (NotImplementedError: Model MobileNetV2ForImageClassification is not supported yet, supported models: AlbertForMaskedLM, AlbertForMultipleChoice, AlbertForPreTraining, AlbertForQuestionAnswering, AlbertForSequenceClassification, AlbertForTokenClassification, AlbertModel, AltCLIPModel, AltCLIPTextModel, AltCLIPVisionModel, BartForCausalLM, BartForConditionalGeneration, BartForQuestionAnswering, BartForSequenceClassification, BartModel, BertForMaskedLM, BertForMultipleChoice, BertForNextSentencePrediction, BertForPreTraining, BertForQuestionAnswering, BertForSequenceClassification, BertForTokenClassification, BertLMHeadModel, BertModel, BlenderbotForCausalLM, BlenderbotForConditionalGeneration, BlenderbotModel, BlenderbotSmallForCausalLM, BlenderbotSmallForConditionalGeneration, BlenderbotSmallModel, BloomForCausalLM, BloomForQuestionAnswering, BloomForSequenceClassification, BloomForTokenClassification, BloomModel, CLIPForImageClassification, CLIPModel, CLIPTextModel, CLIPTextModelWithProjection, CLIPVisionModel, CLIPVisionModelWithProjection, CohereForCausalLM, CohereModel, ConvNextBackbone, ConvNextForImageClassification, ConvNextModel, DebertaForMaskedLM, DebertaForQuestionAnswering, DebertaForSequenceClassification, DebertaForTokenClassification, DebertaModel, DebertaV2ForMaskedLM, DebertaV2ForMultipleChoice, DebertaV2ForQuestionAnswering, DebertaV2ForSequenceClassification, DebertaV2ForTokenClassification, DebertaV2Model, Dinov2Backbone, Dinov2ForImageClassification, Dinov2Model, DistilBertForMaskedLM, DistilBertForMultipleChoice, DistilBertForQuestionAnswering, DistilBertForSequenceClassification, DistilBertForTokenClassification, DistilBertModel, DonutSwinModel, ElectraForCausalLM, ElectraForMaskedLM, ElectraForMultipleChoice, ElectraForPreTraining, ElectraForQuestionAnswering, ElectraForSequenceClassification, ElectraForTokenClassification, ElectraModel, GPT2DoubleHeadsModel, GPT2ForQuestionAnswering, GPT2ForSequenceClassification, GPT2ForTokenClassification, GPT2LMHeadModel, GPT2Model, GPTJForCausalLM, GPTJForQuestionAnswering, GPTJForSequenceClassification, GPTJModel, GPTNeoForCausalLM, GPTNeoForQuestionAnswering, GPTNeoForSequenceClassification, GPTNeoForTokenClassification, GPTNeoModel, GitVisionModel, HieraBackbone, HieraForImageClassification, HieraForPreTraining, HieraModel, HubertForCTC, HubertForSequenceClassification, HubertModel, LayoutLMForMaskedLM, LayoutLMForQuestionAnswering, LayoutLMForSequenceClassification, LayoutLMForTokenClassification, LayoutLMModel, LlamaForCausalLM, LlamaForQuestionAnswering, LlamaForSequenceClassification, LlamaForTokenClassification, LlamaModel, LxmertForPreTraining, LxmertForQuestionAnswering, LxmertModel, M2M100ForConditionalGeneration, M2M100Model, MBartForCausalLM, MBartForConditionalGeneration, MBartForQuestionAnswering, MBartForSequenceClassification, MBartModel, MT5ForConditionalGeneration, MT5ForQuestionAnswering, MT5ForSequenceClassification, MT5ForTokenClassification, MT5Model, MarianForCausalLM, MarianMTModel, MarianModel, MegatronBertForCausalLM, MegatronBertForMaskedLM, MegatronBertForMultipleChoice, MegatronBertForNextSentencePrediction, MegatronBertForPreTraining, MegatronBertForQuestionAnswering, MegatronBertForSequenceClassification, MegatronBertForTokenClassification, MegatronBertModel, MistralForCausalLM, MistralForSequenceClassification, MistralForTokenClassification, MistralModel, MixtralForCausalLM, MixtralForSequenceClassification, MixtralForTokenClassification, MixtralModel, MobileBertForMaskedLM, MobileBertForMultipleChoice, MobileBertForNextSentencePrediction, MobileBertForPreTraining, MobileBertForQuestionAnswering, MobileBertForSequenceClassification, MobileBertForTokenClassification, MobileBertModel, NezhaForMaskedLM, NezhaForMultipleChoice, NezhaForNextSentencePrediction, NezhaForPreTraining, NezhaForQuestionAnswering, NezhaForSequenceClassification, NezhaForTokenClassification, NezhaModel, OPTForCausalLM, OPTForQuestionAnswering, OPTForSequenceClassification, OPTModel, PLBartForCausalLM, PLBartForConditionalGeneration, PLBartForSequenceClassification, PLBartModel, PeftModelForCausalLM, PeftModelForSeq2SeqLM, PegasusForCausalLM, PegasusForConditionalGeneration, PegasusModel, Qwen2ForCausalLM, Qwen2ForSequenceClassification, Qwen2ForTokenClassification, Qwen2Model, Qwen2MoeForCausalLM, Qwen2MoeForSequenceClassification, Qwen2MoeForTokenClassification, Qwen2MoeModel, ResNetBackbone, ResNetForImageClassification, ResNetModel, RobertaForCausalLM, RobertaForMaskedLM, RobertaForMultipleChoice, RobertaForQuestionAnswering, RobertaForSequenceClassification, RobertaForTokenClassification, RobertaModel, SegformerForImageClassification, SegformerForSemanticSegmentation, SegformerModel, Speech2Text2Decoder, Speech2Text2ForCausalLM, Speech2TextForConditionalGeneration, Speech2TextModel, SwinBackbone, SwinForImageClassification, SwinForMaskedImageModeling, SwinModel, T5ForConditionalGeneration, T5ForQuestionAnswering, T5ForSequenceClassification, T5ForTokenClassification, T5Model, TrOCRDecoder, TrOCRForCausalLM, ViTForImageClassification, ViTForMaskedImageModeling, ViTModel, Wav2Vec2ForCTC, Wav2Vec2ForMaskedLM, Wav2Vec2ForPreTraining, Wav2Vec2ForSequenceClassification, Wav2Vec2Model, XGLMForCausalLM, XGLMModel)', 'google/mobilenet_v2_1.0_224 batch=64 (NotImplementedError: Model MobileNetV2ForImageClassification is not supported yet, supported models: AlbertForMaskedLM, AlbertForMultipleChoice, AlbertForPreTraining, AlbertForQuestionAnswering, AlbertForSequenceClassification, AlbertForTokenClassification, AlbertModel, AltCLIPModel, AltCLIPTextModel, AltCLIPVisionModel, BartForCausalLM, BartForConditionalGeneration, BartForQuestionAnswering, BartForSequenceClassification, BartModel, BertForMaskedLM, BertForMultipleChoice, BertForNextSentencePrediction, BertForPreTraining, BertForQuestionAnswering, BertForSequenceClassification, BertForTokenClassification, BertLMHeadModel, BertModel, BlenderbotForCausalLM, BlenderbotForConditionalGeneration, BlenderbotModel, BlenderbotSmallForCausalLM, BlenderbotSmallForConditionalGeneration, BlenderbotSmallModel, BloomForCausalLM, BloomForQuestionAnswering, BloomForSequenceClassification, BloomForTokenClassification, BloomModel, CLIPForImageClassification, CLIPModel, CLIPTextModel, CLIPTextModelWithProjection, CLIPVisionModel, CLIPVisionModelWithProjection, CohereForCausalLM, CohereModel, ConvNextBackbone, ConvNextForImageClassification, ConvNextModel, DebertaForMaskedLM, DebertaForQuestionAnswering, DebertaForSequenceClassification, DebertaForTokenClassification, DebertaModel, DebertaV2ForMaskedLM, DebertaV2ForMultipleChoice, DebertaV2ForQuestionAnswering, DebertaV2ForSequenceClassification, DebertaV2ForTokenClassification, DebertaV2Model, Dinov2Backbone, Dinov2ForImageClassification, Dinov2Model, DistilBertForMaskedLM, DistilBertForMultipleChoice, DistilBertForQuestionAnswering, DistilBertForSequenceClassification, DistilBertForTokenClassification, DistilBertModel, DonutSwinModel, ElectraForCausalLM, ElectraForMaskedLM, ElectraForMultipleChoice, ElectraForPreTraining, ElectraForQuestionAnswering, ElectraForSequenceClassification, ElectraForTokenClassification, ElectraModel, GPT2DoubleHeadsModel, GPT2ForQuestionAnswering, GPT2ForSequenceClassification, GPT2ForTokenClassification, GPT2LMHeadModel, GPT2Model, GPTJForCausalLM, GPTJForQuestionAnswering, GPTJForSequenceClassification, GPTJModel, GPTNeoForCausalLM, GPTNeoForQuestionAnswering, GPTNeoForSequenceClassification, GPTNeoForTokenClassification, GPTNeoModel, GitVisionModel, HieraBackbone, HieraForImageClassification, HieraForPreTraining, HieraModel, HubertForCTC, HubertForSequenceClassification, HubertModel, LayoutLMForMaskedLM, LayoutLMForQuestionAnswering, LayoutLMForSequenceClassification, LayoutLMForTokenClassification, LayoutLMModel, LlamaForCausalLM, LlamaForQuestionAnswering, LlamaForSequenceClassification, LlamaForTokenClassification, LlamaModel, LxmertForPreTraining, LxmertForQuestionAnswering, LxmertModel, M2M100ForConditionalGeneration, M2M100Model, MBartForCausalLM, MBartForConditionalGeneration, MBartForQuestionAnswering, MBartForSequenceClassification, MBartModel, MT5ForConditionalGeneration, MT5ForQuestionAnswering, MT5ForSequenceClassification, MT5ForTokenClassification, MT5Model, MarianForCausalLM, MarianMTModel, MarianModel, MegatronBertForCausalLM, MegatronBertForMaskedLM, MegatronBertForMultipleChoice, MegatronBertForNextSentencePrediction, MegatronBertForPreTraining, MegatronBertForQuestionAnswering, MegatronBertForSequenceClassification, MegatronBertForTokenClassification, MegatronBertModel, MistralForCausalLM, MistralForSequenceClassification, MistralForTokenClassification, MistralModel, MixtralForCausalLM, MixtralForSequenceClassification, MixtralForTokenClassification, MixtralModel, MobileBertForMaskedLM, MobileBertForMultipleChoice, MobileBertForNextSentencePrediction, MobileBertForPreTraining, MobileBertForQuestionAnswering, MobileBertForSequenceClassification, MobileBertForTokenClassification, MobileBertModel, NezhaForMaskedLM, NezhaForMultipleChoice, NezhaForNextSentencePrediction, NezhaForPreTraining, NezhaForQuestionAnswering, NezhaForSequenceClassification, NezhaForTokenClassification, NezhaModel, OPTForCausalLM, OPTForQuestionAnswering, OPTForSequenceClassification, OPTModel, PLBartForCausalLM, PLBartForConditionalGeneration, PLBartForSequenceClassification, PLBartModel, PeftModelForCausalLM, PeftModelForSeq2SeqLM, PegasusForCausalLM, PegasusForConditionalGeneration, PegasusModel, Qwen2ForCausalLM, Qwen2ForSequenceClassification, Qwen2ForTokenClassification, Qwen2Model, Qwen2MoeForCausalLM, Qwen2MoeForSequenceClassification, Qwen2MoeForTokenClassification, Qwen2MoeModel, ResNetBackbone, ResNetForImageClassification, ResNetModel, RobertaForCausalLM, RobertaForMaskedLM, RobertaForMultipleChoice, RobertaForQuestionAnswering, RobertaForSequenceClassification, RobertaForTokenClassification, RobertaModel, SegformerForImageClassification, SegformerForSemanticSegmentation, SegformerModel, Speech2Text2Decoder, Speech2Text2ForCausalLM, Speech2TextForConditionalGeneration, Speech2TextModel, SwinBackbone, SwinForImageClassification, SwinForMaskedImageModeling, SwinModel, T5ForConditionalGeneration, T5ForQuestionAnswering, T5ForSequenceClassification, T5ForTokenClassification, T5Model, TrOCRDecoder, TrOCRForCausalLM, ViTForImageClassification, ViTForMaskedImageModeling, ViTModel, Wav2Vec2ForCTC, Wav2Vec2ForMaskedLM, Wav2Vec2ForPreTraining, Wav2Vec2ForSequenceClassification, Wav2Vec2Model, XGLMForCausalLM, XGLMModel)', 'google/mobilenet_v2_1.0_224 batch=128 (NotImplementedError: Model MobileNetV2ForImageClassification is not supported yet, supported models: AlbertForMaskedLM, AlbertForMultipleChoice, AlbertForPreTraining, AlbertForQuestionAnswering, AlbertForSequenceClassification, AlbertForTokenClassification, AlbertModel, AltCLIPModel, AltCLIPTextModel, AltCLIPVisionModel, BartForCausalLM, BartForConditionalGeneration, BartForQuestionAnswering, BartForSequenceClassification, BartModel, BertForMaskedLM, BertForMultipleChoice, BertForNextSentencePrediction, BertForPreTraining, BertForQuestionAnswering, BertForSequenceClassification, BertForTokenClassification, BertLMHeadModel, BertModel, BlenderbotForCausalLM, BlenderbotForConditionalGeneration, BlenderbotModel, BlenderbotSmallForCausalLM, BlenderbotSmallForConditionalGeneration, BlenderbotSmallModel, BloomForCausalLM, BloomForQuestionAnswering, BloomForSequenceClassification, BloomForTokenClassification, BloomModel, CLIPForImageClassification, CLIPModel, CLIPTextModel, CLIPTextModelWithProjection, CLIPVisionModel, CLIPVisionModelWithProjection, CohereForCausalLM, CohereModel, ConvNextBackbone, ConvNextForImageClassification, ConvNextModel, DebertaForMaskedLM, DebertaForQuestionAnswering, DebertaForSequenceClassification, DebertaForTokenClassification, DebertaModel, DebertaV2ForMaskedLM, DebertaV2ForMultipleChoice, DebertaV2ForQuestionAnswering, DebertaV2ForSequenceClassification, DebertaV2ForTokenClassification, DebertaV2Model, Dinov2Backbone, Dinov2ForImageClassification, Dinov2Model, DistilBertForMaskedLM, DistilBertForMultipleChoice, DistilBertForQuestionAnswering, DistilBertForSequenceClassification, DistilBertForTokenClassification, DistilBertModel, DonutSwinModel, ElectraForCausalLM, ElectraForMaskedLM, ElectraForMultipleChoice, ElectraForPreTraining, ElectraForQuestionAnswering, ElectraForSequenceClassification, ElectraForTokenClassification, ElectraModel, GPT2DoubleHeadsModel, GPT2ForQuestionAnswering, GPT2ForSequenceClassification, GPT2ForTokenClassification, GPT2LMHeadModel, GPT2Model, GPTJForCausalLM, GPTJForQuestionAnswering, GPTJForSequenceClassification, GPTJModel, GPTNeoForCausalLM, GPTNeoForQuestionAnswering, GPTNeoForSequenceClassification, GPTNeoForTokenClassification, GPTNeoModel, GitVisionModel, HieraBackbone, HieraForImageClassification, HieraForPreTraining, HieraModel, HubertForCTC, HubertForSequenceClassification, HubertModel, LayoutLMForMaskedLM, LayoutLMForQuestionAnswering, LayoutLMForSequenceClassification, LayoutLMForTokenClassification, LayoutLMModel, LlamaForCausalLM, LlamaForQuestionAnswering, LlamaForSequenceClassification, LlamaForTokenClassification, LlamaModel, LxmertForPreTraining, LxmertForQuestionAnswering, LxmertModel, M2M100ForConditionalGeneration, M2M100Model, MBartForCausalLM, MBartForConditionalGeneration, MBartForQuestionAnswering, MBartForSequenceClassification, MBartModel, MT5ForConditionalGeneration, MT5ForQuestionAnswering, MT5ForSequenceClassification, MT5ForTokenClassification, MT5Model, MarianForCausalLM, MarianMTModel, MarianModel, MegatronBertForCausalLM, MegatronBertForMaskedLM, MegatronBertForMultipleChoice, MegatronBertForNextSentencePrediction, MegatronBertForPreTraining, MegatronBertForQuestionAnswering, MegatronBertForSequenceClassification, MegatronBertForTokenClassification, MegatronBertModel, MistralForCausalLM, MistralForSequenceClassification, MistralForTokenClassification, MistralModel, MixtralForCausalLM, MixtralForSequenceClassification, MixtralForTokenClassification, MixtralModel, MobileBertForMaskedLM, MobileBertForMultipleChoice, MobileBertForNextSentencePrediction, MobileBertForPreTraining, MobileBertForQuestionAnswering, MobileBertForSequenceClassification, MobileBertForTokenClassification, MobileBertModel, NezhaForMaskedLM, NezhaForMultipleChoice, NezhaForNextSentencePrediction, NezhaForPreTraining, NezhaForQuestionAnswering, NezhaForSequenceClassification, NezhaForTokenClassification, NezhaModel, OPTForCausalLM, OPTForQuestionAnswering, OPTForSequenceClassification, OPTModel, PLBartForCausalLM, PLBartForConditionalGeneration, PLBartForSequenceClassification, PLBartModel, PeftModelForCausalLM, PeftModelForSeq2SeqLM, PegasusForCausalLM, PegasusForConditionalGeneration, PegasusModel, Qwen2ForCausalLM, Qwen2ForSequenceClassification, Qwen2ForTokenClassification, Qwen2Model, Qwen2MoeForCausalLM, Qwen2MoeForSequenceClassification, Qwen2MoeForTokenClassification, Qwen2MoeModel, ResNetBackbone, ResNetForImageClassification, ResNetModel, RobertaForCausalLM, RobertaForMaskedLM, RobertaForMultipleChoice, RobertaForQuestionAnswering, RobertaForSequenceClassification, RobertaForTokenClassification, RobertaModel, SegformerForImageClassification, SegformerForSemanticSegmentation, SegformerModel, Speech2Text2Decoder, Speech2Text2ForCausalLM, Speech2TextForConditionalGeneration, Speech2TextModel, SwinBackbone, SwinForImageClassification, SwinForMaskedImageModeling, SwinModel, T5ForConditionalGeneration, T5ForQuestionAnswering, T5ForSequenceClassification, T5ForTokenClassification, T5Model, TrOCRDecoder, TrOCRForCausalLM, ViTForImageClassification, ViTForMaskedImageModeling, ViTModel, Wav2Vec2ForCTC, Wav2Vec2ForMaskedLM, Wav2Vec2ForPreTraining, Wav2Vec2ForSequenceClassification, Wav2Vec2Model, XGLMForCausalLM, XGLMModel)', 'google/mobilenet_v2_1.0_224 batch=1 (NotImplementedError: Model MobileNetV2ForImageClassification is not supported yet, supported models: AlbertForMaskedLM, AlbertForMultipleChoice, AlbertForPreTraining, AlbertForQuestionAnswering, AlbertForSequenceClassification, AlbertForTokenClassification, AlbertModel, AltCLIPModel, AltCLIPTextModel, AltCLIPVisionModel, BartForCausalLM, BartForConditionalGeneration, BartForQuestionAnswering, BartForSequenceClassification, BartModel, BertForMaskedLM, BertForMultipleChoice, BertForNextSentencePrediction, BertForPreTraining, BertForQuestionAnswering, BertForSequenceClassification, BertForTokenClassification, BertLMHeadModel, BertModel, BlenderbotForCausalLM, BlenderbotForConditionalGeneration, BlenderbotModel, BlenderbotSmallForCausalLM, BlenderbotSmallForConditionalGeneration, BlenderbotSmallModel, BloomForCausalLM, BloomForQuestionAnswering, BloomForSequenceClassification, BloomForTokenClassification, BloomModel, CLIPForImageClassification, CLIPModel, CLIPTextModel, CLIPTextModelWithProjection, CLIPVisionModel, CLIPVisionModelWithProjection, CohereForCausalLM, CohereModel, ConvNextBackbone, ConvNextForImageClassification, ConvNextModel, DebertaForMaskedLM, DebertaForQuestionAnswering, DebertaForSequenceClassification, DebertaForTokenClassification, DebertaModel, DebertaV2ForMaskedLM, DebertaV2ForMultipleChoice, DebertaV2ForQuestionAnswering, DebertaV2ForSequenceClassification, DebertaV2ForTokenClassification, DebertaV2Model, Dinov2Backbone, Dinov2ForImageClassification, Dinov2Model, DistilBertForMaskedLM, DistilBertForMultipleChoice, DistilBertForQuestionAnswering, DistilBertForSequenceClassification, DistilBertForTokenClassification, DistilBertModel, DonutSwinModel, ElectraForCausalLM, ElectraForMaskedLM, ElectraForMultipleChoice, ElectraForPreTraining, ElectraForQuestionAnswering, ElectraForSequenceClassification, ElectraForTokenClassification, ElectraModel, GPT2DoubleHeadsModel, GPT2ForQuestionAnswering, GPT2ForSequenceClassification, GPT2ForTokenClassification, GPT2LMHeadModel, GPT2Model, GPTJForCausalLM, GPTJForQuestionAnswering, GPTJForSequenceClassification, GPTJModel, GPTNeoForCausalLM, GPTNeoForQuestionAnswering, GPTNeoForSequenceClassification, GPTNeoForTokenClassification, GPTNeoModel, GitVisionModel, HieraBackbone, HieraForImageClassification, HieraForPreTraining, HieraModel, HubertForCTC, HubertForSequenceClassification, HubertModel, LayoutLMForMaskedLM, LayoutLMForQuestionAnswering, LayoutLMForSequenceClassification, LayoutLMForTokenClassification, LayoutLMModel, LlamaForCausalLM, LlamaForQuestionAnswering, LlamaForSequenceClassification, LlamaForTokenClassification, LlamaModel, LxmertForPreTraining, LxmertForQuestionAnswering, LxmertModel, M2M100ForConditionalGeneration, M2M100Model, MBartForCausalLM, MBartForConditionalGeneration, MBartForQuestionAnswering, MBartForSequenceClassification, MBartModel, MT5ForConditionalGeneration, MT5ForQuestionAnswering, MT5ForSequenceClassification, MT5ForTokenClassification, MT5Model, MarianForCausalLM, MarianMTModel, MarianModel, MegatronBertForCausalLM, MegatronBertForMaskedLM, MegatronBertForMultipleChoice, MegatronBertForNextSentencePrediction, MegatronBertForPreTraining, MegatronBertForQuestionAnswering, MegatronBertForSequenceClassification, MegatronBertForTokenClassification, MegatronBertModel, MistralForCausalLM, MistralForSequenceClassification, MistralForTokenClassification, MistralModel, MixtralForCausalLM, MixtralForSequenceClassification, MixtralForTokenClassification, MixtralModel, MobileBertForMaskedLM, MobileBertForMultipleChoice, MobileBertForNextSentencePrediction, MobileBertForPreTraining, MobileBertForQuestionAnswering, MobileBertForSequenceClassification, MobileBertForTokenClassification, MobileBertModel, NezhaForMaskedLM, NezhaForMultipleChoice, NezhaForNextSentencePrediction, NezhaForPreTraining, NezhaForQuestionAnswering, NezhaForSequenceClassification, NezhaForTokenClassification, NezhaModel, OPTForCausalLM, OPTForQuestionAnswering, OPTForSequenceClassification, OPTModel, PLBartForCausalLM, PLBartForConditionalGeneration, PLBartForSequenceClassification, PLBartModel, PeftModelForCausalLM, PeftModelForSeq2SeqLM, PegasusForCausalLM, PegasusForConditionalGeneration, PegasusModel, Qwen2ForCausalLM, Qwen2ForSequenceClassification, Qwen2ForTokenClassification, Qwen2Model, Qwen2MoeForCausalLM, Qwen2MoeForSequenceClassification, Qwen2MoeForTokenClassification, Qwen2MoeModel, ResNetBackbone, ResNetForImageClassification, ResNetModel, RobertaForCausalLM, RobertaForMaskedLM, RobertaForMultipleChoice, RobertaForQuestionAnswering, RobertaForSequenceClassification, RobertaForTokenClassification, RobertaModel, SegformerForImageClassification, SegformerForSemanticSegmentation, SegformerModel, Speech2Text2Decoder, Speech2Text2ForCausalLM, Speech2TextForConditionalGeneration, Speech2TextModel, SwinBackbone, SwinForImageClassification, SwinForMaskedImageModeling, SwinModel, T5ForConditionalGeneration, T5ForQuestionAnswering, T5ForSequenceClassification, T5ForTokenClassification, T5Model, TrOCRDecoder, TrOCRForCausalLM, ViTForImageClassification, ViTForMaskedImageModeling, ViTModel, Wav2Vec2ForCTC, Wav2Vec2ForMaskedLM, Wav2Vec2ForPreTraining, Wav2Vec2ForSequenceClassification, Wav2Vec2Model, XGLMForCausalLM, XGLMModel)', 'google/mobilenet_v2_1.0_224 batch=8 (NotImplementedError: Model MobileNetV2ForImageClassification is not supported yet, supported models: AlbertForMaskedLM, AlbertForMultipleChoice, AlbertForPreTraining, AlbertForQuestionAnswering, AlbertForSequenceClassification, AlbertForTokenClassification, AlbertModel, AltCLIPModel, AltCLIPTextModel, AltCLIPVisionModel, BartForCausalLM, BartForConditionalGeneration, BartForQuestionAnswering, BartForSequenceClassification, BartModel, BertForMaskedLM, BertForMultipleChoice, BertForNextSentencePrediction, BertForPreTraining, BertForQuestionAnswering, BertForSequenceClassification, BertForTokenClassification, BertLMHeadModel, BertModel, BlenderbotForCausalLM, BlenderbotForConditionalGeneration, BlenderbotModel, BlenderbotSmallForCausalLM, BlenderbotSmallForConditionalGeneration, BlenderbotSmallModel, BloomForCausalLM, BloomForQuestionAnswering, BloomForSequenceClassification, BloomForTokenClassification, BloomModel, CLIPForImageClassification, CLIPModel, CLIPTextModel, CLIPTextModelWithProjection, CLIPVisionModel, CLIPVisionModelWithProjection, CohereForCausalLM, CohereModel, ConvNextBackbone, ConvNextForImageClassification, ConvNextModel, DebertaForMaskedLM, DebertaForQuestionAnswering, DebertaForSequenceClassification, DebertaForTokenClassification, DebertaModel, DebertaV2ForMaskedLM, DebertaV2ForMultipleChoice, DebertaV2ForQuestionAnswering, DebertaV2ForSequenceClassification, DebertaV2ForTokenClassification, DebertaV2Model, Dinov2Backbone, Dinov2ForImageClassification, Dinov2Model, DistilBertForMaskedLM, DistilBertForMultipleChoice, DistilBertForQuestionAnswering, DistilBertForSequenceClassification, DistilBertForTokenClassification, DistilBertModel, DonutSwinModel, ElectraForCausalLM, ElectraForMaskedLM, ElectraForMultipleChoice, ElectraForPreTraining, ElectraForQuestionAnswering, ElectraForSequenceClassification, ElectraForTokenClassification, ElectraModel, GPT2DoubleHeadsModel, GPT2ForQuestionAnswering, GPT2ForSequenceClassification, GPT2ForTokenClassification, GPT2LMHeadModel, GPT2Model, GPTJForCausalLM, GPTJForQuestionAnswering, GPTJForSequenceClassification, GPTJModel, GPTNeoForCausalLM, GPTNeoForQuestionAnswering, GPTNeoForSequenceClassification, GPTNeoForTokenClassification, GPTNeoModel, GitVisionModel, HieraBackbone, HieraForImageClassification, HieraForPreTraining, HieraModel, HubertForCTC, HubertForSequenceClassification, HubertModel, LayoutLMForMaskedLM, LayoutLMForQuestionAnswering, LayoutLMForSequenceClassification, LayoutLMForTokenClassification, LayoutLMModel, LlamaForCausalLM, LlamaForQuestionAnswering, LlamaForSequenceClassification, LlamaForTokenClassification, LlamaModel, LxmertForPreTraining, LxmertForQuestionAnswering, LxmertModel, M2M100ForConditionalGeneration, M2M100Model, MBartForCausalLM, MBartForConditionalGeneration, MBartForQuestionAnswering, MBartForSequenceClassification, MBartModel, MT5ForConditionalGeneration, MT5ForQuestionAnswering, MT5ForSequenceClassification, MT5ForTokenClassification, MT5Model, MarianForCausalLM, MarianMTModel, MarianModel, MegatronBertForCausalLM, MegatronBertForMaskedLM, MegatronBertForMultipleChoice, MegatronBertForNextSentencePrediction, MegatronBertForPreTraining, MegatronBertForQuestionAnswering, MegatronBertForSequenceClassification, MegatronBertForTokenClassification, MegatronBertModel, MistralForCausalLM, MistralForSequenceClassification, MistralForTokenClassification, MistralModel, MixtralForCausalLM, MixtralForSequenceClassification, MixtralForTokenClassification, MixtralModel, MobileBertForMaskedLM, MobileBertForMultipleChoice, MobileBertForNextSentencePrediction, MobileBertForPreTraining, MobileBertForQuestionAnswering, MobileBertForSequenceClassification, MobileBertForTokenClassification, MobileBertModel, NezhaForMaskedLM, NezhaForMultipleChoice, NezhaForNextSentencePrediction, NezhaForPreTraining, NezhaForQuestionAnswering, NezhaForSequenceClassification, NezhaForTokenClassification, NezhaModel, OPTForCausalLM, OPTForQuestionAnswering, OPTForSequenceClassification, OPTModel, PLBartForCausalLM, PLBartForConditionalGeneration, PLBartForSequenceClassification, PLBartModel, PeftModelForCausalLM, PeftModelForSeq2SeqLM, PegasusForCausalLM, PegasusForConditionalGeneration, PegasusModel, Qwen2ForCausalLM, Qwen2ForSequenceClassification, Qwen2ForTokenClassification, Qwen2Model, Qwen2MoeForCausalLM, Qwen2MoeForSequenceClassification, Qwen2MoeForTokenClassification, Qwen2MoeModel, ResNetBackbone, ResNetForImageClassification, ResNetModel, RobertaForCausalLM, RobertaForMaskedLM, RobertaForMultipleChoice, RobertaForQuestionAnswering, RobertaForSequenceClassification, RobertaForTokenClassification, RobertaModel, SegformerForImageClassification, SegformerForSemanticSegmentation, SegformerModel, Speech2Text2Decoder, Speech2Text2ForCausalLM, Speech2TextForConditionalGeneration, Speech2TextModel, SwinBackbone, SwinForImageClassification, SwinForMaskedImageModeling, SwinModel, T5ForConditionalGeneration, T5ForQuestionAnswering, T5ForSequenceClassification, T5ForTokenClassification, T5Model, TrOCRDecoder, TrOCRForCausalLM, ViTForImageClassification, ViTForMaskedImageModeling, ViTModel, Wav2Vec2ForCTC, Wav2Vec2ForMaskedLM, Wav2Vec2ForPreTraining, Wav2Vec2ForSequenceClassification, Wav2Vec2Model, XGLMForCausalLM, XGLMModel)', 'google/mobilenet_v2_1.0_224 batch=16 (NotImplementedError: Model MobileNetV2ForImageClassification is not supported yet, supported models: AlbertForMaskedLM, AlbertForMultipleChoice, AlbertForPreTraining, AlbertForQuestionAnswering, AlbertForSequenceClassification, AlbertForTokenClassification, AlbertModel, AltCLIPModel, AltCLIPTextModel, AltCLIPVisionModel, BartForCausalLM, BartForConditionalGeneration, BartForQuestionAnswering, BartForSequenceClassification, BartModel, BertForMaskedLM, BertForMultipleChoice, BertForNextSentencePrediction, BertForPreTraining, BertForQuestionAnswering, BertForSequenceClassification, BertForTokenClassification, BertLMHeadModel, BertModel, BlenderbotForCausalLM, BlenderbotForConditionalGeneration, BlenderbotModel, BlenderbotSmallForCausalLM, BlenderbotSmallForConditionalGeneration, BlenderbotSmallModel, BloomForCausalLM, BloomForQuestionAnswering, BloomForSequenceClassification, BloomForTokenClassification, BloomModel, CLIPForImageClassification, CLIPModel, CLIPTextModel, CLIPTextModelWithProjection, CLIPVisionModel, CLIPVisionModelWithProjection, CohereForCausalLM, CohereModel, ConvNextBackbone, ConvNextForImageClassification, ConvNextModel, DebertaForMaskedLM, DebertaForQuestionAnswering, DebertaForSequenceClassification, DebertaForTokenClassification, DebertaModel, DebertaV2ForMaskedLM, DebertaV2ForMultipleChoice, DebertaV2ForQuestionAnswering, DebertaV2ForSequenceClassification, DebertaV2ForTokenClassification, DebertaV2Model, Dinov2Backbone, Dinov2ForImageClassification, Dinov2Model, DistilBertForMaskedLM, DistilBertForMultipleChoice, DistilBertForQuestionAnswering, DistilBertForSequenceClassification, DistilBertForTokenClassification, DistilBertModel, DonutSwinModel, ElectraForCausalLM, ElectraForMaskedLM, ElectraForMultipleChoice, ElectraForPreTraining, ElectraForQuestionAnswering, ElectraForSequenceClassification, ElectraForTokenClassification, ElectraModel, GPT2DoubleHeadsModel, GPT2ForQuestionAnswering, GPT2ForSequenceClassification, GPT2ForTokenClassification, GPT2LMHeadModel, GPT2Model, GPTJForCausalLM, GPTJForQuestionAnswering, GPTJForSequenceClassification, GPTJModel, GPTNeoForCausalLM, GPTNeoForQuestionAnswering, GPTNeoForSequenceClassification, GPTNeoForTokenClassification, GPTNeoModel, GitVisionModel, HieraBackbone, HieraForImageClassification, HieraForPreTraining, HieraModel, HubertForCTC, HubertForSequenceClassification, HubertModel, LayoutLMForMaskedLM, LayoutLMForQuestionAnswering, LayoutLMForSequenceClassification, LayoutLMForTokenClassification, LayoutLMModel, LlamaForCausalLM, LlamaForQuestionAnswering, LlamaForSequenceClassification, LlamaForTokenClassification, LlamaModel, LxmertForPreTraining, LxmertForQuestionAnswering, LxmertModel, M2M100ForConditionalGeneration, M2M100Model, MBartForCausalLM, MBartForConditionalGeneration, MBartForQuestionAnswering, MBartForSequenceClassification, MBartModel, MT5ForConditionalGeneration, MT5ForQuestionAnswering, MT5ForSequenceClassification, MT5ForTokenClassification, MT5Model, MarianForCausalLM, MarianMTModel, MarianModel, MegatronBertForCausalLM, MegatronBertForMaskedLM, MegatronBertForMultipleChoice, MegatronBertForNextSentencePrediction, MegatronBertForPreTraining, MegatronBertForQuestionAnswering, MegatronBertForSequenceClassification, MegatronBertForTokenClassification, MegatronBertModel, MistralForCausalLM, MistralForSequenceClassification, MistralForTokenClassification, MistralModel, MixtralForCausalLM, MixtralForSequenceClassification, MixtralForTokenClassification, MixtralModel, MobileBertForMaskedLM, MobileBertForMultipleChoice, MobileBertForNextSentencePrediction, MobileBertForPreTraining, MobileBertForQuestionAnswering, MobileBertForSequenceClassification, MobileBertForTokenClassification, MobileBertModel, NezhaForMaskedLM, NezhaForMultipleChoice, NezhaForNextSentencePrediction, NezhaForPreTraining, NezhaForQuestionAnswering, NezhaForSequenceClassification, NezhaForTokenClassification, NezhaModel, OPTForCausalLM, OPTForQuestionAnswering, OPTForSequenceClassification, OPTModel, PLBartForCausalLM, PLBartForConditionalGeneration, PLBartForSequenceClassification, PLBartModel, PeftModelForCausalLM, PeftModelForSeq2SeqLM, PegasusForCausalLM, PegasusForConditionalGeneration, PegasusModel, Qwen2ForCausalLM, Qwen2ForSequenceClassification, Qwen2ForTokenClassification, Qwen2Model, Qwen2MoeForCausalLM, Qwen2MoeForSequenceClassification, Qwen2MoeForTokenClassification, Qwen2MoeModel, ResNetBackbone, ResNetForImageClassification, ResNetModel, RobertaForCausalLM, RobertaForMaskedLM, RobertaForMultipleChoice, RobertaForQuestionAnswering, RobertaForSequenceClassification, RobertaForTokenClassification, RobertaModel, SegformerForImageClassification, SegformerForSemanticSegmentation, SegformerModel, Speech2Text2Decoder, Speech2Text2ForCausalLM, Speech2TextForConditionalGeneration, Speech2TextModel, SwinBackbone, SwinForImageClassification, SwinForMaskedImageModeling, SwinModel, T5ForConditionalGeneration, T5ForQuestionAnswering, T5ForSequenceClassification, T5ForTokenClassification, T5Model, TrOCRDecoder, TrOCRForCausalLM, ViTForImageClassification, ViTForMaskedImageModeling, ViTModel, Wav2Vec2ForCTC, Wav2Vec2ForMaskedLM, Wav2Vec2ForPreTraining, Wav2Vec2ForSequenceClassification, Wav2Vec2Model, XGLMForCausalLM, XGLMModel)', 'google/mobilenet_v2_1.0_224 batch=32 (NotImplementedError: Model MobileNetV2ForImageClassification is not supported yet, supported models: AlbertForMaskedLM, AlbertForMultipleChoice, AlbertForPreTraining, AlbertForQuestionAnswering, AlbertForSequenceClassification, AlbertForTokenClassification, AlbertModel, AltCLIPModel, AltCLIPTextModel, AltCLIPVisionModel, BartForCausalLM, BartForConditionalGeneration, BartForQuestionAnswering, BartForSequenceClassification, BartModel, BertForMaskedLM, BertForMultipleChoice, BertForNextSentencePrediction, BertForPreTraining, BertForQuestionAnswering, BertForSequenceClassification, BertForTokenClassification, BertLMHeadModel, BertModel, BlenderbotForCausalLM, BlenderbotForConditionalGeneration, BlenderbotModel, BlenderbotSmallForCausalLM, BlenderbotSmallForConditionalGeneration, BlenderbotSmallModel, BloomForCausalLM, BloomForQuestionAnswering, BloomForSequenceClassification, BloomForTokenClassification, BloomModel, CLIPForImageClassification, CLIPModel, CLIPTextModel, CLIPTextModelWithProjection, CLIPVisionModel, CLIPVisionModelWithProjection, CohereForCausalLM, CohereModel, ConvNextBackbone, ConvNextForImageClassification, ConvNextModel, DebertaForMaskedLM, DebertaForQuestionAnswering, DebertaForSequenceClassification, DebertaForTokenClassification, DebertaModel, DebertaV2ForMaskedLM, DebertaV2ForMultipleChoice, DebertaV2ForQuestionAnswering, DebertaV2ForSequenceClassification, DebertaV2ForTokenClassification, DebertaV2Model, Dinov2Backbone, Dinov2ForImageClassification, Dinov2Model, DistilBertForMaskedLM, DistilBertForMultipleChoice, DistilBertForQuestionAnswering, DistilBertForSequenceClassification, DistilBertForTokenClassification, DistilBertModel, DonutSwinModel, ElectraForCausalLM, ElectraForMaskedLM, ElectraForMultipleChoice, ElectraForPreTraining, ElectraForQuestionAnswering, ElectraForSequenceClassification, ElectraForTokenClassification, ElectraModel, GPT2DoubleHeadsModel, GPT2ForQuestionAnswering, GPT2ForSequenceClassification, GPT2ForTokenClassification, GPT2LMHeadModel, GPT2Model, GPTJForCausalLM, GPTJForQuestionAnswering, GPTJForSequenceClassification, GPTJModel, GPTNeoForCausalLM, GPTNeoForQuestionAnswering, GPTNeoForSequenceClassification, GPTNeoForTokenClassification, GPTNeoModel, GitVisionModel, HieraBackbone, HieraForImageClassification, HieraForPreTraining, HieraModel, HubertForCTC, HubertForSequenceClassification, HubertModel, LayoutLMForMaskedLM, LayoutLMForQuestionAnswering, LayoutLMForSequenceClassification, LayoutLMForTokenClassification, LayoutLMModel, LlamaForCausalLM, LlamaForQuestionAnswering, LlamaForSequenceClassification, LlamaForTokenClassification, LlamaModel, LxmertForPreTraining, LxmertForQuestionAnswering, LxmertModel, M2M100ForConditionalGeneration, M2M100Model, MBartForCausalLM, MBartForConditionalGeneration, MBartForQuestionAnswering, MBartForSequenceClassification, MBartModel, MT5ForConditionalGeneration, MT5ForQuestionAnswering, MT5ForSequenceClassification, MT5ForTokenClassification, MT5Model, MarianForCausalLM, MarianMTModel, MarianModel, MegatronBertForCausalLM, MegatronBertForMaskedLM, MegatronBertForMultipleChoice, MegatronBertForNextSentencePrediction, MegatronBertForPreTraining, MegatronBertForQuestionAnswering, MegatronBertForSequenceClassification, MegatronBertForTokenClassification, MegatronBertModel, MistralForCausalLM, MistralForSequenceClassification, MistralForTokenClassification, MistralModel, MixtralForCausalLM, MixtralForSequenceClassification, MixtralForTokenClassification, MixtralModel, MobileBertForMaskedLM, MobileBertForMultipleChoice, MobileBertForNextSentencePrediction, MobileBertForPreTraining, MobileBertForQuestionAnswering, MobileBertForSequenceClassification, MobileBertForTokenClassification, MobileBertModel, NezhaForMaskedLM, NezhaForMultipleChoice, NezhaForNextSentencePrediction, NezhaForPreTraining, NezhaForQuestionAnswering, NezhaForSequenceClassification, NezhaForTokenClassification, NezhaModel, OPTForCausalLM, OPTForQuestionAnswering, OPTForSequenceClassification, OPTModel, PLBartForCausalLM, PLBartForConditionalGeneration, PLBartForSequenceClassification, PLBartModel, PeftModelForCausalLM, PeftModelForSeq2SeqLM, PegasusForCausalLM, PegasusForConditionalGeneration, PegasusModel, Qwen2ForCausalLM, Qwen2ForSequenceClassification, Qwen2ForTokenClassification, Qwen2Model, Qwen2MoeForCausalLM, Qwen2MoeForSequenceClassification, Qwen2MoeForTokenClassification, Qwen2MoeModel, ResNetBackbone, ResNetForImageClassification, ResNetModel, RobertaForCausalLM, RobertaForMaskedLM, RobertaForMultipleChoice, RobertaForQuestionAnswering, RobertaForSequenceClassification, RobertaForTokenClassification, RobertaModel, SegformerForImageClassification, SegformerForSemanticSegmentation, SegformerModel, Speech2Text2Decoder, Speech2Text2ForCausalLM, Speech2TextForConditionalGeneration, Speech2TextModel, SwinBackbone, SwinForImageClassification, SwinForMaskedImageModeling, SwinModel, T5ForConditionalGeneration, T5ForQuestionAnswering, T5ForSequenceClassification, T5ForTokenClassification, T5Model, TrOCRDecoder, TrOCRForCausalLM, ViTForImageClassification, ViTForMaskedImageModeling, ViTModel, Wav2Vec2ForCTC, Wav2Vec2ForMaskedLM, Wav2Vec2ForPreTraining, Wav2Vec2ForSequenceClassification, Wav2Vec2Model, XGLMForCausalLM, XGLMModel)', 'google/mobilenet_v2_1.0_224 batch=64 (NotImplementedError: Model MobileNetV2ForImageClassification is not supported yet, supported models: AlbertForMaskedLM, AlbertForMultipleChoice, AlbertForPreTraining, AlbertForQuestionAnswering, AlbertForSequenceClassification, AlbertForTokenClassification, AlbertModel, AltCLIPModel, AltCLIPTextModel, AltCLIPVisionModel, BartForCausalLM, BartForConditionalGeneration, BartForQuestionAnswering, BartForSequenceClassification, BartModel, BertForMaskedLM, BertForMultipleChoice, BertForNextSentencePrediction, BertForPreTraining, BertForQuestionAnswering, BertForSequenceClassification, BertForTokenClassification, BertLMHeadModel, BertModel, BlenderbotForCausalLM, BlenderbotForConditionalGeneration, BlenderbotModel, BlenderbotSmallForCausalLM, BlenderbotSmallForConditionalGeneration, BlenderbotSmallModel, BloomForCausalLM, BloomForQuestionAnswering, BloomForSequenceClassification, BloomForTokenClassification, BloomModel, CLIPForImageClassification, CLIPModel, CLIPTextModel, CLIPTextModelWithProjection, CLIPVisionModel, CLIPVisionModelWithProjection, CohereForCausalLM, CohereModel, ConvNextBackbone, ConvNextForImageClassification, ConvNextModel, DebertaForMaskedLM, DebertaForQuestionAnswering, DebertaForSequenceClassification, DebertaForTokenClassification, DebertaModel, DebertaV2ForMaskedLM, DebertaV2ForMultipleChoice, DebertaV2ForQuestionAnswering, DebertaV2ForSequenceClassification, DebertaV2ForTokenClassification, DebertaV2Model, Dinov2Backbone, Dinov2ForImageClassification, Dinov2Model, DistilBertForMaskedLM, DistilBertForMultipleChoice, DistilBertForQuestionAnswering, DistilBertForSequenceClassification, DistilBertForTokenClassification, DistilBertModel, DonutSwinModel, ElectraForCausalLM, ElectraForMaskedLM, ElectraForMultipleChoice, ElectraForPreTraining, ElectraForQuestionAnswering, ElectraForSequenceClassification, ElectraForTokenClassification, ElectraModel, GPT2DoubleHeadsModel, GPT2ForQuestionAnswering, GPT2ForSequenceClassification, GPT2ForTokenClassification, GPT2LMHeadModel, GPT2Model, GPTJForCausalLM, GPTJForQuestionAnswering, GPTJForSequenceClassification, GPTJModel, GPTNeoForCausalLM, GPTNeoForQuestionAnswering, GPTNeoForSequenceClassification, GPTNeoForTokenClassification, GPTNeoModel, GitVisionModel, HieraBackbone, HieraForImageClassification, HieraForPreTraining, HieraModel, HubertForCTC, HubertForSequenceClassification, HubertModel, LayoutLMForMaskedLM, LayoutLMForQuestionAnswering, LayoutLMForSequenceClassification, LayoutLMForTokenClassification, LayoutLMModel, LlamaForCausalLM, LlamaForQuestionAnswering, LlamaForSequenceClassification, LlamaForTokenClassification, LlamaModel, LxmertForPreTraining, LxmertForQuestionAnswering, LxmertModel, M2M100ForConditionalGeneration, M2M100Model, MBartForCausalLM, MBartForConditionalGeneration, MBartForQuestionAnswering, MBartForSequenceClassification, MBartModel, MT5ForConditionalGeneration, MT5ForQuestionAnswering, MT5ForSequenceClassification, MT5ForTokenClassification, MT5Model, MarianForCausalLM, MarianMTModel, MarianModel, MegatronBertForCausalLM, MegatronBertForMaskedLM, MegatronBertForMultipleChoice, MegatronBertForNextSentencePrediction, MegatronBertForPreTraining, MegatronBertForQuestionAnswering, MegatronBertForSequenceClassification, MegatronBertForTokenClassification, MegatronBertModel, MistralForCausalLM, MistralForSequenceClassification, MistralForTokenClassification, MistralModel, MixtralForCausalLM, MixtralForSequenceClassification, MixtralForTokenClassification, MixtralModel, MobileBertForMaskedLM, MobileBertForMultipleChoice, MobileBertForNextSentencePrediction, MobileBertForPreTraining, MobileBertForQuestionAnswering, MobileBertForSequenceClassification, MobileBertForTokenClassification, MobileBertModel, NezhaForMaskedLM, NezhaForMultipleChoice, NezhaForNextSentencePrediction, NezhaForPreTraining, NezhaForQuestionAnswering, NezhaForSequenceClassification, NezhaForTokenClassification, NezhaModel, OPTForCausalLM, OPTForQuestionAnswering, OPTForSequenceClassification, OPTModel, PLBartForCausalLM, PLBartForConditionalGeneration, PLBartForSequenceClassification, PLBartModel, PeftModelForCausalLM, PeftModelForSeq2SeqLM, PegasusForCausalLM, PegasusForConditionalGeneration, PegasusModel, Qwen2ForCausalLM, Qwen2ForSequenceClassification, Qwen2ForTokenClassification, Qwen2Model, Qwen2MoeForCausalLM, Qwen2MoeForSequenceClassification, Qwen2MoeForTokenClassification, Qwen2MoeModel, ResNetBackbone, ResNetForImageClassification, ResNetModel, RobertaForCausalLM, RobertaForMaskedLM, RobertaForMultipleChoice, RobertaForQuestionAnswering, RobertaForSequenceClassification, RobertaForTokenClassification, RobertaModel, SegformerForImageClassification, SegformerForSemanticSegmentation, SegformerModel, Speech2Text2Decoder, Speech2Text2ForCausalLM, Speech2TextForConditionalGeneration, Speech2TextModel, SwinBackbone, SwinForImageClassification, SwinForMaskedImageModeling, SwinModel, T5ForConditionalGeneration, T5ForQuestionAnswering, T5ForSequenceClassification, T5ForTokenClassification, T5Model, TrOCRDecoder, TrOCRForCausalLM, ViTForImageClassification, ViTForMaskedImageModeling, ViTModel, Wav2Vec2ForCTC, Wav2Vec2ForMaskedLM, Wav2Vec2ForPreTraining, Wav2Vec2ForSequenceClassification, Wav2Vec2Model, XGLMForCausalLM, XGLMModel)', 'google/mobilenet_v2_1.0_224 batch=128 (NotImplementedError: Model MobileNetV2ForImageClassification is not supported yet, supported models: AlbertForMaskedLM, AlbertForMultipleChoice, AlbertForPreTraining, AlbertForQuestionAnswering, AlbertForSequenceClassification, AlbertForTokenClassification, AlbertModel, AltCLIPModel, AltCLIPTextModel, AltCLIPVisionModel, BartForCausalLM, BartForConditionalGeneration, BartForQuestionAnswering, BartForSequenceClassification, BartModel, BertForMaskedLM, BertForMultipleChoice, BertForNextSentencePrediction, BertForPreTraining, BertForQuestionAnswering, BertForSequenceClassification, BertForTokenClassification, BertLMHeadModel, BertModel, BlenderbotForCausalLM, BlenderbotForConditionalGeneration, BlenderbotModel, BlenderbotSmallForCausalLM, BlenderbotSmallForConditionalGeneration, BlenderbotSmallModel, BloomForCausalLM, BloomForQuestionAnswering, BloomForSequenceClassification, BloomForTokenClassification, BloomModel, CLIPForImageClassification, CLIPModel, CLIPTextModel, CLIPTextModelWithProjection, CLIPVisionModel, CLIPVisionModelWithProjection, CohereForCausalLM, CohereModel, ConvNextBackbone, ConvNextForImageClassification, ConvNextModel, DebertaForMaskedLM, DebertaForQuestionAnswering, DebertaForSequenceClassification, DebertaForTokenClassification, DebertaModel, DebertaV2ForMaskedLM, DebertaV2ForMultipleChoice, DebertaV2ForQuestionAnswering, DebertaV2ForSequenceClassification, DebertaV2ForTokenClassification, DebertaV2Model, Dinov2Backbone, Dinov2ForImageClassification, Dinov2Model, DistilBertForMaskedLM, DistilBertForMultipleChoice, DistilBertForQuestionAnswering, DistilBertForSequenceClassification, DistilBertForTokenClassification, DistilBertModel, DonutSwinModel, ElectraForCausalLM, ElectraForMaskedLM, ElectraForMultipleChoice, ElectraForPreTraining, ElectraForQuestionAnswering, ElectraForSequenceClassification, ElectraForTokenClassification, ElectraModel, GPT2DoubleHeadsModel, GPT2ForQuestionAnswering, GPT2ForSequenceClassification, GPT2ForTokenClassification, GPT2LMHeadModel, GPT2Model, GPTJForCausalLM, GPTJForQuestionAnswering, GPTJForSequenceClassification, GPTJModel, GPTNeoForCausalLM, GPTNeoForQuestionAnswering, GPTNeoForSequenceClassification, GPTNeoForTokenClassification, GPTNeoModel, GitVisionModel, HieraBackbone, HieraForImageClassification, HieraForPreTraining, HieraModel, HubertForCTC, HubertForSequenceClassification, HubertModel, LayoutLMForMaskedLM, LayoutLMForQuestionAnswering, LayoutLMForSequenceClassification, LayoutLMForTokenClassification, LayoutLMModel, LlamaForCausalLM, LlamaForQuestionAnswering, LlamaForSequenceClassification, LlamaForTokenClassification, LlamaModel, LxmertForPreTraining, LxmertForQuestionAnswering, LxmertModel, M2M100ForConditionalGeneration, M2M100Model, MBartForCausalLM, MBartForConditionalGeneration, MBartForQuestionAnswering, MBartForSequenceClassification, MBartModel, MT5ForConditionalGeneration, MT5ForQuestionAnswering, MT5ForSequenceClassification, MT5ForTokenClassification, MT5Model, MarianForCausalLM, MarianMTModel, MarianModel, MegatronBertForCausalLM, MegatronBertForMaskedLM, MegatronBertForMultipleChoice, MegatronBertForNextSentencePrediction, MegatronBertForPreTraining, MegatronBertForQuestionAnswering, MegatronBertForSequenceClassification, MegatronBertForTokenClassification, MegatronBertModel, MistralForCausalLM, MistralForSequenceClassification, MistralForTokenClassification, MistralModel, MixtralForCausalLM, MixtralForSequenceClassification, MixtralForTokenClassification, MixtralModel, MobileBertForMaskedLM, MobileBertForMultipleChoice, MobileBertForNextSentencePrediction, MobileBertForPreTraining, MobileBertForQuestionAnswering, MobileBertForSequenceClassification, MobileBertForTokenClassification, MobileBertModel, NezhaForMaskedLM, NezhaForMultipleChoice, NezhaForNextSentencePrediction, NezhaForPreTraining, NezhaForQuestionAnswering, NezhaForSequenceClassification, NezhaForTokenClassification, NezhaModel, OPTForCausalLM, OPTForQuestionAnswering, OPTForSequenceClassification, OPTModel, PLBartForCausalLM, PLBartForConditionalGeneration, PLBartForSequenceClassification, PLBartModel, PeftModelForCausalLM, PeftModelForSeq2SeqLM, PegasusForCausalLM, PegasusForConditionalGeneration, PegasusModel, Qwen2ForCausalLM, Qwen2ForSequenceClassification, Qwen2ForTokenClassification, Qwen2Model, Qwen2MoeForCausalLM, Qwen2MoeForSequenceClassification, Qwen2MoeForTokenClassification, Qwen2MoeModel, ResNetBackbone, ResNetForImageClassification, ResNetModel, RobertaForCausalLM, RobertaForMaskedLM, RobertaForMultipleChoice, RobertaForQuestionAnswering, RobertaForSequenceClassification, RobertaForTokenClassification, RobertaModel, SegformerForImageClassification, SegformerForSemanticSegmentation, SegformerModel, Speech2Text2Decoder, Speech2Text2ForCausalLM, Speech2TextForConditionalGeneration, Speech2TextModel, SwinBackbone, SwinForImageClassification, SwinForMaskedImageModeling, SwinModel, T5ForConditionalGeneration, T5ForQuestionAnswering, T5ForSequenceClassification, T5ForTokenClassification, T5Model, TrOCRDecoder, TrOCRForCausalLM, ViTForImageClassification, ViTForMaskedImageModeling, ViTModel, Wav2Vec2ForCTC, Wav2Vec2ForMaskedLM, Wav2Vec2ForPreTraining, Wav2Vec2ForSequenceClassification, Wav2Vec2Model, XGLMForCausalLM, XGLMModel)', 'google/mobilenet_v2_1.0_224 batch=1 (NotImplementedError: Model MobileNetV2ForImageClassification is not supported yet, supported models: AlbertForMaskedLM, AlbertForMultipleChoice, AlbertForPreTraining, AlbertForQuestionAnswering, AlbertForSequenceClassification, AlbertForTokenClassification, AlbertModel, AltCLIPModel, AltCLIPTextModel, AltCLIPVisionModel, BartForCausalLM, BartForConditionalGeneration, BartForQuestionAnswering, BartForSequenceClassification, BartModel, BertForMaskedLM, BertForMultipleChoice, BertForNextSentencePrediction, BertForPreTraining, BertForQuestionAnswering, BertForSequenceClassification, BertForTokenClassification, BertLMHeadModel, BertModel, BlenderbotForCausalLM, BlenderbotForConditionalGeneration, BlenderbotModel, BlenderbotSmallForCausalLM, BlenderbotSmallForConditionalGeneration, BlenderbotSmallModel, BloomForCausalLM, BloomForQuestionAnswering, BloomForSequenceClassification, BloomForTokenClassification, BloomModel, CLIPForImageClassification, CLIPModel, CLIPTextModel, CLIPTextModelWithProjection, CLIPVisionModel, CLIPVisionModelWithProjection, CohereForCausalLM, CohereModel, ConvNextBackbone, ConvNextForImageClassification, ConvNextModel, DebertaForMaskedLM, DebertaForQuestionAnswering, DebertaForSequenceClassification, DebertaForTokenClassification, DebertaModel, DebertaV2ForMaskedLM, DebertaV2ForMultipleChoice, DebertaV2ForQuestionAnswering, DebertaV2ForSequenceClassification, DebertaV2ForTokenClassification, DebertaV2Model, Dinov2Backbone, Dinov2ForImageClassification, Dinov2Model, DistilBertForMaskedLM, DistilBertForMultipleChoice, DistilBertForQuestionAnswering, DistilBertForSequenceClassification, DistilBertForTokenClassification, DistilBertModel, DonutSwinModel, ElectraForCausalLM, ElectraForMaskedLM, ElectraForMultipleChoice, ElectraForPreTraining, ElectraForQuestionAnswering, ElectraForSequenceClassification, ElectraForTokenClassification, ElectraModel, GPT2DoubleHeadsModel, GPT2ForQuestionAnswering, GPT2ForSequenceClassification, GPT2ForTokenClassification, GPT2LMHeadModel, GPT2Model, GPTJForCausalLM, GPTJForQuestionAnswering, GPTJForSequenceClassification, GPTJModel, GPTNeoForCausalLM, GPTNeoForQuestionAnswering, GPTNeoForSequenceClassification, GPTNeoForTokenClassification, GPTNeoModel, GitVisionModel, HieraBackbone, HieraForImageClassification, HieraForPreTraining, HieraModel, HubertForCTC, HubertForSequenceClassification, HubertModel, LayoutLMForMaskedLM, LayoutLMForQuestionAnswering, LayoutLMForSequenceClassification, LayoutLMForTokenClassification, LayoutLMModel, LlamaForCausalLM, LlamaForQuestionAnswering, LlamaForSequenceClassification, LlamaForTokenClassification, LlamaModel, LxmertForPreTraining, LxmertForQuestionAnswering, LxmertModel, M2M100ForConditionalGeneration, M2M100Model, MBartForCausalLM, MBartForConditionalGeneration, MBartForQuestionAnswering, MBartForSequenceClassification, MBartModel, MT5ForConditionalGeneration, MT5ForQuestionAnswering, MT5ForSequenceClassification, MT5ForTokenClassification, MT5Model, MarianForCausalLM, MarianMTModel, MarianModel, MegatronBertForCausalLM, MegatronBertForMaskedLM, MegatronBertForMultipleChoice, MegatronBertForNextSentencePrediction, MegatronBertForPreTraining, MegatronBertForQuestionAnswering, MegatronBertForSequenceClassification, MegatronBertForTokenClassification, MegatronBertModel, MistralForCausalLM, MistralForSequenceClassification, MistralForTokenClassification, MistralModel, MixtralForCausalLM, MixtralForSequenceClassification, MixtralForTokenClassification, MixtralModel, MobileBertForMaskedLM, MobileBertForMultipleChoice, MobileBertForNextSentencePrediction, MobileBertForPreTraining, MobileBertForQuestionAnswering, MobileBertForSequenceClassification, MobileBertForTokenClassification, MobileBertModel, NezhaForMaskedLM, NezhaForMultipleChoice, NezhaForNextSentencePrediction, NezhaForPreTraining, NezhaForQuestionAnswering, NezhaForSequenceClassification, NezhaForTokenClassification, NezhaModel, OPTForCausalLM, OPTForQuestionAnswering, OPTForSequenceClassification, OPTModel, PLBartForCausalLM, PLBartForConditionalGeneration, PLBartForSequenceClassification, PLBartModel, PeftModelForCausalLM, PeftModelForSeq2SeqLM, PegasusForCausalLM, PegasusForConditionalGeneration, PegasusModel, Qwen2ForCausalLM, Qwen2ForSequenceClassification, Qwen2ForTokenClassification, Qwen2Model, Qwen2MoeForCausalLM, Qwen2MoeForSequenceClassification, Qwen2MoeForTokenClassification, Qwen2MoeModel, ResNetBackbone, ResNetForImageClassification, ResNetModel, RobertaForCausalLM, RobertaForMaskedLM, RobertaForMultipleChoice, RobertaForQuestionAnswering, RobertaForSequenceClassification, RobertaForTokenClassification, RobertaModel, SegformerForImageClassification, SegformerForSemanticSegmentation, SegformerModel, Speech2Text2Decoder, Speech2Text2ForCausalLM, Speech2TextForConditionalGeneration, Speech2TextModel, SwinBackbone, SwinForImageClassification, SwinForMaskedImageModeling, SwinModel, T5ForConditionalGeneration, T5ForQuestionAnswering, T5ForSequenceClassification, T5ForTokenClassification, T5Model, TrOCRDecoder, TrOCRForCausalLM, ViTForImageClassification, ViTForMaskedImageModeling, ViTModel, Wav2Vec2ForCTC, Wav2Vec2ForMaskedLM, Wav2Vec2ForPreTraining, Wav2Vec2ForSequenceClassification, Wav2Vec2Model, XGLMForCausalLM, XGLMModel)', 'google/mobilenet_v2_1.0_224 batch=8 (NotImplementedError: Model MobileNetV2ForImageClassification is not supported yet, supported models: AlbertForMaskedLM, AlbertForMultipleChoice, AlbertForPreTraining, AlbertForQuestionAnswering, AlbertForSequenceClassification, AlbertForTokenClassification, AlbertModel, AltCLIPModel, AltCLIPTextModel, AltCLIPVisionModel, BartForCausalLM, BartForConditionalGeneration, BartForQuestionAnswering, BartForSequenceClassification, BartModel, BertForMaskedLM, BertForMultipleChoice, BertForNextSentencePrediction, BertForPreTraining, BertForQuestionAnswering, BertForSequenceClassification, BertForTokenClassification, BertLMHeadModel, BertModel, BlenderbotForCausalLM, BlenderbotForConditionalGeneration, BlenderbotModel, BlenderbotSmallForCausalLM, BlenderbotSmallForConditionalGeneration, BlenderbotSmallModel, BloomForCausalLM, BloomForQuestionAnswering, BloomForSequenceClassification, BloomForTokenClassification, BloomModel, CLIPForImageClassification, CLIPModel, CLIPTextModel, CLIPTextModelWithProjection, CLIPVisionModel, CLIPVisionModelWithProjection, CohereForCausalLM, CohereModel, ConvNextBackbone, ConvNextForImageClassification, ConvNextModel, DebertaForMaskedLM, DebertaForQuestionAnswering, DebertaForSequenceClassification, DebertaForTokenClassification, DebertaModel, DebertaV2ForMaskedLM, DebertaV2ForMultipleChoice, DebertaV2ForQuestionAnswering, DebertaV2ForSequenceClassification, DebertaV2ForTokenClassification, DebertaV2Model, Dinov2Backbone, Dinov2ForImageClassification, Dinov2Model, DistilBertForMaskedLM, DistilBertForMultipleChoice, DistilBertForQuestionAnswering, DistilBertForSequenceClassification, DistilBertForTokenClassification, DistilBertModel, DonutSwinModel, ElectraForCausalLM, ElectraForMaskedLM, ElectraForMultipleChoice, ElectraForPreTraining, ElectraForQuestionAnswering, ElectraForSequenceClassification, ElectraForTokenClassification, ElectraModel, GPT2DoubleHeadsModel, GPT2ForQuestionAnswering, GPT2ForSequenceClassification, GPT2ForTokenClassification, GPT2LMHeadModel, GPT2Model, GPTJForCausalLM, GPTJForQuestionAnswering, GPTJForSequenceClassification, GPTJModel, GPTNeoForCausalLM, GPTNeoForQuestionAnswering, GPTNeoForSequenceClassification, GPTNeoForTokenClassification, GPTNeoModel, GitVisionModel, HieraBackbone, HieraForImageClassification, HieraForPreTraining, HieraModel, HubertForCTC, HubertForSequenceClassification, HubertModel, LayoutLMForMaskedLM, LayoutLMForQuestionAnswering, LayoutLMForSequenceClassification, LayoutLMForTokenClassification, LayoutLMModel, LlamaForCausalLM, LlamaForQuestionAnswering, LlamaForSequenceClassification, LlamaForTokenClassification, LlamaModel, LxmertForPreTraining, LxmertForQuestionAnswering, LxmertModel, M2M100ForConditionalGeneration, M2M100Model, MBartForCausalLM, MBartForConditionalGeneration, MBartForQuestionAnswering, MBartForSequenceClassification, MBartModel, MT5ForConditionalGeneration, MT5ForQuestionAnswering, MT5ForSequenceClassification, MT5ForTokenClassification, MT5Model, MarianForCausalLM, MarianMTModel, MarianModel, MegatronBertForCausalLM, MegatronBertForMaskedLM, MegatronBertForMultipleChoice, MegatronBertForNextSentencePrediction, MegatronBertForPreTraining, MegatronBertForQuestionAnswering, MegatronBertForSequenceClassification, MegatronBertForTokenClassification, MegatronBertModel, MistralForCausalLM, MistralForSequenceClassification, MistralForTokenClassification, MistralModel, MixtralForCausalLM, MixtralForSequenceClassification, MixtralForTokenClassification, MixtralModel, MobileBertForMaskedLM, MobileBertForMultipleChoice, MobileBertForNextSentencePrediction, MobileBertForPreTraining, MobileBertForQuestionAnswering, MobileBertForSequenceClassification, MobileBertForTokenClassification, MobileBertModel, NezhaForMaskedLM, NezhaForMultipleChoice, NezhaForNextSentencePrediction, NezhaForPreTraining, NezhaForQuestionAnswering, NezhaForSequenceClassification, NezhaForTokenClassification, NezhaModel, OPTForCausalLM, OPTForQuestionAnswering, OPTForSequenceClassification, OPTModel, PLBartForCausalLM, PLBartForConditionalGeneration, PLBartForSequenceClassification, PLBartModel, PeftModelForCausalLM, PeftModelForSeq2SeqLM, PegasusForCausalLM, PegasusForConditionalGeneration, PegasusModel, Qwen2ForCausalLM, Qwen2ForSequenceClassification, Qwen2ForTokenClassification, Qwen2Model, Qwen2MoeForCausalLM, Qwen2MoeForSequenceClassification, Qwen2MoeForTokenClassification, Qwen2MoeModel, ResNetBackbone, ResNetForImageClassification, ResNetModel, RobertaForCausalLM, RobertaForMaskedLM, RobertaForMultipleChoice, RobertaForQuestionAnswering, RobertaForSequenceClassification, RobertaForTokenClassification, RobertaModel, SegformerForImageClassification, SegformerForSemanticSegmentation, SegformerModel, Speech2Text2Decoder, Speech2Text2ForCausalLM, Speech2TextForConditionalGeneration, Speech2TextModel, SwinBackbone, SwinForImageClassification, SwinForMaskedImageModeling, SwinModel, T5ForConditionalGeneration, T5ForQuestionAnswering, T5ForSequenceClassification, T5ForTokenClassification, T5Model, TrOCRDecoder, TrOCRForCausalLM, ViTForImageClassification, ViTForMaskedImageModeling, ViTModel, Wav2Vec2ForCTC, Wav2Vec2ForMaskedLM, Wav2Vec2ForPreTraining, Wav2Vec2ForSequenceClassification, Wav2Vec2Model, XGLMForCausalLM, XGLMModel)', 'google/mobilenet_v2_1.0_224 batch=16 (NotImplementedError: Model MobileNetV2ForImageClassification is not supported yet, supported models: AlbertForMaskedLM, AlbertForMultipleChoice, AlbertForPreTraining, AlbertForQuestionAnswering, AlbertForSequenceClassification, AlbertForTokenClassification, AlbertModel, AltCLIPModel, AltCLIPTextModel, AltCLIPVisionModel, BartForCausalLM, BartForConditionalGeneration, BartForQuestionAnswering, BartForSequenceClassification, BartModel, BertForMaskedLM, BertForMultipleChoice, BertForNextSentencePrediction, BertForPreTraining, BertForQuestionAnswering, BertForSequenceClassification, BertForTokenClassification, BertLMHeadModel, BertModel, BlenderbotForCausalLM, BlenderbotForConditionalGeneration, BlenderbotModel, BlenderbotSmallForCausalLM, BlenderbotSmallForConditionalGeneration, BlenderbotSmallModel, BloomForCausalLM, BloomForQuestionAnswering, BloomForSequenceClassification, BloomForTokenClassification, BloomModel, CLIPForImageClassification, CLIPModel, CLIPTextModel, CLIPTextModelWithProjection, CLIPVisionModel, CLIPVisionModelWithProjection, CohereForCausalLM, CohereModel, ConvNextBackbone, ConvNextForImageClassification, ConvNextModel, DebertaForMaskedLM, DebertaForQuestionAnswering, DebertaForSequenceClassification, DebertaForTokenClassification, DebertaModel, DebertaV2ForMaskedLM, DebertaV2ForMultipleChoice, DebertaV2ForQuestionAnswering, DebertaV2ForSequenceClassification, DebertaV2ForTokenClassification, DebertaV2Model, Dinov2Backbone, Dinov2ForImageClassification, Dinov2Model, DistilBertForMaskedLM, DistilBertForMultipleChoice, DistilBertForQuestionAnswering, DistilBertForSequenceClassification, DistilBertForTokenClassification, DistilBertModel, DonutSwinModel, ElectraForCausalLM, ElectraForMaskedLM, ElectraForMultipleChoice, ElectraForPreTraining, ElectraForQuestionAnswering, ElectraForSequenceClassification, ElectraForTokenClassification, ElectraModel, GPT2DoubleHeadsModel, GPT2ForQuestionAnswering, GPT2ForSequenceClassification, GPT2ForTokenClassification, GPT2LMHeadModel, GPT2Model, GPTJForCausalLM, GPTJForQuestionAnswering, GPTJForSequenceClassification, GPTJModel, GPTNeoForCausalLM, GPTNeoForQuestionAnswering, GPTNeoForSequenceClassification, GPTNeoForTokenClassification, GPTNeoModel, GitVisionModel, HieraBackbone, HieraForImageClassification, HieraForPreTraining, HieraModel, HubertForCTC, HubertForSequenceClassification, HubertModel, LayoutLMForMaskedLM, LayoutLMForQuestionAnswering, LayoutLMForSequenceClassification, LayoutLMForTokenClassification, LayoutLMModel, LlamaForCausalLM, LlamaForQuestionAnswering, LlamaForSequenceClassification, LlamaForTokenClassification, LlamaModel, LxmertForPreTraining, LxmertForQuestionAnswering, LxmertModel, M2M100ForConditionalGeneration, M2M100Model, MBartForCausalLM, MBartForConditionalGeneration, MBartForQuestionAnswering, MBartForSequenceClassification, MBartModel, MT5ForConditionalGeneration, MT5ForQuestionAnswering, MT5ForSequenceClassification, MT5ForTokenClassification, MT5Model, MarianForCausalLM, MarianMTModel, MarianModel, MegatronBertForCausalLM, MegatronBertForMaskedLM, MegatronBertForMultipleChoice, MegatronBertForNextSentencePrediction, MegatronBertForPreTraining, MegatronBertForQuestionAnswering, MegatronBertForSequenceClassification, MegatronBertForTokenClassification, MegatronBertModel, MistralForCausalLM, MistralForSequenceClassification, MistralForTokenClassification, MistralModel, MixtralForCausalLM, MixtralForSequenceClassification, MixtralForTokenClassification, MixtralModel, MobileBertForMaskedLM, MobileBertForMultipleChoice, MobileBertForNextSentencePrediction, MobileBertForPreTraining, MobileBertForQuestionAnswering, MobileBertForSequenceClassification, MobileBertForTokenClassification, MobileBertModel, NezhaForMaskedLM, NezhaForMultipleChoice, NezhaForNextSentencePrediction, NezhaForPreTraining, NezhaForQuestionAnswering, NezhaForSequenceClassification, NezhaForTokenClassification, NezhaModel, OPTForCausalLM, OPTForQuestionAnswering, OPTForSequenceClassification, OPTModel, PLBartForCausalLM, PLBartForConditionalGeneration, PLBartForSequenceClassification, PLBartModel, PeftModelForCausalLM, PeftModelForSeq2SeqLM, PegasusForCausalLM, PegasusForConditionalGeneration, PegasusModel, Qwen2ForCausalLM, Qwen2ForSequenceClassification, Qwen2ForTokenClassification, Qwen2Model, Qwen2MoeForCausalLM, Qwen2MoeForSequenceClassification, Qwen2MoeForTokenClassification, Qwen2MoeModel, ResNetBackbone, ResNetForImageClassification, ResNetModel, RobertaForCausalLM, RobertaForMaskedLM, RobertaForMultipleChoice, RobertaForQuestionAnswering, RobertaForSequenceClassification, RobertaForTokenClassification, RobertaModel, SegformerForImageClassification, SegformerForSemanticSegmentation, SegformerModel, Speech2Text2Decoder, Speech2Text2ForCausalLM, Speech2TextForConditionalGeneration, Speech2TextModel, SwinBackbone, SwinForImageClassification, SwinForMaskedImageModeling, SwinModel, T5ForConditionalGeneration, T5ForQuestionAnswering, T5ForSequenceClassification, T5ForTokenClassification, T5Model, TrOCRDecoder, TrOCRForCausalLM, ViTForImageClassification, ViTForMaskedImageModeling, ViTModel, Wav2Vec2ForCTC, Wav2Vec2ForMaskedLM, Wav2Vec2ForPreTraining, Wav2Vec2ForSequenceClassification, Wav2Vec2Model, XGLMForCausalLM, XGLMModel)', 'google/mobilenet_v2_1.0_224 batch=32 (NotImplementedError: Model MobileNetV2ForImageClassification is not supported yet, supported models: AlbertForMaskedLM, AlbertForMultipleChoice, AlbertForPreTraining, AlbertForQuestionAnswering, AlbertForSequenceClassification, AlbertForTokenClassification, AlbertModel, AltCLIPModel, AltCLIPTextModel, AltCLIPVisionModel, BartForCausalLM, BartForConditionalGeneration, BartForQuestionAnswering, BartForSequenceClassification, BartModel, BertForMaskedLM, BertForMultipleChoice, BertForNextSentencePrediction, BertForPreTraining, BertForQuestionAnswering, BertForSequenceClassification, BertForTokenClassification, BertLMHeadModel, BertModel, BlenderbotForCausalLM, BlenderbotForConditionalGeneration, BlenderbotModel, BlenderbotSmallForCausalLM, BlenderbotSmallForConditionalGeneration, BlenderbotSmallModel, BloomForCausalLM, BloomForQuestionAnswering, BloomForSequenceClassification, BloomForTokenClassification, BloomModel, CLIPForImageClassification, CLIPModel, CLIPTextModel, CLIPTextModelWithProjection, CLIPVisionModel, CLIPVisionModelWithProjection, CohereForCausalLM, CohereModel, ConvNextBackbone, ConvNextForImageClassification, ConvNextModel, DebertaForMaskedLM, DebertaForQuestionAnswering, DebertaForSequenceClassification, DebertaForTokenClassification, DebertaModel, DebertaV2ForMaskedLM, DebertaV2ForMultipleChoice, DebertaV2ForQuestionAnswering, DebertaV2ForSequenceClassification, DebertaV2ForTokenClassification, DebertaV2Model, Dinov2Backbone, Dinov2ForImageClassification, Dinov2Model, DistilBertForMaskedLM, DistilBertForMultipleChoice, DistilBertForQuestionAnswering, DistilBertForSequenceClassification, DistilBertForTokenClassification, DistilBertModel, DonutSwinModel, ElectraForCausalLM, ElectraForMaskedLM, ElectraForMultipleChoice, ElectraForPreTraining, ElectraForQuestionAnswering, ElectraForSequenceClassification, ElectraForTokenClassification, ElectraModel, GPT2DoubleHeadsModel, GPT2ForQuestionAnswering, GPT2ForSequenceClassification, GPT2ForTokenClassification, GPT2LMHeadModel, GPT2Model, GPTJForCausalLM, GPTJForQuestionAnswering, GPTJForSequenceClassification, GPTJModel, GPTNeoForCausalLM, GPTNeoForQuestionAnswering, GPTNeoForSequenceClassification, GPTNeoForTokenClassification, GPTNeoModel, GitVisionModel, HieraBackbone, HieraForImageClassification, HieraForPreTraining, HieraModel, HubertForCTC, HubertForSequenceClassification, HubertModel, LayoutLMForMaskedLM, LayoutLMForQuestionAnswering, LayoutLMForSequenceClassification, LayoutLMForTokenClassification, LayoutLMModel, LlamaForCausalLM, LlamaForQuestionAnswering, LlamaForSequenceClassification, LlamaForTokenClassification, LlamaModel, LxmertForPreTraining, LxmertForQuestionAnswering, LxmertModel, M2M100ForConditionalGeneration, M2M100Model, MBartForCausalLM, MBartForConditionalGeneration, MBartForQuestionAnswering, MBartForSequenceClassification, MBartModel, MT5ForConditionalGeneration, MT5ForQuestionAnswering, MT5ForSequenceClassification, MT5ForTokenClassification, MT5Model, MarianForCausalLM, MarianMTModel, MarianModel, MegatronBertForCausalLM, MegatronBertForMaskedLM, MegatronBertForMultipleChoice, MegatronBertForNextSentencePrediction, MegatronBertForPreTraining, MegatronBertForQuestionAnswering, MegatronBertForSequenceClassification, MegatronBertForTokenClassification, MegatronBertModel, MistralForCausalLM, MistralForSequenceClassification, MistralForTokenClassification, MistralModel, MixtralForCausalLM, MixtralForSequenceClassification, MixtralForTokenClassification, MixtralModel, MobileBertForMaskedLM, MobileBertForMultipleChoice, MobileBertForNextSentencePrediction, MobileBertForPreTraining, MobileBertForQuestionAnswering, MobileBertForSequenceClassification, MobileBertForTokenClassification, MobileBertModel, NezhaForMaskedLM, NezhaForMultipleChoice, NezhaForNextSentencePrediction, NezhaForPreTraining, NezhaForQuestionAnswering, NezhaForSequenceClassification, NezhaForTokenClassification, NezhaModel, OPTForCausalLM, OPTForQuestionAnswering, OPTForSequenceClassification, OPTModel, PLBartForCausalLM, PLBartForConditionalGeneration, PLBartForSequenceClassification, PLBartModel, PeftModelForCausalLM, PeftModelForSeq2SeqLM, PegasusForCausalLM, PegasusForConditionalGeneration, PegasusModel, Qwen2ForCausalLM, Qwen2ForSequenceClassification, Qwen2ForTokenClassification, Qwen2Model, Qwen2MoeForCausalLM, Qwen2MoeForSequenceClassification, Qwen2MoeForTokenClassification, Qwen2MoeModel, ResNetBackbone, ResNetForImageClassification, ResNetModel, RobertaForCausalLM, RobertaForMaskedLM, RobertaForMultipleChoice, RobertaForQuestionAnswering, RobertaForSequenceClassification, RobertaForTokenClassification, RobertaModel, SegformerForImageClassification, SegformerForSemanticSegmentation, SegformerModel, Speech2Text2Decoder, Speech2Text2ForCausalLM, Speech2TextForConditionalGeneration, Speech2TextModel, SwinBackbone, SwinForImageClassification, SwinForMaskedImageModeling, SwinModel, T5ForConditionalGeneration, T5ForQuestionAnswering, T5ForSequenceClassification, T5ForTokenClassification, T5Model, TrOCRDecoder, TrOCRForCausalLM, ViTForImageClassification, ViTForMaskedImageModeling, ViTModel, Wav2Vec2ForCTC, Wav2Vec2ForMaskedLM, Wav2Vec2ForPreTraining, Wav2Vec2ForSequenceClassification, Wav2Vec2Model, XGLMForCausalLM, XGLMModel)', 'google/mobilenet_v2_1.0_224 batch=64 (NotImplementedError: Model MobileNetV2ForImageClassification is not supported yet, supported models: AlbertForMaskedLM, AlbertForMultipleChoice, AlbertForPreTraining, AlbertForQuestionAnswering, AlbertForSequenceClassification, AlbertForTokenClassification, AlbertModel, AltCLIPModel, AltCLIPTextModel, AltCLIPVisionModel, BartForCausalLM, BartForConditionalGeneration, BartForQuestionAnswering, BartForSequenceClassification, BartModel, BertForMaskedLM, BertForMultipleChoice, BertForNextSentencePrediction, BertForPreTraining, BertForQuestionAnswering, BertForSequenceClassification, BertForTokenClassification, BertLMHeadModel, BertModel, BlenderbotForCausalLM, BlenderbotForConditionalGeneration, BlenderbotModel, BlenderbotSmallForCausalLM, BlenderbotSmallForConditionalGeneration, BlenderbotSmallModel, BloomForCausalLM, BloomForQuestionAnswering, BloomForSequenceClassification, BloomForTokenClassification, BloomModel, CLIPForImageClassification, CLIPModel, CLIPTextModel, CLIPTextModelWithProjection, CLIPVisionModel, CLIPVisionModelWithProjection, CohereForCausalLM, CohereModel, ConvNextBackbone, ConvNextForImageClassification, ConvNextModel, DebertaForMaskedLM, DebertaForQuestionAnswering, DebertaForSequenceClassification, DebertaForTokenClassification, DebertaModel, DebertaV2ForMaskedLM, DebertaV2ForMultipleChoice, DebertaV2ForQuestionAnswering, DebertaV2ForSequenceClassification, DebertaV2ForTokenClassification, DebertaV2Model, Dinov2Backbone, Dinov2ForImageClassification, Dinov2Model, DistilBertForMaskedLM, DistilBertForMultipleChoice, DistilBertForQuestionAnswering, DistilBertForSequenceClassification, DistilBertForTokenClassification, DistilBertModel, DonutSwinModel, ElectraForCausalLM, ElectraForMaskedLM, ElectraForMultipleChoice, ElectraForPreTraining, ElectraForQuestionAnswering, ElectraForSequenceClassification, ElectraForTokenClassification, ElectraModel, GPT2DoubleHeadsModel, GPT2ForQuestionAnswering, GPT2ForSequenceClassification, GPT2ForTokenClassification, GPT2LMHeadModel, GPT2Model, GPTJForCausalLM, GPTJForQuestionAnswering, GPTJForSequenceClassification, GPTJModel, GPTNeoForCausalLM, GPTNeoForQuestionAnswering, GPTNeoForSequenceClassification, GPTNeoForTokenClassification, GPTNeoModel, GitVisionModel, HieraBackbone, HieraForImageClassification, HieraForPreTraining, HieraModel, HubertForCTC, HubertForSequenceClassification, HubertModel, LayoutLMForMaskedLM, LayoutLMForQuestionAnswering, LayoutLMForSequenceClassification, LayoutLMForTokenClassification, LayoutLMModel, LlamaForCausalLM, LlamaForQuestionAnswering, LlamaForSequenceClassification, LlamaForTokenClassification, LlamaModel, LxmertForPreTraining, LxmertForQuestionAnswering, LxmertModel, M2M100ForConditionalGeneration, M2M100Model, MBartForCausalLM, MBartForConditionalGeneration, MBartForQuestionAnswering, MBartForSequenceClassification, MBartModel, MT5ForConditionalGeneration, MT5ForQuestionAnswering, MT5ForSequenceClassification, MT5ForTokenClassification, MT5Model, MarianForCausalLM, MarianMTModel, MarianModel, MegatronBertForCausalLM, MegatronBertForMaskedLM, MegatronBertForMultipleChoice, MegatronBertForNextSentencePrediction, MegatronBertForPreTraining, MegatronBertForQuestionAnswering, MegatronBertForSequenceClassification, MegatronBertForTokenClassification, MegatronBertModel, MistralForCausalLM, MistralForSequenceClassification, MistralForTokenClassification, MistralModel, MixtralForCausalLM, MixtralForSequenceClassification, MixtralForTokenClassification, MixtralModel, MobileBertForMaskedLM, MobileBertForMultipleChoice, MobileBertForNextSentencePrediction, MobileBertForPreTraining, MobileBertForQuestionAnswering, MobileBertForSequenceClassification, MobileBertForTokenClassification, MobileBertModel, NezhaForMaskedLM, NezhaForMultipleChoice, NezhaForNextSentencePrediction, NezhaForPreTraining, NezhaForQuestionAnswering, NezhaForSequenceClassification, NezhaForTokenClassification, NezhaModel, OPTForCausalLM, OPTForQuestionAnswering, OPTForSequenceClassification, OPTModel, PLBartForCausalLM, PLBartForConditionalGeneration, PLBartForSequenceClassification, PLBartModel, PeftModelForCausalLM, PeftModelForSeq2SeqLM, PegasusForCausalLM, PegasusForConditionalGeneration, PegasusModel, Qwen2ForCausalLM, Qwen2ForSequenceClassification, Qwen2ForTokenClassification, Qwen2Model, Qwen2MoeForCausalLM, Qwen2MoeForSequenceClassification, Qwen2MoeForTokenClassification, Qwen2MoeModel, ResNetBackbone, ResNetForImageClassification, ResNetModel, RobertaForCausalLM, RobertaForMaskedLM, RobertaForMultipleChoice, RobertaForQuestionAnswering, RobertaForSequenceClassification, RobertaForTokenClassification, RobertaModel, SegformerForImageClassification, SegformerForSemanticSegmentation, SegformerModel, Speech2Text2Decoder, Speech2Text2ForCausalLM, Speech2TextForConditionalGeneration, Speech2TextModel, SwinBackbone, SwinForImageClassification, SwinForMaskedImageModeling, SwinModel, T5ForConditionalGeneration, T5ForQuestionAnswering, T5ForSequenceClassification, T5ForTokenClassification, T5Model, TrOCRDecoder, TrOCRForCausalLM, ViTForImageClassification, ViTForMaskedImageModeling, ViTModel, Wav2Vec2ForCTC, Wav2Vec2ForMaskedLM, Wav2Vec2ForPreTraining, Wav2Vec2ForSequenceClassification, Wav2Vec2Model, XGLMForCausalLM, XGLMModel)', 'google/mobilenet_v2_1.0_224 batch=128 (NotImplementedError: Model MobileNetV2ForImageClassification is not supported yet, supported models: AlbertForMaskedLM, AlbertForMultipleChoice, AlbertForPreTraining, AlbertForQuestionAnswering, AlbertForSequenceClassification, AlbertForTokenClassification, AlbertModel, AltCLIPModel, AltCLIPTextModel, AltCLIPVisionModel, BartForCausalLM, BartForConditionalGeneration, BartForQuestionAnswering, BartForSequenceClassification, BartModel, BertForMaskedLM, BertForMultipleChoice, BertForNextSentencePrediction, BertForPreTraining, BertForQuestionAnswering, BertForSequenceClassification, BertForTokenClassification, BertLMHeadModel, BertModel, BlenderbotForCausalLM, BlenderbotForConditionalGeneration, BlenderbotModel, BlenderbotSmallForCausalLM, BlenderbotSmallForConditionalGeneration, BlenderbotSmallModel, BloomForCausalLM, BloomForQuestionAnswering, BloomForSequenceClassification, BloomForTokenClassification, BloomModel, CLIPForImageClassification, CLIPModel, CLIPTextModel, CLIPTextModelWithProjection, CLIPVisionModel, CLIPVisionModelWithProjection, CohereForCausalLM, CohereModel, ConvNextBackbone, ConvNextForImageClassification, ConvNextModel, DebertaForMaskedLM, DebertaForQuestionAnswering, DebertaForSequenceClassification, DebertaForTokenClassification, DebertaModel, DebertaV2ForMaskedLM, DebertaV2ForMultipleChoice, DebertaV2ForQuestionAnswering, DebertaV2ForSequenceClassification, DebertaV2ForTokenClassification, DebertaV2Model, Dinov2Backbone, Dinov2ForImageClassification, Dinov2Model, DistilBertForMaskedLM, DistilBertForMultipleChoice, DistilBertForQuestionAnswering, DistilBertForSequenceClassification, DistilBertForTokenClassification, DistilBertModel, DonutSwinModel, ElectraForCausalLM, ElectraForMaskedLM, ElectraForMultipleChoice, ElectraForPreTraining, ElectraForQuestionAnswering, ElectraForSequenceClassification, ElectraForTokenClassification, ElectraModel, GPT2DoubleHeadsModel, GPT2ForQuestionAnswering, GPT2ForSequenceClassification, GPT2ForTokenClassification, GPT2LMHeadModel, GPT2Model, GPTJForCausalLM, GPTJForQuestionAnswering, GPTJForSequenceClassification, GPTJModel, GPTNeoForCausalLM, GPTNeoForQuestionAnswering, GPTNeoForSequenceClassification, GPTNeoForTokenClassification, GPTNeoModel, GitVisionModel, HieraBackbone, HieraForImageClassification, HieraForPreTraining, HieraModel, HubertForCTC, HubertForSequenceClassification, HubertModel, LayoutLMForMaskedLM, LayoutLMForQuestionAnswering, LayoutLMForSequenceClassification, LayoutLMForTokenClassification, LayoutLMModel, LlamaForCausalLM, LlamaForQuestionAnswering, LlamaForSequenceClassification, LlamaForTokenClassification, LlamaModel, LxmertForPreTraining, LxmertForQuestionAnswering, LxmertModel, M2M100ForConditionalGeneration, M2M100Model, MBartForCausalLM, MBartForConditionalGeneration, MBartForQuestionAnswering, MBartForSequenceClassification, MBartModel, MT5ForConditionalGeneration, MT5ForQuestionAnswering, MT5ForSequenceClassification, MT5ForTokenClassification, MT5Model, MarianForCausalLM, MarianMTModel, MarianModel, MegatronBertForCausalLM, MegatronBertForMaskedLM, MegatronBertForMultipleChoice, MegatronBertForNextSentencePrediction, MegatronBertForPreTraining, MegatronBertForQuestionAnswering, MegatronBertForSequenceClassification, MegatronBertForTokenClassification, MegatronBertModel, MistralForCausalLM, MistralForSequenceClassification, MistralForTokenClassification, MistralModel, MixtralForCausalLM, MixtralForSequenceClassification, MixtralForTokenClassification, MixtralModel, MobileBertForMaskedLM, MobileBertForMultipleChoice, MobileBertForNextSentencePrediction, MobileBertForPreTraining, MobileBertForQuestionAnswering, MobileBertForSequenceClassification, MobileBertForTokenClassification, MobileBertModel, NezhaForMaskedLM, NezhaForMultipleChoice, NezhaForNextSentencePrediction, NezhaForPreTraining, NezhaForQuestionAnswering, NezhaForSequenceClassification, NezhaForTokenClassification, NezhaModel, OPTForCausalLM, OPTForQuestionAnswering, OPTForSequenceClassification, OPTModel, PLBartForCausalLM, PLBartForConditionalGeneration, PLBartForSequenceClassification, PLBartModel, PeftModelForCausalLM, PeftModelForSeq2SeqLM, PegasusForCausalLM, PegasusForConditionalGeneration, PegasusModel, Qwen2ForCausalLM, Qwen2ForSequenceClassification, Qwen2ForTokenClassification, Qwen2Model, Qwen2MoeForCausalLM, Qwen2MoeForSequenceClassification, Qwen2MoeForTokenClassification, Qwen2MoeModel, ResNetBackbone, ResNetForImageClassification, ResNetModel, RobertaForCausalLM, RobertaForMaskedLM, RobertaForMultipleChoice, RobertaForQuestionAnswering, RobertaForSequenceClassification, RobertaForTokenClassification, RobertaModel, SegformerForImageClassification, SegformerForSemanticSegmentation, SegformerModel, Speech2Text2Decoder, Speech2Text2ForCausalLM, Speech2TextForConditionalGeneration, Speech2TextModel, SwinBackbone, SwinForImageClassification, SwinForMaskedImageModeling, SwinModel, T5ForConditionalGeneration, T5ForQuestionAnswering, T5ForSequenceClassification, T5ForTokenClassification, T5Model, TrOCRDecoder, TrOCRForCausalLM, ViTForImageClassification, ViTForMaskedImageModeling, ViTModel, Wav2Vec2ForCTC, Wav2Vec2ForMaskedLM, Wav2Vec2ForPreTraining, Wav2Vec2ForSequenceClassification, Wav2Vec2Model, XGLMForCausalLM, XGLMModel)']

## 6. 2라운드 대조 (schema v7)

오차 = (예측 − 실측) ÷ 실측. 처리량 오차는 **측정 기준(`measured_basis`)** 에 따른다: `single` = 2라운드 그 외 조건(A, 측정 5회 중앙값), `steady` = C 를 잰 대표 조건. 2라운드의 처리량 오차는 single 기준이다 — 1라운드에서 C/A ≈ 1 을 확인했기 때문 (대표 조건 C/A 는 `analyze` 의 `representative_ca.md`). p90 오차는 기록만 하고 요약 판정에 쓰지 않는다 (예측기가 `p90_status=diagnostic_uncalibrated` 로 표시).
지연은 배치 하나의 처리 시간이다. 요청이 대기열에서 기다리는 시간은 포함하지 않는다.

### 6.1 generate — 요청 지연·prefill·decode 상세

| model | batch | 기준 | 예측 지연 | 실측 지연 | 지연 오차 | prefill 예측/실측 | prefill 오차 | decode 예측/실측 | decode 오차 | TPOT 오차 | 처리량 오차 | 비고 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=128] | 1 | single | 1799.1 | 1657.3 | +8.6% | 12.8/13.2 | -3.1% | 1786.3/1643.9 | +8.7% | +8.7% | -7.9% |  |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=128] | 8 | single | 1861.0 | 1714.9 | +8.5% | 17.0/17.3 | -1.7% | 1844.0/1697.4 | +8.6% | +8.6% | -7.8% |  |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=128] | 16 | single | 1868.3 | 1707.8 | +9.4% | 26.5/26.3 | +0.7% | 1841.8/1681.2 | +9.6% | +9.6% | -8.6% |  |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=128] | 32 | single | 1856.1 | 1739.2 | +6.7% | 47.9/49.3 | -2.7% | 1808.1/1689.7 | +7.0% | +7.0% | -6.3% |  |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=128] | 64 | single | 1918.0 | 1780.6 | +7.7% | 91.3/93.0 | -1.9% | 1826.7/1687.5 | +8.3% | +8.3% | -7.2% |  |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=128] | 128 | single | 2148.9 | 2136.8 | +0.6% | 196.8/191.0 | +3.1% | 1952.1/1945.2 | +0.4% | +0.4% | -0.6% |  |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=256] | 1 | single | 1796.5 | 1637.0 | +9.7% | 12.8/13.1 | -2.0% | 1783.7/1623.7 | +9.9% | +9.9% | -8.9% |  |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=256] | 8 | single | 1855.7 | 1723.4 | +7.7% | 27.2/26.4 | +2.9% | 1828.5/1696.8 | +7.8% | +7.8% | -7.1% |  |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=256] | 16 | single | 1876.9 | 1760.7 | +6.6% | 50.0/49.3 | +1.4% | 1826.9/1711.2 | +6.8% | +6.8% | -6.2% |  |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=256] | 32 | steady | 1902.9 | 1785.7 | +6.6% | 95.2/93.8 | +1.5% | 1807.7/1691.6 | +6.9% | +6.9% | -6.2% |  |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=256] | 64 | single | 2059.7 | 1846.1 | +11.6% | 210.1/191.3 | +9.8% | 1849.6/1654.6 | +11.8% | +11.8% | -10.4% |  |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=256] | 128 | single | 2638.6 | 3038.2 | -13.2% | 429.2/396.2 | +8.3% | 2209.4/2641.7 | -16.4% | -16.4% | +15.1% |  |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=512] | 1 | single | 1768.7 | 1634.7 | +8.2% | 13.9/12.7 | +9.2% | 1754.8/1621.7 | +8.2% | +8.2% | -7.6% |  |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=512] | 8 | single | 1832.5 | 1719.8 | +6.6% | 53.9/49.8 | +8.3% | 1778.5/1669.6 | +6.5% | +6.5% | -6.2% |  |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=512] | 16 | single | 1893.6 | 1781.1 | +6.3% | 110.3/96.0 | +14.9% | 1783.2/1684.9 | +5.8% | +5.8% | -5.9% |  |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=512] | 32 | single | 2046.1 | 1809.4 | +13.1% | 231.6/192.2 | +20.5% | 1814.5/1617.0 | +12.2% | +12.2% | -11.6% |  |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=512] | 64 | single | 2446.5 | 2620.2 | -6.6% | 471.7/396.9 | +18.8% | 1974.7/2223.0 | -11.2% | -11.2% | +7.1% |  |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=512] | 128 | single | 3710.9 | 4849.4 | -23.5% | 943.1/783.2 | +20.4% | 2767.7/4066.0 | -31.9% | -31.9% | +30.7% |  |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=128] | 1 | single | 3596.7 | 3295.1 | +9.2% | 12.8/13.2 | -2.9% | 3583.9/3281.6 | +9.2% | +9.2% | -8.4% |  |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=128] | 8 | single | 3704.0 | 3405.4 | +8.8% | 17.0/17.3 | -2.1% | 3687.0/3387.8 | +8.8% | +8.8% | -8.1% |  |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=128] | 16 | single | 3709.7 | 3399.6 | +9.1% | 26.5/26.3 | +0.6% | 3683.2/3373.0 | +9.2% | +9.2% | -8.4% |  |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=128] | 32 | single | 3678.0 | 3442.7 | +6.8% | 47.9/49.4 | -3.0% | 3630.0/3393.0 | +7.0% | +7.0% | -6.4% |  |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=128] | 64 | single | 3782.1 | 3457.0 | +9.4% | 91.3/93.0 | -1.8% | 3690.8/3363.9 | +9.7% | +9.7% | -8.6% |  |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=128] | 128 | single | 4374.6 | 4773.2 | -8.3% | 196.8/191.2 | +3.0% | 4177.8/4581.7 | -8.8% | -8.8% | +9.1% |  |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=256] | 1 | single | 3591.5 | 3319.1 | +8.2% | 12.8/13.3 | -3.6% | 3578.7/3305.6 | +8.3% | +8.3% | -7.6% |  |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=256] | 8 | single | 3683.0 | 3421.3 | +7.6% | 27.2/26.4 | +2.7% | 3655.8/3394.6 | +7.7% | +7.7% | -7.1% |  |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=256] | 16 | single | 3703.2 | 3463.1 | +6.9% | 50.0/49.4 | +1.3% | 3653.2/3413.4 | +7.0% | +7.0% | -6.5% |  |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=256] | 32 | single | 3724.3 | 3455.7 | +7.8% | 95.2/94.6 | +0.7% | 3629.1/3360.7 | +8.0% | +8.0% | -7.2% |  |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=256] | 64 | single | 3946.9 | 3718.1 | +6.2% | 210.1/191.0 | +10.0% | 3736.8/3527.5 | +5.9% | +5.9% | -5.8% |  |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=256] | 128 | single | 5123.6 | 6427.0 | -20.3% | 429.2/396.4 | +8.3% | 4694.4/6030.3 | -22.2% | -22.2% | +25.4% |  |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=512] | 1 | single | 3538.9 | 3287.5 | +7.6% | 13.9/12.9 | +7.9% | 3524.9/3274.3 | +7.7% | +7.7% | -7.1% |  |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=512] | 8 | single | 3625.0 | 3418.1 | +6.1% | 53.9/49.8 | +8.2% | 3571.0/3367.8 | +6.0% | +6.0% | -5.7% |  |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=512] | 16 | single | 3701.1 | 3516.0 | +5.3% | 110.3/95.5 | +15.5% | 3590.8/3419.4 | +5.0% | +5.0% | -5.0% |  |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=512] | 32 | single | 3943.5 | 3493.3 | +12.9% | 231.6/191.6 | +20.9% | 3711.9/3301.4 | +12.4% | +12.4% | -11.4% |  |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=512] | 64 | single | 4621.5 | 5220.1 | -11.5% | 471.7/396.5 | +19.0% | 4149.7/4823.2 | -14.0% | -14.0% | +13.0% |  |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=512] | 128 | single | 6847.9 | 9622.0 | -28.8% | 943.1/783.9 | +20.3% | 5904.8/8838.0 | -33.2% | -33.2% | +40.5% |  |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=128] | 1 | single | 7185.9 | 6643.8 | +8.2% | 12.8/13.4 | -4.3% | 7173.1/6630.1 | +8.2% | +8.2% | -7.5% |  |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=128] | 8 | single | 7350.5 | 6815.2 | +7.9% | 17.0/17.5 | -2.8% | 7333.6/6797.5 | +7.9% | +7.9% | -7.3% |  |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=128] | 16 | single | 7358.5 | 6815.1 | +8.0% | 26.5/26.5 | -0.1% | 7332.0/6788.3 | +8.0% | +8.0% | -7.4% |  |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=128] | 32 | single | 7353.2 | 6799.5 | +8.1% | 47.9/49.3 | -2.8% | 7305.2/6749.9 | +8.2% | +8.2% | -7.5% |  |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=128] | 64 | single | 7658.9 | 7568.0 | +1.2% | 91.3/92.1 | -0.9% | 7567.6/7475.6 | +1.2% | +1.2% | -1.2% |  |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=128] | 128 | single | 9647.9 | 12267.1 | -21.4% | 196.8/190.7 | +3.2% | 9451.0/12076.1 | -21.7% | -21.7% | +27.1% |  |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=256] | 1 | single | 7182.0 | 6624.4 | +8.4% | 12.8/13.3 | -3.7% | 7169.2/6610.7 | +8.4% | +8.4% | -7.8% |  |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=256] | 8 | single | 7321.5 | 6826.2 | +7.3% | 27.2/26.6 | +2.2% | 7294.3/6799.3 | +7.3% | +7.3% | -6.8% |  |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=256] | 16 | single | 7356.4 | 6890.3 | +6.8% | 50.0/49.5 | +1.0% | 7306.4/6840.4 | +6.8% | +6.8% | -6.3% |  |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=256] | 32 | single | 7498.6 | 6767.2 | +10.8% | 95.2/93.0 | +2.4% | 7403.3/6674.1 | +10.9% | +10.9% | -9.8% |  |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=256] | 64 | single | 8111.5 | 8551.9 | -5.1% | 210.1/190.6 | +10.2% | 7901.4/8361.1 | -5.5% | -5.5% | +5.4% |  |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=256] | 128 | single | 11048.9 | 15296.0 | -27.8% | 429.2/397.1 | +8.1% | 10619.7/14898.5 | -28.7% | -28.7% | +38.4% |  |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=512] | 1 | single | 7083.8 | 6618.5 | +7.0% | 13.9/13.2 | +5.7% | 7069.9/6605.1 | +7.0% | +7.0% | -6.6% |  |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=512] | 8 | single | 7209.8 | 6863.3 | +5.0% | 53.9/50.0 | +7.8% | 7155.8/6813.0 | +5.0% | +5.0% | -4.8% |  |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=512] | 16 | single | 7346.9 | 7009.9 | +4.8% | 110.3/95.0 | +16.1% | 7236.6/6914.6 | +4.7% | +4.7% | -4.6% |  |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=512] | 32 | single | 7944.9 | 7130.9 | +11.4% | 231.6/191.6 | +20.9% | 7713.3/6939.1 | +11.2% | +11.2% | -10.2% |  |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=512] | 64 | single | 9528.0 | 11524.7 | -17.3% | 471.7/397.0 | +18.8% | 9056.2/11127.1 | -18.6% | -18.6% | +21.0% |  |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=512] | 128 | single | 14168.8 | 21186.4 | -33.1% | 943.1/784.9 | +20.2% | 13225.6/20401.0 | -35.2% | -35.2% | +49.5% |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=128] | 1 | single | 1428.4 | 1273.6 | +12.2% | 10.4/10.6 | -2.4% | 1418.0/1262.7 | +12.3% | +12.3% | -10.8% |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=128] | 8 | single | 1450.5 | 1322.9 | +9.6% | 13.3/11.7 | +13.5% | 1437.1/1310.8 | +9.6% | +9.6% | -8.8% |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=128] | 16 | single | 1449.6 | 1326.4 | +9.3% | 19.9/20.6 | -3.4% | 1429.7/1305.6 | +9.5% | +9.5% | -8.5% |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=128] | 32 | single | 1490.6 | 1376.0 | +8.3% | 35.8/36.6 | -2.2% | 1454.9/1339.2 | +8.6% | +8.6% | -7.7% |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=128] | 64 | single | 1514.9 | 1358.7 | +11.5% | 74.7/65.9 | +13.3% | 1440.2/1292.7 | +11.4% | +11.4% | -10.3% |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=128] | 128 | single | 1748.7 | 1710.6 | +2.2% | 172.8/154.5 | +11.9% | 1575.8/1555.8 | +1.3% | +1.3% | -2.2% |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=256] | 1 | single | 1429.6 | 1281.5 | +11.6% | 10.5/10.4 | +0.4% | 1419.2/1270.9 | +11.7% | +11.7% | -10.4% |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=256] | 8 | single | 1468.3 | 1315.0 | +11.7% | 21.1/20.6 | +2.5% | 1447.2/1294.2 | +11.8% | +11.8% | -10.4% |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=256] | 16 | single | 1468.8 | 1337.7 | +9.8% | 41.6/36.6 | +13.5% | 1427.3/1300.9 | +9.7% | +9.7% | -8.9% |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=256] | 32 | steady | 1532.8 | 1395.9 | +9.8% | 89.1/67.2 | +32.6% | 1443.6/1328.3 | +8.7% | +8.7% | -8.9% |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=256] | 64 | single | 1667.3 | 1492.8 | +11.7% | 194.1/154.3 | +25.8% | 1473.1/1338.3 | +10.1% | +10.1% | -10.5% |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=256] | 128 | single | 2236.9 | 2569.9 | -13.0% | 393.0/312.1 | +25.9% | 1843.8/2257.5 | -18.3% | -18.3% | +14.9% |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=512] | 1 | single | 1408.3 | 1277.9 | +10.2% | 10.9/10.2 | +6.4% | 1397.4/1267.3 | +10.3% | +10.3% | -9.3% |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=512] | 8 | single | 1492.8 | 1334.4 | +11.9% | 55.8/37.1 | +50.4% | 1437.0/1297.0 | +10.8% | +10.8% | -10.6% |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=512] | 16 | single | 1518.5 | 1370.0 | +10.8% | 113.0/67.4 | +67.6% | 1405.5/1302.5 | +7.9% | +7.9% | -9.8% |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=512] | 32 | single | 1673.8 | 1425.6 | +17.4% | 239.7/154.5 | +55.1% | 1434.1/1270.9 | +12.8% | +12.8% | -14.8% |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=512] | 64 | single | 2094.0 | 2347.8 | -10.8% | 484.2/312.1 | +55.2% | 1609.8/2035.6 | -20.9% | -20.9% | +12.1% |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=512] | 128 | single | 3379.3 | 4241.7 | -20.3% | 966.9/619.7 | +56.0% | 2412.3/3621.8 | -33.4% | -33.4% | +25.5% |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=128] | 1 | single | 2857.9 | 2551.8 | +12.0% | 10.4/10.6 | -2.1% | 2847.5/2540.9 | +12.1% | +12.1% | -10.7% |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=128] | 8 | single | 2908.6 | 2617.5 | +11.1% | 13.3/11.8 | +13.1% | 2895.3/2605.5 | +11.1% | +11.1% | -10.0% |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=128] | 16 | single | 2887.6 | 2635.1 | +9.6% | 19.9/20.6 | -3.7% | 2867.8/2614.2 | +9.7% | +9.7% | -8.7% |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=128] | 32 | single | 2945.6 | 2705.9 | +8.9% | 35.8/36.6 | -2.4% | 2909.8/2669.0 | +9.0% | +9.0% | -8.1% |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=128] | 64 | single | 2999.4 | 2700.5 | +11.1% | 74.7/65.8 | +13.6% | 2924.7/2634.5 | +11.0% | +11.0% | -10.0% |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=128] | 128 | single | 3605.9 | 3981.5 | -9.4% | 172.8/154.0 | +12.2% | 3433.1/3827.3 | -10.3% | -10.3% | +10.4% |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=256] | 1 | single | 2860.2 | 2567.9 | +11.4% | 10.5/10.5 | -0.6% | 2849.8/2557.1 | +11.4% | +11.4% | -10.2% |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=256] | 8 | single | 2936.4 | 2629.7 | +11.7% | 21.1/20.6 | +2.1% | 2915.3/2608.7 | +11.8% | +11.8% | -10.4% |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=256] | 16 | single | 2904.1 | 2668.4 | +8.8% | 41.6/36.8 | +13.0% | 2862.6/2631.3 | +8.8% | +8.8% | -8.1% |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=256] | 32 | single | 2976.4 | 2729.3 | +9.1% | 89.1/66.4 | +34.2% | 2887.2/2663.1 | +8.4% | +8.4% | -8.3% |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=256] | 64 | single | 3184.9 | 3192.9 | -0.3% | 194.1/154.4 | +25.7% | 2990.8/3038.3 | -1.6% | -1.6% | +0.3% |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=256] | 128 | single | 4364.2 | 5535.3 | -21.2% | 393.0/312.3 | +25.9% | 3971.2/5222.8 | -24.0% | -24.0% | +26.8% |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=512] | 1 | single | 2816.7 | 2547.3 | +10.6% | 10.9/10.3 | +5.8% | 2805.8/2536.7 | +10.6% | +10.6% | -9.6% |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=512] | 8 | single | 2939.3 | 2632.6 | +11.7% | 55.8/37.1 | +50.5% | 2883.5/2595.4 | +11.1% | +11.1% | -10.4% |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=512] | 16 | single | 2945.9 | 2664.2 | +10.6% | 113.0/66.8 | +69.2% | 2832.9/2597.1 | +9.1% | +9.1% | -9.6% |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=512] | 32 | single | 3180.4 | 2799.4 | +13.6% | 239.7/154.5 | +55.1% | 2940.7/2644.6 | +11.2% | +11.2% | -12.0% |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=512] | 64 | single | 3896.0 | 4742.8 | -17.9% | 484.2/312.3 | +55.0% | 3411.8/4430.2 | -23.0% | -23.0% | +21.7% |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=512] | 128 | single | 6147.5 | 8551.3 | -28.1% | 966.9/620.7 | +55.8% | 5180.6/7930.7 | -34.7% | -34.7% | +39.1% |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=128] | 1 | single | 5717.7 | 5163.8 | +10.7% | 10.4/10.8 | -4.0% | 5707.3/5152.8 | +10.8% | +10.8% | -9.7% |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=128] | 8 | single | 5848.4 | 5300.9 | +10.3% | 13.3/11.9 | +11.5% | 5835.1/5288.7 | +10.3% | +10.3% | -9.4% |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=128] | 16 | single | 5760.8 | 5323.0 | +8.2% | 19.9/20.8 | -4.2% | 5740.9/5302.0 | +8.3% | +8.3% | -7.6% |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=128] | 32 | single | 5855.8 | 5355.0 | +9.4% | 35.8/36.3 | -1.5% | 5820.0/5318.4 | +9.4% | +9.4% | -8.6% |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=128] | 64 | single | 6139.6 | 6473.4 | -5.2% | 74.7/65.3 | +14.4% | 6064.9/6407.1 | -5.3% | -5.3% | +5.4% |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=128] | 128 | single | 8164.1 | 10603.6 | -23.0% | 172.8/154.3 | +12.0% | 7991.2/10448.9 | -23.5% | -23.5% | +29.9% |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=256] | 1 | single | 5721.7 | 5118.8 | +11.8% | 10.5/10.6 | -1.7% | 5711.2/5107.9 | +11.8% | +11.8% | -10.5% |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=256] | 8 | single | 5878.6 | 5219.9 | +12.6% | 21.1/20.8 | +1.6% | 5857.5/5198.8 | +12.7% | +12.7% | -11.2% |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=256] | 16 | single | 5789.3 | 5247.2 | +10.3% | 41.6/36.8 | +12.8% | 5747.8/5210.1 | +10.3% | +10.3% | -9.4% |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=256] | 32 | single | 5969.7 | 5360.7 | +11.4% | 89.1/66.0 | +35.0% | 5880.5/5294.5 | +11.1% | +11.1% | -10.2% |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=256] | 64 | single | 6610.2 | 7639.7 | -13.5% | 194.1/154.0 | +26.1% | 6416.0/7485.4 | -14.3% | -14.3% | +15.6% |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=256] | 128 | single | 9564.0 | 13501.2 | -29.2% | 393.0/312.8 | +25.6% | 9171.0/13188.0 | -30.5% | -30.5% | +41.2% |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=512] | 1 | single | 5633.5 | 5180.1 | +8.8% | 10.9/10.6 | +3.2% | 5622.6/5169.3 | +8.8% | +8.8% | -8.0% |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=512] | 8 | single | 5827.1 | 5332.0 | +9.3% | 55.8/37.1 | +50.5% | 5771.3/5294.4 | +9.0% | +9.0% | -8.5% |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=512] | 16 | single | 5833.1 | 5294.3 | +10.2% | 113.0/66.5 | +70.0% | 5720.1/5227.7 | +9.4% | +9.4% | -9.2% |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=512] | 32 | single | 6378.0 | 6108.4 | +4.4% | 239.7/154.0 | +55.7% | 6138.3/5954.0 | +3.1% | +3.1% | -4.2% |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=512] | 64 | single | 8040.4 | 10564.9 | -23.9% | 484.2/312.7 | +54.9% | 7556.2/10252.0 | -26.3% | -26.3% | +31.4% |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=512] | 128 | single | 12698.6 | 19150.4 | -33.7% | 966.9/621.3 | +55.6% | 11731.7/18528.8 | -36.7% | -36.7% | +50.8% |  |
| facebook/opt-125m [max_new_tokens=128, seq_len=128] | 1 | single | 405.8 | 490.4 | -17.3% | 3.6/4.9 | -27.2% | 402.2/485.2 | -17.1% | -17.1% | +20.9% |  |
| facebook/opt-125m [max_new_tokens=128, seq_len=128] | 8 | single | 420.3 | 497.5 | -15.5% | 4.0/4.8 | -17.3% | 416.3/492.4 | -15.5% | -15.5% | +18.4% |  |
| facebook/opt-125m [max_new_tokens=128, seq_len=128] | 16 | single | 419.9 | 501.5 | -16.3% | 4.4/5.7 | -21.8% | 415.4/495.5 | -16.2% | -16.2% | +19.4% |  |
| facebook/opt-125m [max_new_tokens=128, seq_len=128] | 32 | single | 439.6 | 507.5 | -13.4% | 6.4/8.3 | -22.9% | 433.2/499.0 | -13.2% | -13.2% | +15.5% |  |
| facebook/opt-125m [max_new_tokens=128, seq_len=128] | 64 | single | 474.0 | 574.5 | -17.5% | 11.6/14.2 | -18.1% | 462.4/560.1 | -17.4% | -17.4% | +21.2% |  |
| facebook/opt-125m [max_new_tokens=128, seq_len=128] | 128 | single | 579.3 | 704.0 | -17.7% | 20.2/25.4 | -20.4% | 559.1/678.4 | -17.6% | -17.6% | +21.5% |  |
| facebook/opt-125m [max_new_tokens=128, seq_len=256] | 1 | single | 406.5 | 502.4 | -19.1% | 3.6/4.9 | -26.1% | 402.8/497.2 | -19.0% | -19.0% | +23.6% |  |
| facebook/opt-125m [max_new_tokens=128, seq_len=256] | 8 | single | 421.3 | 510.4 | -17.5% | 4.5/5.8 | -23.0% | 416.8/504.3 | -17.4% | -17.4% | +21.2% |  |
| facebook/opt-125m [max_new_tokens=128, seq_len=256] | 16 | single | 428.4 | 513.8 | -16.6% | 6.8/9.1 | -25.0% | 421.5/504.4 | -16.4% | -16.4% | +19.9% |  |
| facebook/opt-125m [max_new_tokens=128, seq_len=256] | 32 | steady | 455.5 | 561.6 | -18.9% | 13.0/16.0 | -19.2% | 442.6/545.3 | -18.8% | -18.8% | +23.3% |  |
| facebook/opt-125m [max_new_tokens=128, seq_len=256] | 64 | single | 553.9 | 673.3 | -17.7% | 26.4/32.6 | -18.9% | 527.5/640.3 | -17.6% | -17.6% | +21.6% |  |
| facebook/opt-125m [max_new_tokens=128, seq_len=256] | 128 | single | 819.5 | 920.0 | -10.9% | 54.6/63.3 | -13.8% | 764.9/856.4 | -10.7% | -10.7% | +12.3% |  |
| facebook/opt-125m [max_new_tokens=128, seq_len=512] | 1 | single | 407.6 | 497.6 | -18.1% | 3.7/4.9 | -25.7% | 403.9/492.4 | -18.0% | -18.0% | +22.1% |  |
| facebook/opt-125m [max_new_tokens=128, seq_len=512] | 8 | single | 426.6 | 513.4 | -16.9% | 8.4/11.0 | -24.0% | 418.2/502.1 | -16.7% | -16.7% | +20.4% |  |
| facebook/opt-125m [max_new_tokens=128, seq_len=512] | 16 | single | 457.4 | 557.9 | -18.0% | 18.9/22.9 | -17.2% | 438.5/534.8 | -18.0% | -18.0% | +22.0% |  |
| facebook/opt-125m [max_new_tokens=128, seq_len=512] | 32 | single | 515.8 | 658.8 | -21.7% | 36.1/43.5 | -17.0% | 479.7/615.1 | -22.0% | -22.0% | +27.7% |  |
| facebook/opt-125m [max_new_tokens=128, seq_len=512] | 64 | single | 748.5 | 891.9 | -16.1% | 73.6/84.5 | -12.9% | 674.9/807.2 | -16.4% | -16.4% | +19.2% |  |
| facebook/opt-125m [max_new_tokens=128, seq_len=512] | 128 | single | 1321.8 | 1337.5 | -1.2% | 152.6/170.3 | -10.4% | 1169.2/1167.0 | +0.2% | +0.2% | +1.2% |  |
| facebook/opt-125m [max_new_tokens=256, seq_len=128] | 1 | single | 811.7 | 994.9 | -18.4% | 3.6/5.1 | -29.5% | 808.1/989.6 | -18.3% | -18.3% | +22.6% |  |
| facebook/opt-125m [max_new_tokens=256, seq_len=128] | 8 | single | 839.9 | 1010.2 | -16.9% | 4.0/5.1 | -21.6% | 835.9/1004.8 | -16.8% | -16.8% | +20.3% |  |
| facebook/opt-125m [max_new_tokens=256, seq_len=128] | 16 | single | 844.3 | 1022.4 | -17.4% | 4.4/5.8 | -23.7% | 839.9/1016.3 | -17.4% | -17.4% | +21.1% |  |
| facebook/opt-125m [max_new_tokens=256, seq_len=128] | 32 | single | 885.0 | 1073.6 | -17.6% | 6.4/8.4 | -24.1% | 878.7/1065.0 | -17.5% | -17.5% | +21.3% |  |
| facebook/opt-125m [max_new_tokens=256, seq_len=128] | 64 | single | 1005.1 | 1233.1 | -18.5% | 11.6/14.3 | -18.6% | 993.4/1218.5 | -18.5% | -18.5% | +22.7% |  |
| facebook/opt-125m [max_new_tokens=256, seq_len=128] | 128 | single | 1349.1 | 1579.5 | -14.6% | 20.2/25.6 | -20.9% | 1328.8/1553.7 | -14.5% | -14.5% | +17.1% |  |
| facebook/opt-125m [max_new_tokens=256, seq_len=256] | 1 | single | 813.0 | 995.2 | -18.3% | 3.6/5.0 | -26.9% | 809.4/989.9 | -18.2% | -18.2% | +22.4% |  |
| facebook/opt-125m [max_new_tokens=256, seq_len=256] | 8 | single | 841.5 | 1014.5 | -17.1% | 4.5/5.9 | -24.6% | 837.0/1008.3 | -17.0% | -17.0% | +20.6% |  |
| facebook/opt-125m [max_new_tokens=256, seq_len=256] | 16 | single | 859.0 | 1037.1 | -17.2% | 6.8/9.2 | -25.6% | 852.1/1027.6 | -17.1% | -17.1% | +20.7% |  |
| facebook/opt-125m [max_new_tokens=256, seq_len=256] | 32 | single | 910.3 | 1145.8 | -20.6% | 13.0/16.1 | -19.5% | 897.4/1129.4 | -20.5% | -20.5% | +25.9% |  |
| facebook/opt-125m [max_new_tokens=256, seq_len=256] | 64 | single | 1150.3 | 1409.2 | -18.4% | 26.4/32.7 | -19.2% | 1123.9/1376.2 | -18.3% | -18.3% | +22.5% |  |
| facebook/opt-125m [max_new_tokens=256, seq_len=256] | 128 | single | 1796.5 | 1937.0 | -7.3% | 54.6/63.4 | -14.0% | 1741.9/1873.3 | -7.0% | -7.0% | +7.8% |  |
| facebook/opt-125m [max_new_tokens=256, seq_len=512] | 1 | single | 815.1 | 985.7 | -17.3% | 3.7/5.0 | -26.9% | 811.4/980.4 | -17.2% | -17.2% | +20.9% |  |
| facebook/opt-125m [max_new_tokens=256, seq_len=512] | 8 | single | 850.4 | 1016.3 | -16.3% | 8.4/11.1 | -24.8% | 842.0/1004.9 | -16.2% | -16.2% | +19.5% |  |
| facebook/opt-125m [max_new_tokens=256, seq_len=512] | 16 | single | 916.3 | 1104.8 | -17.1% | 18.9/23.0 | -17.6% | 897.3/1081.5 | -17.0% | -17.0% | +20.6% |  |
| facebook/opt-125m [max_new_tokens=256, seq_len=512] | 32 | single | 1051.6 | 1309.4 | -19.7% | 36.1/43.5 | -17.1% | 1015.5/1265.6 | -19.8% | -19.8% | +24.5% |  |
| facebook/opt-125m [max_new_tokens=256, seq_len=512] | 64 | single | 1532.7 | 1773.1 | -13.6% | 73.6/84.6 | -12.9% | 1459.1/1688.3 | -13.6% | -13.6% | +15.7% |  |
| facebook/opt-125m [max_new_tokens=256, seq_len=512] | 128 | single | 2695.4 | 2667.0 | +1.1% | 152.6/169.2 | -9.8% | 2542.8/2497.5 | +1.8% | +1.8% | -1.1% |  |
| facebook/opt-125m [max_new_tokens=512, seq_len=128] | 1 | single | 1625.1 | 2008.6 | -19.1% | 3.6/5.3 | -31.7% | 1621.5/2003.1 | -19.1% | -19.1% | +23.6% |  |
| facebook/opt-125m [max_new_tokens=512, seq_len=128] | 8 | single | 1680.4 | 2047.4 | -17.9% | 4.0/5.3 | -25.0% | 1676.4/2041.8 | -17.9% | -17.9% | +21.8% |  |
| facebook/opt-125m [max_new_tokens=512, seq_len=128] | 16 | single | 1715.8 | 2113.6 | -18.8% | 4.4/6.0 | -26.5% | 1711.4/2107.3 | -18.8% | -18.8% | +23.2% |  |
| facebook/opt-125m [max_new_tokens=512, seq_len=128] | 32 | single | 1823.7 | 2302.7 | -20.8% | 6.4/8.7 | -26.9% | 1817.3/2293.7 | -20.8% | -20.8% | +26.3% |  |
| facebook/opt-125m [max_new_tokens=512, seq_len=128] | 64 | single | 2282.1 | 2803.6 | -18.6% | 11.6/14.5 | -20.0% | 2270.4/2788.8 | -18.6% | -18.6% | +22.9% |  |
| facebook/opt-125m [max_new_tokens=512, seq_len=128] | 128 | single | 3504.5 | 3796.9 | -7.7% | 20.2/25.9 | -21.8% | 3484.3/3770.8 | -7.6% | -7.6% | +8.3% |  |
| facebook/opt-125m [max_new_tokens=512, seq_len=256] | 1 | single | 1627.6 | 1985.2 | -18.0% | 3.6/5.2 | -29.7% | 1624.0/1979.7 | -18.0% | -18.0% | +22.0% |  |
| facebook/opt-125m [max_new_tokens=512, seq_len=256] | 8 | single | 1686.8 | 2030.1 | -16.9% | 4.5/6.1 | -27.0% | 1682.3/2023.6 | -16.9% | -16.9% | +20.4% |  |
| facebook/opt-125m [max_new_tokens=512, seq_len=256] | 16 | single | 1759.9 | 2149.6 | -18.1% | 6.8/9.4 | -27.2% | 1753.0/2139.9 | -18.1% | -18.1% | +22.1% |  |
| facebook/opt-125m [max_new_tokens=512, seq_len=256] | 32 | single | 1932.6 | 2441.6 | -20.8% | 13.0/16.3 | -20.6% | 1919.6/2425.0 | -20.8% | -20.8% | +26.3% |  |
| facebook/opt-125m [max_new_tokens=512, seq_len=256] | 64 | single | 2616.2 | 3099.0 | -15.6% | 26.4/32.9 | -19.7% | 2589.8/3065.7 | -15.5% | -15.5% | +18.5% |  |
| facebook/opt-125m [max_new_tokens=512, seq_len=256] | 128 | single | 4349.6 | 4452.6 | -2.3% | 54.6/63.7 | -14.3% | 4295.0/4388.6 | -2.1% | -2.1% | +2.4% |  |
| facebook/opt-125m [max_new_tokens=512, seq_len=512] | 1 | single | 1631.7 | 1960.1 | -16.8% | 3.7/5.2 | -29.0% | 1628.0/1954.7 | -16.7% | -16.7% | +20.1% |  |
| facebook/opt-125m [max_new_tokens=512, seq_len=512] | 8 | single | 1705.2 | 2041.7 | -16.5% | 8.4/11.3 | -25.8% | 1696.8/2030.2 | -16.4% | -16.4% | +19.7% |  |
| facebook/opt-125m [max_new_tokens=512, seq_len=512] | 16 | single | 1884.9 | 2271.3 | -17.0% | 18.9/23.1 | -18.1% | 1866.0/2247.9 | -17.0% | -17.0% | +20.5% |  |
| facebook/opt-125m [max_new_tokens=512, seq_len=512] | 32 | single | 2280.7 | 2763.3 | -17.5% | 36.1/43.7 | -17.4% | 2244.5/2719.2 | -17.5% | -17.5% | +21.2% |  |
| facebook/opt-125m [max_new_tokens=512, seq_len=512] | 64 | single | 3414.6 | 3781.2 | -9.7% | 73.6/84.7 | -13.1% | 3341.0/3696.2 | -9.6% | -9.6% | +10.7% |  |
| facebook/opt-125m [max_new_tokens=512, seq_len=512] | 128 | single | 6030.6 | 5860.8 | +2.9% | 152.6/168.2 | -9.3% | 5878.0/5692.2 | +3.3% | +3.3% | -2.8% |  |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=128] | 1 | single | 2013.1 | 2180.1 | -7.7% | 22.0/29.6 | -25.5% | 1991.1/2150.3 | -7.4% | -7.4% | +8.3% |  |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=128] | 8 | single | 2050.3 | 2295.6 | -10.7% | 27.4/29.8 | -7.9% | 2022.9/2265.4 | -10.7% | -10.7% | +12.0% |  |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=128] | 16 | single | 2058.4 | 2311.9 | -11.0% | 38.6/40.1 | -3.7% | 2019.8/2271.5 | -11.1% | -11.1% | +12.3% |  |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=128] | 32 | single | 2081.4 | 2324.3 | -10.5% | 61.2/68.3 | -10.4% | 2020.1/2255.4 | -10.4% | -10.4% | +11.7% |  |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=128] | 64 | single | 2465.5 | 2656.5 | -7.2% | 110.9/130.2 | -14.8% | 2354.6/2526.0 | -6.8% | -6.8% | +7.7% |  |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=128] | 128 | single | 3342.4 | 4953.2 | -32.5% | 218.7/250.7 | -12.8% | 3123.7/4702.1 | -33.6% | -33.6% | +48.2% |  |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=256] | 1 | single | 4021.4 | 4397.6 | -8.6% | 22.0/30.0 | -26.6% | 3999.4/4367.3 | -8.4% | -8.4% | +9.4% |  |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=256] | 8 | single | 4089.9 | 4650.8 | -12.1% | 27.4/30.4 | -9.7% | 4062.5/4620.1 | -12.1% | -12.1% | +13.7% |  |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=256] | 16 | single | 4153.7 | 4695.5 | -11.5% | 38.6/40.2 | -4.0% | 4115.2/4654.9 | -11.6% | -11.6% | +13.0% |  |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=256] | 32 | single | 4393.4 | 4668.5 | -5.9% | 61.2/68.3 | -10.4% | 4332.2/4599.9 | -5.8% | -5.8% | +6.3% |  |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=256] | 64 | single | 5752.8 | 6123.4 | -6.1% | 110.9/130.6 | -15.1% | 5641.9/5992.3 | -5.8% | -5.8% | +6.4% |  |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=256] | 128 | single | 8696.7 | 11686.6 | -25.6% | 218.7/250.7 | -12.8% | 8478.0/11435.6 | -25.9% | -25.9% | +34.4% |  |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=512] | 1 | single | 8038.1 | 8812.9 | -8.8% | 22.0/30.3 | -27.3% | 8016.0/8782.2 | -8.7% | -8.7% | +9.6% |  |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=512] | 8 | single | 8167.7 | 9329.8 | -12.5% | 27.4/30.9 | -11.2% | 8140.3/9298.4 | -12.5% | -12.5% | +14.2% |  |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=512] | 16 | single | 8698.9 | 9266.8 | -6.1% | 38.6/40.3 | -4.2% | 8660.3/9226.1 | -6.1% | -6.1% | +6.5% |  |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=512] | 32 | single | 10680.4 | 10473.5 | +2.0% | 61.2/67.8 | -9.7% | 10619.2/10405.3 | +2.1% | +2.1% | -1.9% |  |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=512] | 64 | single | 15777.5 | 16126.3 | -2.2% | 110.9/129.9 | -14.6% | 15666.6/15996.0 | -2.1% | -2.1% | +2.2% |  |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=512] | 128 | single | 26084.8 | 31097.1 | -16.1% | 218.7/251.2 | -12.9% | 25866.1/30845.5 | -16.1% | -16.1% | +19.2% |  |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=128] | 1 | single | 2012.4 | 2191.4 | -8.2% | 22.0/30.2 | -27.1% | 1990.3/2160.8 | -7.9% | -7.9% | +8.9% |  |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=128] | 8 | single | 2063.2 | 2322.7 | -11.2% | 40.3/42.8 | -5.7% | 2022.9/2279.6 | -11.3% | -11.3% | +12.6% |  |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=128] | 16 | single | 2088.2 | 2340.2 | -10.8% | 68.4/80.1 | -14.7% | 2019.8/2259.5 | -10.6% | -10.6% | +12.1% |  |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=128] | 32 | steady | 2147.3 | 2455.8 | -12.6% | 127.6/150.1 | -15.0% | 2019.7/2305.5 | -12.4% | -12.4% | +14.4% |  |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=128] | 64 | single | 2755.3 | 4232.1 | -34.9% | 248.1/286.7 | -13.5% | 2507.1/3945.1 | -36.4% | -36.4% | +53.6% |  |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=128] | 128 | single | 4211.7 | 7996.2 | -47.3% | 493.8/592.0 | -16.6% | 3717.9/7403.8 | -49.8% | -49.8% | +89.9% |  |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=256] | 1 | single | 4020.7 | 4362.5 | -7.8% | 22.0/30.3 | -27.3% | 3998.7/4331.7 | -7.7% | -7.7% | +8.5% |  |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=256] | 8 | single | 4102.8 | 4612.6 | -11.1% | 40.3/42.9 | -6.1% | 4062.5/4569.3 | -11.1% | -11.1% | +12.4% |  |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=256] | 16 | single | 4190.8 | 4583.9 | -8.6% | 68.4/79.4 | -13.9% | 4122.5/4504.2 | -8.5% | -8.5% | +9.4% |  |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=256] | 32 | single | 4480.2 | 5066.7 | -11.6% | 127.6/149.9 | -14.9% | 4352.6/4916.5 | -11.5% | -11.5% | +13.1% |  |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=256] | 64 | single | 6342.8 | 9261.0 | -31.5% | 248.1/287.0 | -13.5% | 6094.6/8973.7 | -32.1% | -32.1% | +46.0% |  |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=256] | 128 | single | 10165.6 | 17456.3 | -41.8% | 493.8/592.1 | -16.6% | 9671.7/16863.8 | -42.6% | -42.6% | +71.7% |  |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=512] | 1 | single | 8037.3 | 8779.8 | -8.5% | 22.0/30.6 | -28.0% | 8015.3/8748.8 | -8.4% | -8.4% | +9.2% |  |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=512] | 8 | single | 8180.7 | 9328.8 | -12.3% | 40.3/43.1 | -6.5% | 8140.3/9285.3 | -12.3% | -12.3% | +14.0% |  |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=512] | 16 | single | 8794.7 | 9226.1 | -4.7% | 68.4/79.4 | -13.9% | 8726.3/9146.4 | -4.6% | -4.6% | +4.9% |  |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=512] | 32 | single | 10934.5 | 12122.5 | -9.8% | 127.6/149.4 | -14.6% | 10807.0/11972.6 | -9.7% | -9.7% | +10.9% |  |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=512] | 64 | single | 16967.9 | 22290.8 | -23.9% | 248.1/287.2 | -13.6% | 16719.8/22003.1 | -24.0% | -24.0% | +31.4% |  |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=512] | 128 | single | 28752.8 | 42321.8 | -32.1% | 493.8/592.5 | -16.7% | 28259.0/41728.7 | -32.3% | -32.3% | +47.2% |  |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=128] | 1 | single | 1992.6 | 2206.9 | -9.7% | 23.0/29.7 | -22.8% | 1969.6/2176.8 | -9.5% | -9.5% | +10.8% |  |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=128] | 8 | single | 2085.8 | 2367.0 | -11.9% | 86.0/98.8 | -13.0% | 1999.8/2267.9 | -11.8% | -11.8% | +13.5% |  |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=128] | 16 | single | 2153.6 | 2397.9 | -10.2% | 156.1/187.0 | -16.5% | 1997.5/2210.5 | -9.6% | -9.6% | +11.3% |  |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=128] | 32 | single | 2454.7 | 3896.1 | -37.0% | 305.1/360.8 | -15.4% | 2149.6/3534.9 | -39.2% | -39.2% | +58.7% |  |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=128] | 64 | single | 3706.3 | 7066.6 | -47.6% | 608.7/745.7 | -18.4% | 3097.6/6320.8 | -51.0% | -51.0% | +90.7% |  |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=128] | 128 | single | 6025.4 | 13509.4 | -55.4% | 1214.7/1481.3 | -18.0% | 4810.7/12027.5 | -60.0% | -60.0% | +124.2% |  |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=256] | 1 | single | 3979.1 | 4374.3 | -9.0% | 23.0/29.8 | -22.8% | 3956.2/4344.2 | -8.9% | -8.9% | +9.9% |  |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=256] | 8 | single | 4101.6 | 4616.9 | -11.2% | 86.0/99.3 | -13.4% | 4015.7/4517.2 | -11.1% | -11.1% | +12.6% |  |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=256] | 16 | single | 4257.4 | 4664.2 | -8.7% | 156.1/187.2 | -16.6% | 4101.3/4476.6 | -8.4% | -8.4% | +9.6% |  |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=256] | 32 | single | 5067.4 | 7915.4 | -36.0% | 305.1/360.9 | -15.5% | 4762.3/7554.1 | -37.0% | -37.0% | +56.2% |  |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=256] | 64 | single | 7892.7 | 14507.8 | -45.6% | 608.7/746.0 | -18.4% | 7284.0/13761.6 | -47.1% | -47.1% | +83.8% |  |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=256] | 128 | single | 13081.0 | 27646.1 | -52.7% | 1214.7/1481.5 | -18.0% | 11866.3/26164.1 | -54.6% | -54.6% | +111.3% |  |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=512] | 1 | single | 7952.3 | 8723.8 | -8.8% | 23.0/29.7 | -22.8% | 7929.3/8693.7 | -8.8% | -8.8% | +9.7% |  |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=512] | 8 | single | 8133.3 | 9183.1 | -11.4% | 86.0/99.9 | -13.9% | 8047.4/9082.4 | -11.4% | -11.4% | +12.9% |  |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=512] | 16 | single | 9007.2 | 9843.2 | -8.5% | 156.1/187.4 | -16.7% | 8851.0/9656.2 | -8.3% | -8.3% | +9.3% |  |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=512] | 32 | single | 12092.2 | 17648.2 | -31.5% | 305.1/361.4 | -15.6% | 11787.1/17286.4 | -31.8% | -31.8% | +45.9% |  |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=512] | 64 | single | 19715.9 | 32363.4 | -39.1% | 608.7/746.4 | -18.4% | 19107.1/31616.5 | -39.6% | -39.6% | +64.1% |  |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=512] | 128 | single | 33872.1 | 61876.0 | -45.3% | 1214.7/1481.7 | -18.0% | 32657.3/60393.5 | -45.9% | -45.9% | +82.7% |  |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=128] | 1 | single | 950.7 | 1164.3 | -18.3% | 13.3/15.8 | -16.1% | 937.5/1148.2 | -18.4% | -18.4% | +22.5% |  |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=128] | 8 | single | 1000.7 | 1212.0 | -17.4% | 13.4/16.6 | -19.0% | 987.3/1195.1 | -17.4% | -17.4% | +21.1% |  |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=128] | 16 | single | 1013.7 | 1209.9 | -16.2% | 13.4/16.1 | -16.7% | 1000.3/1193.5 | -16.2% | -16.2% | +19.4% |  |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=128] | 32 | single | 1013.6 | 1213.5 | -16.5% | 13.6/16.1 | -15.3% | 1000.0/1197.2 | -16.5% | -16.5% | +19.7% |  |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=128] | 64 | single | 1017.6 | 1223.0 | -16.8% | 17.0/20.8 | -18.4% | 1000.6/1202.0 | -16.8% | -16.8% | +20.2% |  |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=128] | 128 | single | 1029.6 | 1229.4 | -16.2% | 27.9/31.4 | -11.0% | 1001.7/1197.7 | -16.4% | -16.4% | +19.4% |  |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=256] | 1 | single | 1912.1 | 2347.2 | -18.5% | 13.3/16.0 | -17.1% | 1898.8/2330.8 | -18.5% | -18.5% | +22.8% |  |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=256] | 8 | single | 2011.0 | 2444.5 | -17.7% | 13.4/17.0 | -21.0% | 1997.6/2427.3 | -17.7% | -17.7% | +21.6% |  |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=256] | 16 | single | 2022.6 | 2454.7 | -17.6% | 13.4/16.5 | -19.0% | 2009.2/2437.8 | -17.6% | -17.6% | +21.4% |  |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=256] | 32 | single | 2021.8 | 2467.3 | -18.1% | 13.6/16.4 | -17.0% | 2008.2/2450.6 | -18.1% | -18.1% | +22.0% |  |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=256] | 64 | single | 2030.7 | 2468.1 | -17.7% | 17.0/20.9 | -18.8% | 2013.8/2446.9 | -17.7% | -17.7% | +21.5% |  |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=256] | 128 | single | 2100.9 | 2466.3 | -14.8% | 27.9/31.5 | -11.4% | 2073.0/2434.5 | -14.8% | -14.8% | +17.4% |  |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=512] | 1 | single | 3835.5 | 4670.6 | -17.9% | 13.3/16.2 | -18.1% | 3822.2/4654.0 | -17.9% | -17.9% | +21.8% |  |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=512] | 8 | single | 4031.3 | 4853.0 | -16.9% | 13.4/17.0 | -21.2% | 4017.8/4835.7 | -16.9% | -16.9% | +20.4% |  |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=512] | 16 | single | 4039.6 | 4864.5 | -17.0% | 13.4/16.6 | -19.4% | 4026.2/4847.5 | -16.9% | -16.9% | +20.4% |  |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=512] | 32 | single | 4038.5 | 4891.9 | -17.4% | 13.6/16.6 | -17.8% | 4024.9/4875.0 | -17.4% | -17.4% | +21.1% |  |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=512] | 64 | single | 4078.9 | 4903.8 | -16.8% | 17.0/21.1 | -19.7% | 4061.9/4882.3 | -16.8% | -16.8% | +20.2% |  |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=512] | 128 | single | 4613.1 | 4966.4 | -7.1% | 27.9/31.8 | -12.2% | 4585.1/4934.3 | -7.1% | -7.1% | +7.7% |  |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=128] | 1 | single | 957.5 | 1178.6 | -18.8% | 13.3/16.1 | -17.7% | 944.2/1162.2 | -18.8% | -18.8% | +23.1% |  |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=128] | 8 | single | 1000.5 | 1224.8 | -18.3% | 13.4/16.1 | -16.6% | 987.1/1208.4 | -18.3% | -18.3% | +22.4% |  |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=128] | 16 | single | 1014.7 | 1230.0 | -17.5% | 13.4/16.1 | -16.8% | 1001.4/1213.6 | -17.5% | -17.5% | +21.2% |  |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=128] | 32 | steady | 1021.0 | 1240.6 | -17.7% | 19.6/23.5 | -16.5% | 1001.4/1216.9 | -17.7% | -17.7% | +21.5% |  |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=128] | 64 | single | 1036.3 | 1248.2 | -17.0% | 34.2/39.8 | -14.0% | 1002.0/1208.2 | -17.1% | -17.1% | +20.5% |  |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=128] | 128 | single | 1085.4 | 1266.8 | -14.3% | 70.2/79.3 | -11.5% | 1015.2/1187.2 | -14.5% | -14.5% | +16.7% |  |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=256] | 1 | single | 1930.9 | 2355.7 | -18.0% | 13.3/16.3 | -18.5% | 1917.6/2339.0 | -18.0% | -18.0% | +22.0% |  |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=256] | 8 | single | 2011.6 | 2444.1 | -17.7% | 13.4/16.6 | -19.0% | 1998.2/2427.2 | -17.7% | -17.7% | +21.5% |  |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=256] | 16 | single | 2024.7 | 2455.4 | -17.5% | 13.4/16.4 | -18.4% | 2011.3/2438.7 | -17.5% | -17.5% | +21.3% |  |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=256] | 32 | single | 2030.8 | 2477.0 | -18.0% | 19.6/23.6 | -16.9% | 2011.2/2453.1 | -18.0% | -18.0% | +22.0% |  |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=256] | 64 | single | 2050.3 | 2481.7 | -17.4% | 34.2/39.8 | -14.0% | 2016.1/2441.8 | -17.4% | -17.4% | +21.0% |  |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=256] | 128 | single | 2183.4 | 2473.4 | -11.7% | 70.2/79.0 | -11.2% | 2113.2/2394.0 | -11.7% | -11.7% | +13.3% |  |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=512] | 1 | single | 3878.3 | 4666.1 | -16.9% | 13.3/16.3 | -18.6% | 3865.0/4649.4 | -16.9% | -16.9% | +20.3% |  |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=512] | 8 | single | 4032.4 | 4854.1 | -16.9% | 13.4/16.6 | -19.1% | 4018.9/4837.1 | -16.9% | -16.9% | +20.4% |  |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=512] | 16 | single | 4043.5 | 4889.7 | -17.3% | 13.4/16.4 | -18.6% | 4030.2/4873.0 | -17.3% | -17.3% | +20.9% |  |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=512] | 32 | single | 4049.9 | 4922.3 | -17.7% | 19.6/23.8 | -17.7% | 4030.3/4898.2 | -17.7% | -17.7% | +21.5% |  |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=512] | 64 | single | 4099.5 | 4901.4 | -16.4% | 34.2/39.8 | -14.1% | 4065.2/4861.2 | -16.4% | -16.4% | +19.6% |  |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=512] | 128 | single | 4771.2 | 5334.5 | -10.6% | 70.2/79.6 | -11.9% | 4701.0/5254.5 | -10.5% | -10.5% | +11.8% |  |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=128] | 1 | single | 950.0 | 1181.5 | -19.6% | 13.1/16.1 | -18.2% | 936.9/1165.1 | -19.6% | -19.6% | +24.4% |  |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=128] | 8 | single | 987.6 | 1231.4 | -19.8% | 14.1/16.7 | -15.6% | 973.6/1214.5 | -19.8% | -19.8% | +24.7% |  |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=128] | 16 | single | 1012.3 | 1258.4 | -19.6% | 25.5/31.4 | -19.0% | 986.9/1226.7 | -19.5% | -19.5% | +24.3% |  |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=128] | 32 | single | 1033.1 | 1277.7 | -19.1% | 45.6/53.1 | -14.0% | 987.4/1224.3 | -19.3% | -19.3% | +23.7% |  |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=128] | 64 | single | 1083.1 | 1301.4 | -16.8% | 92.0/105.5 | -12.9% | 991.1/1195.6 | -17.1% | -17.1% | +20.2% |  |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=128] | 128 | single | 1187.5 | 1706.1 | -30.4% | 187.1/219.7 | -14.8% | 1000.3/1486.1 | -32.7% | -32.7% | +43.7% |  |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=256] | 1 | single | 1909.9 | 2325.4 | -17.9% | 13.1/15.9 | -17.3% | 1896.8/2309.2 | -17.9% | -17.9% | +21.8% |  |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=256] | 8 | single | 1984.6 | 2427.7 | -18.3% | 14.1/16.8 | -16.2% | 1970.5/2410.6 | -18.3% | -18.3% | +22.3% |  |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=256] | 16 | single | 2007.2 | 2455.8 | -18.3% | 25.5/31.5 | -19.3% | 1981.8/2424.0 | -18.2% | -18.2% | +22.3% |  |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=256] | 32 | single | 2028.8 | 2461.2 | -17.6% | 45.6/53.2 | -14.1% | 1983.1/2407.7 | -17.6% | -17.6% | +21.3% |  |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=256] | 64 | single | 2085.5 | 2475.7 | -15.8% | 92.0/105.6 | -12.9% | 1993.6/2369.8 | -15.9% | -15.9% | +18.7% |  |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=256] | 128 | single | 2278.8 | 3362.3 | -32.2% | 187.1/219.9 | -14.9% | 2091.6/3143.8 | -33.5% | -33.5% | +47.5% |  |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=512] | 1 | single | 3829.2 | 4710.5 | -18.7% | 13.1/16.3 | -19.6% | 3816.1/4693.9 | -18.7% | -18.7% | +23.0% |  |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=512] | 8 | single | 3977.0 | 4915.2 | -19.1% | 14.1/16.9 | -16.7% | 3963.0/4898.1 | -19.1% | -19.1% | +23.6% |  |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=512] | 16 | single | 3997.2 | 4992.1 | -19.9% | 25.5/31.8 | -20.0% | 3971.7/4960.0 | -19.9% | -19.9% | +24.9% |  |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=512] | 32 | single | 4019.6 | 4993.7 | -19.5% | 45.6/53.5 | -14.7% | 3974.0/4939.9 | -19.6% | -19.6% | +24.2% |  |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=512] | 64 | single | 4107.7 | 4964.1 | -17.3% | 92.0/106.0 | -13.2% | 4015.7/4857.8 | -17.3% | -17.3% | +20.9% |  |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=512] | 128 | single | 5002.5 | 7228.8 | -30.8% | 187.1/217.1 | -13.8% | 4815.3/7011.4 | -31.3% | -31.3% | +44.5% |  |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=128] | 1 | single | 489.5 | 654.9 | -25.3% | 6.6/9.2 | -27.8% | 482.8/645.5 | -25.2% | -25.2% | +33.8% |  |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=128] | 8 | single | 497.7 | 686.4 | -27.5% | 6.8/9.4 | -28.3% | 491.0/676.7 | -27.5% | -27.5% | +37.9% |  |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=128] | 16 | single | 500.8 | 687.7 | -27.2% | 6.9/9.5 | -27.2% | 493.9/677.9 | -27.1% | -27.1% | +37.3% |  |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=128] | 32 | single | 503.9 | 690.3 | -27.0% | 6.9/9.5 | -27.3% | 496.9/680.5 | -27.0% | -27.0% | +37.0% |  |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=128] | 64 | single | 508.4 | 695.9 | -26.9% | 7.0/9.4 | -26.3% | 501.4/686.2 | -26.9% | -26.9% | +36.9% |  |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=128] | 128 | single | 510.0 | 696.4 | -26.8% | 8.5/9.9 | -13.7% | 501.4/686.3 | -26.9% | -26.9% | +36.6% |  |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=256] | 1 | single | 975.5 | 1320.5 | -26.1% | 6.6/9.4 | -29.3% | 968.9/1310.7 | -26.1% | -26.1% | +35.4% |  |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=256] | 8 | single | 993.0 | 1380.9 | -28.1% | 6.8/9.7 | -30.4% | 986.2/1370.9 | -28.1% | -28.1% | +39.1% |  |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=256] | 16 | single | 998.3 | 1380.6 | -27.7% | 6.9/9.7 | -28.7% | 991.4/1370.7 | -27.7% | -27.7% | +38.3% |  |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=256] | 32 | single | 1007.0 | 1389.6 | -27.5% | 6.9/9.7 | -28.9% | 1000.1/1379.5 | -27.5% | -27.5% | +38.0% |  |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=256] | 64 | single | 1019.9 | 1397.9 | -27.0% | 7.0/9.6 | -27.7% | 1012.9/1388.0 | -27.0% | -27.0% | +37.1% |  |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=256] | 128 | single | 1032.1 | 1412.0 | -26.9% | 8.5/10.0 | -14.4% | 1023.6/1401.8 | -27.0% | -27.0% | +36.8% |  |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=512] | 1 | single | 1952.8 | 2637.2 | -26.0% | 6.6/9.6 | -30.7% | 1946.1/2627.4 | -25.9% | -25.9% | +35.1% |  |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=512] | 8 | single | 1985.0 | 2750.8 | -27.8% | 6.8/9.9 | -31.6% | 1978.2/2740.6 | -27.8% | -27.8% | +38.6% |  |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=512] | 16 | single | 1996.4 | 2760.2 | -27.7% | 6.9/10.0 | -30.4% | 1989.4/2749.9 | -27.7% | -27.7% | +38.3% |  |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=512] | 32 | single | 2022.3 | 2778.5 | -27.2% | 6.9/10.0 | -30.4% | 2015.4/2768.2 | -27.2% | -27.2% | +37.4% |  |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=512] | 64 | single | 2044.1 | 2798.2 | -26.9% | 7.0/9.9 | -29.8% | 2037.1/2787.9 | -26.9% | -26.9% | +36.9% |  |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=512] | 128 | single | 2141.7 | 2788.0 | -23.2% | 8.5/10.2 | -16.0% | 2133.1/2777.6 | -23.2% | -23.2% | +30.2% |  |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=128] | 1 | single | 490.0 | 661.5 | -25.9% | 6.7/9.2 | -26.9% | 483.3/652.2 | -25.9% | -25.9% | +35.0% |  |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=128] | 8 | single | 500.2 | 699.7 | -28.5% | 7.0/9.6 | -27.9% | 493.2/689.8 | -28.5% | -28.5% | +39.9% |  |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=128] | 16 | single | 503.3 | 697.7 | -27.9% | 6.9/9.6 | -27.7% | 496.4/687.8 | -27.8% | -27.8% | +38.6% |  |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=128] | 32 | steady | 503.1 | 706.4 | -28.8% | 7.1/9.5 | -25.7% | 496.1/696.6 | -28.8% | -28.8% | +40.4% |  |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=128] | 64 | single | 510.9 | 703.9 | -27.4% | 10.3/12.4 | -16.8% | 500.6/691.2 | -27.6% | -27.6% | +37.8% |  |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=128] | 128 | single | 523.8 | 711.7 | -26.4% | 21.0/23.9 | -11.9% | 502.8/687.5 | -26.9% | -26.9% | +35.9% |  |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=256] | 1 | single | 976.6 | 1310.9 | -25.5% | 6.7/9.3 | -28.1% | 969.9/1301.4 | -25.5% | -25.5% | +34.2% |  |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=256] | 8 | single | 995.6 | 1372.5 | -27.5% | 7.0/9.7 | -28.3% | 988.6/1362.5 | -27.4% | -27.4% | +37.9% |  |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=256] | 16 | single | 1006.8 | 1375.7 | -26.8% | 6.9/9.6 | -27.8% | 999.9/1365.9 | -26.8% | -26.8% | +36.6% |  |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=256] | 32 | single | 1005.0 | 1388.2 | -27.6% | 7.1/9.6 | -26.1% | 997.9/1378.3 | -27.6% | -27.6% | +38.1% |  |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=256] | 64 | single | 1022.6 | 1390.4 | -26.5% | 10.3/12.5 | -17.7% | 1012.2/1377.7 | -26.5% | -26.5% | +36.0% |  |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=256] | 128 | single | 1049.3 | 1393.1 | -24.7% | 21.0/24.0 | -12.3% | 1028.3/1368.8 | -24.9% | -24.9% | +32.8% |  |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=512] | 1 | single | 1954.7 | 2621.4 | -25.4% | 6.7/9.5 | -29.3% | 1948.0/2611.7 | -25.4% | -25.4% | +34.1% |  |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=512] | 8 | single | 1987.8 | 2741.8 | -27.5% | 7.0/9.9 | -29.9% | 1980.8/2731.6 | -27.5% | -27.5% | +37.9% |  |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=512] | 16 | single | 2023.4 | 2742.1 | -26.2% | 6.9/9.9 | -29.6% | 2016.4/2732.0 | -26.2% | -26.2% | +35.5% |  |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=512] | 32 | single | 2019.8 | 2761.6 | -26.9% | 7.1/9.6 | -26.8% | 2012.8/2751.7 | -26.9% | -26.9% | +36.7% |  |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=512] | 64 | single | 2047.5 | 2777.9 | -26.3% | 10.3/12.7 | -18.8% | 2037.1/2765.0 | -26.3% | -26.3% | +35.7% |  |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=512] | 128 | single | 2173.0 | 2756.0 | -21.2% | 21.0/24.1 | -13.0% | 2152.0/2731.6 | -21.2% | -21.2% | +26.8% |  |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=128] | 1 | single | 489.9 | 661.7 | -26.0% | 6.6/9.4 | -29.1% | 483.2/652.0 | -25.9% | -25.9% | +35.1% |  |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=128] | 8 | single | 500.8 | 692.2 | -27.7% | 6.9/9.5 | -27.5% | 494.0/682.4 | -27.6% | -27.6% | +38.2% |  |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=128] | 16 | single | 501.4 | 695.1 | -27.9% | 8.2/10.1 | -18.8% | 493.3/684.8 | -28.0% | -28.0% | +38.6% |  |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=128] | 32 | single | 510.1 | 707.5 | -27.9% | 14.8/17.1 | -13.4% | 495.3/690.2 | -28.2% | -28.2% | +38.7% |  |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=128] | 64 | single | 529.6 | 721.1 | -26.6% | 28.1/32.5 | -13.4% | 501.4/688.4 | -27.2% | -27.2% | +36.2% |  |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=128] | 128 | single | 568.5 | 746.6 | -23.9% | 58.8/68.2 | -13.8% | 509.7/678.1 | -24.8% | -24.8% | +31.3% |  |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=256] | 1 | single | 976.3 | 1310.5 | -25.5% | 6.6/9.4 | -29.5% | 969.7/1300.9 | -25.5% | -25.5% | +34.2% |  |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=256] | 8 | single | 997.2 | 1369.9 | -27.2% | 6.9/9.5 | -28.2% | 990.4/1360.1 | -27.2% | -27.2% | +37.4% |  |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=256] | 16 | single | 999.8 | 1377.6 | -27.4% | 8.2/10.2 | -19.6% | 991.6/1367.2 | -27.5% | -27.5% | +37.8% |  |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=256] | 32 | single | 1012.3 | 1392.5 | -27.3% | 14.8/17.2 | -13.9% | 997.5/1375.0 | -27.5% | -27.5% | +37.6% |  |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=256] | 64 | single | 1043.2 | 1400.9 | -25.5% | 28.1/32.6 | -13.7% | 1015.1/1368.0 | -25.8% | -25.8% | +34.3% |  |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=256] | 128 | single | 1098.6 | 1412.0 | -22.2% | 58.8/68.3 | -14.0% | 1039.8/1343.4 | -22.6% | -22.6% | +28.5% |  |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=512] | 1 | single | 1954.4 | 2632.4 | -25.8% | 6.6/9.6 | -30.9% | 1947.7/2622.6 | -25.7% | -25.7% | +34.7% |  |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=512] | 8 | single | 1989.6 | 2753.1 | -27.7% | 6.9/9.8 | -30.3% | 1982.7/2743.0 | -27.7% | -27.7% | +38.4% |  |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=512] | 16 | single | 2012.2 | 2765.7 | -27.2% | 8.2/10.3 | -21.0% | 2004.1/2755.1 | -27.3% | -27.3% | +37.4% |  |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=512] | 32 | single | 2027.4 | 2786.2 | -27.2% | 14.8/17.4 | -14.8% | 2012.6/2768.5 | -27.3% | -27.3% | +37.4% |  |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=512] | 64 | single | 2084.9 | 2796.8 | -25.5% | 28.1/32.7 | -14.1% | 2056.7/2763.7 | -25.6% | -25.6% | +34.1% |  |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=512] | 128 | single | 2259.0 | 2846.8 | -20.6% | 58.8/68.5 | -14.2% | 2200.2/2778.0 | -20.8% | -20.8% | +26.0% |  |
| openai-community/gpt2 [max_new_tokens=128, seq_len=128] | 1 | single | 366.0 | 442.0 | -17.2% | 2.9/4.1 | -28.8% | 363.1/437.7 | -17.0% | -17.0% | +20.8% | ⚠예측기 미검증 구조 |
| openai-community/gpt2 [max_new_tokens=128, seq_len=128] | 8 | single | 368.5 | 449.2 | -18.0% | 3.1/4.3 | -27.8% | 365.4/444.5 | -17.8% | -17.8% | +21.9% | ⚠예측기 미검증 구조 |
| openai-community/gpt2 [max_new_tokens=128, seq_len=128] | 16 | single | 369.1 | 450.9 | -18.1% | 3.4/5.1 | -32.9% | 365.6/445.5 | -17.9% | -17.9% | +22.2% | ⚠예측기 미검증 구조 |
| openai-community/gpt2 [max_new_tokens=128, seq_len=128] | 32 | single | 370.2 | 457.9 | -19.2% | 4.2/8.4 | -49.4% | 365.9/449.1 | -18.5% | -18.5% | +23.7% | ⚠예측기 미검증 구조 |
| openai-community/gpt2 [max_new_tokens=128, seq_len=128] | 64 | single | 397.2 | 471.5 | -15.8% | 9.9/16.0 | -37.7% | 387.2/455.2 | -14.9% | -14.9% | +18.7% | ⚠예측기 미검증 구조 |
| openai-community/gpt2 [max_new_tokens=128, seq_len=128] | 128 | single | 484.1 | 557.3 | -13.1% | 23.6/35.7 | -33.9% | 460.5/521.4 | -11.7% | -11.7% | +15.1% | ⚠예측기 미검증 구조 |
| openai-community/gpt2 [max_new_tokens=128, seq_len=256] | 1 | single | 366.2 | 449.4 | -18.5% | 2.9/4.0 | -26.7% | 363.3/445.1 | -18.4% | -18.4% | +22.7% | ⚠예측기 미검증 구조 |
| openai-community/gpt2 [max_new_tokens=128, seq_len=256] | 8 | single | 369.3 | 465.2 | -20.6% | 3.5/5.1 | -32.8% | 365.8/459.8 | -20.4% | -20.4% | +26.0% | ⚠예측기 미검증 구조 |
| openai-community/gpt2 [max_new_tokens=128, seq_len=256] | 16 | single | 370.2 | 463.7 | -20.2% | 4.3/8.4 | -48.7% | 365.9/455.1 | -19.6% | -19.6% | +25.3% | ⚠예측기 미검증 구조 |
| openai-community/gpt2 [max_new_tokens=128, seq_len=256] | 32 | steady | 378.1 | 468.6 | -19.3% | 11.5/16.0 | -28.1% | 366.6/452.3 | -18.9% | -18.9% | +23.9% | ⚠예측기 미검증 구조 |
| openai-community/gpt2 [max_new_tokens=128, seq_len=256] | 64 | single | 460.5 | 501.9 | -8.2% | 31.2/35.7 | -12.5% | 429.3/466.0 | -7.9% | -7.9% | +9.0% | ⚠예측기 미검증 구조 |
| openai-community/gpt2 [max_new_tokens=128, seq_len=256] | 128 | single | 712.7 | 812.2 | -12.2% | 65.5/71.7 | -8.7% | 647.2/740.4 | -12.6% | -12.6% | +14.0% | ⚠예측기 미검증 구조 |
| openai-community/gpt2 [max_new_tokens=128, seq_len=512] | 1 | single | 2.3 | 443.3 | — | —/4.1 | — | —/439.0 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2 [max_new_tokens=128, seq_len=512] | 8 | single | 5.6 | 463.7 | — | —/8.5 | — | —/455.0 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2 [max_new_tokens=128, seq_len=512] | 16 | single | 12.2 | 474.2 | — | —/16.1 | — | —/457.8 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2 [max_new_tokens=128, seq_len=512] | 32 | single | 25.8 | 475.5 | — | —/36.0 | — | —/439.3 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2 [max_new_tokens=128, seq_len=512] | 64 | single | 53.0 | 763.3 | — | —/72.2 | — | —/691.0 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2 [max_new_tokens=128, seq_len=512] | 128 | single | 109.1 | 1362.1 | — | —/144.0 | — | —/1217.8 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2 [max_new_tokens=256, seq_len=128] | 1 | single | 732.0 | 887.0 | -17.5% | 2.9/4.2 | -31.0% | 729.1/882.5 | -17.4% | -17.4% | +21.2% | ⚠예측기 미검증 구조 |
| openai-community/gpt2 [max_new_tokens=256, seq_len=128] | 8 | single | 736.9 | 916.2 | -19.6% | 3.1/4.4 | -30.1% | 733.7/911.5 | -19.5% | -19.5% | +24.3% | ⚠예측기 미검증 구조 |
| openai-community/gpt2 [max_new_tokens=256, seq_len=128] | 16 | single | 737.6 | 911.8 | -19.1% | 3.4/5.2 | -34.1% | 734.1/906.3 | -19.0% | -19.0% | +23.6% | ⚠예측기 미검증 구조 |
| openai-community/gpt2 [max_new_tokens=256, seq_len=128] | 32 | single | 739.2 | 917.8 | -19.5% | 4.2/8.4 | -49.7% | 735.0/909.0 | -19.1% | -19.1% | +24.2% | ⚠예측기 미검증 구조 |
| openai-community/gpt2 [max_new_tokens=256, seq_len=128] | 64 | single | 829.5 | 938.7 | -11.6% | 9.9/16.0 | -38.0% | 819.5/922.5 | -11.2% | -11.2% | +13.2% | ⚠예측기 미검증 구조 |
| openai-community/gpt2 [max_new_tokens=256, seq_len=128] | 128 | single | 1135.4 | 1306.5 | -13.1% | 23.6/35.7 | -33.9% | 1111.8/1270.6 | -12.5% | -12.5% | +15.1% | ⚠예측기 미검증 구조 |
| openai-community/gpt2 [max_new_tokens=256, seq_len=256] | 1 | single | 732.4 | 887.6 | -17.5% | 2.9/4.1 | -29.0% | 729.5/883.2 | -17.4% | -17.4% | +21.2% | ⚠예측기 미검증 구조 |
| openai-community/gpt2 [max_new_tokens=256, seq_len=256] | 8 | single | 738.1 | 915.4 | -19.4% | 3.5/5.3 | -34.4% | 734.7/909.9 | -19.3% | -19.3% | +24.0% | ⚠예측기 미검증 구조 |
| openai-community/gpt2 [max_new_tokens=256, seq_len=256] | 16 | single | 739.0 | 914.1 | -19.2% | 4.3/8.5 | -49.1% | 734.7/905.4 | -18.9% | -18.9% | +23.7% | ⚠예측기 미검증 구조 |
| openai-community/gpt2 [max_new_tokens=256, seq_len=256] | 32 | single | 747.9 | 913.7 | -18.1% | 11.5/16.1 | -28.4% | 736.4/897.4 | -17.9% | -17.9% | +22.2% | ⚠예측기 미검증 구조 |
| openai-community/gpt2 [max_new_tokens=256, seq_len=256] | 64 | single | 935.1 | 1074.0 | -12.9% | 31.2/35.8 | -12.8% | 903.9/1038.0 | -12.9% | -12.9% | +14.9% | ⚠예측기 미검증 구조 |
| openai-community/gpt2 [max_new_tokens=256, seq_len=256] | 128 | single | 1552.1 | 1815.2 | -14.5% | 65.5/71.8 | -8.8% | 1486.6/1743.2 | -14.7% | -14.7% | +17.0% | ⚠예측기 미검증 구조 |
| openai-community/gpt2 [max_new_tokens=256, seq_len=512] | 1 | single | 2.3 | 897.9 | — | —/4.2 | — | —/893.4 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2 [max_new_tokens=256, seq_len=512] | 8 | single | 5.6 | 935.2 | — | —/8.6 | — | —/926.4 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2 [max_new_tokens=256, seq_len=512] | 16 | single | 12.2 | 941.0 | — | —/16.2 | — | —/924.5 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2 [max_new_tokens=256, seq_len=512] | 32 | single | 25.8 | 942.4 | — | —/36.0 | — | —/906.2 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2 [max_new_tokens=256, seq_len=512] | 64 | single | 53.0 | 1564.2 | — | —/71.8 | — | —/1491.9 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2 [max_new_tokens=256, seq_len=512] | 128 | single | 109.1 | 2820.9 | — | —/143.5 | — | —/2677.2 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2 [max_new_tokens=512, seq_len=128] | 1 | single | 1.9 | 1787.0 | — | —/4.4 | — | —/1782.4 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2 [max_new_tokens=512, seq_len=128] | 8 | single | 2.4 | 1845.2 | — | —/4.6 | — | —/1840.3 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2 [max_new_tokens=512, seq_len=128] | 16 | single | 3.1 | 1847.3 | — | —/5.4 | — | —/1841.7 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2 [max_new_tokens=512, seq_len=128] | 32 | single | 4.9 | 1826.7 | — | —/8.6 | — | —/1817.8 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2 [max_new_tokens=512, seq_len=128] | 64 | single | 11.0 | 2191.7 | — | —/16.2 | — | —/2175.3 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2 [max_new_tokens=512, seq_len=128] | 128 | single | 24.0 | 3511.8 | — | —/35.6 | — | —/3476.2 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2 [max_new_tokens=512, seq_len=256] | 1 | single | 2.0 | 1773.6 | — | —/4.3 | — | —/1769.0 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2 [max_new_tokens=512, seq_len=256] | 8 | single | 3.3 | 1832.4 | — | —/5.4 | — | —/1826.7 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2 [max_new_tokens=512, seq_len=256] | 16 | single | 5.1 | 1828.4 | — | —/8.6 | — | —/1819.4 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2 [max_new_tokens=512, seq_len=256] | 32 | single | 11.4 | 1806.9 | — | —/16.2 | — | —/1790.5 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2 [max_new_tokens=512, seq_len=256] | 64 | single | 24.5 | 2550.9 | — | —/35.9 | — | —/2514.7 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2 [max_new_tokens=512, seq_len=256] | 128 | single | 50.8 | 4483.9 | — | —/71.4 | — | —/4412.3 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2 [max_new_tokens=512, seq_len=512] | 1 | single | 2.3 | 1775.9 | — | —/4.4 | — | —/1771.3 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2 [max_new_tokens=512, seq_len=512] | 8 | single | 5.6 | 1848.7 | — | —/8.7 | — | —/1839.7 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2 [max_new_tokens=512, seq_len=512] | 16 | single | 12.2 | 1839.5 | — | —/16.4 | — | —/1822.8 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2 [max_new_tokens=512, seq_len=512] | 32 | single | 25.8 | 2000.4 | — | —/36.2 | — | —/1964.0 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2 [max_new_tokens=512, seq_len=512] | 64 | single | 53.0 | 3540.5 | — | —/71.8 | — | —/3468.5 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2 [max_new_tokens=512, seq_len=512] | 128 | single | 109.1 | 6415.0 | — | —/143.3 | — | —/6271.4 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=128] | 1 | single | 626.3 | 772.6 | -18.9% | 4.8/6.6 | -27.5% | 621.5/765.7 | -18.8% | -18.8% | +23.4% | ⚠예측기 미검증 구조 |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=128] | 8 | single | 645.2 | 801.8 | -19.5% | 5.5/6.9 | -21.0% | 639.8/794.6 | -19.5% | -19.5% | +24.3% | ⚠예측기 미검증 구조 |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=128] | 16 | single | 649.4 | 810.8 | -19.9% | 5.9/10.2 | -42.4% | 643.4/800.2 | -19.6% | -19.6% | +24.9% | ⚠예측기 미검증 구조 |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=128] | 32 | single | 676.7 | 819.4 | -17.4% | 7.8/17.1 | -54.4% | 668.9/802.0 | -16.6% | -16.6% | +21.1% | ⚠예측기 미검증 구조 |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=128] | 64 | single | 793.2 | 845.1 | -6.1% | 25.3/36.7 | -31.0% | 767.9/808.2 | -5.0% | -5.0% | +6.5% | ⚠예측기 미검증 구조 |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=128] | 128 | single | 1027.6 | 1295.3 | -20.7% | 60.4/82.4 | -26.7% | 967.2/1212.6 | -20.2% | -20.2% | +26.0% | ⚠예측기 미검증 구조 |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=256] | 1 | single | 627.2 | 790.9 | -20.7% | 4.9/6.5 | -23.6% | 622.3/784.2 | -20.6% | -20.6% | +26.1% | ⚠예측기 미검증 구조 |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=256] | 8 | single | 659.3 | 821.6 | -19.8% | 5.9/10.3 | -42.6% | 653.4/811.0 | -19.4% | -19.4% | +24.6% | ⚠예측기 미검증 구조 |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=256] | 16 | single | 670.2 | 819.8 | -18.2% | 9.5/17.2 | -44.5% | 660.7/802.4 | -17.7% | -17.7% | +22.3% | ⚠예측기 미검증 구조 |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=256] | 32 | steady | 712.6 | 822.0 | -13.3% | 31.5/36.9 | -14.6% | 681.0/784.9 | -13.2% | -13.2% | +15.4% | ⚠예측기 미검증 구조 |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=256] | 64 | single | 1039.1 | 1117.8 | -7.0% | 79.9/82.5 | -3.2% | 959.2/1035.0 | -7.3% | -7.3% | +7.6% | ⚠예측기 미검증 구조 |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=256] | 128 | single | 1674.1 | 2012.2 | -16.8% | 165.5/168.1 | -1.6% | 1508.6/1843.8 | -18.2% | -18.2% | +20.2% | ⚠예측기 미검증 구조 |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=512] | 1 | single | 5.1 | 780.9 | — | —/6.8 | — | —/773.8 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=512] | 8 | single | 16.0 | 841.8 | — | —/17.4 | — | —/824.1 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=512] | 16 | single | 35.2 | 834.0 | — | —/37.6 | — | —/796.1 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=512] | 32 | single | 75.3 | 973.5 | — | —/83.0 | — | —/889.8 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=512] | 64 | single | 150.3 | 1838.8 | — | —/168.4 | — | —/1669.6 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=512] | 128 | single | 309.1 | 3388.9 | — | —/335.3 | — | —/3053.3 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=128] | 1 | single | 1252.8 | 1556.5 | -19.5% | 4.8/6.7 | -28.5% | 1248.0/1549.5 | -19.5% | -19.5% | +24.2% | ⚠예측기 미검증 구조 |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=128] | 8 | single | 1303.0 | 1625.7 | -19.8% | 5.5/7.2 | -23.3% | 1297.6/1618.2 | -19.8% | -19.8% | +24.8% | ⚠예측기 미검증 구조 |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=128] | 16 | single | 1314.6 | 1619.3 | -18.8% | 5.9/10.4 | -43.1% | 1308.7/1608.6 | -18.6% | -18.6% | +23.2% | ⚠예측기 미검증 구조 |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=128] | 32 | single | 1362.6 | 1614.6 | -15.6% | 7.8/17.2 | -54.6% | 1354.8/1597.1 | -15.2% | -15.2% | +18.5% | ⚠예측기 미검증 구조 |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=128] | 64 | single | 1758.9 | 1896.0 | -7.2% | 25.3/37.2 | -31.9% | 1733.6/1858.8 | -6.7% | -6.7% | +7.8% | ⚠예측기 미검증 구조 |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=128] | 128 | single | 2545.8 | 3151.4 | -19.2% | 60.4/82.1 | -26.4% | 2485.4/3069.0 | -19.0% | -19.0% | +23.8% | ⚠예측기 미검증 구조 |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=256] | 1 | single | 1254.5 | 1586.6 | -20.9% | 4.9/6.6 | -25.0% | 1249.6/1579.7 | -20.9% | -20.9% | +26.5% | ⚠예측기 미검증 구조 |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=256] | 8 | single | 1330.8 | 1645.7 | -19.1% | 5.9/10.5 | -43.3% | 1324.9/1635.0 | -19.0% | -19.0% | +23.7% | ⚠예측기 미검증 구조 |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=256] | 16 | single | 1352.9 | 1629.8 | -17.0% | 9.5/17.2 | -44.7% | 1343.3/1612.2 | -16.7% | -16.7% | +20.5% | ⚠예측기 미검증 구조 |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=256] | 32 | single | 1410.6 | 1616.8 | -12.8% | 31.5/37.2 | -15.2% | 1379.1/1579.3 | -12.7% | -12.7% | +14.6% | ⚠예측기 미검증 구조 |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=256] | 64 | single | 2197.3 | 2471.6 | -11.1% | 79.9/82.5 | -3.2% | 2117.4/2388.7 | -11.4% | -11.4% | +12.5% | ⚠예측기 미검증 구조 |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=256] | 128 | single | 3737.7 | 4484.9 | -16.7% | 165.5/168.1 | -1.6% | 3572.3/4316.5 | -17.2% | -17.2% | +20.0% | ⚠예측기 미검증 구조 |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=512] | 1 | single | 5.1 | 1562.6 | — | —/6.9 | — | —/1555.5 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=512] | 8 | single | 16.0 | 1663.8 | — | —/17.5 | — | —/1645.9 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=512] | 16 | single | 35.2 | 1632.7 | — | —/37.6 | — | —/1594.7 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=512] | 32 | single | 75.3 | 2017.9 | — | —/83.1 | — | —/1934.4 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=512] | 64 | single | 150.3 | 3838.0 | — | —/168.3 | — | —/3669.4 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=512] | 128 | single | 309.1 | 7062.9 | — | —/335.5 | — | —/6726.8 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=128] | 1 | single | 3.7 | 3130.1 | — | —/6.8 | — | —/3123.0 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=128] | 8 | single | 5.9 | 3264.6 | — | —/7.2 | — | —/3257.1 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=128] | 16 | single | 8.1 | 3234.8 | — | —/10.6 | — | —/3223.8 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=128] | 32 | single | 14.3 | 3322.4 | — | —/17.4 | — | —/3304.8 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=128] | 64 | single | 31.4 | 4916.3 | — | —/37.0 | — | —/4878.7 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=128] | 128 | single | 70.2 | 8704.0 | — | —/82.3 | — | —/8621.4 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=256] | 1 | single | 4.3 | 3175.8 | — | —/6.8 | — | —/3168.7 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=256] | 8 | single | 8.5 | 3313.2 | — | —/10.6 | — | —/3302.2 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=256] | 16 | single | 14.9 | 3250.6 | — | —/17.4 | — | —/3232.9 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=256] | 32 | single | 32.4 | 3582.1 | — | —/36.9 | — | —/3544.9 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=256] | 64 | single | 72.0 | 6157.3 | — | —/82.4 | — | —/6074.6 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=256] | 128 | single | 144.8 | 11235.9 | — | —/168.5 | — | —/11067.1 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=512] | 1 | single | 5.1 | 3133.3 | — | —/7.0 | — | —/3126.0 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=512] | 8 | single | 16.0 | 3339.7 | — | —/17.7 | — | —/3321.7 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=512] | 16 | single | 35.2 | 3237.9 | — | —/37.3 | — | —/3200.3 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=512] | 32 | single | 75.3 | 4642.6 | — | —/82.8 | — | —/4558.8 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=512] | 64 | single | 150.3 | 8763.4 | — | —/168.5 | — | —/8594.5 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=512] | 128 | single | 309.1 | 16216.2 | — | —/335.9 | — | —/15879.9 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=128] | 1 | single | 1528.0 | 1477.1 | +3.4% | 11.1/11.5 | -3.8% | 1516.9/1465.3 | +3.5% | +3.5% | -3.3% | ⚠예측기 미검증 구조 |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=128] | 8 | single | 1555.0 | 1483.1 | +4.8% | 11.3/18.3 | -38.3% | 1543.6/1464.4 | +5.4% | +5.4% | -4.6% | ⚠예측기 미검증 구조 |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=128] | 16 | single | 1553.2 | 1511.0 | +2.8% | 11.8/31.3 | -62.2% | 1541.3/1479.2 | +4.2% | +4.2% | -2.7% | ⚠예측기 미검증 구조 |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=128] | 32 | single | 1623.0 | 1570.3 | +3.4% | 37.7/60.0 | -37.2% | 1585.3/1510.1 | +5.0% | +5.0% | -3.2% | ⚠예측기 미검증 구조 |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=128] | 64 | single | 1974.2 | 2292.5 | -13.9% | 86.0/142.1 | -39.5% | 1888.2/2150.1 | -12.2% | -12.2% | +16.1% | ⚠예측기 미검증 구조 |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=128] | 128 | single | 3012.5 | 3974.6 | -24.2% | 198.4/283.3 | -30.0% | 2814.0/3690.8 | -23.8% | -23.8% | +31.9% | ⚠예측기 미검증 구조 |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=256] | 1 | single | 1529.1 | 1550.3 | -1.4% | 10.9/11.8 | -8.1% | 1518.2/1538.1 | -1.3% | -1.3% | +1.4% | ⚠예측기 미검증 구조 |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=256] | 8 | single | 1545.5 | 1542.1 | +0.2% | 13.9/31.6 | -56.0% | 1531.6/1510.1 | +1.4% | +1.4% | -0.2% | ⚠예측기 미검증 구조 |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=256] | 16 | single | 1576.3 | 1560.1 | +1.0% | 46.4/60.2 | -22.9% | 1529.8/1499.5 | +2.0% | +2.0% | -1.0% | ⚠예측기 미검증 구조 |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=256] | 32 | steady | 1852.9 | 2008.3 | -7.7% | 119.8/143.2 | -16.3% | 1733.1/1865.3 | -7.1% | -7.1% | +8.4% | ⚠예측기 미검증 구조 |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=256] | 64 | single | 2888.1 | 3404.2 | -15.2% | 248.2/283.7 | -12.5% | 2639.9/3120.1 | -15.4% | -15.4% | +17.9% | ⚠예측기 미검증 구조 |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=256] | 128 | single | 5036.7 | 6150.7 | -18.1% | 511.7/578.0 | -11.5% | 4525.0/5572.4 | -18.8% | -18.8% | +22.1% | ⚠예측기 미검증 구조 |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=512] | 1 | single | 14.1 | 1504.2 | — | —/13.9 | — | —/1489.9 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=512] | 8 | single | 67.1 | 1561.5 | — | —/61.1 | — | —/1500.0 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=512] | 16 | single | 137.3 | 1859.6 | — | —/144.2 | — | —/1715.1 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=512] | 32 | single | 272.4 | 3118.7 | — | —/284.3 | — | —/2834.1 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=512] | 64 | single | 554.4 | 5625.4 | — | —/578.1 | — | —/5046.9 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=512] | 128 | single | 1103.9 | 10437.4 | — | —/1152.9 | — | —/9283.9 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=128] | 1 | single | 3057.5 | 3004.5 | +1.8% | 11.1/11.7 | -5.1% | 3046.5/2992.5 | +1.8% | +1.8% | -1.7% | ⚠예측기 미검증 구조 |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=128] | 8 | single | 3098.5 | 2972.1 | +4.3% | 11.3/18.4 | -38.6% | 3087.2/2953.2 | +4.5% | +4.5% | -4.1% | ⚠예측기 미검증 구조 |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=128] | 16 | single | 3095.0 | 2985.7 | +3.7% | 11.8/31.6 | -62.6% | 3083.1/2953.2 | +4.4% | +4.4% | -3.5% | ⚠예측기 미검증 구조 |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=128] | 32 | single | 3369.1 | 3446.9 | -2.3% | 37.7/60.0 | -37.2% | 3331.4/3387.1 | -1.6% | -1.6% | +2.3% | ⚠예측기 미검증 구조 |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=128] | 64 | single | 4631.9 | 5433.2 | -14.7% | 86.0/142.4 | -39.6% | 4545.9/5290.5 | -14.1% | -14.1% | +17.3% | ⚠예측기 미검증 구조 |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=128] | 128 | single | 7566.3 | 9584.6 | -21.1% | 198.4/283.7 | -30.1% | 7367.9/9300.5 | -20.8% | -20.8% | +26.7% | ⚠예측기 미검증 구조 |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=256] | 1 | single | 3059.9 | 3045.9 | +0.5% | 10.9/11.7 | -7.3% | 3049.0/3033.8 | +0.5% | +0.5% | -0.5% | ⚠예측기 미검증 구조 |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=256] | 8 | single | 3076.8 | 3013.5 | +2.1% | 13.9/32.1 | -56.7% | 3062.9/2980.9 | +2.8% | +2.8% | -2.1% | ⚠예측기 미검증 구조 |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=256] | 16 | single | 3106.4 | 3042.4 | +2.1% | 46.4/60.4 | -23.1% | 3060.0/2982.0 | +2.6% | +2.6% | -2.1% | ⚠예측기 미검증 구조 |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=256] | 32 | single | 3747.9 | 4347.3 | -13.8% | 119.8/142.7 | -16.1% | 3628.1/4204.2 | -13.7% | -13.7% | +16.0% | ⚠예측기 미검증 구조 |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=256] | 64 | single | 6303.3 | 7530.6 | -16.3% | 248.2/283.7 | -12.5% | 6055.2/7246.5 | -16.4% | -16.4% | +19.5% | ⚠예측기 미검증 구조 |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=256] | 128 | single | 11315.0 | 13635.4 | -17.0% | 511.7/578.1 | -11.5% | 10803.3/13056.6 | -17.3% | -17.3% | +20.5% | ⚠예측기 미검증 구조 |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=512] | 1 | single | 14.1 | 3021.0 | — | —/14.0 | — | —/3006.7 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=512] | 8 | single | 67.1 | 3083.5 | — | —/60.9 | — | —/3022.4 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=512] | 16 | single | 137.3 | 3824.8 | — | —/144.1 | — | —/3680.3 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=512] | 32 | single | 272.4 | 6503.4 | — | —/284.3 | — | —/6218.7 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=512] | 64 | single | 554.4 | 11666.9 | — | —/578.4 | — | —/11088.0 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=512] | 128 | single | 1103.9 | 21656.6 | — | —/1153.0 | — | —/20502.7 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=128] | 1 | single | 8.7 | 6018.3 | — | —/11.8 | — | —/6006.2 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=128] | 8 | single | 18.9 | 5982.8 | — | —/18.6 | — | —/5963.8 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=128] | 16 | single | 28.0 | 6254.1 | — | —/31.9 | — | —/6222.4 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=128] | 32 | single | 60.6 | 8638.7 | — | —/59.6 | — | —/8578.7 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=128] | 64 | single | 127.3 | 14645.2 | — | —/142.4 | — | —/14502.4 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=128] | 128 | single | 256.6 | 26419.3 | — | —/284.0 | — | —/26135.1 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=256] | 1 | single | 10.3 | 6076.7 | — | —/11.8 | — | —/6064.5 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=256] | 8 | single | 29.3 | 6055.5 | — | —/32.4 | — | —/6022.5 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=256] | 16 | single | 63.3 | 6743.0 | — | —/60.5 | — | —/6682.2 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=256] | 32 | single | 131.2 | 10590.4 | — | —/143.0 | — | —/10447.0 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=256] | 64 | single | 262.3 | 18657.4 | — | —/284.1 | — | —/18372.9 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=256] | 128 | single | 536.5 | 34212.1 | — | —/578.4 | — | —/33632.5 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=512] | 1 | single | 14.1 | 6065.9 | — | —/14.1 | — | —/6051.4 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=512] | 8 | single | 67.1 | 6140.0 | — | —/61.4 | — | —/6078.3 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=512] | 16 | single | 137.3 | 8489.3 | — | —/144.4 | — | —/8344.5 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=512] | 32 | single | 272.4 | 14780.0 | — | —/284.5 | — | —/14494.9 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=512] | 64 | single | 554.4 | 26584.2 | — | —/578.7 | — | —/26005.0 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=512] | 128 | single | 1103.9 | 49697.3 | — | —/1153.3 | — | —/48543.0 | — | — | — | 제외: prefill_fallback |

### 6.2 generate — 모델별 평균 절대오차 (범위), 배치 1 과 배치 8 이상

| model | 구분 | n | 요청 지연 | prefill | decode(토큰당 TPOT) |
|---|---|---|---|---|---|
| Qwen/Qwen2-1.5B | 배치 1 | 9 | 8.3% (7.0~9.7) | 4.7% (2.0~9.2) | 8.4% (7.0~9.9) |
| Qwen/Qwen2-1.5B | 배치 ≥ 8 | 45 | 10.4% (0.6~33.1) | 7.8% (0.1~20.9) | 11.0% (0.4~35.2) |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 | 배치 1 | 9 | 11.0% (8.8~12.2) | 3.0% (0.4~6.4) | 11.1% (8.8~12.3) |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 | 배치 ≥ 8 | 45 | 12.6% (0.3~33.7) | 28.7% (1.5~70.0) | 13.3% (1.3~36.7) |
| facebook/opt-125m | 배치 1 | 9 | 18.0% (16.8~19.1) | 28.1% (25.7~31.7) | 18.0% (16.7~19.1) |
| facebook/opt-125m | 배치 ≥ 8 | 45 | 15.3% (1.1~21.7) | 19.7% (9.3~27.2) | 15.3% (0.2~22.0) |
| google-t5/t5-3b | 배치 1 | 9 | 8.6% (7.7~9.7) | 25.6% (22.8~28.0) | 8.4% (7.4~9.5) |
| google-t5/t5-3b | 배치 ≥ 8 | 45 | 20.6% (2.0~55.4) | 13.2% (3.7~18.4) | 21.1% (2.1~60.0) |
| google-t5/t5-base | 배치 1 | 9 | 18.3% (16.9~19.6) | 17.9% (16.1~19.6) | 18.3% (16.9~19.6) |
| google-t5/t5-base | 배치 ≥ 8 | 45 | 17.9% (7.1~32.2) | 16.1% (11.0~21.2) | 18.0% (7.1~33.5) |
| google-t5/t5-small | 배치 1 | 9 | 25.7% (25.3~26.1) | 29.1% (26.9~30.9) | 25.7% (25.2~26.1) |
| google-t5/t5-small | 배치 ≥ 8 | 45 | 26.6% (20.6~28.8) | 22.3% (11.9~31.6) | 26.7% (20.8~28.8) |
| openai-community/gpt2 | 배치 1 | 4 | 17.7% (17.2~18.5) | 28.9% (26.7~31.0) | 17.6% (17.0~18.4) |
| openai-community/gpt2 | 배치 ≥ 8 | 20 | 16.6% (8.2~20.6) | 31.6% (8.7~49.7) | 16.3% (7.9~20.4) |
| openai-community/gpt2-medium | 배치 1 | 4 | 20.0% (18.9~20.9) | 26.2% (23.6~28.5) | 20.0% (18.8~20.9) |
| openai-community/gpt2-medium | 배치 ≥ 8 | 20 | 15.8% (6.1~20.7) | 28.5% (1.6~54.6) | 15.7% (5.0~20.2) |
| openai-community/gpt2-xl | 배치 1 | 4 | 1.8% (0.5~3.4) | 6.1% (3.8~8.1) | 1.8% (0.5~3.5) |
| openai-community/gpt2-xl | 배치 ≥ 8 | 20 | 9.4% (0.2~24.2) | 32.7% (11.5~62.6) | 9.7% (1.4~23.8) |

### 6.3 오차가 어디서 나나 — prefill vs decode (부호 있는 오차의 중앙값)

| model | n | prefill 오차 중앙값 | decode 오차 중앙값 | 더 큰 쪽 |
|---|---|---|---|---|
| Qwen/Qwen2-1.5B | 54 | +3.0% | +7.0% | decode |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 | 54 | +13.5% | +9.4% | prefill |
| facebook/opt-125m | 54 | -21.2% | -17.2% | prefill |
| google-t5/t5-3b | 54 | -14.9% | -11.2% | prefill |
| google-t5/t5-base | 54 | -16.8% | -17.7% | decode |
| google-t5/t5-small | 54 | -27.2% | -27.0% | prefill |
| openai-community/gpt2 | 24 | -31.9% | -17.9% | prefill |
| openai-community/gpt2-medium | 24 | -27.1% | -18.4% | prefill |
| openai-community/gpt2-xl | 24 | -26.5% | -0.4% | prefill |

→ 예측기 담당에게 넘길 근거다. 부호가 +면 예측이 실측보다 크다 (과대 예측).

### 6.4 이미지 — 해상도별 처리량 오차 (예측 vs A)

| model | 해상도 | n | 평균 절대오차 (범위) | 비고 |
|---|---|---|---|---|
| microsoft/resnet-18 | 128 | 6 | 41.7% (5.9~68.0) | 224 외 해상도는 예측기 미검증 구간 (예측기는 경고만 낸다) |
| microsoft/resnet-18 | 224 | 6 | 25.6% (3.6~61.8) |  |
| microsoft/resnet-18 | 256 | 6 | 24.0% (4.2~68.8) | 224 외 해상도는 예측기 미검증 구간 (예측기는 경고만 낸다) |
| microsoft/resnet-18 | 512 | 6 | 18.9% (5.0~59.2) | 224 외 해상도는 예측기 미검증 구간 (예측기는 경고만 낸다) |
| microsoft/resnet-50 | 128 | 6 | 54.7% (21.0~82.4) | 224 외 해상도는 예측기 미검증 구간 (예측기는 경고만 낸다) |
| microsoft/resnet-50 | 224 | 6 | 37.2% (18.3~66.5) |  |
| microsoft/resnet-50 | 256 | 6 | 34.7% (9.2~75.9) | 224 외 해상도는 예측기 미검증 구간 (예측기는 경고만 낸다) |
| microsoft/resnet-50 | 512 | 6 | 31.8% (15.6~65.6) | 224 외 해상도는 예측기 미검증 구간 (예측기는 경고만 낸다) |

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
- openai-community/gpt2-xl [max_new_tokens=128, seq_len=512] b64: prefill_fallback
- openai-community/gpt2-xl [max_new_tokens=128, seq_len=512] b128: prefill_fallback
- openai-community/gpt2-xl [max_new_tokens=256, seq_len=512] b1: prefill_fallback
- openai-community/gpt2-xl [max_new_tokens=256, seq_len=512] b8: prefill_fallback
- openai-community/gpt2-xl [max_new_tokens=256, seq_len=512] b16: prefill_fallback
- openai-community/gpt2-xl [max_new_tokens=256, seq_len=512] b32: prefill_fallback
- openai-community/gpt2-xl [max_new_tokens=256, seq_len=512] b64: prefill_fallback
- openai-community/gpt2-xl [max_new_tokens=256, seq_len=512] b128: prefill_fallback
- openai-community/gpt2-xl [max_new_tokens=512, seq_len=128] b1: prefill_fallback
- openai-community/gpt2-xl [max_new_tokens=512, seq_len=128] b8: prefill_fallback
- openai-community/gpt2-xl [max_new_tokens=512, seq_len=128] b16: prefill_fallback
- openai-community/gpt2-xl [max_new_tokens=512, seq_len=128] b32: prefill_fallback
- openai-community/gpt2-xl [max_new_tokens=512, seq_len=128] b64: prefill_fallback
- openai-community/gpt2-xl [max_new_tokens=512, seq_len=128] b128: prefill_fallback
- openai-community/gpt2-xl [max_new_tokens=512, seq_len=256] b1: prefill_fallback
- openai-community/gpt2-xl [max_new_tokens=512, seq_len=256] b8: prefill_fallback
- openai-community/gpt2-xl [max_new_tokens=512, seq_len=256] b16: prefill_fallback
- openai-community/gpt2-xl [max_new_tokens=512, seq_len=256] b32: prefill_fallback
- openai-community/gpt2-xl [max_new_tokens=512, seq_len=256] b64: prefill_fallback
- openai-community/gpt2-xl [max_new_tokens=512, seq_len=256] b128: prefill_fallback
- openai-community/gpt2-xl [max_new_tokens=512, seq_len=512] b1: prefill_fallback
- openai-community/gpt2-xl [max_new_tokens=512, seq_len=512] b8: prefill_fallback
- openai-community/gpt2-xl [max_new_tokens=512, seq_len=512] b16: prefill_fallback
- openai-community/gpt2-xl [max_new_tokens=512, seq_len=512] b32: prefill_fallback
- openai-community/gpt2-xl [max_new_tokens=512, seq_len=512] b64: prefill_fallback
- openai-community/gpt2-xl [max_new_tokens=512, seq_len=512] b128: prefill_fallback

