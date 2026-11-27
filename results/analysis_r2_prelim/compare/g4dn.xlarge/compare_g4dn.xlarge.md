# 예측 처리량 vs 실측 처리량 — 예측 타깃 g4dn.xlarge (Tesla T4) / 실측 g4dn.xlarge (Tesla T4)

> 처리량 정의: 초당 처리 건수(rps) = batch ÷ 1회 forward 벽시계 시간 (H2D·D2H 포함).  
> 한 건 = 입력 1개 (이미지 1장 / 128토큰 문장 1개 / 오디오 2초). 토큰/초가 아니며, 디코딩(generate)은 포함하지 않는다.  
> 오차율 = |예측 − 실측| ÷ 실측. 실측 = 평형 지속 처리량 C (thermal_mode=warm, 평형 판정 통과).  
> 오차율은 예측기 출력과 실제 인스턴스 실측의 차이이며, 예측기 내부 ML 모델의 학습 오차가 아니다.

측정: 2026-11-15T18:37:51.774889+00:00, torch 2.6.0+cu124, driver 595.112.07
실측 행 506개 (ok 506 / oom 0 / error 0 / dry_run 0), 예측 성공 482개
중복으로 버린 실측 행: 0

> ⚠️ **mixed_gpu_unit: gpu_uuid 2개 {GPU-2041fa28: 498행, GPU-f088e154: 8행} — 같은 인스턴스 타입의 다른 GPU 개체**

## 1. 처리량 ★
| model | batch | n | 예측 P | A 중앙값 | C 중앙값 | C 평균 ± 표준편차 | C CV | P/C | 오차율(%) | 평형 판정 |
|---|---|---|---|---|---|---|---|---|---|---|
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=128] | 1 | 1 | 0.21 | 0.24 | — | — | - | — | — | - |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=128] | 8 | 1 | 1.55 | 1.82 | — | — | - | — | — | - |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=128] | 16 | 1 | 2.75 | 3.57 | — | — | - | — | — | - |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=128] | 32 | 1 | 4.55 | 6.09 | — | — | - | — | — | - |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=128] | 64 | 1 | 6.96 | 8.20 | — | — | - | — | — | - |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=128] | 128 | 1 | 9.48 | 9.68 | — | — | - | — | — | - |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=256] | 1 | 1 | 0.21 | 0.24 | — | — | - | — | — | - |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=256] | 8 | 1 | 1.44 | 1.80 | — | — | - | — | — | - |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=256] | 16 | 1 | 2.40 | 3.40 | — | — | - | — | — | - |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=256] | 32 | 1 | 3.69 | 4.69 | 4.68 | 4.68 ± - | - | 0.787 | 21.3 | 통과 |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=256] | 64 | 1 | 5.23 | 5.72 | — | — | - | — | — | - |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=256] | 128 | 1 | 6.62 | 6.40 | — | — | - | — | — | - |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=512] | 1 | 1 | 0.21 | 0.24 | — | — | - | — | — | - |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=512] | 8 | 1 | 1.26 | 1.71 | — | — | - | — | — | - |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=512] | 16 | 1 | 1.91 | 2.62 | — | — | - | — | — | - |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=512] | 32 | 1 | 2.66 | 3.16 | — | — | - | — | — | - |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=512] | 64 | 1 | 3.48 | 3.60 | — | — | - | — | — | - |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=512] | 128 | 1 | 4.08 | 3.92 | — | — | - | — | — | - |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=128] | 1 | 1 | 0.11 | 0.12 | — | — | - | — | — | - |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=128] | 8 | 1 | 0.77 | 0.93 | — | — | - | — | — | - |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=128] | 16 | 1 | 1.34 | 1.82 | — | — | - | — | — | - |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=128] | 32 | 1 | 2.21 | 2.86 | — | — | - | — | — | - |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=128] | 64 | 1 | 3.38 | 3.77 | — | — | - | — | — | - |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=128] | 128 | 1 | 4.59 | 4.41 | — | — | - | — | — | - |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=256] | 1 | 1 | 0.11 | 0.12 | — | — | - | — | — | - |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=256] | 8 | 1 | 0.73 | 0.92 | — | — | - | — | — | - |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=256] | 16 | 1 | 1.20 | 1.70 | — | — | - | — | — | - |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=256] | 32 | 1 | 1.86 | 2.31 | — | — | - | — | — | - |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=256] | 64 | 1 | 2.70 | 2.84 | — | — | - | — | — | - |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=256] | 128 | 1 | 3.46 | 3.18 | — | — | - | — | — | - |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=512] | 1 | 1 | 0.11 | 0.12 | — | — | - | — | — | - |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=512] | 8 | 1 | 0.65 | 0.89 | — | — | - | — | — | - |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=512] | 16 | 1 | 1.01 | 1.35 | — | — | - | — | — | - |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=512] | 32 | 1 | 1.44 | 1.66 | — | — | - | — | — | - |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=512] | 64 | 1 | 1.93 | 1.91 | — | — | - | — | — | - |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=512] | 128 | 1 | 2.31 | 2.07 | — | — | - | — | — | - |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=128] | 1 | 1 | 0.05 | 0.06 | — | — | - | — | — | - |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=128] | 8 | 1 | 0.37 | 0.47 | — | — | - | — | — | - |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=128] | 16 | 1 | 0.62 | 0.86 | — | — | - | — | — | - |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=128] | 32 | 1 | 0.99 | 1.22 | — | — | - | — | — | - |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=128] | 64 | 1 | 1.47 | 1.53 | — | — | - | — | — | - |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=128] | 128 | 1 | 1.93 | 1.70 | — | — | - | — | — | - |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=256] | 1 | 1 | 0.05 | 0.06 | — | — | - | — | — | - |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=256] | 8 | 1 | 0.35 | 0.46 | — | — | - | — | — | - |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=256] | 16 | 1 | 0.57 | 0.78 | — | — | - | — | — | - |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=256] | 32 | 1 | 0.87 | 1.03 | — | — | - | — | — | - |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=256] | 64 | 1 | 1.24 | 1.23 | — | — | - | — | — | - |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=256] | 128 | 1 | 1.56 | 1.33 | — | — | - | — | — | - |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=512] | 1 | 1 | 0.05 | 0.06 | — | — | - | — | — | - |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=512] | 8 | 1 | 0.32 | 0.45 | — | — | - | — | — | - |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=512] | 16 | 1 | 0.50 | 0.64 | — | — | - | — | — | - |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=512] | 32 | 1 | 0.71 | 0.78 | — | — | - | — | — | - |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=512] | 64 | 1 | 0.95 | 0.87 | — | — | - | — | — | - |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=512] | 128 | 1 | 1.14 | 0.94 | — | — | - | — | — | - |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=128] | 1 | 1 | 0.28 | 0.32 | — | — | - | — | — | - |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=128] | 8 | 1 | 2.01 | 2.40 | — | — | - | — | — | - |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=128] | 16 | 1 | 3.73 | 4.66 | — | — | - | — | — | - |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=128] | 32 | 1 | 6.29 | 7.29 | — | — | - | — | — | - |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=128] | 64 | 1 | 8.95 | 9.29 | — | — | - | — | — | - |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=128] | 128 | 1 | 11.80 | 10.46 | — | — | - | — | — | - |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=256] | 1 | 1 | 0.28 | 0.32 | — | — | - | — | — | - |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=256] | 8 | 1 | 1.90 | 2.32 | — | — | - | — | — | - |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=256] | 16 | 1 | 3.21 | 4.26 | — | — | - | — | — | - |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=256] | 32 | 1 | 4.92 | 5.37 | 5.37 | 5.37 ± - | - | 0.918 | 8.2 | 통과 |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=256] | 64 | 1 | 6.44 | 6.33 | — | — | - | — | — | - |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=256] | 128 | 1 | 7.85 | 6.83 | — | — | - | — | — | - |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=512] | 1 | 1 | 0.28 | 0.32 | — | — | - | — | — | - |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=512] | 8 | 1 | 1.64 | 2.23 | — | — | - | — | — | - |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=512] | 16 | 1 | 2.44 | 3.04 | — | — | - | — | — | - |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=512] | 32 | 1 | 3.36 | 3.50 | — | — | - | — | — | - |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=512] | 64 | 1 | 4.02 | 3.85 | — | — | - | — | — | - |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=512] | 128 | 1 | 4.55 | 4.02 | — | — | - | — | — | - |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=128] | 1 | 1 | 0.14 | 0.16 | — | — | - | — | — | - |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=128] | 8 | 1 | 1.00 | 1.22 | — | — | - | — | — | - |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=128] | 16 | 1 | 1.82 | 2.36 | — | — | - | — | — | - |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=128] | 32 | 1 | 3.04 | 3.31 | — | — | - | — | — | - |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=128] | 64 | 1 | 4.28 | 4.12 | — | — | - | — | — | - |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=128] | 128 | 1 | 5.60 | 4.56 | — | — | - | — | — | - |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=256] | 1 | 1 | 0.14 | 0.16 | — | — | - | — | — | - |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=256] | 8 | 1 | 0.96 | 1.21 | — | — | - | — | — | - |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=256] | 16 | 1 | 1.62 | 2.08 | — | — | - | — | — | - |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=256] | 32 | 1 | 2.51 | 2.57 | — | — | - | — | — | - |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=256] | 64 | 1 | 3.31 | 3.01 | — | — | - | — | — | - |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=256] | 128 | 1 | 4.07 | 3.23 | — | — | - | — | — | - |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=512] | 1 | 1 | 0.14 | 0.16 | — | — | - | — | — | - |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=512] | 8 | 1 | 0.85 | 1.14 | — | — | - | — | — | - |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=512] | 16 | 1 | 1.30 | 1.53 | — | — | - | — | — | - |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=512] | 32 | 1 | 1.84 | 1.77 | — | — | - | — | — | - |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=512] | 64 | 1 | 2.25 | 1.96 | — | — | - | — | — | - |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=512] | 128 | 1 | 2.59 | 2.04 | — | — | - | — | — | - |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=128] | 1 | 1 | 0.07 | 0.08 | — | — | - | — | — | - |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=128] | 8 | 1 | 0.49 | 0.61 | — | — | - | — | — | - |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=128] | 16 | 1 | 0.84 | 1.04 | — | — | - | — | — | - |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=128] | 32 | 1 | 1.34 | 1.34 | — | — | - | — | — | - |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=128] | 64 | 1 | 1.81 | 1.58 | — | — | - | — | — | - |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=128] | 128 | 1 | 2.27 | 1.67 | — | — | - | — | — | - |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=256] | 1 | 1 | 0.07 | 0.08 | — | — | - | — | — | - |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=256] | 8 | 1 | 0.47 | 0.60 | — | — | - | — | — | - |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=256] | 16 | 1 | 0.76 | 0.92 | — | — | - | — | — | - |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=256] | 32 | 1 | 1.16 | 1.10 | — | — | - | — | — | - |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=256] | 64 | 1 | 1.49 | 1.25 | — | — | - | — | — | - |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=256] | 128 | 1 | 1.80 | 1.30 | — | — | - | — | — | - |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=512] | 1 | 1 | 0.07 | 0.08 | — | — | - | — | — | - |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=512] | 8 | 1 | 0.42 | 0.54 | — | — | - | — | — | - |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=512] | 16 | 1 | 0.64 | 0.71 | — | — | - | — | — | - |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=512] | 32 | 1 | 0.90 | 0.81 | — | — | - | — | — | - |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=512] | 64 | 1 | 1.10 | 0.87 | — | — | - | — | — | - |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=512] | 128 | 1 | 1.26 | 0.90 | — | — | - | — | — | - |
| facebook/opt-125m [max_new_tokens=128, seq_len=128] | 1 | 1 | 0.91 | 0.82 | — | — | - | — | — | - |
| facebook/opt-125m [max_new_tokens=128, seq_len=128] | 8 | 1 | 6.75 | 6.38 | — | — | - | — | — | - |
| facebook/opt-125m [max_new_tokens=128, seq_len=128] | 16 | 1 | 11.93 | 12.25 | — | — | - | — | — | - |
| facebook/opt-125m [max_new_tokens=128, seq_len=128] | 32 | 1 | 18.14 | 20.97 | — | — | - | — | — | - |
| facebook/opt-125m [max_new_tokens=128, seq_len=128] | 64 | 1 | 23.88 | 31.59 | — | — | - | — | — | - |
| facebook/opt-125m [max_new_tokens=128, seq_len=128] | 128 | 1 | 29.55 | 41.16 | — | — | - | — | — | - |
| facebook/opt-125m [max_new_tokens=128, seq_len=256] | 1 | 1 | 0.91 | 0.83 | — | — | - | — | — | - |
| facebook/opt-125m [max_new_tokens=128, seq_len=256] | 8 | 1 | 6.08 | 6.38 | — | — | - | — | — | - |
| facebook/opt-125m [max_new_tokens=128, seq_len=256] | 16 | 1 | 9.52 | 11.12 | — | — | - | — | — | - |
| facebook/opt-125m [max_new_tokens=128, seq_len=256] | 32 | 1 | 13.37 | 16.96 | 17.17 | 17.17 ± - | - | 0.779 | 22.1 | 통과 |
| facebook/opt-125m [max_new_tokens=128, seq_len=256] | 64 | 1 | 16.68 | 23.30 | — | — | - | — | — | - |
| facebook/opt-125m [max_new_tokens=128, seq_len=256] | 128 | 1 | 19.22 | 27.41 | — | — | - | — | — | - |
| facebook/opt-125m [max_new_tokens=128, seq_len=512] | 1 | 1 | 0.90 | 0.83 | — | — | - | — | — | - |
| facebook/opt-125m [max_new_tokens=128, seq_len=512] | 8 | 1 | 4.99 | 5.51 | — | — | - | — | — | - |
| facebook/opt-125m [max_new_tokens=128, seq_len=512] | 16 | 1 | 6.77 | 8.61 | — | — | - | — | — | - |
| facebook/opt-125m [max_new_tokens=128, seq_len=512] | 32 | 1 | 8.68 | 12.07 | — | — | - | — | — | - |
| facebook/opt-125m [max_new_tokens=128, seq_len=512] | 64 | 1 | 10.20 | 14.56 | — | — | - | — | — | - |
| facebook/opt-125m [max_new_tokens=256, seq_len=128] | 1 | 1 | 0.45 | 0.41 | — | — | - | — | — | - |
| facebook/opt-125m [max_new_tokens=256, seq_len=128] | 8 | 1 | 3.23 | 3.18 | — | — | - | — | — | - |
| facebook/opt-125m [max_new_tokens=256, seq_len=128] | 16 | 1 | 5.40 | 5.88 | — | — | - | — | — | - |
| facebook/opt-125m [max_new_tokens=256, seq_len=128] | 32 | 1 | 7.93 | 9.83 | — | — | - | — | — | - |
| facebook/opt-125m [max_new_tokens=256, seq_len=128] | 64 | 1 | 10.20 | 14.12 | — | — | - | — | — | - |
| facebook/opt-125m [max_new_tokens=256, seq_len=128] | 128 | 1 | 12.19 | 17.67 | — | — | - | — | — | - |
| facebook/opt-125m [max_new_tokens=256, seq_len=256] | 1 | 1 | 0.45 | 0.41 | — | — | - | — | — | - |
| facebook/opt-125m [max_new_tokens=256, seq_len=256] | 8 | 1 | 2.95 | 3.13 | — | — | - | — | — | - |
| facebook/opt-125m [max_new_tokens=256, seq_len=256] | 16 | 1 | 4.44 | 5.31 | — | — | - | — | — | - |
| facebook/opt-125m [max_new_tokens=256, seq_len=256] | 32 | 1 | 6.13 | 8.17 | — | — | - | — | — | - |
| facebook/opt-125m [max_new_tokens=256, seq_len=256] | 64 | 1 | 7.58 | 10.87 | — | — | - | — | — | - |
| facebook/opt-125m [max_new_tokens=256, seq_len=256] | 128 | 1 | 8.61 | 12.49 | — | — | - | — | — | - |
| facebook/opt-125m [max_new_tokens=256, seq_len=512] | 1 | 1 | 0.45 | 0.41 | — | — | - | — | — | - |
| facebook/opt-125m [max_new_tokens=256, seq_len=512] | 8 | 1 | 2.44 | 2.78 | — | — | - | — | — | - |
| facebook/opt-125m [max_new_tokens=256, seq_len=512] | 16 | 1 | 3.31 | 4.38 | — | — | - | — | — | - |
| facebook/opt-125m [max_new_tokens=256, seq_len=512] | 32 | 1 | 4.22 | 6.05 | — | — | - | — | — | - |
| facebook/opt-125m [max_new_tokens=256, seq_len=512] | 64 | 1 | 4.94 | 7.28 | — | — | - | — | — | - |
| facebook/opt-125m [max_new_tokens=512, seq_len=128] | 1 | 1 | 0.23 | 0.20 | — | — | - | — | — | - |
| facebook/opt-125m [max_new_tokens=512, seq_len=128] | 8 | 1 | 1.48 | 1.55 | — | — | - | — | — | - |
| facebook/opt-125m [max_new_tokens=512, seq_len=128] | 16 | 1 | 2.25 | 2.73 | — | — | - | — | — | - |
| facebook/opt-125m [max_new_tokens=512, seq_len=128] | 32 | 1 | 3.12 | 4.17 | — | — | - | — | — | - |
| facebook/opt-125m [max_new_tokens=512, seq_len=128] | 64 | 1 | 3.87 | 5.60 | — | — | - | — | — | - |
| facebook/opt-125m [max_new_tokens=512, seq_len=128] | 128 | 1 | 4.42 | 6.42 | — | — | - | — | — | - |
| facebook/opt-125m [max_new_tokens=512, seq_len=256] | 1 | 1 | 0.23 | 0.21 | — | — | - | — | — | - |
| facebook/opt-125m [max_new_tokens=512, seq_len=256] | 8 | 1 | 1.35 | 1.49 | — | — | - | — | — | - |
| facebook/opt-125m [max_new_tokens=512, seq_len=256] | 16 | 1 | 1.93 | 2.48 | — | — | - | — | — | - |
| facebook/opt-125m [max_new_tokens=512, seq_len=256] | 32 | 1 | 2.56 | 3.64 | — | — | - | — | — | - |
| facebook/opt-125m [max_new_tokens=512, seq_len=256] | 64 | 1 | 3.08 | 4.58 | — | — | - | — | — | - |
| facebook/opt-125m [max_new_tokens=512, seq_len=256] | 128 | 1 | 3.42 | 4.93 | — | — | - | — | — | - |
| facebook/opt-125m [max_new_tokens=512, seq_len=512] | 1 | 1 | 0.22 | 0.21 | — | — | - | — | — | - |
| facebook/opt-125m [max_new_tokens=512, seq_len=512] | 8 | 1 | 1.14 | 1.34 | — | — | - | — | — | - |
| facebook/opt-125m [max_new_tokens=512, seq_len=512] | 16 | 1 | 1.52 | 2.07 | — | — | - | — | — | - |
| facebook/opt-125m [max_new_tokens=512, seq_len=512] | 32 | 1 | 1.89 | 2.78 | — | — | - | — | — | - |
| facebook/opt-125m [max_new_tokens=512, seq_len=512] | 64 | 1 | 2.17 | 3.23 | — | — | - | — | — | - |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=128] | 1 | 1 | 0.20 | 0.18 | — | — | - | — | — | - |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=128] | 8 | 1 | 1.31 | 1.38 | — | — | - | — | — | - |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=128] | 16 | 1 | 2.20 | 2.63 | — | — | - | — | — | - |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=128] | 32 | 1 | 3.29 | 3.38 | — | — | - | — | — | - |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=256] | 1 | 1 | 0.10 | 0.09 | — | — | - | — | — | - |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=256] | 8 | 1 | 0.59 | 0.68 | — | — | - | — | — | - |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=256] | 16 | 1 | 0.95 | 1.21 | — | — | - | — | — | - |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=256] | 32 | 1 | 1.34 | 1.46 | — | — | - | — | — | - |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=512] | 1 | 1 | 0.05 | 0.05 | — | — | - | — | — | - |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=512] | 8 | 1 | 0.25 | 0.34 | — | — | - | — | — | - |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=512] | 16 | 1 | 0.37 | 0.48 | — | — | - | — | — | - |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=128] | 1 | 1 | 0.20 | 0.18 | — | — | - | — | — | - |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=128] | 8 | 1 | 1.21 | 1.30 | — | — | - | — | — | - |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=128] | 16 | 1 | 1.92 | 1.90 | — | — | - | — | — | - |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=128] | 32 | 1 | 2.76 | 2.18 | 2.17 | 2.17 ± - | - | 1.269 | 26.9 | 통과 |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=256] | 1 | 1 | 0.10 | 0.09 | — | — | - | — | — | - |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=256] | 8 | 1 | 0.56 | 0.67 | — | — | - | — | — | - |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=256] | 16 | 1 | 0.86 | 0.90 | — | — | - | — | — | - |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=512] | 1 | 1 | 0.05 | 0.05 | — | — | - | — | — | - |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=512] | 8 | 1 | 0.24 | 0.30 | — | — | - | — | — | - |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=512] | 16 | 1 | 0.34 | 0.38 | — | — | - | — | — | - |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=128] | 1 | 1 | 0.20 | 0.18 | — | — | - | — | — | - |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=128] | 8 | 1 | 1.02 | 0.96 | — | — | - | — | — | - |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=128] | 16 | 1 | 1.53 | 1.12 | — | — | - | — | — | - |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=256] | 1 | 1 | 0.10 | 0.09 | — | — | - | — | — | - |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=256] | 8 | 1 | 0.49 | 0.49 | — | — | - | — | — | - |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=256] | 16 | 1 | 0.73 | 0.57 | — | — | - | — | — | - |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=512] | 1 | 1 | 0.05 | 0.05 | — | — | - | — | — | - |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=512] | 8 | 1 | 0.21 | 0.23 | — | — | - | — | — | - |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=128] | 1 | 1 | 0.45 | 0.34 | — | — | - | — | — | - |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=128] | 8 | 1 | 3.50 | 2.65 | — | — | - | — | — | - |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=128] | 16 | 1 | 6.91 | 5.40 | — | — | - | — | — | - |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=128] | 32 | 1 | 13.21 | 10.53 | — | — | - | — | — | - |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=128] | 64 | 1 | 21.68 | 20.47 | — | — | - | — | — | - |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=128] | 128 | 1 | 31.39 | 35.81 | — | — | - | — | — | - |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=256] | 1 | 1 | 0.22 | 0.18 | — | — | - | — | — | - |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=256] | 8 | 1 | 1.76 | 1.36 | — | — | - | — | — | - |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=256] | 16 | 1 | 3.36 | 2.67 | — | — | - | — | — | - |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=256] | 32 | 1 | 6.26 | 5.36 | — | — | - | — | — | - |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=256] | 64 | 1 | 9.66 | 10.48 | — | — | - | — | — | - |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=256] | 128 | 1 | 13.51 | 15.62 | — | — | - | — | — | - |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=512] | 1 | 1 | 0.11 | 0.09 | — | — | - | — | — | - |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=512] | 8 | 1 | 0.88 | 0.68 | — | — | - | — | — | - |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=512] | 16 | 1 | 1.51 | 1.35 | — | — | - | — | — | - |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=512] | 32 | 1 | 2.68 | 2.64 | — | — | - | — | — | - |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=512] | 64 | 1 | 3.80 | 4.71 | — | — | - | — | — | - |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=512] | 128 | 1 | 4.84 | 5.85 | — | — | - | — | — | - |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=128] | 1 | 1 | 0.46 | 0.35 | — | — | - | — | — | - |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=128] | 8 | 1 | 3.52 | 2.67 | — | — | - | — | — | - |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=128] | 16 | 1 | 6.86 | 5.19 | — | — | - | — | — | - |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=128] | 32 | 1 | 11.20 | 10.08 | 10.21 | 10.21 ± - | - | 1.097 | 9.7 | 통과 |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=128] | 64 | 1 | 18.76 | 19.40 | — | — | - | — | — | - |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=128] | 128 | 1 | 27.40 | 22.99 | — | — | - | — | — | - |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=256] | 1 | 1 | 0.23 | 0.17 | — | — | - | — | — | - |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=256] | 8 | 1 | 1.76 | 1.33 | — | — | - | — | — | - |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=256] | 16 | 1 | 3.37 | 2.63 | — | — | - | — | — | - |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=256] | 32 | 1 | 5.21 | 5.21 | — | — | - | — | — | - |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=256] | 64 | 1 | 8.93 | 9.40 | — | — | - | — | — | - |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=256] | 128 | 1 | 12.10 | 10.76 | — | — | - | — | — | - |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=512] | 1 | 1 | 0.11 | 0.09 | — | — | - | — | — | - |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=512] | 8 | 1 | 0.87 | 0.66 | — | — | - | — | — | - |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=512] | 16 | 1 | 1.53 | 1.31 | — | — | - | — | — | - |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=512] | 32 | 1 | 2.35 | 2.61 | — | — | - | — | — | - |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=512] | 64 | 1 | 3.60 | 4.01 | — | — | - | — | — | - |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=512] | 128 | 1 | 4.48 | 4.42 | — | — | - | — | — | - |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=128] | 1 | 1 | 0.45 | 0.35 | — | — | - | — | — | - |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=128] | 8 | 1 | 3.43 | 2.64 | — | — | - | — | — | - |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=128] | 16 | 1 | 6.34 | 5.03 | — | — | - | — | — | - |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=128] | 32 | 1 | 9.29 | 9.42 | — | — | - | — | — | - |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=128] | 64 | 1 | 14.94 | 11.60 | — | — | - | — | — | - |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=128] | 128 | 1 | 19.67 | 12.41 | — | — | - | — | — | - |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=256] | 1 | 1 | 0.23 | 0.18 | — | — | - | — | — | - |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=256] | 8 | 1 | 1.74 | 1.30 | — | — | - | — | — | - |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=256] | 16 | 1 | 3.16 | 2.58 | — | — | - | — | — | - |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=256] | 32 | 1 | 4.71 | 4.92 | — | — | - | — | — | - |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=256] | 64 | 1 | 7.47 | 5.94 | — | — | - | — | — | - |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=256] | 128 | 1 | 9.55 | 6.36 | — | — | - | — | — | - |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=512] | 1 | 1 | 0.11 | 0.09 | — | — | - | — | — | - |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=512] | 8 | 1 | 0.86 | 0.66 | — | — | - | — | — | - |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=512] | 16 | 1 | 1.47 | 1.31 | — | — | - | — | — | - |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=512] | 32 | 1 | 2.18 | 2.41 | — | — | - | — | — | - |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=512] | 64 | 1 | 3.16 | 2.75 | — | — | - | — | — | - |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=512] | 128 | 1 | 3.84 | 2.90 | — | — | - | — | — | - |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=128] | 1 | 1 | 0.81 | 0.64 | — | — | - | — | — | - |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=128] | 8 | 1 | 6.29 | 4.84 | — | — | - | — | — | - |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=128] | 16 | 1 | 12.61 | 9.59 | — | — | - | — | — | - |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=128] | 32 | 1 | 25.02 | 19.66 | — | — | - | — | — | - |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=128] | 64 | 1 | 48.50 | 38.82 | — | — | - | — | — | - |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=128] | 128 | 1 | 80.38 | 74.50 | — | — | - | — | — | - |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=256] | 1 | 1 | 0.40 | 0.32 | — | — | - | — | — | - |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=256] | 8 | 1 | 3.15 | 2.39 | — | — | - | — | — | - |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=256] | 16 | 1 | 6.33 | 4.83 | — | — | - | — | — | - |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=256] | 32 | 1 | 12.31 | 9.78 | — | — | - | — | — | - |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=256] | 64 | 1 | 22.72 | 19.39 | — | — | - | — | — | - |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=256] | 128 | 1 | 34.35 | 36.46 | — | — | - | — | — | - |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=512] | 1 | 1 | 0.20 | 0.16 | — | — | - | — | — | - |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=512] | 8 | 1 | 1.58 | 1.22 | — | — | - | — | — | - |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=512] | 16 | 1 | 3.18 | 2.46 | — | — | - | — | — | - |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=512] | 32 | 1 | 5.72 | 4.87 | — | — | - | — | — | - |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=512] | 64 | 1 | 9.19 | 9.87 | — | — | - | — | — | - |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=512] | 128 | 1 | 12.70 | 15.34 | — | — | - | — | — | - |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=128] | 1 | 1 | 0.81 | 0.64 | — | — | - | — | — | - |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=128] | 8 | 1 | 6.28 | 4.98 | — | — | - | — | — | - |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=128] | 16 | 1 | 12.47 | 9.95 | — | — | - | — | — | - |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=128] | 32 | 1 | 24.68 | 19.63 | 19.41 | 19.41 ± - | - | 1.271 | 27.1 | 통과 |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=128] | 64 | 1 | 45.27 | 37.72 | — | — | - | — | — | - |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=128] | 128 | 1 | 66.54 | 62.78 | — | — | - | — | — | - |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=256] | 1 | 1 | 0.40 | 0.32 | — | — | - | — | — | - |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=256] | 8 | 1 | 3.15 | 2.49 | — | — | - | — | — | - |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=256] | 16 | 1 | 6.28 | 4.92 | — | — | - | — | — | - |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=256] | 32 | 1 | 12.27 | 9.70 | — | — | - | — | — | - |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=256] | 64 | 1 | 21.27 | 18.95 | — | — | - | — | — | - |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=256] | 128 | 1 | 28.97 | 29.61 | — | — | - | — | — | - |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=512] | 1 | 1 | 0.20 | 0.16 | — | — | - | — | — | - |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=512] | 8 | 1 | 1.58 | 1.21 | — | — | - | — | — | - |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=512] | 16 | 1 | 3.16 | 2.43 | — | — | - | — | — | - |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=512] | 32 | 1 | 5.70 | 4.83 | — | — | - | — | — | - |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=512] | 64 | 1 | 8.72 | 9.50 | — | — | - | — | — | - |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=512] | 128 | 1 | 11.37 | 12.41 | — | — | - | — | — | - |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=128] | 1 | 1 | 0.81 | 0.64 | — | — | - | — | — | - |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=128] | 8 | 1 | 6.19 | 4.81 | — | — | - | — | — | - |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=128] | 16 | 1 | 12.13 | 9.41 | — | — | - | — | — | - |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=128] | 32 | 1 | 23.38 | 18.22 | — | — | - | — | — | - |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=128] | 64 | 1 | 38.13 | 32.48 | — | — | - | — | — | - |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=128] | 128 | 1 | 47.11 | 36.32 | — | — | - | — | — | - |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=256] | 1 | 1 | 0.40 | 0.32 | — | — | - | — | — | - |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=256] | 8 | 1 | 3.13 | 2.43 | — | — | - | — | — | - |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=256] | 16 | 1 | 6.19 | 4.84 | — | — | - | — | — | - |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=256] | 32 | 1 | 11.82 | 9.53 | — | — | - | — | — | - |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=256] | 64 | 1 | 18.45 | 16.64 | — | — | - | — | — | - |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=256] | 128 | 1 | 23.69 | 18.47 | — | — | - | — | — | - |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=512] | 1 | 1 | 0.20 | 0.16 | — | — | - | — | — | - |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=512] | 8 | 1 | 1.57 | 1.23 | — | — | - | — | — | - |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=512] | 16 | 1 | 3.12 | 2.46 | — | — | - | — | — | - |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=512] | 32 | 1 | 5.44 | 4.92 | — | — | - | — | — | - |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=512] | 64 | 1 | 7.87 | 7.75 | — | — | - | — | — | - |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=512] | 128 | 1 | 10.00 | 8.43 | — | — | - | — | — | - |
| google/mobilenet_v2_1.0_224 [resolution=128] | 1 | 1 | — | 111.04 | — | — | - | — | — | - |
| google/mobilenet_v2_1.0_224 [resolution=128] | 8 | 1 | — | 916.94 | — | — | - | — | — | - |
| google/mobilenet_v2_1.0_224 [resolution=128] | 16 | 1 | — | 1778.09 | — | — | - | — | — | - |
| google/mobilenet_v2_1.0_224 [resolution=128] | 32 | 1 | — | 3641.53 | — | — | - | — | — | - |
| google/mobilenet_v2_1.0_224 [resolution=128] | 64 | 1 | — | 4431.56 | — | — | - | — | — | - |
| google/mobilenet_v2_1.0_224 [resolution=128] | 128 | 1 | — | 4514.17 | — | — | - | — | — | - |
| google/mobilenet_v2_1.0_224 [resolution=224] | 1 | 1 | — | 112.01 | — | — | - | — | — | - |
| google/mobilenet_v2_1.0_224 [resolution=224] | 8 | 1 | — | 877.62 | — | — | - | — | — | - |
| google/mobilenet_v2_1.0_224 [resolution=224] | 16 | 1 | — | 1482.43 | — | — | - | — | — | - |
| google/mobilenet_v2_1.0_224 [resolution=224] | 32 | 1 | — | 1482.58 | 1484.50 | 1484.50 ± - | - | — | — | 통과 |
| google/mobilenet_v2_1.0_224 [resolution=224] | 64 | 1 | — | 1520.43 | — | — | - | — | — | - |
| google/mobilenet_v2_1.0_224 [resolution=224] | 128 | 1 | — | 1536.05 | — | — | - | — | — | - |
| google/mobilenet_v2_1.0_224 [resolution=256] | 1 | 1 | — | 110.85 | — | — | - | — | — | - |
| google/mobilenet_v2_1.0_224 [resolution=256] | 8 | 1 | — | 905.44 | — | — | - | — | — | - |
| google/mobilenet_v2_1.0_224 [resolution=256] | 16 | 1 | — | 1185.23 | — | — | - | — | — | - |
| google/mobilenet_v2_1.0_224 [resolution=256] | 32 | 1 | — | 1200.02 | — | — | - | — | — | - |
| google/mobilenet_v2_1.0_224 [resolution=256] | 64 | 1 | — | 1211.89 | — | — | - | — | — | - |
| google/mobilenet_v2_1.0_224 [resolution=256] | 128 | 1 | — | 1219.70 | — | — | - | — | — | - |
| google/mobilenet_v2_1.0_224 [resolution=512] | 1 | 1 | — | 110.57 | — | — | - | — | — | - |
| google/mobilenet_v2_1.0_224 [resolution=512] | 8 | 1 | — | 307.71 | — | — | - | — | — | - |
| google/mobilenet_v2_1.0_224 [resolution=512] | 16 | 1 | — | 311.72 | — | — | - | — | — | - |
| google/mobilenet_v2_1.0_224 [resolution=512] | 32 | 1 | — | 314.75 | — | — | - | — | — | - |
| google/mobilenet_v2_1.0_224 [resolution=512] | 64 | 1 | — | 317.28 | — | — | - | — | — | - |
| google/mobilenet_v2_1.0_224 [resolution=512] | 128 | 1 | — | 309.53 | — | — | - | — | — | - |
| google/vit-large-patch16-224 | 1 | 1 | 68.68 | 89.35 | — | — | - | — | — | - |
| google/vit-large-patch16-224 | 8 | 1 | 150.49 | 158.37 | — | — | - | — | — | - |
| google/vit-large-patch16-224 | 16 | 1 | 153.54 | 164.99 | — | — | - | — | — | - |
| google/vit-large-patch16-224 | 32 | 1 | 157.58 | 176.49 | 176.15 | 176.15 ± - | - | 0.895 | 10.5 | 통과 |
| google/vit-large-patch16-224 | 64 | 1 | 157.30 | 175.47 | — | — | - | — | — | - |
| google/vit-large-patch16-224 | 128 | 1 | 156.30 | 171.31 | — | — | - | — | — | - |
| microsoft/resnet-18 [resolution=128] | 1 | 1 | 509.46 | 305.67 | — | — | - | — | — | - |
| microsoft/resnet-18 [resolution=128] | 8 | 1 | 3149.07 | 2453.00 | — | — | - | — | — | - |
| microsoft/resnet-18 [resolution=128] | 16 | 1 | 4746.84 | 4910.88 | — | — | - | — | — | - |
| microsoft/resnet-18 [resolution=128] | 32 | 1 | 6263.08 | 6513.07 | — | — | - | — | — | - |
| microsoft/resnet-18 [resolution=128] | 64 | 1 | 7271.89 | 7049.06 | — | — | - | — | — | - |
| microsoft/resnet-18 [resolution=128] | 128 | 1 | 7808.06 | 7262.73 | — | — | - | — | — | - |
| microsoft/resnet-18 [resolution=224] | 1 | 1 | 475.43 | 315.51 | — | — | - | — | — | - |
| microsoft/resnet-18 [resolution=224] | 8 | 1 | 1824.74 | 2000.10 | — | — | - | — | — | - |
| microsoft/resnet-18 [resolution=224] | 16 | 1 | 2193.75 | 2157.40 | — | — | - | — | — | - |
| microsoft/resnet-18 [resolution=224] | 32 | 1 | 2451.15 | 2312.21 | 2313.63 | 2313.63 ± - | - | 1.059 | 5.9 | 통과 |
| microsoft/resnet-18 [resolution=224] | 64 | 1 | 2635.22 | 2397.13 | — | — | - | — | — | - |
| microsoft/resnet-18 [resolution=224] | 128 | 1 | 2693.68 | 2467.76 | — | — | - | — | — | - |
| microsoft/resnet-18 [resolution=256] | 1 | 1 | 463.66 | 313.55 | — | — | - | — | — | - |
| microsoft/resnet-18 [resolution=256] | 8 | 1 | 1511.05 | 1648.89 | — | — | - | — | — | - |
| microsoft/resnet-18 [resolution=256] | 16 | 1 | 1773.92 | 1746.85 | — | — | - | — | — | - |
| microsoft/resnet-18 [resolution=256] | 32 | 1 | 1933.20 | 1833.78 | — | — | - | — | — | - |
| microsoft/resnet-18 [resolution=256] | 64 | 1 | 2033.88 | 1913.50 | — | — | - | — | — | - |
| microsoft/resnet-18 [resolution=256] | 128 | 1 | 2062.15 | 1945.69 | — | — | - | — | — | - |
| microsoft/resnet-18 [resolution=512] | 1 | 1 | 291.76 | 315.39 | — | — | - | — | — | - |
| microsoft/resnet-18 [resolution=512] | 8 | 1 | 462.99 | 458.03 | — | — | - | — | — | - |
| microsoft/resnet-18 [resolution=512] | 16 | 1 | 489.46 | 475.76 | — | — | - | — | — | - |
| microsoft/resnet-18 [resolution=512] | 32 | 1 | 505.91 | 484.84 | — | — | - | — | — | - |
| microsoft/resnet-18 [resolution=512] | 64 | 1 | 512.11 | 487.54 | — | — | - | — | — | - |
| microsoft/resnet-18 [resolution=512] | 128 | 1 | 503.44 | 486.59 | — | — | - | — | — | - |
| microsoft/resnet-50 [resolution=128] | 1 | 1 | 223.10 | 130.64 | — | — | - | — | — | - |
| microsoft/resnet-50 [resolution=128] | 8 | 1 | 1450.45 | 1026.64 | — | — | - | — | — | - |
| microsoft/resnet-50 [resolution=128] | 16 | 1 | 2043.69 | 2085.29 | — | — | - | — | — | - |
| microsoft/resnet-50 [resolution=128] | 32 | 1 | 2490.35 | 2259.69 | — | — | - | — | — | - |
| microsoft/resnet-50 [resolution=128] | 64 | 1 | 2785.11 | 2438.41 | — | — | - | — | — | - |
| microsoft/resnet-50 [resolution=128] | 128 | 1 | 2939.48 | 2372.78 | — | — | - | — | — | - |
| microsoft/resnet-50 [resolution=224] | 1 | 1 | 218.26 | 134.57 | — | — | - | — | — | - |
| microsoft/resnet-50 [resolution=224] | 8 | 1 | 761.25 | 733.43 | — | — | - | — | — | - |
| microsoft/resnet-50 [resolution=224] | 16 | 1 | 863.04 | 784.23 | — | — | - | — | — | - |
| microsoft/resnet-50 [resolution=224] | 32 | 1 | 935.04 | 811.92 | 816.72 | 816.72 ± - | - | 1.145 | 14.5 | 통과 |
| microsoft/resnet-50 [resolution=224] | 64 | 1 | 980.14 | 846.21 | — | — | - | — | — | - |
| microsoft/resnet-50 [resolution=224] | 128 | 1 | 994.38 | 852.06 | — | — | - | — | — | - |
| microsoft/resnet-50 [resolution=256] | 1 | 1 | 219.36 | 135.00 | — | — | - | — | — | - |
| microsoft/resnet-50 [resolution=256] | 8 | 1 | 618.38 | 632.06 | — | — | - | — | — | - |
| microsoft/resnet-50 [resolution=256] | 16 | 1 | 691.01 | 661.36 | — | — | - | — | — | - |
| microsoft/resnet-50 [resolution=256] | 32 | 1 | 732.08 | 703.62 | — | — | - | — | — | - |
| microsoft/resnet-50 [resolution=256] | 64 | 1 | 756.22 | 697.63 | — | — | - | — | — | - |
| microsoft/resnet-50 [resolution=256] | 128 | 1 | 761.21 | 701.32 | — | — | - | — | — | - |
| microsoft/resnet-50 [resolution=512] | 1 | 1 | 129.21 | 132.10 | — | — | - | — | — | - |
| microsoft/resnet-50 [resolution=512] | 8 | 1 | 179.32 | 175.65 | — | — | - | — | — | - |
| microsoft/resnet-50 [resolution=512] | 16 | 1 | 186.12 | 180.21 | — | — | - | — | — | - |
| microsoft/resnet-50 [resolution=512] | 32 | 1 | 188.86 | 181.99 | — | — | - | — | — | - |
| microsoft/resnet-50 [resolution=512] | 64 | 1 | 188.86 | 184.07 | — | — | - | — | — | - |
| microsoft/resnet-50 [resolution=512] | 128 | 1 | 186.64 | 179.15 | — | — | - | — | — | - |
| openai-community/gpt2 [max_new_tokens=128, seq_len=128] | 1 | 1 | 0.98 | 0.96 | — | — | - | — | — | - |
| openai-community/gpt2 [max_new_tokens=128, seq_len=128] | 8 | 1 | 7.55 | 7.35 | — | — | - | — | — | - |
| openai-community/gpt2 [max_new_tokens=128, seq_len=128] | 16 | 1 | 14.09 | 14.66 | — | — | - | — | — | - |
| openai-community/gpt2 [max_new_tokens=128, seq_len=128] | 32 | 1 | 24.02 | 27.42 | — | — | - | — | — | - |
| openai-community/gpt2 [max_new_tokens=128, seq_len=128] | 64 | 1 | 31.18 | 35.42 | — | — | - | — | — | - |
| openai-community/gpt2 [max_new_tokens=128, seq_len=128] | 128 | 1 | 34.49 | 39.58 | — | — | - | — | — | - |
| openai-community/gpt2 [max_new_tokens=128, seq_len=256] | 1 | 1 | 0.98 | 0.96 | — | — | - | — | — | - |
| openai-community/gpt2 [max_new_tokens=128, seq_len=256] | 8 | 1 | 7.50 | 7.34 | — | — | - | — | — | - |
| openai-community/gpt2 [max_new_tokens=128, seq_len=256] | 16 | 1 | 12.02 | 13.97 | — | — | - | — | — | - |
| openai-community/gpt2 [max_new_tokens=128, seq_len=256] | 32 | 1 | 16.79 | 21.51 | 21.50 | 21.50 ± - | - | 0.781 | 21.9 | 통과 |
| openai-community/gpt2 [max_new_tokens=128, seq_len=256] | 64 | 1 | 19.82 | 23.51 | — | — | - | — | — | - |
| openai-community/gpt2 [max_new_tokens=128, seq_len=256] | 128 | 1 | 21.26 | 25.04 | — | — | - | — | — | - |
| openai-community/gpt2 [max_new_tokens=128, seq_len=512] | 1 | 1 | 91.87 | 0.92 | — | — | - | — | — | - |
| openai-community/gpt2 [max_new_tokens=128, seq_len=512] | 8 | 1 | 121.85 | 6.79 | — | — | - | — | — | - |
| openai-community/gpt2 [max_new_tokens=128, seq_len=512] | 16 | 1 | 121.77 | 11.91 | — | — | - | — | — | - |
| openai-community/gpt2 [max_new_tokens=128, seq_len=512] | 32 | 1 | 122.13 | 13.37 | — | — | - | — | — | - |
| openai-community/gpt2 [max_new_tokens=128, seq_len=512] | 64 | 1 | 122.36 | 13.93 | — | — | - | — | — | - |
| openai-community/gpt2 [max_new_tokens=256, seq_len=128] | 1 | 1 | 0.49 | 0.48 | — | — | - | — | — | - |
| openai-community/gpt2 [max_new_tokens=256, seq_len=128] | 8 | 1 | 3.80 | 3.69 | — | — | - | — | — | - |
| openai-community/gpt2 [max_new_tokens=256, seq_len=128] | 16 | 1 | 6.62 | 7.38 | — | — | - | — | — | - |
| openai-community/gpt2 [max_new_tokens=256, seq_len=128] | 32 | 1 | 10.22 | 12.88 | — | — | - | — | — | - |
| openai-community/gpt2 [max_new_tokens=256, seq_len=128] | 64 | 1 | 12.64 | 15.15 | — | — | - | — | — | - |
| openai-community/gpt2 [max_new_tokens=256, seq_len=128] | 128 | 1 | 13.77 | 16.50 | — | — | - | — | — | - |
| openai-community/gpt2 [max_new_tokens=256, seq_len=256] | 1 | 1 | 0.49 | 0.47 | — | — | - | — | — | - |
| openai-community/gpt2 [max_new_tokens=256, seq_len=256] | 8 | 1 | 3.80 | 3.66 | — | — | - | — | — | - |
| openai-community/gpt2 [max_new_tokens=256, seq_len=256] | 16 | 1 | 5.77 | 7.21 | — | — | - | — | — | - |
| openai-community/gpt2 [max_new_tokens=256, seq_len=256] | 32 | 1 | 7.59 | 10.02 | — | — | - | — | — | - |
| openai-community/gpt2 [max_new_tokens=256, seq_len=256] | 64 | 1 | 8.78 | 10.81 | — | — | - | — | — | - |
| openai-community/gpt2 [max_new_tokens=256, seq_len=256] | 128 | 1 | 9.38 | 11.40 | — | — | - | — | — | - |
| openai-community/gpt2 [max_new_tokens=256, seq_len=512] | 1 | 1 | 91.87 | 0.48 | — | — | - | — | — | - |
| openai-community/gpt2 [max_new_tokens=256, seq_len=512] | 8 | 1 | 121.85 | 3.67 | — | — | - | — | — | - |
| openai-community/gpt2 [max_new_tokens=256, seq_len=512] | 16 | 1 | 121.77 | 5.90 | — | — | - | — | — | - |
| openai-community/gpt2 [max_new_tokens=256, seq_len=512] | 32 | 1 | 122.13 | 6.55 | — | — | - | — | — | - |
| openai-community/gpt2 [max_new_tokens=256, seq_len=512] | 64 | 1 | 122.36 | 6.82 | — | — | - | — | — | - |
| openai-community/gpt2 [max_new_tokens=512, seq_len=128] | 1 | 1 | 169.84 | 0.24 | — | — | - | — | — | - |
| openai-community/gpt2 [max_new_tokens=512, seq_len=128] | 8 | 1 | 461.42 | 1.90 | — | — | - | — | — | - |
| openai-community/gpt2 [max_new_tokens=512, seq_len=128] | 16 | 1 | 501.13 | 3.64 | — | — | - | — | — | - |
| openai-community/gpt2 [max_new_tokens=512, seq_len=128] | 32 | 1 | 522.89 | 5.09 | — | — | - | — | — | - |
| openai-community/gpt2 [max_new_tokens=512, seq_len=128] | 64 | 1 | 530.90 | 5.61 | — | — | - | — | — | - |
| openai-community/gpt2 [max_new_tokens=512, seq_len=128] | 128 | 1 | 543.72 | 5.92 | — | — | - | — | — | - |
| openai-community/gpt2 [max_new_tokens=512, seq_len=256] | 1 | 1 | 144.89 | 0.24 | — | — | - | — | — | - |
| openai-community/gpt2 [max_new_tokens=512, seq_len=256] | 8 | 1 | 244.89 | 1.84 | — | — | - | — | — | - |
| openai-community/gpt2 [max_new_tokens=512, seq_len=256] | 16 | 1 | 255.16 | 3.34 | — | — | - | — | — | - |
| openai-community/gpt2 [max_new_tokens=512, seq_len=256] | 32 | 1 | 259.20 | 4.12 | — | — | - | — | — | - |
| openai-community/gpt2 [max_new_tokens=512, seq_len=256] | 64 | 1 | 257.74 | 4.36 | — | — | - | — | — | - |
| openai-community/gpt2 [max_new_tokens=512, seq_len=256] | 128 | 1 | 258.31 | 4.52 | — | — | - | — | — | - |
| openai-community/gpt2 [max_new_tokens=512, seq_len=512] | 1 | 1 | 91.87 | 0.24 | — | — | - | — | — | - |
| openai-community/gpt2 [max_new_tokens=512, seq_len=512] | 8 | 1 | 121.85 | 1.86 | — | — | - | — | — | - |
| openai-community/gpt2 [max_new_tokens=512, seq_len=512] | 16 | 1 | 121.77 | 2.65 | — | — | - | — | — | - |
| openai-community/gpt2 [max_new_tokens=512, seq_len=512] | 32 | 1 | 122.13 | 2.90 | — | — | - | — | — | - |
| openai-community/gpt2 [max_new_tokens=512, seq_len=512] | 64 | 1 | 122.36 | 3.00 | — | — | - | — | — | - |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=128] | 1 | 1 | 0.67 | 0.51 | — | — | - | — | — | - |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=128] | 8 | 1 | 4.22 | 3.89 | — | — | - | — | — | - |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=128] | 16 | 1 | 6.06 | 7.65 | — | — | - | — | — | - |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=128] | 32 | 1 | 10.00 | 12.76 | — | — | - | — | — | - |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=128] | 64 | 1 | 12.71 | 14.57 | — | — | - | — | — | - |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=128] | 128 | 1 | 13.64 | 15.72 | — | — | - | — | — | - |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=256] | 1 | 1 | 0.67 | 0.53 | — | — | - | — | — | - |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=256] | 8 | 1 | 3.56 | 3.98 | — | — | - | — | — | - |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=256] | 16 | 1 | 5.08 | 7.25 | — | — | - | — | — | - |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=256] | 32 | 1 | 6.92 | 8.73 | 8.71 | 8.71 ± - | - | 0.794 | 20.6 | 통과 |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=256] | 64 | 1 | 7.92 | 9.41 | — | — | - | — | — | - |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=256] | 128 | 1 | 8.26 | 9.76 | — | — | - | — | — | - |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=512] | 1 | 1 | 33.54 | 0.51 | — | — | - | — | — | - |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=512] | 8 | 1 | 40.50 | 3.64 | — | — | - | — | — | - |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=512] | 16 | 1 | 39.99 | 4.78 | — | — | - | — | — | - |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=512] | 32 | 1 | 40.09 | 5.27 | — | — | - | — | — | - |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=512] | 64 | 1 | 40.25 | 5.44 | — | — | - | — | — | - |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=128] | 1 | 1 | 0.33 | 0.26 | — | — | - | — | — | - |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=128] | 8 | 1 | 1.95 | 1.98 | — | — | - | — | — | - |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=128] | 16 | 1 | 2.82 | 3.91 | — | — | - | — | — | - |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=128] | 32 | 1 | 4.23 | 5.51 | — | — | - | — | — | - |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=128] | 64 | 1 | 5.08 | 6.09 | — | — | - | — | — | - |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=128] | 128 | 1 | 5.38 | 6.46 | — | — | - | — | — | - |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=256] | 1 | 1 | 0.34 | 0.26 | — | — | - | — | — | - |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=256] | 8 | 1 | 1.68 | 1.94 | — | — | - | — | — | - |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=256] | 16 | 1 | 2.42 | 3.41 | — | — | - | — | — | - |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=256] | 32 | 1 | 3.12 | 4.01 | — | — | - | — | — | - |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=256] | 64 | 1 | 3.49 | 4.27 | — | — | - | — | — | - |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=256] | 128 | 1 | 3.62 | 4.40 | — | — | - | — | — | - |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=512] | 1 | 1 | 33.54 | 0.27 | — | — | - | — | — | - |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=512] | 8 | 1 | 40.50 | 1.89 | — | — | - | — | — | - |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=512] | 16 | 1 | 39.99 | 2.34 | — | — | - | — | — | - |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=512] | 32 | 1 | 40.09 | 2.56 | — | — | - | — | — | - |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=512] | 64 | 1 | 40.25 | 2.64 | — | — | - | — | — | - |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=128] | 1 | 1 | 72.51 | 0.13 | — | — | - | — | — | - |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=128] | 8 | 1 | 164.35 | 1.02 | — | — | - | — | — | - |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=128] | 16 | 1 | 171.80 | 1.68 | — | — | - | — | — | - |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=128] | 32 | 1 | 173.26 | 2.07 | — | — | - | — | — | - |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=128] | 64 | 1 | 174.59 | 2.21 | — | — | - | — | — | - |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=256] | 1 | 1 | 57.23 | 0.13 | — | — | - | — | — | - |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=256] | 8 | 1 | 83.88 | 0.98 | — | — | - | — | — | - |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=256] | 16 | 1 | 84.80 | 1.43 | — | — | - | — | — | - |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=256] | 32 | 1 | 84.81 | 1.62 | — | — | - | — | — | - |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=256] | 64 | 1 | 83.86 | 1.69 | — | — | - | — | — | - |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=512] | 1 | 1 | 33.54 | 0.13 | — | — | - | — | — | - |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=512] | 8 | 1 | 40.50 | 0.86 | — | — | - | — | — | - |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=512] | 16 | 1 | 39.99 | 1.04 | — | — | - | — | — | - |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=512] | 32 | 1 | 40.09 | 1.12 | — | — | - | — | — | - |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=512] | 64 | 1 | 40.25 | 1.15 | — | — | - | — | — | - |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=128] | 1 | 1 | 0.28 | 0.27 | — | — | - | — | — | - |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=128] | 8 | 1 | 1.85 | 2.04 | — | — | - | — | — | - |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=128] | 16 | 1 | 3.15 | 3.23 | — | — | - | — | — | - |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=128] | 32 | 1 | 4.18 | 4.04 | — | — | - | — | — | - |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=128] | 64 | 1 | 4.54 | 4.66 | — | — | - | — | — | - |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=256] | 1 | 1 | 0.28 | 0.26 | — | — | - | — | — | - |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=256] | 8 | 1 | 1.59 | 1.80 | — | — | - | — | — | - |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=256] | 16 | 1 | 2.23 | 2.35 | — | — | - | — | — | - |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=256] | 32 | 1 | 2.63 | 2.73 | 2.72 | 2.72 ± - | - | 0.964 | 3.6 | 통과 |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=512] | 1 | 1 | 9.10 | 0.27 | — | — | - | — | — | - |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=512] | 8 | 1 | 9.67 | 1.26 | — | — | - | — | — | - |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=512] | 16 | 1 | 9.62 | 1.50 | — | — | - | — | — | - |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=128] | 1 | 1 | 0.14 | 0.13 | — | — | - | — | — | - |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=128] | 8 | 1 | 0.87 | 1.00 | — | — | - | — | — | - |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=128] | 16 | 1 | 1.35 | 1.44 | — | — | - | — | — | - |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=128] | 32 | 1 | 1.68 | 1.74 | — | — | - | — | — | - |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=256] | 1 | 1 | 0.14 | 0.13 | — | — | - | — | — | - |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=256] | 8 | 1 | 0.76 | 0.86 | — | — | - | — | — | - |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=256] | 16 | 1 | 1.01 | 1.10 | — | — | - | — | — | - |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=256] | 32 | 1 | 1.16 | 1.26 | — | — | - | — | — | - |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=512] | 1 | 1 | 9.10 | 0.13 | — | — | - | — | — | - |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=512] | 8 | 1 | 9.67 | 0.63 | — | — | - | — | — | - |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=512] | 16 | 1 | 9.62 | 0.74 | — | — | - | — | — | - |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=128] | 1 | 1 | 23.41 | 0.07 | — | — | - | — | — | - |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=128] | 8 | 1 | 40.59 | 0.43 | — | — | - | — | — | - |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=128] | 16 | 1 | 41.11 | 0.57 | — | — | - | — | — | - |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=256] | 1 | 1 | 16.81 | 0.07 | — | — | - | — | — | - |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=256] | 8 | 1 | 20.16 | 0.37 | — | — | - | — | — | - |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=256] | 16 | 1 | 20.09 | 0.46 | — | — | - | — | — | - |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=512] | 1 | 1 | 9.10 | 0.07 | — | — | - | — | — | - |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=512] | 8 | 1 | 9.67 | 0.29 | — | — | - | — | — | - |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=512] | 16 | 1 | 9.62 | 0.33 | — | — | - | — | — | - |

요약 [Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=128]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +15.4% / MPE -15.4% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=256]]: 오차율(|P−C|/C) 평균 ± 표준편차 21.3% ± - (n=1 조건)
      예측 vs A → MAPE +15.8% / MPE -14.7% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 -21.3% 낮다
요약 [Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=512]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +14.7% / MPE -13.4% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=128]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +15.4% / MPE -14.0% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=256]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +15.8% / MPE -12.9% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=512]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +15.0% / MPE -10.7% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=128]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +15.9% / MPE -11.5% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=256]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +15.6% / MPE -9.6% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=512]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +17.0% / MPE -7.0% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=128]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +13.1% / MPE -8.9% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=256]]: 오차율(|P−C|/C) 평균 ± 표준편차 8.2% ± - (n=1 조건)
      예측 vs A → MAPE +13.2% / MPE -7.6% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 -8.2% 낮다
요약 [TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=512]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +13.3% / MPE -7.5% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=128]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +14.7% / MPE -5.8% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=256]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +15.4% / MPE -3.4% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=512]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +15.9% / MPE -0.8% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=128]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +16.8% / MPE +0.0% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=256]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +19.0% / MPE +2.1% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=512]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +20.4% / MPE +6.1% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [facebook/opt-125m [max_new_tokens=128, seq_len=128]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +14.3% / MPE -8.7% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [facebook/opt-125m [max_new_tokens=128, seq_len=256]]: 오차율(|P−C|/C) 평균 ± 표준편차 22.1% ± - (n=1 조건)
      예측 vs A → MAPE +17.9% / MPE -14.9% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 -22.1% 낮다
요약 [facebook/opt-125m [max_new_tokens=128, seq_len=512]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +19.5% / MPE -16.0% (n=5/5)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [facebook/opt-125m [max_new_tokens=256, seq_len=128]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +16.4% / MPE -12.4% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [facebook/opt-125m [max_new_tokens=256, seq_len=256]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +19.9% / MPE -16.3% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [facebook/opt-125m [max_new_tokens=256, seq_len=512]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +21.8% / MPE -17.8% (n=5/5)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [facebook/opt-125m [max_new_tokens=512, seq_len=128]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +20.3% / MPE -16.1% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [facebook/opt-125m [max_new_tokens=512, seq_len=256]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +22.3% / MPE -19.1% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [facebook/opt-125m [max_new_tokens=512, seq_len=512]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +23.1% / MPE -19.8% (n=5/5)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=128]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +8.8% / MPE -3.4% (n=4/4)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=256]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +12.8% / MPE -8.2% (n=4/4)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=512]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +18.9% / MPE -14.9% (n=3/3)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=128]]: 오차율(|P−C|/C) 평균 ± 표준편차 26.9% ± - (n=1 조건)
      예측 vs A → MAPE +12.0% / MPE +8.2% (n=4/4)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 +26.9% 높다
요약 [google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=256]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +9.9% / MPE -3.9% (n=3/3)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=512]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +13.1% / MPE -8.0% (n=3/3)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=128]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +17.8% / MPE +17.8% (n=3/3)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=256]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +12.4% / MPE +12.4% (n=3/3)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=512]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +5.6% / MPE -0.3% (n=2/2)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [google-t5/t5-base [encoder_seq_len=128, max_new_tokens=128]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +22.4% / MPE +18.3% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [google-t5/t5-base [encoder_seq_len=128, max_new_tokens=256]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +20.1% / MPE +13.0% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [google-t5/t5-base [encoder_seq_len=128, max_new_tokens=512]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +18.2% / MPE +6.1% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [google-t5/t5-base [encoder_seq_len=256, max_new_tokens=128]]: 오차율(|P−C|/C) 평균 ± 표준편차 9.7% ± - (n=1 조건)
      예측 vs A → MAPE +21.4% / MPE +20.3% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 +9.7% 높다
요약 [google-t5/t5-base [encoder_seq_len=256, max_new_tokens=256]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +17.9% / MPE +16.3% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [google-t5/t5-base [encoder_seq_len=256, max_new_tokens=512]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +16.5% / MPE +9.8% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [google-t5/t5-base [encoder_seq_len=512, max_new_tokens=128]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +28.9% / MPE +28.4% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [google-t5/t5-base [encoder_seq_len=512, max_new_tokens=256]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +27.6% / MPE +26.2% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [google-t5/t5-base [encoder_seq_len=512, max_new_tokens=512]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +21.3% / MPE +18.1% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [google-t5/t5-small [encoder_seq_len=128, max_new_tokens=128]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +24.5% / MPE +24.5% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [google-t5/t5-small [encoder_seq_len=128, max_new_tokens=256]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +23.1% / MPE +21.2% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [google-t5/t5-small [encoder_seq_len=128, max_new_tokens=512]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +21.6% / MPE +13.5% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [google-t5/t5-small [encoder_seq_len=256, max_new_tokens=128]]: 오차율(|P−C|/C) 평균 ± 표준편차 27.1% ± - (n=1 조건)
      예측 vs A → MAPE +21.5% / MPE +21.5% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 +27.1% 높다
요약 [google-t5/t5-small [encoder_seq_len=256, max_new_tokens=256]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +20.0% / MPE +19.3% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [google-t5/t5-small [encoder_seq_len=256, max_new_tokens=512]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +20.3% / MPE +14.8% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [google-t5/t5-small [encoder_seq_len=512, max_new_tokens=128]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +26.5% / MPE +26.5% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [google-t5/t5-small [encoder_seq_len=512, max_new_tokens=256]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +24.5% / MPE +24.5% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [google-t5/t5-small [encoder_seq_len=512, max_new_tokens=512]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +18.3% / MPE +18.3% (n=6/6)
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
요약 [google/vit-large-patch16-224]: 오차율(|P−C|/C) 평균 ± 표준편차 10.5% ± - (n=1 조건)
      예측 vs A → MAPE +10.8% / MPE -10.8% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 -10.5% 낮다
요약 [microsoft/resnet-18 [resolution=128]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +18.8% / MPE +16.4% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [microsoft/resnet-18 [resolution=224]]: 오차율(|P−C|/C) 평균 ± 표준편차 5.9% ± - (n=1 조건)
      예측 vs A → MAPE +14.4% / MPE +11.4% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 +5.9% 높다
요약 [microsoft/resnet-18 [resolution=256]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +12.6% / MPE +9.8% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [microsoft/resnet-18 [resolution=512]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +4.1% / MPE +1.6% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [microsoft/resnet-50 [resolution=128]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +27.1% / MPE +26.4% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [microsoft/resnet-50 [resolution=224]]: 오차율(|P−C|/C) 평균 ± 표준편차 14.5% ± - (n=1 조건)
      예측 vs A → MAPE +20.6% / MPE +20.6% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 +14.5% 높다
요약 [microsoft/resnet-50 [resolution=256]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +15.0% / MPE +14.3% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [microsoft/resnet-50 [resolution=512]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +3.0% / MPE +2.3% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [openai-community/gpt2 [max_new_tokens=128, seq_len=128]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +7.7% / MPE -6.0% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [openai-community/gpt2 [max_new_tokens=128, seq_len=256]]: 오차율(|P−C|/C) 평균 ± 표준편차 21.9% ± - (n=1 조건)
      예측 vs A → MAPE +11.7% / MPE -10.5% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 -21.9% 낮다
요약 [openai-community/gpt2 [max_new_tokens=128, seq_len=512]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE — / MPE — (n=0/5)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [openai-community/gpt2 [max_new_tokens=256, seq_len=128]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +11.6% / MPE -9.7% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [openai-community/gpt2 [max_new_tokens=256, seq_len=256]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +14.7% / MPE -12.2% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [openai-community/gpt2 [max_new_tokens=256, seq_len=512]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE — / MPE — (n=0/5)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [openai-community/gpt2 [max_new_tokens=512, seq_len=128]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE — / MPE — (n=0/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [openai-community/gpt2 [max_new_tokens=512, seq_len=256]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE — / MPE — (n=0/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [openai-community/gpt2 [max_new_tokens=512, seq_len=512]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE — / MPE — (n=0/5)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [openai-community/gpt2-medium [max_new_tokens=128, seq_len=128]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +17.9% / MPE -4.9% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [openai-community/gpt2-medium [max_new_tokens=128, seq_len=256]]: 오차율(|P−C|/C) 평균 ± 표준편차 20.6% ± - (n=1 조건)
      예측 vs A → MAPE +19.9% / MPE -10.9% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 -20.6% 낮다
요약 [openai-community/gpt2-medium [max_new_tokens=128, seq_len=512]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE — / MPE — (n=0/5)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [openai-community/gpt2-medium [max_new_tokens=256, seq_len=128]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +18.9% / MPE -9.6% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [openai-community/gpt2-medium [max_new_tokens=256, seq_len=256]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +21.9% / MPE -11.7% (n=6/6)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [openai-community/gpt2-medium [max_new_tokens=256, seq_len=512]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE — / MPE — (n=0/5)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [openai-community/gpt2-medium [max_new_tokens=512, seq_len=128]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE — / MPE — (n=0/5)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [openai-community/gpt2-medium [max_new_tokens=512, seq_len=256]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE — / MPE — (n=0/5)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [openai-community/gpt2-medium [max_new_tokens=512, seq_len=512]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE — / MPE — (n=0/5)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [openai-community/gpt2-xl [max_new_tokens=128, seq_len=128]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +4.6% / MPE -1.2% (n=5/5)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [openai-community/gpt2-xl [max_new_tokens=128, seq_len=256]]: 오차율(|P−C|/C) 평균 ± 표준편차 3.6% ± - (n=1 조건)
      예측 vs A → MAPE +7.0% / MPE -2.9% (n=4/4)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 -3.6% 낮다
요약 [openai-community/gpt2-xl [max_new_tokens=128, seq_len=512]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE — / MPE — (n=0/3)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [openai-community/gpt2-xl [max_new_tokens=256, seq_len=128]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +7.0% / MPE -4.6% (n=4/4)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [openai-community/gpt2-xl [max_new_tokens=256, seq_len=256]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE +8.5% / MPE -5.0% (n=4/4)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [openai-community/gpt2-xl [max_new_tokens=256, seq_len=512]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE — / MPE — (n=0/3)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [openai-community/gpt2-xl [max_new_tokens=512, seq_len=128]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE — / MPE — (n=0/3)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [openai-community/gpt2-xl [max_new_tokens=512, seq_len=256]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE — / MPE — (n=0/3)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [openai-community/gpt2-xl [max_new_tokens=512, seq_len=512]]: 오차율(|P−C|/C) 평균 ± 표준편차 — (n=0 조건)
      예측 vs A → MAPE — / MPE — (n=0/3)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 — 
요약 [전체]: 오차율(|P−C|/C) 평균 ± 표준편차 16.0% ± 8.3% (n=12 조건)
      예측 vs A → MAPE +16.9% / MPE +1.2% (n=415/506)
      예측 vs C → 예측이 실제 지속 처리량보다 평균 -2.0% 낮다

→ "예측 vs A" 가 유도식의 정확도.
→ "예측 vs C" 가 제품 사용자가 실제로 겪는 괴리.

## 2. 지연시간 (처리량 오차의 원인 진단)
| model | batch | pred_median | meas_median | err% | pred_p90 | meas_p90 | err% |
|---|---|---|---|---|---|---|---|
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=128] | 1 | 4705.60 | 4138.07 | +13.7% | 8900.66 | 4151.13 | +114.4% |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=128] | 8 | 5175.30 | 4390.45 | +17.9% | 8216.81 | 4393.45 | +87.0% |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=128] | 16 | 5817.55 | 4483.48 | +29.8% | 7903.35 | 4533.43 | +74.3% |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=128] | 32 | 7036.20 | 5257.63 | +33.8% | 9309.07 | 5257.83 | +77.1% |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=128] | 64 | 9192.51 | 7807.49 | +17.7% | 11068.19 | 7809.21 | +41.7% |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=128] | 128 | 13502.53 | 13224.75 | +2.1% | 16142.49 | 13225.40 | +22.1% |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=256] | 1 | 4696.87 | 4100.66 | +14.5% | 8686.56 | 4146.80 | +109.5% |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=256] | 8 | 5544.74 | 4448.68 | +24.6% | 8654.47 | 4452.54 | +94.4% |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=256] | 16 | 6671.91 | 4712.61 | +41.6% | 8744.34 | 4717.90 | +85.3% |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=256] | 32 | 8681.28 | 6825.58 | +27.2% | 10939.98 | 6831.98 | +60.1% |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=256] | 64 | 12227.10 | 11192.01 | +9.2% | 14101.62 | 11201.92 | +25.9% |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=256] | 128 | 19341.42 | 19988.37 | -3.2% | 21661.45 | 19991.61 | +8.4% |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=512] | 1 | 4714.37 | 4140.76 | +13.9% | 8401.47 | 4164.59 | +101.7% |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=512] | 8 | 6328.12 | 4672.07 | +35.4% | 9561.94 | 4680.41 | +104.3% |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=512] | 16 | 8372.16 | 6107.66 | +37.1% | 10402.41 | 6108.52 | +70.3% |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=512] | 32 | 12011.34 | 10137.84 | +18.5% | 14204.96 | 10143.71 | +40.0% |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=512] | 64 | 18378.90 | 17795.62 | +3.3% | 20053.35 | 17798.03 | +12.7% |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=512] | 128 | 31369.11 | 32631.23 | -3.9% | 32894.18 | 32642.29 | +0.8% |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=128] | 1 | 9384.09 | 8284.63 | +13.3% | 17594.88 | 8327.86 | +111.3% |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=128] | 8 | 10438.87 | 8637.23 | +20.9% | 16610.27 | 8648.60 | +92.1% |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=128] | 16 | 11900.76 | 8777.22 | +35.6% | 16067.11 | 8863.54 | +81.3% |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=128] | 32 | 14509.49 | 11205.93 | +29.5% | 19055.67 | 11206.55 | +70.0% |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=128] | 64 | 18939.01 | 16991.04 | +11.5% | 22671.55 | 16994.48 | +33.4% |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=128] | 128 | 27894.84 | 29056.71 | -4.0% | 32766.94 | 29058.61 | +12.8% |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=256] | 1 | 9355.76 | 8249.90 | +13.4% | 17157.30 | 8306.77 | +106.5% |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=256] | 8 | 11017.98 | 8712.72 | +26.5% | 17326.91 | 8772.60 | +97.5% |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=256] | 16 | 13289.61 | 9426.39 | +41.0% | 17426.16 | 9433.94 | +84.7% |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=256] | 32 | 17160.11 | 13838.70 | +24.0% | 21681.30 | 13848.52 | +56.6% |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=256] | 64 | 23695.57 | 22522.86 | +5.2% | 27393.21 | 22529.56 | +21.6% |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=256] | 128 | 37019.14 | 40257.22 | -8.0% | 41176.00 | 40258.93 | +2.3% |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=512] | 1 | 9378.97 | 8302.67 | +13.0% | 16786.83 | 8309.46 | +102.0% |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=512] | 8 | 12271.70 | 8953.65 | +37.1% | 18793.01 | 8972.04 | +109.5% |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=512] | 16 | 15889.21 | 11853.37 | +34.0% | 19919.55 | 11860.18 | +68.0% |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=512] | 32 | 22233.29 | 19281.93 | +15.3% | 26419.31 | 19297.57 | +36.9% |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=512] | 64 | 33140.24 | 33572.42 | -1.3% | 35945.15 | 33584.86 | +7.0% |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=512] | 128 | 55330.64 | 61833.52 | -10.5% | 57512.72 | 61861.43 | -7.0% |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=128] | 1 | 18697.13 | 16509.57 | +13.3% | 34431.66 | 16528.70 | +108.3% |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=128] | 8 | 21611.88 | 17144.62 | +26.1% | 34234.48 | 17157.76 | +99.5% |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=128] | 16 | 25615.15 | 18634.69 | +37.5% | 33883.07 | 18702.05 | +81.2% |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=128] | 32 | 32384.92 | 26328.33 | +23.0% | 41363.73 | 26346.96 | +57.0% |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=128] | 64 | 43548.49 | 41956.61 | +3.8% | 50688.41 | 41957.71 | +20.8% |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=128] | 128 | 66441.66 | 75240.64 | -11.7% | 74464.41 | 75241.77 | -1.0% |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=256] | 1 | 18674.40 | 16675.01 | +12.0% | 33908.58 | 16734.20 | +102.6% |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=256] | 8 | 22661.20 | 17480.93 | +29.6% | 35509.64 | 17519.24 | +102.7% |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=256] | 16 | 27903.23 | 20422.18 | +36.6% | 36077.31 | 20442.88 | +76.5% |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=256] | 32 | 36778.54 | 31127.41 | +18.2% | 45462.26 | 31140.05 | +46.0% |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=256] | 64 | 51597.79 | 51973.94 | -0.7% | 58010.14 | 51980.13 | +11.6% |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=256] | 128 | 81849.64 | 96008.20 | -14.7% | 87977.33 | 96008.66 | -8.4% |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=512] | 1 | 18739.86 | 16504.43 | +13.5% | 33615.86 | 16540.75 | +103.2% |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=512] | 8 | 24890.61 | 17725.15 | +40.4% | 38093.41 | 17761.11 | +114.5% |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=512] | 16 | 32184.78 | 25046.29 | +28.5% | 40103.15 | 25054.24 | +60.1% |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=512] | 32 | 45153.62 | 40999.64 | +10.1% | 52791.13 | 41013.47 | +28.7% |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=512] | 64 | 67524.21 | 73165.36 | -7.7% | 71228.60 | 73192.40 | -2.7% |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=512] | 128 | 112531.31 | 136891.90 | -17.8% | 114056.96 | 136925.53 | -16.7% |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=128] | 1 | 3564.26 | 3114.40 | +14.4% | 6260.20 | 3151.83 | +98.6% |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=128] | 8 | 3977.11 | 3335.34 | +19.2% | 5562.79 | 3336.18 | +66.7% |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=128] | 16 | 4291.69 | 3436.06 | +24.9% | 5884.50 | 3436.94 | +71.2% |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=128] | 32 | 5086.94 | 4392.46 | +15.8% | 6604.69 | 4394.41 | +50.3% |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=128] | 64 | 7152.39 | 6889.80 | +3.8% | 8645.74 | 6889.88 | +25.5% |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=128] | 128 | 10850.17 | 12240.95 | -11.4% | 13158.23 | 12244.08 | +7.5% |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=256] | 1 | 3515.40 | 3119.70 | +12.7% | 6091.20 | 3141.57 | +93.9% |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=256] | 8 | 4204.77 | 3447.57 | +22.0% | 5955.18 | 3449.73 | +72.6% |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=256] | 16 | 4986.85 | 3752.15 | +32.9% | 6607.22 | 3754.48 | +76.0% |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=256] | 32 | 6497.88 | 5953.84 | +9.1% | 8025.69 | 5954.45 | +34.8% |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=256] | 64 | 9933.06 | 10105.37 | -1.7% | 11440.49 | 10107.93 | +13.2% |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=256] | 128 | 16313.98 | 18751.13 | -13.0% | 18327.82 | 18758.85 | -2.3% |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=512] | 1 | 3554.08 | 3118.56 | +14.0% | 5874.70 | 3135.63 | +87.4% |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=512] | 8 | 4877.16 | 3581.27 | +36.2% | 6772.43 | 3588.69 | +88.7% |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=512] | 16 | 6565.31 | 5270.75 | +24.6% | 8115.87 | 5275.43 | +53.8% |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=512] | 32 | 9517.01 | 9149.72 | +4.0% | 10997.77 | 9151.76 | +20.2% |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=512] | 64 | 15930.30 | 16630.23 | -4.2% | 17245.35 | 16633.40 | +3.7% |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=512] | 128 | 28121.74 | 31811.42 | -11.6% | 29380.69 | 31823.68 | -7.7% |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=128] | 1 | 7121.83 | 6212.62 | +14.6% | 12354.64 | 6216.13 | +98.8% |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=128] | 8 | 7964.48 | 6550.14 | +21.6% | 11288.47 | 6565.02 | +71.9% |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=128] | 16 | 8783.57 | 6766.85 | +29.8% | 11995.44 | 6784.04 | +76.8% |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=128] | 32 | 10513.82 | 9668.53 | +8.7% | 13612.39 | 9669.91 | +40.8% |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=128] | 64 | 14940.02 | 15546.94 | -3.9% | 17997.05 | 15561.56 | +15.7% |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=128] | 128 | 22863.66 | 28080.73 | -18.6% | 27272.18 | 28085.70 | -2.9% |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=256] | 1 | 7012.35 | 6218.18 | +12.8% | 12006.63 | 6228.02 | +92.8% |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=256] | 8 | 8295.56 | 6612.76 | +25.4% | 11932.58 | 6632.12 | +79.9% |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=256] | 16 | 9896.87 | 7704.55 | +28.5% | 13154.67 | 7706.97 | +70.7% |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=256] | 32 | 12750.25 | 12443.35 | +2.5% | 15890.58 | 12454.89 | +27.6% |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=256] | 64 | 19343.27 | 21274.63 | -9.1% | 22431.93 | 21278.78 | +5.4% |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=256] | 128 | 31469.53 | 39655.87 | -20.6% | 35313.80 | 39664.34 | -11.0% |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=512] | 1 | 7048.06 | 6343.87 | +11.1% | 11727.58 | 6344.59 | +84.8% |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=512] | 8 | 9357.35 | 7027.83 | +33.1% | 13164.94 | 7040.41 | +87.0% |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=512] | 16 | 12299.42 | 10428.84 | +17.9% | 15405.87 | 10430.64 | +47.7% |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=512] | 32 | 17357.12 | 18047.03 | -3.8% | 20189.32 | 18061.09 | +11.8% |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=512] | 64 | 28505.92 | 32691.37 | -12.8% | 30834.50 | 32709.93 | -5.7% |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=512] | 128 | 49474.48 | 62650.02 | -21.0% | 51531.24 | 62691.27 | -17.8% |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=128] | 1 | 14229.78 | 12529.36 | +13.6% | 24103.59 | 12579.00 | +91.6% |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=128] | 8 | 16332.62 | 13194.68 | +23.8% | 23466.16 | 13208.30 | +77.7% |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=128] | 16 | 19041.23 | 15367.00 | +23.9% | 25484.21 | 15379.12 | +65.7% |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=128] | 32 | 23825.40 | 23867.99 | -0.2% | 30072.31 | 23876.50 | +25.9% |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=128] | 64 | 35357.04 | 40419.68 | -12.5% | 41396.27 | 40429.97 | +2.4% |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=128] | 128 | 56288.46 | 76585.70 | -26.5% | 63926.19 | 76590.15 | -16.5% |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=256] | 1 | 14002.90 | 12382.04 | +13.1% | 23692.92 | 12447.94 | +90.3% |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=256] | 8 | 17041.51 | 13227.42 | +28.8% | 24525.24 | 13259.69 | +85.0% |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=256] | 16 | 20966.90 | 17434.04 | +20.3% | 27385.84 | 17452.61 | +56.9% |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=256] | 32 | 27647.71 | 29103.07 | -5.0% | 33677.02 | 29121.58 | +15.6% |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=256] | 64 | 42925.55 | 51079.78 | -16.0% | 48428.71 | 51081.20 | -5.2% |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=256] | 128 | 71091.39 | 98796.29 | -28.0% | 77132.24 | 98798.78 | -21.9% |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=512] | 1 | 14035.15 | 12344.34 | +13.7% | 23491.85 | 12358.03 | +90.1% |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=512] | 8 | 18961.02 | 14864.51 | +27.6% | 26526.98 | 14873.44 | +78.4% |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=512] | 16 | 24962.14 | 22619.55 | +10.4% | 31032.32 | 22641.35 | +37.1% |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=512] | 32 | 35385.59 | 39612.19 | -10.7% | 40362.37 | 39619.69 | +1.9% |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=512] | 64 | 58364.07 | 73955.47 | -21.1% | 61557.24 | 73962.42 | -16.8% |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=512] | 128 | 101430.86 | 142957.68 | -29.0% | 103280.28 | 142967.39 | -27.8% |
| facebook/opt-125m [max_new_tokens=128, seq_len=128] | 1 | 1098.74 | 1219.80 | -9.9% | 1386.60 | 1235.51 | +12.2% |
| facebook/opt-125m [max_new_tokens=128, seq_len=128] | 8 | 1185.71 | 1253.77 | -5.4% | 1388.34 | 1260.56 | +10.1% |
| facebook/opt-125m [max_new_tokens=128, seq_len=128] | 16 | 1341.55 | 1305.70 | +2.7% | 1448.12 | 1308.47 | +10.7% |
| facebook/opt-125m [max_new_tokens=128, seq_len=128] | 32 | 1763.98 | 1526.17 | +15.6% | 1883.52 | 1528.12 | +23.3% |
| facebook/opt-125m [max_new_tokens=128, seq_len=128] | 64 | 2679.51 | 2025.66 | +32.3% | 2679.51 | 2026.94 | +32.2% |
| facebook/opt-125m [max_new_tokens=128, seq_len=128] | 128 | 4331.39 | 3109.98 | +39.3% | 4385.55 | 3110.21 | +41.0% |
| facebook/opt-125m [max_new_tokens=128, seq_len=256] | 1 | 1100.08 | 1200.89 | -8.4% | 1362.15 | 1201.76 | +13.3% |
| facebook/opt-125m [max_new_tokens=128, seq_len=256] | 8 | 1315.84 | 1254.29 | +4.9% | 1526.07 | 1265.04 | +20.6% |
| facebook/opt-125m [max_new_tokens=128, seq_len=256] | 16 | 1680.25 | 1439.05 | +16.8% | 1749.74 | 1441.46 | +21.4% |
| facebook/opt-125m [max_new_tokens=128, seq_len=256] | 32 | 2393.42 | 1887.19 | +26.8% | 2466.08 | 1899.36 | +29.8% |
| facebook/opt-125m [max_new_tokens=128, seq_len=256] | 64 | 3837.10 | 2746.51 | +39.7% | 3837.10 | 2755.07 | +39.3% |
| facebook/opt-125m [max_new_tokens=128, seq_len=256] | 128 | 6661.09 | 4669.06 | +42.7% | 6682.91 | 4673.67 | +43.0% |
| facebook/opt-125m [max_new_tokens=128, seq_len=512] | 1 | 1111.21 | 1211.01 | -8.2% | 1333.02 | 1221.66 | +9.1% |
| facebook/opt-125m [max_new_tokens=128, seq_len=512] | 8 | 1604.17 | 1452.74 | +10.4% | 1825.93 | 1458.01 | +25.2% |
| facebook/opt-125m [max_new_tokens=128, seq_len=512] | 16 | 2362.22 | 1859.19 | +27.1% | 2369.01 | 1866.20 | +26.9% |
| facebook/opt-125m [max_new_tokens=128, seq_len=512] | 32 | 3686.41 | 2650.17 | +39.1% | 3686.41 | 2663.74 | +38.4% |
| facebook/opt-125m [max_new_tokens=128, seq_len=512] | 64 | 6273.82 | 4397.02 | +42.7% | 6273.82 | 4409.85 | +42.3% |
| facebook/opt-125m [max_new_tokens=256, seq_len=128] | 1 | 2197.81 | 2421.17 | -9.2% | 2748.59 | 2424.14 | +13.4% |
| facebook/opt-125m [max_new_tokens=256, seq_len=128] | 8 | 2473.66 | 2516.46 | -1.7% | 2880.50 | 2525.88 | +14.0% |
| facebook/opt-125m [max_new_tokens=256, seq_len=128] | 16 | 2963.20 | 2721.21 | +8.9% | 3126.23 | 2730.31 | +14.5% |
| facebook/opt-125m [max_new_tokens=256, seq_len=128] | 32 | 4035.86 | 3253.82 | +24.0% | 4200.80 | 3268.40 | +28.5% |
| facebook/opt-125m [max_new_tokens=256, seq_len=128] | 64 | 6271.55 | 4534.17 | +38.3% | 6271.55 | 4538.37 | +38.2% |
| facebook/opt-125m [max_new_tokens=256, seq_len=128] | 128 | 10499.41 | 7245.89 | +44.9% | 10499.41 | 7251.66 | +44.8% |
| facebook/opt-125m [max_new_tokens=256, seq_len=256] | 1 | 2200.40 | 2435.56 | -9.7% | 2698.50 | 2443.10 | +10.5% |
| facebook/opt-125m [max_new_tokens=256, seq_len=256] | 8 | 2716.01 | 2559.03 | +6.1% | 3136.75 | 2570.97 | +22.0% |
| facebook/opt-125m [max_new_tokens=256, seq_len=256] | 16 | 3604.41 | 3012.57 | +19.6% | 3687.29 | 3014.59 | +22.3% |
| facebook/opt-125m [max_new_tokens=256, seq_len=256] | 32 | 5223.72 | 3915.38 | +33.4% | 5280.56 | 3926.62 | +34.5% |
| facebook/opt-125m [max_new_tokens=256, seq_len=256] | 64 | 8445.19 | 5885.46 | +43.5% | 8445.19 | 5891.01 | +43.4% |
| facebook/opt-125m [max_new_tokens=256, seq_len=256] | 128 | 14874.16 | 10247.51 | +45.1% | 14874.16 | 10253.59 | +45.1% |
| facebook/opt-125m [max_new_tokens=256, seq_len=512] | 1 | 2219.03 | 2444.57 | -9.2% | 2656.96 | 2453.06 | +8.3% |
| facebook/opt-125m [max_new_tokens=256, seq_len=512] | 8 | 3275.35 | 2879.24 | +13.8% | 3700.92 | 2883.35 | +28.4% |
| facebook/opt-125m [max_new_tokens=256, seq_len=512] | 16 | 4832.40 | 3649.51 | +32.4% | 4832.40 | 3689.69 | +31.0% |
| facebook/opt-125m [max_new_tokens=256, seq_len=512] | 32 | 7585.72 | 5287.84 | +43.5% | 7585.72 | 5289.72 | +43.4% |
| facebook/opt-125m [max_new_tokens=256, seq_len=512] | 64 | 12966.91 | 8796.34 | +47.4% | 12966.91 | 8824.76 | +46.9% |
| facebook/opt-125m [max_new_tokens=512, seq_len=128] | 1 | 4401.17 | 4947.70 | -11.0% | 5408.40 | 4949.77 | +9.3% |
| facebook/opt-125m [max_new_tokens=512, seq_len=128] | 8 | 5401.46 | 5152.07 | +4.8% | 6229.36 | 5205.28 | +19.7% |
| facebook/opt-125m [max_new_tokens=512, seq_len=128] | 16 | 7098.48 | 5864.18 | +21.0% | 7254.69 | 5897.31 | +23.0% |
| facebook/opt-125m [max_new_tokens=512, seq_len=128] | 32 | 10240.24 | 7675.76 | +33.4% | 10310.88 | 7678.02 | +34.3% |
| facebook/opt-125m [max_new_tokens=512, seq_len=128] | 64 | 16522.86 | 11424.04 | +44.6% | 16522.86 | 11443.06 | +44.4% |
| facebook/opt-125m [max_new_tokens=512, seq_len=128] | 128 | 28977.52 | 19943.32 | +45.3% | 28977.52 | 19962.57 | +45.2% |
| facebook/opt-125m [max_new_tokens=512, seq_len=256] | 1 | 4411.68 | 4827.09 | -8.6% | 5345.90 | 4854.94 | +10.1% |
| facebook/opt-125m [max_new_tokens=512, seq_len=256] | 8 | 5914.82 | 5368.11 | +10.2% | 6749.90 | 5385.74 | +25.3% |
| facebook/opt-125m [max_new_tokens=512, seq_len=256] | 16 | 8282.45 | 6463.57 | +28.1% | 8301.19 | 6505.87 | +27.6% |
| facebook/opt-125m [max_new_tokens=512, seq_len=256] | 32 | 12496.16 | 8789.75 | +42.2% | 12496.16 | 8815.34 | +41.8% |
| facebook/opt-125m [max_new_tokens=512, seq_len=256] | 64 | 20780.23 | 13981.82 | +48.6% | 20780.23 | 13982.11 | +48.6% |
| facebook/opt-125m [max_new_tokens=512, seq_len=256] | 128 | 37458.58 | 25988.73 | +44.1% | 37458.58 | 26018.10 | +44.0% |
| facebook/opt-125m [max_new_tokens=512, seq_len=512] | 1 | 4449.09 | 4808.74 | -7.5% | 5306.27 | 4841.20 | +9.6% |
| facebook/opt-125m [max_new_tokens=512, seq_len=512] | 8 | 7048.29 | 5968.76 | +18.1% | 7861.41 | 6011.75 | +30.8% |
| facebook/opt-125m [max_new_tokens=512, seq_len=512] | 16 | 10560.78 | 7720.71 | +36.8% | 10560.78 | 7737.08 | +36.5% |
| facebook/opt-125m [max_new_tokens=512, seq_len=512] | 32 | 16962.98 | 11499.65 | +47.5% | 16962.98 | 11539.24 | +47.0% |
| facebook/opt-125m [max_new_tokens=512, seq_len=512] | 64 | 29506.69 | 19839.06 | +48.7% | 29506.69 | 19846.92 | +48.7% |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=128] | 1 | 4943.34 | 5473.76 | -9.7% | 9239.75 | 5548.74 | +66.5% |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=128] | 8 | 6125.91 | 5803.27 | +5.6% | 8758.86 | 5818.75 | +50.5% |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=128] | 16 | 7276.18 | 6073.75 | +19.8% | 9228.47 | 6086.37 | +51.6% |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=128] | 32 | 9737.06 | 9475.80 | +2.8% | 12129.17 | 9478.56 | +28.0% |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=256] | 1 | 10069.54 | 11001.08 | -8.5% | 18844.77 | 11050.15 | +70.5% |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=256] | 8 | 13456.51 | 11752.65 | +14.5% | 18591.85 | 11762.83 | +58.1% |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=256] | 16 | 16776.13 | 13262.20 | +26.5% | 20493.22 | 13338.78 | +53.6% |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=256] | 32 | 23860.30 | 21870.94 | +9.1% | 28313.85 | 21875.29 | +29.4% |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=512] | 1 | 20823.68 | 22045.79 | -5.5% | 38032.48 | 22051.05 | +72.5% |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=512] | 8 | 32289.50 | 23675.99 | +36.4% | 41975.82 | 23733.12 | +76.9% |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=512] | 16 | 43458.09 | 33018.86 | +31.6% | 50034.90 | 33028.38 | +51.5% |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=128] | 1 | 4879.07 | 5481.76 | -11.0% | 8858.53 | 5550.37 | +59.6% |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=128] | 8 | 6637.96 | 6133.97 | +8.2% | 9428.24 | 6135.27 | +53.7% |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=128] | 16 | 8327.56 | 8440.37 | -1.3% | 10427.04 | 8442.59 | +23.5% |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=128] | 32 | 11597.67 | 14699.82 | -21.1% | 14614.69 | 14704.25 | -0.6% |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=256] | 1 | 9921.42 | 10825.45 | -8.4% | 18073.61 | 10827.81 | +66.9% |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=256] | 8 | 14310.08 | 11870.14 | +20.6% | 19750.98 | 11926.99 | +65.6% |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=256] | 16 | 18519.57 | 17846.76 | +3.8% | 22527.35 | 17848.00 | +26.2% |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=512] | 1 | 20507.84 | 22070.18 | -7.1% | 36484.24 | 22088.26 | +65.2% |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=512] | 8 | 33828.92 | 26376.52 | +28.3% | 44117.28 | 26391.62 | +67.2% |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=512] | 16 | 46588.46 | 42091.43 | +10.7% | 53742.97 | 42109.13 | +27.6% |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=128] | 1 | 5000.88 | 5514.38 | -9.3% | 8822.13 | 5542.87 | +59.2% |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=128] | 8 | 7872.19 | 8362.29 | -5.9% | 10583.96 | 8362.68 | +26.6% |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=128] | 16 | 10447.58 | 14302.58 | -27.0% | 12613.47 | 14319.12 | -11.9% |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=256] | 1 | 10181.47 | 10952.72 | -7.0% | 17949.03 | 11113.05 | +61.5% |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=256] | 8 | 16331.40 | 16457.99 | -0.8% | 21628.89 | 16481.00 | +31.2% |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=256] | 16 | 21864.57 | 28159.27 | -22.4% | 26015.00 | 28160.23 | -7.6% |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=512] | 1 | 21057.99 | 22167.14 | -5.0% | 36189.82 | 22213.05 | +62.9% |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=512] | 8 | 37430.97 | 35201.56 | +6.3% | 47446.07 | 35214.83 | +34.7% |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=128] | 1 | 2222.58 | 2899.33 | -23.3% | 2304.58 | 2906.01 | -20.7% |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=128] | 8 | 2282.80 | 3021.10 | -24.4% | 2322.71 | 3023.62 | -23.2% |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=128] | 16 | 2316.69 | 2961.23 | -21.8% | 2337.71 | 2998.85 | -22.0% |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=128] | 32 | 2422.21 | 3038.70 | -20.3% | 2525.32 | 3041.59 | -17.0% |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=128] | 64 | 2951.73 | 3126.19 | -5.6% | 2961.17 | 3126.95 | -5.3% |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=128] | 128 | 4078.31 | 3574.33 | +14.1% | 4148.18 | 3577.72 | +15.9% |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=256] | 1 | 4483.00 | 5710.68 | -21.5% | 4616.24 | 5726.10 | -19.4% |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=256] | 8 | 4554.89 | 5899.77 | -22.8% | 4653.84 | 5902.35 | -21.2% |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=256] | 16 | 4768.99 | 5985.55 | -20.3% | 4788.67 | 5991.40 | -20.1% |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=256] | 32 | 5109.13 | 5971.47 | -14.4% | 5372.70 | 5991.05 | -10.3% |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=256] | 64 | 6623.22 | 6105.73 | +8.5% | 6623.22 | 6114.64 | +8.3% |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=256] | 128 | 9472.62 | 8193.11 | +15.6% | 9639.79 | 8196.90 | +17.6% |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=512] | 1 | 9004.28 | 11635.14 | -22.6% | 9240.13 | 11652.08 | -20.7% |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=512] | 8 | 9134.50 | 11833.22 | -22.8% | 9478.96 | 12027.40 | -21.2% |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=512] | 16 | 10573.43 | 11884.70 | -11.0% | 10590.42 | 11924.86 | -11.2% |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=512] | 32 | 11946.63 | 12125.05 | -1.5% | 12496.81 | 12158.27 | +2.8% |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=512] | 64 | 16824.45 | 13601.11 | +23.7% | 16824.45 | 13604.60 | +23.7% |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=512] | 128 | 26420.57 | 21892.29 | +20.7% | 26518.61 | 21907.26 | +21.0% |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=128] | 1 | 2195.92 | 2874.55 | -23.6% | 2274.30 | 2896.12 | -21.5% |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=128] | 8 | 2272.14 | 2994.88 | -24.1% | 2310.71 | 3011.85 | -23.3% |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=128] | 16 | 2333.64 | 3081.51 | -24.3% | 2348.69 | 3087.67 | -23.9% |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=128] | 32 | 2857.65 | 3173.22 | -9.9% | 2926.82 | 3173.50 | -7.8% |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=128] | 64 | 3411.44 | 3298.62 | +3.4% | 3616.90 | 3315.06 | +9.1% |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=128] | 128 | 4671.59 | 5567.96 | -16.1% | 4895.19 | 5570.82 | -12.1% |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=256] | 1 | 4428.67 | 5747.60 | -22.9% | 4555.62 | 5751.61 | -20.8% |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=256] | 8 | 4537.34 | 6004.82 | -24.4% | 4632.07 | 6008.16 | -22.9% |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=256] | 16 | 4750.01 | 6083.95 | -21.9% | 4763.71 | 6108.97 | -22.0% |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=256] | 32 | 6144.99 | 6145.24 | -0.0% | 6245.79 | 6199.16 | +0.8% |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=256] | 64 | 7169.63 | 6811.55 | +5.3% | 7501.36 | 6835.67 | +9.7% |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=256] | 128 | 10579.43 | 11892.36 | -11.0% | 11072.48 | 11900.43 | -7.0% |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=512] | 1 | 8894.61 | 11515.73 | -22.8% | 9118.80 | 11575.86 | -21.2% |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=512] | 8 | 9236.31 | 12096.64 | -23.6% | 9566.38 | 12116.84 | -21.0% |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=512] | 16 | 10451.79 | 12229.75 | -14.5% | 10462.81 | 12233.91 | -14.5% |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=512] | 32 | 13612.39 | 12269.96 | +10.9% | 13959.40 | 12340.02 | +13.1% |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=512] | 64 | 17792.42 | 15977.40 | +11.4% | 17992.08 | 15982.72 | +12.6% |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=512] | 128 | 28554.23 | 28970.00 | -1.4% | 29322.44 | 28980.23 | +1.2% |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=128] | 1 | 2201.92 | 2834.08 | -22.3% | 2279.22 | 2852.00 | -20.1% |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=128] | 8 | 2333.70 | 3030.84 | -23.0% | 2366.23 | 3059.08 | -22.6% |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=128] | 16 | 2524.25 | 3183.90 | -20.7% | 2603.38 | 3185.81 | -18.3% |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=128] | 32 | 3445.86 | 3396.33 | +1.5% | 3543.54 | 3428.40 | +3.4% |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=128] | 64 | 4283.29 | 5517.33 | -22.4% | 4317.79 | 5518.38 | -21.8% |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=128] | 128 | 6508.50 | 10312.02 | -36.9% | 6880.05 | 10317.14 | -33.3% |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=256] | 1 | 4433.89 | 5711.53 | -22.4% | 4559.72 | 5757.65 | -20.8% |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=256] | 8 | 4598.88 | 6157.01 | -25.3% | 4686.46 | 6177.17 | -24.1% |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=256] | 16 | 5055.98 | 6190.21 | -18.3% | 5260.25 | 6262.16 | -16.0% |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=256] | 32 | 6788.04 | 6508.08 | +4.3% | 6910.93 | 6517.17 | +6.0% |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=256] | 64 | 8563.77 | 10770.77 | -20.5% | 8671.92 | 10773.66 | -19.5% |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=256] | 128 | 13399.09 | 20135.66 | -33.5% | 14139.84 | 20148.46 | -29.8% |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=512] | 1 | 8896.57 | 11380.09 | -21.8% | 9119.53 | 11519.95 | -20.8% |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=512] | 8 | 9297.66 | 12110.92 | -23.2% | 9611.72 | 12113.11 | -20.7% |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=512] | 16 | 10849.97 | 12237.27 | -11.3% | 11152.98 | 12260.04 | -9.0% |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=512] | 32 | 14698.18 | 13305.48 | +10.5% | 15015.62 | 13326.07 | +12.7% |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=512] | 64 | 20271.84 | 23312.06 | -13.0% | 20271.84 | 23332.53 | -13.1% |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=512] | 128 | 33338.94 | 44139.37 | -24.5% | 34554.04 | 44166.40 | -21.8% |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=128] | 1 | 1241.27 | 1551.65 | -20.0% | 1261.47 | 1557.46 | -19.0% |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=128] | 8 | 1271.09 | 1654.54 | -23.2% | 1283.95 | 1655.28 | -22.4% |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=128] | 16 | 1268.47 | 1668.41 | -24.0% | 1270.86 | 1681.51 | -24.4% |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=128] | 32 | 1279.10 | 1627.45 | -21.4% | 1280.50 | 1643.98 | -22.1% |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=128] | 64 | 1319.68 | 1648.73 | -20.0% | 1365.57 | 1660.70 | -17.8% |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=128] | 128 | 1592.42 | 1718.13 | -7.3% | 1631.65 | 1725.67 | -5.4% |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=256] | 1 | 2475.49 | 3148.53 | -21.4% | 2519.12 | 3148.93 | -20.0% |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=256] | 8 | 2537.20 | 3346.52 | -24.2% | 2570.93 | 3354.31 | -23.4% |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=256] | 16 | 2528.19 | 3309.95 | -23.6% | 2538.20 | 3315.22 | -23.4% |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=256] | 32 | 2600.25 | 3270.76 | -20.5% | 2600.25 | 3273.85 | -20.6% |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=256] | 64 | 2816.90 | 3300.97 | -14.7% | 2925.76 | 3337.95 | -12.3% |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=256] | 128 | 3726.45 | 3510.92 | +6.1% | 3805.69 | 3513.20 | +8.3% |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=512] | 1 | 4944.16 | 6361.11 | -22.3% | 5031.87 | 6361.71 | -20.9% |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=512] | 8 | 5069.55 | 6562.50 | -22.7% | 5163.98 | 6587.21 | -21.6% |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=512] | 16 | 5029.28 | 6514.53 | -22.8% | 5095.61 | 6551.80 | -22.2% |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=512] | 32 | 5590.19 | 6573.52 | -15.0% | 5590.19 | 6596.51 | -15.3% |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=512] | 64 | 6967.10 | 6484.30 | +7.4% | 7064.77 | 6563.77 | +7.6% |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=512] | 128 | 10076.76 | 8345.07 | +20.8% | 10098.83 | 8346.93 | +21.0% |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=128] | 1 | 1241.57 | 1565.38 | -20.7% | 1264.77 | 1567.51 | -19.3% |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=128] | 8 | 1273.28 | 1605.45 | -20.7% | 1278.62 | 1623.15 | -21.2% |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=128] | 16 | 1283.14 | 1608.80 | -20.2% | 1283.14 | 1612.51 | -20.4% |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=128] | 32 | 1296.66 | 1629.98 | -20.4% | 1296.66 | 1658.96 | -21.8% |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=128] | 64 | 1413.64 | 1696.71 | -16.7% | 1451.68 | 1704.10 | -14.8% |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=128] | 128 | 1923.80 | 2038.88 | -5.6% | 1998.59 | 2039.59 | -2.0% |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=256] | 1 | 2476.60 | 3090.36 | -19.9% | 2526.39 | 3105.01 | -18.6% |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=256] | 8 | 2539.26 | 3212.51 | -21.0% | 2549.61 | 3242.73 | -21.4% |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=256] | 16 | 2546.37 | 3252.63 | -21.7% | 2556.97 | 3257.37 | -21.5% |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=256] | 32 | 2607.23 | 3299.65 | -21.0% | 2607.23 | 3328.55 | -21.7% |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=256] | 64 | 3008.93 | 3378.10 | -10.9% | 3102.07 | 3387.85 | -8.4% |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=256] | 128 | 4417.90 | 4322.49 | +2.2% | 4494.37 | 4325.45 | +3.9% |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=512] | 1 | 4946.89 | 6272.71 | -21.1% | 5047.00 | 6274.13 | -19.6% |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=512] | 8 | 5071.35 | 6624.09 | -23.4% | 5087.85 | 6704.71 | -24.1% |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=512] | 16 | 5064.35 | 6584.52 | -23.1% | 5177.77 | 6585.08 | -21.4% |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=512] | 32 | 5618.26 | 6626.06 | -15.2% | 5618.26 | 6633.24 | -15.3% |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=512] | 64 | 7338.90 | 6738.72 | +8.9% | 7418.64 | 6766.14 | +9.6% |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=512] | 128 | 11259.70 | 10315.32 | +9.2% | 11314.23 | 10316.57 | +9.7% |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=128] | 1 | 1241.81 | 1566.28 | -20.7% | 1261.40 | 1575.59 | -19.9% |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=128] | 8 | 1291.62 | 1664.76 | -22.4% | 1294.58 | 1666.70 | -22.3% |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=128] | 16 | 1319.57 | 1699.98 | -22.4% | 1319.57 | 1700.18 | -22.4% |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=128] | 32 | 1368.71 | 1755.97 | -22.1% | 1371.54 | 1759.23 | -22.0% |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=128] | 64 | 1678.39 | 1970.16 | -14.8% | 1747.09 | 1971.51 | -11.4% |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=128] | 128 | 2717.30 | 3523.93 | -22.9% | 2783.32 | 3526.16 | -21.1% |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=256] | 1 | 2476.76 | 3158.31 | -21.6% | 2519.80 | 3169.34 | -20.5% |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=256] | 8 | 2557.79 | 3292.77 | -22.3% | 2565.11 | 3307.63 | -22.4% |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=256] | 16 | 2584.93 | 3304.96 | -21.8% | 2588.69 | 3323.25 | -22.1% |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=256] | 32 | 2707.27 | 3358.48 | -19.4% | 2724.25 | 3387.17 | -19.6% |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=256] | 64 | 3469.42 | 3846.60 | -9.8% | 3581.51 | 3848.65 | -6.9% |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=256] | 128 | 5404.23 | 6929.32 | -22.0% | 5611.52 | 6936.90 | -19.1% |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=512] | 1 | 4946.89 | 6171.79 | -19.8% | 5034.03 | 6218.75 | -19.1% |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=512] | 8 | 5087.64 | 6481.36 | -21.5% | 5100.81 | 6482.08 | -21.3% |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=512] | 16 | 5131.05 | 6514.14 | -21.2% | 5208.27 | 6528.99 | -20.2% |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=512] | 32 | 5881.52 | 6508.83 | -9.6% | 5881.52 | 6516.98 | -9.8% |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=512] | 64 | 8127.12 | 8258.10 | -1.6% | 8202.39 | 8261.68 | -0.7% |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=512] | 128 | 12794.36 | 15179.55 | -15.7% | 13119.11 | 15213.27 | -13.8% |
| google/mobilenet_v2_1.0_224 [resolution=128] | 1 | — | 9.01 | — | — | 9.06 | — |
| google/mobilenet_v2_1.0_224 [resolution=128] | 8 | — | 8.72 | — | — | 8.73 | — |
| google/mobilenet_v2_1.0_224 [resolution=128] | 16 | — | 9.00 | — | — | 9.00 | — |
| google/mobilenet_v2_1.0_224 [resolution=128] | 32 | — | 8.79 | — | — | 8.81 | — |
| google/mobilenet_v2_1.0_224 [resolution=128] | 64 | — | 14.44 | — | — | 14.46 | — |
| google/mobilenet_v2_1.0_224 [resolution=128] | 128 | — | 28.36 | — | — | 28.36 | — |
| google/mobilenet_v2_1.0_224 [resolution=224] | 1 | — | 8.93 | — | — | 8.94 | — |
| google/mobilenet_v2_1.0_224 [resolution=224] | 8 | — | 9.12 | — | — | 9.15 | — |
| google/mobilenet_v2_1.0_224 [resolution=224] | 16 | — | 10.79 | — | — | 10.80 | — |
| google/mobilenet_v2_1.0_224 [resolution=224] | 32 | — | 21.58 | — | — | 21.65 | — |
| google/mobilenet_v2_1.0_224 [resolution=224] | 64 | — | 42.09 | — | — | 42.10 | — |
| google/mobilenet_v2_1.0_224 [resolution=224] | 128 | — | 83.33 | — | — | 83.57 | — |
| google/mobilenet_v2_1.0_224 [resolution=256] | 1 | — | 9.02 | — | — | 9.03 | — |
| google/mobilenet_v2_1.0_224 [resolution=256] | 8 | — | 8.84 | — | — | 8.85 | — |
| google/mobilenet_v2_1.0_224 [resolution=256] | 16 | — | 13.50 | — | — | 13.53 | — |
| google/mobilenet_v2_1.0_224 [resolution=256] | 32 | — | 26.67 | — | — | 26.67 | — |
| google/mobilenet_v2_1.0_224 [resolution=256] | 64 | — | 52.81 | — | — | 52.84 | — |
| google/mobilenet_v2_1.0_224 [resolution=256] | 128 | — | 104.94 | — | — | 105.07 | — |
| google/mobilenet_v2_1.0_224 [resolution=512] | 1 | — | 9.04 | — | — | 9.08 | — |
| google/mobilenet_v2_1.0_224 [resolution=512] | 8 | — | 26.00 | — | — | 26.01 | — |
| google/mobilenet_v2_1.0_224 [resolution=512] | 16 | — | 51.33 | — | — | 51.40 | — |
| google/mobilenet_v2_1.0_224 [resolution=512] | 32 | — | 101.67 | — | — | 101.70 | — |
| google/mobilenet_v2_1.0_224 [resolution=512] | 64 | — | 201.71 | — | — | 201.75 | — |
| google/mobilenet_v2_1.0_224 [resolution=512] | 128 | — | 413.53 | — | — | 413.56 | — |
| google/vit-large-patch16-224 | 1 | 14.56 | 11.19 | +30.1% | 21.37 | 11.21 | +90.5% |
| google/vit-large-patch16-224 | 8 | 53.16 | 50.51 | +5.2% | 78.01 | 50.78 | +53.6% |
| google/vit-large-patch16-224 | 16 | 104.21 | 96.98 | +7.5% | 152.92 | 97.45 | +56.9% |
| google/vit-large-patch16-224 | 32 | 203.07 | 181.31 | +12.0% | 298.00 | 181.68 | +64.0% |
| google/vit-large-patch16-224 | 64 | 406.88 | 364.74 | +11.6% | 597.10 | 365.07 | +63.6% |
| google/vit-large-patch16-224 | 128 | 818.92 | 747.19 | +9.6% | 1201.78 | 747.90 | +60.7% |
| microsoft/resnet-18 [resolution=128] | 1 | 1.96 | 3.27 | -40.0% | 3.16 | 3.28 | -3.7% |
| microsoft/resnet-18 [resolution=128] | 8 | 2.54 | 3.26 | -22.1% | 4.14 | 3.49 | +18.9% |
| microsoft/resnet-18 [resolution=128] | 16 | 3.37 | 3.26 | +3.5% | 5.71 | 3.30 | +73.3% |
| microsoft/resnet-18 [resolution=128] | 32 | 5.11 | 4.91 | +4.0% | 8.81 | 4.92 | +79.2% |
| microsoft/resnet-18 [resolution=128] | 64 | 8.80 | 9.08 | -3.1% | 15.27 | 9.13 | +67.3% |
| microsoft/resnet-18 [resolution=128] | 128 | 16.39 | 17.62 | -7.0% | 28.34 | 17.69 | +60.2% |
| microsoft/resnet-18 [resolution=224] | 1 | 2.10 | 3.17 | -33.6% | 3.52 | 3.21 | +9.6% |
| microsoft/resnet-18 [resolution=224] | 8 | 4.38 | 4.00 | +9.6% | 7.16 | 4.05 | +76.8% |
| microsoft/resnet-18 [resolution=224] | 16 | 7.29 | 7.42 | -1.7% | 12.57 | 7.42 | +69.5% |
| microsoft/resnet-18 [resolution=224] | 32 | 13.06 | 13.84 | -5.7% | 22.26 | 13.87 | +60.5% |
| microsoft/resnet-18 [resolution=224] | 64 | 24.29 | 26.70 | -9.0% | 43.17 | 26.75 | +61.4% |
| microsoft/resnet-18 [resolution=224] | 128 | 47.52 | 51.87 | -8.4% | 83.40 | 52.60 | +58.6% |
| microsoft/resnet-18 [resolution=256] | 1 | 2.16 | 3.19 | -32.4% | 3.59 | 3.20 | +12.4% |
| microsoft/resnet-18 [resolution=256] | 8 | 5.29 | 4.85 | +9.1% | 9.01 | 4.86 | +85.5% |
| microsoft/resnet-18 [resolution=256] | 16 | 9.02 | 9.16 | -1.5% | 15.46 | 9.17 | +68.6% |
| microsoft/resnet-18 [resolution=256] | 32 | 16.55 | 17.45 | -5.1% | 28.61 | 17.49 | +63.6% |
| microsoft/resnet-18 [resolution=256] | 64 | 31.47 | 33.45 | -5.9% | 56.39 | 34.12 | +65.2% |
| microsoft/resnet-18 [resolution=256] | 128 | 62.07 | 65.79 | -5.6% | 109.09 | 66.99 | +62.8% |
| microsoft/resnet-18 [resolution=512] | 1 | 3.43 | 3.17 | +8.1% | 5.86 | 3.24 | +81.0% |
| microsoft/resnet-18 [resolution=512] | 8 | 17.28 | 17.47 | -1.1% | 29.72 | 17.53 | +69.5% |
| microsoft/resnet-18 [resolution=512] | 16 | 32.69 | 33.63 | -2.8% | 57.38 | 33.75 | +70.0% |
| microsoft/resnet-18 [resolution=512] | 32 | 63.25 | 66.00 | -4.2% | 111.26 | 67.20 | +65.6% |
| microsoft/resnet-18 [resolution=512] | 64 | 124.97 | 131.27 | -4.8% | 222.57 | 132.09 | +68.5% |
| microsoft/resnet-18 [resolution=512] | 128 | 254.25 | 263.06 | -3.3% | 429.39 | 263.24 | +63.1% |
| microsoft/resnet-50 [resolution=128] | 1 | 4.48 | 7.65 | -41.4% | 7.21 | 7.67 | -6.1% |
| microsoft/resnet-50 [resolution=128] | 8 | 5.52 | 7.79 | -29.2% | 9.70 | 7.90 | +22.7% |
| microsoft/resnet-50 [resolution=128] | 16 | 7.83 | 7.67 | +2.0% | 13.53 | 7.68 | +76.2% |
| microsoft/resnet-50 [resolution=128] | 32 | 12.85 | 14.16 | -9.3% | 21.83 | 14.18 | +53.9% |
| microsoft/resnet-50 [resolution=128] | 64 | 22.98 | 26.25 | -12.4% | 39.80 | 26.29 | +51.4% |
| microsoft/resnet-50 [resolution=128] | 128 | 43.55 | 53.95 | -19.3% | 74.03 | 53.99 | +37.1% |
| microsoft/resnet-50 [resolution=224] | 1 | 4.58 | 7.43 | -38.3% | 8.08 | 7.46 | +8.4% |
| microsoft/resnet-50 [resolution=224] | 8 | 10.51 | 10.91 | -3.7% | 17.49 | 10.91 | +60.4% |
| microsoft/resnet-50 [resolution=224] | 16 | 18.54 | 20.40 | -9.1% | 31.34 | 20.46 | +53.1% |
| microsoft/resnet-50 [resolution=224] | 32 | 34.22 | 39.41 | -13.2% | 57.65 | 39.61 | +45.5% |
| microsoft/resnet-50 [resolution=224] | 64 | 65.30 | 75.63 | -13.7% | 111.41 | 75.94 | +46.7% |
| microsoft/resnet-50 [resolution=224] | 128 | 128.72 | 150.22 | -14.3% | 217.35 | 150.91 | +44.0% |
| microsoft/resnet-50 [resolution=256] | 1 | 4.56 | 7.41 | -38.5% | 8.34 | 7.42 | +12.4% |
| microsoft/resnet-50 [resolution=256] | 8 | 12.94 | 12.66 | +2.2% | 22.14 | 12.66 | +74.9% |
| microsoft/resnet-50 [resolution=256] | 16 | 23.15 | 24.19 | -4.3% | 39.74 | 24.23 | +64.0% |
| microsoft/resnet-50 [resolution=256] | 32 | 43.71 | 45.48 | -3.9% | 74.85 | 45.79 | +63.5% |
| microsoft/resnet-50 [resolution=256] | 64 | 84.63 | 91.74 | -7.7% | 145.92 | 91.97 | +58.7% |
| microsoft/resnet-50 [resolution=256] | 128 | 168.15 | 182.51 | -7.9% | 284.83 | 182.69 | +55.9% |
| microsoft/resnet-50 [resolution=512] | 1 | 7.74 | 7.57 | +2.2% | 13.81 | 7.58 | +82.2% |
| microsoft/resnet-50 [resolution=512] | 8 | 44.61 | 45.55 | -2.0% | 76.72 | 45.55 | +68.4% |
| microsoft/resnet-50 [resolution=512] | 16 | 85.97 | 88.78 | -3.2% | 148.82 | 88.88 | +67.4% |
| microsoft/resnet-50 [resolution=512] | 32 | 169.44 | 175.83 | -3.6% | 290.20 | 175.91 | +65.0% |
| microsoft/resnet-50 [resolution=512] | 64 | 338.87 | 347.70 | -2.5% | 579.98 | 349.11 | +66.1% |
| microsoft/resnet-50 [resolution=512] | 128 | 685.81 | 714.47 | -4.0% | 1146.36 | 714.79 | +60.4% |
| openai-community/gpt2 [max_new_tokens=128, seq_len=128] | 1 | 1024.57 | 1045.75 | -2.0% | 1042.70 | 1053.14 | -1.0% |
| openai-community/gpt2 [max_new_tokens=128, seq_len=128] | 8 | 1059.06 | 1089.17 | -2.8% | 1079.08 | 1089.78 | -1.0% |
| openai-community/gpt2 [max_new_tokens=128, seq_len=128] | 16 | 1135.70 | 1091.29 | +4.1% | 1135.70 | 1103.27 | +2.9% |
| openai-community/gpt2 [max_new_tokens=128, seq_len=128] | 32 | 1332.22 | 1167.13 | +14.1% | 1332.22 | 1167.76 | +14.1% |
| openai-community/gpt2 [max_new_tokens=128, seq_len=128] | 64 | 2052.73 | 1806.75 | +13.6% | 2052.73 | 1808.41 | +13.5% |
| openai-community/gpt2 [max_new_tokens=128, seq_len=128] | 128 | 3711.47 | 3233.90 | +14.8% | 3729.28 | 3234.08 | +15.3% |
| openai-community/gpt2 [max_new_tokens=128, seq_len=256] | 1 | 1024.67 | 1041.35 | -1.6% | 1042.41 | 1048.53 | -0.6% |
| openai-community/gpt2 [max_new_tokens=128, seq_len=256] | 8 | 1067.21 | 1089.44 | -2.0% | 1115.39 | 1090.32 | +2.3% |
| openai-community/gpt2 [max_new_tokens=128, seq_len=256] | 16 | 1331.41 | 1144.99 | +16.3% | 1331.41 | 1153.94 | +15.4% |
| openai-community/gpt2 [max_new_tokens=128, seq_len=256] | 32 | 1906.35 | 1487.55 | +28.2% | 1906.35 | 1488.14 | +28.1% |
| openai-community/gpt2 [max_new_tokens=128, seq_len=256] | 64 | 3229.38 | 2722.30 | +18.6% | 3229.38 | 2723.35 | +18.6% |
| openai-community/gpt2 [max_new_tokens=128, seq_len=256] | 128 | 6019.35 | 5111.51 | +17.8% | 6019.35 | 5120.59 | +17.6% |
| openai-community/gpt2 [max_new_tokens=128, seq_len=512] | 1 | 10.89 | 1082.01 | — | 16.05 | 1084.60 | — |
| openai-community/gpt2 [max_new_tokens=128, seq_len=512] | 8 | 65.65 | 1177.62 | — | 96.35 | 1197.47 | — |
| openai-community/gpt2 [max_new_tokens=128, seq_len=512] | 16 | 131.40 | 1343.27 | — | 192.83 | 1345.42 | — |
| openai-community/gpt2 [max_new_tokens=128, seq_len=512] | 32 | 262.01 | 2392.53 | — | 384.50 | 2396.69 | — |
| openai-community/gpt2 [max_new_tokens=128, seq_len=512] | 64 | 523.04 | 4593.79 | — | 767.57 | 4599.57 | — |
| openai-community/gpt2 [max_new_tokens=256, seq_len=128] | 1 | 2047.92 | 2097.40 | -2.4% | 2083.25 | 2098.58 | -0.7% |
| openai-community/gpt2 [max_new_tokens=256, seq_len=128] | 8 | 2102.82 | 2168.96 | -3.0% | 2163.33 | 2178.18 | -0.7% |
| openai-community/gpt2 [max_new_tokens=256, seq_len=128] | 16 | 2415.61 | 2168.24 | +11.4% | 2415.61 | 2187.49 | +10.4% |
| openai-community/gpt2 [max_new_tokens=256, seq_len=128] | 32 | 3131.15 | 2484.12 | +26.0% | 3131.15 | 2485.19 | +26.0% |
| openai-community/gpt2 [max_new_tokens=256, seq_len=128] | 64 | 5064.22 | 4223.77 | +19.9% | 5064.22 | 4225.60 | +19.8% |
| openai-community/gpt2 [max_new_tokens=256, seq_len=128] | 128 | 9293.48 | 7755.59 | +19.8% | 9293.48 | 7759.60 | +19.8% |
| openai-community/gpt2 [max_new_tokens=256, seq_len=256] | 1 | 2048.01 | 2120.42 | -3.4% | 2081.96 | 2128.43 | -2.2% |
| openai-community/gpt2 [max_new_tokens=256, seq_len=256] | 8 | 2105.31 | 2186.04 | -3.7% | 2220.59 | 2200.36 | +0.9% |
| openai-community/gpt2 [max_new_tokens=256, seq_len=256] | 16 | 2773.36 | 2218.48 | +25.0% | 2773.36 | 2233.77 | +24.2% |
| openai-community/gpt2 [max_new_tokens=256, seq_len=256] | 32 | 4213.74 | 3195.17 | +31.9% | 4213.74 | 3197.07 | +31.8% |
| openai-community/gpt2 [max_new_tokens=256, seq_len=256] | 64 | 7286.04 | 5920.55 | +23.1% | 7286.04 | 5924.66 | +23.0% |
| openai-community/gpt2 [max_new_tokens=256, seq_len=256] | 128 | 13646.38 | 11232.78 | +21.5% | 13646.38 | 11238.54 | +21.4% |
| openai-community/gpt2 [max_new_tokens=256, seq_len=512] | 1 | 10.89 | 2086.34 | — | 16.05 | 2094.73 | — |
| openai-community/gpt2 [max_new_tokens=256, seq_len=512] | 8 | 65.65 | 2182.55 | — | 96.35 | 2187.62 | — |
| openai-community/gpt2 [max_new_tokens=256, seq_len=512] | 16 | 131.40 | 2711.24 | — | 192.83 | 2713.14 | — |
| openai-community/gpt2 [max_new_tokens=256, seq_len=512] | 32 | 262.01 | 4885.75 | — | 384.50 | 4888.38 | — |
| openai-community/gpt2 [max_new_tokens=256, seq_len=512] | 64 | 523.04 | 9382.21 | — | 767.57 | 9394.10 | — |
| openai-community/gpt2 [max_new_tokens=512, seq_len=128] | 1 | 5.89 | 4232.22 | — | 9.17 | 4233.42 | — |
| openai-community/gpt2 [max_new_tokens=512, seq_len=128] | 8 | 17.34 | 4221.47 | — | 25.44 | 4239.58 | — |
| openai-community/gpt2 [max_new_tokens=512, seq_len=128] | 16 | 31.93 | 4398.28 | — | 46.85 | 4401.27 | — |
| openai-community/gpt2 [max_new_tokens=512, seq_len=128] | 32 | 61.20 | 6290.68 | — | 89.81 | 6296.57 | — |
| openai-community/gpt2 [max_new_tokens=512, seq_len=128] | 64 | 120.55 | 11413.53 | — | 176.91 | 11429.55 | — |
| openai-community/gpt2 [max_new_tokens=512, seq_len=128] | 128 | 235.42 | 21622.66 | — | 345.48 | 21635.31 | — |
| openai-community/gpt2 [max_new_tokens=512, seq_len=256] | 1 | 6.90 | 4201.14 | — | 10.64 | 4213.15 | — |
| openai-community/gpt2 [max_new_tokens=512, seq_len=256] | 8 | 32.67 | 4339.99 | — | 47.94 | 4397.95 | — |
| openai-community/gpt2 [max_new_tokens=512, seq_len=256] | 16 | 62.70 | 4786.07 | — | 92.02 | 4797.34 | — |
| openai-community/gpt2 [max_new_tokens=512, seq_len=256] | 32 | 123.46 | 7775.76 | — | 181.18 | 7777.51 | — |
| openai-community/gpt2 [max_new_tokens=512, seq_len=256] | 64 | 248.31 | 14695.32 | — | 364.40 | 14698.48 | — |
| openai-community/gpt2 [max_new_tokens=512, seq_len=256] | 128 | 495.53 | 28347.92 | — | 727.20 | 28351.69 | — |
| openai-community/gpt2 [max_new_tokens=512, seq_len=512] | 1 | 10.89 | 4186.47 | — | 16.05 | 4225.32 | — |
| openai-community/gpt2 [max_new_tokens=512, seq_len=512] | 8 | 65.65 | 4309.11 | — | 96.35 | 4365.27 | — |
| openai-community/gpt2 [max_new_tokens=512, seq_len=512] | 16 | 131.40 | 6047.07 | — | 192.83 | 6047.95 | — |
| openai-community/gpt2 [max_new_tokens=512, seq_len=512] | 32 | 262.01 | 11042.01 | — | 384.50 | 11048.84 | — |
| openai-community/gpt2 [max_new_tokens=512, seq_len=512] | 64 | 523.04 | 21368.88 | — | 767.57 | 21373.36 | — |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=128] | 1 | 1497.15 | 1951.60 | -23.3% | 1643.07 | 1955.29 | -16.0% |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=128] | 8 | 1897.32 | 2059.04 | -7.9% | 2003.31 | 2059.18 | -2.7% |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=128] | 16 | 2638.25 | 2091.02 | +26.2% | 2638.25 | 2093.46 | +26.0% |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=128] | 32 | 3201.44 | 2507.21 | +27.7% | 3201.44 | 2508.94 | +27.6% |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=128] | 64 | 5037.02 | 4392.26 | +14.7% | 5037.02 | 4394.36 | +14.6% |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=128] | 128 | 9385.25 | 8141.72 | +15.3% | 9385.25 | 8150.34 | +15.2% |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=256] | 1 | 1495.32 | 1898.16 | -21.2% | 1606.15 | 1927.27 | -16.7% |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=256] | 8 | 2249.16 | 2007.83 | +12.0% | 2315.48 | 2015.61 | +14.9% |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=256] | 16 | 3147.50 | 2208.39 | +42.5% | 3147.50 | 2209.30 | +42.5% |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=256] | 32 | 4623.59 | 3665.89 | +26.1% | 4623.59 | 3670.11 | +26.0% |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=256] | 64 | 8081.66 | 6800.84 | +18.8% | 8081.66 | 6805.77 | +18.7% |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=256] | 128 | 15496.26 | 13111.59 | +18.2% | 15496.26 | 13117.11 | +18.1% |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=512] | 1 | 29.82 | 1947.98 | — | 43.76 | 1948.85 | — |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=512] | 8 | 197.53 | 2194.81 | — | 289.88 | 2209.73 | — |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=512] | 16 | 400.10 | 3346.94 | — | 587.15 | 3347.15 | — |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=512] | 32 | 798.24 | 6073.26 | — | 1171.43 | 6078.44 | — |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=512] | 64 | 1590.17 | 11757.01 | — | 2333.60 | 11761.27 | — |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=128] | 1 | 2990.31 | 3827.05 | -21.9% | 3245.12 | 3829.85 | -15.3% |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=128] | 8 | 4101.21 | 4049.26 | +1.3% | 4265.89 | 4078.40 | +4.6% |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=128] | 16 | 5666.98 | 4094.12 | +38.4% | 5666.98 | 4104.54 | +38.1% |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=128] | 32 | 7571.27 | 5806.34 | +30.4% | 7571.27 | 5806.71 | +30.4% |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=128] | 64 | 12586.39 | 10502.10 | +19.8% | 12586.39 | 10503.07 | +19.8% |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=128] | 128 | 23813.11 | 19808.61 | +20.2% | 23813.11 | 19825.95 | +20.1% |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=256] | 1 | 2983.98 | 3903.96 | -23.6% | 3166.33 | 3938.82 | -19.6% |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=256] | 8 | 4757.86 | 4117.34 | +15.6% | 4840.53 | 4134.95 | +17.1% |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=256] | 16 | 6606.56 | 4690.25 | +40.9% | 6606.56 | 4695.87 | +40.7% |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=256] | 32 | 10258.33 | 7986.30 | +28.4% | 10258.33 | 7990.01 | +28.4% |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=256] | 64 | 18349.88 | 14987.68 | +22.4% | 18349.88 | 14989.25 | +22.4% |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=256] | 128 | 35383.36 | 29086.82 | +21.6% | 35383.36 | 29102.78 | +21.6% |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=512] | 1 | 29.82 | 3745.27 | — | 43.76 | 3801.24 | — |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=512] | 8 | 197.53 | 4230.00 | — | 289.88 | 4269.10 | — |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=512] | 16 | 400.10 | 6829.47 | — | 587.15 | 6836.45 | — |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=512] | 32 | 798.24 | 12496.03 | — | 1171.43 | 12499.51 | — |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=512] | 64 | 1590.17 | 24235.95 | — | 2333.60 | 24237.99 | — |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=128] | 1 | 13.79 | 7608.03 | — | 20.93 | 7666.28 | — |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=128] | 8 | 48.68 | 7866.43 | — | 71.43 | 7901.75 | — |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=128] | 16 | 93.13 | 9505.50 | — | 136.67 | 9509.07 | — |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=128] | 32 | 184.69 | 15485.84 | — | 271.04 | 15500.04 | — |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=128] | 64 | 366.56 | 29013.33 | — | 537.94 | 29030.82 | — |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=256] | 1 | 17.47 | 7718.84 | — | 26.09 | 7728.79 | — |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=256] | 8 | 95.38 | 8179.88 | — | 139.97 | 8184.83 | — |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=256] | 16 | 188.68 | 11165.67 | — | 276.89 | 11169.47 | — |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=256] | 32 | 377.31 | 19765.48 | — | 553.71 | 19776.53 | — |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=256] | 64 | 763.17 | 37805.43 | — | 1119.96 | 37823.39 | — |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=512] | 1 | 29.82 | 7829.45 | — | 43.76 | 7848.14 | — |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=512] | 8 | 197.53 | 9300.26 | — | 289.88 | 9301.49 | — |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=512] | 16 | 400.10 | 15399.27 | — | 587.15 | 15406.51 | — |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=512] | 32 | 798.24 | 28533.66 | — | 1171.43 | 28540.79 | — |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=512] | 64 | 1590.17 | 55645.93 | — | 2333.60 | 55659.18 | — |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=128] | 1 | 3559.46 | 3737.99 | -4.8% | 3623.29 | 3741.12 | -3.1% |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=128] | 8 | 4321.70 | 3915.17 | +10.4% | 4321.70 | 3925.93 | +10.1% |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=128] | 16 | 5074.55 | 4951.86 | +2.5% | 5074.55 | 4953.33 | +2.4% |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=128] | 32 | 7654.52 | 7929.86 | -3.5% | 7669.10 | 7931.66 | -3.3% |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=128] | 64 | 14108.47 | 13735.11 | +2.7% | 14458.53 | 13739.93 | +5.2% |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=256] | 1 | 3523.23 | 3812.75 | -7.6% | 3567.68 | 3820.40 | -6.6% |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=256] | 8 | 5018.02 | 4456.59 | +12.6% | 5018.02 | 4460.11 | +12.5% |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=256] | 16 | 7161.85 | 6819.70 | +5.0% | 7161.85 | 6822.53 | +5.0% |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=256] | 32 | 12189.97 | 11734.08 | +3.9% | 12189.97 | 11734.20 | +3.9% |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=512] | 1 | 109.95 | 3749.28 | — | 161.99 | 3751.98 | — |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=512] | 8 | 827.27 | 6329.42 | — | 1214.03 | 6338.41 | — |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=512] | 16 | 1662.65 | 10642.60 | — | 2439.97 | 10642.85 | — |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=128] | 1 | 7129.09 | 7465.77 | -4.5% | 7236.54 | 7472.47 | -3.2% |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=128] | 8 | 9189.15 | 7985.67 | +15.1% | 9189.15 | 7996.00 | +14.9% |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=128] | 16 | 11884.47 | 11114.41 | +6.9% | 11884.47 | 11126.10 | +6.8% |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=128] | 32 | 19055.80 | 18382.89 | +3.7% | 19055.80 | 18383.53 | +3.7% |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=256] | 1 | 7052.48 | 7542.77 | -6.5% | 7120.42 | 7584.46 | -6.1% |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=256] | 8 | 10478.38 | 9332.02 | +12.3% | 10478.38 | 9336.70 | +12.2% |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=256] | 16 | 15838.69 | 14553.39 | +8.8% | 15838.69 | 14557.86 | +8.8% |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=256] | 32 | 27641.50 | 25441.61 | +8.6% | 27641.50 | 25444.32 | +8.6% |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=512] | 1 | 109.95 | 7509.80 | — | 161.99 | 7535.52 | — |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=512] | 8 | 827.27 | 12752.92 | — | 1214.03 | 12756.67 | — |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=512] | 16 | 1662.65 | 21602.37 | — | 2439.97 | 21602.90 | — |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=128] | 1 | 42.71 | 14888.95 | — | 65.90 | 14919.71 | — |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=128] | 8 | 197.07 | 18580.79 | — | 289.20 | 18583.43 | — |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=128] | 16 | 389.16 | 28166.27 | — | 571.10 | 28174.45 | — |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=256] | 1 | 59.48 | 14931.41 | — | 87.43 | 15004.32 | — |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=256] | 8 | 396.79 | 21412.37 | — | 582.29 | 21422.00 | — |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=256] | 16 | 796.46 | 34779.73 | — | 1168.82 | 34794.30 | — |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=512] | 1 | 109.95 | 15070.84 | — | 161.99 | 15135.63 | — |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=512] | 8 | 827.27 | 27992.54 | — | 1214.03 | 27993.90 | — |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=512] | 16 | 1662.65 | 48328.52 | — | 2439.97 | 48332.78 | — |

## 3. 구간별 비율 (predicted / measured)
| model | batch | h2d | compute | d2h | host_gap (실측) | sync_ms (예측) | 비율 | 비고 |
|---|---|---|---|---|---|---|---|---|
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=128] | 1 | 0.026 | — | 0.080 | 0.02 | — | — |  |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=128] | 8 | 0.044 | — | 0.105 | 0.01 | — | — |  |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=128] | 16 | 0.069 | — | 0.132 | 0.01 | — | — |  |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=128] | 32 | 0.112 | — | 0.184 | -0.00 | — | — |  |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=128] | 64 | 0.198 | — | 0.216 | -0.04 | — | — |  |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=128] | 128 | 0.363 | — | 0.399 | -0.12 | — | — |  |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=256] | 1 | 0.028 | — | 0.078 | 0.02 | — | — |  |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=256] | 8 | 0.063 | — | 0.103 | 0.01 | — | — |  |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=256] | 16 | 0.111 | — | 0.134 | 0.00 | — | — |  |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=256] | 32 | 0.172 | — | 0.169 | -0.03 | — | — |  |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=256] | 64 | 0.348 | — | 0.237 | -0.08 | — | — |  |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=256] | 128 | 0.521 | — | 0.366 | -0.21 | — | — |  |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=512] | 1 | 0.033 | — | 0.077 | 0.02 | — | — |  |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=512] | 8 | 0.110 | — | 0.104 | 0.01 | — | — |  |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=512] | 16 | 0.190 | — | 0.115 | -0.01 | — | — |  |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=512] | 32 | 0.352 | — | 0.151 | -0.07 | — | — |  |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=512] | 64 | 0.526 | — | 0.240 | -0.18 | — | — |  |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=512] | 128 | 0.670 | — | 0.356 | -0.40 | — | — |  |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=128] | 1 | 0.025 | — | 0.080 | -0.05 | — | — |  |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=128] | 8 | 0.044 | — | 0.140 | -0.05 | — | — |  |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=128] | 16 | 0.061 | — | 0.189 | -0.05 | — | — |  |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=128] | 32 | 0.109 | — | 0.249 | -0.09 | — | — |  |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=128] | 64 | 0.201 | — | 0.378 | -0.17 | — | — |  |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=128] | 128 | 0.347 | — | 0.552 | -0.36 | — | — |  |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=256] | 1 | 0.027 | — | 0.073 | -0.04 | — | — |  |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=256] | 8 | 0.060 | — | 0.138 | -0.05 | — | — |  |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=256] | 16 | 0.105 | — | 0.160 | -0.06 | — | — |  |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=256] | 32 | 0.188 | — | 0.232 | -0.13 | — | — |  |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=256] | 64 | 0.338 | — | 0.394 | -0.25 | — | — |  |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=256] | 128 | 0.517 | — | 0.546 | -0.53 | — | — |  |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=512] | 1 | 0.033 | — | 0.080 | -0.05 | — | — |  |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=512] | 8 | 0.112 | — | 0.106 | -0.05 | — | — |  |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=512] | 16 | 0.188 | — | 0.154 | -0.10 | — | — |  |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=512] | 32 | 0.347 | — | 0.246 | -0.21 | — | — |  |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=512] | 64 | 0.501 | — | 0.374 | -0.42 | — | — |  |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=512] | 128 | 0.680 | — | 0.546 | -0.86 | — | — |  |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=128] | 1 | 0.026 | — | 0.085 | -0.17 | — | — |  |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=128] | 8 | 0.046 | — | 0.164 | -0.18 | — | — |  |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=128] | 16 | 0.058 | — | 0.266 | -0.19 | — | — |  |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=128] | 32 | 0.108 | — | 0.331 | -0.31 | — | — |  |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=128] | 64 | 0.196 | — | 0.537 | -0.55 | — | — |  |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=128] | 128 | 0.480 | — | 0.777 | -1.41 | — | — |  |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=256] | 1 | 0.027 | — | 0.089 | -0.18 | — | — |  |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=256] | 8 | 0.060 | — | 0.176 | -0.18 | — | — |  |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=256] | 16 | 0.105 | — | 0.232 | -0.22 | — | — |  |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=256] | 32 | 0.185 | — | 0.329 | -0.37 | — | — |  |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=256] | 64 | 0.341 | — | 0.530 | -0.70 | — | — |  |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=256] | 128 | 0.604 | — | 0.705 | -1.82 | — | — |  |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=512] | 1 | 0.032 | — | 0.086 | -0.17 | — | — |  |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=512] | 8 | 0.108 | — | 0.184 | -0.18 | — | — |  |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=512] | 16 | 0.197 | — | 0.246 | -0.29 | — | — |  |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=512] | 32 | 0.343 | — | 0.378 | -0.53 | — | — |  |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=512] | 64 | 0.543 | — | 0.525 | -1.36 | — | — |  |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=512] | 128 | 0.765 | — | 0.784 | -2.61 | — | — |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=128] | 1 | 0.025 | — | 0.084 | 0.03 | — | — |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=128] | 8 | 0.042 | — | 0.113 | 0.03 | — | — |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=128] | 16 | 0.066 | — | 0.137 | 0.02 | — | — |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=128] | 32 | 0.108 | — | 0.177 | 0.01 | — | — |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=128] | 64 | 0.195 | — | 0.187 | -0.02 | — | — |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=128] | 128 | 0.358 | — | 0.391 | -0.10 | — | — |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=256] | 1 | 0.028 | — | 0.084 | 0.03 | — | — |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=256] | 8 | 0.069 | — | 0.106 | 0.02 | — | — |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=256] | 16 | 0.103 | — | 0.131 | 0.02 | — | — |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=256] | 32 | 0.208 | — | 0.162 | -0.01 | — | — |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=256] | 64 | 0.346 | — | 0.225 | -0.08 | — | — |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=256] | 128 | 0.505 | — | 0.362 | -0.19 | — | — |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=512] | 1 | 0.032 | — | 0.081 | 0.03 | — | — |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=512] | 8 | 0.107 | — | 0.098 | 0.02 | — | — |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=512] | 16 | 0.194 | — | 0.118 | 0.00 | — | — |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=512] | 32 | 0.353 | — | 0.153 | -0.06 | — | — |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=512] | 64 | 0.514 | — | 0.228 | -0.17 | — | — |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=512] | 128 | 0.663 | — | 0.377 | -0.38 | — | — |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=128] | 1 | 0.025 | — | 0.084 | -0.02 | — | — |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=128] | 8 | 0.042 | — | 0.133 | -0.02 | — | — |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=128] | 16 | 0.063 | — | 0.175 | -0.03 | — | — |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=128] | 32 | 0.107 | — | 0.243 | -0.07 | — | — |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=128] | 64 | 0.189 | — | 0.388 | -0.15 | — | — |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=128] | 128 | 0.347 | — | 0.530 | -0.35 | — | — |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=256] | 1 | 0.028 | — | 0.085 | -0.02 | — | — |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=256] | 8 | 0.064 | — | 0.140 | -0.03 | — | — |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=256] | 16 | 0.109 | — | 0.185 | -0.04 | — | — |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=256] | 32 | 0.185 | — | 0.248 | -0.11 | — | — |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=256] | 64 | 0.349 | — | 0.381 | -0.24 | — | — |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=256] | 128 | 0.513 | — | 0.530 | -0.52 | — | — |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=512] | 1 | 0.033 | — | 0.086 | -0.02 | — | — |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=512] | 8 | 0.100 | — | 0.133 | -0.02 | — | — |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=512] | 16 | 0.199 | — | 0.168 | -0.08 | — | — |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=512] | 32 | 0.348 | — | 0.242 | -0.19 | — | — |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=512] | 64 | 0.503 | — | 0.381 | -0.41 | — | — |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=512] | 128 | 0.668 | — | 0.521 | -0.86 | — | — |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=128] | 1 | 0.025 | — | 0.091 | -0.12 | — | — |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=128] | 8 | 0.042 | — | 0.151 | -0.12 | — | — |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=128] | 16 | 0.062 | — | 0.260 | -0.15 | — | — |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=128] | 32 | 0.115 | — | 0.391 | -0.28 | — | — |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=128] | 64 | 0.195 | — | 0.551 | -0.53 | — | — |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=128] | 128 | 0.435 | — | 0.771 | -1.43 | — | — |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=256] | 1 | 0.027 | — | 0.092 | -0.11 | — | — |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=256] | 8 | 0.064 | — | 0.185 | -0.12 | — | — |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=256] | 16 | 0.113 | — | 0.237 | -0.18 | — | — |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=256] | 32 | 0.192 | — | 0.408 | -0.36 | — | — |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=256] | 64 | 0.338 | — | 0.543 | -0.68 | — | — |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=256] | 128 | 0.641 | — | 0.765 | -1.88 | — | — |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=512] | 1 | 0.034 | — | 0.093 | -0.11 | — | — |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=512] | 8 | 0.108 | — | 0.163 | -0.14 | — | — |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=512] | 16 | 0.198 | — | 0.247 | -0.25 | — | — |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=512] | 32 | 0.351 | — | 0.401 | -0.49 | — | — |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=512] | 64 | 0.629 | — | 0.643 | -1.39 | — | — |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=512] | 128 | 0.709 | — | 0.675 | -2.73 | — | — |  |
| facebook/opt-125m [max_new_tokens=128, seq_len=128] | 1 | 0.023 | — | 0.081 | 0.06 | — | — |  |
| facebook/opt-125m [max_new_tokens=128, seq_len=128] | 8 | 0.042 | — | 0.111 | 0.06 | — | — |  |
| facebook/opt-125m [max_new_tokens=128, seq_len=128] | 16 | 0.063 | — | 0.144 | 0.06 | — | — |  |
| facebook/opt-125m [max_new_tokens=128, seq_len=128] | 32 | 0.110 | — | 0.200 | 0.05 | — | — |  |
| facebook/opt-125m [max_new_tokens=128, seq_len=128] | 64 | 0.195 | — | 0.324 | 0.04 | — | — |  |
| facebook/opt-125m [max_new_tokens=128, seq_len=128] | 128 | 0.346 | — | 0.532 | 0.03 | — | — |  |
| facebook/opt-125m [max_new_tokens=128, seq_len=256] | 1 | 0.029 | — | 0.079 | 0.05 | — | — |  |
| facebook/opt-125m [max_new_tokens=128, seq_len=256] | 8 | 0.064 | — | 0.111 | 0.06 | — | — |  |
| facebook/opt-125m [max_new_tokens=128, seq_len=256] | 16 | 0.110 | — | 0.150 | 0.05 | — | — |  |
| facebook/opt-125m [max_new_tokens=128, seq_len=256] | 32 | 0.196 | — | 0.208 | 0.05 | — | — |  |
| facebook/opt-125m [max_new_tokens=128, seq_len=256] | 64 | 0.351 | — | 0.338 | 0.04 | — | — |  |
| facebook/opt-125m [max_new_tokens=128, seq_len=256] | 128 | 0.501 | — | 0.527 | 0.01 | — | — |  |
| facebook/opt-125m [max_new_tokens=128, seq_len=512] | 1 | 0.032 | — | 0.083 | 0.06 | — | — |  |
| facebook/opt-125m [max_new_tokens=128, seq_len=512] | 8 | 0.110 | — | 0.109 | 0.06 | — | — |  |
| facebook/opt-125m [max_new_tokens=128, seq_len=512] | 16 | 0.191 | — | 0.141 | 0.05 | — | — |  |
| facebook/opt-125m [max_new_tokens=128, seq_len=512] | 32 | 0.342 | — | 0.211 | 0.04 | — | — |  |
| facebook/opt-125m [max_new_tokens=128, seq_len=512] | 64 | 0.505 | — | 0.309 | 0.01 | — | — |  |
| facebook/opt-125m [max_new_tokens=256, seq_len=128] | 1 | 0.025 | — | 0.086 | 0.04 | — | — |  |
| facebook/opt-125m [max_new_tokens=256, seq_len=128] | 8 | 0.043 | — | 0.142 | 0.03 | — | — |  |
| facebook/opt-125m [max_new_tokens=256, seq_len=128] | 16 | 0.061 | — | 0.190 | 0.03 | — | — |  |
| facebook/opt-125m [max_new_tokens=256, seq_len=128] | 32 | 0.109 | — | 0.319 | 0.02 | — | — |  |
| facebook/opt-125m [max_new_tokens=256, seq_len=128] | 64 | 0.195 | — | 0.520 | 0.01 | — | — |  |
| facebook/opt-125m [max_new_tokens=256, seq_len=128] | 128 | 0.384 | — | 0.687 | -0.05 | — | — |  |
| facebook/opt-125m [max_new_tokens=256, seq_len=256] | 1 | 0.028 | — | 0.083 | 0.04 | — | — |  |
| facebook/opt-125m [max_new_tokens=256, seq_len=256] | 8 | 0.062 | — | 0.143 | 0.04 | — | — |  |
| facebook/opt-125m [max_new_tokens=256, seq_len=256] | 16 | 0.108 | — | 0.184 | 0.03 | — | — |  |
| facebook/opt-125m [max_new_tokens=256, seq_len=256] | 32 | 0.204 | — | 0.333 | 0.01 | — | — |  |
| facebook/opt-125m [max_new_tokens=256, seq_len=256] | 64 | 0.372 | — | 0.534 | -0.02 | — | — |  |
| facebook/opt-125m [max_new_tokens=256, seq_len=256] | 128 | 0.503 | — | 0.664 | -0.09 | — | — |  |
| facebook/opt-125m [max_new_tokens=256, seq_len=512] | 1 | 0.035 | — | 0.086 | 0.04 | — | — |  |
| facebook/opt-125m [max_new_tokens=256, seq_len=512] | 8 | 0.108 | — | 0.141 | 0.03 | — | — |  |
| facebook/opt-125m [max_new_tokens=256, seq_len=512] | 16 | 0.192 | — | 0.209 | 0.02 | — | — |  |
| facebook/opt-125m [max_new_tokens=256, seq_len=512] | 32 | 0.359 | — | 0.337 | -0.00 | — | — |  |
| facebook/opt-125m [max_new_tokens=256, seq_len=512] | 64 | 0.506 | — | 0.515 | -0.06 | — | — |  |
| facebook/opt-125m [max_new_tokens=512, seq_len=128] | 1 | 0.026 | — | 0.093 | -0.00 | — | — |  |
| facebook/opt-125m [max_new_tokens=512, seq_len=128] | 8 | 0.041 | — | 0.202 | -0.01 | — | — |  |
| facebook/opt-125m [max_new_tokens=512, seq_len=128] | 16 | 0.063 | — | 0.293 | -0.02 | — | — |  |
| facebook/opt-125m [max_new_tokens=512, seq_len=128] | 32 | 0.110 | — | 0.557 | -0.05 | — | — |  |
| facebook/opt-125m [max_new_tokens=512, seq_len=128] | 64 | 0.182 | — | 0.665 | -0.11 | — | — |  |
| facebook/opt-125m [max_new_tokens=512, seq_len=128] | 128 | 0.351 | — | 0.791 | -0.24 | — | — |  |
| facebook/opt-125m [max_new_tokens=512, seq_len=256] | 1 | 0.029 | — | 0.094 | 0.00 | — | — |  |
| facebook/opt-125m [max_new_tokens=512, seq_len=256] | 8 | 0.064 | — | 0.130 | -0.01 | — | — |  |
| facebook/opt-125m [max_new_tokens=512, seq_len=256] | 16 | 0.109 | — | 0.330 | -0.02 | — | — |  |
| facebook/opt-125m [max_new_tokens=512, seq_len=256] | 32 | 0.205 | — | 0.544 | -0.06 | — | — |  |
| facebook/opt-125m [max_new_tokens=512, seq_len=256] | 64 | 0.361 | — | 0.673 | -0.14 | — | — |  |
| facebook/opt-125m [max_new_tokens=512, seq_len=256] | 128 | 0.545 | — | 0.783 | -0.32 | — | — |  |
| facebook/opt-125m [max_new_tokens=512, seq_len=512] | 1 | 0.035 | — | 0.090 | 0.00 | — | — |  |
| facebook/opt-125m [max_new_tokens=512, seq_len=512] | 8 | 0.113 | — | 0.179 | -0.02 | — | — |  |
| facebook/opt-125m [max_new_tokens=512, seq_len=512] | 16 | 0.188 | — | 0.263 | -0.04 | — | — |  |
| facebook/opt-125m [max_new_tokens=512, seq_len=512] | 32 | 0.354 | — | 0.558 | -0.09 | — | — |  |
| facebook/opt-125m [max_new_tokens=512, seq_len=512] | 64 | 0.515 | — | 0.680 | -0.22 | — | — |  |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=128] | 1 | 0.026 | — | 0.073 | -0.01 | — | — |  |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=128] | 8 | 0.043 | — | 0.101 | -0.02 | — | — |  |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=128] | 16 | 0.063 | — | 0.132 | -0.02 | — | — |  |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=128] | 32 | 0.109 | — | 0.149 | -0.06 | — | — |  |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=256] | 1 | 0.022 | — | 0.078 | -0.09 | — | — |  |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=256] | 8 | 0.041 | — | 0.127 | -0.10 | — | — |  |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=256] | 16 | 0.063 | — | 0.130 | -0.13 | — | — |  |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=256] | 32 | 0.103 | — | 0.178 | -0.25 | — | — |  |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=512] | 1 | 0.025 | — | 0.087 | -0.27 | — | — |  |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=512] | 8 | 0.042 | — | 0.087 | -0.28 | — | — |  |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=512] | 16 | 0.055 | — | 0.229 | -0.41 | — | — |  |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=128] | 1 | 0.027 | — | 0.072 | -0.00 | — | — |  |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=128] | 8 | 0.060 | — | 0.099 | -0.01 | — | — |  |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=128] | 16 | 0.105 | — | 0.115 | -0.04 | — | — |  |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=128] | 32 | 0.192 | — | 0.145 | -0.14 | — | — |  |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=256] | 1 | 0.029 | — | 0.076 | -0.09 | — | — |  |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=256] | 8 | 0.061 | — | 0.123 | -0.11 | — | — |  |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=256] | 16 | 0.109 | — | 0.141 | -0.19 | — | — |  |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=512] | 1 | 0.027 | — | 0.088 | -0.28 | — | — |  |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=512] | 8 | 0.062 | — | 0.168 | -0.32 | — | — |  |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=512] | 16 | 0.103 | — | 0.222 | -0.53 | — | — |  |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=128] | 1 | 0.034 | — | 0.074 | -0.01 | — | — |  |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=128] | 8 | 0.110 | — | 0.086 | -0.05 | — | — |  |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=128] | 16 | 0.191 | — | 0.102 | -0.13 | — | — |  |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=256] | 1 | 0.033 | — | 0.077 | -0.09 | — | — |  |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=256] | 8 | 0.104 | — | 0.094 | -0.17 | — | — |  |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=256] | 16 | 0.182 | — | 0.140 | -0.35 | — | — |  |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=512] | 1 | 0.033 | — | 0.084 | -0.27 | — | — |  |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=512] | 8 | 0.106 | — | 0.144 | -0.45 | — | — |  |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=128] | 1 | 0.025 | — | 0.081 | 0.04 | — | — |  |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=128] | 8 | 0.044 | — | 0.108 | 0.03 | — | — |  |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=128] | 16 | 0.063 | — | 0.129 | 0.03 | — | — |  |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=128] | 32 | 0.109 | — | 0.206 | 0.03 | — | — |  |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=128] | 64 | 0.202 | — | 0.318 | 0.02 | — | — |  |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=128] | 128 | 0.342 | — | 0.457 | 0.02 | — | — |  |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=256] | 1 | 0.026 | — | 0.083 | -0.02 | — | — |  |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=256] | 8 | 0.045 | — | 0.139 | -0.02 | — | — |  |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=256] | 16 | 0.064 | — | 0.197 | -0.02 | — | — |  |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=256] | 32 | 0.110 | — | 0.308 | -0.03 | — | — |  |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=256] | 64 | 0.199 | — | 0.517 | -0.03 | — | — |  |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=256] | 128 | 0.349 | — | 0.598 | -0.06 | — | — |  |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=512] | 1 | 0.025 | — | 0.089 | -0.12 | — | — |  |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=512] | 8 | 0.043 | — | 0.192 | -0.12 | — | — |  |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=512] | 16 | 0.066 | — | 0.284 | -0.13 | — | — |  |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=512] | 32 | 0.109 | — | 0.522 | -0.12 | — | — |  |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=512] | 64 | 0.189 | — | 0.576 | -0.13 | — | — |  |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=512] | 128 | 0.343 | — | 0.692 | -0.27 | — | — |  |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=128] | 1 | 0.027 | — | 0.079 | 0.03 | — | — |  |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=128] | 8 | 0.062 | — | 0.089 | 0.03 | — | — |  |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=128] | 16 | 0.104 | — | 0.137 | 0.03 | — | — |  |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=128] | 32 | 0.193 | — | 0.185 | 0.03 | — | — |  |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=128] | 64 | 0.347 | — | 0.311 | 0.03 | — | — |  |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=128] | 128 | 0.509 | — | 0.447 | -0.01 | — | — |  |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=256] | 1 | 0.028 | — | 0.083 | -0.01 | — | — |  |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=256] | 8 | 0.062 | — | 0.138 | -0.02 | — | — |  |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=256] | 16 | 0.112 | — | 0.163 | -0.03 | — | — |  |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=256] | 32 | 0.187 | — | 0.319 | -0.03 | — | — |  |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=256] | 64 | 0.357 | — | 0.494 | -0.03 | — | — |  |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=256] | 128 | 0.505 | — | 0.586 | -0.11 | — | — |  |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=512] | 1 | 0.028 | — | 0.089 | -0.12 | — | — |  |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=512] | 8 | 0.060 | — | 0.168 | -0.13 | — | — |  |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=512] | 16 | 0.105 | — | 0.292 | -0.12 | — | — |  |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=512] | 32 | 0.196 | — | 0.539 | -0.12 | — | — |  |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=512] | 64 | 0.346 | — | 0.583 | -0.17 | — | — |  |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=512] | 128 | 0.522 | — | 0.702 | -0.36 | — | — |  |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=128] | 1 | 0.033 | — | 0.078 | 0.03 | — | — |  |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=128] | 8 | 0.103 | — | 0.108 | 0.03 | — | — |  |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=128] | 16 | 0.202 | — | 0.142 | 0.03 | — | — |  |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=128] | 32 | 0.346 | — | 0.203 | 0.02 | — | — |  |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=128] | 64 | 0.521 | — | 0.284 | -0.01 | — | — |  |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=128] | 128 | 0.681 | — | 0.424 | -0.08 | — | — |  |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=256] | 1 | 0.033 | — | 0.084 | -0.01 | — | — |  |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=256] | 8 | 0.098 | — | 0.134 | -0.02 | — | — |  |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=256] | 16 | 0.207 | — | 0.205 | -0.03 | — | — |  |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=256] | 32 | 0.358 | — | 0.305 | -0.03 | — | — |  |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=256] | 64 | 0.518 | — | 0.455 | -0.09 | — | — |  |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=256] | 128 | 0.679 | — | 0.543 | -0.23 | — | — |  |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=512] | 1 | 0.033 | — | 0.089 | -0.11 | — | — |  |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=512] | 8 | 0.110 | — | 0.195 | -0.12 | — | — |  |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=512] | 16 | 0.209 | — | 0.289 | -0.12 | — | — |  |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=512] | 32 | 0.365 | — | 0.478 | -0.13 | — | — |  |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=512] | 64 | 0.524 | — | 0.624 | -0.28 | — | — |  |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=512] | 128 | 0.661 | — | 0.686 | -0.59 | — | — |  |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=128] | 1 | 0.026 | — | 0.082 | 0.05 | — | — |  |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=128] | 8 | 0.042 | — | 0.103 | 0.05 | — | — |  |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=128] | 16 | 0.062 | — | 0.138 | 0.05 | — | — |  |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=128] | 32 | 0.108 | — | 0.201 | 0.05 | — | — |  |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=128] | 64 | 0.191 | — | 0.290 | 0.05 | — | — |  |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=128] | 128 | 0.365 | — | 0.428 | 0.04 | — | — |  |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=256] | 1 | 0.023 | — | 0.082 | 0.02 | — | — |  |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=256] | 8 | 0.042 | — | 0.129 | 0.02 | — | — |  |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=256] | 16 | 0.062 | — | 0.197 | 0.02 | — | — |  |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=256] | 32 | 0.111 | — | 0.321 | 0.02 | — | — |  |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=256] | 64 | 0.193 | — | 0.494 | 0.02 | — | — |  |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=256] | 128 | 0.341 | — | 0.613 | 0.00 | — | — |  |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=512] | 1 | 0.025 | — | 0.093 | -0.03 | — | — |  |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=512] | 8 | 0.042 | — | 0.194 | -0.04 | — | — |  |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=512] | 16 | 0.062 | — | 0.332 | -0.04 | — | — |  |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=512] | 32 | 0.109 | — | 0.551 | -0.04 | — | — |  |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=512] | 64 | 0.198 | — | 0.696 | -0.05 | — | — |  |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=512] | 128 | 0.344 | — | 0.775 | -0.07 | — | — |  |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=128] | 1 | 0.028 | — | 0.082 | 0.05 | — | — |  |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=128] | 8 | 0.064 | — | 0.115 | 0.05 | — | — |  |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=128] | 16 | 0.115 | — | 0.151 | 0.05 | — | — |  |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=128] | 32 | 0.195 | — | 0.211 | 0.05 | — | — |  |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=128] | 64 | 0.347 | — | 0.331 | 0.05 | — | — |  |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=128] | 128 | 0.503 | — | 0.532 | 0.05 | — | — |  |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=256] | 1 | 0.028 | — | 0.085 | 0.03 | — | — |  |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=256] | 8 | 0.061 | — | 0.137 | 0.02 | — | — |  |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=256] | 16 | 0.111 | — | 0.199 | 0.02 | — | — |  |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=256] | 32 | 0.192 | — | 0.295 | 0.02 | — | — |  |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=256] | 64 | 0.352 | — | 0.537 | 0.02 | — | — |  |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=256] | 128 | 0.510 | — | 0.634 | -0.01 | — | — |  |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=512] | 1 | 0.029 | — | 0.092 | -0.03 | — | — |  |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=512] | 8 | 0.060 | — | 0.190 | -0.04 | — | — |  |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=512] | 16 | 0.107 | — | 0.330 | -0.04 | — | — |  |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=512] | 32 | 0.188 | — | 0.531 | -0.03 | — | — |  |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=512] | 64 | 0.362 | — | 0.654 | -0.05 | — | — |  |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=512] | 128 | 0.494 | — | 0.767 | -0.09 | — | — |  |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=128] | 1 | 0.034 | — | 0.082 | 0.05 | — | — |  |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=128] | 8 | 0.106 | — | 0.107 | 0.05 | — | — |  |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=128] | 16 | 0.193 | — | 0.137 | 0.05 | — | — |  |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=128] | 32 | 0.347 | — | 0.181 | 0.05 | — | — |  |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=128] | 64 | 0.507 | — | 0.291 | 0.05 | — | — |  |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=128] | 128 | 0.663 | — | 0.489 | 0.02 | — | — |  |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=256] | 1 | 0.033 | — | 0.088 | 0.03 | — | — |  |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=256] | 8 | 0.109 | — | 0.134 | 0.02 | — | — |  |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=256] | 16 | 0.203 | — | 0.207 | 0.02 | — | — |  |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=256] | 32 | 0.345 | — | 0.330 | 0.02 | — | — |  |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=256] | 64 | 0.510 | — | 0.543 | 0.01 | — | — |  |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=256] | 128 | 0.680 | — | 0.625 | -0.05 | — | — |  |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=512] | 1 | 0.033 | — | 0.095 | -0.03 | — | — |  |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=512] | 8 | 0.109 | — | 0.192 | -0.04 | — | — |  |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=512] | 16 | 0.195 | — | 0.329 | -0.03 | — | — |  |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=512] | 32 | 0.367 | — | 0.541 | -0.04 | — | — |  |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=512] | 64 | 0.511 | — | 0.652 | -0.07 | — | — |  |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=512] | 128 | 0.659 | — | 0.718 | -0.16 | — | — |  |
| google/mobilenet_v2_1.0_224 [resolution=128] | 1 | — | — | — | 0.03 | — | — |  |
| google/mobilenet_v2_1.0_224 [resolution=128] | 8 | — | — | — | 0.03 | — | — |  |
| google/mobilenet_v2_1.0_224 [resolution=128] | 16 | — | — | — | 0.03 | — | — |  |
| google/mobilenet_v2_1.0_224 [resolution=128] | 32 | — | — | — | 0.03 | — | — |  |
| google/mobilenet_v2_1.0_224 [resolution=128] | 64 | — | — | — | 0.03 | — | — |  |
| google/mobilenet_v2_1.0_224 [resolution=128] | 128 | — | — | — | 0.03 | — | — |  |
| google/mobilenet_v2_1.0_224 [resolution=224] | 1 | — | — | — | 0.03 | — | — |  |
| google/mobilenet_v2_1.0_224 [resolution=224] | 8 | — | — | — | 0.03 | — | — |  |
| google/mobilenet_v2_1.0_224 [resolution=224] | 16 | — | — | — | 0.03 | — | — |  |
| google/mobilenet_v2_1.0_224 [resolution=224] | 32 | — | — | — | 0.03 | — | — |  |
| google/mobilenet_v2_1.0_224 [resolution=224] | 64 | — | — | — | 0.04 | — | — |  |
| google/mobilenet_v2_1.0_224 [resolution=224] | 128 | — | — | — | 0.05 | — | — |  |
| google/mobilenet_v2_1.0_224 [resolution=256] | 1 | — | — | — | 0.03 | — | — |  |
| google/mobilenet_v2_1.0_224 [resolution=256] | 8 | — | — | — | 0.03 | — | — |  |
| google/mobilenet_v2_1.0_224 [resolution=256] | 16 | — | — | — | 0.03 | — | — |  |
| google/mobilenet_v2_1.0_224 [resolution=256] | 32 | — | — | — | 0.03 | — | — |  |
| google/mobilenet_v2_1.0_224 [resolution=256] | 64 | — | — | — | 0.04 | — | — |  |
| google/mobilenet_v2_1.0_224 [resolution=256] | 128 | — | — | — | 0.04 | — | — |  |
| google/mobilenet_v2_1.0_224 [resolution=512] | 1 | — | — | — | 0.03 | — | — |  |
| google/mobilenet_v2_1.0_224 [resolution=512] | 8 | — | — | — | 0.03 | — | — |  |
| google/mobilenet_v2_1.0_224 [resolution=512] | 16 | — | — | — | 0.03 | — | — |  |
| google/mobilenet_v2_1.0_224 [resolution=512] | 32 | — | — | — | 0.04 | — | — |  |
| google/mobilenet_v2_1.0_224 [resolution=512] | 64 | — | — | — | 0.05 | — | — |  |
| google/mobilenet_v2_1.0_224 [resolution=512] | 128 | — | — | — | 0.06 | — | — |  |
| google/vit-large-patch16-224 | 1 | 0.711 | 1.317 | 0.050 | 0.03 | 0.01 | 0.167 | host_schedule_scale=1.000(vision_conv2d) |
| google/vit-large-patch16-224 | 8 | 0.893 | 1.054 | 0.592 | 0.03 | 0.01 | 0.160 | host_schedule_scale=1.000(vision_conv2d) |
| google/vit-large-patch16-224 | 16 | 0.929 | 1.076 | 0.791 | 0.04 | 0.01 | 0.144 | host_schedule_scale=1.000(vision_conv2d) |
| google/vit-large-patch16-224 | 32 | 0.963 | 1.122 | 0.703 | 0.05 | 0.01 | 0.117 | host_schedule_scale=1.000(vision_conv2d) |
| google/vit-large-patch16-224 | 64 | 0.974 | 1.117 | 0.759 | 0.07 | 0.01 | 0.076 | host_schedule_scale=1.000(vision_conv2d) |
| google/vit-large-patch16-224 | 128 | 0.985 | 1.097 | 0.942 | 0.07 | 0.01 | 0.074 | host_schedule_scale=1.000(vision_conv2d) |
| microsoft/resnet-18 [resolution=128] | 1 | 0.495 | 0.615 | 0.063 | 0.03 | 0.01 | 0.195 | host_schedule_scale=1.000(vision_conv2d) |
| microsoft/resnet-18 [resolution=128] | 8 | 0.869 | 0.793 | 0.098 | 0.03 | 0.01 | 0.200 | host_schedule_scale=1.000(vision_conv2d) |
| microsoft/resnet-18 [resolution=128] | 16 | 0.925 | 1.071 | 0.140 | 0.03 | 0.01 | 0.203 | host_schedule_scale=1.000(vision_conv2d) |
| microsoft/resnet-18 [resolution=128] | 32 | 0.959 | 1.054 | 0.813 | 0.02 | 0.01 | 0.284 | host_schedule_scale=1.000(vision_conv2d) |
| microsoft/resnet-18 [resolution=128] | 64 | 0.974 | 0.972 | 0.949 | 0.03 | 0.01 | 0.215 | host_schedule_scale=1.000(vision_conv2d) |
| microsoft/resnet-18 [resolution=128] | 128 | 0.981 | 0.925 | 0.963 | 0.03 | 0.01 | 0.183 | host_schedule_scale=1.000(vision_conv2d) |
| microsoft/resnet-18 [resolution=224] | 1 | 0.739 | 0.677 | 0.065 | 0.03 | 0.01 | 0.203 | host_schedule_scale=1.000(vision_conv2d) |
| microsoft/resnet-18 [resolution=224] | 8 | 0.951 | 1.119 | 0.679 | 0.02 | 0.01 | 0.286 | host_schedule_scale=1.000(vision_conv2d) |
| microsoft/resnet-18 [resolution=224] | 16 | 0.964 | 0.989 | 0.794 | 0.02 | 0.01 | 0.222 | host_schedule_scale=1.000(vision_conv2d) |
| microsoft/resnet-18 [resolution=224] | 32 | 0.980 | 0.940 | 0.775 | 0.03 | 0.01 | 0.202 | host_schedule_scale=1.000(vision_conv2d) |
| microsoft/resnet-18 [resolution=224] | 64 | 0.986 | 0.900 | 0.875 | 0.03 | 0.01 | 0.174 | host_schedule_scale=1.000(vision_conv2d) |
| microsoft/resnet-18 [resolution=224] | 128 | 0.991 | 0.907 | 0.939 | 0.04 | 0.01 | 0.129 | host_schedule_scale=1.000(vision_conv2d) |
| microsoft/resnet-18 [resolution=256] | 1 | 0.775 | 0.689 | 0.064 | 0.03 | 0.01 | 0.204 | host_schedule_scale=1.000(vision_conv2d) |
| microsoft/resnet-18 [resolution=256] | 8 | 0.957 | 1.114 | 0.708 | 0.02 | 0.01 | 0.253 | host_schedule_scale=1.000(vision_conv2d) |
| microsoft/resnet-18 [resolution=256] | 16 | 0.972 | 0.989 | 0.689 | 0.03 | 0.01 | 0.210 | host_schedule_scale=1.000(vision_conv2d) |
| microsoft/resnet-18 [resolution=256] | 32 | 0.980 | 0.946 | 0.857 | 0.03 | 0.01 | 0.179 | host_schedule_scale=1.000(vision_conv2d) |
| microsoft/resnet-18 [resolution=256] | 64 | 0.987 | 0.935 | 0.953 | 0.04 | 0.01 | 0.150 | host_schedule_scale=1.000(vision_conv2d) |
| microsoft/resnet-18 [resolution=256] | 128 | 0.993 | 0.937 | 0.970 | 0.04 | 0.01 | 0.142 | host_schedule_scale=1.000(vision_conv2d) |
| microsoft/resnet-18 [resolution=512] | 1 | 0.923 | 1.126 | 0.064 | 0.03 | 0.01 | 0.200 | host_schedule_scale=1.000(vision_conv2d) |
| microsoft/resnet-18 [resolution=512] | 8 | 0.982 | 0.992 | 0.841 | 0.03 | 0.01 | 0.179 | host_schedule_scale=1.000(vision_conv2d) |
| microsoft/resnet-18 [resolution=512] | 16 | 0.987 | 0.971 | 0.947 | 0.04 | 0.01 | 0.145 | host_schedule_scale=1.000(vision_conv2d) |
| microsoft/resnet-18 [resolution=512] | 32 | 0.992 | 0.955 | 0.787 | 0.06 | 0.01 | 0.096 | host_schedule_scale=1.000(vision_conv2d) |
| microsoft/resnet-18 [resolution=512] | 64 | 0.996 | 0.946 | 0.843 | 0.05 | 0.01 | 0.109 | host_schedule_scale=1.000(vision_conv2d) |
| microsoft/resnet-18 [resolution=512] | 128 | 0.998 | 0.962 | 0.854 | 0.06 | 0.01 | 0.090 | host_schedule_scale=1.000(vision_conv2d) |
| microsoft/resnet-50 [resolution=128] | 1 | 0.482 | 0.593 | 0.054 | 0.03 | 0.01 | 0.177 | host_schedule_scale=1.000(vision_conv2d) |
| microsoft/resnet-50 [resolution=128] | 8 | 0.860 | 0.713 | 0.084 | 0.03 | 0.01 | 0.185 | host_schedule_scale=1.000(vision_conv2d) |
| microsoft/resnet-50 [resolution=128] | 16 | 0.924 | 1.035 | 0.125 | 0.03 | 0.01 | 0.194 | host_schedule_scale=1.000(vision_conv2d) |
| microsoft/resnet-50 [resolution=128] | 32 | 0.942 | 0.907 | 0.740 | 0.03 | 0.01 | 0.201 | host_schedule_scale=1.000(vision_conv2d) |
| microsoft/resnet-50 [resolution=128] | 64 | 0.960 | 0.873 | 0.779 | 0.03 | 0.01 | 0.170 | host_schedule_scale=1.000(vision_conv2d) |
| microsoft/resnet-50 [resolution=128] | 128 | 0.978 | 0.801 | 0.878 | 0.04 | 0.01 | 0.155 | host_schedule_scale=1.000(vision_conv2d) |
| microsoft/resnet-50 [resolution=224] | 1 | 0.737 | 0.622 | 0.059 | 0.03 | 0.01 | 0.188 | host_schedule_scale=1.000(vision_conv2d) |
| microsoft/resnet-50 [resolution=224] | 8 | 0.927 | 0.967 | 0.725 | 0.03 | 0.01 | 0.206 | host_schedule_scale=1.000(vision_conv2d) |
| microsoft/resnet-50 [resolution=224] | 16 | 0.955 | 0.908 | 0.858 | 0.03 | 0.01 | 0.189 | host_schedule_scale=1.000(vision_conv2d) |
| microsoft/resnet-50 [resolution=224] | 32 | 0.973 | 0.865 | 0.727 | 0.03 | 0.01 | 0.181 | host_schedule_scale=1.000(vision_conv2d) |
| microsoft/resnet-50 [resolution=224] | 64 | 0.980 | 0.859 | 0.837 | 0.05 | 0.01 | 0.109 | host_schedule_scale=1.000(vision_conv2d) |
| microsoft/resnet-50 [resolution=224] | 128 | 0.988 | 0.852 | 0.896 | 0.06 | 0.01 | 0.090 | host_schedule_scale=1.000(vision_conv2d) |
| microsoft/resnet-50 [resolution=256] | 1 | 0.781 | 0.620 | 0.061 | 0.03 | 0.01 | 0.199 | host_schedule_scale=1.000(vision_conv2d) |
| microsoft/resnet-50 [resolution=256] | 8 | 0.943 | 1.027 | 0.994 | 0.02 | 0.01 | 0.223 | host_schedule_scale=1.000(vision_conv2d) |
| microsoft/resnet-50 [resolution=256] | 16 | 0.966 | 0.958 | 0.957 | 0.03 | 0.01 | 0.186 | host_schedule_scale=1.000(vision_conv2d) |
| microsoft/resnet-50 [resolution=256] | 32 | 0.974 | 0.961 | 0.731 | 0.04 | 0.01 | 0.138 | host_schedule_scale=1.000(vision_conv2d) |
| microsoft/resnet-50 [resolution=256] | 64 | 0.984 | 0.920 | 0.851 | 0.05 | 0.01 | 0.119 | host_schedule_scale=1.000(vision_conv2d) |
| microsoft/resnet-50 [resolution=256] | 128 | 0.991 | 0.918 | 0.913 | 0.06 | 0.01 | 0.094 | host_schedule_scale=1.000(vision_conv2d) |
| microsoft/resnet-50 [resolution=512] | 1 | 0.919 | 1.039 | 0.051 | 0.03 | 0.01 | 0.175 | host_schedule_scale=1.000(vision_conv2d) |
| microsoft/resnet-50 [resolution=512] | 8 | 0.974 | 0.981 | 0.671 | 0.03 | 0.01 | 0.159 | host_schedule_scale=1.000(vision_conv2d) |
| microsoft/resnet-50 [resolution=512] | 16 | 0.983 | 0.968 | 0.825 | 0.06 | 0.01 | 0.096 | host_schedule_scale=1.000(vision_conv2d) |
| microsoft/resnet-50 [resolution=512] | 32 | 0.991 | 0.963 | 0.839 | 0.07 | 0.01 | 0.080 | host_schedule_scale=1.000(vision_conv2d) |
| microsoft/resnet-50 [resolution=512] | 64 | 0.995 | 0.974 | 0.812 | 0.07 | 0.01 | 0.075 | host_schedule_scale=1.000(vision_conv2d) |
| microsoft/resnet-50 [resolution=512] | 128 | 0.998 | 0.958 | 0.875 | 0.08 | 0.01 | 0.072 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2 [max_new_tokens=128, seq_len=128] | 1 | 0.025 | — | 0.084 | 0.06 | — | — |  |
| openai-community/gpt2 [max_new_tokens=128, seq_len=128] | 8 | 0.041 | — | 0.112 | 0.06 | — | — |  |
| openai-community/gpt2 [max_new_tokens=128, seq_len=128] | 16 | 0.063 | — | 0.134 | 0.06 | — | — |  |
| openai-community/gpt2 [max_new_tokens=128, seq_len=128] | 32 | 0.104 | — | 0.188 | 0.06 | — | — |  |
| openai-community/gpt2 [max_new_tokens=128, seq_len=128] | 64 | 0.197 | — | 0.272 | 0.05 | — | — |  |
| openai-community/gpt2 [max_new_tokens=128, seq_len=128] | 128 | 0.348 | — | 0.408 | 0.03 | — | — |  |
| openai-community/gpt2 [max_new_tokens=128, seq_len=256] | 1 | 0.028 | — | 0.080 | 0.06 | — | — |  |
| openai-community/gpt2 [max_new_tokens=128, seq_len=256] | 8 | 0.063 | — | 0.104 | 0.06 | — | — |  |
| openai-community/gpt2 [max_new_tokens=128, seq_len=256] | 16 | 0.110 | — | 0.143 | 0.06 | — | — |  |
| openai-community/gpt2 [max_new_tokens=128, seq_len=256] | 32 | 0.199 | — | 0.196 | 0.05 | — | — |  |
| openai-community/gpt2 [max_new_tokens=128, seq_len=256] | 64 | 0.355 | — | 0.259 | 0.04 | — | — |  |
| openai-community/gpt2 [max_new_tokens=128, seq_len=256] | 128 | 0.519 | — | 0.421 | 0.00 | — | — |  |
| openai-community/gpt2 [max_new_tokens=128, seq_len=512] | 1 | — | — | — | 0.06 | 0.01 | 0.087 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2 [max_new_tokens=128, seq_len=512] | 8 | — | — | — | 0.06 | 0.01 | 0.092 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2 [max_new_tokens=128, seq_len=512] | 16 | — | — | — | 0.05 | 0.01 | 0.104 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2 [max_new_tokens=128, seq_len=512] | 32 | — | — | — | 0.04 | 0.01 | 0.157 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2 [max_new_tokens=128, seq_len=512] | 64 | — | — | — | 0.01 | 0.01 | 0.519 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2 [max_new_tokens=256, seq_len=128] | 1 | 0.026 | — | 0.086 | 0.04 | — | — |  |
| openai-community/gpt2 [max_new_tokens=256, seq_len=128] | 8 | 0.043 | — | 0.129 | 0.05 | — | — |  |
| openai-community/gpt2 [max_new_tokens=256, seq_len=128] | 16 | 0.064 | — | 0.181 | 0.04 | — | — |  |
| openai-community/gpt2 [max_new_tokens=256, seq_len=128] | 32 | 0.110 | — | 0.292 | 0.04 | — | — |  |
| openai-community/gpt2 [max_new_tokens=256, seq_len=128] | 64 | 0.196 | — | 0.499 | 0.01 | — | — |  |
| openai-community/gpt2 [max_new_tokens=256, seq_len=128] | 128 | 0.337 | — | 0.572 | -0.05 | — | — |  |
| openai-community/gpt2 [max_new_tokens=256, seq_len=256] | 1 | 0.027 | — | 0.084 | 0.05 | — | — |  |
| openai-community/gpt2 [max_new_tokens=256, seq_len=256] | 8 | 0.060 | — | 0.131 | 0.05 | — | — |  |
| openai-community/gpt2 [max_new_tokens=256, seq_len=256] | 16 | 0.105 | — | 0.182 | 0.04 | — | — |  |
| openai-community/gpt2 [max_new_tokens=256, seq_len=256] | 32 | 0.192 | — | 0.261 | 0.03 | — | — |  |
| openai-community/gpt2 [max_new_tokens=256, seq_len=256] | 64 | 0.345 | — | 0.429 | -0.01 | — | — |  |
| openai-community/gpt2 [max_new_tokens=256, seq_len=256] | 128 | 0.504 | — | 0.560 | -0.10 | — | — |  |
| openai-community/gpt2 [max_new_tokens=256, seq_len=512] | 1 | — | — | — | 0.04 | 0.01 | 0.122 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2 [max_new_tokens=256, seq_len=512] | 8 | — | — | — | 0.04 | 0.01 | 0.124 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2 [max_new_tokens=256, seq_len=512] | 16 | — | — | — | 0.04 | 0.01 | 0.155 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2 [max_new_tokens=256, seq_len=512] | 32 | — | — | — | 0.00 | 0.01 | 2.141 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2 [max_new_tokens=256, seq_len=512] | 64 | — | — | — | -0.06 | 0.01 | -0.097 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2 [max_new_tokens=512, seq_len=128] | 1 | — | — | — | 0.01 | 0.01 | 0.492 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2 [max_new_tokens=512, seq_len=128] | 8 | — | — | — | 0.02 | 0.01 | 0.312 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2 [max_new_tokens=512, seq_len=128] | 16 | — | — | — | 0.00 | 0.01 | 1.381 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2 [max_new_tokens=512, seq_len=128] | 32 | — | — | — | -0.02 | 0.01 | -0.332 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2 [max_new_tokens=512, seq_len=128] | 64 | — | — | — | -0.11 | 0.01 | -0.051 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2 [max_new_tokens=512, seq_len=128] | 128 | — | — | — | -0.25 | 0.01 | -0.022 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2 [max_new_tokens=512, seq_len=256] | 1 | — | — | — | 0.01 | 0.01 | 0.395 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2 [max_new_tokens=512, seq_len=256] | 8 | — | — | — | 0.01 | 0.01 | 0.741 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2 [max_new_tokens=512, seq_len=256] | 16 | — | — | — | 0.00 | 0.01 | 1.193 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2 [max_new_tokens=512, seq_len=256] | 32 | — | — | — | -0.04 | 0.01 | -0.133 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2 [max_new_tokens=512, seq_len=256] | 64 | — | — | — | -0.15 | 0.01 | -0.037 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2 [max_new_tokens=512, seq_len=256] | 128 | — | — | — | -0.35 | 0.01 | -0.016 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2 [max_new_tokens=512, seq_len=512] | 1 | — | — | — | 0.01 | 0.01 | 0.408 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2 [max_new_tokens=512, seq_len=512] | 8 | — | — | — | 0.01 | 0.01 | 0.634 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2 [max_new_tokens=512, seq_len=512] | 16 | — | — | — | -0.01 | 0.01 | -0.584 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2 [max_new_tokens=512, seq_len=512] | 32 | — | — | — | -0.09 | 0.01 | -0.059 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2 [max_new_tokens=512, seq_len=512] | 64 | — | — | — | -0.25 | 0.01 | -0.022 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=128] | 1 | 0.025 | — | 0.079 | 0.05 | — | — |  |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=128] | 8 | 0.042 | — | 0.113 | 0.04 | — | — |  |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=128] | 16 | 0.062 | — | 0.134 | 0.04 | — | — |  |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=128] | 32 | 0.108 | — | 0.179 | 0.04 | — | — |  |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=128] | 64 | 0.188 | — | 0.208 | 0.02 | — | — |  |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=128] | 128 | 0.342 | — | 0.372 | -0.04 | — | — |  |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=256] | 1 | 0.027 | — | 0.078 | 0.05 | — | — |  |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=256] | 8 | 0.062 | — | 0.069 | 0.05 | — | — |  |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=256] | 16 | 0.109 | — | 0.135 | 0.04 | — | — |  |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=256] | 32 | 0.193 | — | 0.165 | 0.02 | — | — |  |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=256] | 64 | 0.347 | — | 0.203 | -0.02 | — | — |  |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=256] | 128 | 0.497 | — | 0.377 | -0.12 | — | — |  |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=512] | 1 | — | — | — | 0.05 | 0.01 | 0.104 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=512] | 8 | — | — | — | 0.05 | 0.01 | 0.117 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=512] | 16 | — | — | — | 0.03 | 0.01 | 0.168 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=512] | 32 | — | — | — | -0.01 | 0.01 | -0.532 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=512] | 64 | — | — | — | -0.09 | 0.01 | -0.059 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=128] | 1 | 0.025 | — | 0.081 | 0.02 | — | — |  |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=128] | 8 | 0.041 | — | 0.133 | 0.02 | — | — |  |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=128] | 16 | 0.060 | — | 0.195 | 0.02 | — | — |  |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=128] | 32 | 0.103 | — | 0.260 | -0.01 | — | — |  |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=128] | 64 | 0.194 | — | 0.401 | -0.09 | — | — |  |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=128] | 128 | 0.347 | — | 0.533 | -0.24 | — | — |  |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=256] | 1 | 0.028 | — | 0.078 | 0.02 | — | — |  |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=256] | 8 | 0.062 | — | 0.122 | 0.01 | — | — |  |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=256] | 16 | 0.107 | — | 0.179 | 0.01 | — | — |  |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=256] | 32 | 0.207 | — | 0.230 | -0.05 | — | — |  |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=256] | 64 | 0.352 | — | 0.373 | -0.14 | — | — |  |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=256] | 128 | 0.516 | — | 0.538 | -0.36 | — | — |  |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=512] | 1 | — | — | — | 0.02 | 0.01 | 0.295 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=512] | 8 | — | — | — | 0.02 | 0.01 | 0.335 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=512] | 16 | — | — | — | -0.03 | 0.01 | -0.220 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=512] | 32 | — | — | — | -0.10 | 0.01 | -0.052 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=512] | 64 | — | — | — | -0.28 | 0.01 | -0.020 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=128] | 1 | — | — | — | -0.04 | 0.01 | -0.126 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=128] | 8 | — | — | — | -0.05 | 0.01 | -0.112 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=128] | 16 | — | — | — | -0.08 | 0.01 | -0.072 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=128] | 32 | — | — | — | -0.15 | 0.01 | -0.038 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=128] | 64 | — | — | — | -0.35 | 0.01 | -0.016 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=256] | 1 | — | — | — | -0.04 | 0.01 | -0.134 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=256] | 8 | — | — | — | -0.05 | 0.01 | -0.113 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=256] | 16 | — | — | — | -0.09 | 0.01 | -0.061 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=256] | 32 | — | — | — | -0.21 | 0.01 | -0.026 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=256] | 64 | — | — | — | -0.49 | 0.01 | -0.011 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=512] | 1 | — | — | — | -0.04 | 0.01 | -0.137 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=512] | 8 | — | — | — | -0.07 | 0.01 | -0.084 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=512] | 16 | — | — | — | -0.15 | 0.01 | -0.036 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=512] | 32 | — | — | — | -0.33 | 0.01 | -0.016 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=512] | 64 | — | — | — | -0.75 | 0.01 | -0.007 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=128] | 1 | 0.027 | — | 0.065 | 0.02 | — | — |  |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=128] | 8 | 0.046 | — | 0.088 | 0.02 | — | — |  |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=128] | 16 | 0.062 | — | 0.102 | 0.00 | — | — |  |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=128] | 32 | 0.107 | — | 0.119 | -0.04 | — | — |  |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=128] | 64 | 0.191 | — | 0.194 | -0.12 | — | — |  |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=256] | 1 | 0.028 | — | 0.067 | 0.02 | — | — |  |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=256] | 8 | 0.063 | — | 0.093 | 0.01 | — | — |  |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=256] | 16 | 0.103 | — | 0.092 | -0.02 | — | — |  |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=256] | 32 | 0.194 | — | 0.147 | -0.09 | — | — |  |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=512] | 1 | — | — | — | 0.02 | 0.01 | 0.238 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=512] | 8 | — | — | — | -0.02 | 0.01 | -0.326 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=512] | 16 | — | — | — | -0.08 | 0.01 | -0.072 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=128] | 1 | 0.025 | — | 0.079 | -0.04 | — | — |  |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=128] | 8 | 0.044 | — | 0.111 | -0.04 | — | — |  |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=128] | 16 | 0.061 | — | 0.127 | -0.08 | — | — |  |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=128] | 32 | 0.109 | — | 0.232 | -0.19 | — | — |  |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=256] | 1 | 0.028 | — | 0.076 | -0.03 | — | — |  |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=256] | 8 | 0.064 | — | 0.109 | -0.06 | — | — |  |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=256] | 16 | 0.106 | — | 0.145 | -0.13 | — | — |  |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=256] | 32 | 0.187 | — | 0.175 | -0.29 | — | — |  |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=512] | 1 | — | — | — | -0.03 | 0.01 | -0.162 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=512] | 8 | — | — | — | -0.10 | 0.01 | -0.054 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=512] | 16 | — | — | — | -0.23 | 0.01 | -0.023 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=128] | 1 | — | — | — | -0.14 | 0.01 | -0.039 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=128] | 8 | — | — | — | -0.19 | 0.01 | -0.029 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=128] | 16 | — | — | — | -0.33 | 0.01 | -0.017 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=256] | 1 | — | — | — | -0.14 | 0.01 | -0.040 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=256] | 8 | — | — | — | -0.23 | 0.01 | -0.024 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=256] | 16 | — | — | — | -0.43 | 0.01 | -0.013 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=512] | 1 | — | — | — | -0.14 | 0.01 | -0.039 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=512] | 8 | — | — | — | -0.33 | 0.01 | -0.017 | host_schedule_scale=1.000(vision_conv2d) |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=512] | 16 | — | — | — | -0.63 | 0.01 | -0.009 | host_schedule_scale=1.000(vision_conv2d) |

→ compute 열이 1.0에서 크게 벗어나면 host_schedule_scale 을 의심한다.
→ h2d/d2h 열이 벗어나면 bytes 정의 또는 대역폭 상수를 의심한다.
→ host_gap/sync_ms는 09부터 근사 대조가 가능하다 (04 트랩 D 갱신) — **MAPE에는 넣지 않는다**: host_gap엔 sync 반환 말고도 Python 루프 비용이 섞여 있어 정의가 정확히 같지 않다.

## 4. 정의 간 격차 (예측기에 대응값 없음)
| model | batch | A(단일) | B(버스트) | B_cold | C(지속) | pipelining_gain | throttle_ratio | throttle_ratio_cold | 예측기 오차 P/A−1 | 지속 하락 C/A |
|---|---|---|---|---|---|---|---|---|---|---|
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=128] | 1 | 0.24 | — | — | — | — | — | — | -12.1% | — |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=128] | 8 | 1.82 | — | — | — | — | — | — | -15.2% | — |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=128] | 16 | 3.57 | — | — | — | — | — | — | -22.9% | — |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=128] | 32 | 6.09 | — | — | — | — | — | — | -25.3% | — |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=128] | 64 | 8.20 | — | — | — | — | — | — | -15.1% | — |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=128] | 128 | 9.68 | — | — | — | — | — | — | -2.1% | — |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=256] | 1 | 0.24 | — | — | — | — | — | — | -12.7% | — |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=256] | 8 | 1.80 | — | — | — | — | — | — | -19.8% | — |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=256] | 16 | 3.40 | — | — | — | — | — | — | -29.4% | — |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=256] | 32 | 4.69 | 4.68 | — | 4.68 | 0.999 | 1.000 | — | -21.4% | 0.999 |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=256] | 64 | 5.72 | — | — | — | — | — | — | -8.5% | — |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=256] | 128 | 6.40 | — | — | — | — | — | — | +3.3% | — |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=512] | 1 | 0.24 | — | — | — | — | — | — | -12.2% | — |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=512] | 8 | 1.71 | — | — | — | — | — | — | -26.2% | — |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=512] | 16 | 2.62 | — | — | — | — | — | — | -27.0% | — |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=512] | 32 | 3.16 | — | — | — | — | — | — | -15.6% | — |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=512] | 64 | 3.60 | — | — | — | — | — | — | -3.2% | — |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=512] | 128 | 3.92 | — | — | — | — | — | — | +4.0% | — |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=128] | 1 | 0.12 | — | — | — | — | — | — | -11.7% | — |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=128] | 8 | 0.93 | — | — | — | — | — | — | -17.3% | — |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=128] | 16 | 1.82 | — | — | — | — | — | — | -26.2% | — |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=128] | 32 | 2.86 | — | — | — | — | — | — | -22.8% | — |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=128] | 64 | 3.77 | — | — | — | — | — | — | -10.3% | — |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=128] | 128 | 4.41 | — | — | — | — | — | — | +4.2% | — |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=256] | 1 | 0.12 | — | — | — | — | — | — | -11.8% | — |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=256] | 8 | 0.92 | — | — | — | — | — | — | -20.9% | — |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=256] | 16 | 1.70 | — | — | — | — | — | — | -29.1% | — |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=256] | 32 | 2.31 | — | — | — | — | — | — | -19.4% | — |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=256] | 64 | 2.84 | — | — | — | — | — | — | -4.9% | — |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=256] | 128 | 3.18 | — | — | — | — | — | — | +8.7% | — |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=512] | 1 | 0.12 | — | — | — | — | — | — | -11.5% | — |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=512] | 8 | 0.89 | — | — | — | — | — | — | -27.0% | — |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=512] | 16 | 1.35 | — | — | — | — | — | — | -25.4% | — |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=512] | 32 | 1.66 | — | — | — | — | — | — | -13.3% | — |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=512] | 64 | 1.91 | — | — | — | — | — | — | +1.3% | — |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=512] | 128 | 2.07 | — | — | — | — | — | — | +11.8% | — |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=128] | 1 | 0.06 | — | — | — | — | — | — | -11.7% | — |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=128] | 8 | 0.47 | — | — | — | — | — | — | -20.7% | — |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=128] | 16 | 0.86 | — | — | — | — | — | — | -27.3% | — |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=128] | 32 | 1.22 | — | — | — | — | — | — | -18.7% | — |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=128] | 64 | 1.53 | — | — | — | — | — | — | -3.7% | — |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=128] | 128 | 1.70 | — | — | — | — | — | — | +13.2% | — |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=256] | 1 | 0.06 | — | — | — | — | — | — | -10.7% | — |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=256] | 8 | 0.46 | — | — | — | — | — | — | -22.9% | — |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=256] | 16 | 0.78 | — | — | — | — | — | — | -26.8% | — |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=256] | 32 | 1.03 | — | — | — | — | — | — | -15.4% | — |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=256] | 64 | 1.23 | — | — | — | — | — | — | +0.7% | — |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=256] | 128 | 1.33 | — | — | — | — | — | — | +17.3% | — |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=512] | 1 | 0.06 | — | — | — | — | — | — | -11.9% | — |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=512] | 8 | 0.45 | — | — | — | — | — | — | -28.8% | — |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=512] | 16 | 0.64 | — | — | — | — | — | — | -22.2% | — |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=512] | 32 | 0.78 | — | — | — | — | — | — | -9.2% | — |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=512] | 64 | 0.87 | — | — | — | — | — | — | +8.4% | — |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=512] | 128 | 0.94 | — | — | — | — | — | — | +21.6% | — |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=128] | 1 | 0.32 | — | — | — | — | — | — | -12.6% | — |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=128] | 8 | 2.40 | — | — | — | — | — | — | -16.1% | — |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=128] | 16 | 4.66 | — | — | — | — | — | — | -19.9% | — |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=128] | 32 | 7.29 | — | — | — | — | — | — | -13.7% | — |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=128] | 64 | 9.29 | — | — | — | — | — | — | -3.7% | — |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=128] | 128 | 10.46 | — | — | — | — | — | — | +12.8% | — |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=256] | 1 | 0.32 | — | — | — | — | — | — | -11.3% | — |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=256] | 8 | 2.32 | — | — | — | — | — | — | -18.0% | — |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=256] | 16 | 4.26 | — | — | — | — | — | — | -24.8% | — |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=256] | 32 | 5.37 | 5.37 | — | 5.37 | 1.000 | 0.999 | — | -8.4% | 0.998 |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=256] | 64 | 6.33 | — | — | — | — | — | — | +1.7% | — |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=256] | 128 | 6.83 | — | — | — | — | — | — | +14.9% | — |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=512] | 1 | 0.32 | — | — | — | — | — | — | -12.3% | — |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=512] | 8 | 2.23 | — | — | — | — | — | — | -26.6% | — |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=512] | 16 | 3.04 | — | — | — | — | — | — | -19.7% | — |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=512] | 32 | 3.50 | — | — | — | — | — | — | -3.9% | — |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=512] | 64 | 3.85 | — | — | — | — | — | — | +4.4% | — |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=512] | 128 | 4.02 | — | — | — | — | — | — | +13.1% | — |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=128] | 1 | 0.16 | — | — | — | — | — | — | -12.8% | — |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=128] | 8 | 1.22 | — | — | — | — | — | — | -17.8% | — |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=128] | 16 | 2.36 | — | — | — | — | — | — | -23.0% | — |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=128] | 32 | 3.31 | — | — | — | — | — | — | -8.0% | — |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=128] | 64 | 4.12 | — | — | — | — | — | — | +4.1% | — |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=128] | 128 | 4.56 | — | — | — | — | — | — | +22.8% | — |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=256] | 1 | 0.16 | — | — | — | — | — | — | -11.3% | — |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=256] | 8 | 1.21 | — | — | — | — | — | — | -20.3% | — |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=256] | 16 | 2.08 | — | — | — | — | — | — | -22.2% | — |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=256] | 32 | 2.57 | — | — | — | — | — | — | -2.4% | — |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=256] | 64 | 3.01 | — | — | — | — | — | — | +10.0% | — |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=256] | 128 | 3.23 | — | — | — | — | — | — | +26.0% | — |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=512] | 1 | 0.16 | — | — | — | — | — | — | -10.0% | — |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=512] | 8 | 1.14 | — | — | — | — | — | — | -24.9% | — |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=512] | 16 | 1.53 | — | — | — | — | — | — | -15.2% | — |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=512] | 32 | 1.77 | — | — | — | — | — | — | +4.0% | — |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=512] | 64 | 1.96 | — | — | — | — | — | — | +14.7% | — |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=512] | 128 | 2.04 | — | — | — | — | — | — | +26.6% | — |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=128] | 1 | 0.08 | — | — | — | — | — | — | -11.9% | — |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=128] | 8 | 0.61 | — | — | — | — | — | — | -19.2% | — |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=128] | 16 | 1.04 | — | — | — | — | — | — | -19.3% | — |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=128] | 32 | 1.34 | — | — | — | — | — | — | +0.2% | — |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=128] | 64 | 1.58 | — | — | — | — | — | — | +14.3% | — |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=128] | 128 | 1.67 | — | — | — | — | — | — | +36.1% | — |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=256] | 1 | 0.08 | — | — | — | — | — | — | -11.6% | — |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=256] | 8 | 0.60 | — | — | — | — | — | — | -22.4% | — |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=256] | 16 | 0.92 | — | — | — | — | — | — | -16.8% | — |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=256] | 32 | 1.10 | — | — | — | — | — | — | +5.3% | — |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=256] | 64 | 1.25 | — | — | — | — | — | — | +19.0% | — |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=256] | 128 | 1.30 | — | — | — | — | — | — | +39.0% | — |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=512] | 1 | 0.08 | — | — | — | — | — | — | -12.0% | — |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=512] | 8 | 0.54 | — | — | — | — | — | — | -21.6% | — |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=512] | 16 | 0.71 | — | — | — | — | — | — | -9.4% | — |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=512] | 32 | 0.81 | — | — | — | — | — | — | +11.9% | — |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=512] | 64 | 0.87 | — | — | — | — | — | — | +26.7% | — |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=512] | 128 | 0.90 | — | — | — | — | — | — | +40.9% | — |
| facebook/opt-125m [max_new_tokens=128, seq_len=128] | 1 | 0.82 | — | — | — | — | — | — | +11.0% | — |
| facebook/opt-125m [max_new_tokens=128, seq_len=128] | 8 | 6.38 | — | — | — | — | — | — | +5.7% | — |
| facebook/opt-125m [max_new_tokens=128, seq_len=128] | 16 | 12.25 | — | — | — | — | — | — | -2.7% | — |
| facebook/opt-125m [max_new_tokens=128, seq_len=128] | 32 | 20.97 | — | — | — | — | — | — | -13.5% | — |
| facebook/opt-125m [max_new_tokens=128, seq_len=128] | 64 | 31.59 | — | — | — | — | — | — | -24.4% | — |
| facebook/opt-125m [max_new_tokens=128, seq_len=128] | 128 | 41.16 | — | — | — | — | — | — | -28.2% | — |
| facebook/opt-125m [max_new_tokens=128, seq_len=256] | 1 | 0.83 | — | — | — | — | — | — | +9.2% | — |
| facebook/opt-125m [max_new_tokens=128, seq_len=256] | 8 | 6.38 | — | — | — | — | — | — | -4.7% | — |
| facebook/opt-125m [max_new_tokens=128, seq_len=256] | 16 | 11.12 | — | — | — | — | — | — | -14.4% | — |
| facebook/opt-125m [max_new_tokens=128, seq_len=256] | 32 | 16.96 | 16.77 | — | 17.17 | 0.989 | 1.024 | — | -21.2% | 1.013 |
| facebook/opt-125m [max_new_tokens=128, seq_len=256] | 64 | 23.30 | — | — | — | — | — | — | -28.4% | — |
| facebook/opt-125m [max_new_tokens=128, seq_len=256] | 128 | 27.41 | — | — | — | — | — | — | -29.9% | — |
| facebook/opt-125m [max_new_tokens=128, seq_len=512] | 1 | 0.83 | — | — | — | — | — | — | +9.0% | — |
| facebook/opt-125m [max_new_tokens=128, seq_len=512] | 8 | 5.51 | — | — | — | — | — | — | -9.4% | — |
| facebook/opt-125m [max_new_tokens=128, seq_len=512] | 16 | 8.61 | — | — | — | — | — | — | -21.3% | — |
| facebook/opt-125m [max_new_tokens=128, seq_len=512] | 32 | 12.07 | — | — | — | — | — | — | -28.1% | — |
| facebook/opt-125m [max_new_tokens=128, seq_len=512] | 64 | 14.56 | — | — | — | — | — | — | -29.9% | — |
| facebook/opt-125m [max_new_tokens=256, seq_len=128] | 1 | 0.41 | — | — | — | — | — | — | +10.2% | — |
| facebook/opt-125m [max_new_tokens=256, seq_len=128] | 8 | 3.18 | — | — | — | — | — | — | +1.7% | — |
| facebook/opt-125m [max_new_tokens=256, seq_len=128] | 16 | 5.88 | — | — | — | — | — | — | -8.2% | — |
| facebook/opt-125m [max_new_tokens=256, seq_len=128] | 32 | 9.83 | — | — | — | — | — | — | -19.4% | — |
| facebook/opt-125m [max_new_tokens=256, seq_len=128] | 64 | 14.12 | — | — | — | — | — | — | -27.7% | — |
| facebook/opt-125m [max_new_tokens=256, seq_len=128] | 128 | 17.67 | — | — | — | — | — | — | -31.0% | — |
| facebook/opt-125m [max_new_tokens=256, seq_len=256] | 1 | 0.41 | — | — | — | — | — | — | +10.7% | — |
| facebook/opt-125m [max_new_tokens=256, seq_len=256] | 8 | 3.13 | — | — | — | — | — | — | -5.8% | — |
| facebook/opt-125m [max_new_tokens=256, seq_len=256] | 16 | 5.31 | — | — | — | — | — | — | -16.4% | — |
| facebook/opt-125m [max_new_tokens=256, seq_len=256] | 32 | 8.17 | — | — | — | — | — | — | -25.0% | — |
| facebook/opt-125m [max_new_tokens=256, seq_len=256] | 64 | 10.87 | — | — | — | — | — | — | -30.3% | — |
| facebook/opt-125m [max_new_tokens=256, seq_len=256] | 128 | 12.49 | — | — | — | — | — | — | -31.1% | — |
| facebook/opt-125m [max_new_tokens=256, seq_len=512] | 1 | 0.41 | — | — | — | — | — | — | +10.2% | — |
| facebook/opt-125m [max_new_tokens=256, seq_len=512] | 8 | 2.78 | — | — | — | — | — | — | -12.1% | — |
| facebook/opt-125m [max_new_tokens=256, seq_len=512] | 16 | 4.38 | — | — | — | — | — | — | -24.5% | — |
| facebook/opt-125m [max_new_tokens=256, seq_len=512] | 32 | 6.05 | — | — | — | — | — | — | -30.3% | — |
| facebook/opt-125m [max_new_tokens=256, seq_len=512] | 64 | 7.28 | — | — | — | — | — | — | -32.2% | — |
| facebook/opt-125m [max_new_tokens=512, seq_len=128] | 1 | 0.20 | — | — | — | — | — | — | +12.4% | — |
| facebook/opt-125m [max_new_tokens=512, seq_len=128] | 8 | 1.55 | — | — | — | — | — | — | -4.6% | — |
| facebook/opt-125m [max_new_tokens=512, seq_len=128] | 16 | 2.73 | — | — | — | — | — | — | -17.4% | — |
| facebook/opt-125m [max_new_tokens=512, seq_len=128] | 32 | 4.17 | — | — | — | — | — | — | -25.0% | — |
| facebook/opt-125m [max_new_tokens=512, seq_len=128] | 64 | 5.60 | — | — | — | — | — | — | -30.9% | — |
| facebook/opt-125m [max_new_tokens=512, seq_len=128] | 128 | 6.42 | — | — | — | — | — | — | -31.2% | — |
| facebook/opt-125m [max_new_tokens=512, seq_len=256] | 1 | 0.21 | — | — | — | — | — | — | +9.4% | — |
| facebook/opt-125m [max_new_tokens=512, seq_len=256] | 8 | 1.49 | — | — | — | — | — | — | -9.2% | — |
| facebook/opt-125m [max_new_tokens=512, seq_len=256] | 16 | 2.48 | — | — | — | — | — | — | -22.0% | — |
| facebook/opt-125m [max_new_tokens=512, seq_len=256] | 32 | 3.64 | — | — | — | — | — | — | -29.7% | — |
| facebook/opt-125m [max_new_tokens=512, seq_len=256] | 64 | 4.58 | — | — | — | — | — | — | -32.7% | — |
| facebook/opt-125m [max_new_tokens=512, seq_len=256] | 128 | 4.93 | — | — | — | — | — | — | -30.6% | — |
| facebook/opt-125m [max_new_tokens=512, seq_len=512] | 1 | 0.21 | — | — | — | — | — | — | +8.1% | — |
| facebook/opt-125m [max_new_tokens=512, seq_len=512] | 8 | 1.34 | — | — | — | — | — | — | -15.3% | — |
| facebook/opt-125m [max_new_tokens=512, seq_len=512] | 16 | 2.07 | — | — | — | — | — | — | -26.9% | — |
| facebook/opt-125m [max_new_tokens=512, seq_len=512] | 32 | 2.78 | — | — | — | — | — | — | -32.2% | — |
| facebook/opt-125m [max_new_tokens=512, seq_len=512] | 64 | 3.23 | — | — | — | — | — | — | -32.8% | — |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=128] | 1 | 0.18 | — | — | — | — | — | — | +10.7% | — |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=128] | 8 | 1.38 | — | — | — | — | — | — | -5.3% | — |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=128] | 16 | 2.63 | — | — | — | — | — | — | -16.5% | — |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=128] | 32 | 3.38 | — | — | — | — | — | — | -2.7% | — |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=256] | 1 | 0.09 | — | — | — | — | — | — | +9.3% | — |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=256] | 8 | 0.68 | — | — | — | — | — | — | -12.7% | — |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=256] | 16 | 1.21 | — | — | — | — | — | — | -20.9% | — |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=256] | 32 | 1.46 | — | — | — | — | — | — | -8.3% | — |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=512] | 1 | 0.05 | — | — | — | — | — | — | +5.9% | — |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=512] | 8 | 0.34 | — | — | — | — | — | — | -26.7% | — |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=512] | 16 | 0.48 | — | — | — | — | — | — | -24.0% | — |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=128] | 1 | 0.18 | — | — | — | — | — | — | +12.4% | — |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=128] | 8 | 1.30 | — | — | — | — | — | — | -7.6% | — |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=128] | 16 | 1.90 | — | — | — | — | — | — | +1.4% | — |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=128] | 32 | 2.18 | 2.17 | — | 2.17 | 0.998 | 1.001 | — | +26.7% | 0.999 |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=256] | 1 | 0.09 | — | — | — | — | — | — | +9.1% | — |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=256] | 8 | 0.67 | — | — | — | — | — | — | -17.1% | — |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=256] | 16 | 0.90 | — | — | — | — | — | — | -3.6% | — |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=512] | 1 | 0.05 | — | — | — | — | — | — | +7.6% | — |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=512] | 8 | 0.30 | — | — | — | — | — | — | -22.0% | — |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=512] | 16 | 0.38 | — | — | — | — | — | — | -9.7% | — |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=128] | 1 | 0.18 | — | — | — | — | — | — | +10.3% | — |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=128] | 8 | 0.96 | — | — | — | — | — | — | +6.2% | — |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=128] | 16 | 1.12 | — | — | — | — | — | — | +36.9% | — |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=256] | 1 | 0.09 | — | — | — | — | — | — | +7.6% | — |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=256] | 8 | 0.49 | — | — | — | — | — | — | +0.8% | — |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=256] | 16 | 0.57 | — | — | — | — | — | — | +28.8% | — |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=512] | 1 | 0.05 | — | — | — | — | — | — | +5.3% | — |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=512] | 8 | 0.23 | — | — | — | — | — | — | -6.0% | — |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=128] | 1 | 0.34 | — | — | — | — | — | — | +30.4% | — |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=128] | 8 | 2.65 | — | — | — | — | — | — | +32.3% | — |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=128] | 16 | 5.40 | — | — | — | — | — | — | +27.8% | — |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=128] | 32 | 10.53 | — | — | — | — | — | — | +25.5% | — |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=128] | 64 | 20.47 | — | — | — | — | — | — | +5.9% | — |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=128] | 128 | 35.81 | — | — | — | — | — | — | -12.4% | — |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=256] | 1 | 0.18 | — | — | — | — | — | — | +27.4% | — |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=256] | 8 | 1.36 | — | — | — | — | — | — | +29.5% | — |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=256] | 16 | 2.67 | — | — | — | — | — | — | +25.5% | — |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=256] | 32 | 5.36 | — | — | — | — | — | — | +16.9% | — |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=256] | 64 | 10.48 | — | — | — | — | — | — | -7.8% | — |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=256] | 128 | 15.62 | — | — | — | — | — | — | -13.5% | — |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=512] | 1 | 0.09 | — | — | — | — | — | — | +29.2% | — |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=512] | 8 | 0.68 | — | — | — | — | — | — | +29.5% | — |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=512] | 16 | 1.35 | — | — | — | — | — | — | +12.4% | — |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=512] | 32 | 2.64 | — | — | — | — | — | — | +1.5% | — |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=512] | 64 | 4.71 | — | — | — | — | — | — | -19.2% | — |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=512] | 128 | 5.85 | — | — | — | — | — | — | -17.1% | — |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=128] | 1 | 0.35 | — | — | — | — | — | — | +30.9% | — |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=128] | 8 | 2.67 | — | — | — | — | — | — | +31.8% | — |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=128] | 16 | 5.19 | — | — | — | — | — | — | +32.0% | — |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=128] | 32 | 10.08 | 10.18 | — | 10.21 | 1.010 | 1.003 | — | +11.0% | 1.013 |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=128] | 64 | 19.40 | — | — | — | — | — | — | -3.3% | — |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=128] | 128 | 22.99 | — | — | — | — | — | — | +19.2% | — |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=256] | 1 | 0.17 | — | — | — | — | — | — | +29.8% | — |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=256] | 8 | 1.33 | — | — | — | — | — | — | +32.3% | — |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=256] | 16 | 2.63 | — | — | — | — | — | — | +28.1% | — |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=256] | 32 | 5.21 | — | — | — | — | — | — | +0.0% | — |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=256] | 64 | 9.40 | — | — | — | — | — | — | -5.0% | — |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=256] | 128 | 10.76 | — | — | — | — | — | — | +12.4% | — |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=512] | 1 | 0.09 | — | — | — | — | — | — | +29.5% | — |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=512] | 8 | 0.66 | — | — | — | — | — | — | +31.0% | — |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=512] | 16 | 1.31 | — | — | — | — | — | — | +17.0% | — |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=512] | 32 | 2.61 | — | — | — | — | — | — | -9.9% | — |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=512] | 64 | 4.01 | — | — | — | — | — | — | -10.2% | — |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=512] | 128 | 4.42 | — | — | — | — | — | — | +1.5% | — |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=128] | 1 | 0.35 | — | — | — | — | — | — | +28.7% | — |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=128] | 8 | 2.64 | — | — | — | — | — | — | +29.9% | — |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=128] | 16 | 5.03 | — | — | — | — | — | — | +26.1% | — |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=128] | 32 | 9.42 | — | — | — | — | — | — | -1.4% | — |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=128] | 64 | 11.60 | — | — | — | — | — | — | +28.8% | — |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=128] | 128 | 12.41 | — | — | — | — | — | — | +58.4% | — |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=256] | 1 | 0.18 | — | — | — | — | — | — | +28.8% | — |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=256] | 8 | 1.30 | — | — | — | — | — | — | +33.9% | — |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=256] | 16 | 2.58 | — | — | — | — | — | — | +22.4% | — |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=256] | 32 | 4.92 | — | — | — | — | — | — | -4.1% | — |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=256] | 64 | 5.94 | — | — | — | — | — | — | +25.8% | — |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=256] | 128 | 6.36 | — | — | — | — | — | — | +50.3% | — |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=512] | 1 | 0.09 | — | — | — | — | — | — | +27.9% | — |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=512] | 8 | 0.66 | — | — | — | — | — | — | +30.3% | — |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=512] | 16 | 1.31 | — | — | — | — | — | — | +12.8% | — |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=512] | 32 | 2.41 | — | — | — | — | — | — | -9.5% | — |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=512] | 64 | 2.75 | — | — | — | — | — | — | +15.0% | — |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=512] | 128 | 2.90 | — | — | — | — | — | — | +32.4% | — |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=128] | 1 | 0.64 | — | — | — | — | — | — | +25.0% | — |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=128] | 8 | 4.84 | — | — | — | — | — | — | +30.2% | — |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=128] | 16 | 9.59 | — | — | — | — | — | — | +31.5% | — |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=128] | 32 | 19.66 | — | — | — | — | — | — | +27.2% | — |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=128] | 64 | 38.82 | — | — | — | — | — | — | +24.9% | — |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=128] | 128 | 74.50 | — | — | — | — | — | — | +7.9% | — |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=256] | 1 | 0.32 | — | — | — | — | — | — | +27.2% | — |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=256] | 8 | 2.39 | — | — | — | — | — | — | +31.9% | — |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=256] | 16 | 4.83 | — | — | — | — | — | — | +30.9% | — |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=256] | 32 | 9.78 | — | — | — | — | — | — | +25.8% | — |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=256] | 64 | 19.39 | — | — | — | — | — | — | +17.2% | — |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=256] | 128 | 36.46 | — | — | — | — | — | — | -5.8% | — |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=512] | 1 | 0.16 | — | — | — | — | — | — | +28.7% | — |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=512] | 8 | 1.22 | — | — | — | — | — | — | +29.4% | — |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=512] | 16 | 2.46 | — | — | — | — | — | — | +29.5% | — |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=512] | 32 | 4.87 | — | — | — | — | — | — | +17.6% | — |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=512] | 64 | 9.87 | — | — | — | — | — | — | -6.9% | — |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=512] | 128 | 15.34 | — | — | — | — | — | — | -17.2% | — |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=128] | 1 | 0.64 | — | — | — | — | — | — | +26.1% | — |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=128] | 8 | 4.98 | — | — | — | — | — | — | +26.1% | — |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=128] | 16 | 9.95 | — | — | — | — | — | — | +25.4% | — |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=128] | 32 | 19.63 | 19.38 | — | 19.41 | 0.987 | 1.002 | — | +25.7% | 0.989 |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=128] | 64 | 37.72 | — | — | — | — | — | — | +20.0% | — |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=128] | 128 | 62.78 | — | — | — | — | — | — | +6.0% | — |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=256] | 1 | 0.32 | — | — | — | — | — | — | +24.8% | — |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=256] | 8 | 2.49 | — | — | — | — | — | — | +26.5% | — |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=256] | 16 | 4.92 | — | — | — | — | — | — | +27.7% | — |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=256] | 32 | 9.70 | — | — | — | — | — | — | +26.6% | — |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=256] | 64 | 18.95 | — | — | — | — | — | — | +12.3% | — |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=256] | 128 | 29.61 | — | — | — | — | — | — | -2.2% | — |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=512] | 1 | 0.16 | — | — | — | — | — | — | +26.8% | — |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=512] | 8 | 1.21 | — | — | — | — | — | — | +30.6% | — |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=512] | 16 | 2.43 | — | — | — | — | — | — | +30.0% | — |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=512] | 32 | 4.83 | — | — | — | — | — | — | +17.9% | — |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=512] | 64 | 9.50 | — | — | — | — | — | — | -8.2% | — |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=512] | 128 | 12.41 | — | — | — | — | — | — | -8.4% | — |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=128] | 1 | 0.64 | — | — | — | — | — | — | +26.1% | — |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=128] | 8 | 4.81 | — | — | — | — | — | — | +28.9% | — |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=128] | 16 | 9.41 | — | — | — | — | — | — | +28.8% | — |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=128] | 32 | 18.22 | — | — | — | — | — | — | +28.3% | — |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=128] | 64 | 32.48 | — | — | — | — | — | — | +17.4% | — |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=128] | 128 | 36.32 | — | — | — | — | — | — | +29.7% | — |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=256] | 1 | 0.32 | — | — | — | — | — | — | +27.5% | — |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=256] | 8 | 2.43 | — | — | — | — | — | — | +28.7% | — |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=256] | 16 | 4.84 | — | — | — | — | — | — | +27.9% | — |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=256] | 32 | 9.53 | — | — | — | — | — | — | +24.1% | — |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=256] | 64 | 16.64 | — | — | — | — | — | — | +10.9% | — |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=256] | 128 | 18.47 | — | — | — | — | — | — | +28.2% | — |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=512] | 1 | 0.16 | — | — | — | — | — | — | +24.8% | — |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=512] | 8 | 1.23 | — | — | — | — | — | — | +27.4% | — |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=512] | 16 | 2.46 | — | — | — | — | — | — | +27.0% | — |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=512] | 32 | 4.92 | — | — | — | — | — | — | +10.7% | — |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=512] | 64 | 7.75 | — | — | — | — | — | — | +1.6% | — |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=512] | 128 | 8.43 | — | — | — | — | — | — | +18.6% | — |
| google/mobilenet_v2_1.0_224 [resolution=128] | 1 | 111.04 | — | — | — | — | — | — | — | — |
| google/mobilenet_v2_1.0_224 [resolution=128] | 8 | 916.94 | — | — | — | — | — | — | — | — |
| google/mobilenet_v2_1.0_224 [resolution=128] | 16 | 1778.09 | — | — | — | — | — | — | — | — |
| google/mobilenet_v2_1.0_224 [resolution=128] | 32 | 3641.53 | — | — | — | — | — | — | — | — |
| google/mobilenet_v2_1.0_224 [resolution=128] | 64 | 4431.56 | — | — | — | — | — | — | — | — |
| google/mobilenet_v2_1.0_224 [resolution=128] | 128 | 4514.17 | — | — | — | — | — | — | — | — |
| google/mobilenet_v2_1.0_224 [resolution=224] | 1 | 112.01 | — | — | — | — | — | — | — | — |
| google/mobilenet_v2_1.0_224 [resolution=224] | 8 | 877.62 | — | — | — | — | — | — | — | — |
| google/mobilenet_v2_1.0_224 [resolution=224] | 16 | 1482.43 | — | — | — | — | — | — | — | — |
| google/mobilenet_v2_1.0_224 [resolution=224] | 32 | 1482.58 | 1485.29 | — | 1484.50 | 1.002 | 0.999 | — | — | 1.001 |
| google/mobilenet_v2_1.0_224 [resolution=224] | 64 | 1520.43 | — | — | — | — | — | — | — | — |
| google/mobilenet_v2_1.0_224 [resolution=224] | 128 | 1536.05 | — | — | — | — | — | — | — | — |
| google/mobilenet_v2_1.0_224 [resolution=256] | 1 | 110.85 | — | — | — | — | — | — | — | — |
| google/mobilenet_v2_1.0_224 [resolution=256] | 8 | 905.44 | — | — | — | — | — | — | — | — |
| google/mobilenet_v2_1.0_224 [resolution=256] | 16 | 1185.23 | — | — | — | — | — | — | — | — |
| google/mobilenet_v2_1.0_224 [resolution=256] | 32 | 1200.02 | — | — | — | — | — | — | — | — |
| google/mobilenet_v2_1.0_224 [resolution=256] | 64 | 1211.89 | — | — | — | — | — | — | — | — |
| google/mobilenet_v2_1.0_224 [resolution=256] | 128 | 1219.70 | — | — | — | — | — | — | — | — |
| google/mobilenet_v2_1.0_224 [resolution=512] | 1 | 110.57 | — | — | — | — | — | — | — | — |
| google/mobilenet_v2_1.0_224 [resolution=512] | 8 | 307.71 | — | — | — | — | — | — | — | — |
| google/mobilenet_v2_1.0_224 [resolution=512] | 16 | 311.72 | — | — | — | — | — | — | — | — |
| google/mobilenet_v2_1.0_224 [resolution=512] | 32 | 314.75 | — | — | — | — | — | — | — | — |
| google/mobilenet_v2_1.0_224 [resolution=512] | 64 | 317.28 | — | — | — | — | — | — | — | — |
| google/mobilenet_v2_1.0_224 [resolution=512] | 128 | 309.53 | — | — | — | — | — | — | — | — |
| google/vit-large-patch16-224 | 1 | 89.35 | — | — | — | — | — | — | -23.1% | — |
| google/vit-large-patch16-224 | 8 | 158.37 | — | — | — | — | — | — | -5.0% | — |
| google/vit-large-patch16-224 | 16 | 164.99 | — | — | — | — | — | — | -6.9% | — |
| google/vit-large-patch16-224 | 32 | 176.49 | 176.23 | — | 176.15 | 0.999 | 1.000 | — | -10.7% | 0.998 |
| google/vit-large-patch16-224 | 64 | 175.47 | — | — | — | — | — | — | -10.4% | — |
| google/vit-large-patch16-224 | 128 | 171.31 | — | — | — | — | — | — | -8.8% | — |
| microsoft/resnet-18 [resolution=128] | 1 | 305.67 | — | — | — | — | — | — | +66.7% | — |
| microsoft/resnet-18 [resolution=128] | 8 | 2453.00 | — | — | — | — | — | — | +28.4% | — |
| microsoft/resnet-18 [resolution=128] | 16 | 4910.88 | — | — | — | — | — | — | -3.3% | — |
| microsoft/resnet-18 [resolution=128] | 32 | 6513.07 | — | — | — | — | — | — | -3.8% | — |
| microsoft/resnet-18 [resolution=128] | 64 | 7049.06 | — | — | — | — | — | — | +3.2% | — |
| microsoft/resnet-18 [resolution=128] | 128 | 7262.73 | — | — | — | — | — | — | +7.5% | — |
| microsoft/resnet-18 [resolution=224] | 1 | 315.51 | — | — | — | — | — | — | +50.7% | — |
| microsoft/resnet-18 [resolution=224] | 8 | 2000.10 | — | — | — | — | — | — | -8.8% | — |
| microsoft/resnet-18 [resolution=224] | 16 | 2157.40 | — | — | — | — | — | — | +1.7% | — |
| microsoft/resnet-18 [resolution=224] | 32 | 2312.21 | 2315.01 | — | 2313.63 | 1.001 | 0.999 | — | +6.0% | 1.001 |
| microsoft/resnet-18 [resolution=224] | 64 | 2397.13 | — | — | — | — | — | — | +9.9% | — |
| microsoft/resnet-18 [resolution=224] | 128 | 2467.76 | — | — | — | — | — | — | +9.2% | — |
| microsoft/resnet-18 [resolution=256] | 1 | 313.55 | — | — | — | — | — | — | +47.9% | — |
| microsoft/resnet-18 [resolution=256] | 8 | 1648.89 | — | — | — | — | — | — | -8.4% | — |
| microsoft/resnet-18 [resolution=256] | 16 | 1746.85 | — | — | — | — | — | — | +1.5% | — |
| microsoft/resnet-18 [resolution=256] | 32 | 1833.78 | — | — | — | — | — | — | +5.4% | — |
| microsoft/resnet-18 [resolution=256] | 64 | 1913.50 | — | — | — | — | — | — | +6.3% | — |
| microsoft/resnet-18 [resolution=256] | 128 | 1945.69 | — | — | — | — | — | — | +6.0% | — |
| microsoft/resnet-18 [resolution=512] | 1 | 315.39 | — | — | — | — | — | — | -7.5% | — |
| microsoft/resnet-18 [resolution=512] | 8 | 458.03 | — | — | — | — | — | — | +1.1% | — |
| microsoft/resnet-18 [resolution=512] | 16 | 475.76 | — | — | — | — | — | — | +2.9% | — |
| microsoft/resnet-18 [resolution=512] | 32 | 484.84 | — | — | — | — | — | — | +4.3% | — |
| microsoft/resnet-18 [resolution=512] | 64 | 487.54 | — | — | — | — | — | — | +5.0% | — |
| microsoft/resnet-18 [resolution=512] | 128 | 486.59 | — | — | — | — | — | — | +3.5% | — |
| microsoft/resnet-50 [resolution=128] | 1 | 130.64 | — | — | — | — | — | — | +70.8% | — |
| microsoft/resnet-50 [resolution=128] | 8 | 1026.64 | — | — | — | — | — | — | +41.3% | — |
| microsoft/resnet-50 [resolution=128] | 16 | 2085.29 | — | — | — | — | — | — | -2.0% | — |
| microsoft/resnet-50 [resolution=128] | 32 | 2259.69 | — | — | — | — | — | — | +10.2% | — |
| microsoft/resnet-50 [resolution=128] | 64 | 2438.41 | — | — | — | — | — | — | +14.2% | — |
| microsoft/resnet-50 [resolution=128] | 128 | 2372.78 | — | — | — | — | — | — | +23.9% | — |
| microsoft/resnet-50 [resolution=224] | 1 | 134.57 | — | — | — | — | — | — | +62.2% | — |
| microsoft/resnet-50 [resolution=224] | 8 | 733.43 | — | — | — | — | — | — | +3.8% | — |
| microsoft/resnet-50 [resolution=224] | 16 | 784.23 | — | — | — | — | — | — | +10.0% | — |
| microsoft/resnet-50 [resolution=224] | 32 | 811.92 | 817.13 | — | 816.72 | 1.006 | 0.999 | — | +15.2% | 1.006 |
| microsoft/resnet-50 [resolution=224] | 64 | 846.21 | — | — | — | — | — | — | +15.8% | — |
| microsoft/resnet-50 [resolution=224] | 128 | 852.06 | — | — | — | — | — | — | +16.7% | — |
| microsoft/resnet-50 [resolution=256] | 1 | 135.00 | — | — | — | — | — | — | +62.5% | — |
| microsoft/resnet-50 [resolution=256] | 8 | 632.06 | — | — | — | — | — | — | -2.2% | — |
| microsoft/resnet-50 [resolution=256] | 16 | 661.36 | — | — | — | — | — | — | +4.5% | — |
| microsoft/resnet-50 [resolution=256] | 32 | 703.62 | — | — | — | — | — | — | +4.0% | — |
| microsoft/resnet-50 [resolution=256] | 64 | 697.63 | — | — | — | — | — | — | +8.4% | — |
| microsoft/resnet-50 [resolution=256] | 128 | 701.32 | — | — | — | — | — | — | +8.5% | — |
| microsoft/resnet-50 [resolution=512] | 1 | 132.10 | — | — | — | — | — | — | -2.2% | — |
| microsoft/resnet-50 [resolution=512] | 8 | 175.65 | — | — | — | — | — | — | +2.1% | — |
| microsoft/resnet-50 [resolution=512] | 16 | 180.21 | — | — | — | — | — | — | +3.3% | — |
| microsoft/resnet-50 [resolution=512] | 32 | 181.99 | — | — | — | — | — | — | +3.8% | — |
| microsoft/resnet-50 [resolution=512] | 64 | 184.07 | — | — | — | — | — | — | +2.6% | — |
| microsoft/resnet-50 [resolution=512] | 128 | 179.15 | — | — | — | — | — | — | +4.2% | — |
| openai-community/gpt2 [max_new_tokens=128, seq_len=128] | 1 | 0.96 | — | — | — | — | — | — | +2.1% | — |
| openai-community/gpt2 [max_new_tokens=128, seq_len=128] | 8 | 7.35 | — | — | — | — | — | — | +2.8% | — |
| openai-community/gpt2 [max_new_tokens=128, seq_len=128] | 16 | 14.66 | — | — | — | — | — | — | -3.9% | — |
| openai-community/gpt2 [max_new_tokens=128, seq_len=128] | 32 | 27.42 | — | — | — | — | — | — | -12.4% | — |
| openai-community/gpt2 [max_new_tokens=128, seq_len=128] | 64 | 35.42 | — | — | — | — | — | — | -12.0% | — |
| openai-community/gpt2 [max_new_tokens=128, seq_len=128] | 128 | 39.58 | — | — | — | — | — | — | -12.9% | — |
| openai-community/gpt2 [max_new_tokens=128, seq_len=256] | 1 | 0.96 | — | — | — | — | — | — | +1.6% | — |
| openai-community/gpt2 [max_new_tokens=128, seq_len=256] | 8 | 7.34 | — | — | — | — | — | — | +2.1% | — |
| openai-community/gpt2 [max_new_tokens=128, seq_len=256] | 16 | 13.97 | — | — | — | — | — | — | -14.0% | — |
| openai-community/gpt2 [max_new_tokens=128, seq_len=256] | 32 | 21.51 | 21.56 | — | 21.50 | 1.002 | 0.997 | — | -22.0% | 0.999 |
| openai-community/gpt2 [max_new_tokens=128, seq_len=256] | 64 | 23.51 | — | — | — | — | — | — | -15.7% | — |
| openai-community/gpt2 [max_new_tokens=128, seq_len=256] | 128 | 25.04 | — | — | — | — | — | — | -15.1% | — |
| openai-community/gpt2 [max_new_tokens=128, seq_len=512] | 1 | 0.92 | — | — | — | — | — | — | — | — |
| openai-community/gpt2 [max_new_tokens=128, seq_len=512] | 8 | 6.79 | — | — | — | — | — | — | — | — |
| openai-community/gpt2 [max_new_tokens=128, seq_len=512] | 16 | 11.91 | — | — | — | — | — | — | — | — |
| openai-community/gpt2 [max_new_tokens=128, seq_len=512] | 32 | 13.37 | — | — | — | — | — | — | — | — |
| openai-community/gpt2 [max_new_tokens=128, seq_len=512] | 64 | 13.93 | — | — | — | — | — | — | — | — |
| openai-community/gpt2 [max_new_tokens=256, seq_len=128] | 1 | 0.48 | — | — | — | — | — | — | +2.4% | — |
| openai-community/gpt2 [max_new_tokens=256, seq_len=128] | 8 | 3.69 | — | — | — | — | — | — | +3.1% | — |
| openai-community/gpt2 [max_new_tokens=256, seq_len=128] | 16 | 7.38 | — | — | — | — | — | — | -10.2% | — |
| openai-community/gpt2 [max_new_tokens=256, seq_len=128] | 32 | 12.88 | — | — | — | — | — | — | -20.7% | — |
| openai-community/gpt2 [max_new_tokens=256, seq_len=128] | 64 | 15.15 | — | — | — | — | — | — | -16.6% | — |
| openai-community/gpt2 [max_new_tokens=256, seq_len=128] | 128 | 16.50 | — | — | — | — | — | — | -16.5% | — |
| openai-community/gpt2 [max_new_tokens=256, seq_len=256] | 1 | 0.47 | — | — | — | — | — | — | +3.5% | — |
| openai-community/gpt2 [max_new_tokens=256, seq_len=256] | 8 | 3.66 | — | — | — | — | — | — | +3.8% | — |
| openai-community/gpt2 [max_new_tokens=256, seq_len=256] | 16 | 7.21 | — | — | — | — | — | — | -20.0% | — |
| openai-community/gpt2 [max_new_tokens=256, seq_len=256] | 32 | 10.02 | — | — | — | — | — | — | -24.2% | — |
| openai-community/gpt2 [max_new_tokens=256, seq_len=256] | 64 | 10.81 | — | — | — | — | — | — | -18.7% | — |
| openai-community/gpt2 [max_new_tokens=256, seq_len=256] | 128 | 11.40 | — | — | — | — | — | — | -17.7% | — |
| openai-community/gpt2 [max_new_tokens=256, seq_len=512] | 1 | 0.48 | — | — | — | — | — | — | — | — |
| openai-community/gpt2 [max_new_tokens=256, seq_len=512] | 8 | 3.67 | — | — | — | — | — | — | — | — |
| openai-community/gpt2 [max_new_tokens=256, seq_len=512] | 16 | 5.90 | — | — | — | — | — | — | — | — |
| openai-community/gpt2 [max_new_tokens=256, seq_len=512] | 32 | 6.55 | — | — | — | — | — | — | — | — |
| openai-community/gpt2 [max_new_tokens=256, seq_len=512] | 64 | 6.82 | — | — | — | — | — | — | — | — |
| openai-community/gpt2 [max_new_tokens=512, seq_len=128] | 1 | 0.24 | — | — | — | — | — | — | — | — |
| openai-community/gpt2 [max_new_tokens=512, seq_len=128] | 8 | 1.90 | — | — | — | — | — | — | — | — |
| openai-community/gpt2 [max_new_tokens=512, seq_len=128] | 16 | 3.64 | — | — | — | — | — | — | — | — |
| openai-community/gpt2 [max_new_tokens=512, seq_len=128] | 32 | 5.09 | — | — | — | — | — | — | — | — |
| openai-community/gpt2 [max_new_tokens=512, seq_len=128] | 64 | 5.61 | — | — | — | — | — | — | — | — |
| openai-community/gpt2 [max_new_tokens=512, seq_len=128] | 128 | 5.92 | — | — | — | — | — | — | — | — |
| openai-community/gpt2 [max_new_tokens=512, seq_len=256] | 1 | 0.24 | — | — | — | — | — | — | — | — |
| openai-community/gpt2 [max_new_tokens=512, seq_len=256] | 8 | 1.84 | — | — | — | — | — | — | — | — |
| openai-community/gpt2 [max_new_tokens=512, seq_len=256] | 16 | 3.34 | — | — | — | — | — | — | — | — |
| openai-community/gpt2 [max_new_tokens=512, seq_len=256] | 32 | 4.12 | — | — | — | — | — | — | — | — |
| openai-community/gpt2 [max_new_tokens=512, seq_len=256] | 64 | 4.36 | — | — | — | — | — | — | — | — |
| openai-community/gpt2 [max_new_tokens=512, seq_len=256] | 128 | 4.52 | — | — | — | — | — | — | — | — |
| openai-community/gpt2 [max_new_tokens=512, seq_len=512] | 1 | 0.24 | — | — | — | — | — | — | — | — |
| openai-community/gpt2 [max_new_tokens=512, seq_len=512] | 8 | 1.86 | — | — | — | — | — | — | — | — |
| openai-community/gpt2 [max_new_tokens=512, seq_len=512] | 16 | 2.65 | — | — | — | — | — | — | — | — |
| openai-community/gpt2 [max_new_tokens=512, seq_len=512] | 32 | 2.90 | — | — | — | — | — | — | — | — |
| openai-community/gpt2 [max_new_tokens=512, seq_len=512] | 64 | 3.00 | — | — | — | — | — | — | — | — |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=128] | 1 | 0.51 | — | — | — | — | — | — | +30.4% | — |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=128] | 8 | 3.89 | — | — | — | — | — | — | +8.5% | — |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=128] | 16 | 7.65 | — | — | — | — | — | — | -20.7% | — |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=128] | 32 | 12.76 | — | — | — | — | — | — | -21.7% | — |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=128] | 64 | 14.57 | — | — | — | — | — | — | -12.8% | — |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=128] | 128 | 15.72 | — | — | — | — | — | — | -13.2% | — |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=256] | 1 | 0.53 | — | — | — | — | — | — | +26.9% | — |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=256] | 8 | 3.98 | — | — | — | — | — | — | -10.7% | — |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=256] | 16 | 7.25 | — | — | — | — | — | — | -29.8% | — |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=256] | 32 | 8.73 | 8.72 | — | 8.71 | 0.999 | 0.999 | — | -20.7% | 0.998 |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=256] | 64 | 9.41 | — | — | — | — | — | — | -15.8% | — |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=256] | 128 | 9.76 | — | — | — | — | — | — | -15.4% | — |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=512] | 1 | 0.51 | — | — | — | — | — | — | — | — |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=512] | 8 | 3.64 | — | — | — | — | — | — | — | — |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=512] | 16 | 4.78 | — | — | — | — | — | — | — | — |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=512] | 32 | 5.27 | — | — | — | — | — | — | — | — |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=512] | 64 | 5.44 | — | — | — | — | — | — | — | — |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=128] | 1 | 0.26 | — | — | — | — | — | — | +28.0% | — |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=128] | 8 | 1.98 | — | — | — | — | — | — | -1.3% | — |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=128] | 16 | 3.91 | — | — | — | — | — | — | -27.8% | — |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=128] | 32 | 5.51 | — | — | — | — | — | — | -23.3% | — |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=128] | 64 | 6.09 | — | — | — | — | — | — | -16.6% | — |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=128] | 128 | 6.46 | — | — | — | — | — | — | -16.8% | — |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=256] | 1 | 0.26 | — | — | — | — | — | — | +30.8% | — |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=256] | 8 | 1.94 | — | — | — | — | — | — | -13.5% | — |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=256] | 16 | 3.41 | — | — | — | — | — | — | -29.0% | — |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=256] | 32 | 4.01 | — | — | — | — | — | — | -22.1% | — |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=256] | 64 | 4.27 | — | — | — | — | — | — | -18.3% | — |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=256] | 128 | 4.40 | — | — | — | — | — | — | -17.8% | — |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=512] | 1 | 0.27 | — | — | — | — | — | — | — | — |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=512] | 8 | 1.89 | — | — | — | — | — | — | — | — |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=512] | 16 | 2.34 | — | — | — | — | — | — | — | — |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=512] | 32 | 2.56 | — | — | — | — | — | — | — | — |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=512] | 64 | 2.64 | — | — | — | — | — | — | — | — |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=128] | 1 | 0.13 | — | — | — | — | — | — | — | — |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=128] | 8 | 1.02 | — | — | — | — | — | — | — | — |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=128] | 16 | 1.68 | — | — | — | — | — | — | — | — |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=128] | 32 | 2.07 | — | — | — | — | — | — | — | — |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=128] | 64 | 2.21 | — | — | — | — | — | — | — | — |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=256] | 1 | 0.13 | — | — | — | — | — | — | — | — |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=256] | 8 | 0.98 | — | — | — | — | — | — | — | — |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=256] | 16 | 1.43 | — | — | — | — | — | — | — | — |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=256] | 32 | 1.62 | — | — | — | — | — | — | — | — |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=256] | 64 | 1.69 | — | — | — | — | — | — | — | — |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=512] | 1 | 0.13 | — | — | — | — | — | — | — | — |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=512] | 8 | 0.86 | — | — | — | — | — | — | — | — |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=512] | 16 | 1.04 | — | — | — | — | — | — | — | — |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=512] | 32 | 1.12 | — | — | — | — | — | — | — | — |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=512] | 64 | 1.15 | — | — | — | — | — | — | — | — |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=128] | 1 | 0.27 | — | — | — | — | — | — | +5.0% | — |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=128] | 8 | 2.04 | — | — | — | — | — | — | -9.4% | — |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=128] | 16 | 3.23 | — | — | — | — | — | — | -2.4% | — |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=128] | 32 | 4.04 | — | — | — | — | — | — | +3.6% | — |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=128] | 64 | 4.66 | — | — | — | — | — | — | -2.6% | — |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=256] | 1 | 0.26 | — | — | — | — | — | — | +8.2% | — |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=256] | 8 | 1.80 | — | — | — | — | — | — | -11.2% | — |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=256] | 16 | 2.35 | — | — | — | — | — | — | -4.8% | — |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=256] | 32 | 2.73 | 2.72 | — | 2.72 | 0.999 | 1.000 | — | -3.7% | 0.999 |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=512] | 1 | 0.27 | — | — | — | — | — | — | — | — |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=512] | 8 | 1.26 | — | — | — | — | — | — | — | — |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=512] | 16 | 1.50 | — | — | — | — | — | — | — | — |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=128] | 1 | 0.13 | — | — | — | — | — | — | +4.7% | — |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=128] | 8 | 1.00 | — | — | — | — | — | — | -13.1% | — |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=128] | 16 | 1.44 | — | — | — | — | — | — | -6.5% | — |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=128] | 32 | 1.74 | — | — | — | — | — | — | -3.5% | — |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=256] | 1 | 0.13 | — | — | — | — | — | — | +7.0% | — |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=256] | 8 | 0.86 | — | — | — | — | — | — | -10.9% | — |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=256] | 16 | 1.10 | — | — | — | — | — | — | -8.1% | — |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=256] | 32 | 1.26 | — | — | — | — | — | — | -8.0% | — |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=512] | 1 | 0.13 | — | — | — | — | — | — | — | — |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=512] | 8 | 0.63 | — | — | — | — | — | — | — | — |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=512] | 16 | 0.74 | — | — | — | — | — | — | — | — |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=128] | 1 | 0.07 | — | — | — | — | — | — | — | — |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=128] | 8 | 0.43 | — | — | — | — | — | — | — | — |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=128] | 16 | 0.57 | — | — | — | — | — | — | — | — |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=256] | 1 | 0.07 | — | — | — | — | — | — | — | — |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=256] | 8 | 0.37 | — | — | — | — | — | — | — | — |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=256] | 16 | 0.46 | — | — | — | — | — | — | — | — |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=512] | 1 | 0.07 | — | — | — | — | — | — | — | — |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=512] | 8 | 0.29 | — | — | — | — | — | — | — | — |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=512] | 16 | 0.33 | — | — | — | — | — | — | — | — |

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
  - google-t5/t5-3b batch=1: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - google-t5/t5-3b batch=8: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - google-t5/t5-3b batch=16: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - google-t5/t5-3b batch=32: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - google-t5/t5-3b batch=1: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - google-t5/t5-3b batch=8: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - google-t5/t5-3b batch=16: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - google-t5/t5-3b batch=1: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - google-t5/t5-3b batch=8: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - google-t5/t5-3b batch=16: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - google-t5/t5-3b batch=1: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - google-t5/t5-3b batch=8: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - google-t5/t5-3b batch=16: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - google-t5/t5-3b batch=1: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - google-t5/t5-3b batch=8: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - google-t5/t5-3b batch=16: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - google-t5/t5-3b batch=1: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - google-t5/t5-3b batch=8: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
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
  - openai-community/gpt2-xl batch=1: Generate prediction succeeded, but this architecture has not been validated against measured runtime.
  - openai-community/gpt2-xl batch=1: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - openai-community/gpt2-xl batch=8: Generate prediction succeeded, but this architecture has not been validated against measured runtime.
  - openai-community/gpt2-xl batch=8: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - openai-community/gpt2-xl batch=16: Generate prediction succeeded, but this architecture has not been validated against measured runtime.
  - openai-community/gpt2-xl batch=16: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
  - openai-community/gpt2-xl batch=32: Generate prediction succeeded, but this architecture has not been validated against measured runtime.
  - openai-community/gpt2-xl batch=32: Generate P90 is a diagnostic value from the existing per-operation P90 models (Generate host time uses the median host model); its 90% coverage has not been validated.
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
  - openai-community/gpt2-xl batch=1: Generate graph extraction failed; only Prefill latency is predicted (Decode and max_new_tokens are not reflected).
  - openai-community/gpt2-xl batch=1: decoder_llm predicts prompt processing plus an LM head over only the final hidden-state position; autoregressive decode repetition is not included
  - openai-community/gpt2-xl batch=8: Generate graph extraction failed; only Prefill latency is predicted (Decode and max_new_tokens are not reflected).
  - openai-community/gpt2-xl batch=8: decoder_llm predicts prompt processing plus an LM head over only the final hidden-state position; autoregressive decode repetition is not included
  - openai-community/gpt2-xl batch=16: Generate graph extraction failed; only Prefill latency is predicted (Decode and max_new_tokens are not reflected).
  - openai-community/gpt2-xl batch=16: decoder_llm predicts prompt processing plus an LM head over only the final hidden-state position; autoregressive decode repetition is not included
  - openai-community/gpt2-xl batch=1: Generate graph extraction failed; only Prefill latency is predicted (Decode and max_new_tokens are not reflected).
  - openai-community/gpt2-xl batch=1: decoder_llm predicts prompt processing plus an LM head over only the final hidden-state position; autoregressive decode repetition is not included
  - openai-community/gpt2-xl batch=8: Generate graph extraction failed; only Prefill latency is predicted (Decode and max_new_tokens are not reflected).
  - openai-community/gpt2-xl batch=8: decoder_llm predicts prompt processing plus an LM head over only the final hidden-state position; autoregressive decode repetition is not included
  - openai-community/gpt2-xl batch=16: Generate graph extraction failed; only Prefill latency is predicted (Decode and max_new_tokens are not reflected).
  - openai-community/gpt2-xl batch=16: decoder_llm predicts prompt processing plus an LM head over only the final hidden-state position; autoregressive decode repetition is not included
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
  - Qwen/Qwen2-1.5B batch=128: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - Qwen/Qwen2-1.5B batch=128: clock_skew:wall_lt_gpu_span_ms=1.413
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
  - Qwen/Qwen2-1.5B batch=128: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - Qwen/Qwen2-1.5B batch=128: clock_skew:wall_lt_gpu_span_ms=1.824
  - Qwen/Qwen2-1.5B batch=1: burn_in_shared_with_previous_run
  - Qwen/Qwen2-1.5B batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - Qwen/Qwen2-1.5B batch=8: burn_in_shared_with_previous_run
  - Qwen/Qwen2-1.5B batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - Qwen/Qwen2-1.5B batch=16: burn_in_shared_with_previous_run
  - Qwen/Qwen2-1.5B batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - Qwen/Qwen2-1.5B batch=32: burn_in_shared_with_previous_run
  - Qwen/Qwen2-1.5B batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - Qwen/Qwen2-1.5B batch=64: burn_in_timeout: not at equilibrium after 600s (temp_range=NoneC); proceeding (M3)
  - Qwen/Qwen2-1.5B batch=64: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - Qwen/Qwen2-1.5B batch=64: clock_skew:wall_lt_gpu_span_ms=1.367
  - Qwen/Qwen2-1.5B batch=128: burn_in_timeout: not at equilibrium after 600s (temp_range=NoneC); proceeding (M3)
  - Qwen/Qwen2-1.5B batch=128: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - Qwen/Qwen2-1.5B batch=128: clock_skew:wall_lt_gpu_span_ms=2.620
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
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=128: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=128: clock_skew:wall_lt_gpu_span_ms=1.437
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
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=128: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=128: clock_skew:wall_lt_gpu_span_ms=1.881
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=1: burn_in_shared_with_previous_run
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=8: burn_in_shared_with_previous_run
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=16: burn_in_shared_with_previous_run
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=32: burn_in_shared_with_previous_run
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=64: burn_in_timeout: not at equilibrium after 600s (temp_range=NoneC); proceeding (M3)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=64: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=64: clock_skew:wall_lt_gpu_span_ms=1.394
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=128: burn_in_timeout: not at equilibrium after 600s (temp_range=NoneC); proceeding (M3)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=128: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - TinyLlama/TinyLlama-1.1B-Chat-v1.0 batch=128: clock_skew:wall_lt_gpu_span_ms=2.732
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
  - google-t5/t5-3b batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-3b batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-3b batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-3b batch=32: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-3b batch=1: burn_in_shared_with_previous_run
  - google-t5/t5-3b batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-3b batch=8: burn_in_shared_with_previous_run
  - google-t5/t5-3b batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-3b batch=16: burn_in_shared_with_previous_run
  - google-t5/t5-3b batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-3b batch=1: burn_in_shared_with_previous_run
  - google-t5/t5-3b batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-3b batch=8: burn_in_shared_with_previous_run
  - google-t5/t5-3b batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-3b batch=16: burn_in_shared_with_previous_run
  - google-t5/t5-3b batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-3b batch=1: burn_in_shared_with_previous_run
  - google-t5/t5-3b batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-3b batch=8: burn_in_shared_with_previous_run
  - google-t5/t5-3b batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-3b batch=16: burn_in_shared_with_previous_run
  - google-t5/t5-3b batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-3b batch=1: burn_in_shared_with_previous_run
  - google-t5/t5-3b batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-3b batch=8: burn_in_shared_with_previous_run
  - google-t5/t5-3b batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-3b batch=16: burn_in_shared_with_previous_run
  - google-t5/t5-3b batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-3b batch=1: burn_in_shared_with_previous_run
  - google-t5/t5-3b batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - google-t5/t5-3b batch=8: burn_in_shared_with_previous_run
  - google-t5/t5-3b batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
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
  - openai-community/gpt2-xl batch=1: burn_in_shared_with_previous_run
  - openai-community/gpt2-xl batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-xl batch=8: burn_in_shared_with_previous_run
  - openai-community/gpt2-xl batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-xl batch=16: burn_in_shared_with_previous_run
  - openai-community/gpt2-xl batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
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
  - openai-community/gpt2-xl batch=1: burn_in_shared_with_previous_run
  - openai-community/gpt2-xl batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-xl batch=8: burn_in_shared_with_previous_run
  - openai-community/gpt2-xl batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-xl batch=16: burn_in_shared_with_previous_run
  - openai-community/gpt2-xl batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-xl batch=1: burn_in_shared_with_previous_run
  - openai-community/gpt2-xl batch=1: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-xl batch=8: burn_in_shared_with_previous_run
  - openai-community/gpt2-xl batch=8: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
  - openai-community/gpt2-xl batch=16: burn_in_shared_with_previous_run
  - openai-community/gpt2-xl batch=16: py_warning:UserWarning:iters=3 < 20: p90 is statistically unstable (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)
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
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=128] | 1 | single | 4705.6 | 4138.1 | +13.7% | 44.3/33.3 | +32.9% | 4661.3/4104.4 | +13.6% | +13.6% | -12.1% |  |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=128] | 8 | single | 5175.3 | 4390.4 | +17.9% | 160.1/119.6 | +33.9% | 5015.2/4270.1 | +17.4% | +17.4% | -15.2% |  |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=128] | 16 | single | 5817.5 | 4483.5 | +29.8% | 310.1/233.8 | +32.6% | 5507.4/4249.2 | +29.6% | +29.6% | -22.9% |  |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=128] | 32 | single | 7036.2 | 5257.6 | +33.8% | 615.1/456.5 | +34.7% | 6421.1/4800.6 | +33.8% | +33.8% | -25.3% |  |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=128] | 64 | single | 9192.5 | 7807.5 | +17.7% | 1224.0/921.0 | +32.9% | 7968.4/6886.9 | +15.7% | +15.7% | -15.1% |  |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=128] | 128 | single | 13502.5 | 13224.7 | +2.1% | 2469.7/2059.4 | +19.9% | 11032.8/11164.9 | -1.2% | -1.2% | -2.1% |  |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=256] | 1 | single | 4696.9 | 4100.7 | +14.5% | 55.1/35.1 | +56.8% | 4641.8/4065.2 | +14.2% | +14.2% | -12.7% |  |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=256] | 8 | single | 5544.7 | 4448.7 | +24.6% | 321.5/238.3 | +34.9% | 5223.2/4206.7 | +24.2% | +24.2% | -19.8% |  |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=256] | 16 | single | 6671.9 | 4712.6 | +41.6% | 634.2/459.7 | +37.9% | 6037.7/4252.5 | +42.0% | +42.0% | -29.4% |  |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=256] | 32 | steady | 8681.3 | 6825.6 | +27.2% | 1262.5/925.7 | +36.4% | 7418.7/5899.4 | +25.8% | +25.8% | -21.4% |  |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=256] | 64 | single | 12227.1 | 11192.0 | +9.2% | 2550.1/2075.8 | +22.8% | 9677.0/9117.2 | +6.1% | +6.1% | -8.5% |  |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=256] | 128 | single | 19341.4 | 19988.4 | -3.2% | 5048.8/4260.6 | +18.5% | 14292.5/15727.3 | -9.1% | -9.1% | +3.3% |  |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=512] | 1 | single | 4714.4 | 4140.8 | +13.9% | 96.6/59.3 | +63.0% | 4617.7/4080.7 | +13.2% | +13.2% | -12.2% |  |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=512] | 8 | single | 6328.1 | 4672.1 | +35.4% | 672.0/464.5 | +44.7% | 5656.1/4205.4 | +34.5% | +34.5% | -26.2% |  |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=512] | 16 | single | 8372.2 | 6107.7 | +37.1% | 1329.4/938.0 | +41.7% | 7042.8/5168.7 | +36.3% | +36.3% | -27.0% |  |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=512] | 32 | single | 12011.3 | 10137.8 | +18.5% | 2685.0/2096.0 | +28.1% | 9326.3/8037.6 | +16.0% | +16.0% | -15.6% |  |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=512] | 64 | single | 18378.9 | 17795.6 | +3.3% | 5334.3/4310.3 | +23.8% | 13044.5/13486.8 | -3.3% | -3.3% | -3.2% |  |
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=512] | 128 | single | 31369.1 | 32631.2 | -3.9% | 10651.0/8007.7 | +33.0% | 20717.9/24637.0 | -15.9% | -15.9% | +4.0% |  |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=128] | 1 | single | 9384.1 | 8284.6 | +13.3% | 44.3/33.4 | +32.9% | 9339.7/8251.0 | +13.2% | +13.2% | -11.7% |  |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=128] | 8 | single | 10438.9 | 8637.2 | +20.9% | 160.1/120.4 | +33.0% | 10278.8/8516.6 | +20.7% | +20.7% | -17.3% |  |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=128] | 16 | single | 11900.8 | 8777.2 | +35.6% | 310.1/233.8 | +32.7% | 11590.6/8543.6 | +35.7% | +35.7% | -26.2% |  |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=128] | 32 | single | 14509.5 | 11205.9 | +29.5% | 615.1/457.5 | +34.4% | 13894.3/10747.9 | +29.3% | +29.3% | -22.8% |  |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=128] | 64 | single | 18939.0 | 16991.0 | +11.5% | 1224.0/920.7 | +32.9% | 17714.9/16071.0 | +10.2% | +10.2% | -10.3% |  |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=128] | 128 | single | 27894.8 | 29056.7 | -4.0% | 2469.7/2057.4 | +20.0% | 25425.1/26998.1 | -5.8% | -5.8% | +4.2% |  |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=256] | 1 | single | 9355.8 | 8249.9 | +13.4% | 55.1/35.1 | +56.9% | 9300.7/8214.6 | +13.2% | +13.2% | -11.8% |  |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=256] | 8 | single | 11018.0 | 8712.7 | +26.5% | 321.5/236.7 | +35.9% | 10696.4/8472.2 | +26.3% | +26.3% | -20.9% |  |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=256] | 16 | single | 13289.6 | 9426.4 | +41.0% | 634.2/458.6 | +38.3% | 12655.4/8967.4 | +41.1% | +41.1% | -29.1% |  |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=256] | 32 | single | 17160.1 | 13838.7 | +24.0% | 1262.5/925.8 | +36.4% | 15897.6/12914.4 | +23.1% | +23.1% | -19.4% |  |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=256] | 64 | single | 23695.6 | 22522.9 | +5.2% | 2550.1/2061.4 | +23.7% | 21145.4/20465.2 | +3.3% | +3.3% | -4.9% |  |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=256] | 128 | single | 37019.1 | 40257.2 | -8.0% | 5048.8/4258.5 | +18.6% | 31970.2/35997.8 | -11.2% | -11.2% | +8.7% |  |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=512] | 1 | single | 9379.0 | 8302.7 | +13.0% | 96.6/59.5 | +62.3% | 9282.3/8242.8 | +12.6% | +12.6% | -11.5% |  |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=512] | 8 | single | 12271.7 | 8953.6 | +37.1% | 672.0/464.2 | +44.8% | 11599.6/8490.0 | +36.6% | +36.6% | -27.0% |  |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=512] | 16 | single | 15889.2 | 11853.4 | +34.0% | 1329.4/937.3 | +41.8% | 14559.8/10915.7 | +33.4% | +33.4% | -25.4% |  |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=512] | 32 | single | 22233.3 | 19281.9 | +15.3% | 2685.0/2085.8 | +28.7% | 19548.2/17200.4 | +13.6% | +13.6% | -13.3% |  |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=512] | 64 | single | 33140.2 | 33572.4 | -1.3% | 5334.3/4303.0 | +24.0% | 27805.8/29273.5 | -5.0% | -5.0% | +1.3% |  |
| Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=512] | 128 | single | 55330.6 | 61833.5 | -10.5% | 10651.0/7945.5 | +34.1% | 44679.4/53888.2 | -17.1% | -17.1% | +11.8% |  |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=128] | 1 | single | 18697.1 | 16509.6 | +13.3% | 44.3/33.5 | +32.2% | 18652.8/16475.8 | +13.2% | +13.2% | -11.7% |  |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=128] | 8 | single | 21611.9 | 17144.6 | +26.1% | 160.1/120.1 | +33.2% | 21451.8/17021.8 | +26.0% | +26.0% | -20.7% |  |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=128] | 16 | single | 25615.1 | 18634.7 | +37.5% | 310.1/234.5 | +32.2% | 25305.0/18400.0 | +37.5% | +37.5% | -27.3% |  |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=128] | 32 | single | 32384.9 | 26328.3 | +23.0% | 615.1/457.7 | +34.4% | 31769.8/25870.3 | +22.8% | +22.8% | -18.7% |  |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=128] | 64 | single | 43548.5 | 41956.6 | +3.8% | 1224.0/920.3 | +33.0% | 42324.4/41035.9 | +3.1% | +3.1% | -3.7% |  |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=128] | 128 | single | 66441.7 | 75240.6 | -11.7% | 2469.7/2031.4 | +21.6% | 63971.8/73210.2 | -12.6% | -12.6% | +13.2% |  |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=256] | 1 | single | 18674.4 | 16675.0 | +12.0% | 55.1/35.3 | +56.0% | 18619.3/16639.6 | +11.9% | +11.9% | -10.7% |  |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=256] | 8 | single | 22661.2 | 17480.9 | +29.6% | 321.5/235.4 | +36.6% | 22339.7/17245.2 | +29.5% | +29.5% | -22.9% |  |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=256] | 16 | single | 27903.2 | 20422.2 | +36.6% | 634.2/460.0 | +37.9% | 27269.0/19962.0 | +36.6% | +36.6% | -26.8% |  |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=256] | 32 | single | 36778.5 | 31127.4 | +18.2% | 1262.5/924.7 | +36.5% | 35516.0/30202.0 | +17.6% | +17.6% | -15.4% |  |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=256] | 64 | single | 51597.8 | 51973.9 | -0.7% | 2550.1/2073.2 | +23.0% | 49047.6/49900.9 | -1.7% | -1.7% | +0.7% |  |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=256] | 128 | single | 81849.6 | 96008.2 | -14.7% | 5048.8/4269.9 | +18.2% | 76800.7/91720.2 | -16.3% | -16.3% | +17.3% |  |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=512] | 1 | single | 18739.9 | 16504.4 | +13.5% | 96.6/59.6 | +62.2% | 18643.2/16444.6 | +13.4% | +13.4% | -11.9% |  |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=512] | 8 | single | 24890.6 | 17725.1 | +40.4% | 672.0/465.2 | +44.5% | 24218.6/17259.7 | +40.3% | +40.3% | -28.8% |  |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=512] | 16 | single | 32184.8 | 25046.3 | +28.5% | 1329.4/938.1 | +41.7% | 30855.4/24108.0 | +28.0% | +28.0% | -22.2% |  |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=512] | 32 | single | 45153.6 | 40999.6 | +10.1% | 2685.0/2087.5 | +28.6% | 42468.5/38912.0 | +9.1% | +9.1% | -9.2% |  |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=512] | 64 | single | 67524.2 | 73165.4 | -7.7% | 5334.3/4318.7 | +23.5% | 62189.8/68847.4 | -9.7% | -9.7% | +8.4% |  |
| Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=512] | 128 | single | 112531.3 | 136891.9 | -17.8% | 10651.0/8170.5 | +30.4% | 101880.1/128737.2 | -20.9% | -20.9% | +21.6% |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=128] | 1 | single | 3564.3 | 3114.4 | +14.4% | 31.7/25.3 | +25.2% | 3532.5/3088.5 | +14.4% | +14.4% | -12.6% |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=128] | 8 | single | 3977.1 | 3335.3 | +19.2% | 134.5/93.4 | +44.0% | 3842.6/3242.5 | +18.5% | +18.5% | -16.1% |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=128] | 16 | single | 4291.7 | 3436.1 | +24.9% | 259.7/179.1 | +45.0% | 4032.0/3256.0 | +23.8% | +23.8% | -19.9% |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=128] | 32 | single | 5086.9 | 4392.5 | +15.8% | 519.2/358.6 | +44.8% | 4567.7/4033.6 | +13.2% | +13.2% | -13.7% |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=128] | 64 | single | 7152.4 | 6889.8 | +3.8% | 1029.3/715.2 | +43.9% | 6123.1/6172.4 | -0.8% | -0.8% | -3.7% |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=128] | 128 | single | 10850.2 | 12241.0 | -11.4% | 2035.9/1459.2 | +39.5% | 8814.2/10778.7 | -18.2% | -18.2% | +12.8% |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=256] | 1 | single | 3515.4 | 3119.7 | +12.7% | 43.1/28.1 | +53.0% | 3472.3/3091.1 | +12.3% | +12.3% | -11.3% |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=256] | 8 | single | 4204.8 | 3447.6 | +22.0% | 281.6/181.7 | +55.0% | 3923.1/3265.5 | +20.1% | +20.1% | -18.0% |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=256] | 16 | single | 4986.9 | 3752.2 | +32.9% | 562.3/362.2 | +55.2% | 4424.5/3388.7 | +30.6% | +30.6% | -24.8% |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=256] | 32 | steady | 6497.9 | 5953.8 | +9.1% | 1110.9/719.2 | +54.5% | 5387.0/5234.6 | +2.9% | +2.9% | -8.4% |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=256] | 64 | single | 9933.1 | 10105.4 | -1.7% | 2200.0/1478.3 | +48.8% | 7733.0/8626.6 | -10.4% | -10.4% | +1.7% |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=256] | 128 | single | 16314.0 | 18751.1 | -13.0% | 4382.2/3007.7 | +45.7% | 11931.7/15743.0 | -24.2% | -24.2% | +14.9% |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=512] | 1 | single | 3554.1 | 3118.6 | +14.0% | 87.1/47.7 | +82.6% | 3467.0/3070.3 | +12.9% | +12.9% | -12.3% |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=512] | 8 | single | 4877.2 | 3581.3 | +36.2% | 643.9/367.7 | +75.1% | 4233.3/3213.1 | +31.7% | +31.7% | -26.6% |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=512] | 16 | single | 6565.3 | 5270.8 | +24.6% | 1269.5/731.9 | +73.5% | 5295.8/4538.4 | +16.7% | +16.7% | -19.7% |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=512] | 32 | single | 9517.0 | 9149.7 | +4.0% | 2511.7/1511.1 | +66.2% | 7005.2/7638.2 | -8.3% | -8.3% | -3.9% |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=512] | 64 | single | 15930.3 | 16630.2 | -4.2% | 5003.5/3112.2 | +60.8% | 10926.7/13521.1 | -19.2% | -19.2% | +4.4% |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=512] | 128 | single | 28121.7 | 31811.4 | -11.6% | 9983.2/6140.2 | +62.6% | 18138.3/25666.2 | -29.3% | -29.3% | +13.1% |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=128] | 1 | single | 7121.8 | 6212.6 | +14.6% | 31.7/25.4 | +24.6% | 7090.1/6186.7 | +14.6% | +14.6% | -12.8% |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=128] | 8 | single | 7964.5 | 6550.1 | +21.6% | 134.5/93.7 | +43.5% | 7830.0/6455.9 | +21.3% | +21.3% | -17.8% |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=128] | 16 | single | 8783.6 | 6766.9 | +29.8% | 259.7/179.6 | +44.6% | 8523.9/6586.9 | +29.4% | +29.4% | -23.0% |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=128] | 32 | single | 10513.8 | 9668.5 | +8.7% | 519.2/359.1 | +44.6% | 9994.6/9309.3 | +7.4% | +7.4% | -8.0% |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=128] | 64 | single | 14940.0 | 15546.9 | -3.9% | 1029.3/714.6 | +44.0% | 13910.7/14832.4 | -6.2% | -6.2% | +4.1% |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=128] | 128 | single | 22863.7 | 28080.7 | -18.6% | 2035.9/1459.2 | +39.5% | 20827.7/26620.6 | -21.8% | -21.8% | +22.8% |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=256] | 1 | single | 7012.3 | 6218.2 | +12.8% | 43.1/28.3 | +51.9% | 6969.3/6189.6 | +12.6% | +12.6% | -11.3% |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=256] | 8 | single | 8295.6 | 6612.8 | +25.4% | 281.6/181.2 | +55.5% | 8013.9/6430.4 | +24.6% | +24.6% | -20.3% |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=256] | 16 | single | 9896.9 | 7704.5 | +28.5% | 562.3/363.0 | +54.9% | 9334.6/7340.0 | +27.2% | +27.2% | -22.2% |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=256] | 32 | single | 12750.3 | 12443.3 | +2.5% | 1110.9/718.3 | +54.7% | 11639.3/11721.6 | -0.7% | -0.7% | -2.4% |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=256] | 64 | single | 19343.3 | 21274.6 | -9.1% | 2200.0/1475.5 | +49.1% | 17143.2/19795.6 | -13.4% | -13.4% | +10.0% |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=256] | 128 | single | 31469.5 | 39655.9 | -20.6% | 4382.2/3016.1 | +45.3% | 27087.2/36639.7 | -26.1% | -26.1% | +26.0% |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=512] | 1 | single | 7048.1 | 6343.9 | +11.1% | 87.1/47.1 | +84.8% | 6960.9/6296.3 | +10.6% | +10.6% | -10.0% |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=512] | 8 | single | 9357.3 | 7027.8 | +33.1% | 643.9/368.5 | +74.7% | 8713.5/6658.1 | +30.9% | +30.9% | -24.9% |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=512] | 16 | single | 12299.4 | 10428.8 | +17.9% | 1269.5/732.6 | +73.3% | 11029.9/9694.8 | +13.8% | +13.8% | -15.2% |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=512] | 32 | single | 17357.1 | 18047.0 | -3.8% | 2511.7/1504.6 | +66.9% | 14845.4/16546.3 | -10.3% | -10.3% | +4.0% |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=512] | 64 | single | 28505.9 | 32691.4 | -12.8% | 5003.5/3099.4 | +61.4% | 23502.3/29602.4 | -20.6% | -20.6% | +14.7% |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=512] | 128 | single | 49474.5 | 62650.0 | -21.0% | 9983.2/6133.3 | +62.8% | 39491.0/56516.8 | -30.1% | -30.1% | +26.6% |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=128] | 1 | single | 14229.8 | 12529.4 | +13.6% | 31.7/25.8 | +22.8% | 14198.1/12503.2 | +13.6% | +13.6% | -11.9% |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=128] | 8 | single | 16332.6 | 13194.7 | +23.8% | 134.5/94.2 | +42.8% | 16198.1/13100.2 | +23.6% | +23.6% | -19.2% |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=128] | 16 | single | 19041.2 | 15367.0 | +23.9% | 259.7/178.5 | +45.4% | 18781.6/15188.3 | +23.7% | +23.7% | -19.3% |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=128] | 32 | single | 23825.4 | 23868.0 | -0.2% | 519.2/359.7 | +44.3% | 23306.2/23508.1 | -0.9% | -0.9% | +0.2% |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=128] | 64 | single | 35357.0 | 40419.7 | -12.5% | 1029.3/714.7 | +44.0% | 34327.7/39709.8 | -13.6% | -13.6% | +14.3% |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=128] | 128 | single | 56288.5 | 76585.7 | -26.5% | 2035.9/1471.3 | +38.4% | 54252.4/75118.3 | -27.8% | -27.8% | +36.1% |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=256] | 1 | single | 14002.9 | 12382.0 | +13.1% | 43.1/28.7 | +50.1% | 13959.8/12353.4 | +13.0% | +13.0% | -11.6% |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=256] | 8 | single | 17041.5 | 13227.4 | +28.8% | 281.6/180.8 | +55.8% | 16759.9/13045.5 | +28.5% | +28.5% | -22.4% |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=256] | 16 | single | 20966.9 | 17434.0 | +20.3% | 562.3/363.6 | +54.7% | 20404.6/17070.5 | +19.5% | +19.5% | -16.8% |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=256] | 32 | single | 27647.7 | 29103.1 | -5.0% | 1110.9/720.3 | +54.2% | 26536.8/28381.3 | -6.5% | -6.5% | +5.3% |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=256] | 64 | single | 42925.5 | 51079.8 | -16.0% | 2200.0/1480.0 | +48.7% | 40725.5/49599.9 | -17.9% | -17.9% | +19.0% |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=256] | 128 | single | 71091.4 | 98796.3 | -28.0% | 4382.2/3048.9 | +43.7% | 66709.1/95748.7 | -30.3% | -30.3% | +39.0% |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=512] | 1 | single | 14035.2 | 12344.3 | +13.7% | 87.1/48.0 | +81.3% | 13948.0/12295.9 | +13.4% | +13.4% | -12.0% |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=512] | 8 | single | 18961.0 | 14864.5 | +27.6% | 643.9/369.8 | +74.1% | 18317.1/14494.3 | +26.4% | +26.4% | -21.6% |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=512] | 16 | single | 24962.1 | 22619.6 | +10.4% | 1269.5/735.9 | +72.5% | 23692.6/21884.6 | +8.3% | +8.3% | -9.4% |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=512] | 32 | single | 35385.6 | 39612.2 | -10.7% | 2511.7/1513.3 | +66.0% | 32873.8/38098.8 | -13.7% | -13.7% | +11.9% |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=512] | 64 | single | 58364.1 | 73955.5 | -21.1% | 5003.5/3097.1 | +61.6% | 53360.5/70858.7 | -24.7% | -24.7% | +26.7% |  |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=512] | 128 | single | 101430.9 | 142957.7 | -29.0% | 9983.2/6307.8 | +58.3% | 91447.4/136643.6 | -33.1% | -33.1% | +40.9% |  |
| facebook/opt-125m [max_new_tokens=128, seq_len=128] | 1 | single | 1098.7 | 1219.8 | -9.9% | 9.4/12.3 | -23.7% | 1089.4/1207.0 | -9.7% | -9.7% | +11.0% |  |
| facebook/opt-125m [max_new_tokens=128, seq_len=128] | 8 | single | 1185.7 | 1253.8 | -5.4% | 18.7/16.1 | +16.3% | 1167.0/1237.1 | -5.7% | -5.7% | +5.7% |  |
| facebook/opt-125m [max_new_tokens=128, seq_len=128] | 16 | single | 1341.5 | 1305.7 | +2.7% | 33.1/28.9 | +14.7% | 1308.4/1276.3 | +2.5% | +2.5% | -2.7% |  |
| facebook/opt-125m [max_new_tokens=128, seq_len=128] | 32 | single | 1764.0 | 1526.2 | +15.6% | 62.1/53.4 | +16.3% | 1701.8/1472.3 | +15.6% | +15.6% | -13.5% |  |
| facebook/opt-125m [max_new_tokens=128, seq_len=128] | 64 | single | 2679.5 | 2025.7 | +32.3% | 120.4/113.5 | +6.1% | 2559.0/1911.7 | +33.9% | +33.9% | -24.4% |  |
| facebook/opt-125m [max_new_tokens=128, seq_len=128] | 128 | single | 4331.4 | 3110.0 | +39.3% | 233.2/231.9 | +0.6% | 4098.1/2877.0 | +42.4% | +42.4% | -28.2% |  |
| facebook/opt-125m [max_new_tokens=128, seq_len=256] | 1 | single | 1100.1 | 1200.9 | -8.4% | 9.5/12.2 | -22.1% | 1090.6/1188.3 | -8.2% | -8.2% | +9.2% |  |
| facebook/opt-125m [max_new_tokens=128, seq_len=256] | 8 | single | 1315.8 | 1254.3 | +4.9% | 37.4/33.1 | +13.1% | 1278.4/1220.7 | +4.7% | +4.7% | -4.7% |  |
| facebook/opt-125m [max_new_tokens=128, seq_len=256] | 16 | single | 1680.2 | 1439.0 | +16.8% | 71.0/62.5 | +13.5% | 1609.2/1374.9 | +17.0% | +17.0% | -14.4% |  |
| facebook/opt-125m [max_new_tokens=128, seq_len=256] | 32 | steady | 2393.4 | 1887.2 | +26.8% | 137.3/131.3 | +4.6% | 2256.0/1755.4 | +28.5% | +28.5% | -21.2% |  |
| facebook/opt-125m [max_new_tokens=128, seq_len=256] | 64 | single | 3837.1 | 2746.5 | +39.7% | 270.3/266.0 | +1.6% | 3566.7/2480.9 | +43.8% | +43.8% | -28.4% |  |
| facebook/opt-125m [max_new_tokens=128, seq_len=256] | 128 | single | 6661.1 | 4669.1 | +42.7% | 533.8/543.1 | -1.7% | 6127.2/4126.0 | +48.5% | +48.5% | -29.9% |  |
| facebook/opt-125m [max_new_tokens=128, seq_len=512] | 1 | single | 1111.2 | 1211.0 | -8.2% | 16.8/13.6 | +23.8% | 1094.4/1197.0 | -8.6% | -8.6% | +9.0% |  |
| facebook/opt-125m [max_new_tokens=128, seq_len=512] | 8 | single | 1604.2 | 1452.7 | +10.4% | 87.9/82.9 | +6.0% | 1516.3/1369.6 | +10.7% | +10.7% | -9.4% |  |
| facebook/opt-125m [max_new_tokens=128, seq_len=512] | 16 | single | 2362.2 | 1859.2 | +27.1% | 170.9/169.0 | +1.1% | 2191.3/1689.8 | +29.7% | +29.7% | -21.3% |  |
| facebook/opt-125m [max_new_tokens=128, seq_len=512] | 32 | single | 3686.4 | 2650.2 | +39.1% | 337.6/339.4 | -0.5% | 3348.8/2310.2 | +45.0% | +45.0% | -28.1% |  |
| facebook/opt-125m [max_new_tokens=128, seq_len=512] | 64 | single | 6273.8 | 4397.0 | +42.7% | 671.8/694.9 | -3.3% | 5601.9/3701.6 | +51.3% | +51.3% | -29.9% |  |
| facebook/opt-125m [max_new_tokens=256, seq_len=128] | 1 | single | 2197.8 | 2421.2 | -9.2% | 9.4/12.4 | -24.6% | 2188.4/2408.3 | -9.1% | -9.1% | +10.2% |  |
| facebook/opt-125m [max_new_tokens=256, seq_len=128] | 8 | single | 2473.7 | 2516.5 | -1.7% | 18.7/16.2 | +15.5% | 2455.0/2499.8 | -1.8% | -1.8% | +1.7% |  |
| facebook/opt-125m [max_new_tokens=256, seq_len=128] | 16 | single | 2963.2 | 2721.2 | +8.9% | 33.1/28.9 | +14.3% | 2930.1/2691.8 | +8.9% | +8.9% | -8.2% |  |
| facebook/opt-125m [max_new_tokens=256, seq_len=128] | 32 | single | 4035.9 | 3253.8 | +24.0% | 62.1/53.6 | +16.0% | 3973.7/3199.9 | +24.2% | +24.2% | -19.4% |  |
| facebook/opt-125m [max_new_tokens=256, seq_len=128] | 64 | single | 6271.6 | 4534.2 | +38.3% | 120.4/114.9 | +4.8% | 6151.1/4418.7 | +39.2% | +39.2% | -27.7% |  |
| facebook/opt-125m [max_new_tokens=256, seq_len=128] | 128 | single | 10499.4 | 7245.9 | +44.9% | 233.2/232.1 | +0.5% | 10266.1/7012.8 | +46.4% | +46.4% | -31.0% |  |
| facebook/opt-125m [max_new_tokens=256, seq_len=256] | 1 | single | 2200.4 | 2435.6 | -9.7% | 9.5/12.3 | -23.2% | 2190.9/2422.7 | -9.6% | -9.6% | +10.7% |  |
| facebook/opt-125m [max_new_tokens=256, seq_len=256] | 8 | single | 2716.0 | 2559.0 | +6.1% | 37.4/33.3 | +12.3% | 2678.6/2525.2 | +6.1% | +6.1% | -5.8% |  |
| facebook/opt-125m [max_new_tokens=256, seq_len=256] | 16 | single | 3604.4 | 3012.6 | +19.6% | 71.0/62.7 | +13.3% | 3533.4/2949.6 | +19.8% | +19.8% | -16.4% |  |
| facebook/opt-125m [max_new_tokens=256, seq_len=256] | 32 | single | 5223.7 | 3915.4 | +33.4% | 137.3/131.6 | +4.4% | 5086.3/3781.4 | +34.5% | +34.5% | -25.0% |  |
| facebook/opt-125m [max_new_tokens=256, seq_len=256] | 64 | single | 8445.2 | 5885.5 | +43.5% | 270.3/266.0 | +1.6% | 8174.8/5619.0 | +45.5% | +45.5% | -30.3% |  |
| facebook/opt-125m [max_new_tokens=256, seq_len=256] | 128 | single | 14874.2 | 10247.5 | +45.1% | 533.8/543.5 | -1.8% | 14340.3/9707.2 | +47.7% | +47.7% | -31.1% |  |
| facebook/opt-125m [max_new_tokens=256, seq_len=512] | 1 | single | 2219.0 | 2444.6 | -9.2% | 16.8/13.7 | +22.4% | 2202.2/2430.3 | -9.4% | -9.4% | +10.2% |  |
| facebook/opt-125m [max_new_tokens=256, seq_len=512] | 8 | single | 3275.3 | 2879.2 | +13.8% | 87.9/83.5 | +5.2% | 3187.4/2794.5 | +14.1% | +14.1% | -12.1% |  |
| facebook/opt-125m [max_new_tokens=256, seq_len=512] | 16 | single | 4832.4 | 3649.5 | +32.4% | 170.9/169.5 | +0.9% | 4661.4/3479.5 | +34.0% | +34.0% | -24.5% |  |
| facebook/opt-125m [max_new_tokens=256, seq_len=512] | 32 | single | 7585.7 | 5287.8 | +43.5% | 337.6/339.6 | -0.6% | 7248.1/4947.6 | +46.5% | +46.5% | -30.3% |  |
| facebook/opt-125m [max_new_tokens=256, seq_len=512] | 64 | single | 12966.9 | 8796.3 | +47.4% | 671.8/694.9 | -3.3% | 12295.0/8101.6 | +51.8% | +51.8% | -32.2% |  |
| facebook/opt-125m [max_new_tokens=512, seq_len=128] | 1 | single | 4401.2 | 4947.7 | -11.0% | 9.4/12.7 | -26.4% | 4391.8/4934.6 | -11.0% | -11.0% | +12.4% |  |
| facebook/opt-125m [max_new_tokens=512, seq_len=128] | 8 | single | 5401.5 | 5152.1 | +4.8% | 18.7/16.5 | +13.4% | 5382.8/5135.2 | +4.8% | +4.8% | -4.6% |  |
| facebook/opt-125m [max_new_tokens=512, seq_len=128] | 16 | single | 7098.5 | 5864.2 | +21.0% | 33.1/29.2 | +13.3% | 7065.4/5834.3 | +21.1% | +21.1% | -17.4% |  |
| facebook/opt-125m [max_new_tokens=512, seq_len=128] | 32 | single | 10240.2 | 7675.8 | +33.4% | 62.1/53.5 | +16.1% | 10178.1/7621.8 | +33.5% | +33.5% | -25.0% |  |
| facebook/opt-125m [max_new_tokens=512, seq_len=128] | 64 | single | 16522.9 | 11424.0 | +44.6% | 120.4/115.8 | +4.0% | 16402.4/11307.9 | +45.1% | +45.1% | -30.9% |  |
| facebook/opt-125m [max_new_tokens=512, seq_len=128] | 128 | single | 28977.5 | 19943.3 | +45.3% | 233.2/231.6 | +0.7% | 28744.2/19712.0 | +45.8% | +45.8% | -31.2% |  |
| facebook/opt-125m [max_new_tokens=512, seq_len=256] | 1 | single | 4411.7 | 4827.1 | -8.6% | 9.5/12.6 | -24.7% | 4402.2/4814.0 | -8.6% | -8.6% | +9.4% |  |
| facebook/opt-125m [max_new_tokens=512, seq_len=256] | 8 | single | 5914.8 | 5368.1 | +10.2% | 37.4/33.7 | +11.1% | 5877.4/5333.9 | +10.2% | +10.2% | -9.2% |  |
| facebook/opt-125m [max_new_tokens=512, seq_len=256] | 16 | single | 8282.5 | 6463.6 | +28.1% | 71.0/63.7 | +11.5% | 8211.4/6399.3 | +28.3% | +28.3% | -22.0% |  |
| facebook/opt-125m [max_new_tokens=512, seq_len=256] | 32 | single | 12496.2 | 8789.8 | +42.2% | 137.3/133.3 | +3.0% | 12358.8/8655.8 | +42.8% | +42.8% | -29.7% |  |
| facebook/opt-125m [max_new_tokens=512, seq_len=256] | 64 | single | 20780.2 | 13981.8 | +48.6% | 270.3/266.7 | +1.4% | 20509.8/13713.6 | +49.6% | +49.6% | -32.7% |  |
| facebook/opt-125m [max_new_tokens=512, seq_len=256] | 128 | single | 37458.6 | 25988.7 | +44.1% | 533.8/546.0 | -2.2% | 36924.6/25442.5 | +45.1% | +45.1% | -30.6% |  |
| facebook/opt-125m [max_new_tokens=512, seq_len=512] | 1 | single | 4449.1 | 4808.7 | -7.5% | 16.8/14.0 | +19.6% | 4432.3/4794.3 | -7.6% | -7.6% | +8.1% |  |
| facebook/opt-125m [max_new_tokens=512, seq_len=512] | 8 | single | 7048.3 | 5968.8 | +18.1% | 87.9/83.8 | +4.9% | 6960.4/5884.5 | +18.3% | +18.3% | -15.3% |  |
| facebook/opt-125m [max_new_tokens=512, seq_len=512] | 16 | single | 10560.8 | 7720.7 | +36.8% | 170.9/170.4 | +0.3% | 10389.8/7549.5 | +37.6% | +37.6% | -26.9% |  |
| facebook/opt-125m [max_new_tokens=512, seq_len=512] | 32 | single | 16963.0 | 11499.6 | +47.5% | 337.6/341.9 | -1.3% | 16625.3/11157.3 | +49.0% | +49.0% | -32.2% |  |
| facebook/opt-125m [max_new_tokens=512, seq_len=512] | 64 | single | 29506.7 | 19839.1 | +48.7% | 671.8/698.7 | -3.9% | 28834.7/19140.0 | +50.7% | +50.7% | -32.8% |  |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=128] | 1 | single | 4943.3 | 5473.8 | -9.7% | 74.3/72.3 | +2.8% | 4869.1/5400.8 | -9.8% | -9.8% | +10.7% |  |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=128] | 8 | single | 6125.9 | 5803.3 | +5.6% | 195.4/168.5 | +16.0% | 5930.5/5634.4 | +5.3% | +5.3% | -5.3% |  |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=128] | 16 | single | 7276.2 | 6073.7 | +19.8% | 345.8/316.7 | +9.2% | 6930.4/5757.2 | +20.4% | +20.4% | -16.5% |  |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=128] | 32 | single | 9737.1 | 9475.8 | +2.8% | 663.5/608.3 | +9.1% | 9073.5/8868.2 | +2.3% | +2.3% | -2.7% |  |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=256] | 1 | single | 10069.5 | 11001.1 | -8.5% | 74.3/72.8 | +2.0% | 9995.3/10927.2 | -8.5% | -8.5% | +9.3% |  |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=256] | 8 | single | 13456.5 | 11752.6 | +14.5% | 195.4/169.5 | +15.3% | 13261.1/11581.8 | +14.5% | +14.5% | -12.7% |  |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=256] | 16 | single | 16776.1 | 13262.2 | +26.5% | 345.8/316.5 | +9.3% | 16430.3/12945.2 | +26.9% | +26.9% | -20.9% |  |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=256] | 32 | single | 23860.3 | 21870.9 | +9.1% | 663.5/607.6 | +9.2% | 23196.7/21264.6 | +9.1% | +9.1% | -8.3% |  |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=512] | 1 | single | 20823.7 | 22045.8 | -5.5% | 74.3/73.3 | +1.3% | 20749.4/21971.9 | -5.6% | -5.6% | +5.9% |  |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=512] | 8 | single | 32289.5 | 23676.0 | +36.4% | 195.4/170.2 | +14.8% | 32094.1/23505.0 | +36.5% | +36.5% | -26.7% |  |
| google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=512] | 16 | single | 43458.1 | 33018.9 | +31.6% | 345.8/320.0 | +8.1% | 43112.3/32697.9 | +31.9% | +31.9% | -24.0% |  |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=128] | 1 | single | 4879.1 | 5481.8 | -11.0% | 86.1/72.9 | +18.1% | 4793.0/5408.6 | -11.4% | -11.4% | +12.4% |  |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=128] | 8 | single | 6638.0 | 6134.0 | +8.2% | 375.0/362.7 | +3.4% | 6262.9/5770.5 | +8.5% | +8.5% | -7.6% |  |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=128] | 16 | single | 8327.6 | 8440.4 | -1.3% | 713.6/696.0 | +2.5% | 7614.0/7744.0 | -1.7% | -1.7% | +1.4% |  |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=128] | 32 | steady | 11597.7 | 14699.8 | -21.1% | 1410.9/1386.6 | +1.8% | 10186.8/13312.7 | -23.5% | -23.5% | +26.7% |  |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=256] | 1 | single | 9921.4 | 10825.5 | -8.4% | 86.1/72.1 | +19.4% | 9835.3/10752.8 | -8.5% | -8.5% | +9.1% |  |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=256] | 8 | single | 14310.1 | 11870.1 | +20.6% | 375.0/361.1 | +3.8% | 13935.0/11506.7 | +21.1% | +21.1% | -17.1% |  |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=256] | 16 | single | 18519.6 | 17846.8 | +3.8% | 713.6/699.6 | +2.0% | 17806.0/17143.0 | +3.9% | +3.9% | -3.6% |  |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=512] | 1 | single | 20507.8 | 22070.2 | -7.1% | 86.1/73.7 | +16.7% | 20421.8/21996.6 | -7.2% | -7.2% | +7.6% |  |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=512] | 8 | single | 33828.9 | 26376.5 | +28.3% | 375.0/362.6 | +3.4% | 33453.9/26013.6 | +28.6% | +28.6% | -22.0% |  |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=512] | 16 | single | 46588.5 | 42091.4 | +10.7% | 713.6/700.3 | +1.9% | 45874.9/41391.0 | +10.8% | +10.8% | -9.7% |  |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=128] | 1 | single | 5000.9 | 5514.4 | -9.3% | 141.0/151.8 | -7.1% | 4859.8/5361.9 | -9.4% | -9.4% | +10.3% |  |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=128] | 8 | single | 7872.2 | 8362.3 | -5.9% | 830.7/1102.1 | -24.6% | 7041.5/7259.5 | -3.0% | -3.0% | +6.2% |  |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=128] | 16 | single | 10447.6 | 14302.6 | -27.0% | 1620.6/2178.0 | -25.6% | 8826.9/12126.5 | -27.2% | -27.2% | +36.9% |  |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=256] | 1 | single | 10181.5 | 10952.7 | -7.0% | 141.0/152.0 | -7.2% | 10040.4/10800.5 | -7.0% | -7.0% | +7.6% |  |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=256] | 8 | single | 16331.4 | 16458.0 | -0.8% | 830.7/1103.1 | -24.7% | 15500.7/15355.0 | +0.9% | +0.9% | +0.8% |  |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=256] | 16 | single | 21864.6 | 28159.3 | -22.4% | 1620.6/2180.1 | -25.7% | 20243.9/25977.7 | -22.1% | -22.1% | +28.8% |  |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=512] | 1 | single | 21058.0 | 22167.1 | -5.0% | 141.0/152.1 | -7.3% | 20917.0/22014.5 | -5.0% | -5.0% | +5.3% |  |
| google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=512] | 8 | single | 37431.0 | 35201.6 | +6.3% | 830.7/1105.8 | -24.9% | 36600.3/34096.7 | +7.3% | +7.3% | -6.0% |  |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=128] | 1 | single | 2222.6 | 2899.3 | -23.3% | 26.5/38.7 | -31.5% | 2196.1/2860.1 | -23.2% | -23.2% | +30.4% |  |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=128] | 8 | single | 2282.8 | 3021.1 | -24.4% | 34.5/40.1 | -14.0% | 2248.3/2980.4 | -24.6% | -24.6% | +32.3% |  |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=128] | 16 | single | 2316.7 | 2961.2 | -21.8% | 48.7/39.9 | +22.1% | 2267.9/2920.8 | -22.4% | -22.4% | +27.8% |  |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=128] | 32 | single | 2422.2 | 3038.7 | -20.3% | 83.4/68.1 | +22.4% | 2338.8/2969.9 | -21.2% | -21.2% | +25.5% |  |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=128] | 64 | single | 2951.7 | 3126.2 | -5.6% | 152.2/133.8 | +13.8% | 2799.5/2992.0 | -6.4% | -6.4% | +5.9% |  |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=128] | 128 | single | 4078.3 | 3574.3 | +14.1% | 289.4/258.5 | +12.0% | 3788.8/3315.3 | +14.3% | +14.3% | -12.4% |  |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=256] | 1 | single | 4483.0 | 5710.7 | -21.5% | 26.5/38.5 | -31.2% | 4456.5/5671.7 | -21.4% | -21.4% | +27.4% |  |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=256] | 8 | single | 4554.9 | 5899.8 | -22.8% | 34.5/39.7 | -13.0% | 4520.4/5859.6 | -22.9% | -22.9% | +29.5% |  |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=256] | 16 | single | 4769.0 | 5985.6 | -20.3% | 48.7/40.2 | +21.3% | 4720.2/5944.3 | -20.6% | -20.6% | +25.5% |  |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=256] | 32 | single | 5109.1 | 5971.5 | -14.4% | 83.4/69.0 | +20.9% | 5025.7/5901.8 | -14.8% | -14.8% | +16.9% |  |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=256] | 64 | single | 6623.2 | 6105.7 | +8.5% | 152.2/135.6 | +12.2% | 6471.0/5969.5 | +8.4% | +8.4% | -7.8% |  |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=256] | 128 | single | 9472.6 | 8193.1 | +15.6% | 289.4/260.9 | +10.9% | 9183.1/7931.6 | +15.8% | +15.8% | -13.5% |  |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=512] | 1 | single | 9004.3 | 11635.1 | -22.6% | 26.5/39.4 | -32.8% | 8977.8/11595.3 | -22.6% | -22.6% | +29.2% |  |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=512] | 8 | single | 9134.5 | 11833.2 | -22.8% | 34.5/40.6 | -14.9% | 9100.0/11792.4 | -22.8% | -22.8% | +29.5% |  |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=512] | 16 | single | 10573.4 | 11884.7 | -11.0% | 48.7/40.3 | +21.0% | 10524.7/11844.0 | -11.1% | -11.1% | +12.4% |  |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=512] | 32 | single | 11946.6 | 12125.1 | -1.5% | 83.4/69.4 | +20.2% | 11863.2/12055.3 | -1.6% | -1.6% | +1.5% |  |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=512] | 64 | single | 16824.4 | 13601.1 | +23.7% | 152.2/135.9 | +12.0% | 16672.2/13464.7 | +23.8% | +23.8% | -19.2% |  |
| google-t5/t5-base [encoder_seq_len=128, max_new_tokens=512] | 128 | single | 26420.6 | 21892.3 | +20.7% | 289.4/263.1 | +10.0% | 26131.0/21629.5 | +20.8% | +20.8% | -17.1% |  |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=128] | 1 | single | 2195.9 | 2874.6 | -23.6% | 26.2/38.9 | -32.8% | 2169.7/2835.0 | -23.5% | -23.5% | +30.9% |  |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=128] | 8 | single | 2272.1 | 2994.9 | -24.1% | 53.7/43.3 | +24.1% | 2218.4/2951.0 | -24.8% | -24.8% | +31.8% |  |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=128] | 16 | single | 2333.6 | 3081.5 | -24.3% | 93.4/79.9 | +16.9% | 2240.2/3000.9 | -25.3% | -25.3% | +32.0% |  |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=128] | 32 | steady | 2857.7 | 3173.2 | -9.9% | 173.5/155.4 | +11.6% | 2684.2/3017.2 | -11.0% | -11.0% | +11.0% |  |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=128] | 64 | single | 3411.4 | 3298.6 | +3.4% | 335.1/302.6 | +10.7% | 3076.3/2995.3 | +2.7% | +2.7% | -3.3% |  |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=128] | 128 | single | 4671.6 | 5568.0 | -16.1% | 650.7/600.1 | +8.4% | 4020.8/4969.1 | -19.1% | -19.1% | +19.2% |  |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=256] | 1 | single | 4428.7 | 5747.6 | -22.9% | 26.2/39.2 | -33.3% | 4402.5/5707.8 | -22.9% | -22.9% | +29.8% |  |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=256] | 8 | single | 4537.3 | 6004.8 | -24.4% | 53.7/43.1 | +24.6% | 4483.6/5960.8 | -24.8% | -24.8% | +32.3% |  |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=256] | 16 | single | 4750.0 | 6083.9 | -21.9% | 93.4/79.1 | +18.0% | 4656.6/6004.3 | -22.4% | -22.4% | +28.1% |  |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=256] | 32 | single | 6145.0 | 6145.2 | -0.0% | 173.5/154.8 | +12.0% | 5971.5/5990.5 | -0.3% | -0.3% | +0.0% |  |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=256] | 64 | single | 7169.6 | 6811.6 | +5.3% | 335.1/302.1 | +10.9% | 6834.4/6508.9 | +5.0% | +5.0% | -5.0% |  |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=256] | 128 | single | 10579.4 | 11892.4 | -11.0% | 650.7/600.6 | +8.3% | 9928.6/11290.4 | -12.1% | -12.1% | +12.4% |  |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=512] | 1 | single | 8894.6 | 11515.7 | -22.8% | 26.2/39.7 | -34.1% | 8868.4/11475.6 | -22.7% | -22.7% | +29.5% |  |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=512] | 8 | single | 9236.3 | 12096.6 | -23.6% | 53.7/43.7 | +23.0% | 9182.6/12052.5 | -23.8% | -23.8% | +31.0% |  |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=512] | 16 | single | 10451.8 | 12229.8 | -14.5% | 93.4/79.9 | +16.8% | 10358.4/12149.1 | -14.7% | -14.7% | +17.0% |  |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=512] | 32 | single | 13612.4 | 12270.0 | +10.9% | 173.5/156.2 | +11.1% | 13438.9/12113.0 | +10.9% | +10.9% | -9.9% |  |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=512] | 64 | single | 17792.4 | 15977.4 | +11.4% | 335.1/302.2 | +10.9% | 17457.2/15675.0 | +11.4% | +11.4% | -10.2% |  |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=512] | 128 | single | 28554.2 | 28970.0 | -1.4% | 650.7/603.2 | +7.9% | 27903.4/28367.7 | -1.6% | -1.6% | +1.5% |  |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=128] | 1 | single | 2201.9 | 2834.1 | -22.3% | 32.6/38.3 | -14.8% | 2169.3/2795.2 | -22.4% | -22.4% | +28.7% |  |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=128] | 8 | single | 2333.7 | 3030.8 | -23.0% | 115.3/125.6 | -8.3% | 2218.4/2904.3 | -23.6% | -23.6% | +29.9% |  |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=128] | 16 | single | 2524.3 | 3183.9 | -20.7% | 215.9/243.8 | -11.4% | 2308.3/2940.0 | -21.5% | -21.5% | +26.1% |  |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=128] | 32 | single | 3445.9 | 3396.3 | +1.5% | 420.1/477.8 | -12.1% | 3025.7/2917.9 | +3.7% | +3.7% | -1.4% |  |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=128] | 64 | single | 4283.3 | 5517.3 | -22.4% | 824.4/949.1 | -13.1% | 3458.8/4565.8 | -24.2% | -24.2% | +28.8% |  |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=128] | 128 | single | 6508.5 | 10312.0 | -36.9% | 1627.9/1904.7 | -14.5% | 4880.4/8407.5 | -42.0% | -42.0% | +58.4% |  |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=256] | 1 | single | 4433.9 | 5711.5 | -22.4% | 32.6/38.8 | -15.9% | 4401.3/5672.2 | -22.4% | -22.4% | +28.8% |  |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=256] | 8 | single | 4598.9 | 6157.0 | -25.3% | 115.3/125.1 | -7.9% | 4483.6/6031.5 | -25.7% | -25.7% | +33.9% |  |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=256] | 16 | single | 5056.0 | 6190.2 | -18.3% | 215.9/243.9 | -11.5% | 4840.0/5946.0 | -18.6% | -18.6% | +22.4% |  |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=256] | 32 | single | 6788.0 | 6508.1 | +4.3% | 420.1/478.0 | -12.1% | 6367.9/6030.0 | +5.6% | +5.6% | -4.1% |  |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=256] | 64 | single | 8563.8 | 10770.8 | -20.5% | 824.4/949.5 | -13.2% | 7739.3/9820.6 | -21.2% | -21.2% | +25.8% |  |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=256] | 128 | single | 13399.1 | 20135.7 | -33.5% | 1627.9/1907.1 | -14.6% | 11771.0/18228.6 | -35.4% | -35.4% | +50.3% |  |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=512] | 1 | single | 8896.6 | 11380.1 | -21.8% | 32.6/39.1 | -16.7% | 8864.0/11340.8 | -21.8% | -21.8% | +27.9% |  |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=512] | 8 | single | 9297.7 | 12110.9 | -23.2% | 115.3/125.9 | -8.4% | 9182.4/11984.2 | -23.4% | -23.4% | +30.3% |  |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=512] | 16 | single | 10850.0 | 12237.3 | -11.3% | 215.9/244.6 | -11.7% | 10634.0/11992.9 | -11.3% | -11.3% | +12.8% |  |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=512] | 32 | single | 14698.2 | 13305.5 | +10.5% | 420.1/478.5 | -12.2% | 14278.0/12827.1 | +11.3% | +11.3% | -9.5% |  |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=512] | 64 | single | 20271.8 | 23312.1 | -13.0% | 824.4/950.8 | -13.3% | 19447.3/22360.9 | -13.0% | -13.0% | +15.0% |  |
| google-t5/t5-base [encoder_seq_len=512, max_new_tokens=512] | 128 | single | 33338.9 | 44139.4 | -24.5% | 1627.9/1905.4 | -14.6% | 31710.8/42233.6 | -24.9% | -24.9% | +32.4% |  |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=128] | 1 | single | 1241.3 | 1551.6 | -20.0% | 16.6/21.7 | -23.6% | 1224.7/1529.3 | -19.9% | -19.9% | +25.0% |  |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=128] | 8 | single | 1271.1 | 1654.5 | -23.2% | 16.7/22.7 | -26.3% | 1254.3/1631.3 | -23.1% | -23.1% | +30.2% |  |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=128] | 16 | single | 1268.5 | 1668.4 | -24.0% | 17.6/22.9 | -23.4% | 1250.9/1644.9 | -24.0% | -24.0% | +31.5% |  |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=128] | 32 | single | 1279.1 | 1627.5 | -21.4% | 26.6/22.8 | +16.9% | 1252.5/1604.2 | -21.9% | -21.9% | +27.2% |  |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=128] | 64 | single | 1319.7 | 1648.7 | -20.0% | 45.8/40.6 | +12.8% | 1273.9/1607.6 | -20.8% | -20.8% | +24.9% |  |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=128] | 128 | single | 1592.4 | 1718.1 | -7.3% | 84.5/77.9 | +8.5% | 1507.8/1639.8 | -8.0% | -8.0% | +7.9% |  |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=256] | 1 | single | 2475.5 | 3148.5 | -21.4% | 16.6/22.1 | -25.2% | 2458.9/3125.6 | -21.3% | -21.3% | +27.2% |  |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=256] | 8 | single | 2537.2 | 3346.5 | -24.2% | 16.7/23.2 | -28.0% | 2520.5/3322.7 | -24.1% | -24.1% | +31.9% |  |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=256] | 16 | single | 2528.2 | 3310.0 | -23.6% | 17.6/23.0 | -23.6% | 2510.6/3286.5 | -23.6% | -23.6% | +30.9% |  |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=256] | 32 | single | 2600.2 | 3270.8 | -20.5% | 26.6/22.9 | +16.4% | 2573.6/3247.4 | -20.7% | -20.7% | +25.8% |  |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=256] | 64 | single | 2816.9 | 3301.0 | -14.7% | 45.8/40.3 | +13.5% | 2771.1/3259.7 | -15.0% | -15.0% | +17.2% |  |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=256] | 128 | single | 3726.4 | 3510.9 | +6.1% | 84.5/78.3 | +8.0% | 3641.8/3432.5 | +6.1% | +6.1% | -5.8% |  |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=512] | 1 | single | 4944.2 | 6361.1 | -22.3% | 16.6/22.7 | -27.0% | 4927.6/6338.0 | -22.3% | -22.3% | +28.7% |  |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=512] | 8 | single | 5069.6 | 6562.5 | -22.7% | 16.7/23.4 | -28.4% | 5052.8/6538.4 | -22.7% | -22.7% | +29.4% |  |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=512] | 16 | single | 5029.3 | 6514.5 | -22.8% | 17.6/23.0 | -23.5% | 5011.7/6491.3 | -22.8% | -22.8% | +29.5% |  |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=512] | 32 | single | 5590.2 | 6573.5 | -15.0% | 26.6/23.3 | +14.3% | 5563.5/6549.6 | -15.1% | -15.1% | +17.6% |  |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=512] | 64 | single | 6967.1 | 6484.3 | +7.4% | 45.8/41.2 | +11.1% | 6921.3/6442.6 | +7.4% | +7.4% | -6.9% |  |
| google-t5/t5-small [encoder_seq_len=128, max_new_tokens=512] | 128 | single | 10076.8 | 8345.1 | +20.8% | 84.5/78.5 | +7.7% | 9992.1/8266.1 | +20.9% | +20.9% | -17.2% |  |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=128] | 1 | single | 1241.6 | 1565.4 | -20.7% | 16.3/21.9 | -25.5% | 1225.2/1542.9 | -20.6% | -20.6% | +26.1% |  |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=128] | 8 | single | 1273.3 | 1605.4 | -20.7% | 19.0/22.2 | -14.4% | 1254.3/1582.8 | -20.8% | -20.8% | +26.1% |  |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=128] | 16 | single | 1283.1 | 1608.8 | -20.2% | 29.8/26.0 | +14.4% | 1253.3/1582.3 | -20.8% | -20.8% | +25.4% |  |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=128] | 32 | steady | 1296.7 | 1630.0 | -20.4% | 52.5/47.4 | +10.7% | 1244.2/1582.1 | -21.4% | -21.4% | +25.7% |  |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=128] | 64 | single | 1413.6 | 1696.7 | -16.7% | 98.9/91.6 | +7.9% | 1314.7/1604.5 | -18.1% | -18.1% | +20.0% |  |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=128] | 128 | single | 1923.8 | 2038.9 | -5.6% | 191.1/179.6 | +6.4% | 1732.6/1858.9 | -6.8% | -6.8% | +6.0% |  |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=256] | 1 | single | 2476.6 | 3090.4 | -19.9% | 16.3/21.9 | -25.3% | 2460.3/3068.1 | -19.8% | -19.8% | +24.8% |  |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=256] | 8 | single | 2539.3 | 3212.5 | -21.0% | 19.0/22.7 | -16.2% | 2520.2/3189.4 | -21.0% | -21.0% | +26.5% |  |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=256] | 16 | single | 2546.4 | 3252.6 | -21.7% | 29.8/26.2 | +13.7% | 2516.6/3226.0 | -22.0% | -22.0% | +27.7% |  |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=256] | 32 | single | 2607.2 | 3299.6 | -21.0% | 52.5/47.5 | +10.4% | 2554.7/3251.3 | -21.4% | -21.4% | +26.6% |  |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=256] | 64 | single | 3008.9 | 3378.1 | -10.9% | 98.9/91.4 | +8.2% | 2910.0/3286.3 | -11.4% | -11.4% | +12.3% |  |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=256] | 128 | single | 4417.9 | 4322.5 | +2.2% | 191.1/179.8 | +6.3% | 4226.7/4142.2 | +2.0% | +2.0% | -2.2% |  |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=512] | 1 | single | 4946.9 | 6272.7 | -21.1% | 16.3/22.3 | -26.9% | 4930.5/6249.9 | -21.1% | -21.1% | +26.8% |  |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=512] | 8 | single | 5071.4 | 6624.1 | -23.4% | 19.0/23.4 | -18.9% | 5052.3/6600.2 | -23.5% | -23.5% | +30.6% |  |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=512] | 16 | single | 5064.3 | 6584.5 | -23.1% | 29.8/26.6 | +12.0% | 5034.5/6557.4 | -23.2% | -23.2% | +30.0% |  |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=512] | 32 | single | 5618.3 | 6626.1 | -15.2% | 52.5/47.9 | +9.6% | 5565.7/6577.7 | -15.4% | -15.4% | +17.9% |  |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=512] | 64 | single | 7338.9 | 6738.7 | +8.9% | 98.9/91.9 | +7.6% | 7239.9/6646.5 | +8.9% | +8.9% | -8.2% |  |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=512] | 128 | single | 11259.7 | 10315.3 | +9.2% | 191.1/181.0 | +5.6% | 11068.5/10135.1 | +9.2% | +9.2% | -8.4% |  |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=128] | 1 | single | 1241.8 | 1566.3 | -20.7% | 16.6/21.9 | -24.2% | 1225.2/1544.1 | -20.7% | -20.7% | +26.1% |  |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=128] | 8 | single | 1291.6 | 1664.8 | -22.4% | 37.0/38.2 | -3.2% | 1254.6/1625.9 | -22.8% | -22.8% | +28.9% |  |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=128] | 16 | single | 1319.6 | 1700.0 | -22.4% | 66.8/71.5 | -6.7% | 1252.8/1627.9 | -23.0% | -23.0% | +28.8% |  |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=128] | 32 | single | 1368.7 | 1756.0 | -22.1% | 127.4/138.6 | -8.1% | 1241.3/1616.9 | -23.2% | -23.2% | +28.3% |  |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=128] | 64 | single | 1678.4 | 1970.2 | -14.8% | 248.9/272.1 | -8.5% | 1429.4/1697.4 | -15.8% | -15.8% | +17.4% |  |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=128] | 128 | single | 2717.3 | 3523.9 | -22.9% | 491.6/539.7 | -8.9% | 2225.5/2983.6 | -25.4% | -25.4% | +29.7% |  |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=256] | 1 | single | 2476.8 | 3158.3 | -21.6% | 16.6/22.5 | -25.9% | 2460.1/3135.3 | -21.5% | -21.5% | +27.5% |  |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=256] | 8 | single | 2557.8 | 3292.8 | -22.3% | 37.0/38.2 | -3.1% | 2520.8/3254.1 | -22.5% | -22.5% | +28.7% |  |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=256] | 16 | single | 2584.9 | 3305.0 | -21.8% | 66.8/71.8 | -7.0% | 2518.1/3232.5 | -22.1% | -22.1% | +27.9% |  |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=256] | 32 | single | 2707.3 | 3358.5 | -19.4% | 127.4/138.3 | -7.9% | 2579.8/3219.4 | -19.9% | -19.9% | +24.1% |  |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=256] | 64 | single | 3469.4 | 3846.6 | -9.8% | 248.9/271.8 | -8.4% | 3220.4/3574.4 | -9.9% | -9.9% | +10.9% |  |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=256] | 128 | single | 5404.2 | 6929.3 | -22.0% | 491.6/542.0 | -9.3% | 4912.4/6388.3 | -23.1% | -23.1% | +28.2% |  |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=512] | 1 | single | 4946.9 | 6171.8 | -19.8% | 16.6/22.4 | -25.8% | 4930.2/6149.1 | -19.8% | -19.8% | +24.8% |  |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=512] | 8 | single | 5087.6 | 6481.4 | -21.5% | 37.0/38.6 | -4.0% | 5050.6/6442.3 | -21.6% | -21.6% | +27.4% |  |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=512] | 16 | single | 5131.1 | 6514.1 | -21.2% | 66.8/72.1 | -7.4% | 5064.2/6441.5 | -21.4% | -21.4% | +27.0% |  |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=512] | 32 | single | 5881.5 | 6508.8 | -9.6% | 127.4/138.0 | -7.7% | 5754.1/6370.1 | -9.7% | -9.7% | +10.7% |  |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=512] | 64 | single | 8127.1 | 8258.1 | -1.6% | 248.9/272.7 | -8.7% | 7878.1/7985.0 | -1.3% | -1.3% | +1.6% |  |
| google-t5/t5-small [encoder_seq_len=512, max_new_tokens=512] | 128 | single | 12794.4 | 15179.5 | -15.7% | 491.6/541.6 | -9.2% | 12302.5/14635.4 | -15.9% | -15.9% | +18.6% |  |
| openai-community/gpt2 [max_new_tokens=128, seq_len=128] | 1 | single | 1024.6 | 1045.7 | -2.0% | 8.4/9.8 | -14.5% | 1016.2/1035.4 | -1.9% | -1.9% | +2.1% | ⚠예측기 미검증 구조 |
| openai-community/gpt2 [max_new_tokens=128, seq_len=128] | 8 | single | 1059.1 | 1089.2 | -2.8% | 17.7/20.0 | -11.9% | 1041.4/1068.4 | -2.5% | -2.5% | +2.8% | ⚠예측기 미검증 구조 |
| openai-community/gpt2 [max_new_tokens=128, seq_len=128] | 16 | single | 1135.7 | 1091.3 | +4.1% | 25.9/37.9 | -31.6% | 1109.8/1052.9 | +5.4% | +5.4% | -3.9% | ⚠예측기 미검증 구조 |
| openai-community/gpt2 [max_new_tokens=128, seq_len=128] | 32 | single | 1332.2 | 1167.1 | +14.1% | 49.8/78.7 | -36.7% | 1282.4/1088.6 | +17.8% | +17.8% | -12.4% | ⚠예측기 미검증 구조 |
| openai-community/gpt2 [max_new_tokens=128, seq_len=128] | 64 | single | 2052.7 | 1806.7 | +13.6% | 97.7/159.8 | -38.9% | 1955.0/1646.8 | +18.7% | +18.7% | -12.0% | ⚠예측기 미검증 구조 |
| openai-community/gpt2 [max_new_tokens=128, seq_len=128] | 128 | single | 3711.5 | 3233.9 | +14.8% | 194.2/314.0 | -38.2% | 3517.2/2918.3 | +20.5% | +20.5% | -12.9% | ⚠예측기 미검증 구조 |
| openai-community/gpt2 [max_new_tokens=128, seq_len=256] | 1 | single | 1024.7 | 1041.4 | -1.6% | 8.5/10.3 | -17.8% | 1016.2/1030.6 | -1.4% | -1.4% | +1.6% | ⚠예측기 미검증 구조 |
| openai-community/gpt2 [max_new_tokens=128, seq_len=256] | 8 | single | 1067.2 | 1089.4 | -2.0% | 31.4/38.1 | -17.5% | 1035.8/1050.8 | -1.4% | -1.4% | +2.1% | ⚠예측기 미검증 구조 |
| openai-community/gpt2 [max_new_tokens=128, seq_len=256] | 16 | single | 1331.4 | 1145.0 | +16.3% | 60.7/79.3 | -23.4% | 1270.7/1065.1 | +19.3% | +19.3% | -14.0% | ⚠예측기 미검증 구조 |
| openai-community/gpt2 [max_new_tokens=128, seq_len=256] | 32 | steady | 1906.3 | 1487.5 | +28.2% | 119.4/161.4 | -26.0% | 1787.0/1324.7 | +34.9% | +34.9% | -22.0% | ⚠예측기 미검증 구조 |
| openai-community/gpt2 [max_new_tokens=128, seq_len=256] | 64 | single | 3229.4 | 2722.3 | +18.6% | 237.3/315.6 | -24.8% | 2992.0/2406.6 | +24.3% | +24.3% | -15.7% | ⚠예측기 미검증 구조 |
| openai-community/gpt2 [max_new_tokens=128, seq_len=256] | 128 | single | 6019.4 | 5111.5 | +17.8% | 473.0/629.7 | -24.9% | 5546.3/4484.4 | +23.7% | +23.7% | -15.1% | ⚠예측기 미검증 구조 |
| openai-community/gpt2 [max_new_tokens=128, seq_len=512] | 1 | single | 10.9 | 1082.0 | — | —/12.3 | — | —/1069.1 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2 [max_new_tokens=128, seq_len=512] | 8 | single | 65.7 | 1177.6 | — | —/80.2 | — | —/1097.8 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2 [max_new_tokens=128, seq_len=512] | 16 | single | 131.4 | 1343.3 | — | —/162.5 | — | —/1178.3 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2 [max_new_tokens=128, seq_len=512] | 32 | single | 262.0 | 2392.5 | — | —/321.2 | — | —/2072.2 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2 [max_new_tokens=128, seq_len=512] | 64 | single | 523.0 | 4593.8 | — | —/640.7 | — | —/3952.5 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2 [max_new_tokens=256, seq_len=128] | 1 | single | 2047.9 | 2097.4 | -2.4% | 8.4/10.0 | -16.3% | 2039.5/2086.9 | -2.3% | -2.3% | +2.4% | ⚠예측기 미검증 구조 |
| openai-community/gpt2 [max_new_tokens=256, seq_len=128] | 8 | single | 2102.8 | 2169.0 | -3.0% | 17.7/20.1 | -12.2% | 2085.1/2148.3 | -2.9% | -2.9% | +3.1% | ⚠예측기 미검증 구조 |
| openai-community/gpt2 [max_new_tokens=256, seq_len=128] | 16 | single | 2415.6 | 2168.2 | +11.4% | 25.9/38.4 | -32.6% | 2389.7/2129.0 | +12.2% | +12.2% | -10.2% | ⚠예측기 미검증 구조 |
| openai-community/gpt2 [max_new_tokens=256, seq_len=128] | 32 | single | 3131.1 | 2484.1 | +26.0% | 49.8/78.4 | -36.4% | 3081.3/2405.2 | +28.1% | +28.1% | -20.7% | ⚠예측기 미검증 구조 |
| openai-community/gpt2 [max_new_tokens=256, seq_len=128] | 64 | single | 5064.2 | 4223.8 | +19.9% | 97.7/160.9 | -39.3% | 4966.4/4062.4 | +22.3% | +22.3% | -16.6% | ⚠예측기 미검증 구조 |
| openai-community/gpt2 [max_new_tokens=256, seq_len=128] | 128 | single | 9293.5 | 7755.6 | +19.8% | 194.2/314.7 | -38.3% | 9099.2/7440.3 | +22.3% | +22.3% | -16.5% | ⚠예측기 미검증 구조 |
| openai-community/gpt2 [max_new_tokens=256, seq_len=256] | 1 | single | 2048.0 | 2120.4 | -3.4% | 8.5/10.6 | -19.9% | 2039.5/2109.4 | -3.3% | -3.3% | +3.5% | ⚠예측기 미검증 구조 |
| openai-community/gpt2 [max_new_tokens=256, seq_len=256] | 8 | single | 2105.3 | 2186.0 | -3.7% | 31.4/38.4 | -18.2% | 2073.9/2147.3 | -3.4% | -3.4% | +3.8% | ⚠예측기 미검증 구조 |
| openai-community/gpt2 [max_new_tokens=256, seq_len=256] | 16 | single | 2773.4 | 2218.5 | +25.0% | 60.7/78.8 | -22.9% | 2712.6/2139.2 | +26.8% | +26.8% | -20.0% | ⚠예측기 미검증 구조 |
| openai-community/gpt2 [max_new_tokens=256, seq_len=256] | 32 | single | 4213.7 | 3195.2 | +31.9% | 119.4/161.6 | -26.1% | 4094.3/3033.2 | +35.0% | +35.0% | -24.2% | ⚠예측기 미검증 구조 |
| openai-community/gpt2 [max_new_tokens=256, seq_len=256] | 64 | single | 7286.0 | 5920.5 | +23.1% | 237.3/315.6 | -24.8% | 7048.6/5604.6 | +25.8% | +25.8% | -18.7% | ⚠예측기 미검증 구조 |
| openai-community/gpt2 [max_new_tokens=256, seq_len=256] | 128 | single | 13646.4 | 11232.8 | +21.5% | 473.0/628.2 | -24.7% | 13173.3/10603.8 | +24.2% | +24.2% | -17.7% | ⚠예측기 미검증 구조 |
| openai-community/gpt2 [max_new_tokens=256, seq_len=512] | 1 | single | 10.9 | 2086.3 | — | —/12.5 | — | —/2073.4 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2 [max_new_tokens=256, seq_len=512] | 8 | single | 65.7 | 2182.6 | — | —/80.6 | — | —/2101.4 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2 [max_new_tokens=256, seq_len=512] | 16 | single | 131.4 | 2711.2 | — | —/163.5 | — | —/2547.3 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2 [max_new_tokens=256, seq_len=512] | 32 | single | 262.0 | 4885.8 | — | —/321.8 | — | —/4564.2 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2 [max_new_tokens=256, seq_len=512] | 64 | single | 523.0 | 9382.2 | — | —/639.6 | — | —/8740.8 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2 [max_new_tokens=512, seq_len=128] | 1 | single | 5.9 | 4232.2 | — | —/10.3 | — | —/4221.5 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2 [max_new_tokens=512, seq_len=128] | 8 | single | 17.3 | 4221.5 | — | —/20.4 | — | —/4200.5 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2 [max_new_tokens=512, seq_len=128] | 16 | single | 31.9 | 4398.3 | — | —/39.2 | — | —/4358.7 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2 [max_new_tokens=512, seq_len=128] | 32 | single | 61.2 | 6290.7 | — | —/78.8 | — | —/6211.2 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2 [max_new_tokens=512, seq_len=128] | 64 | single | 120.6 | 11413.5 | — | —/160.3 | — | —/11252.9 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2 [max_new_tokens=512, seq_len=128] | 128 | single | 235.4 | 21622.7 | — | —/314.0 | — | —/21308.4 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2 [max_new_tokens=512, seq_len=256] | 1 | single | 6.9 | 4201.1 | — | —/10.8 | — | —/4189.9 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2 [max_new_tokens=512, seq_len=256] | 8 | single | 32.7 | 4340.0 | — | —/38.4 | — | —/4301.2 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2 [max_new_tokens=512, seq_len=256] | 16 | single | 62.7 | 4786.1 | — | —/79.1 | — | —/4707.3 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2 [max_new_tokens=512, seq_len=256] | 32 | single | 123.5 | 7775.8 | — | —/160.6 | — | —/7614.7 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2 [max_new_tokens=512, seq_len=256] | 64 | single | 248.3 | 14695.3 | — | —/316.7 | — | —/14376.6 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2 [max_new_tokens=512, seq_len=256] | 128 | single | 495.5 | 28347.9 | — | —/629.8 | — | —/27717.3 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2 [max_new_tokens=512, seq_len=512] | 1 | single | 10.9 | 4186.5 | — | —/12.7 | — | —/4173.3 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2 [max_new_tokens=512, seq_len=512] | 8 | single | 65.7 | 4309.1 | — | —/81.7 | — | —/4226.9 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2 [max_new_tokens=512, seq_len=512] | 16 | single | 131.4 | 6047.1 | — | —/163.8 | — | —/5881.6 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2 [max_new_tokens=512, seq_len=512] | 32 | single | 262.0 | 11042.0 | — | —/321.8 | — | —/10718.9 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2 [max_new_tokens=512, seq_len=512] | 64 | single | 523.0 | 21368.9 | — | —/639.5 | — | —/20726.1 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=128] | 1 | single | 1497.2 | 1951.6 | -23.3% | 15.6/16.3 | -4.2% | 1481.5/1934.6 | -23.4% | -23.4% | +30.4% | ⚠예측기 미검증 구조 |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=128] | 8 | single | 1897.3 | 2059.0 | -7.9% | 31.6/44.4 | -28.9% | 1865.7/2014.0 | -7.4% | -7.4% | +8.5% | ⚠예측기 미검증 구조 |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=128] | 16 | single | 2638.3 | 2091.0 | +26.2% | 60.8/94.0 | -35.3% | 2577.4/1996.6 | +29.1% | +29.1% | -20.7% | ⚠예측기 미검증 구조 |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=128] | 32 | single | 3201.4 | 2507.2 | +27.7% | 118.7/190.5 | -37.7% | 3082.8/2314.6 | +33.2% | +33.2% | -21.7% | ⚠예측기 미검증 구조 |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=128] | 64 | single | 5037.0 | 4392.3 | +14.7% | 233.8/380.7 | -38.6% | 4803.2/4010.9 | +19.8% | +19.8% | -12.8% | ⚠예측기 미검증 구조 |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=128] | 128 | single | 9385.2 | 8141.7 | +15.3% | 465.6/739.2 | -37.0% | 8919.6/7401.9 | +20.5% | +20.5% | -13.2% | ⚠예측기 미검증 구조 |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=256] | 1 | single | 1495.3 | 1898.2 | -21.2% | 18.2/17.2 | +5.8% | 1477.1/1880.3 | -21.4% | -21.4% | +26.9% | ⚠예측기 미검증 구조 |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=256] | 8 | single | 2249.2 | 2007.8 | +12.0% | 76.1/95.0 | -20.0% | 2173.1/1911.2 | +13.7% | +13.7% | -10.7% | ⚠예측기 미검증 구조 |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=256] | 16 | single | 3147.5 | 2208.4 | +42.5% | 147.5/192.1 | -23.2% | 2999.9/2015.0 | +48.9% | +48.9% | -29.8% | ⚠예측기 미검증 구조 |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=256] | 32 | steady | 4623.6 | 3665.9 | +26.1% | 291.1/384.6 | -24.3% | 4332.4/3280.0 | +32.1% | +32.1% | -20.7% | ⚠예측기 미검증 구조 |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=256] | 64 | single | 8081.7 | 6800.8 | +18.8% | 580.8/745.0 | -22.0% | 7500.8/6054.4 | +23.9% | +23.9% | -15.8% | ⚠예측기 미검증 구조 |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=256] | 128 | single | 15496.3 | 13111.6 | +18.2% | 1159.9/1499.5 | -22.6% | 14336.2/11611.6 | +23.5% | +23.5% | -15.4% | ⚠예측기 미검증 구조 |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=512] | 1 | single | 29.8 | 1948.0 | — | —/25.1 | — | —/1922.1 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=512] | 8 | single | 197.5 | 2194.8 | — | —/194.0 | — | —/1998.2 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=512] | 16 | single | 400.1 | 3346.9 | — | —/392.1 | — | —/2954.2 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=512] | 32 | single | 798.2 | 6073.3 | — | —/761.1 | — | —/5310.0 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=512] | 64 | single | 1590.2 | 11757.0 | — | —/1523.3 | — | —/10233.1 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=128] | 1 | single | 2990.3 | 3827.0 | -21.9% | 15.6/16.4 | -4.6% | 2974.7/3810.2 | -21.9% | -21.9% | +28.0% | ⚠예측기 미검증 구조 |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=128] | 8 | single | 4101.2 | 4049.3 | +1.3% | 31.6/44.6 | -29.3% | 4069.6/4003.9 | +1.6% | +1.6% | -1.3% | ⚠예측기 미검증 구조 |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=128] | 16 | single | 5667.0 | 4094.1 | +38.4% | 60.8/94.7 | -35.8% | 5606.1/3999.2 | +40.2% | +40.2% | -27.8% | ⚠예측기 미검증 구조 |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=128] | 32 | single | 7571.3 | 5806.3 | +30.4% | 118.7/191.0 | -37.9% | 7452.6/5614.0 | +32.8% | +32.8% | -23.3% | ⚠예측기 미검증 구조 |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=128] | 64 | single | 12586.4 | 10502.1 | +19.8% | 233.8/381.9 | -38.8% | 12352.6/10119.7 | +22.1% | +22.1% | -16.6% | ⚠예측기 미검증 구조 |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=128] | 128 | single | 23813.1 | 19808.6 | +20.2% | 465.6/741.7 | -37.2% | 23347.5/19066.2 | +22.5% | +22.5% | -16.8% | ⚠예측기 미검증 구조 |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=256] | 1 | single | 2984.0 | 3904.0 | -23.6% | 18.2/17.9 | +1.9% | 2965.7/3885.7 | -23.7% | -23.7% | +30.8% | ⚠예측기 미검증 구조 |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=256] | 8 | single | 4757.9 | 4117.3 | +15.6% | 76.1/95.7 | -20.6% | 4681.8/4020.8 | +16.4% | +16.4% | -13.5% | ⚠예측기 미검증 구조 |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=256] | 16 | single | 6606.6 | 4690.2 | +40.9% | 147.5/192.0 | -23.2% | 6459.0/4497.7 | +43.6% | +43.6% | -29.0% | ⚠예측기 미검증 구조 |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=256] | 32 | single | 10258.3 | 7986.3 | +28.4% | 291.1/385.9 | -24.6% | 9967.2/7600.2 | +31.1% | +31.1% | -22.1% | ⚠예측기 미검증 구조 |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=256] | 64 | single | 18349.9 | 14987.7 | +22.4% | 580.8/745.3 | -22.1% | 17769.1/14242.6 | +24.8% | +24.8% | -18.3% | ⚠예측기 미검증 구조 |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=256] | 128 | single | 35383.4 | 29086.8 | +21.6% | 1159.9/1498.0 | -22.6% | 34223.3/27591.9 | +24.0% | +24.0% | -17.8% | ⚠예측기 미검증 구조 |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=512] | 1 | single | 29.8 | 3745.3 | — | —/25.1 | — | —/3719.8 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=512] | 8 | single | 197.5 | 4230.0 | — | —/196.1 | — | —/4034.5 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=512] | 16 | single | 400.1 | 6829.5 | — | —/392.0 | — | —/6437.7 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=512] | 32 | single | 798.2 | 12496.0 | — | —/762.4 | — | —/11734.8 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2-medium [max_new_tokens=256, seq_len=512] | 64 | single | 1590.2 | 24236.0 | — | —/1530.3 | — | —/22706.5 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=128] | 1 | single | 13.8 | 7608.0 | — | —/16.7 | — | —/7590.8 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=128] | 8 | single | 48.7 | 7866.4 | — | —/45.6 | — | —/7820.7 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=128] | 16 | single | 93.1 | 9505.5 | — | —/95.6 | — | —/9410.0 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=128] | 32 | single | 184.7 | 15485.8 | — | —/191.7 | — | —/15294.7 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=128] | 64 | single | 366.6 | 29013.3 | — | —/385.0 | — | —/28633.3 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=256] | 1 | single | 17.5 | 7718.8 | — | —/17.9 | — | —/7700.5 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=256] | 8 | single | 95.4 | 8179.9 | — | —/95.7 | — | —/8083.8 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=256] | 16 | single | 188.7 | 11165.7 | — | —/192.7 | — | —/10973.0 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=256] | 32 | single | 377.3 | 19765.5 | — | —/386.3 | — | —/19380.5 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=256] | 64 | single | 763.2 | 37805.4 | — | —/745.6 | — | —/37060.3 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=512] | 1 | single | 29.8 | 7829.4 | — | —/25.6 | — | —/7803.3 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=512] | 8 | single | 197.5 | 9300.3 | — | —/196.5 | — | —/9103.2 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=512] | 16 | single | 400.1 | 15399.3 | — | —/393.0 | — | —/15005.9 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=512] | 32 | single | 798.2 | 28533.7 | — | —/763.6 | — | —/27770.7 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2-medium [max_new_tokens=512, seq_len=512] | 64 | single | 1590.2 | 55645.9 | — | —/1529.3 | — | —/54117.8 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=128] | 1 | single | 3559.5 | 3738.0 | -4.8% | 29.0/30.1 | -3.8% | 3530.5/3707.5 | -4.8% | -4.8% | +5.0% | ⚠예측기 미검증 구조 |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=128] | 8 | single | 4321.7 | 3915.2 | +10.4% | 90.3/176.8 | -48.9% | 4231.4/3737.7 | +13.2% | +13.2% | -9.4% | ⚠예측기 미검증 구조 |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=128] | 16 | single | 5074.6 | 4951.9 | +2.5% | 175.3/349.9 | -49.9% | 4899.3/4601.1 | +6.5% | +6.5% | -2.4% | ⚠예측기 미검증 구조 |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=128] | 32 | single | 7654.5 | 7929.9 | -3.5% | 345.3/697.9 | -50.5% | 7309.2/7232.0 | +1.1% | +1.1% | +3.6% | ⚠예측기 미검증 구조 |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=128] | 64 | single | 14108.5 | 13735.1 | +2.7% | 684.9/1354.6 | -49.4% | 13423.6/12381.7 | +8.4% | +8.4% | -2.6% | ⚠예측기 미검증 구조 |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=256] | 1 | single | 3523.2 | 3812.8 | -7.6% | 32.6/43.7 | -25.4% | 3490.6/3768.3 | -7.4% | -7.4% | +8.2% | ⚠예측기 미검증 구조 |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=256] | 8 | single | 5018.0 | 4456.6 | +12.6% | 221.7/353.4 | -37.3% | 4796.3/4102.9 | +16.9% | +16.9% | -11.2% | ⚠예측기 미검증 구조 |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=256] | 16 | single | 7161.8 | 6819.7 | +5.0% | 434.0/703.2 | -38.3% | 6727.8/6115.6 | +10.0% | +10.0% | -4.8% | ⚠예측기 미검증 구조 |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=256] | 32 | steady | 12190.0 | 11734.1 | +3.9% | 862.2/1371.2 | -37.1% | 11327.8/10361.8 | +9.3% | +9.3% | -3.7% | ⚠예측기 미검증 구조 |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=512] | 1 | single | 109.9 | 3749.3 | — | —/89.5 | — | —/3659.5 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=512] | 8 | single | 827.3 | 6329.4 | — | —/711.7 | — | —/5617.0 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=512] | 16 | single | 1662.7 | 10642.6 | — | —/1391.7 | — | —/9248.5 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=128] | 1 | single | 7129.1 | 7465.8 | -4.5% | 29.0/30.3 | -4.5% | 7100.1/7434.9 | -4.5% | -4.5% | +4.7% | ⚠예측기 미검증 구조 |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=128] | 8 | single | 9189.1 | 7985.7 | +15.1% | 90.3/177.7 | -49.2% | 9098.8/7807.2 | +16.5% | +16.5% | -13.1% | ⚠예측기 미검증 구조 |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=128] | 16 | single | 11884.5 | 11114.4 | +6.9% | 175.3/349.1 | -49.8% | 11709.2/10763.9 | +8.8% | +8.8% | -6.5% | ⚠예측기 미검증 구조 |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=128] | 32 | single | 19055.8 | 18382.9 | +3.7% | 345.3/695.2 | -50.3% | 18710.4/17685.7 | +5.8% | +5.8% | -3.5% | ⚠예측기 미검증 구조 |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=256] | 1 | single | 7052.5 | 7542.8 | -6.5% | 32.6/44.0 | -25.9% | 7019.9/7498.0 | -6.4% | -6.4% | +7.0% | ⚠예측기 미검증 구조 |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=256] | 8 | single | 10478.4 | 9332.0 | +12.3% | 221.7/352.5 | -37.1% | 10256.6/8981.9 | +14.2% | +14.2% | -10.9% | ⚠예측기 미검증 구조 |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=256] | 16 | single | 15838.7 | 14553.4 | +8.8% | 434.0/704.2 | -38.4% | 15404.6/13850.2 | +11.2% | +11.2% | -8.1% | ⚠예측기 미검증 구조 |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=256] | 32 | single | 27641.5 | 25441.6 | +8.6% | 862.2/1373.8 | -37.2% | 26779.3/24064.4 | +11.3% | +11.3% | -8.0% | ⚠예측기 미검증 구조 |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=512] | 1 | single | 109.9 | 7509.8 | — | —/90.6 | — | —/7418.6 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=512] | 8 | single | 827.3 | 12752.9 | — | —/713.8 | — | —/12039.7 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2-xl [max_new_tokens=256, seq_len=512] | 16 | single | 1662.7 | 21602.4 | — | —/1394.6 | — | —/20198.6 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=128] | 1 | single | 42.7 | 14889.0 | — | —/30.5 | — | —/14858.1 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=128] | 8 | single | 197.1 | 18580.8 | — | —/180.1 | — | —/18400.2 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=128] | 16 | single | 389.2 | 28166.3 | — | —/352.4 | — | —/27816.3 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=256] | 1 | single | 59.5 | 14931.4 | — | —/44.4 | — | —/14886.5 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=256] | 8 | single | 396.8 | 21412.4 | — | —/353.5 | — | —/21058.2 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=256] | 16 | single | 796.5 | 34779.7 | — | —/703.0 | — | —/34079.8 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=512] | 1 | single | 109.9 | 15070.8 | — | —/91.8 | — | —/14976.4 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=512] | 8 | single | 827.3 | 27992.5 | — | —/713.2 | — | —/27278.9 | — | — | — | 제외: prefill_fallback |
| openai-community/gpt2-xl [max_new_tokens=512, seq_len=512] | 16 | single | 1662.7 | 48328.5 | — | —/1393.8 | — | —/46932.8 | — | — | — | 제외: prefill_fallback |

### 6.2 generate — 모델별 평균 절대오차 (범위), 배치 1 과 배치 8 이상

| model | 구분 | n | 요청 지연 | prefill | decode(토큰당 TPOT) |
|---|---|---|---|---|---|
| Qwen/Qwen2-1.5B | 배치 1 | 9 | 13.4% (12.0~14.5) | 50.6% (32.2~63.0) | 13.2% (11.9~14.2) |
| Qwen/Qwen2-1.5B | 배치 ≥ 8 | 45 | 20.4% (0.7~41.6) | 31.8% (18.2~44.8) | 20.8% (1.2~42.0) |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 | 배치 1 | 9 | 13.3% (11.1~14.6) | 52.9% (22.8~84.8) | 13.0% (10.6~14.6) |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 | 배치 ≥ 8 | 45 | 17.2% (0.2~36.2) | 54.1% (38.4~75.1) | 18.9% (0.7~33.1) |
| facebook/opt-125m | 배치 1 | 9 | 9.1% (7.5~11.0) | 23.4% (19.6~26.4) | 9.1% (7.6~11.0) |
| facebook/opt-125m | 배치 ≥ 8 | 42 | 29.1% (1.7~48.7) | 6.7% (0.3~16.3) | 30.5% (1.8~51.8) |
| google-t5/t5-3b | 배치 1 | 9 | 7.9% (5.0~11.0) | 9.1% (1.3~19.4) | 8.0% (5.0~11.4) |
| google-t5/t5-3b | 배치 ≥ 8 | 20 | 15.1% (0.8~36.4) | 11.8% (1.8~25.7) | 15.3% (0.9~36.5) |
| google-t5/t5-base | 배치 1 | 9 | 22.6% (21.5~23.6) | 27.0% (14.8~34.1) | 22.5% (21.4~23.5) |
| google-t5/t5-base | 배치 ≥ 8 | 45 | 16.4% (0.0~36.9) | 14.1% (7.9~24.6) | 17.0% (0.3~42.0) |
| google-t5/t5-small | 배치 1 | 9 | 20.8% (19.8~22.3) | 25.5% (23.6~27.0) | 20.8% (19.8~22.3) |
| google-t5/t5-small | 배치 ≥ 8 | 45 | 17.4% (1.6~24.2) | 11.8% (3.1~28.4) | 17.8% (1.3~25.4) |
| openai-community/gpt2 | 배치 1 | 4 | 2.4% (1.6~3.4) | 17.1% (14.5~19.9) | 2.2% (1.4~3.3) |
| openai-community/gpt2 | 배치 ≥ 8 | 20 | 15.9% (2.0~31.9) | 27.5% (11.9~39.3) | 18.6% (1.4~35.0) |
| openai-community/gpt2-medium | 배치 1 | 4 | 22.5% (21.2~23.6) | 4.1% (1.9~5.8) | 22.6% (21.4~23.7) |
| openai-community/gpt2-medium | 배치 ≥ 8 | 20 | 22.4% (1.3~42.5) | 29.1% (20.0~38.8) | 25.6% (1.6~48.9) |
| openai-community/gpt2-xl | 배치 1 | 4 | 5.8% (4.5~7.6) | 14.9% (3.8~25.9) | 5.8% (4.5~7.4) |
| openai-community/gpt2-xl | 배치 ≥ 8 | 13 | 7.4% (2.5~15.1) | 44.1% (37.1~50.5) | 10.2% (1.1~16.9) |

### 6.3 오차가 어디서 나나 — prefill vs decode (부호 있는 오차의 중앙값)

| model | n | prefill 오차 중앙값 | decode 오차 중앙값 | 더 큰 쪽 |
|---|---|---|---|---|
| Qwen/Qwen2-1.5B | 54 | +33.1% | +13.9% | prefill |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 | 54 | +53.6% | +9.4% | prefill |
| facebook/opt-125m | 51 | +4.0% | +28.3% | decode |
| google-t5/t5-3b | 29 | +2.8% | +0.9% | prefill |
| google-t5/t5-base | 54 | -0.0% | -21.2% | decode |
| google-t5/t5-small | 54 | -7.5% | -20.8% | decode |
| openai-community/gpt2 | 24 | -24.8% | +19.0% | prefill |
| openai-community/gpt2-medium | 24 | -23.8% | +23.0% | prefill |
| openai-community/gpt2-xl | 17 | -38.3% | +8.8% | prefill |

→ 예측기 담당에게 넘길 근거다. 부호가 +면 예측이 실측보다 크다 (과대 예측).

### 6.4 이미지 — 해상도별 처리량 오차 (예측 vs A)

| model | 해상도 | n | 평균 절대오차 (범위) | 비고 |
|---|---|---|---|---|
| microsoft/resnet-18 | 128 | 6 | 18.8% (3.2~66.7) | 224 외 해상도는 예측기 미검증 구간 (예측기는 경고만 낸다) |
| microsoft/resnet-18 | 224 | 6 | 14.4% (1.7~50.7) |  |
| microsoft/resnet-18 | 256 | 6 | 12.6% (1.5~47.9) | 224 외 해상도는 예측기 미검증 구간 (예측기는 경고만 낸다) |
| microsoft/resnet-18 | 512 | 6 | 4.1% (1.1~7.5) | 224 외 해상도는 예측기 미검증 구간 (예측기는 경고만 낸다) |
| microsoft/resnet-50 | 128 | 6 | 27.1% (2.0~70.8) | 224 외 해상도는 예측기 미검증 구간 (예측기는 경고만 낸다) |
| microsoft/resnet-50 | 224 | 6 | 20.6% (3.8~62.2) |  |
| microsoft/resnet-50 | 256 | 6 | 15.0% (2.2~62.5) | 224 외 해상도는 예측기 미검증 구간 (예측기는 경고만 낸다) |
| microsoft/resnet-50 | 512 | 6 | 3.0% (2.1~4.2) | 224 외 해상도는 예측기 미검증 구간 (예측기는 경고만 낸다) |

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
- openai-community/gpt2 [max_new_tokens=256, seq_len=512] b1: prefill_fallback
- openai-community/gpt2 [max_new_tokens=256, seq_len=512] b8: prefill_fallback
- openai-community/gpt2 [max_new_tokens=256, seq_len=512] b16: prefill_fallback
- openai-community/gpt2 [max_new_tokens=256, seq_len=512] b32: prefill_fallback
- openai-community/gpt2 [max_new_tokens=256, seq_len=512] b64: prefill_fallback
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
- openai-community/gpt2-medium [max_new_tokens=512, seq_len=256] b1: prefill_fallback
- openai-community/gpt2-medium [max_new_tokens=512, seq_len=256] b8: prefill_fallback
- openai-community/gpt2-medium [max_new_tokens=512, seq_len=256] b16: prefill_fallback
- openai-community/gpt2-medium [max_new_tokens=512, seq_len=256] b32: prefill_fallback
- openai-community/gpt2-medium [max_new_tokens=512, seq_len=256] b64: prefill_fallback
- openai-community/gpt2-medium [max_new_tokens=512, seq_len=512] b1: prefill_fallback
- openai-community/gpt2-medium [max_new_tokens=512, seq_len=512] b8: prefill_fallback
- openai-community/gpt2-medium [max_new_tokens=512, seq_len=512] b16: prefill_fallback
- openai-community/gpt2-medium [max_new_tokens=512, seq_len=512] b32: prefill_fallback
- openai-community/gpt2-medium [max_new_tokens=512, seq_len=512] b64: prefill_fallback
- openai-community/gpt2-xl [max_new_tokens=128, seq_len=512] b1: prefill_fallback
- openai-community/gpt2-xl [max_new_tokens=128, seq_len=512] b8: prefill_fallback
- openai-community/gpt2-xl [max_new_tokens=128, seq_len=512] b16: prefill_fallback
- openai-community/gpt2-xl [max_new_tokens=256, seq_len=512] b1: prefill_fallback
- openai-community/gpt2-xl [max_new_tokens=256, seq_len=512] b8: prefill_fallback
- openai-community/gpt2-xl [max_new_tokens=256, seq_len=512] b16: prefill_fallback
- openai-community/gpt2-xl [max_new_tokens=512, seq_len=128] b1: prefill_fallback
- openai-community/gpt2-xl [max_new_tokens=512, seq_len=128] b8: prefill_fallback
- openai-community/gpt2-xl [max_new_tokens=512, seq_len=128] b16: prefill_fallback
- openai-community/gpt2-xl [max_new_tokens=512, seq_len=256] b1: prefill_fallback
- openai-community/gpt2-xl [max_new_tokens=512, seq_len=256] b8: prefill_fallback
- openai-community/gpt2-xl [max_new_tokens=512, seq_len=256] b16: prefill_fallback
- openai-community/gpt2-xl [max_new_tokens=512, seq_len=512] b1: prefill_fallback
- openai-community/gpt2-xl [max_new_tokens=512, seq_len=512] b8: prefill_fallback
- openai-community/gpt2-xl [max_new_tokens=512, seq_len=512] b16: prefill_fallback
- 실측 `oom` 행 29개 (대조 대상 아님): facebook/opt-125m [max_new_tokens=128, seq_len=512] b128, facebook/opt-125m [max_new_tokens=256, seq_len=512] b128, facebook/opt-125m [max_new_tokens=512, seq_len=512] b128, google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=128] b64, google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=256] b64, google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=512] b32, google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=128] b64, google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=256] b32, google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=512] b32, google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=128] b32, google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=256] b32, google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=512] b16, openai-community/gpt2-medium [max_new_tokens=128, seq_len=512] b128, openai-community/gpt2-medium [max_new_tokens=256, seq_len=512] b128, openai-community/gpt2-medium [max_new_tokens=512, seq_len=128] b128, openai-community/gpt2-medium [max_new_tokens=512, seq_len=256] b128, openai-community/gpt2-medium [max_new_tokens=512, seq_len=512] b128, openai-community/gpt2-xl [max_new_tokens=128, seq_len=128] b128, openai-community/gpt2-xl [max_new_tokens=128, seq_len=256] b64, openai-community/gpt2-xl [max_new_tokens=128, seq_len=512] b32 …
- 실측 `skipped_oom` 행 29개 (대조 대상 아님): google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=128] b128, google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=256] b128, google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=512] b64, google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=512] b128, google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=128] b128, google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=256] b64, google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=256] b128, google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=512] b64, google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=512] b128, google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=128] b64, google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=128] b128, google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=256] b64, google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=256] b128, google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=512] b32, google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=512] b64, google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=512] b128, openai-community/gpt2-xl [max_new_tokens=128, seq_len=256] b128, openai-community/gpt2-xl [max_new_tokens=128, seq_len=512] b64, openai-community/gpt2-xl [max_new_tokens=128, seq_len=512] b128, openai-community/gpt2-xl [max_new_tokens=256, seq_len=128] b128 …

