# 대표 조건 C/A — 새 GPU 에서도 지속 하락이 없는가

C/A = `throughput_rps_steady`(대표 조건 지속 측정) ÷ `throughput_rps_single`(같은 조건 단일 요청). **GPU 판정**: 그 GPU 대표 조건들의 **C/A 중앙값**이 1±0.05 안이면 'A 로 충분', 밖이면 '이 GPU 는 C 조건 확대 필요' (D-14e, 0.05 는 임의값). **C 확대 대상 모델**: GPU 판정과 별개로, C/A 가 1±0.05 을 벗어난 모델(조건)은 아래 목록에 따로 표시한다 — 중앙값이 안에 있어도 일부 모델이 지속 하락하면 이 목록에 남는다.
대체 배치(16)로 잰 행은 `대체` 로 표시한다 (대표 배치 32 가 OOM 이었던 조건).

## GPU별 요약

| 인스턴스 | 조건 수 | C/A 중앙값 | 최소 | 최대 | GPU 판정 (중앙값 기준) | C 확대 대상 모델 수 |
|---|---|---|---|---|---|---|
| g4dn.xlarge | 13 | 0.999 | 0.989 | 1.013 | **A 로 충분** | 0 / 13 |
| g5.xlarge | 13 | 1.000 | 0.997 | 1.008 | **A 로 충분** | 0 / 13 |
| g6.xlarge | 13 | 1.002 | 0.992 | 1.020 | **A 로 충분** | 0 / 13 |
| g6e.xlarge | 13 | 1.006 | 0.979 | 1.027 | **A 로 충분** | 0 / 13 |
| g7.2xlarge | 13 | 1.001 | 0.992 | 1.037 | **A 로 충분** | 0 / 13 |
| g7e.2xlarge | 13 | 1.004 | 0.993 | 1.043 | **A 로 충분** | 0 / 13 |

## C 확대 대상 모델 (C/A 가 1±0.05 밖)

없음 — 모든 대표 조건의 C/A 가 1±0.05 안이다.

## g4dn.xlarge

| 모델 [params] | 배치 | A (요청/초) | C (요청/초) | C/A | 비고 |
|---|---|---|---|---|---|
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=256] | 32 | 4.69 | 4.68 | 0.999 | — |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=256] | 32 | 5.37 | 5.37 | 0.998 | — |
| facebook/opt-125m [max_new_tokens=128, seq_len=256] | 32 | 16.96 | 17.17 | 1.013 | — |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=128] | 32 | 2.18 | 2.17 | 0.999 | — |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=128] | 32 | 10.08 | 10.21 | 1.013 | — |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=128] | 32 | 19.63 | 19.41 | 0.989 | — |
| google/mobilenet_v2_1.0_224 [resolution=224] | 32 | 1482.58 | 1484.50 | 1.001 | — |
| google/vit-large-patch16-224 | 32 | 176.49 | 176.15 | 0.998 | — |
| microsoft/resnet-18 [resolution=224] | 32 | 2312.21 | 2313.63 | 1.001 | — |
| microsoft/resnet-50 [resolution=224] | 32 | 811.92 | 816.72 | 1.006 | — |
| openai-community/gpt2 [max_new_tokens=128, seq_len=256] | 32 | 21.51 | 21.50 | 0.999 | — |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=256] | 32 | 8.73 | 8.71 | 0.998 | — |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=256] | 32 | 2.73 | 2.72 | 0.999 | — |

## g5.xlarge

| 모델 [params] | 배치 | A (요청/초) | C (요청/초) | C/A | 비고 |
|---|---|---|---|---|---|
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=256] | 32 | 7.91 | 7.90 | 0.999 | — |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=256] | 32 | 10.38 | 10.37 | 1.000 | — |
| facebook/opt-125m [max_new_tokens=128, seq_len=256] | 32 | 24.23 | 24.20 | 0.999 | — |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=128] | 32 | 5.11 | 5.11 | 1.000 | — |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=128] | 32 | 12.23 | 12.24 | 1.000 | — |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=128] | 32 | 23.71 | 23.63 | 0.997 | — |
| google/mobilenet_v2_1.0_224 [resolution=224] | 32 | 3180.10 | 3190.74 | 1.003 | — |
| google/vit-large-patch16-224 | 32 | 385.77 | 386.02 | 1.001 | — |
| microsoft/resnet-18 [resolution=224] | 32 | 4890.89 | 4928.73 | 1.008 | — |
| microsoft/resnet-50 [resolution=224] | 32 | 1799.37 | 1804.26 | 1.003 | — |
| openai-community/gpt2 [max_new_tokens=128, seq_len=256] | 32 | 31.17 | 31.41 | 1.008 | — |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=256] | 32 | 16.44 | 16.41 | 0.998 | — |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=256] | 32 | 6.13 | 6.13 | 1.000 | — |

## g6.xlarge

| 모델 [params] | 배치 | A (요청/초) | C (요청/초) | C/A | 비고 |
|---|---|---|---|---|---|
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=256] | 32 | 6.26 | 6.39 | 1.020 | — |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=256] | 32 | 7.21 | 7.22 | 1.001 | — |
| facebook/opt-125m [max_new_tokens=128, seq_len=256] | 32 | 22.41 | 22.49 | 1.003 | — |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=128] | 32 | 2.84 | 2.83 | 0.999 | — |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=128] | 32 | 13.98 | 14.07 | 1.006 | — |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=128] | 32 | 26.57 | 26.62 | 1.002 | — |
| google/mobilenet_v2_1.0_224 [resolution=224] | 32 | 2895.88 | 2914.07 | 1.006 | — |
| google/vit-large-patch16-224 | 32 | 273.97 | 271.74 | 0.992 | — |
| microsoft/resnet-18 [resolution=224] | 32 | 4493.94 | 4578.58 | 1.019 | — |
| microsoft/resnet-50 [resolution=224] | 32 | 1448.20 | 1450.67 | 1.002 | — |
| openai-community/gpt2 [max_new_tokens=128, seq_len=256] | 32 | 29.28 | 29.25 | 0.999 | — |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=256] | 32 | 11.14 | 11.29 | 1.013 | — |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=256] | 32 | 3.33 | 3.32 | 0.999 | — |

## g6e.xlarge

| 모델 [params] | 배치 | A (요청/초) | C (요청/초) | C/A | 비고 |
|---|---|---|---|---|---|
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=256] | 32 | 9.51 | 9.55 | 1.004 | — |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=256] | 32 | 12.43 | 12.16 | 0.979 | — |
| facebook/opt-125m [max_new_tokens=128, seq_len=256] | 32 | 30.44 | 30.81 | 1.012 | — |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=128] | 32 | 7.00 | 7.07 | 1.010 | — |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=128] | 32 | 14.09 | 14.18 | 1.006 | — |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=128] | 32 | 25.83 | 26.12 | 1.011 | — |
| google/mobilenet_v2_1.0_224 [resolution=224] | 32 | 4504.34 | 4414.52 | 0.980 | — |
| google/vit-large-patch16-224 | 32 | 938.40 | 921.59 | 0.982 | — |
| microsoft/resnet-18 [resolution=224] | 32 | 11589.10 | 11710.76 | 1.010 | — |
| microsoft/resnet-50 [resolution=224] | 32 | 4485.87 | 4608.05 | 1.027 | — |
| openai-community/gpt2 [max_new_tokens=128, seq_len=256] | 32 | 38.03 | 37.58 | 0.988 | — |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=256] | 32 | 19.94 | 19.97 | 1.002 | — |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=256] | 32 | 9.49 | 9.56 | 1.008 | — |

## g7.2xlarge

| 모델 [params] | 배치 | A (요청/초) | C (요청/초) | C/A | 비고 |
|---|---|---|---|---|---|
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=256] | 32 | 14.96 | 14.88 | 0.994 | — |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=256] | 32 | 17.37 | 17.27 | 0.994 | — |
| facebook/opt-125m [max_new_tokens=128, seq_len=256] | 32 | 44.90 | 44.96 | 1.001 | — |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=128] | 32 | 6.82 | 6.77 | 0.992 | — |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=128] | 32 | 23.21 | 23.25 | 1.002 | — |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=128] | 32 | 41.24 | 41.38 | 1.003 | — |
| google/mobilenet_v2_1.0_224 [resolution=224] | 32 | 7093.25 | 7207.22 | 1.016 | — |
| google/vit-large-patch16-224 | 32 | 745.00 | 747.08 | 1.003 | — |
| microsoft/resnet-18 [resolution=224] | 32 | 8534.15 | 8853.68 | 1.037 | — |
| microsoft/resnet-50 [resolution=224] | 32 | 2847.05 | 2878.08 | 1.011 | — |
| openai-community/gpt2 [max_new_tokens=128, seq_len=256] | 32 | 59.06 | 58.98 | 0.999 | — |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=256] | 32 | 24.38 | 24.22 | 0.993 | — |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=256] | 32 | 7.70 | 7.69 | 0.999 | — |

## g7e.2xlarge

| 모델 [params] | 배치 | A (요청/초) | C (요청/초) | C/A | 비고 |
|---|---|---|---|---|---|
| Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=256] | 32 | 17.92 | 17.90 | 0.999 | — |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=256] | 32 | 22.93 | 22.77 | 0.993 | — |
| facebook/opt-125m [max_new_tokens=128, seq_len=256] | 32 | 56.98 | 57.21 | 1.004 | — |
| google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=128] | 32 | 13.03 | 13.37 | 1.026 | — |
| google-t5/t5-base [encoder_seq_len=256, max_new_tokens=128] | 32 | 25.79 | 25.82 | 1.001 | — |
| google-t5/t5-small [encoder_seq_len=256, max_new_tokens=128] | 32 | 45.30 | 45.98 | 1.015 | — |
| google/mobilenet_v2_1.0_224 [resolution=224] | 32 | 8814.40 | 9196.77 | 1.043 | — |
| google/vit-large-patch16-224 | 32 | 1861.31 | 1862.88 | 1.001 | — |
| microsoft/resnet-18 [resolution=224] | 32 | 17814.82 | 18028.09 | 1.012 | — |
| microsoft/resnet-50 [resolution=224] | 32 | 6884.35 | 6916.30 | 1.005 | — |
| openai-community/gpt2 [max_new_tokens=128, seq_len=256] | 32 | 68.29 | 68.76 | 1.007 | — |
| openai-community/gpt2-medium [max_new_tokens=128, seq_len=256] | 32 | 38.93 | 39.03 | 1.003 | — |
| openai-community/gpt2-xl [max_new_tokens=128, seq_len=256] | 32 | 15.93 | 15.94 | 1.001 | — |

지연은 배치 하나의 처리 시간이다. 요청이 대기열에서 기다리는 시간은 포함하지 않는다.
