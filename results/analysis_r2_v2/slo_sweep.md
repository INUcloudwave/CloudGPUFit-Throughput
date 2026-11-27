# SLO 를 풀수록 최적 배치·1위 GPU 가 어떻게 바뀌나

SLO 판정에는 2라운드는 측정 5회의 최대값(`latency_max_ms`), 1라운드는 측정 50회의 p90 을 쓴다. SLO 단계 값(출력 토큰당 25·50·100ms, 이미지 50·100ms)은 **임의로 정한 값이다 (J5)**. 지연은 배치 하나의 처리 시간이다. 요청이 대기열에서 기다리는 시간은 포함하지 않는다. 2라운드 처리량은 단일 요청 측정(A) 5회 중앙값이다.

## Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=128] (generate)

| SLO | g4dn.xlarge 최적 배치 | g5.xlarge 최적 배치 | g6.xlarge 최적 배치 | g6e.xlarge 최적 배치 | g7.2xlarge 최적 배치 | g7e.2xlarge 최적 배치 | 비용 1위 |
|---|---|---|---|---|---|---|---|
| 25ms/token | 없음 | 없음 | b1 | b1 | b64 | b128 | g7e.2xlarge |
| 50ms/token | b32 | b128 | b64 | b128 | b128 | b128 | g5.xlarge |
| 100ms/token | b64 | b128 | b128 | b128 | b128 | b128 | g5.xlarge |
| 없음 | b128 | b128 | b128 | b128 | b128 | b128 | g5.xlarge |

## Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=256] (generate)

| SLO | g4dn.xlarge 최적 배치 | g5.xlarge 최적 배치 | g6.xlarge 최적 배치 | g6e.xlarge 최적 배치 | g7.2xlarge 최적 배치 | g7e.2xlarge 최적 배치 | 비용 1위 |
|---|---|---|---|---|---|---|---|
| 25ms/token | 없음 | 없음 | b1 | b8 | b32 | b128 | g7e.2xlarge |
| 50ms/token | b16 | b64 | b32 | b128 | b64 | b128 | g6e.xlarge |
| 100ms/token | b64 | b128 | b64 | b128 | b128 | b128 | g5.xlarge |
| 없음 | b128 | b128 | b128 | b128 | b128 | b128 | g5.xlarge |

## Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=512] (generate)

| SLO | g4dn.xlarge 최적 배치 | g5.xlarge 최적 배치 | g6.xlarge 최적 배치 | g6e.xlarge 최적 배치 | g7.2xlarge 최적 배치 | g7e.2xlarge 최적 배치 | 비용 1위 |
|---|---|---|---|---|---|---|---|
| 25ms/token | 없음 | 없음 | b1 | b1 | b32 | b64 | g7e.2xlarge |
| 50ms/token | b16 | b32 | b16 | b64 | b64 | b128 | g7e.2xlarge |
| 100ms/token | b32 | b64 | b32 | b128 | b128 | b128 | g5.xlarge |
| 없음 | b128 | b128 | b128 | b128 | b128 | b128 | g5.xlarge |

## Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=128] (generate)

| SLO | g4dn.xlarge 최적 배치 | g5.xlarge 최적 배치 | g6.xlarge 최적 배치 | g6e.xlarge 최적 배치 | g7.2xlarge 최적 배치 | g7e.2xlarge 최적 배치 | 비용 1위 |
|---|---|---|---|---|---|---|---|
| 25ms/token | 없음 | 없음 | b1 | b8 | b64 | b128 | g7e.2xlarge |
| 50ms/token | b32 | b64 | b32 | b128 | b128 | b128 | g6e.xlarge |
| 100ms/token | b64 | b128 | b128 | b128 | b128 | b128 | g5.xlarge |
| 없음 | b128 | b128 | b128 | b128 | b128 | b128 | g5.xlarge |

## Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=256] (generate)

| SLO | g4dn.xlarge 최적 배치 | g5.xlarge 최적 배치 | g6.xlarge 최적 배치 | g6e.xlarge 최적 배치 | g7.2xlarge 최적 배치 | g7e.2xlarge 최적 배치 | 비용 1위 |
|---|---|---|---|---|---|---|---|
| 25ms/token | 없음 | 없음 | b1 | b1 | b32 | b64 | g7e.2xlarge |
| 50ms/token | b16 | b64 | b32 | b128 | b64 | b128 | g5.xlarge |
| 100ms/token | b64 | b128 | b64 | b128 | b128 | b128 | g5.xlarge |
| 없음 | b128 | b128 | b128 | b128 | b128 | b128 | g5.xlarge |

## Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=512] (generate)

| SLO | g4dn.xlarge 최적 배치 | g5.xlarge 최적 배치 | g6.xlarge 최적 배치 | g6e.xlarge 최적 배치 | g7.2xlarge 최적 배치 | g7e.2xlarge 최적 배치 | 비용 1위 |
|---|---|---|---|---|---|---|---|
| 25ms/token | 없음 | 없음 | b1 | b8 | b32 | b64 | g7e.2xlarge |
| 50ms/token | b16 | b32 | b16 | b64 | b64 | b128 | g7e.2xlarge |
| 100ms/token | b32 | b64 | b32 | b128 | b128 | b128 | g5.xlarge |
| 없음 | b128 | b128 | b128 | b128 | b128 | b128 | g5.xlarge |

## Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=128] (generate)

| SLO | g4dn.xlarge 최적 배치 | g5.xlarge 최적 배치 | g6.xlarge 최적 배치 | g6e.xlarge 최적 배치 | g7.2xlarge 최적 배치 | g7e.2xlarge 최적 배치 | 비용 1위 |
|---|---|---|---|---|---|---|---|
| 25ms/token | 없음 | 없음 | b1 | b8 | b32 | b128 | g7e.2xlarge |
| 50ms/token | b16 | b64 | b32 | b128 | b128 | b128 | g5.xlarge |
| 100ms/token | b64 | b128 | b64 | b128 | b128 | b128 | g5.xlarge |
| 없음 | b128 | b128 | b128 | b128 | b128 | b128 | g5.xlarge |

## Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=256] (generate)

| SLO | g4dn.xlarge 최적 배치 | g5.xlarge 최적 배치 | g6.xlarge 최적 배치 | g6e.xlarge 최적 배치 | g7.2xlarge 최적 배치 | g7e.2xlarge 최적 배치 | 비용 1위 |
|---|---|---|---|---|---|---|---|
| 25ms/token | 없음 | 없음 | b1 | b32 | b32 | b64 | g7e.2xlarge |
| 50ms/token | b16 | b64 | b32 | b64 | b64 | b128 | g5.xlarge |
| 100ms/token | b32 | b128 | b64 | b128 | b128 | b128 | g5.xlarge |
| 없음 | b128 | b128 | b128 | b128 | b128 | b128 | g5.xlarge |

## Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=512] (generate)

| SLO | g4dn.xlarge 최적 배치 | g5.xlarge 최적 배치 | g6.xlarge 최적 배치 | g6e.xlarge 최적 배치 | g7.2xlarge 최적 배치 | g7e.2xlarge 최적 배치 | 비용 1위 |
|---|---|---|---|---|---|---|---|
| 25ms/token | 없음 | 없음 | b1 | b1 | b16 | b64 | g7e.2xlarge |
| 50ms/token | b16 | b32 | b16 | b64 | b64 | b128 | g7e.2xlarge |
| 100ms/token | b32 | b64 | b32 | b128 | b128 | b128 | g5.xlarge |
| 없음 | b128 | b128 | b128 | b128 | b128 | b128 | g5.xlarge |

## TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=128] (generate)

| SLO | g4dn.xlarge 최적 배치 | g5.xlarge 최적 배치 | g6.xlarge 최적 배치 | g6e.xlarge 최적 배치 | g7.2xlarge 최적 배치 | g7e.2xlarge 최적 배치 | 비용 1위 |
|---|---|---|---|---|---|---|---|
| 25ms/token | b1 | b32 | b32 | b128 | b64 | b128 | g7e.2xlarge |
| 50ms/token | b32 | b128 | b64 | b128 | b128 | b128 | g5.xlarge |
| 100ms/token | b128 | b128 | b128 | b128 | b128 | b128 | g5.xlarge |
| 없음 | b128 | b128 | b128 | b128 | b128 | b128 | g5.xlarge |

## TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=256] (generate)

| SLO | g4dn.xlarge 최적 배치 | g5.xlarge 최적 배치 | g6.xlarge 최적 배치 | g6e.xlarge 최적 배치 | g7.2xlarge 최적 배치 | g7e.2xlarge 최적 배치 | 비용 1위 |
|---|---|---|---|---|---|---|---|
| 25ms/token | b1 | b32 | b16 | b64 | b64 | b128 | g7e.2xlarge |
| 50ms/token | b32 | b64 | b32 | b128 | b128 | b128 | g7e.2xlarge |
| 100ms/token | b64 | b128 | b64 | b128 | b128 | b128 | g5.xlarge |
| 없음 | b128 | b128 | b128 | b128 | b128 | b128 | g5.xlarge |

## TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=512] (generate)

| SLO | g4dn.xlarge 최적 배치 | g5.xlarge 최적 배치 | g6.xlarge 최적 배치 | g6e.xlarge 최적 배치 | g7.2xlarge 최적 배치 | g7e.2xlarge 최적 배치 | 비용 1위 |
|---|---|---|---|---|---|---|---|
| 25ms/token | b1 | b16 | b8 | b32 | b32 | b64 | g7e.2xlarge |
| 50ms/token | b16 | b32 | b16 | b64 | b64 | b128 | g7e.2xlarge |
| 100ms/token | b32 | b64 | b64 | b128 | b128 | b128 | g7e.2xlarge |
| 없음 | b128 | b128 | b128 | b128 | b128 | b128 | g5.xlarge |

## TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=128] (generate)

| SLO | g4dn.xlarge 최적 배치 | g5.xlarge 최적 배치 | g6.xlarge 최적 배치 | g6e.xlarge 최적 배치 | g7.2xlarge 최적 배치 | g7e.2xlarge 최적 배치 | 비용 1위 |
|---|---|---|---|---|---|---|---|
| 25ms/token | b1 | b32 | b16 | b64 | b64 | b128 | g7e.2xlarge |
| 50ms/token | b32 | b128 | b64 | b128 | b128 | b128 | g5.xlarge |
| 100ms/token | b64 | b128 | b128 | b128 | b128 | b128 | g5.xlarge |
| 없음 | b128 | b128 | b128 | b128 | b128 | b128 | g5.xlarge |

## TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=256] (generate)

| SLO | g4dn.xlarge 최적 배치 | g5.xlarge 최적 배치 | g6.xlarge 최적 배치 | g6e.xlarge 최적 배치 | g7.2xlarge 최적 배치 | g7e.2xlarge 최적 배치 | 비용 1위 |
|---|---|---|---|---|---|---|---|
| 25ms/token | b1 | b32 | b16 | b64 | b32 | b128 | g7e.2xlarge |
| 50ms/token | b32 | b64 | b32 | b128 | b128 | b128 | g7e.2xlarge |
| 100ms/token | b64 | b128 | b64 | b128 | b128 | b128 | g5.xlarge |
| 없음 | b128 | b128 | b128 | b128 | b128 | b128 | g5.xlarge |

## TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=512] (generate)

| SLO | g4dn.xlarge 최적 배치 | g5.xlarge 최적 배치 | g6.xlarge 최적 배치 | g6e.xlarge 최적 배치 | g7.2xlarge 최적 배치 | g7e.2xlarge 최적 배치 | 비용 1위 |
|---|---|---|---|---|---|---|---|
| 25ms/token | b1 | b16 | b8 | b32 | b32 | b64 | g7e.2xlarge |
| 50ms/token | b16 | b32 | b16 | b64 | b64 | b128 | g7e.2xlarge |
| 100ms/token | b32 | b128 | b64 | b128 | b128 | b128 | g5.xlarge |
| 없음 | b128 | b128 | b128 | b128 | b128 | b128 | g5.xlarge |

## TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=128] (generate)

| SLO | g4dn.xlarge 최적 배치 | g5.xlarge 최적 배치 | g6.xlarge 최적 배치 | g6e.xlarge 최적 배치 | g7.2xlarge 최적 배치 | g7e.2xlarge 최적 배치 | 비용 1위 |
|---|---|---|---|---|---|---|---|
| 25ms/token | b1 | b32 | b16 | b64 | b32 | b128 | g7e.2xlarge |
| 50ms/token | b32 | b64 | b32 | b128 | b128 | b128 | g7e.2xlarge |
| 100ms/token | b64 | b128 | b64 | b128 | b128 | b128 | g5.xlarge |
| 없음 | b128 | b128 | b128 | b128 | b128 | b128 | g5.xlarge |

## TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=256] (generate)

| SLO | g4dn.xlarge 최적 배치 | g5.xlarge 최적 배치 | g6.xlarge 최적 배치 | g6e.xlarge 최적 배치 | g7.2xlarge 최적 배치 | g7e.2xlarge 최적 배치 | 비용 1위 |
|---|---|---|---|---|---|---|---|
| 25ms/token | b1 | b16 | b8 | b32 | b32 | b64 | g7e.2xlarge |
| 50ms/token | b16 | b64 | b32 | b64 | b64 | b128 | g5.xlarge |
| 100ms/token | b64 | b128 | b64 | b128 | b128 | b128 | g5.xlarge |
| 없음 | b128 | b128 | b128 | b128 | b128 | b128 | g5.xlarge |

## TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=512] (generate)

| SLO | g4dn.xlarge 최적 배치 | g5.xlarge 최적 배치 | g6.xlarge 최적 배치 | g6e.xlarge 최적 배치 | g7.2xlarge 최적 배치 | g7e.2xlarge 최적 배치 | 비용 1위 |
|---|---|---|---|---|---|---|---|
| 25ms/token | b1 | b16 | b8 | b32 | b32 | b64 | g7e.2xlarge |
| 50ms/token | b16 | b32 | b16 | b64 | b64 | b128 | g7e.2xlarge |
| 100ms/token | b32 | b64 | b32 | b128 | b128 | b128 | g5.xlarge |
| 없음 | b128 | b128 | b128 | b128 | b128 | b128 | g5.xlarge |

## facebook/opt-125m [max_new_tokens=128, seq_len=128] (generate)

| SLO | g4dn.xlarge 최적 배치 | g5.xlarge 최적 배치 | g6.xlarge 최적 배치 | g6e.xlarge 최적 배치 | g7.2xlarge 최적 배치 | g7e.2xlarge 최적 배치 | 비용 1위 |
|---|---|---|---|---|---|---|---|
| 25ms/token | b128 | b128 | b128 | b128 | b128 | b128 | g4dn.xlarge |
| 50ms/token | b128 | b128 | b128 | b128 | b128 | b128 | g4dn.xlarge |
| 100ms/token | b128 | b128 | b128 | b128 | b128 | b128 | g4dn.xlarge |
| 없음 | b128 | b128 | b128 | b128 | b128 | b128 | g4dn.xlarge |

## facebook/opt-125m [max_new_tokens=128, seq_len=256] (generate)

| SLO | g4dn.xlarge 최적 배치 | g5.xlarge 최적 배치 | g6.xlarge 최적 배치 | g6e.xlarge 최적 배치 | g7.2xlarge 최적 배치 | g7e.2xlarge 최적 배치 | 비용 1위 |
|---|---|---|---|---|---|---|---|
| 25ms/token | b64 | b128 | b64 | b128 | b128 | b128 | g5.xlarge |
| 50ms/token | b128 | b128 | b128 | b128 | b128 | b128 | g5.xlarge |
| 100ms/token | b128 | b128 | b128 | b128 | b128 | b128 | g5.xlarge |
| 없음 | b128 | b128 | b128 | b128 | b128 | b128 | g5.xlarge |

## facebook/opt-125m [max_new_tokens=128, seq_len=512] (generate)

| SLO | g4dn.xlarge 최적 배치 | g5.xlarge 최적 배치 | g6.xlarge 최적 배치 | g6e.xlarge 최적 배치 | g7.2xlarge 최적 배치 | g7e.2xlarge 최적 배치 | 비용 1위 |
|---|---|---|---|---|---|---|---|
| 25ms/token | b32 | b64 | b32 | b128 | b128 | b128 | g7e.2xlarge |
| 50ms/token | b64 | b128 | b128 | b128 | b128 | b128 | g5.xlarge |
| 100ms/token | b64 | b128 | b128 | b128 | b128 | b128 | g5.xlarge |
| 없음 | b64 | b128 | b128 | b128 | b128 | b128 | g5.xlarge |

## facebook/opt-125m [max_new_tokens=256, seq_len=128] (generate)

| SLO | g4dn.xlarge 최적 배치 | g5.xlarge 최적 배치 | g6.xlarge 최적 배치 | g6e.xlarge 최적 배치 | g7.2xlarge 최적 배치 | g7e.2xlarge 최적 배치 | 비용 1위 |
|---|---|---|---|---|---|---|---|
| 25ms/token | b64 | b128 | b128 | b128 | b128 | b128 | g5.xlarge |
| 50ms/token | b128 | b128 | b128 | b128 | b128 | b128 | g4dn.xlarge |
| 100ms/token | b128 | b128 | b128 | b128 | b128 | b128 | g4dn.xlarge |
| 없음 | b128 | b128 | b128 | b128 | b128 | b128 | g4dn.xlarge |

## facebook/opt-125m [max_new_tokens=256, seq_len=256] (generate)

| SLO | g4dn.xlarge 최적 배치 | g5.xlarge 최적 배치 | g6.xlarge 최적 배치 | g6e.xlarge 최적 배치 | g7.2xlarge 최적 배치 | g7e.2xlarge 최적 배치 | 비용 1위 |
|---|---|---|---|---|---|---|---|
| 25ms/token | b64 | b128 | b64 | b128 | b128 | b128 | g5.xlarge |
| 50ms/token | b128 | b128 | b128 | b128 | b128 | b128 | g5.xlarge |
| 100ms/token | b128 | b128 | b128 | b128 | b128 | b128 | g5.xlarge |
| 없음 | b128 | b128 | b128 | b128 | b128 | b128 | g5.xlarge |

## facebook/opt-125m [max_new_tokens=256, seq_len=512] (generate)

| SLO | g4dn.xlarge 최적 배치 | g5.xlarge 최적 배치 | g6.xlarge 최적 배치 | g6e.xlarge 최적 배치 | g7.2xlarge 최적 배치 | g7e.2xlarge 최적 배치 | 비용 1위 |
|---|---|---|---|---|---|---|---|
| 25ms/token | b32 | b64 | b32 | b128 | b128 | b128 | g7e.2xlarge |
| 50ms/token | b64 | b128 | b128 | b128 | b128 | b128 | g5.xlarge |
| 100ms/token | b64 | b128 | b128 | b128 | b128 | b128 | g5.xlarge |
| 없음 | b64 | b128 | b128 | b128 | b128 | b128 | g5.xlarge |

## facebook/opt-125m [max_new_tokens=512, seq_len=128] (generate)

| SLO | g4dn.xlarge 최적 배치 | g5.xlarge 최적 배치 | g6.xlarge 최적 배치 | g6e.xlarge 최적 배치 | g7.2xlarge 최적 배치 | g7e.2xlarge 최적 배치 | 비용 1위 |
|---|---|---|---|---|---|---|---|
| 25ms/token | b64 | b128 | b64 | b128 | b128 | b128 | g5.xlarge |
| 50ms/token | b128 | b128 | b128 | b128 | b128 | b128 | g5.xlarge |
| 100ms/token | b128 | b128 | b128 | b128 | b128 | b128 | g5.xlarge |
| 없음 | b128 | b128 | b128 | b128 | b128 | b128 | g5.xlarge |

## facebook/opt-125m [max_new_tokens=512, seq_len=256] (generate)

| SLO | g4dn.xlarge 최적 배치 | g5.xlarge 최적 배치 | g6.xlarge 최적 배치 | g6e.xlarge 최적 배치 | g7.2xlarge 최적 배치 | g7e.2xlarge 최적 배치 | 비용 1위 |
|---|---|---|---|---|---|---|---|
| 25ms/token | b32 | b128 | b64 | b128 | b128 | b128 | g5.xlarge |
| 50ms/token | b64 | b128 | b128 | b128 | b128 | b128 | g5.xlarge |
| 100ms/token | b128 | b128 | b128 | b128 | b128 | b128 | g5.xlarge |
| 없음 | b128 | b128 | b128 | b128 | b128 | b128 | g5.xlarge |

## facebook/opt-125m [max_new_tokens=512, seq_len=512] (generate)

| SLO | g4dn.xlarge 최적 배치 | g5.xlarge 최적 배치 | g6.xlarge 최적 배치 | g6e.xlarge 최적 배치 | g7.2xlarge 최적 배치 | g7e.2xlarge 최적 배치 | 비용 1위 |
|---|---|---|---|---|---|---|---|
| 25ms/token | b32 | b64 | b32 | b128 | b128 | b128 | g5.xlarge |
| 50ms/token | b64 | b128 | b64 | b128 | b128 | b128 | g5.xlarge |
| 100ms/token | b64 | b128 | b128 | b128 | b128 | b128 | g5.xlarge |
| 없음 | b64 | b128 | b128 | b128 | b128 | b128 | g5.xlarge |

## google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=128] (generate)

| SLO | g4dn.xlarge 최적 배치 | g5.xlarge 최적 배치 | g6.xlarge 최적 배치 | g6e.xlarge 최적 배치 | g7.2xlarge 최적 배치 | g7e.2xlarge 최적 배치 | 비용 1위 |
|---|---|---|---|---|---|---|---|
| 25ms/token | 없음 | 없음 | 없음 | 없음 | b32 | b64 | g7e.2xlarge |
| 50ms/token | b16 | b32 | b16 | b64 | b64 | b128 | g7e.2xlarge |
| 100ms/token | b32 | b64 | b64 | b128 | b128 | b128 | g5.xlarge |
| 없음 | b32 | b64 | b64 | b128 | b128 | b128 | g5.xlarge |

## google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=256] (generate)

| SLO | g4dn.xlarge 최적 배치 | g5.xlarge 최적 배치 | g6.xlarge 최적 배치 | g6e.xlarge 최적 배치 | g7.2xlarge 최적 배치 | g7e.2xlarge 최적 배치 | 비용 1위 |
|---|---|---|---|---|---|---|---|
| 25ms/token | 없음 | 없음 | 없음 | 없음 | b16 | b64 | g7e.2xlarge |
| 50ms/token | b8 | b32 | b16 | b64 | b64 | b128 | g7e.2xlarge |
| 100ms/token | b32 | b64 | b32 | b128 | b64 | b128 | g5.xlarge |
| 없음 | b32 | b64 | b64 | b128 | b64 | b128 | g5.xlarge |

## google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=512] (generate)

| SLO | g4dn.xlarge 최적 배치 | g5.xlarge 최적 배치 | g6.xlarge 최적 배치 | g6e.xlarge 최적 배치 | g7.2xlarge 최적 배치 | g7e.2xlarge 최적 배치 | 비용 1위 |
|---|---|---|---|---|---|---|---|
| 25ms/token | 없음 | 없음 | 없음 | 없음 | b16 | b32 | g7e.2xlarge |
| 50ms/token | b8 | b16 | b16 | b32 | b32 | b64 | g7e.2xlarge |
| 100ms/token | b16 | b32 | b32 | b64 | b32 | b128 | g5.xlarge |
| 없음 | b16 | b32 | b32 | b64 | b32 | b128 | g5.xlarge |

## google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=128] (generate)

| SLO | g4dn.xlarge 최적 배치 | g5.xlarge 최적 배치 | g6.xlarge 최적 배치 | g6e.xlarge 최적 배치 | g7.2xlarge 최적 배치 | g7e.2xlarge 최적 배치 | 비용 1위 |
|---|---|---|---|---|---|---|---|
| 25ms/token | 없음 | 없음 | 없음 | 없음 | b16 | b32 | g7e.2xlarge |
| 50ms/token | b8 | b32 | b16 | b32 | b32 | b64 | g5.xlarge |
| 100ms/token | b16 | b64 | b32 | b64 | b64 | b128 | g5.xlarge |
| 없음 | b32 | b64 | b64 | b128 | b64 | b128 | g5.xlarge |

## google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=256] (generate)

| SLO | g4dn.xlarge 최적 배치 | g5.xlarge 최적 배치 | g6.xlarge 최적 배치 | g6e.xlarge 최적 배치 | g7.2xlarge 최적 배치 | g7e.2xlarge 최적 배치 | 비용 1위 |
|---|---|---|---|---|---|---|---|
| 25ms/token | 없음 | 없음 | 없음 | 없음 | b16 | b32 | g7e.2xlarge |
| 50ms/token | b8 | b16 | b8 | b32 | b32 | b64 | g7e.2xlarge |
| 100ms/token | b16 | b32 | b32 | b64 | b64 | b128 | g5.xlarge |
| 없음 | b16 | b32 | b32 | b128 | b64 | b128 | g5.xlarge |

## google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=512] (generate)

| SLO | g4dn.xlarge 최적 배치 | g5.xlarge 최적 배치 | g6.xlarge 최적 배치 | g6e.xlarge 최적 배치 | g7.2xlarge 최적 배치 | g7e.2xlarge 최적 배치 | 비용 1위 |
|---|---|---|---|---|---|---|---|
| 25ms/token | 없음 | 없음 | 없음 | 없음 | b8 | b32 | g7e.2xlarge |
| 50ms/token | b1 | b16 | b8 | b32 | b32 | b64 | g7e.2xlarge |
| 100ms/token | b16 | b32 | b16 | b64 | b32 | b128 | g5.xlarge |
| 없음 | b16 | b32 | b32 | b64 | b32 | b128 | g5.xlarge |

## google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=128] (generate)

| SLO | g4dn.xlarge 최적 배치 | g5.xlarge 최적 배치 | g6.xlarge 최적 배치 | g6e.xlarge 최적 배치 | g7.2xlarge 최적 배치 | g7e.2xlarge 최적 배치 | 비용 1위 |
|---|---|---|---|---|---|---|---|
| 25ms/token | 없음 | 없음 | 없음 | 없음 | b8 | b16 | g7e.2xlarge |
| 50ms/token | b1 | b16 | b8 | b16 | b16 | b32 | g5.xlarge |
| 100ms/token | b8 | b32 | b16 | b32 | b32 | b64 | g5.xlarge |
| 없음 | b16 | b32 | b32 | b64 | b64 | b128 | g5.xlarge |

## google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=256] (generate)

| SLO | g4dn.xlarge 최적 배치 | g5.xlarge 최적 배치 | g6.xlarge 최적 배치 | g6e.xlarge 최적 배치 | g7.2xlarge 최적 배치 | g7e.2xlarge 최적 배치 | 비용 1위 |
|---|---|---|---|---|---|---|---|
| 25ms/token | 없음 | 없음 | 없음 | 없음 | b8 | b16 | g7e.2xlarge |
| 50ms/token | b1 | b16 | b8 | b16 | b16 | b32 | g5.xlarge |
| 100ms/token | b8 | b32 | b16 | b32 | b32 | b64 | g5.xlarge |
| 없음 | b16 | b32 | b32 | b64 | b32 | b128 | g5.xlarge |

## google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=512] (generate)

| SLO | g4dn.xlarge 최적 배치 | g5.xlarge 최적 배치 | g6.xlarge 최적 배치 | g6e.xlarge 최적 배치 | g7.2xlarge 최적 배치 | g7e.2xlarge 최적 배치 | 비용 1위 |
|---|---|---|---|---|---|---|---|
| 25ms/token | 없음 | 없음 | 없음 | 없음 | b8 | b16 | g7e.2xlarge |
| 50ms/token | b1 | b8 | b1 | b16 | b16 | b32 | g7e.2xlarge |
| 100ms/token | b8 | b16 | b16 | b32 | b32 | b64 | g5.xlarge |
| 없음 | b8 | b16 | b16 | b64 | b32 | b128 | g7e.2xlarge |

## google-t5/t5-base [encoder_seq_len=128, max_new_tokens=128] (generate)

| SLO | g4dn.xlarge 최적 배치 | g5.xlarge 최적 배치 | g6.xlarge 최적 배치 | g6e.xlarge 최적 배치 | g7.2xlarge 최적 배치 | g7e.2xlarge 최적 배치 | 비용 1위 |
|---|---|---|---|---|---|---|---|
| 25ms/token | b64 | b128 | b128 | b128 | b128 | b128 | g6.xlarge |
| 50ms/token | b128 | b128 | b128 | b128 | b128 | b128 | g4dn.xlarge |
| 100ms/token | b128 | b128 | b128 | b128 | b128 | b128 | g4dn.xlarge |
| 없음 | b128 | b128 | b128 | b128 | b128 | b128 | g4dn.xlarge |

## google-t5/t5-base [encoder_seq_len=128, max_new_tokens=256] (generate)

| SLO | g4dn.xlarge 최적 배치 | g5.xlarge 최적 배치 | g6.xlarge 최적 배치 | g6e.xlarge 최적 배치 | g7.2xlarge 최적 배치 | g7e.2xlarge 최적 배치 | 비용 1위 |
|---|---|---|---|---|---|---|---|
| 25ms/token | b64 | b128 | b128 | b128 | b128 | b128 | g6.xlarge |
| 50ms/token | b128 | b128 | b128 | b128 | b128 | b128 | g4dn.xlarge |
| 100ms/token | b128 | b128 | b128 | b128 | b128 | b128 | g4dn.xlarge |
| 없음 | b128 | b128 | b128 | b128 | b128 | b128 | g4dn.xlarge |

## google-t5/t5-base [encoder_seq_len=128, max_new_tokens=512] (generate)

| SLO | g4dn.xlarge 최적 배치 | g5.xlarge 최적 배치 | g6.xlarge 최적 배치 | g6e.xlarge 최적 배치 | g7.2xlarge 최적 배치 | g7e.2xlarge 최적 배치 | 비용 1위 |
|---|---|---|---|---|---|---|---|
| 25ms/token | b32 | b128 | b64 | b128 | b128 | b128 | g5.xlarge |
| 50ms/token | b128 | b128 | b128 | b128 | b128 | b128 | g5.xlarge |
| 100ms/token | b128 | b128 | b128 | b128 | b128 | b128 | g5.xlarge |
| 없음 | b128 | b128 | b128 | b128 | b128 | b128 | g5.xlarge |

## google-t5/t5-base [encoder_seq_len=256, max_new_tokens=128] (generate)

| SLO | g4dn.xlarge 최적 배치 | g5.xlarge 최적 배치 | g6.xlarge 최적 배치 | g6e.xlarge 최적 배치 | g7.2xlarge 최적 배치 | g7e.2xlarge 최적 배치 | 비용 1위 |
|---|---|---|---|---|---|---|---|
| 25ms/token | b32 | b128 | b64 | b128 | b128 | b128 | g5.xlarge |
| 50ms/token | b128 | b128 | b128 | b128 | b128 | b128 | g5.xlarge |
| 100ms/token | b128 | b128 | b128 | b128 | b128 | b128 | g5.xlarge |
| 없음 | b128 | b128 | b128 | b128 | b128 | b128 | g5.xlarge |

## google-t5/t5-base [encoder_seq_len=256, max_new_tokens=256] (generate)

| SLO | g4dn.xlarge 최적 배치 | g5.xlarge 최적 배치 | g6.xlarge 최적 배치 | g6e.xlarge 최적 배치 | g7.2xlarge 최적 배치 | g7e.2xlarge 최적 배치 | 비용 1위 |
|---|---|---|---|---|---|---|---|
| 25ms/token | b32 | b128 | b64 | b128 | b128 | b128 | g5.xlarge |
| 50ms/token | b128 | b128 | b128 | b128 | b128 | b128 | g5.xlarge |
| 100ms/token | b128 | b128 | b128 | b128 | b128 | b128 | g5.xlarge |
| 없음 | b128 | b128 | b128 | b128 | b128 | b128 | g5.xlarge |

## google-t5/t5-base [encoder_seq_len=256, max_new_tokens=512] (generate)

| SLO | g4dn.xlarge 최적 배치 | g5.xlarge 최적 배치 | g6.xlarge 최적 배치 | g6e.xlarge 최적 배치 | g7.2xlarge 최적 배치 | g7e.2xlarge 최적 배치 | 비용 1위 |
|---|---|---|---|---|---|---|---|
| 25ms/token | b32 | b128 | b64 | b128 | b128 | b128 | g5.xlarge |
| 50ms/token | b64 | b128 | b128 | b128 | b128 | b128 | g5.xlarge |
| 100ms/token | b128 | b128 | b128 | b128 | b128 | b128 | g5.xlarge |
| 없음 | b128 | b128 | b128 | b128 | b128 | b128 | g5.xlarge |

## google-t5/t5-base [encoder_seq_len=512, max_new_tokens=128] (generate)

| SLO | g4dn.xlarge 최적 배치 | g5.xlarge 최적 배치 | g6.xlarge 최적 배치 | g6e.xlarge 최적 배치 | g7.2xlarge 최적 배치 | g7e.2xlarge 최적 배치 | 비용 1위 |
|---|---|---|---|---|---|---|---|
| 25ms/token | b16 | b64 | b32 | b128 | b128 | b128 | g6e.xlarge |
| 50ms/token | b64 | b128 | b64 | b128 | b128 | b128 | g5.xlarge |
| 100ms/token | b128 | b128 | b128 | b128 | b128 | b128 | g5.xlarge |
| 없음 | b128 | b128 | b128 | b128 | b128 | b128 | g5.xlarge |

## google-t5/t5-base [encoder_seq_len=512, max_new_tokens=256] (generate)

| SLO | g4dn.xlarge 최적 배치 | g5.xlarge 최적 배치 | g6.xlarge 최적 배치 | g6e.xlarge 최적 배치 | g7.2xlarge 최적 배치 | g7e.2xlarge 최적 배치 | 비용 1위 |
|---|---|---|---|---|---|---|---|
| 25ms/token | b16 | b64 | b32 | b128 | b128 | b128 | g6e.xlarge |
| 50ms/token | b64 | b128 | b64 | b128 | b128 | b128 | g5.xlarge |
| 100ms/token | b128 | b128 | b64 | b128 | b128 | b128 | g5.xlarge |
| 없음 | b128 | b128 | b64 | b128 | b128 | b128 | g5.xlarge |

## google-t5/t5-base [encoder_seq_len=512, max_new_tokens=512] (generate)

| SLO | g4dn.xlarge 최적 배치 | g5.xlarge 최적 배치 | g6.xlarge 최적 배치 | g6e.xlarge 최적 배치 | g7.2xlarge 최적 배치 | g7e.2xlarge 최적 배치 | 비용 1위 |
|---|---|---|---|---|---|---|---|
| 25ms/token | b16 | b64 | b32 | b128 | b64 | b128 | g5.xlarge |
| 50ms/token | b64 | b128 | b64 | b128 | b128 | b128 | g5.xlarge |
| 100ms/token | b128 | b128 | b128 | b128 | b128 | b128 | g5.xlarge |
| 없음 | b128 | b128 | b128 | b128 | b128 | b128 | g5.xlarge |

## google-t5/t5-small [encoder_seq_len=128, max_new_tokens=128] (generate)

| SLO | g4dn.xlarge 최적 배치 | g5.xlarge 최적 배치 | g6.xlarge 최적 배치 | g6e.xlarge 최적 배치 | g7.2xlarge 최적 배치 | g7e.2xlarge 최적 배치 | 비용 1위 |
|---|---|---|---|---|---|---|---|
| 25ms/token | b128 | b128 | b128 | b128 | b128 | b128 | g4dn.xlarge |
| 50ms/token | b128 | b128 | b128 | b128 | b128 | b128 | g4dn.xlarge |
| 100ms/token | b128 | b128 | b128 | b128 | b128 | b128 | g4dn.xlarge |
| 없음 | b128 | b128 | b128 | b128 | b128 | b128 | g4dn.xlarge |

## google-t5/t5-small [encoder_seq_len=128, max_new_tokens=256] (generate)

| SLO | g4dn.xlarge 최적 배치 | g5.xlarge 최적 배치 | g6.xlarge 최적 배치 | g6e.xlarge 최적 배치 | g7.2xlarge 최적 배치 | g7e.2xlarge 최적 배치 | 비용 1위 |
|---|---|---|---|---|---|---|---|
| 25ms/token | b128 | b128 | b128 | b128 | b128 | b128 | g4dn.xlarge |
| 50ms/token | b128 | b128 | b128 | b128 | b128 | b128 | g4dn.xlarge |
| 100ms/token | b128 | b128 | b128 | b128 | b128 | b128 | g4dn.xlarge |
| 없음 | b128 | b128 | b128 | b128 | b128 | b128 | g4dn.xlarge |

## google-t5/t5-small [encoder_seq_len=128, max_new_tokens=512] (generate)

| SLO | g4dn.xlarge 최적 배치 | g5.xlarge 최적 배치 | g6.xlarge 최적 배치 | g6e.xlarge 최적 배치 | g7.2xlarge 최적 배치 | g7e.2xlarge 최적 배치 | 비용 1위 |
|---|---|---|---|---|---|---|---|
| 25ms/token | b128 | b128 | b128 | b128 | b128 | b128 | g4dn.xlarge |
| 50ms/token | b128 | b128 | b128 | b128 | b128 | b128 | g4dn.xlarge |
| 100ms/token | b128 | b128 | b128 | b128 | b128 | b128 | g4dn.xlarge |
| 없음 | b128 | b128 | b128 | b128 | b128 | b128 | g4dn.xlarge |

## google-t5/t5-small [encoder_seq_len=256, max_new_tokens=128] (generate)

| SLO | g4dn.xlarge 최적 배치 | g5.xlarge 최적 배치 | g6.xlarge 최적 배치 | g6e.xlarge 최적 배치 | g7.2xlarge 최적 배치 | g7e.2xlarge 최적 배치 | 비용 1위 |
|---|---|---|---|---|---|---|---|
| 25ms/token | b128 | b128 | b128 | b128 | b128 | b128 | g4dn.xlarge |
| 50ms/token | b128 | b128 | b128 | b128 | b128 | b128 | g4dn.xlarge |
| 100ms/token | b128 | b128 | b128 | b128 | b128 | b128 | g4dn.xlarge |
| 없음 | b128 | b128 | b128 | b128 | b128 | b128 | g4dn.xlarge |

## google-t5/t5-small [encoder_seq_len=256, max_new_tokens=256] (generate)

| SLO | g4dn.xlarge 최적 배치 | g5.xlarge 최적 배치 | g6.xlarge 최적 배치 | g6e.xlarge 최적 배치 | g7.2xlarge 최적 배치 | g7e.2xlarge 최적 배치 | 비용 1위 |
|---|---|---|---|---|---|---|---|
| 25ms/token | b128 | b128 | b128 | b128 | b128 | b128 | g4dn.xlarge |
| 50ms/token | b128 | b128 | b128 | b128 | b128 | b128 | g4dn.xlarge |
| 100ms/token | b128 | b128 | b128 | b128 | b128 | b128 | g4dn.xlarge |
| 없음 | b128 | b128 | b128 | b128 | b128 | b128 | g4dn.xlarge |

## google-t5/t5-small [encoder_seq_len=256, max_new_tokens=512] (generate)

| SLO | g4dn.xlarge 최적 배치 | g5.xlarge 최적 배치 | g6.xlarge 최적 배치 | g6e.xlarge 최적 배치 | g7.2xlarge 최적 배치 | g7e.2xlarge 최적 배치 | 비용 1위 |
|---|---|---|---|---|---|---|---|
| 25ms/token | b128 | b128 | b128 | b128 | b128 | b128 | g4dn.xlarge |
| 50ms/token | b128 | b128 | b128 | b128 | b128 | b128 | g4dn.xlarge |
| 100ms/token | b128 | b128 | b128 | b128 | b128 | b128 | g4dn.xlarge |
| 없음 | b128 | b128 | b128 | b128 | b128 | b128 | g4dn.xlarge |

## google-t5/t5-small [encoder_seq_len=512, max_new_tokens=128] (generate)

| SLO | g4dn.xlarge 최적 배치 | g5.xlarge 최적 배치 | g6.xlarge 최적 배치 | g6e.xlarge 최적 배치 | g7.2xlarge 최적 배치 | g7e.2xlarge 최적 배치 | 비용 1위 |
|---|---|---|---|---|---|---|---|
| 25ms/token | b64 | b128 | b128 | b128 | b128 | b128 | g5.xlarge |
| 50ms/token | b128 | b128 | b128 | b128 | b128 | b128 | g5.xlarge |
| 100ms/token | b128 | b128 | b128 | b128 | b128 | b128 | g5.xlarge |
| 없음 | b128 | b128 | b128 | b128 | b128 | b128 | g5.xlarge |

## google-t5/t5-small [encoder_seq_len=512, max_new_tokens=256] (generate)

| SLO | g4dn.xlarge 최적 배치 | g5.xlarge 최적 배치 | g6.xlarge 최적 배치 | g6e.xlarge 최적 배치 | g7.2xlarge 최적 배치 | g7e.2xlarge 최적 배치 | 비용 1위 |
|---|---|---|---|---|---|---|---|
| 25ms/token | b64 | b128 | b128 | b128 | b128 | b128 | g5.xlarge |
| 50ms/token | b128 | b128 | b128 | b128 | b128 | b128 | g5.xlarge |
| 100ms/token | b128 | b128 | b128 | b128 | b128 | b128 | g5.xlarge |
| 없음 | b128 | b128 | b128 | b128 | b128 | b128 | g5.xlarge |

## google-t5/t5-small [encoder_seq_len=512, max_new_tokens=512] (generate)

| SLO | g4dn.xlarge 최적 배치 | g5.xlarge 최적 배치 | g6.xlarge 최적 배치 | g6e.xlarge 최적 배치 | g7.2xlarge 최적 배치 | g7e.2xlarge 최적 배치 | 비용 1위 |
|---|---|---|---|---|---|---|---|
| 25ms/token | b64 | b128 | b128 | b128 | b128 | b128 | g5.xlarge |
| 50ms/token | b128 | b128 | b128 | b128 | b128 | b128 | g5.xlarge |
| 100ms/token | b128 | b128 | b128 | b128 | b128 | b128 | g5.xlarge |
| 없음 | b128 | b128 | b128 | b128 | b128 | b128 | g5.xlarge |

## google/mobilenet_v2_1.0_224 [resolution=128] (forward)

| SLO | g4dn.xlarge 최적 배치 | g5.xlarge 최적 배치 | g6.xlarge 최적 배치 | g6e.xlarge 최적 배치 | g7.2xlarge 최적 배치 | g7e.2xlarge 최적 배치 | 비용 1위 |
|---|---|---|---|---|---|---|---|
| 50ms | b64 | b128 | b64 | b128 | b128 | b128 | g6.xlarge |
| 100ms | b64 | b128 | b64 | b128 | b128 | b128 | g6.xlarge |
| 없음 | b64 | b128 | b64 | b128 | b128 | b128 | g6.xlarge |

## google/mobilenet_v2_1.0_224 [resolution=224] (forward)

| SLO | g4dn.xlarge 최적 배치 | g5.xlarge 최적 배치 | g6.xlarge 최적 배치 | g6e.xlarge 최적 배치 | g7.2xlarge 최적 배치 | g7e.2xlarge 최적 배치 | 비용 1위 |
|---|---|---|---|---|---|---|---|
| 50ms | b64 | b64 | b32 | b64 | b32 | b64 | g7e.2xlarge |
| 100ms | b64 | b64 | b32 | b64 | b32 | b64 | g7e.2xlarge |
| 없음 | b64 | b64 | b32 | b64 | b32 | b64 | g7e.2xlarge |

## google/mobilenet_v2_1.0_224 [resolution=256] (forward)

| SLO | g4dn.xlarge 최적 배치 | g5.xlarge 최적 배치 | g6.xlarge 최적 배치 | g6e.xlarge 최적 배치 | g7.2xlarge 최적 배치 | g7e.2xlarge 최적 배치 | 비용 1위 |
|---|---|---|---|---|---|---|---|
| 50ms | b16 | b64 | b16 | b64 | b32 | b64 | g7e.2xlarge |
| 100ms | b32 | b64 | b16 | b64 | b32 | b64 | g7e.2xlarge |
| 없음 | b32 | b64 | b16 | b64 | b32 | b64 | g7e.2xlarge |

## google/mobilenet_v2_1.0_224 [resolution=512] (forward)

| SLO | g4dn.xlarge 최적 배치 | g5.xlarge 최적 배치 | g6.xlarge 최적 배치 | g6e.xlarge 최적 배치 | g7.2xlarge 최적 배치 | g7e.2xlarge 최적 배치 | 비용 1위 |
|---|---|---|---|---|---|---|---|
| 50ms | b8 | b32 | b8 | b16 | b8 | b16 | g7e.2xlarge |
| 100ms | b8 | b32 | b8 | b16 | b8 | b16 | g7e.2xlarge |
| 없음 | b16 | b64 | b8 | b16 | b8 | b16 | g7e.2xlarge |

## google/vit-large-patch16-224 (forward)

| SLO | g4dn.xlarge 최적 배치 | g5.xlarge 최적 배치 | g6.xlarge 최적 배치 | g6e.xlarge 최적 배치 | g7.2xlarge 최적 배치 | g7e.2xlarge 최적 배치 | 비용 1위 |
|---|---|---|---|---|---|---|---|
| 50ms | b1 | b16 | b8 | b16 | b32 | b64 | g7e.2xlarge |
| 100ms | b16 | b32 | b8 | b64 | b32 | b128 | g7e.2xlarge |
| 없음 | b32 | b64 | b8 | b64 | b32 | b128 | g7e.2xlarge |

## microsoft/resnet-18 [resolution=128] (forward)

| SLO | g4dn.xlarge 최적 배치 | g5.xlarge 최적 배치 | g6.xlarge 최적 배치 | g6e.xlarge 최적 배치 | g7.2xlarge 최적 배치 | g7e.2xlarge 최적 배치 | 비용 1위 |
|---|---|---|---|---|---|---|---|
| 50ms | b128 | b128 | b64 | b128 | b128 | b128 | g6e.xlarge |
| 100ms | b128 | b128 | b64 | b128 | b128 | b128 | g6e.xlarge |
| 없음 | b128 | b128 | b64 | b128 | b128 | b128 | g6e.xlarge |

## microsoft/resnet-18 [resolution=224] (forward)

| SLO | g4dn.xlarge 최적 배치 | g5.xlarge 최적 배치 | g6.xlarge 최적 배치 | g6e.xlarge 최적 배치 | g7.2xlarge 최적 배치 | g7e.2xlarge 최적 배치 | 비용 1위 |
|---|---|---|---|---|---|---|---|
| 50ms | b64 | b128 | b16 | b32 | b64 | b128 | g6e.xlarge |
| 100ms | b128 | b128 | b16 | b32 | b64 | b128 | g6e.xlarge |
| 없음 | b128 | b128 | b16 | b32 | b64 | b128 | g6e.xlarge |

## microsoft/resnet-18 [resolution=256] (forward)

| SLO | g4dn.xlarge 최적 배치 | g5.xlarge 최적 배치 | g6.xlarge 최적 배치 | g6e.xlarge 최적 배치 | g7.2xlarge 최적 배치 | g7e.2xlarge 최적 배치 | 비용 1위 |
|---|---|---|---|---|---|---|---|
| 50ms | b64 | b128 | b16 | b64 | b64 | b128 | g6e.xlarge |
| 100ms | b64 | b128 | b16 | b64 | b64 | b128 | g6e.xlarge |
| 없음 | b64 | b128 | b16 | b64 | b64 | b128 | g6e.xlarge |

## microsoft/resnet-18 [resolution=512] (forward)

| SLO | g4dn.xlarge 최적 배치 | g5.xlarge 최적 배치 | g6.xlarge 최적 배치 | g6e.xlarge 최적 배치 | g7.2xlarge 최적 배치 | g7e.2xlarge 최적 배치 | 비용 1위 |
|---|---|---|---|---|---|---|---|
| 50ms | b16 | b32 | b8 | b8 | b16 | b32 | g6e.xlarge |
| 100ms | b16 | b32 | b8 | b8 | b16 | b32 | g6e.xlarge |
| 없음 | b32 | b32 | b8 | b8 | b16 | b32 | g6e.xlarge |

## microsoft/resnet-50 [resolution=128] (forward)

| SLO | g4dn.xlarge 최적 배치 | g5.xlarge 최적 배치 | g6.xlarge 최적 배치 | g6e.xlarge 최적 배치 | g7.2xlarge 최적 배치 | g7e.2xlarge 최적 배치 | 비용 1위 |
|---|---|---|---|---|---|---|---|
| 50ms | b64 | b128 | b32 | b128 | b64 | b128 | g6e.xlarge |
| 100ms | b64 | b128 | b32 | b128 | b64 | b128 | g6e.xlarge |
| 없음 | b64 | b128 | b32 | b128 | b64 | b128 | g6e.xlarge |

## microsoft/resnet-50 [resolution=224] (forward)

| SLO | g4dn.xlarge 최적 배치 | g5.xlarge 최적 배치 | g6.xlarge 최적 배치 | g6e.xlarge 최적 배치 | g7.2xlarge 최적 배치 | g7e.2xlarge 최적 배치 | 비용 1위 |
|---|---|---|---|---|---|---|---|
| 50ms | b32 | b64 | b16 | b32 | b16 | b32 | g6e.xlarge |
| 100ms | b64 | b128 | b16 | b32 | b16 | b32 | g6e.xlarge |
| 없음 | b64 | b128 | b16 | b32 | b16 | b32 | g6e.xlarge |

## microsoft/resnet-50 [resolution=256] (forward)

| SLO | g4dn.xlarge 최적 배치 | g5.xlarge 최적 배치 | g6.xlarge 최적 배치 | g6e.xlarge 최적 배치 | g7.2xlarge 최적 배치 | g7e.2xlarge 최적 배치 | 비용 1위 |
|---|---|---|---|---|---|---|---|
| 50ms | b32 | b64 | b8 | b32 | b16 | b32 | g6e.xlarge |
| 100ms | b32 | b128 | b8 | b32 | b16 | b32 | g6e.xlarge |
| 없음 | b32 | b128 | b8 | b32 | b16 | b32 | g6e.xlarge |

## microsoft/resnet-50 [resolution=512] (forward)

| SLO | g4dn.xlarge 최적 배치 | g5.xlarge 최적 배치 | g6.xlarge 최적 배치 | g6e.xlarge 최적 배치 | g7.2xlarge 최적 배치 | g7e.2xlarge 최적 배치 | 비용 1위 |
|---|---|---|---|---|---|---|---|
| 50ms | b8 | b16 | b8 | b8 | b8 | b8 | g6e.xlarge |
| 100ms | b16 | b32 | b8 | b8 | b8 | b8 | g6e.xlarge |
| 없음 | b32 | b64 | b8 | b8 | b8 | b8 | g6e.xlarge |

## openai-community/gpt2 [max_new_tokens=128, seq_len=128] (generate)

| SLO | g4dn.xlarge 최적 배치 | g5.xlarge 최적 배치 | g6.xlarge 최적 배치 | g6e.xlarge 최적 배치 | g7.2xlarge 최적 배치 | g7e.2xlarge 최적 배치 | 비용 1위 |
|---|---|---|---|---|---|---|---|
| 25ms/token | b64 | b128 | b128 | b128 | b128 | b128 | g5.xlarge |
| 50ms/token | b128 | b128 | b128 | b128 | b128 | b128 | g5.xlarge |
| 100ms/token | b128 | b128 | b128 | b128 | b128 | b128 | g5.xlarge |
| 없음 | b128 | b128 | b128 | b128 | b128 | b128 | g5.xlarge |

## openai-community/gpt2 [max_new_tokens=128, seq_len=256] (generate)

| SLO | g4dn.xlarge 최적 배치 | g5.xlarge 최적 배치 | g6.xlarge 최적 배치 | g6e.xlarge 최적 배치 | g7.2xlarge 최적 배치 | g7e.2xlarge 최적 배치 | 비용 1위 |
|---|---|---|---|---|---|---|---|
| 25ms/token | b64 | b128 | b64 | b128 | b128 | b128 | g5.xlarge |
| 50ms/token | b128 | b128 | b128 | b128 | b128 | b128 | g5.xlarge |
| 100ms/token | b128 | b128 | b128 | b128 | b128 | b128 | g5.xlarge |
| 없음 | b128 | b128 | b128 | b128 | b128 | b128 | g5.xlarge |

## openai-community/gpt2 [max_new_tokens=128, seq_len=512] (generate)

| SLO | g4dn.xlarge 최적 배치 | g5.xlarge 최적 배치 | g6.xlarge 최적 배치 | g6e.xlarge 최적 배치 | g7.2xlarge 최적 배치 | g7e.2xlarge 최적 배치 | 비용 1위 |
|---|---|---|---|---|---|---|---|
| 25ms/token | b32 | b64 | b32 | b128 | b128 | b128 | g5.xlarge |
| 50ms/token | b64 | b128 | b64 | b128 | b128 | b128 | g5.xlarge |
| 100ms/token | b64 | b128 | b128 | b128 | b128 | b128 | g5.xlarge |
| 없음 | b64 | b128 | b128 | b128 | b128 | b128 | g5.xlarge |

## openai-community/gpt2 [max_new_tokens=256, seq_len=128] (generate)

| SLO | g4dn.xlarge 최적 배치 | g5.xlarge 최적 배치 | g6.xlarge 최적 배치 | g6e.xlarge 최적 배치 | g7.2xlarge 최적 배치 | g7e.2xlarge 최적 배치 | 비용 1위 |
|---|---|---|---|---|---|---|---|
| 25ms/token | b64 | b128 | b128 | b128 | b128 | b128 | g5.xlarge |
| 50ms/token | b128 | b128 | b128 | b128 | b128 | b128 | g5.xlarge |
| 100ms/token | b128 | b128 | b128 | b128 | b128 | b128 | g5.xlarge |
| 없음 | b128 | b128 | b128 | b128 | b128 | b128 | g5.xlarge |

## openai-community/gpt2 [max_new_tokens=256, seq_len=256] (generate)

| SLO | g4dn.xlarge 최적 배치 | g5.xlarge 최적 배치 | g6.xlarge 최적 배치 | g6e.xlarge 최적 배치 | g7.2xlarge 최적 배치 | g7e.2xlarge 최적 배치 | 비용 1위 |
|---|---|---|---|---|---|---|---|
| 25ms/token | b64 | b128 | b64 | b128 | b128 | b128 | g5.xlarge |
| 50ms/token | b128 | b128 | b128 | b128 | b128 | b128 | g5.xlarge |
| 100ms/token | b128 | b128 | b128 | b128 | b128 | b128 | g5.xlarge |
| 없음 | b128 | b128 | b128 | b128 | b128 | b128 | g5.xlarge |

## openai-community/gpt2 [max_new_tokens=256, seq_len=512] (generate)

| SLO | g4dn.xlarge 최적 배치 | g5.xlarge 최적 배치 | g6.xlarge 최적 배치 | g6e.xlarge 최적 배치 | g7.2xlarge 최적 배치 | g7e.2xlarge 최적 배치 | 비용 1위 |
|---|---|---|---|---|---|---|---|
| 25ms/token | b32 | b64 | b32 | b128 | b128 | b128 | g5.xlarge |
| 50ms/token | b64 | b128 | b64 | b128 | b128 | b128 | g5.xlarge |
| 100ms/token | b64 | b128 | b64 | b128 | b128 | b128 | g5.xlarge |
| 없음 | b64 | b128 | b64 | b128 | b128 | b128 | g5.xlarge |

## openai-community/gpt2 [max_new_tokens=512, seq_len=128] (generate)

| SLO | g4dn.xlarge 최적 배치 | g5.xlarge 최적 배치 | g6.xlarge 최적 배치 | g6e.xlarge 최적 배치 | g7.2xlarge 최적 배치 | g7e.2xlarge 최적 배치 | 비용 1위 |
|---|---|---|---|---|---|---|---|
| 25ms/token | b64 | b128 | b64 | b128 | b128 | b128 | g5.xlarge |
| 50ms/token | b128 | b128 | b128 | b128 | b128 | b128 | g5.xlarge |
| 100ms/token | b128 | b128 | b128 | b128 | b128 | b128 | g5.xlarge |
| 없음 | b128 | b128 | b128 | b128 | b128 | b128 | g5.xlarge |

## openai-community/gpt2 [max_new_tokens=512, seq_len=256] (generate)

| SLO | g4dn.xlarge 최적 배치 | g5.xlarge 최적 배치 | g6.xlarge 최적 배치 | g6e.xlarge 최적 배치 | g7.2xlarge 최적 배치 | g7e.2xlarge 최적 배치 | 비용 1위 |
|---|---|---|---|---|---|---|---|
| 25ms/token | b32 | b128 | b64 | b128 | b128 | b128 | g5.xlarge |
| 50ms/token | b64 | b128 | b128 | b128 | b128 | b128 | g5.xlarge |
| 100ms/token | b128 | b128 | b128 | b128 | b128 | b128 | g5.xlarge |
| 없음 | b128 | b128 | b128 | b128 | b128 | b128 | g5.xlarge |

## openai-community/gpt2 [max_new_tokens=512, seq_len=512] (generate)

| SLO | g4dn.xlarge 최적 배치 | g5.xlarge 최적 배치 | g6.xlarge 최적 배치 | g6e.xlarge 최적 배치 | g7.2xlarge 최적 배치 | g7e.2xlarge 최적 배치 | 비용 1위 |
|---|---|---|---|---|---|---|---|
| 25ms/token | b32 | b64 | b32 | b128 | b64 | b128 | g5.xlarge |
| 50ms/token | b64 | b128 | b64 | b128 | b128 | b128 | g5.xlarge |
| 100ms/token | b64 | b128 | b128 | b128 | b128 | b128 | g5.xlarge |
| 없음 | b64 | b128 | b128 | b128 | b128 | b128 | g5.xlarge |

## openai-community/gpt2-medium [max_new_tokens=128, seq_len=128] (generate)

| SLO | g4dn.xlarge 최적 배치 | g5.xlarge 최적 배치 | g6.xlarge 최적 배치 | g6e.xlarge 최적 배치 | g7.2xlarge 최적 배치 | g7e.2xlarge 최적 배치 | 비용 1위 |
|---|---|---|---|---|---|---|---|
| 25ms/token | b32 | b64 | b32 | b128 | b128 | b128 | g6e.xlarge |
| 50ms/token | b64 | b128 | b64 | b128 | b128 | b128 | g5.xlarge |
| 100ms/token | b128 | b128 | b128 | b128 | b128 | b128 | g5.xlarge |
| 없음 | b128 | b128 | b128 | b128 | b128 | b128 | g5.xlarge |

## openai-community/gpt2-medium [max_new_tokens=128, seq_len=256] (generate)

| SLO | g4dn.xlarge 최적 배치 | g5.xlarge 최적 배치 | g6.xlarge 최적 배치 | g6e.xlarge 최적 배치 | g7.2xlarge 최적 배치 | g7e.2xlarge 최적 배치 | 비용 1위 |
|---|---|---|---|---|---|---|---|
| 25ms/token | b16 | b64 | b32 | b64 | b64 | b128 | g5.xlarge |
| 50ms/token | b32 | b128 | b64 | b128 | b128 | b128 | g5.xlarge |
| 100ms/token | b64 | b128 | b128 | b128 | b128 | b128 | g5.xlarge |
| 없음 | b128 | b128 | b128 | b128 | b128 | b128 | g5.xlarge |

## openai-community/gpt2-medium [max_new_tokens=128, seq_len=512] (generate)

| SLO | g4dn.xlarge 최적 배치 | g5.xlarge 최적 배치 | g6.xlarge 최적 배치 | g6e.xlarge 최적 배치 | g7.2xlarge 최적 배치 | g7e.2xlarge 최적 배치 | 비용 1위 |
|---|---|---|---|---|---|---|---|
| 25ms/token | b8 | b32 | b16 | b64 | b32 | b64 | g5.xlarge |
| 50ms/token | b32 | b64 | b32 | b128 | b64 | b128 | g5.xlarge |
| 100ms/token | b64 | b64 | b64 | b128 | b128 | b128 | g5.xlarge |
| 없음 | b64 | b64 | b64 | b128 | b128 | b128 | g5.xlarge |

## openai-community/gpt2-medium [max_new_tokens=256, seq_len=128] (generate)

| SLO | g4dn.xlarge 최적 배치 | g5.xlarge 최적 배치 | g6.xlarge 최적 배치 | g6e.xlarge 최적 배치 | g7.2xlarge 최적 배치 | g7e.2xlarge 최적 배치 | 비용 1위 |
|---|---|---|---|---|---|---|---|
| 25ms/token | b32 | b64 | b32 | b128 | b64 | b128 | g5.xlarge |
| 50ms/token | b64 | b128 | b64 | b128 | b128 | b128 | g5.xlarge |
| 100ms/token | b128 | b128 | b128 | b128 | b128 | b128 | g5.xlarge |
| 없음 | b128 | b128 | b128 | b128 | b128 | b128 | g5.xlarge |

## openai-community/gpt2-medium [max_new_tokens=256, seq_len=256] (generate)

| SLO | g4dn.xlarge 최적 배치 | g5.xlarge 최적 배치 | g6.xlarge 최적 배치 | g6e.xlarge 최적 배치 | g7.2xlarge 최적 배치 | g7e.2xlarge 최적 배치 | 비용 1위 |
|---|---|---|---|---|---|---|---|
| 25ms/token | b16 | b64 | b32 | b64 | b64 | b128 | g5.xlarge |
| 50ms/token | b32 | b128 | b64 | b128 | b128 | b128 | g5.xlarge |
| 100ms/token | b64 | b128 | b128 | b128 | b128 | b128 | g5.xlarge |
| 없음 | b128 | b128 | b128 | b128 | b128 | b128 | g5.xlarge |

## openai-community/gpt2-medium [max_new_tokens=256, seq_len=512] (generate)

| SLO | g4dn.xlarge 최적 배치 | g5.xlarge 최적 배치 | g6.xlarge 최적 배치 | g6e.xlarge 최적 배치 | g7.2xlarge 최적 배치 | g7e.2xlarge 최적 배치 | 비용 1위 |
|---|---|---|---|---|---|---|---|
| 25ms/token | b8 | b32 | b16 | b32 | b32 | b64 | g5.xlarge |
| 50ms/token | b32 | b64 | b32 | b128 | b64 | b128 | g5.xlarge |
| 100ms/token | b64 | b64 | b64 | b128 | b128 | b128 | g5.xlarge |
| 없음 | b64 | b64 | b64 | b128 | b128 | b128 | g5.xlarge |

## openai-community/gpt2-medium [max_new_tokens=512, seq_len=128] (generate)

| SLO | g4dn.xlarge 최적 배치 | g5.xlarge 최적 배치 | g6.xlarge 최적 배치 | g6e.xlarge 최적 배치 | g7.2xlarge 최적 배치 | g7e.2xlarge 최적 배치 | 비용 1위 |
|---|---|---|---|---|---|---|---|
| 25ms/token | b16 | b64 | b32 | b64 | b64 | b128 | g5.xlarge |
| 50ms/token | b32 | b128 | b64 | b128 | b128 | b128 | g5.xlarge |
| 100ms/token | b64 | b128 | b128 | b128 | b128 | b128 | g5.xlarge |
| 없음 | b64 | b128 | b128 | b128 | b128 | b128 | g5.xlarge |

## openai-community/gpt2-medium [max_new_tokens=512, seq_len=256] (generate)

| SLO | g4dn.xlarge 최적 배치 | g5.xlarge 최적 배치 | g6.xlarge 최적 배치 | g6e.xlarge 최적 배치 | g7.2xlarge 최적 배치 | g7e.2xlarge 최적 배치 | 비용 1위 |
|---|---|---|---|---|---|---|---|
| 25ms/token | b16 | b32 | b16 | b64 | b32 | b128 | g5.xlarge |
| 50ms/token | b32 | b64 | b32 | b128 | b128 | b128 | g5.xlarge |
| 100ms/token | b64 | b128 | b64 | b128 | b128 | b128 | g5.xlarge |
| 없음 | b64 | b128 | b128 | b128 | b128 | b128 | g5.xlarge |

## openai-community/gpt2-medium [max_new_tokens=512, seq_len=512] (generate)

| SLO | g4dn.xlarge 최적 배치 | g5.xlarge 최적 배치 | g6.xlarge 최적 배치 | g6e.xlarge 최적 배치 | g7.2xlarge 최적 배치 | g7e.2xlarge 최적 배치 | 비용 1위 |
|---|---|---|---|---|---|---|---|
| 25ms/token | b8 | b32 | b16 | b32 | b32 | b64 | g5.xlarge |
| 50ms/token | b16 | b64 | b32 | b64 | b64 | b128 | g5.xlarge |
| 100ms/token | b32 | b64 | b64 | b128 | b128 | b128 | g5.xlarge |
| 없음 | b64 | b64 | b64 | b128 | b128 | b128 | g5.xlarge |

## openai-community/gpt2-xl [max_new_tokens=128, seq_len=128] (generate)

| SLO | g4dn.xlarge 최적 배치 | g5.xlarge 최적 배치 | g6.xlarge 최적 배치 | g6e.xlarge 최적 배치 | g7.2xlarge 최적 배치 | g7e.2xlarge 최적 배치 | 비용 1위 |
|---|---|---|---|---|---|---|---|
| 25ms/token | 없음 | 없음 | b8 | b32 | b32 | b64 | g7e.2xlarge |
| 50ms/token | b16 | b64 | b16 | b64 | b64 | b128 | g5.xlarge |
| 100ms/token | b32 | b64 | b64 | b128 | b128 | b128 | g5.xlarge |
| 없음 | b64 | b64 | b64 | b128 | b128 | b128 | g5.xlarge |

## openai-community/gpt2-xl [max_new_tokens=128, seq_len=256] (generate)

| SLO | g4dn.xlarge 최적 배치 | g5.xlarge 최적 배치 | g6.xlarge 최적 배치 | g6e.xlarge 최적 배치 | g7.2xlarge 최적 배치 | g7e.2xlarge 최적 배치 | 비용 1위 |
|---|---|---|---|---|---|---|---|
| 25ms/token | 없음 | 없음 | b1 | b16 | b16 | b32 | g7e.2xlarge |
| 50ms/token | b8 | b32 | b16 | b64 | b32 | b128 | g7e.2xlarge |
| 100ms/token | b32 | b64 | b32 | b128 | b64 | b128 | g5.xlarge |
| 없음 | b32 | b64 | b64 | b128 | b64 | b128 | g5.xlarge |

## openai-community/gpt2-xl [max_new_tokens=128, seq_len=512] (generate)

| SLO | g4dn.xlarge 최적 배치 | g5.xlarge 최적 배치 | g6.xlarge 최적 배치 | g6e.xlarge 최적 배치 | g7.2xlarge 최적 배치 | g7e.2xlarge 최적 배치 | 비용 1위 |
|---|---|---|---|---|---|---|---|
| 25ms/token | 없음 | 없음 | b1 | b16 | b8 | b32 | g7e.2xlarge |
| 50ms/token | b8 | b16 | b8 | b32 | b16 | b64 | g7e.2xlarge |
| 100ms/token | b16 | b32 | b16 | b64 | b32 | b128 | g5.xlarge |
| 없음 | b16 | b32 | b32 | b64 | b32 | b128 | g5.xlarge |

## openai-community/gpt2-xl [max_new_tokens=256, seq_len=128] (generate)

| SLO | g4dn.xlarge 최적 배치 | g5.xlarge 최적 배치 | g6.xlarge 최적 배치 | g6e.xlarge 최적 배치 | g7.2xlarge 최적 배치 | g7e.2xlarge 최적 배치 | 비용 1위 |
|---|---|---|---|---|---|---|---|
| 25ms/token | 없음 | 없음 | b1 | b32 | b16 | b64 | g7e.2xlarge |
| 50ms/token | b16 | b32 | b16 | b64 | b64 | b128 | g7e.2xlarge |
| 100ms/token | b32 | b64 | b32 | b128 | b64 | b128 | g5.xlarge |
| 없음 | b32 | b64 | b64 | b128 | b64 | b128 | g5.xlarge |

## openai-community/gpt2-xl [max_new_tokens=256, seq_len=256] (generate)

| SLO | g4dn.xlarge 최적 배치 | g5.xlarge 최적 배치 | g6.xlarge 최적 배치 | g6e.xlarge 최적 배치 | g7.2xlarge 최적 배치 | g7e.2xlarge 최적 배치 | 비용 1위 |
|---|---|---|---|---|---|---|---|
| 25ms/token | 없음 | 없음 | b1 | b16 | b16 | b32 | g7e.2xlarge |
| 50ms/token | b8 | b32 | b16 | b64 | b32 | b64 | g5.xlarge |
| 100ms/token | b32 | b32 | b32 | b128 | b64 | b128 | g6e.xlarge |
| 없음 | b32 | b32 | b32 | b128 | b64 | b128 | g6e.xlarge |

## openai-community/gpt2-xl [max_new_tokens=256, seq_len=512] (generate)

| SLO | g4dn.xlarge 최적 배치 | g5.xlarge 최적 배치 | g6.xlarge 최적 배치 | g6e.xlarge 최적 배치 | g7.2xlarge 최적 배치 | g7e.2xlarge 최적 배치 | 비용 1위 |
|---|---|---|---|---|---|---|---|
| 25ms/token | 없음 | 없음 | b1 | b16 | b8 | b16 | g6e.xlarge |
| 50ms/token | b8 | b16 | b8 | b32 | b16 | b64 | g7e.2xlarge |
| 100ms/token | b16 | b32 | b16 | b64 | b32 | b128 | g5.xlarge |
| 없음 | b16 | b32 | b32 | b64 | b32 | b128 | g5.xlarge |

## openai-community/gpt2-xl [max_new_tokens=512, seq_len=128] (generate)

| SLO | g4dn.xlarge 최적 배치 | g5.xlarge 최적 배치 | g6.xlarge 최적 배치 | g6e.xlarge 최적 배치 | g7.2xlarge 최적 배치 | g7e.2xlarge 최적 배치 | 비용 1위 |
|---|---|---|---|---|---|---|---|
| 25ms/token | 없음 | 없음 | b1 | b16 | b16 | b32 | g7e.2xlarge |
| 50ms/token | b8 | b32 | b16 | b64 | b32 | b64 | g5.xlarge |
| 100ms/token | b16 | b32 | b32 | b64 | b64 | b128 | g5.xlarge |
| 없음 | b16 | b32 | b32 | b64 | b64 | b128 | g5.xlarge |

## openai-community/gpt2-xl [max_new_tokens=512, seq_len=256] (generate)

| SLO | g4dn.xlarge 최적 배치 | g5.xlarge 최적 배치 | g6.xlarge 최적 배치 | g6e.xlarge 최적 배치 | g7.2xlarge 최적 배치 | g7e.2xlarge 최적 배치 | 비용 1위 |
|---|---|---|---|---|---|---|---|
| 25ms/token | 없음 | 없음 | b1 | b16 | b8 | b32 | g7e.2xlarge |
| 50ms/token | b8 | b16 | b8 | b32 | b32 | b64 | g7e.2xlarge |
| 100ms/token | b16 | b32 | b16 | b64 | b32 | b128 | g5.xlarge |
| 없음 | b16 | b32 | b32 | b64 | b32 | b128 | g5.xlarge |

## openai-community/gpt2-xl [max_new_tokens=512, seq_len=512] (generate)

| SLO | g4dn.xlarge 최적 배치 | g5.xlarge 최적 배치 | g6.xlarge 최적 배치 | g6e.xlarge 최적 배치 | g7.2xlarge 최적 배치 | g7e.2xlarge 최적 배치 | 비용 1위 |
|---|---|---|---|---|---|---|---|
| 25ms/token | 없음 | 없음 | b1 | b8 | b8 | b16 | g7e.2xlarge |
| 50ms/token | b1 | b16 | b8 | b32 | b16 | b32 | g5.xlarge |
| 100ms/token | b16 | b16 | b16 | b64 | b32 | b128 | g7e.2xlarge |
| 없음 | b16 | b16 | b16 | b64 | b32 | b128 | g7e.2xlarge |

## 추천 GPU 가 뒤집히는 조건

SLO 단계에 따라 비용 1위 GPU 가 바뀌는 조건 (가격이 있는 GPU 끼리만 비교):

- **Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=128]**: 25ms/token → g7e.2xlarge, 50ms/token → g5.xlarge, 100ms/token → g5.xlarge, 없음 → g5.xlarge
- **Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=256]**: 25ms/token → g7e.2xlarge, 50ms/token → g6e.xlarge, 100ms/token → g5.xlarge, 없음 → g5.xlarge
- **Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=512]**: 25ms/token → g7e.2xlarge, 50ms/token → g7e.2xlarge, 100ms/token → g5.xlarge, 없음 → g5.xlarge
- **Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=128]**: 25ms/token → g7e.2xlarge, 50ms/token → g6e.xlarge, 100ms/token → g5.xlarge, 없음 → g5.xlarge
- **Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=256]**: 25ms/token → g7e.2xlarge, 50ms/token → g5.xlarge, 100ms/token → g5.xlarge, 없음 → g5.xlarge
- **Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=512]**: 25ms/token → g7e.2xlarge, 50ms/token → g7e.2xlarge, 100ms/token → g5.xlarge, 없음 → g5.xlarge
- **Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=128]**: 25ms/token → g7e.2xlarge, 50ms/token → g5.xlarge, 100ms/token → g5.xlarge, 없음 → g5.xlarge
- **Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=256]**: 25ms/token → g7e.2xlarge, 50ms/token → g5.xlarge, 100ms/token → g5.xlarge, 없음 → g5.xlarge
- **Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=512]**: 25ms/token → g7e.2xlarge, 50ms/token → g7e.2xlarge, 100ms/token → g5.xlarge, 없음 → g5.xlarge
- **TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=128]**: 25ms/token → g7e.2xlarge, 50ms/token → g5.xlarge, 100ms/token → g5.xlarge, 없음 → g5.xlarge
- **TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=256]**: 25ms/token → g7e.2xlarge, 50ms/token → g7e.2xlarge, 100ms/token → g5.xlarge, 없음 → g5.xlarge
- **TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=512]**: 25ms/token → g7e.2xlarge, 50ms/token → g7e.2xlarge, 100ms/token → g7e.2xlarge, 없음 → g5.xlarge
- **TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=128]**: 25ms/token → g7e.2xlarge, 50ms/token → g5.xlarge, 100ms/token → g5.xlarge, 없음 → g5.xlarge
- **TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=256]**: 25ms/token → g7e.2xlarge, 50ms/token → g7e.2xlarge, 100ms/token → g5.xlarge, 없음 → g5.xlarge
- **TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=512]**: 25ms/token → g7e.2xlarge, 50ms/token → g7e.2xlarge, 100ms/token → g5.xlarge, 없음 → g5.xlarge
- **TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=128]**: 25ms/token → g7e.2xlarge, 50ms/token → g7e.2xlarge, 100ms/token → g5.xlarge, 없음 → g5.xlarge
- **TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=256]**: 25ms/token → g7e.2xlarge, 50ms/token → g5.xlarge, 100ms/token → g5.xlarge, 없음 → g5.xlarge
- **TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=512]**: 25ms/token → g7e.2xlarge, 50ms/token → g7e.2xlarge, 100ms/token → g5.xlarge, 없음 → g5.xlarge
- **facebook/opt-125m [max_new_tokens=128, seq_len=512]**: 25ms/token → g7e.2xlarge, 50ms/token → g5.xlarge, 100ms/token → g5.xlarge, 없음 → g5.xlarge
- **facebook/opt-125m [max_new_tokens=256, seq_len=128]**: 25ms/token → g5.xlarge, 50ms/token → g4dn.xlarge, 100ms/token → g4dn.xlarge, 없음 → g4dn.xlarge
- **facebook/opt-125m [max_new_tokens=256, seq_len=512]**: 25ms/token → g7e.2xlarge, 50ms/token → g5.xlarge, 100ms/token → g5.xlarge, 없음 → g5.xlarge
- **google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=128]**: 25ms/token → g7e.2xlarge, 50ms/token → g7e.2xlarge, 100ms/token → g5.xlarge, 없음 → g5.xlarge
- **google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=256]**: 25ms/token → g7e.2xlarge, 50ms/token → g7e.2xlarge, 100ms/token → g5.xlarge, 없음 → g5.xlarge
- **google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=512]**: 25ms/token → g7e.2xlarge, 50ms/token → g7e.2xlarge, 100ms/token → g5.xlarge, 없음 → g5.xlarge
- **google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=128]**: 25ms/token → g7e.2xlarge, 50ms/token → g5.xlarge, 100ms/token → g5.xlarge, 없음 → g5.xlarge
- **google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=256]**: 25ms/token → g7e.2xlarge, 50ms/token → g7e.2xlarge, 100ms/token → g5.xlarge, 없음 → g5.xlarge
- **google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=512]**: 25ms/token → g7e.2xlarge, 50ms/token → g7e.2xlarge, 100ms/token → g5.xlarge, 없음 → g5.xlarge
- **google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=128]**: 25ms/token → g7e.2xlarge, 50ms/token → g5.xlarge, 100ms/token → g5.xlarge, 없음 → g5.xlarge
- **google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=256]**: 25ms/token → g7e.2xlarge, 50ms/token → g5.xlarge, 100ms/token → g5.xlarge, 없음 → g5.xlarge
- **google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=512]**: 25ms/token → g7e.2xlarge, 50ms/token → g7e.2xlarge, 100ms/token → g5.xlarge, 없음 → g7e.2xlarge
- **google-t5/t5-base [encoder_seq_len=128, max_new_tokens=128]**: 25ms/token → g6.xlarge, 50ms/token → g4dn.xlarge, 100ms/token → g4dn.xlarge, 없음 → g4dn.xlarge
- **google-t5/t5-base [encoder_seq_len=128, max_new_tokens=256]**: 25ms/token → g6.xlarge, 50ms/token → g4dn.xlarge, 100ms/token → g4dn.xlarge, 없음 → g4dn.xlarge
- **google-t5/t5-base [encoder_seq_len=512, max_new_tokens=128]**: 25ms/token → g6e.xlarge, 50ms/token → g5.xlarge, 100ms/token → g5.xlarge, 없음 → g5.xlarge
- **google-t5/t5-base [encoder_seq_len=512, max_new_tokens=256]**: 25ms/token → g6e.xlarge, 50ms/token → g5.xlarge, 100ms/token → g5.xlarge, 없음 → g5.xlarge
- **openai-community/gpt2-medium [max_new_tokens=128, seq_len=128]**: 25ms/token → g6e.xlarge, 50ms/token → g5.xlarge, 100ms/token → g5.xlarge, 없음 → g5.xlarge
- **openai-community/gpt2-xl [max_new_tokens=128, seq_len=128]**: 25ms/token → g7e.2xlarge, 50ms/token → g5.xlarge, 100ms/token → g5.xlarge, 없음 → g5.xlarge
- **openai-community/gpt2-xl [max_new_tokens=128, seq_len=256]**: 25ms/token → g7e.2xlarge, 50ms/token → g7e.2xlarge, 100ms/token → g5.xlarge, 없음 → g5.xlarge
- **openai-community/gpt2-xl [max_new_tokens=128, seq_len=512]**: 25ms/token → g7e.2xlarge, 50ms/token → g7e.2xlarge, 100ms/token → g5.xlarge, 없음 → g5.xlarge
- **openai-community/gpt2-xl [max_new_tokens=256, seq_len=128]**: 25ms/token → g7e.2xlarge, 50ms/token → g7e.2xlarge, 100ms/token → g5.xlarge, 없음 → g5.xlarge
- **openai-community/gpt2-xl [max_new_tokens=256, seq_len=256]**: 25ms/token → g7e.2xlarge, 50ms/token → g5.xlarge, 100ms/token → g6e.xlarge, 없음 → g6e.xlarge
- **openai-community/gpt2-xl [max_new_tokens=256, seq_len=512]**: 25ms/token → g6e.xlarge, 50ms/token → g7e.2xlarge, 100ms/token → g5.xlarge, 없음 → g5.xlarge
- **openai-community/gpt2-xl [max_new_tokens=512, seq_len=128]**: 25ms/token → g7e.2xlarge, 50ms/token → g5.xlarge, 100ms/token → g5.xlarge, 없음 → g5.xlarge
- **openai-community/gpt2-xl [max_new_tokens=512, seq_len=256]**: 25ms/token → g7e.2xlarge, 50ms/token → g7e.2xlarge, 100ms/token → g5.xlarge, 없음 → g5.xlarge
- **openai-community/gpt2-xl [max_new_tokens=512, seq_len=512]**: 25ms/token → g7e.2xlarge, 50ms/token → g5.xlarge, 100ms/token → g7e.2xlarge, 없음 → g7e.2xlarge

인스턴스 비교: g4dn·g5·g6·g6e 는 4 vCPU, g7·g7e 는 8 vCPU, gr6 는 16 vCPU 라 CPU 조건이 다르다 — 특히 배치 1 비교에서 GPU 만의 차이로 단정하지 않는다.
