# OOM 지도 — 성공한 최대 배치와 메모리

GPU × 모델 × params 마다 성공한 최대 배치, 그 배치의 최대 메모리(`max_memory_allocated_mb`), GPU 총 메모리 대비 비율, 처음 실패한 배치와 단계. VRAM 담당 전달용이다. 메모리는 측정 중 PyTorch 가 할당한 최댓값이고 CUDA 컨텍스트·단편화 여유는 포함하지 않는다.

| 인스턴스 | 모델 [params] | 성공 최대 배치 | 최대 메모리(MB) | GPU 메모리(MB) | 비율 | 처음 실패(배치·단계) | 건너뜀 |
|---|---|---|---|---|---|---|---|
| g4dn.xlarge | Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=128] | b128 | 4442 | 14913 | 29.8% | — | — |
| g4dn.xlarge | Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=256] | b128 | 5930 | 14913 | 39.8% | — | — |
| g4dn.xlarge | Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=512] | b128 | 8907 | 14913 | 59.7% | — | — |
| g4dn.xlarge | Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=128] | b128 | 4742 | 14913 | 31.8% | — | — |
| g4dn.xlarge | Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=256] | b128 | 5930 | 14913 | 39.8% | — | — |
| g4dn.xlarge | Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=512] | b128 | 8907 | 14913 | 59.7% | — | — |
| g4dn.xlarge | Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=128] | b128 | 5822 | 14913 | 39.0% | — | — |
| g4dn.xlarge | Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=256] | b128 | 6366 | 14913 | 42.7% | — | — |
| g4dn.xlarge | Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=512] | b128 | 8907 | 14913 | 59.7% | — | — |
| g4dn.xlarge | TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=128] | b128 | 3249 | 14913 | 21.8% | — | — |
| g4dn.xlarge | TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=256] | b128 | 4389 | 14913 | 29.4% | — | — |
| g4dn.xlarge | TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=512] | b128 | 6670 | 14913 | 44.7% | — | — |
| g4dn.xlarge | TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=128] | b128 | 3581 | 14913 | 24.0% | — | — |
| g4dn.xlarge | TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=256] | b128 | 4389 | 14913 | 29.4% | — | — |
| g4dn.xlarge | TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=512] | b128 | 6670 | 14913 | 44.7% | — | — |
| g4dn.xlarge | TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=128] | b128 | 4541 | 14913 | 30.5% | — | — |
| g4dn.xlarge | TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=256] | b128 | 5022 | 14913 | 33.7% | — | — |
| g4dn.xlarge | TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=512] | b128 | 6670 | 14913 | 44.7% | — | — |
| g4dn.xlarge | facebook/opt-125m [max_new_tokens=128, seq_len=128] | b128 | 3999 | 14913 | 26.8% | — | — |
| g4dn.xlarge | facebook/opt-125m [max_new_tokens=128, seq_len=256] | b128 | 7715 | 14913 | 51.7% | — | — |
| g4dn.xlarge | facebook/opt-125m [max_new_tokens=128, seq_len=512] | b64 | 7703 | 14913 | 51.7% | b128 (warmup) | — |
| g4dn.xlarge | facebook/opt-125m [max_new_tokens=256, seq_len=128] | b128 | 3999 | 14913 | 26.8% | — | — |
| g4dn.xlarge | facebook/opt-125m [max_new_tokens=256, seq_len=256] | b128 | 7715 | 14913 | 51.7% | — | — |
| g4dn.xlarge | facebook/opt-125m [max_new_tokens=256, seq_len=512] | b64 | 7703 | 14913 | 51.7% | b128 (warmup) | — |
| g4dn.xlarge | facebook/opt-125m [max_new_tokens=512, seq_len=128] | b128 | 6146 | 14913 | 41.2% | — | — |
| g4dn.xlarge | facebook/opt-125m [max_new_tokens=512, seq_len=256] | b128 | 7715 | 14913 | 51.7% | — | — |
| g4dn.xlarge | facebook/opt-125m [max_new_tokens=512, seq_len=512] | b64 | 7703 | 14913 | 51.7% | b128 (warmup) | — |
| g4dn.xlarge | google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=128] | b32 | 10105 | 14913 | 67.8% | b64 (warmup) | b128 |
| g4dn.xlarge | google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=256] | b32 | 13177 | 14913 | 88.4% | b64 (warmup) | b128 |
| g4dn.xlarge | google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=512] | b16 | 12385 | 14913 | 83.0% | b32 (warmup) | b64, b128 |
| g4dn.xlarge | google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=128] | b32 | 11681 | 14913 | 78.3% | b64 (warmup) | b128 |
| g4dn.xlarge | google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=256] | b16 | 10101 | 14913 | 67.7% | b32 (warmup) | b64, b128 |
| g4dn.xlarge | google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=512] | b16 | 13173 | 14913 | 88.3% | b32 (warmup) | b64, b128 |
| g4dn.xlarge | google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=128] | b16 | 10144 | 14913 | 68.0% | b32 (warmup) | b64, b128 |
| g4dn.xlarge | google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=256] | b16 | 11678 | 14913 | 78.3% | b32 (warmup) | b64, b128 |
| g4dn.xlarge | google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=512] | b8 | 10100 | 14913 | 67.7% | b16 (warmup) | b32, b64, b128 |
| g4dn.xlarge | google-t5/t5-base [encoder_seq_len=128, max_new_tokens=128] | b128 | 2291 | 14913 | 15.4% | — | — |
| g4dn.xlarge | google-t5/t5-base [encoder_seq_len=128, max_new_tokens=256] | b128 | 3443 | 14913 | 23.1% | — | — |
| g4dn.xlarge | google-t5/t5-base [encoder_seq_len=128, max_new_tokens=512] | b128 | 5747 | 14913 | 38.5% | — | — |
| g4dn.xlarge | google-t5/t5-base [encoder_seq_len=256, max_new_tokens=128] | b128 | 2890 | 14913 | 19.4% | — | — |
| g4dn.xlarge | google-t5/t5-base [encoder_seq_len=256, max_new_tokens=256] | b128 | 4042 | 14913 | 27.1% | — | — |
| g4dn.xlarge | google-t5/t5-base [encoder_seq_len=256, max_new_tokens=512] | b128 | 6348 | 14913 | 42.6% | — | — |
| g4dn.xlarge | google-t5/t5-base [encoder_seq_len=512, max_new_tokens=128] | b128 | 5636 | 14913 | 37.8% | — | — |
| g4dn.xlarge | google-t5/t5-base [encoder_seq_len=512, max_new_tokens=256] | b128 | 5636 | 14913 | 37.8% | — | — |
| g4dn.xlarge | google-t5/t5-base [encoder_seq_len=512, max_new_tokens=512] | b128 | 7593 | 14913 | 50.9% | — | — |
| g4dn.xlarge | google-t5/t5-small [encoder_seq_len=128, max_new_tokens=128] | b128 | 805 | 14913 | 5.4% | — | — |
| g4dn.xlarge | google-t5/t5-small [encoder_seq_len=128, max_new_tokens=256] | b128 | 1189 | 14913 | 8.0% | — | — |
| g4dn.xlarge | google-t5/t5-small [encoder_seq_len=128, max_new_tokens=512] | b128 | 1957 | 14913 | 13.1% | — | — |
| g4dn.xlarge | google-t5/t5-small [encoder_seq_len=256, max_new_tokens=128] | b128 | 1085 | 14913 | 7.3% | — | — |
| g4dn.xlarge | google-t5/t5-small [encoder_seq_len=256, max_new_tokens=256] | b128 | 1395 | 14913 | 9.4% | — | — |
| g4dn.xlarge | google-t5/t5-small [encoder_seq_len=256, max_new_tokens=512] | b128 | 2165 | 14913 | 14.5% | — | — |
| g4dn.xlarge | google-t5/t5-small [encoder_seq_len=512, max_new_tokens=128] | b128 | 3581 | 14913 | 24.0% | — | — |
| g4dn.xlarge | google-t5/t5-small [encoder_seq_len=512, max_new_tokens=256] | b128 | 3581 | 14913 | 24.0% | — | — |
| g4dn.xlarge | google-t5/t5-small [encoder_seq_len=512, max_new_tokens=512] | b128 | 3581 | 14913 | 24.0% | — | — |
| g4dn.xlarge | google/mobilenet_v2_1.0_224 [resolution=128] | b128 | 263 | 14913 | 1.8% | — | — |
| g4dn.xlarge | google/mobilenet_v2_1.0_224 [resolution=224] | b128 | 768 | 14913 | 5.2% | — | — |
| g4dn.xlarge | google/mobilenet_v2_1.0_224 [resolution=256] | b128 | 997 | 14913 | 6.7% | — | — |
| g4dn.xlarge | google/mobilenet_v2_1.0_224 [resolution=512] | b128 | 3931 | 14913 | 26.4% | — | — |
| g4dn.xlarge | google/vit-large-patch16-224 | b128 | 1272 | 14913 | 8.5% | — | — |
| g4dn.xlarge | microsoft/resnet-18 [resolution=128] | b128 | 188 | 14913 | 1.3% | — | — |
| g4dn.xlarge | microsoft/resnet-18 [resolution=224] | b128 | 509 | 14913 | 3.4% | — | — |
| g4dn.xlarge | microsoft/resnet-18 [resolution=256] | b128 | 656 | 14913 | 4.4% | — | — |
| g4dn.xlarge | microsoft/resnet-18 [resolution=512] | b128 | 2528 | 14913 | 16.9% | — | — |
| g4dn.xlarge | microsoft/resnet-50 [resolution=128] | b128 | 310 | 14913 | 2.1% | — | — |
| g4dn.xlarge | microsoft/resnet-50 [resolution=224] | b128 | 829 | 14913 | 5.6% | — | — |
| g4dn.xlarge | microsoft/resnet-50 [resolution=256] | b128 | 1066 | 14913 | 7.1% | — | — |
| g4dn.xlarge | microsoft/resnet-50 [resolution=512] | b128 | 4090 | 14913 | 27.4% | — | — |
| g4dn.xlarge | openai-community/gpt2 [max_new_tokens=128, seq_len=128] | b128 | 4294 | 14913 | 28.8% | — | — |
| g4dn.xlarge | openai-community/gpt2 [max_new_tokens=128, seq_len=256] | b128 | 8301 | 14913 | 55.7% | — | — |
| g4dn.xlarge | openai-community/gpt2 [max_new_tokens=128, seq_len=512] | b64 | 8289 | 14913 | 55.6% | b128 (warmup) | — |
| g4dn.xlarge | openai-community/gpt2 [max_new_tokens=256, seq_len=128] | b128 | 4294 | 14913 | 28.8% | — | — |
| g4dn.xlarge | openai-community/gpt2 [max_new_tokens=256, seq_len=256] | b128 | 8301 | 14913 | 55.7% | — | — |
| g4dn.xlarge | openai-community/gpt2 [max_new_tokens=256, seq_len=512] | b64 | 8289 | 14913 | 55.6% | b128 (warmup) | — |
| g4dn.xlarge | openai-community/gpt2 [max_new_tokens=512, seq_len=128] | b128 | 6155 | 14913 | 41.3% | — | — |
| g4dn.xlarge | openai-community/gpt2 [max_new_tokens=512, seq_len=256] | b128 | 8301 | 14913 | 55.7% | — | — |
| g4dn.xlarge | openai-community/gpt2 [max_new_tokens=512, seq_len=512] | b64 | 8289 | 14913 | 55.6% | b128 (warmup) | — |
| g4dn.xlarge | openai-community/gpt2-medium [max_new_tokens=128, seq_len=128] | b128 | 6973 | 14913 | 46.8% | — | — |
| g4dn.xlarge | openai-community/gpt2-medium [max_new_tokens=128, seq_len=256] | b128 | 11626 | 14913 | 78.0% | — | — |
| g4dn.xlarge | openai-community/gpt2-medium [max_new_tokens=128, seq_len=512] | b64 | 11614 | 14913 | 77.9% | b128 (warmup) | — |
| g4dn.xlarge | openai-community/gpt2-medium [max_new_tokens=256, seq_len=128] | b128 | 10041 | 14913 | 67.3% | — | — |
| g4dn.xlarge | openai-community/gpt2-medium [max_new_tokens=256, seq_len=256] | b128 | 13118 | 14913 | 88.0% | — | — |
| g4dn.xlarge | openai-community/gpt2-medium [max_new_tokens=256, seq_len=512] | b64 | 11614 | 14913 | 77.9% | b128 (warmup) | — |
| g4dn.xlarge | openai-community/gpt2-medium [max_new_tokens=512, seq_len=128] | b64 | 8456 | 14913 | 56.7% | b128 (warmup) | — |
| g4dn.xlarge | openai-community/gpt2-medium [max_new_tokens=512, seq_len=256] | b64 | 9984 | 14913 | 67.0% | b128 (warmup) | — |
| g4dn.xlarge | openai-community/gpt2-medium [max_new_tokens=512, seq_len=512] | b64 | 13058 | 14913 | 87.6% | b128 (warmup) | — |
| g4dn.xlarge | openai-community/gpt2-xl [max_new_tokens=128, seq_len=128] | b64 | 12758 | 14913 | 85.6% | b128 (warmup) | — |
| g4dn.xlarge | openai-community/gpt2-xl [max_new_tokens=128, seq_len=256] | b32 | 10335 | 14913 | 69.3% | b64 (warmup) | b128 |
| g4dn.xlarge | openai-community/gpt2-xl [max_new_tokens=128, seq_len=512] | b16 | 9139 | 14913 | 61.3% | b32 (warmup) | b64, b128 |
| g4dn.xlarge | openai-community/gpt2-xl [max_new_tokens=256, seq_len=128] | b32 | 10382 | 14913 | 69.6% | b64 (warmup) | b128 |
| g4dn.xlarge | openai-community/gpt2-xl [max_new_tokens=256, seq_len=256] | b32 | 12727 | 14913 | 85.3% | b64 (warmup) | b128 |
| g4dn.xlarge | openai-community/gpt2-xl [max_new_tokens=256, seq_len=512] | b16 | 10329 | 14913 | 69.3% | b32 (warmup) | b64, b128 |
| g4dn.xlarge | openai-community/gpt2-xl [max_new_tokens=512, seq_len=128] | b16 | 9251 | 14913 | 62.0% | b32 (warmup) | b64, b128 |
| g4dn.xlarge | openai-community/gpt2-xl [max_new_tokens=512, seq_len=256] | b16 | 10372 | 14913 | 69.6% | b32 (warmup) | b64, b128 |
| g4dn.xlarge | openai-community/gpt2-xl [max_new_tokens=512, seq_len=512] | b16 | 12712 | 14913 | 85.2% | b32 (warmup) | b64, b128 |
| g5.xlarge | Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=128] | b128 | 4442 | 22590 | 19.7% | — | — |
| g5.xlarge | Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=256] | b128 | 5930 | 22590 | 26.3% | — | — |
| g5.xlarge | Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=512] | b128 | 8907 | 22590 | 39.4% | — | — |
| g5.xlarge | Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=128] | b128 | 4742 | 22590 | 21.0% | — | — |
| g5.xlarge | Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=256] | b128 | 5930 | 22590 | 26.3% | — | — |
| g5.xlarge | Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=512] | b128 | 8907 | 22590 | 39.4% | — | — |
| g5.xlarge | Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=128] | b128 | 5823 | 22590 | 25.8% | — | — |
| g5.xlarge | Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=256] | b128 | 6366 | 22590 | 28.2% | — | — |
| g5.xlarge | Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=512] | b128 | 8907 | 22590 | 39.4% | — | — |
| g5.xlarge | TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=128] | b128 | 3249 | 22590 | 14.4% | — | — |
| g5.xlarge | TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=256] | b128 | 4389 | 22590 | 19.4% | — | — |
| g5.xlarge | TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=512] | b128 | 6670 | 22590 | 29.5% | — | — |
| g5.xlarge | TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=128] | b128 | 3581 | 22590 | 15.9% | — | — |
| g5.xlarge | TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=256] | b128 | 4389 | 22590 | 19.4% | — | — |
| g5.xlarge | TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=512] | b128 | 6670 | 22590 | 29.5% | — | — |
| g5.xlarge | TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=128] | b128 | 4542 | 22590 | 20.1% | — | — |
| g5.xlarge | TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=256] | b128 | 5023 | 22590 | 22.2% | — | — |
| g5.xlarge | TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=512] | b128 | 6670 | 22590 | 29.5% | — | — |
| g5.xlarge | facebook/opt-125m [max_new_tokens=128, seq_len=128] | b128 | 3999 | 22590 | 17.7% | — | — |
| g5.xlarge | facebook/opt-125m [max_new_tokens=128, seq_len=256] | b128 | 7715 | 22590 | 34.2% | — | — |
| g5.xlarge | facebook/opt-125m [max_new_tokens=128, seq_len=512] | b128 | 15152 | 22590 | 67.1% | — | — |
| g5.xlarge | facebook/opt-125m [max_new_tokens=256, seq_len=128] | b128 | 3999 | 22590 | 17.7% | — | — |
| g5.xlarge | facebook/opt-125m [max_new_tokens=256, seq_len=256] | b128 | 7715 | 22590 | 34.2% | — | — |
| g5.xlarge | facebook/opt-125m [max_new_tokens=256, seq_len=512] | b128 | 15152 | 22590 | 67.1% | — | — |
| g5.xlarge | facebook/opt-125m [max_new_tokens=512, seq_len=128] | b128 | 6147 | 22590 | 27.2% | — | — |
| g5.xlarge | facebook/opt-125m [max_new_tokens=512, seq_len=256] | b128 | 7715 | 22590 | 34.2% | — | — |
| g5.xlarge | facebook/opt-125m [max_new_tokens=512, seq_len=512] | b128 | 15152 | 22590 | 67.1% | — | — |
| g5.xlarge | google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=128] | b64 | 14763 | 22590 | 65.4% | b128 (warmup) | — |
| g5.xlarge | google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=256] | b64 | 20908 | 22590 | 92.6% | b128 (warmup) | — |
| g5.xlarge | google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=512] | b32 | 19322 | 22590 | 85.5% | b64 (warmup) | b128 |
| g5.xlarge | google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=128] | b64 | 17916 | 22590 | 79.3% | b128 (warmup) | — |
| g5.xlarge | google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=256] | b32 | 14755 | 22590 | 65.3% | b64 (warmup) | b128 |
| g5.xlarge | google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=512] | b32 | 20899 | 22590 | 92.5% | b64 (warmup) | b128 |
| g5.xlarge | google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=128] | b32 | 14835 | 22590 | 65.7% | b64 (warmup) | b128 |
| g5.xlarge | google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=256] | b32 | 17908 | 22590 | 79.3% | b64 (warmup) | b128 |
| g5.xlarge | google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=512] | b16 | 14750 | 22590 | 65.3% | b32 (warmup) | b64, b128 |
| g5.xlarge | google-t5/t5-base [encoder_seq_len=128, max_new_tokens=128] | b128 | 2291 | 22590 | 10.1% | — | — |
| g5.xlarge | google-t5/t5-base [encoder_seq_len=128, max_new_tokens=256] | b128 | 3443 | 22590 | 15.2% | — | — |
| g5.xlarge | google-t5/t5-base [encoder_seq_len=128, max_new_tokens=512] | b128 | 5747 | 22590 | 25.4% | — | — |
| g5.xlarge | google-t5/t5-base [encoder_seq_len=256, max_new_tokens=128] | b128 | 2890 | 22590 | 12.8% | — | — |
| g5.xlarge | google-t5/t5-base [encoder_seq_len=256, max_new_tokens=256] | b128 | 4042 | 22590 | 17.9% | — | — |
| g5.xlarge | google-t5/t5-base [encoder_seq_len=256, max_new_tokens=512] | b128 | 6347 | 22590 | 28.1% | — | — |
| g5.xlarge | google-t5/t5-base [encoder_seq_len=512, max_new_tokens=128] | b128 | 5636 | 22590 | 24.9% | — | — |
| g5.xlarge | google-t5/t5-base [encoder_seq_len=512, max_new_tokens=256] | b128 | 5636 | 22590 | 24.9% | — | — |
| g5.xlarge | google-t5/t5-base [encoder_seq_len=512, max_new_tokens=512] | b128 | 7593 | 22590 | 33.6% | — | — |
| g5.xlarge | google-t5/t5-small [encoder_seq_len=128, max_new_tokens=128] | b128 | 805 | 22590 | 3.6% | — | — |
| g5.xlarge | google-t5/t5-small [encoder_seq_len=128, max_new_tokens=256] | b128 | 1189 | 22590 | 5.3% | — | — |
| g5.xlarge | google-t5/t5-small [encoder_seq_len=128, max_new_tokens=512] | b128 | 1957 | 22590 | 8.7% | — | — |
| g5.xlarge | google-t5/t5-small [encoder_seq_len=256, max_new_tokens=128] | b128 | 1085 | 22590 | 4.8% | — | — |
| g5.xlarge | google-t5/t5-small [encoder_seq_len=256, max_new_tokens=256] | b128 | 1395 | 22590 | 6.2% | — | — |
| g5.xlarge | google-t5/t5-small [encoder_seq_len=256, max_new_tokens=512] | b128 | 2165 | 22590 | 9.6% | — | — |
| g5.xlarge | google-t5/t5-small [encoder_seq_len=512, max_new_tokens=128] | b128 | 3581 | 22590 | 15.9% | — | — |
| g5.xlarge | google-t5/t5-small [encoder_seq_len=512, max_new_tokens=256] | b128 | 3581 | 22590 | 15.9% | — | — |
| g5.xlarge | google-t5/t5-small [encoder_seq_len=512, max_new_tokens=512] | b128 | 3581 | 22590 | 15.9% | — | — |
| g5.xlarge | google/mobilenet_v2_1.0_224 [resolution=128] | b128 | 263 | 22590 | 1.2% | — | — |
| g5.xlarge | google/mobilenet_v2_1.0_224 [resolution=224] | b128 | 768 | 22590 | 3.4% | — | — |
| g5.xlarge | google/mobilenet_v2_1.0_224 [resolution=256] | b128 | 997 | 22590 | 4.4% | — | — |
| g5.xlarge | google/mobilenet_v2_1.0_224 [resolution=512] | b128 | 3931 | 22590 | 17.4% | — | — |
| g5.xlarge | google/vit-large-patch16-224 | b128 | 1272 | 22590 | 5.6% | — | — |
| g5.xlarge | microsoft/resnet-18 [resolution=128] | b128 | 188 | 22590 | 0.8% | — | — |
| g5.xlarge | microsoft/resnet-18 [resolution=224] | b128 | 509 | 22590 | 2.3% | — | — |
| g5.xlarge | microsoft/resnet-18 [resolution=256] | b128 | 656 | 22590 | 2.9% | — | — |
| g5.xlarge | microsoft/resnet-18 [resolution=512] | b128 | 2528 | 22590 | 11.2% | — | — |
| g5.xlarge | microsoft/resnet-50 [resolution=128] | b128 | 310 | 22590 | 1.4% | — | — |
| g5.xlarge | microsoft/resnet-50 [resolution=224] | b128 | 829 | 22590 | 3.7% | — | — |
| g5.xlarge | microsoft/resnet-50 [resolution=256] | b128 | 1066 | 22590 | 4.7% | — | — |
| g5.xlarge | microsoft/resnet-50 [resolution=512] | b128 | 4090 | 22590 | 18.1% | — | — |
| g5.xlarge | openai-community/gpt2 [max_new_tokens=128, seq_len=128] | b128 | 4294 | 22590 | 19.0% | — | — |
| g5.xlarge | openai-community/gpt2 [max_new_tokens=128, seq_len=256] | b128 | 8301 | 22590 | 36.7% | — | — |
| g5.xlarge | openai-community/gpt2 [max_new_tokens=128, seq_len=512] | b128 | 16310 | 22590 | 72.2% | — | — |
| g5.xlarge | openai-community/gpt2 [max_new_tokens=256, seq_len=128] | b128 | 4294 | 22590 | 19.0% | — | — |
| g5.xlarge | openai-community/gpt2 [max_new_tokens=256, seq_len=256] | b128 | 8301 | 22590 | 36.7% | — | — |
| g5.xlarge | openai-community/gpt2 [max_new_tokens=256, seq_len=512] | b128 | 16310 | 22590 | 72.2% | — | — |
| g5.xlarge | openai-community/gpt2 [max_new_tokens=512, seq_len=128] | b128 | 6156 | 22590 | 27.3% | — | — |
| g5.xlarge | openai-community/gpt2 [max_new_tokens=512, seq_len=256] | b128 | 8301 | 22590 | 36.7% | — | — |
| g5.xlarge | openai-community/gpt2 [max_new_tokens=512, seq_len=512] | b128 | 16310 | 22590 | 72.2% | — | — |
| g5.xlarge | openai-community/gpt2-medium [max_new_tokens=128, seq_len=128] | b128 | 6973 | 22590 | 30.9% | — | — |
| g5.xlarge | openai-community/gpt2-medium [max_new_tokens=128, seq_len=256] | b128 | 11626 | 22590 | 51.5% | — | — |
| g5.xlarge | openai-community/gpt2-medium [max_new_tokens=128, seq_len=512] | b64 | 11614 | 22590 | 51.4% | b128 (warmup) | — |
| g5.xlarge | openai-community/gpt2-medium [max_new_tokens=256, seq_len=128] | b128 | 10042 | 22590 | 44.5% | — | — |
| g5.xlarge | openai-community/gpt2-medium [max_new_tokens=256, seq_len=256] | b128 | 13118 | 22590 | 58.1% | — | — |
| g5.xlarge | openai-community/gpt2-medium [max_new_tokens=256, seq_len=512] | b64 | 11614 | 22590 | 51.4% | b128 (warmup) | — |
| g5.xlarge | openai-community/gpt2-medium [max_new_tokens=512, seq_len=128] | b128 | 16200 | 22590 | 71.7% | — | — |
| g5.xlarge | openai-community/gpt2-medium [max_new_tokens=512, seq_len=256] | b128 | 19259 | 22590 | 85.3% | — | — |
| g5.xlarge | openai-community/gpt2-medium [max_new_tokens=512, seq_len=512] | b64 | 13059 | 22590 | 57.8% | b128 (warmup) | — |
| g5.xlarge | openai-community/gpt2-xl [max_new_tokens=128, seq_len=128] | b64 | 12758 | 22590 | 56.5% | b128 (warmup) | — |
| g5.xlarge | openai-community/gpt2-xl [max_new_tokens=128, seq_len=256] | b64 | 17510 | 22590 | 77.5% | b128 (warmup) | — |
| g5.xlarge | openai-community/gpt2-xl [max_new_tokens=128, seq_len=512] | b32 | 15140 | 22590 | 67.0% | b64 (warmup) | b128 |
| g5.xlarge | openai-community/gpt2-xl [max_new_tokens=256, seq_len=128] | b64 | 17510 | 22590 | 77.5% | b128 (warmup) | — |
| g5.xlarge | openai-community/gpt2-xl [max_new_tokens=256, seq_len=256] | b32 | 12725 | 22590 | 56.3% | b64 (warmup) | b128 |
| g5.xlarge | openai-community/gpt2-xl [max_new_tokens=256, seq_len=512] | b32 | 17502 | 22590 | 77.5% | b64 (warmup) | b128 |
| g5.xlarge | openai-community/gpt2-xl [max_new_tokens=512, seq_len=128] | b32 | 15103 | 22590 | 66.9% | b64 (warmup) | b128 |
| g5.xlarge | openai-community/gpt2-xl [max_new_tokens=512, seq_len=256] | b32 | 17502 | 22590 | 77.5% | b64 (warmup) | b128 |
| g5.xlarge | openai-community/gpt2-xl [max_new_tokens=512, seq_len=512] | b16 | 12711 | 22590 | 56.3% | b32 (warmup) | b64, b128 |
| g6.xlarge | Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=128] | b128 | 4442 | 22565 | 19.7% | — | — |
| g6.xlarge | Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=256] | b128 | 5930 | 22565 | 26.3% | — | — |
| g6.xlarge | Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=512] | b128 | 8907 | 22565 | 39.5% | — | — |
| g6.xlarge | Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=128] | b128 | 4742 | 22565 | 21.0% | — | — |
| g6.xlarge | Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=256] | b128 | 5930 | 22565 | 26.3% | — | — |
| g6.xlarge | Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=512] | b128 | 8907 | 22565 | 39.5% | — | — |
| g6.xlarge | Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=128] | b128 | 5822 | 22565 | 25.8% | — | — |
| g6.xlarge | Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=256] | b128 | 6366 | 22565 | 28.2% | — | — |
| g6.xlarge | Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=512] | b128 | 8907 | 22565 | 39.5% | — | — |
| g6.xlarge | TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=128] | b128 | 3249 | 22565 | 14.4% | — | — |
| g6.xlarge | TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=256] | b128 | 4389 | 22565 | 19.5% | — | — |
| g6.xlarge | TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=512] | b128 | 6670 | 22565 | 29.6% | — | — |
| g6.xlarge | TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=128] | b128 | 3581 | 22565 | 15.9% | — | — |
| g6.xlarge | TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=256] | b128 | 4389 | 22565 | 19.5% | — | — |
| g6.xlarge | TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=512] | b128 | 6670 | 22565 | 29.6% | — | — |
| g6.xlarge | TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=128] | b128 | 4542 | 22565 | 20.1% | — | — |
| g6.xlarge | TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=256] | b128 | 5022 | 22565 | 22.3% | — | — |
| g6.xlarge | TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=512] | b128 | 6670 | 22565 | 29.6% | — | — |
| g6.xlarge | facebook/opt-125m [max_new_tokens=128, seq_len=128] | b128 | 3999 | 22565 | 17.7% | — | — |
| g6.xlarge | facebook/opt-125m [max_new_tokens=128, seq_len=256] | b128 | 7715 | 22565 | 34.2% | — | — |
| g6.xlarge | facebook/opt-125m [max_new_tokens=128, seq_len=512] | b128 | 15152 | 22565 | 67.1% | — | — |
| g6.xlarge | facebook/opt-125m [max_new_tokens=256, seq_len=128] | b128 | 3999 | 22565 | 17.7% | — | — |
| g6.xlarge | facebook/opt-125m [max_new_tokens=256, seq_len=256] | b128 | 7715 | 22565 | 34.2% | — | — |
| g6.xlarge | facebook/opt-125m [max_new_tokens=256, seq_len=512] | b128 | 15152 | 22565 | 67.1% | — | — |
| g6.xlarge | facebook/opt-125m [max_new_tokens=512, seq_len=128] | b128 | 6146 | 22565 | 27.2% | — | — |
| g6.xlarge | facebook/opt-125m [max_new_tokens=512, seq_len=256] | b128 | 7715 | 22565 | 34.2% | — | — |
| g6.xlarge | facebook/opt-125m [max_new_tokens=512, seq_len=512] | b128 | 15152 | 22565 | 67.1% | — | — |
| g6.xlarge | google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=128] | b64 | 14763 | 22565 | 65.4% | b128 (warmup) | — |
| g6.xlarge | google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=256] | b64 | 20908 | 22565 | 92.7% | b128 (warmup) | — |
| g6.xlarge | google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=512] | b32 | 19322 | 22565 | 85.6% | b64 (warmup) | b128 |
| g6.xlarge | google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=128] | b64 | 17916 | 22565 | 79.4% | b128 (warmup) | — |
| g6.xlarge | google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=256] | b32 | 14755 | 22565 | 65.4% | b64 (warmup) | b128 |
| g6.xlarge | google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=512] | b32 | 20899 | 22565 | 92.6% | b64 (warmup) | b128 |
| g6.xlarge | google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=128] | b32 | 14835 | 22565 | 65.7% | b64 (warmup) | b128 |
| g6.xlarge | google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=256] | b32 | 17908 | 22565 | 79.4% | b64 (warmup) | b128 |
| g6.xlarge | google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=512] | b16 | 14750 | 22565 | 65.4% | b32 (warmup) | b64, b128 |
| g6.xlarge | google-t5/t5-base [encoder_seq_len=128, max_new_tokens=128] | b128 | 2291 | 22565 | 10.2% | — | — |
| g6.xlarge | google-t5/t5-base [encoder_seq_len=128, max_new_tokens=256] | b128 | 3443 | 22565 | 15.3% | — | — |
| g6.xlarge | google-t5/t5-base [encoder_seq_len=128, max_new_tokens=512] | b128 | 5747 | 22565 | 25.5% | — | — |
| g6.xlarge | google-t5/t5-base [encoder_seq_len=256, max_new_tokens=128] | b128 | 2890 | 22565 | 12.8% | — | — |
| g6.xlarge | google-t5/t5-base [encoder_seq_len=256, max_new_tokens=256] | b128 | 4042 | 22565 | 17.9% | — | — |
| g6.xlarge | google-t5/t5-base [encoder_seq_len=256, max_new_tokens=512] | b128 | 6347 | 22565 | 28.1% | — | — |
| g6.xlarge | google-t5/t5-base [encoder_seq_len=512, max_new_tokens=128] | b128 | 5636 | 22565 | 25.0% | — | — |
| g6.xlarge | google-t5/t5-base [encoder_seq_len=512, max_new_tokens=256] | b128 | 5636 | 22565 | 25.0% | — | — |
| g6.xlarge | google-t5/t5-base [encoder_seq_len=512, max_new_tokens=512] | b128 | 7593 | 22565 | 33.6% | — | — |
| g6.xlarge | google-t5/t5-small [encoder_seq_len=128, max_new_tokens=128] | b128 | 805 | 22565 | 3.6% | — | — |
| g6.xlarge | google-t5/t5-small [encoder_seq_len=128, max_new_tokens=256] | b128 | 1189 | 22565 | 5.3% | — | — |
| g6.xlarge | google-t5/t5-small [encoder_seq_len=128, max_new_tokens=512] | b128 | 1957 | 22565 | 8.7% | — | — |
| g6.xlarge | google-t5/t5-small [encoder_seq_len=256, max_new_tokens=128] | b128 | 1085 | 22565 | 4.8% | — | — |
| g6.xlarge | google-t5/t5-small [encoder_seq_len=256, max_new_tokens=256] | b128 | 1395 | 22565 | 6.2% | — | — |
| g6.xlarge | google-t5/t5-small [encoder_seq_len=256, max_new_tokens=512] | b128 | 2165 | 22565 | 9.6% | — | — |
| g6.xlarge | google-t5/t5-small [encoder_seq_len=512, max_new_tokens=128] | b128 | 3581 | 22565 | 15.9% | — | — |
| g6.xlarge | google-t5/t5-small [encoder_seq_len=512, max_new_tokens=256] | b128 | 3581 | 22565 | 15.9% | — | — |
| g6.xlarge | google-t5/t5-small [encoder_seq_len=512, max_new_tokens=512] | b128 | 3581 | 22565 | 15.9% | — | — |
| g6.xlarge | google/mobilenet_v2_1.0_224 [resolution=128] | b128 | 263 | 22565 | 1.2% | — | — |
| g6.xlarge | google/mobilenet_v2_1.0_224 [resolution=224] | b128 | 768 | 22565 | 3.4% | — | — |
| g6.xlarge | google/mobilenet_v2_1.0_224 [resolution=256] | b128 | 997 | 22565 | 4.4% | — | — |
| g6.xlarge | google/mobilenet_v2_1.0_224 [resolution=512] | b128 | 3931 | 22565 | 17.4% | — | — |
| g6.xlarge | google/vit-large-patch16-224 | b128 | 1271 | 22565 | 5.6% | — | — |
| g6.xlarge | microsoft/resnet-18 [resolution=128] | b128 | 188 | 22565 | 0.8% | — | — |
| g6.xlarge | microsoft/resnet-18 [resolution=224] | b128 | 508 | 22565 | 2.3% | — | — |
| g6.xlarge | microsoft/resnet-18 [resolution=256] | b128 | 656 | 22565 | 2.9% | — | — |
| g6.xlarge | microsoft/resnet-18 [resolution=512] | b128 | 2528 | 22565 | 11.2% | — | — |
| g6.xlarge | microsoft/resnet-50 [resolution=128] | b128 | 294 | 22565 | 1.3% | — | — |
| g6.xlarge | microsoft/resnet-50 [resolution=224] | b128 | 781 | 22565 | 3.5% | — | — |
| g6.xlarge | microsoft/resnet-50 [resolution=256] | b128 | 1002 | 22565 | 4.4% | — | — |
| g6.xlarge | microsoft/resnet-50 [resolution=512] | b128 | 3834 | 22565 | 17.0% | — | — |
| g6.xlarge | openai-community/gpt2 [max_new_tokens=128, seq_len=128] | b128 | 4294 | 22565 | 19.0% | — | — |
| g6.xlarge | openai-community/gpt2 [max_new_tokens=128, seq_len=256] | b128 | 8301 | 22565 | 36.8% | — | — |
| g6.xlarge | openai-community/gpt2 [max_new_tokens=128, seq_len=512] | b128 | 16310 | 22565 | 72.3% | — | — |
| g6.xlarge | openai-community/gpt2 [max_new_tokens=256, seq_len=128] | b128 | 4294 | 22565 | 19.0% | — | — |
| g6.xlarge | openai-community/gpt2 [max_new_tokens=256, seq_len=256] | b128 | 8301 | 22565 | 36.8% | — | — |
| g6.xlarge | openai-community/gpt2 [max_new_tokens=256, seq_len=512] | b128 | 16310 | 22565 | 72.3% | — | — |
| g6.xlarge | openai-community/gpt2 [max_new_tokens=512, seq_len=128] | b128 | 6156 | 22565 | 27.3% | — | — |
| g6.xlarge | openai-community/gpt2 [max_new_tokens=512, seq_len=256] | b128 | 8301 | 22565 | 36.8% | — | — |
| g6.xlarge | openai-community/gpt2 [max_new_tokens=512, seq_len=512] | b128 | 16310 | 22565 | 72.3% | — | — |
| g6.xlarge | openai-community/gpt2-medium [max_new_tokens=128, seq_len=128] | b128 | 6973 | 22565 | 30.9% | — | — |
| g6.xlarge | openai-community/gpt2-medium [max_new_tokens=128, seq_len=256] | b128 | 11626 | 22565 | 51.5% | — | — |
| g6.xlarge | openai-community/gpt2-medium [max_new_tokens=128, seq_len=512] | b64 | 11614 | 22565 | 51.5% | b128 (warmup) | — |
| g6.xlarge | openai-community/gpt2-medium [max_new_tokens=256, seq_len=128] | b128 | 10042 | 22565 | 44.5% | — | — |
| g6.xlarge | openai-community/gpt2-medium [max_new_tokens=256, seq_len=256] | b128 | 13118 | 22565 | 58.1% | — | — |
| g6.xlarge | openai-community/gpt2-medium [max_new_tokens=256, seq_len=512] | b64 | 11614 | 22565 | 51.5% | b128 (warmup) | — |
| g6.xlarge | openai-community/gpt2-medium [max_new_tokens=512, seq_len=128] | b128 | 16200 | 22565 | 71.8% | — | — |
| g6.xlarge | openai-community/gpt2-medium [max_new_tokens=512, seq_len=256] | b128 | 19260 | 22565 | 85.4% | — | — |
| g6.xlarge | openai-community/gpt2-medium [max_new_tokens=512, seq_len=512] | b64 | 13059 | 22565 | 57.9% | b128 (warmup) | — |
| g6.xlarge | openai-community/gpt2-xl [max_new_tokens=128, seq_len=128] | b64 | 12758 | 22565 | 56.5% | b128 (warmup) | — |
| g6.xlarge | openai-community/gpt2-xl [max_new_tokens=128, seq_len=256] | b64 | 17510 | 22565 | 77.6% | b128 (warmup) | — |
| g6.xlarge | openai-community/gpt2-xl [max_new_tokens=128, seq_len=512] | b32 | 15140 | 22565 | 67.1% | b64 (warmup) | b128 |
| g6.xlarge | openai-community/gpt2-xl [max_new_tokens=256, seq_len=128] | b64 | 17510 | 22565 | 77.6% | b128 (warmup) | — |
| g6.xlarge | openai-community/gpt2-xl [max_new_tokens=256, seq_len=256] | b32 | 12725 | 22565 | 56.4% | b64 (warmup) | b128 |
| g6.xlarge | openai-community/gpt2-xl [max_new_tokens=256, seq_len=512] | b32 | 17502 | 22565 | 77.6% | b64 (warmup) | b128 |
| g6.xlarge | openai-community/gpt2-xl [max_new_tokens=512, seq_len=128] | b32 | 15103 | 22565 | 66.9% | b64 (warmup) | b128 |
| g6.xlarge | openai-community/gpt2-xl [max_new_tokens=512, seq_len=256] | b32 | 17502 | 22565 | 77.6% | b64 (warmup) | b128 |
| g6.xlarge | openai-community/gpt2-xl [max_new_tokens=512, seq_len=512] | b16 | 12711 | 22565 | 56.3% | b32 (warmup) | b64, b128 |
| g6e.xlarge | Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=128] | b128 | 4442 | 45460 | 9.8% | — | — |
| g6e.xlarge | Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=256] | b128 | 5930 | 45460 | 13.0% | — | — |
| g6e.xlarge | Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=512] | b128 | 8907 | 45460 | 19.6% | — | — |
| g6e.xlarge | Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=128] | b128 | 4742 | 45460 | 10.4% | — | — |
| g6e.xlarge | Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=256] | b128 | 5930 | 45460 | 13.0% | — | — |
| g6e.xlarge | Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=512] | b128 | 8907 | 45460 | 19.6% | — | — |
| g6e.xlarge | Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=128] | b128 | 5822 | 45460 | 12.8% | — | — |
| g6e.xlarge | Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=256] | b128 | 6366 | 45460 | 14.0% | — | — |
| g6e.xlarge | Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=512] | b128 | 8907 | 45460 | 19.6% | — | — |
| g6e.xlarge | TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=128] | b128 | 3249 | 45460 | 7.1% | — | — |
| g6e.xlarge | TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=256] | b128 | 4389 | 45460 | 9.7% | — | — |
| g6e.xlarge | TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=512] | b128 | 6670 | 45460 | 14.7% | — | — |
| g6e.xlarge | TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=128] | b128 | 3581 | 45460 | 7.9% | — | — |
| g6e.xlarge | TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=256] | b128 | 4389 | 45460 | 9.7% | — | — |
| g6e.xlarge | TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=512] | b128 | 6670 | 45460 | 14.7% | — | — |
| g6e.xlarge | TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=128] | b128 | 4542 | 45460 | 10.0% | — | — |
| g6e.xlarge | TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=256] | b128 | 5022 | 45460 | 11.0% | — | — |
| g6e.xlarge | TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=512] | b128 | 6670 | 45460 | 14.7% | — | — |
| g6e.xlarge | facebook/opt-125m [max_new_tokens=128, seq_len=128] | b128 | 3999 | 45460 | 8.8% | — | — |
| g6e.xlarge | facebook/opt-125m [max_new_tokens=128, seq_len=256] | b128 | 7715 | 45460 | 17.0% | — | — |
| g6e.xlarge | facebook/opt-125m [max_new_tokens=128, seq_len=512] | b128 | 15152 | 45460 | 33.3% | — | — |
| g6e.xlarge | facebook/opt-125m [max_new_tokens=256, seq_len=128] | b128 | 3999 | 45460 | 8.8% | — | — |
| g6e.xlarge | facebook/opt-125m [max_new_tokens=256, seq_len=256] | b128 | 7715 | 45460 | 17.0% | — | — |
| g6e.xlarge | facebook/opt-125m [max_new_tokens=256, seq_len=512] | b128 | 15152 | 45460 | 33.3% | — | — |
| g6e.xlarge | facebook/opt-125m [max_new_tokens=512, seq_len=128] | b128 | 6145 | 45460 | 13.5% | — | — |
| g6e.xlarge | facebook/opt-125m [max_new_tokens=512, seq_len=256] | b128 | 7715 | 45460 | 17.0% | — | — |
| g6e.xlarge | facebook/opt-125m [max_new_tokens=512, seq_len=512] | b128 | 15152 | 45460 | 33.3% | — | — |
| g6e.xlarge | google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=128] | b128 | 24079 | 45460 | 53.0% | — | — |
| g6e.xlarge | google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=256] | b128 | 36368 | 45460 | 80.0% | — | — |
| g6e.xlarge | google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=512] | b64 | 33197 | 45460 | 73.0% | b128 (warmup) | — |
| g6e.xlarge | google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=128] | b128 | 30339 | 45460 | 66.7% | — | — |
| g6e.xlarge | google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=256] | b128 | 42675 | 45460 | 93.9% | — | — |
| g6e.xlarge | google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=512] | b64 | 36351 | 45460 | 80.0% | b128 (warmup) | — |
| g6e.xlarge | google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=128] | b64 | 24204 | 45460 | 53.2% | b128 (measure) | — |
| g6e.xlarge | google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=256] | b64 | 30368 | 45460 | 66.8% | b128 (warmup) | — |
| g6e.xlarge | google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=512] | b64 | 42657 | 45460 | 93.8% | b128 (warmup) | — |
| g6e.xlarge | google-t5/t5-base [encoder_seq_len=128, max_new_tokens=128] | b128 | 2291 | 45460 | 5.0% | — | — |
| g6e.xlarge | google-t5/t5-base [encoder_seq_len=128, max_new_tokens=256] | b128 | 3443 | 45460 | 7.6% | — | — |
| g6e.xlarge | google-t5/t5-base [encoder_seq_len=128, max_new_tokens=512] | b128 | 5747 | 45460 | 12.6% | — | — |
| g6e.xlarge | google-t5/t5-base [encoder_seq_len=256, max_new_tokens=128] | b128 | 2890 | 45460 | 6.4% | — | — |
| g6e.xlarge | google-t5/t5-base [encoder_seq_len=256, max_new_tokens=256] | b128 | 4042 | 45460 | 8.9% | — | — |
| g6e.xlarge | google-t5/t5-base [encoder_seq_len=256, max_new_tokens=512] | b128 | 6347 | 45460 | 14.0% | — | — |
| g6e.xlarge | google-t5/t5-base [encoder_seq_len=512, max_new_tokens=128] | b128 | 5636 | 45460 | 12.4% | — | — |
| g6e.xlarge | google-t5/t5-base [encoder_seq_len=512, max_new_tokens=256] | b128 | 5636 | 45460 | 12.4% | — | — |
| g6e.xlarge | google-t5/t5-base [encoder_seq_len=512, max_new_tokens=512] | b128 | 7593 | 45460 | 16.7% | — | — |
| g6e.xlarge | google-t5/t5-small [encoder_seq_len=128, max_new_tokens=128] | b128 | 805 | 45460 | 1.8% | — | — |
| g6e.xlarge | google-t5/t5-small [encoder_seq_len=128, max_new_tokens=256] | b128 | 1189 | 45460 | 2.6% | — | — |
| g6e.xlarge | google-t5/t5-small [encoder_seq_len=128, max_new_tokens=512] | b128 | 1957 | 45460 | 4.3% | — | — |
| g6e.xlarge | google-t5/t5-small [encoder_seq_len=256, max_new_tokens=128] | b128 | 1085 | 45460 | 2.4% | — | — |
| g6e.xlarge | google-t5/t5-small [encoder_seq_len=256, max_new_tokens=256] | b128 | 1395 | 45460 | 3.1% | — | — |
| g6e.xlarge | google-t5/t5-small [encoder_seq_len=256, max_new_tokens=512] | b128 | 2165 | 45460 | 4.8% | — | — |
| g6e.xlarge | google-t5/t5-small [encoder_seq_len=512, max_new_tokens=128] | b128 | 3581 | 45460 | 7.9% | — | — |
| g6e.xlarge | google-t5/t5-small [encoder_seq_len=512, max_new_tokens=256] | b128 | 3581 | 45460 | 7.9% | — | — |
| g6e.xlarge | google-t5/t5-small [encoder_seq_len=512, max_new_tokens=512] | b128 | 3581 | 45460 | 7.9% | — | — |
| g6e.xlarge | google/mobilenet_v2_1.0_224 [resolution=128] | b128 | 263 | 45460 | 0.6% | — | — |
| g6e.xlarge | google/mobilenet_v2_1.0_224 [resolution=224] | b128 | 768 | 45460 | 1.7% | — | — |
| g6e.xlarge | google/mobilenet_v2_1.0_224 [resolution=256] | b128 | 997 | 45460 | 2.2% | — | — |
| g6e.xlarge | google/mobilenet_v2_1.0_224 [resolution=512] | b128 | 3931 | 45460 | 8.6% | — | — |
| g6e.xlarge | google/vit-large-patch16-224 | b128 | 1271 | 45460 | 2.8% | — | — |
| g6e.xlarge | microsoft/resnet-18 [resolution=128] | b128 | 188 | 45460 | 0.4% | — | — |
| g6e.xlarge | microsoft/resnet-18 [resolution=224] | b128 | 508 | 45460 | 1.1% | — | — |
| g6e.xlarge | microsoft/resnet-18 [resolution=256] | b128 | 656 | 45460 | 1.4% | — | — |
| g6e.xlarge | microsoft/resnet-18 [resolution=512] | b128 | 2528 | 45460 | 5.6% | — | — |
| g6e.xlarge | microsoft/resnet-50 [resolution=128] | b128 | 294 | 45460 | 0.6% | — | — |
| g6e.xlarge | microsoft/resnet-50 [resolution=224] | b128 | 781 | 45460 | 1.7% | — | — |
| g6e.xlarge | microsoft/resnet-50 [resolution=256] | b128 | 1002 | 45460 | 2.2% | — | — |
| g6e.xlarge | microsoft/resnet-50 [resolution=512] | b128 | 3834 | 45460 | 8.4% | — | — |
| g6e.xlarge | openai-community/gpt2 [max_new_tokens=128, seq_len=128] | b128 | 4294 | 45460 | 9.4% | — | — |
| g6e.xlarge | openai-community/gpt2 [max_new_tokens=128, seq_len=256] | b128 | 8301 | 45460 | 18.3% | — | — |
| g6e.xlarge | openai-community/gpt2 [max_new_tokens=128, seq_len=512] | b128 | 16310 | 45460 | 35.9% | — | — |
| g6e.xlarge | openai-community/gpt2 [max_new_tokens=256, seq_len=128] | b128 | 4294 | 45460 | 9.4% | — | — |
| g6e.xlarge | openai-community/gpt2 [max_new_tokens=256, seq_len=256] | b128 | 8301 | 45460 | 18.3% | — | — |
| g6e.xlarge | openai-community/gpt2 [max_new_tokens=256, seq_len=512] | b128 | 16310 | 45460 | 35.9% | — | — |
| g6e.xlarge | openai-community/gpt2 [max_new_tokens=512, seq_len=128] | b128 | 6155 | 45460 | 13.5% | — | — |
| g6e.xlarge | openai-community/gpt2 [max_new_tokens=512, seq_len=256] | b128 | 8301 | 45460 | 18.3% | — | — |
| g6e.xlarge | openai-community/gpt2 [max_new_tokens=512, seq_len=512] | b128 | 16310 | 45460 | 35.9% | — | — |
| g6e.xlarge | openai-community/gpt2-medium [max_new_tokens=128, seq_len=128] | b128 | 6973 | 45460 | 15.3% | — | — |
| g6e.xlarge | openai-community/gpt2-medium [max_new_tokens=128, seq_len=256] | b128 | 11626 | 45460 | 25.6% | — | — |
| g6e.xlarge | openai-community/gpt2-medium [max_new_tokens=128, seq_len=512] | b128 | 22515 | 45460 | 49.5% | — | — |
| g6e.xlarge | openai-community/gpt2-medium [max_new_tokens=256, seq_len=128] | b128 | 10042 | 45460 | 22.1% | — | — |
| g6e.xlarge | openai-community/gpt2-medium [max_new_tokens=256, seq_len=256] | b128 | 13118 | 45460 | 28.9% | — | — |
| g6e.xlarge | openai-community/gpt2-medium [max_new_tokens=256, seq_len=512] | b128 | 22515 | 45460 | 49.5% | — | — |
| g6e.xlarge | openai-community/gpt2-medium [max_new_tokens=512, seq_len=128] | b128 | 16200 | 45460 | 35.6% | — | — |
| g6e.xlarge | openai-community/gpt2-medium [max_new_tokens=512, seq_len=256] | b128 | 19259 | 45460 | 42.4% | — | — |
| g6e.xlarge | openai-community/gpt2-medium [max_new_tokens=512, seq_len=512] | b128 | 25409 | 45460 | 55.9% | — | — |
| g6e.xlarge | openai-community/gpt2-xl [max_new_tokens=128, seq_len=128] | b128 | 22374 | 45460 | 49.2% | — | — |
| g6e.xlarge | openai-community/gpt2-xl [max_new_tokens=128, seq_len=256] | b128 | 31949 | 45460 | 70.3% | — | — |
| g6e.xlarge | openai-community/gpt2-xl [max_new_tokens=128, seq_len=512] | b64 | 27183 | 45460 | 59.8% | b128 (warmup) | — |
| g6e.xlarge | openai-community/gpt2-xl [max_new_tokens=256, seq_len=128] | b128 | 31997 | 45460 | 70.4% | — | — |
| g6e.xlarge | openai-community/gpt2-xl [max_new_tokens=256, seq_len=256] | b128 | 41571 | 45460 | 91.4% | — | — |
| g6e.xlarge | openai-community/gpt2-xl [max_new_tokens=256, seq_len=512] | b64 | 31924 | 45460 | 70.2% | b128 (warmup) | — |
| g6e.xlarge | openai-community/gpt2-xl [max_new_tokens=512, seq_len=128] | b64 | 27108 | 45460 | 59.6% | b128 (warmup) | — |
| g6e.xlarge | openai-community/gpt2-xl [max_new_tokens=512, seq_len=256] | b64 | 31947 | 45460 | 70.3% | b128 (warmup) | — |
| g6e.xlarge | openai-community/gpt2-xl [max_new_tokens=512, seq_len=512] | b64 | 41558 | 45460 | 91.4% | b128 (warmup) | — |
| g7.2xlarge | Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=128] | b128 | 4442 | 32129 | 13.8% | — | — |
| g7.2xlarge | Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=256] | b128 | 5930 | 32129 | 18.5% | — | — |
| g7.2xlarge | Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=512] | b128 | 8907 | 32129 | 27.7% | — | — |
| g7.2xlarge | Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=128] | b128 | 4742 | 32129 | 14.8% | — | — |
| g7.2xlarge | Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=256] | b128 | 5930 | 32129 | 18.5% | — | — |
| g7.2xlarge | Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=512] | b128 | 8907 | 32129 | 27.7% | — | — |
| g7.2xlarge | Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=128] | b128 | 5822 | 32129 | 18.1% | — | — |
| g7.2xlarge | Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=256] | b128 | 6366 | 32129 | 19.8% | — | — |
| g7.2xlarge | Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=512] | b128 | 8907 | 32129 | 27.7% | — | — |
| g7.2xlarge | TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=128] | b128 | 3249 | 32129 | 10.1% | — | — |
| g7.2xlarge | TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=256] | b128 | 4389 | 32129 | 13.7% | — | — |
| g7.2xlarge | TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=512] | b128 | 6670 | 32129 | 20.8% | — | — |
| g7.2xlarge | TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=128] | b128 | 3581 | 32129 | 11.1% | — | — |
| g7.2xlarge | TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=256] | b128 | 4389 | 32129 | 13.7% | — | — |
| g7.2xlarge | TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=512] | b128 | 6670 | 32129 | 20.8% | — | — |
| g7.2xlarge | TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=128] | b128 | 4541 | 32129 | 14.1% | — | — |
| g7.2xlarge | TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=256] | b128 | 5022 | 32129 | 15.6% | — | — |
| g7.2xlarge | TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=512] | b128 | 6670 | 32129 | 20.8% | — | — |
| g7.2xlarge | facebook/opt-125m [max_new_tokens=128, seq_len=128] | b128 | 3999 | 32129 | 12.4% | — | — |
| g7.2xlarge | facebook/opt-125m [max_new_tokens=128, seq_len=256] | b128 | 7715 | 32129 | 24.0% | — | — |
| g7.2xlarge | facebook/opt-125m [max_new_tokens=128, seq_len=512] | b128 | 15152 | 32129 | 47.2% | — | — |
| g7.2xlarge | facebook/opt-125m [max_new_tokens=256, seq_len=128] | b128 | 3999 | 32129 | 12.4% | — | — |
| g7.2xlarge | facebook/opt-125m [max_new_tokens=256, seq_len=256] | b128 | 7715 | 32129 | 24.0% | — | — |
| g7.2xlarge | facebook/opt-125m [max_new_tokens=256, seq_len=512] | b128 | 15152 | 32129 | 47.2% | — | — |
| g7.2xlarge | facebook/opt-125m [max_new_tokens=512, seq_len=128] | b128 | 6146 | 32129 | 19.1% | — | — |
| g7.2xlarge | facebook/opt-125m [max_new_tokens=512, seq_len=256] | b128 | 7715 | 32129 | 24.0% | — | — |
| g7.2xlarge | facebook/opt-125m [max_new_tokens=512, seq_len=512] | b128 | 15152 | 32129 | 47.2% | — | — |
| g7.2xlarge | google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=128] | b128 | 24079 | 32129 | 74.9% | — | — |
| g7.2xlarge | google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=256] | b64 | 20908 | 32129 | 65.1% | b128 (warmup) | — |
| g7.2xlarge | google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=512] | b32 | 19322 | 32129 | 60.1% | b64 (warmup) | b128 |
| g7.2xlarge | google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=128] | b64 | 17916 | 32129 | 55.8% | b128 (measure) | — |
| g7.2xlarge | google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=256] | b64 | 24062 | 32129 | 74.9% | b128 (warmup) | — |
| g7.2xlarge | google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=512] | b32 | 20899 | 32129 | 65.0% | b64 (warmup) | b128 |
| g7.2xlarge | google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=128] | b64 | 24204 | 32129 | 75.3% | b128 (warmup) | — |
| g7.2xlarge | google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=256] | b32 | 17908 | 32129 | 55.7% | b64 (measure) | b128 |
| g7.2xlarge | google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=512] | b32 | 24052 | 32129 | 74.9% | b64 (warmup) | b128 |
| g7.2xlarge | google-t5/t5-base [encoder_seq_len=128, max_new_tokens=128] | b128 | 2291 | 32129 | 7.1% | — | — |
| g7.2xlarge | google-t5/t5-base [encoder_seq_len=128, max_new_tokens=256] | b128 | 3443 | 32129 | 10.7% | — | — |
| g7.2xlarge | google-t5/t5-base [encoder_seq_len=128, max_new_tokens=512] | b128 | 5748 | 32129 | 17.9% | — | — |
| g7.2xlarge | google-t5/t5-base [encoder_seq_len=256, max_new_tokens=128] | b128 | 2890 | 32129 | 9.0% | — | — |
| g7.2xlarge | google-t5/t5-base [encoder_seq_len=256, max_new_tokens=256] | b128 | 4042 | 32129 | 12.6% | — | — |
| g7.2xlarge | google-t5/t5-base [encoder_seq_len=256, max_new_tokens=512] | b128 | 6347 | 32129 | 19.8% | — | — |
| g7.2xlarge | google-t5/t5-base [encoder_seq_len=512, max_new_tokens=128] | b128 | 5636 | 32129 | 17.5% | — | — |
| g7.2xlarge | google-t5/t5-base [encoder_seq_len=512, max_new_tokens=256] | b128 | 5636 | 32129 | 17.5% | — | — |
| g7.2xlarge | google-t5/t5-base [encoder_seq_len=512, max_new_tokens=512] | b128 | 7593 | 32129 | 23.6% | — | — |
| g7.2xlarge | google-t5/t5-small [encoder_seq_len=128, max_new_tokens=128] | b128 | 805 | 32129 | 2.5% | — | — |
| g7.2xlarge | google-t5/t5-small [encoder_seq_len=128, max_new_tokens=256] | b128 | 1189 | 32129 | 3.7% | — | — |
| g7.2xlarge | google-t5/t5-small [encoder_seq_len=128, max_new_tokens=512] | b128 | 1957 | 32129 | 6.1% | — | — |
| g7.2xlarge | google-t5/t5-small [encoder_seq_len=256, max_new_tokens=128] | b128 | 1085 | 32129 | 3.4% | — | — |
| g7.2xlarge | google-t5/t5-small [encoder_seq_len=256, max_new_tokens=256] | b128 | 1395 | 32129 | 4.3% | — | — |
| g7.2xlarge | google-t5/t5-small [encoder_seq_len=256, max_new_tokens=512] | b128 | 2165 | 32129 | 6.7% | — | — |
| g7.2xlarge | google-t5/t5-small [encoder_seq_len=512, max_new_tokens=128] | b128 | 3581 | 32129 | 11.1% | — | — |
| g7.2xlarge | google-t5/t5-small [encoder_seq_len=512, max_new_tokens=256] | b128 | 3581 | 32129 | 11.1% | — | — |
| g7.2xlarge | google-t5/t5-small [encoder_seq_len=512, max_new_tokens=512] | b128 | 3581 | 32129 | 11.1% | — | — |
| g7.2xlarge | google/mobilenet_v2_1.0_224 [resolution=128] | b128 | 263 | 32129 | 0.8% | — | — |
| g7.2xlarge | google/mobilenet_v2_1.0_224 [resolution=224] | b128 | 768 | 32129 | 2.4% | — | — |
| g7.2xlarge | google/mobilenet_v2_1.0_224 [resolution=256] | b128 | 997 | 32129 | 3.1% | — | — |
| g7.2xlarge | google/mobilenet_v2_1.0_224 [resolution=512] | b128 | 3931 | 32129 | 12.2% | — | — |
| g7.2xlarge | google/vit-large-patch16-224 | b128 | 1272 | 32129 | 4.0% | — | — |
| g7.2xlarge | microsoft/resnet-18 [resolution=128] | b128 | 188 | 32129 | 0.6% | — | — |
| g7.2xlarge | microsoft/resnet-18 [resolution=224] | b128 | 508 | 32129 | 1.6% | — | — |
| g7.2xlarge | microsoft/resnet-18 [resolution=256] | b128 | 656 | 32129 | 2.0% | — | — |
| g7.2xlarge | microsoft/resnet-18 [resolution=512] | b128 | 2528 | 32129 | 7.9% | — | — |
| g7.2xlarge | microsoft/resnet-50 [resolution=128] | b128 | 310 | 32129 | 1.0% | — | — |
| g7.2xlarge | microsoft/resnet-50 [resolution=224] | b128 | 830 | 32129 | 2.6% | — | — |
| g7.2xlarge | microsoft/resnet-50 [resolution=256] | b128 | 1066 | 32129 | 3.3% | — | — |
| g7.2xlarge | microsoft/resnet-50 [resolution=512] | b128 | 4090 | 32129 | 12.7% | — | — |
| g7.2xlarge | openai-community/gpt2 [max_new_tokens=128, seq_len=128] | b128 | 4294 | 32129 | 13.4% | — | — |
| g7.2xlarge | openai-community/gpt2 [max_new_tokens=128, seq_len=256] | b128 | 8301 | 32129 | 25.8% | — | — |
| g7.2xlarge | openai-community/gpt2 [max_new_tokens=128, seq_len=512] | b128 | 16310 | 32129 | 50.8% | — | — |
| g7.2xlarge | openai-community/gpt2 [max_new_tokens=256, seq_len=128] | b128 | 4294 | 32129 | 13.4% | — | — |
| g7.2xlarge | openai-community/gpt2 [max_new_tokens=256, seq_len=256] | b128 | 8301 | 32129 | 25.8% | — | — |
| g7.2xlarge | openai-community/gpt2 [max_new_tokens=256, seq_len=512] | b128 | 16310 | 32129 | 50.8% | — | — |
| g7.2xlarge | openai-community/gpt2 [max_new_tokens=512, seq_len=128] | b128 | 6156 | 32129 | 19.2% | — | — |
| g7.2xlarge | openai-community/gpt2 [max_new_tokens=512, seq_len=256] | b128 | 8301 | 32129 | 25.8% | — | — |
| g7.2xlarge | openai-community/gpt2 [max_new_tokens=512, seq_len=512] | b128 | 16310 | 32129 | 50.8% | — | — |
| g7.2xlarge | openai-community/gpt2-medium [max_new_tokens=128, seq_len=128] | b128 | 6973 | 32129 | 21.7% | — | — |
| g7.2xlarge | openai-community/gpt2-medium [max_new_tokens=128, seq_len=256] | b128 | 11626 | 32129 | 36.2% | — | — |
| g7.2xlarge | openai-community/gpt2-medium [max_new_tokens=128, seq_len=512] | b128 | 22515 | 32129 | 70.1% | — | — |
| g7.2xlarge | openai-community/gpt2-medium [max_new_tokens=256, seq_len=128] | b128 | 10042 | 32129 | 31.3% | — | — |
| g7.2xlarge | openai-community/gpt2-medium [max_new_tokens=256, seq_len=256] | b128 | 13118 | 32129 | 40.8% | — | — |
| g7.2xlarge | openai-community/gpt2-medium [max_new_tokens=256, seq_len=512] | b128 | 22515 | 32129 | 70.1% | — | — |
| g7.2xlarge | openai-community/gpt2-medium [max_new_tokens=512, seq_len=128] | b128 | 16201 | 32129 | 50.4% | — | — |
| g7.2xlarge | openai-community/gpt2-medium [max_new_tokens=512, seq_len=256] | b128 | 19260 | 32129 | 59.9% | — | — |
| g7.2xlarge | openai-community/gpt2-medium [max_new_tokens=512, seq_len=512] | b128 | 25409 | 32129 | 79.1% | — | — |
| g7.2xlarge | openai-community/gpt2-xl [max_new_tokens=128, seq_len=128] | b128 | 22374 | 32129 | 69.6% | — | — |
| g7.2xlarge | openai-community/gpt2-xl [max_new_tokens=128, seq_len=256] | b64 | 17510 | 32129 | 54.5% | b128 (warmup) | — |
| g7.2xlarge | openai-community/gpt2-xl [max_new_tokens=128, seq_len=512] | b32 | 15140 | 32129 | 47.1% | b64 (warmup) | b128 |
| g7.2xlarge | openai-community/gpt2-xl [max_new_tokens=256, seq_len=128] | b64 | 17510 | 32129 | 54.5% | b128 (warmup) | — |
| g7.2xlarge | openai-community/gpt2-xl [max_new_tokens=256, seq_len=256] | b64 | 22358 | 32129 | 69.6% | b128 (warmup) | — |
| g7.2xlarge | openai-community/gpt2-xl [max_new_tokens=256, seq_len=512] | b32 | 17502 | 32129 | 54.5% | b64 (warmup) | b128 |
| g7.2xlarge | openai-community/gpt2-xl [max_new_tokens=512, seq_len=128] | b64 | 27108 | 32129 | 84.4% | b128 (warmup) | — |
| g7.2xlarge | openai-community/gpt2-xl [max_new_tokens=512, seq_len=256] | b32 | 17502 | 32129 | 54.5% | b64 (warmup) | b128 |
| g7.2xlarge | openai-community/gpt2-xl [max_new_tokens=512, seq_len=512] | b32 | 22327 | 32129 | 69.5% | b64 (warmup) | b128 |
| g7e.2xlarge | Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=128] | b128 | 4442 | 97252 | 4.6% | — | — |
| g7e.2xlarge | Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=256] | b128 | 5930 | 97252 | 6.1% | — | — |
| g7e.2xlarge | Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=512] | b128 | 8907 | 97252 | 9.2% | — | — |
| g7e.2xlarge | Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=128] | b128 | 4742 | 97252 | 4.9% | — | — |
| g7e.2xlarge | Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=256] | b128 | 5930 | 97252 | 6.1% | — | — |
| g7e.2xlarge | Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=512] | b128 | 8907 | 97252 | 9.2% | — | — |
| g7e.2xlarge | Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=128] | b128 | 5822 | 97252 | 6.0% | — | — |
| g7e.2xlarge | Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=256] | b128 | 6366 | 97252 | 6.5% | — | — |
| g7e.2xlarge | Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=512] | b128 | 8907 | 97252 | 9.2% | — | — |
| g7e.2xlarge | TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=128] | b128 | 3249 | 97252 | 3.3% | — | — |
| g7e.2xlarge | TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=256] | b128 | 4389 | 97252 | 4.5% | — | — |
| g7e.2xlarge | TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=512] | b128 | 6670 | 97252 | 6.9% | — | — |
| g7e.2xlarge | TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=128] | b128 | 3581 | 97252 | 3.7% | — | — |
| g7e.2xlarge | TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=256] | b128 | 4389 | 97252 | 4.5% | — | — |
| g7e.2xlarge | TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=512] | b128 | 6670 | 97252 | 6.9% | — | — |
| g7e.2xlarge | TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=128] | b128 | 4542 | 97252 | 4.7% | — | — |
| g7e.2xlarge | TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=256] | b128 | 5022 | 97252 | 5.2% | — | — |
| g7e.2xlarge | TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=512] | b128 | 6670 | 97252 | 6.9% | — | — |
| g7e.2xlarge | facebook/opt-125m [max_new_tokens=128, seq_len=128] | b128 | 3999 | 97252 | 4.1% | — | — |
| g7e.2xlarge | facebook/opt-125m [max_new_tokens=128, seq_len=256] | b128 | 7715 | 97252 | 7.9% | — | — |
| g7e.2xlarge | facebook/opt-125m [max_new_tokens=128, seq_len=512] | b128 | 15152 | 97252 | 15.6% | — | — |
| g7e.2xlarge | facebook/opt-125m [max_new_tokens=256, seq_len=128] | b128 | 3999 | 97252 | 4.1% | — | — |
| g7e.2xlarge | facebook/opt-125m [max_new_tokens=256, seq_len=256] | b128 | 7715 | 97252 | 7.9% | — | — |
| g7e.2xlarge | facebook/opt-125m [max_new_tokens=256, seq_len=512] | b128 | 15152 | 97252 | 15.6% | — | — |
| g7e.2xlarge | facebook/opt-125m [max_new_tokens=512, seq_len=128] | b128 | 6145 | 97252 | 6.3% | — | — |
| g7e.2xlarge | facebook/opt-125m [max_new_tokens=512, seq_len=256] | b128 | 7715 | 97252 | 7.9% | — | — |
| g7e.2xlarge | facebook/opt-125m [max_new_tokens=512, seq_len=512] | b128 | 15152 | 97252 | 15.6% | — | — |
| g7e.2xlarge | google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=128] | b128 | 24079 | 97252 | 24.8% | — | — |
| g7e.2xlarge | google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=256] | b128 | 36367 | 97252 | 37.4% | — | — |
| g7e.2xlarge | google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=512] | b128 | 60947 | 97252 | 62.7% | — | — |
| g7e.2xlarge | google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=128] | b128 | 30339 | 97252 | 31.2% | — | — |
| g7e.2xlarge | google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=256] | b128 | 42675 | 97252 | 43.9% | — | — |
| g7e.2xlarge | google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=512] | b128 | 67253 | 97252 | 69.2% | — | — |
| g7e.2xlarge | google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=128] | b128 | 42956 | 97252 | 44.2% | — | — |
| g7e.2xlarge | google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=256] | b128 | 55242 | 97252 | 56.8% | — | — |
| g7e.2xlarge | google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=512] | b128 | 79868 | 97252 | 82.1% | — | — |
| g7e.2xlarge | google-t5/t5-base [encoder_seq_len=128, max_new_tokens=128] | b128 | 2291 | 97252 | 2.4% | — | — |
| g7e.2xlarge | google-t5/t5-base [encoder_seq_len=128, max_new_tokens=256] | b128 | 3443 | 97252 | 3.5% | — | — |
| g7e.2xlarge | google-t5/t5-base [encoder_seq_len=128, max_new_tokens=512] | b128 | 5748 | 97252 | 5.9% | — | — |
| g7e.2xlarge | google-t5/t5-base [encoder_seq_len=256, max_new_tokens=128] | b128 | 2890 | 97252 | 3.0% | — | — |
| g7e.2xlarge | google-t5/t5-base [encoder_seq_len=256, max_new_tokens=256] | b128 | 4042 | 97252 | 4.2% | — | — |
| g7e.2xlarge | google-t5/t5-base [encoder_seq_len=256, max_new_tokens=512] | b128 | 6346 | 97252 | 6.5% | — | — |
| g7e.2xlarge | google-t5/t5-base [encoder_seq_len=512, max_new_tokens=128] | b128 | 5636 | 97252 | 5.8% | — | — |
| g7e.2xlarge | google-t5/t5-base [encoder_seq_len=512, max_new_tokens=256] | b128 | 5636 | 97252 | 5.8% | — | — |
| g7e.2xlarge | google-t5/t5-base [encoder_seq_len=512, max_new_tokens=512] | b128 | 7593 | 97252 | 7.8% | — | — |
| g7e.2xlarge | google-t5/t5-small [encoder_seq_len=128, max_new_tokens=128] | b128 | 805 | 97252 | 0.8% | — | — |
| g7e.2xlarge | google-t5/t5-small [encoder_seq_len=128, max_new_tokens=256] | b128 | 1189 | 97252 | 1.2% | — | — |
| g7e.2xlarge | google-t5/t5-small [encoder_seq_len=128, max_new_tokens=512] | b128 | 1957 | 97252 | 2.0% | — | — |
| g7e.2xlarge | google-t5/t5-small [encoder_seq_len=256, max_new_tokens=128] | b128 | 1085 | 97252 | 1.1% | — | — |
| g7e.2xlarge | google-t5/t5-small [encoder_seq_len=256, max_new_tokens=256] | b128 | 1395 | 97252 | 1.4% | — | — |
| g7e.2xlarge | google-t5/t5-small [encoder_seq_len=256, max_new_tokens=512] | b128 | 2165 | 97252 | 2.2% | — | — |
| g7e.2xlarge | google-t5/t5-small [encoder_seq_len=512, max_new_tokens=128] | b128 | 3581 | 97252 | 3.7% | — | — |
| g7e.2xlarge | google-t5/t5-small [encoder_seq_len=512, max_new_tokens=256] | b128 | 3581 | 97252 | 3.7% | — | — |
| g7e.2xlarge | google-t5/t5-small [encoder_seq_len=512, max_new_tokens=512] | b128 | 3581 | 97252 | 3.7% | — | — |
| g7e.2xlarge | google/mobilenet_v2_1.0_224 [resolution=128] | b128 | 263 | 97252 | 0.3% | — | — |
| g7e.2xlarge | google/mobilenet_v2_1.0_224 [resolution=224] | b128 | 768 | 97252 | 0.8% | — | — |
| g7e.2xlarge | google/mobilenet_v2_1.0_224 [resolution=256] | b128 | 997 | 97252 | 1.0% | — | — |
| g7e.2xlarge | google/mobilenet_v2_1.0_224 [resolution=512] | b128 | 3931 | 97252 | 4.0% | — | — |
| g7e.2xlarge | google/vit-large-patch16-224 | b128 | 1272 | 97252 | 1.3% | — | — |
| g7e.2xlarge | microsoft/resnet-18 [resolution=128] | b128 | 188 | 97252 | 0.2% | — | — |
| g7e.2xlarge | microsoft/resnet-18 [resolution=224] | b128 | 508 | 97252 | 0.5% | — | — |
| g7e.2xlarge | microsoft/resnet-18 [resolution=256] | b128 | 656 | 97252 | 0.7% | — | — |
| g7e.2xlarge | microsoft/resnet-18 [resolution=512] | b128 | 2528 | 97252 | 2.6% | — | — |
| g7e.2xlarge | microsoft/resnet-50 [resolution=128] | b128 | 310 | 97252 | 0.3% | — | — |
| g7e.2xlarge | microsoft/resnet-50 [resolution=224] | b128 | 830 | 97252 | 0.9% | — | — |
| g7e.2xlarge | microsoft/resnet-50 [resolution=256] | b128 | 1066 | 97252 | 1.1% | — | — |
| g7e.2xlarge | microsoft/resnet-50 [resolution=512] | b128 | 4090 | 97252 | 4.2% | — | — |
| g7e.2xlarge | openai-community/gpt2 [max_new_tokens=128, seq_len=128] | b128 | 4294 | 97252 | 4.4% | — | — |
| g7e.2xlarge | openai-community/gpt2 [max_new_tokens=128, seq_len=256] | b128 | 8301 | 97252 | 8.5% | — | — |
| g7e.2xlarge | openai-community/gpt2 [max_new_tokens=128, seq_len=512] | b128 | 16310 | 97252 | 16.8% | — | — |
| g7e.2xlarge | openai-community/gpt2 [max_new_tokens=256, seq_len=128] | b128 | 4294 | 97252 | 4.4% | — | — |
| g7e.2xlarge | openai-community/gpt2 [max_new_tokens=256, seq_len=256] | b128 | 8301 | 97252 | 8.5% | — | — |
| g7e.2xlarge | openai-community/gpt2 [max_new_tokens=256, seq_len=512] | b128 | 16310 | 97252 | 16.8% | — | — |
| g7e.2xlarge | openai-community/gpt2 [max_new_tokens=512, seq_len=128] | b128 | 6156 | 97252 | 6.3% | — | — |
| g7e.2xlarge | openai-community/gpt2 [max_new_tokens=512, seq_len=256] | b128 | 8301 | 97252 | 8.5% | — | — |
| g7e.2xlarge | openai-community/gpt2 [max_new_tokens=512, seq_len=512] | b128 | 16310 | 97252 | 16.8% | — | — |
| g7e.2xlarge | openai-community/gpt2-medium [max_new_tokens=128, seq_len=128] | b128 | 6973 | 97252 | 7.2% | — | — |
| g7e.2xlarge | openai-community/gpt2-medium [max_new_tokens=128, seq_len=256] | b128 | 11626 | 97252 | 12.0% | — | — |
| g7e.2xlarge | openai-community/gpt2-medium [max_new_tokens=128, seq_len=512] | b128 | 22515 | 97252 | 23.2% | — | — |
| g7e.2xlarge | openai-community/gpt2-medium [max_new_tokens=256, seq_len=128] | b128 | 10042 | 97252 | 10.3% | — | — |
| g7e.2xlarge | openai-community/gpt2-medium [max_new_tokens=256, seq_len=256] | b128 | 13118 | 97252 | 13.5% | — | — |
| g7e.2xlarge | openai-community/gpt2-medium [max_new_tokens=256, seq_len=512] | b128 | 22515 | 97252 | 23.2% | — | — |
| g7e.2xlarge | openai-community/gpt2-medium [max_new_tokens=512, seq_len=128] | b128 | 16201 | 97252 | 16.7% | — | — |
| g7e.2xlarge | openai-community/gpt2-medium [max_new_tokens=512, seq_len=256] | b128 | 19259 | 97252 | 19.8% | — | — |
| g7e.2xlarge | openai-community/gpt2-medium [max_new_tokens=512, seq_len=512] | b128 | 25409 | 97252 | 26.1% | — | — |
| g7e.2xlarge | openai-community/gpt2-xl [max_new_tokens=128, seq_len=128] | b128 | 22376 | 97252 | 23.0% | — | — |
| g7e.2xlarge | openai-community/gpt2-xl [max_new_tokens=128, seq_len=256] | b128 | 31948 | 97252 | 32.9% | — | — |
| g7e.2xlarge | openai-community/gpt2-xl [max_new_tokens=128, seq_len=512] | b128 | 51270 | 97252 | 52.7% | — | — |
| g7e.2xlarge | openai-community/gpt2-xl [max_new_tokens=256, seq_len=128] | b128 | 31991 | 97252 | 32.9% | — | — |
| g7e.2xlarge | openai-community/gpt2-xl [max_new_tokens=256, seq_len=256] | b128 | 41572 | 97252 | 42.7% | — | — |
| g7e.2xlarge | openai-community/gpt2-xl [max_new_tokens=256, seq_len=512] | b128 | 60749 | 97252 | 62.5% | — | — |
| g7e.2xlarge | openai-community/gpt2-xl [max_new_tokens=512, seq_len=128] | b128 | 51227 | 97252 | 52.7% | — | — |
| g7e.2xlarge | openai-community/gpt2-xl [max_new_tokens=512, seq_len=256] | b128 | 60798 | 97252 | 62.5% | — | — |
| g7e.2xlarge | openai-community/gpt2-xl [max_new_tokens=512, seq_len=512] | b128 | 79985 | 97252 | 82.2% | — | — |

성공 최대 배치가 6개 격자(1·8·16·32·64·128)의 마지막이 아니면 그 위 배치는 OOM 이거나 OOM 뒤라 건너뛴 것이다. OOM 행은 곡선에서 빼고 표에만 남긴다.
