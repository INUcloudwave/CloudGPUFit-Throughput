예측기 추천을 따르면 실측 최적 대비 처리량 손실 중앙값 0.0%, 비용 손실 중앙값 9.5% (SLO 25ms/token / 50ms/token / 100ms/token / 없음 / 50ms / 100ms 합산, 변형 (가) 예측 P90 기준; 조건 1639개 곡선×단계, GPU 선택 291건).

# 예측기 일치율 — 예측만 보고 고른 최적 배치·GPU 는 실측 최적과 얼마나 다른가

실측값은 손대지 않았다 (M3). 예측기를 다시 부르지 않고 compare 의 대조 CSV 만 썼다. 고르는 규칙은 analyze 의 최적 배치와 같다: 한도 안에서 처리량 최대, 최대의 2% 이내면 작은 배치 (이 2% 는 임의값, M3).

- **배치 손실** = 1 − (예측이 고른 배치의 실측 처리량 ÷ SLO 안 실측 **최대** 처리량). 분모는 2% 동률 규칙으로 고른 배치가 아니라 최대값이다 (트랩 F).
- **2% 이내** = 예측이 고른 배치의 실측 처리량이 실측 최대의 98% 이상. **SLO 위반** = 예측이 고른 배치의 실측 지연이 한도 초과. **추천 불가** = 실측으로는 만족 배치가 있는데 예측으로는 없음.
- **지연 판정 값**: 실측은 1라운드 = 측정 50회의 p90, 2라운드 = 측정 5회의 최대값. 예측은 변형 (가) = 예측 P90 (제품 현재 동작, 예측기가 `diagnostic_uncalibrated` 로 표시), 변형 (나) = 예측 중앙값 × 1.05 (**1.05 는 1라운드 실측 p90/중앙값 최대값에서 온 임의값이다**).
- **비용 손실** = 예측 선택(GPU+배치)의 실제 비용 ÷ 실측 최저 비용 − 1. 비용 = 시간당 $ ÷ 처리량 (generate 는 같은 조건 안에서 출력 토큰 수가 같아 토큰당 비용과 순위가 같다). 가격 파일: results/prices_us-east-1_r2.json.
- 실측 SLO 를 넘긴 선택(SLO 위반)은 한도 밖의 더 빠른 배치를 골랐다는 뜻이라 손실이 음수일 수 있다 — 그 사례는 `SLO 위반` 열에 따로 센다.
- 지연은 배치 하나의 처리 시간이다. 요청이 대기열에서 기다리는 시간은 포함하지 않는다.

## 1. 배치 선택 — GPU별·SLO 단계별·변형별

| 변형 | SLO | GPU | 곡선 | 정확 일치 | 2% 이내 | 손실 중앙값 | 손실 최대 | SLO 위반 | 추천 불가 | 실측 불가 |
|---|---|---|---|---|---|---|---|---|---|---|
| (가) | 25ms/token | g4dn.xlarge (T4) | 35 | 19/35 | 21/35 | 0.0% | 49.8% | 2 | 9 | 22 |
| (가) | 25ms/token | g5.xlarge (A10G) | 44 | 28/44 | 28/44 | 0.0% | 96.5% | 0 | 0 | 22 |
| (가) | 25ms/token | g6.xlarge (L4) | 48 | 23/48 | 23/48 | 3.5% | 95.7% | 0 | 9 | 9 |
| (가) | 25ms/token | g6e.xlarge (L40S) | 48 | 28/48 | 28/48 | 0.0% | 72.6% | 0 | 9 | 9 |
| (가) | 25ms/token | g7.2xlarge (RTX PRO 4500) | 66 | 26/66 | 26/66 | 14.2% | 94.6% | 0 | 0 | 0 |
| (가) | 25ms/token | g7e.2xlarge (RTX PRO 6000) | 66 | 43/66 | 43/66 | 0.0% | 47.5% | 0 | 0 | 0 |
| (가) | 50ms/token | g4dn.xlarge (T4) | 48 | 32/48 | 32/48 | 0.0% | 89.7% | 0 | 18 | 0 |
| (가) | 50ms/token | g5.xlarge (A10G) | 66 | 51/66 | 51/66 | 0.0% | 49.1% | 0 | 0 | 0 |
| (가) | 50ms/token | g6.xlarge (L4) | 66 | 38/66 | 40/66 | 0.0% | 92.2% | 2 | 0 | 0 |
| (가) | 50ms/token | g6e.xlarge (L40S) | 66 | 42/66 | 42/66 | 0.0% | 47.4% | 0 | 0 | 0 |
| (가) | 50ms/token | g7.2xlarge (RTX PRO 4500) | 66 | 47/66 | 47/66 | 0.0% | 21.4% | 0 | 0 | 0 |
| (가) | 50ms/token | g7e.2xlarge (RTX PRO 6000) | 66 | 57/66 | 57/66 | 0.0% | 23.0% | 0 | 0 | 0 |
| (가) | 100ms/token | g4dn.xlarge (T4) | 66 | 56/66 | 57/66 | 0.0% | 20.2% | 1 | 0 | 0 |
| (가) | 100ms/token | g5.xlarge (A10G) | 66 | 62/66 | 66/66 | 0.0% | 0.0% | 4 | 0 | 0 |
| (가) | 100ms/token | g6.xlarge (L4) | 66 | 49/66 | 54/66 | 0.0% | 35.6% | 4 | 0 | 0 |
| (가) | 100ms/token | g6e.xlarge (L40S) | 66 | 58/66 | 58/66 | 0.0% | 9.6% | 0 | 0 | 0 |
| (가) | 100ms/token | g7.2xlarge (RTX PRO 4500) | 66 | 62/66 | 62/66 | 0.0% | 9.4% | 0 | 0 | 0 |
| (가) | 100ms/token | g7e.2xlarge (RTX PRO 6000) | 66 | 63/66 | 65/66 | 0.0% | 5.1% | 2 | 0 | 0 |
| (가) | 없음 | g4dn.xlarge (T4) | 75 | 72/75 | 73/75 | 0.0% | 2.7% | 0 | 0 | 0 |
| (가) | 없음 | g5.xlarge (A10G) | 75 | 73/75 | 75/75 | 0.0% | 1.3% | 0 | 0 | 0 |
| (가) | 없음 | g6.xlarge (L4) | 75 | 64/75 | 65/75 | 0.0% | 15.0% | 0 | 0 | 0 |
| (가) | 없음 | g6e.xlarge (L40S) | 75 | 67/75 | 68/75 | 0.0% | 20.5% | 0 | 0 | 0 |
| (가) | 없음 | g7.2xlarge (RTX PRO 4500) | 75 | 70/75 | 71/75 | 0.0% | 9.4% | 0 | 0 | 0 |
| (가) | 없음 | g7e.2xlarge (RTX PRO 6000) | 75 | 72/75 | 72/75 | 0.0% | 6.7% | 0 | 0 | 0 |
| (가) | 50ms | g4dn.xlarge (T4) | 9 | 4/9 | 4/9 | 3.4% | 24.8% | 0 | 0 | 0 |
| (가) | 50ms | g5.xlarge (A10G) | 9 | 8/9 | 8/9 | 0.0% | 11.9% | 0 | 0 | 0 |
| (가) | 50ms | g6.xlarge (L4) | 9 | 9/9 | 9/9 | 0.0% | 0.5% | 0 | 0 | 0 |
| (가) | 50ms | g6e.xlarge (L40S) | 9 | 4/9 | 5/9 | 1.4% | 20.5% | 0 | 0 | 0 |
| (가) | 50ms | g7.2xlarge (RTX PRO 4500) | 9 | 5/9 | 5/9 | 0.0% | 6.4% | 0 | 0 | 0 |
| (가) | 50ms | g7e.2xlarge (RTX PRO 6000) | 9 | 7/9 | 7/9 | 0.0% | 3.1% | 0 | 0 | 0 |
| (가) | 100ms | g4dn.xlarge (T4) | 9 | 5/9 | 5/9 | 1.9% | 4.1% | 0 | 0 | 0 |
| (가) | 100ms | g5.xlarge (A10G) | 9 | 8/9 | 9/9 | 0.0% | 0.0% | 0 | 0 | 0 |
| (가) | 100ms | g6.xlarge (L4) | 9 | 9/9 | 9/9 | 0.0% | 0.5% | 0 | 0 | 0 |
| (가) | 100ms | g6e.xlarge (L40S) | 9 | 5/9 | 6/9 | 0.0% | 20.5% | 0 | 0 | 0 |
| (가) | 100ms | g7.2xlarge (RTX PRO 4500) | 9 | 5/9 | 6/9 | 0.0% | 6.4% | 0 | 0 | 0 |
| (가) | 100ms | g7e.2xlarge (RTX PRO 6000) | 9 | 6/9 | 6/9 | 0.0% | 6.7% | 0 | 0 | 0 |
| (나) | 25ms/token | g4dn.xlarge (T4) | 35 | 15/35 | 17/35 | 7.4% | 49.8% | 2 | 9 | 22 |
| (나) | 25ms/token | g5.xlarge (A10G) | 44 | 27/44 | 27/44 | 0.0% | 96.7% | 0 | 0 | 22 |
| (나) | 25ms/token | g6.xlarge (L4) | 48 | 29/48 | 38/48 | 0.0% | 86.7% | 9 | 9 | 9 |
| (나) | 25ms/token | g6e.xlarge (L40S) | 48 | 40/48 | 40/48 | 0.0% | 47.1% | 0 | 9 | 9 |
| (나) | 25ms/token | g7.2xlarge (RTX PRO 4500) | 66 | 52/66 | 64/66 | 0.0% | 43.5% | 12 | 0 | 0 |
| (나) | 25ms/token | g7e.2xlarge (RTX PRO 6000) | 66 | 57/66 | 66/66 | 0.0% | 0.0% | 9 | 0 | 0 |
| (나) | 50ms/token | g4dn.xlarge (T4) | 66 | 38/66 | 38/66 | 0.0% | 93.1% | 0 | 0 | 0 |
| (나) | 50ms/token | g5.xlarge (A10G) | 66 | 62/66 | 62/66 | 0.0% | 26.7% | 0 | 0 | 0 |
| (나) | 50ms/token | g6.xlarge (L4) | 66 | 48/66 | 60/66 | 0.0% | 89.9% | 12 | 0 | 0 |
| (나) | 50ms/token | g6e.xlarge (L40S) | 66 | 60/66 | 65/66 | 0.0% | 10.8% | 5 | 0 | 0 |
| (나) | 50ms/token | g7.2xlarge (RTX PRO 4500) | 66 | 57/66 | 66/66 | 0.0% | 0.0% | 9 | 0 | 0 |
| (나) | 50ms/token | g7e.2xlarge (RTX PRO 6000) | 66 | 60/66 | 66/66 | 0.0% | 0.0% | 6 | 0 | 0 |
| (나) | 100ms/token | g4dn.xlarge (T4) | 66 | 60/66 | 64/66 | 0.0% | 18.0% | 4 | 0 | 0 |
| (나) | 100ms/token | g5.xlarge (A10G) | 66 | 65/66 | 66/66 | 0.0% | 0.0% | 1 | 0 | 0 |
| (나) | 100ms/token | g6.xlarge (L4) | 66 | 50/66 | 61/66 | 0.0% | 15.0% | 10 | 0 | 0 |
| (나) | 100ms/token | g6e.xlarge (L40S) | 66 | 57/66 | 62/66 | 0.0% | 9.6% | 5 | 0 | 0 |
| (나) | 100ms/token | g7.2xlarge (RTX PRO 4500) | 66 | 64/66 | 65/66 | 0.0% | 9.4% | 1 | 0 | 0 |
| (나) | 100ms/token | g7e.2xlarge (RTX PRO 6000) | 66 | 63/66 | 66/66 | 0.0% | 0.0% | 3 | 0 | 0 |
| (나) | 없음 | g4dn.xlarge (T4) | 75 | 72/75 | 73/75 | 0.0% | 2.7% | 0 | 0 | 0 |
| (나) | 없음 | g5.xlarge (A10G) | 75 | 73/75 | 75/75 | 0.0% | 1.3% | 0 | 0 | 0 |
| (나) | 없음 | g6.xlarge (L4) | 75 | 64/75 | 65/75 | 0.0% | 15.0% | 0 | 0 | 0 |
| (나) | 없음 | g6e.xlarge (L40S) | 75 | 67/75 | 68/75 | 0.0% | 20.5% | 0 | 0 | 0 |
| (나) | 없음 | g7.2xlarge (RTX PRO 4500) | 75 | 70/75 | 71/75 | 0.0% | 9.4% | 0 | 0 | 0 |
| (나) | 없음 | g7e.2xlarge (RTX PRO 6000) | 75 | 72/75 | 72/75 | 0.0% | 6.7% | 0 | 0 | 0 |
| (나) | 50ms | g4dn.xlarge (T4) | 9 | 7/9 | 8/9 | 0.0% | 2.7% | 2 | 0 | 0 |
| (나) | 50ms | g5.xlarge (A10G) | 9 | 9/9 | 9/9 | 0.0% | 0.0% | 0 | 0 | 0 |
| (나) | 50ms | g6.xlarge (L4) | 9 | 9/9 | 9/9 | 0.0% | 0.5% | 0 | 0 | 0 |
| (나) | 50ms | g6e.xlarge (L40S) | 9 | 4/9 | 5/9 | 1.4% | 20.5% | 0 | 0 | 0 |
| (나) | 50ms | g7.2xlarge (RTX PRO 4500) | 9 | 5/9 | 5/9 | 0.0% | 6.4% | 0 | 0 | 0 |
| (나) | 50ms | g7e.2xlarge (RTX PRO 6000) | 9 | 7/9 | 7/9 | 0.0% | 3.1% | 0 | 0 | 0 |
| (나) | 100ms | g4dn.xlarge (T4) | 9 | 5/9 | 7/9 | 0.0% | 4.0% | 0 | 0 | 0 |
| (나) | 100ms | g5.xlarge (A10G) | 9 | 8/9 | 9/9 | 0.0% | 0.0% | 0 | 0 | 0 |
| (나) | 100ms | g6.xlarge (L4) | 9 | 9/9 | 9/9 | 0.0% | 0.5% | 0 | 0 | 0 |
| (나) | 100ms | g6e.xlarge (L40S) | 9 | 5/9 | 6/9 | 0.0% | 20.5% | 0 | 0 | 0 |
| (나) | 100ms | g7.2xlarge (RTX PRO 4500) | 9 | 5/9 | 6/9 | 0.0% | 6.4% | 0 | 0 | 0 |
| (나) | 100ms | g7e.2xlarge (RTX PRO 6000) | 9 | 6/9 | 6/9 | 0.0% | 6.7% | 0 | 0 | 0 |

## 2. GPU 선택 — 비용이 가장 낮은 GPU

| 변형 | SLO | 조건 | 1위 일치 | 비용 손실 중앙값 | 비용 손실 최대 | 순위 상관 중앙값 (GPU 3종 이상) |
|---|---|---|---|---|---|---|
| (가) | 25ms/token | 66 | 41/66 | +15.9% | +90.6% | 0.68 (n=48) |
| (가) | 50ms/token | 66 | 29/66 | +7.7% | +44.7% | 0.71 (n=66) |
| (가) | 100ms/token | 66 | 21/66 | +7.7% | +44.7% | 0.77 (n=66) |
| (가) | 없음 | 75 | 22/75 | +9.5% | +44.7% | 0.77 (n=75) |
| (가) | 50ms | 9 | 1/9 | +9.5% | +14.4% | 0.83 (n=9) |
| (가) | 100ms | 9 | 1/9 | +9.5% | +14.4% | 0.83 (n=9) |
| (나) | 25ms/token | 66 | 41/66 | +0.0% | +49.9% | 0.63 (n=48) |
| (나) | 50ms/token | 66 | 29/66 | +2.5% | +44.7% | 0.71 (n=66) |
| (나) | 100ms/token | 66 | 21/66 | +7.7% | +44.7% | 0.77 (n=66) |
| (나) | 없음 | 75 | 22/75 | +9.5% | +44.7% | 0.77 (n=75) |
| (나) | 50ms | 9 | 1/9 | +9.5% | +14.4% | 0.83 (n=9) |
| (나) | 100ms | 9 | 1/9 | +9.5% | +14.4% | 0.83 (n=9) |

1위가 달랐던 조건 (변형 (가)):

- 50ms/token · Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=128]: 실측 g5.xlarge / 예측 g7e.2xlarge (비용 +18.6%)
- 50ms/token · Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=256]: 실측 g6e.xlarge / 예측 g7e.2xlarge (비용 +1.8%)
- 100ms/token · Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=512]: 실측 g5.xlarge / 예측 g7e.2xlarge (비용 +1.3%)
- 없음 · Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=512]: 실측 g5.xlarge / 예측 g7e.2xlarge (비용 +12.0%)
- 50ms/token · Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=128]: 실측 g6e.xlarge / 예측 g7e.2xlarge (비용 +2.4%)
- 50ms/token · Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=256]: 실측 g5.xlarge / 예측 g7e.2xlarge (비용 +3.3%)
- 100ms/token · Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=512]: 실측 g5.xlarge / 예측 g7e.2xlarge (비용 +6.0%)
- 없음 · Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=512]: 실측 g5.xlarge / 예측 g7e.2xlarge (비용 +17.6%)
- 50ms/token · Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=128]: 실측 g5.xlarge / 예측 g7e.2xlarge (비용 +3.4%)
- 50ms/token · Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=256]: 실측 g5.xlarge / 예측 g7e.2xlarge (비용 +7.5%)
- 100ms/token · Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=256]: 실측 g5.xlarge / 예측 g7e.2xlarge (비용 +22.8%)
- 없음 · Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=256]: 실측 g5.xlarge / 예측 g7e.2xlarge (비용 +22.8%)
- 100ms/token · Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=512]: 실측 g5.xlarge / 예측 g7e.2xlarge (비용 +9.4%)
- 없음 · Qwen/Qwen2-1.5B [max_new_tokens=512, seq_len=512]: 실측 g5.xlarge / 예측 g7e.2xlarge (비용 +20.5%)
- 없음 · TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=512]: 실측 g5.xlarge / 예측 g7e.2xlarge (비용 +8.4%)
- 100ms/token · TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=512]: 실측 g5.xlarge / 예측 g7e.2xlarge (비용 +13.3%)
- 없음 · TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=512]: 실측 g5.xlarge / 예측 g7e.2xlarge (비용 +13.3%)
- 50ms/token · TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=256]: 실측 g5.xlarge / 예측 g7e.2xlarge (비용 +3.1%)
- 100ms/token · TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=256]: 실측 g5.xlarge / 예측 g7e.2xlarge (비용 +16.5%)
- 없음 · TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=256]: 실측 g5.xlarge / 예측 g7e.2xlarge (비용 +16.5%)
- 100ms/token · TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=512]: 실측 g5.xlarge / 예측 g7e.2xlarge (비용 +6.2%)
- 없음 · TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=512]: 실측 g5.xlarge / 예측 g7e.2xlarge (비용 +15.9%)
- 25ms/token · facebook/opt-125m [max_new_tokens=128, seq_len=128]: 실측 g4dn.xlarge / 예측 g7e.2xlarge (비용 +44.7%)
- 50ms/token · facebook/opt-125m [max_new_tokens=128, seq_len=128]: 실측 g4dn.xlarge / 예측 g7e.2xlarge (비용 +44.7%)
- 100ms/token · facebook/opt-125m [max_new_tokens=128, seq_len=128]: 실측 g4dn.xlarge / 예측 g7e.2xlarge (비용 +44.7%)
- 없음 · facebook/opt-125m [max_new_tokens=128, seq_len=128]: 실측 g4dn.xlarge / 예측 g7e.2xlarge (비용 +44.7%)
- 25ms/token · facebook/opt-125m [max_new_tokens=128, seq_len=256]: 실측 g5.xlarge / 예측 g7e.2xlarge (비용 +28.4%)
- 50ms/token · facebook/opt-125m [max_new_tokens=128, seq_len=256]: 실측 g5.xlarge / 예측 g7e.2xlarge (비용 +28.4%)
- 100ms/token · facebook/opt-125m [max_new_tokens=128, seq_len=256]: 실측 g5.xlarge / 예측 g7e.2xlarge (비용 +28.4%)
- 없음 · facebook/opt-125m [max_new_tokens=128, seq_len=256]: 실측 g5.xlarge / 예측 g7e.2xlarge (비용 +28.4%)
- 50ms/token · facebook/opt-125m [max_new_tokens=128, seq_len=512]: 실측 g5.xlarge / 예측 g7e.2xlarge (비용 +21.9%)
- 100ms/token · facebook/opt-125m [max_new_tokens=128, seq_len=512]: 실측 g5.xlarge / 예측 g7e.2xlarge (비용 +21.9%)
- 없음 · facebook/opt-125m [max_new_tokens=128, seq_len=512]: 실측 g5.xlarge / 예측 g7e.2xlarge (비용 +21.9%)
- 25ms/token · facebook/opt-125m [max_new_tokens=256, seq_len=128]: 실측 g5.xlarge / 예측 g7e.2xlarge (비용 +33.6%)
- 50ms/token · facebook/opt-125m [max_new_tokens=256, seq_len=128]: 실측 g4dn.xlarge / 예측 g7e.2xlarge (비용 +39.4%)
- 100ms/token · facebook/opt-125m [max_new_tokens=256, seq_len=128]: 실측 g4dn.xlarge / 예측 g7e.2xlarge (비용 +39.4%)
- 없음 · facebook/opt-125m [max_new_tokens=256, seq_len=128]: 실측 g4dn.xlarge / 예측 g7e.2xlarge (비용 +39.4%)
- 25ms/token · facebook/opt-125m [max_new_tokens=256, seq_len=256]: 실측 g5.xlarge / 예측 g7e.2xlarge (비용 +30.0%)
- 50ms/token · facebook/opt-125m [max_new_tokens=256, seq_len=256]: 실측 g5.xlarge / 예측 g7e.2xlarge (비용 +30.0%)
- 100ms/token · facebook/opt-125m [max_new_tokens=256, seq_len=256]: 실측 g5.xlarge / 예측 g7e.2xlarge (비용 +30.0%)
- 없음 · facebook/opt-125m [max_new_tokens=256, seq_len=256]: 실측 g5.xlarge / 예측 g7e.2xlarge (비용 +30.0%)
- 50ms/token · facebook/opt-125m [max_new_tokens=256, seq_len=512]: 실측 g5.xlarge / 예측 g7e.2xlarge (비용 +24.0%)
- 100ms/token · facebook/opt-125m [max_new_tokens=256, seq_len=512]: 실측 g5.xlarge / 예측 g7e.2xlarge (비용 +24.0%)
- 없음 · facebook/opt-125m [max_new_tokens=256, seq_len=512]: 실측 g5.xlarge / 예측 g7e.2xlarge (비용 +24.0%)
- 25ms/token · facebook/opt-125m [max_new_tokens=512, seq_len=128]: 실측 g5.xlarge / 예측 g7e.2xlarge (비용 +31.6%)
- 50ms/token · facebook/opt-125m [max_new_tokens=512, seq_len=128]: 실측 g5.xlarge / 예측 g7e.2xlarge (비용 +31.6%)
- 100ms/token · facebook/opt-125m [max_new_tokens=512, seq_len=128]: 실측 g5.xlarge / 예측 g7e.2xlarge (비용 +31.6%)
- 없음 · facebook/opt-125m [max_new_tokens=512, seq_len=128]: 실측 g5.xlarge / 예측 g7e.2xlarge (비용 +31.6%)
- 25ms/token · facebook/opt-125m [max_new_tokens=512, seq_len=256]: 실측 g5.xlarge / 예측 g7e.2xlarge (비용 +27.8%)
- 50ms/token · facebook/opt-125m [max_new_tokens=512, seq_len=256]: 실측 g5.xlarge / 예측 g7e.2xlarge (비용 +27.8%)
- 100ms/token · facebook/opt-125m [max_new_tokens=512, seq_len=256]: 실측 g5.xlarge / 예측 g7e.2xlarge (비용 +27.8%)
- 없음 · facebook/opt-125m [max_new_tokens=512, seq_len=256]: 실측 g5.xlarge / 예측 g7e.2xlarge (비용 +27.8%)
- 25ms/token · facebook/opt-125m [max_new_tokens=512, seq_len=512]: 실측 g5.xlarge / 예측 g7e.2xlarge (비용 +1.0%)
- 50ms/token · facebook/opt-125m [max_new_tokens=512, seq_len=512]: 실측 g5.xlarge / 예측 g7e.2xlarge (비용 +23.6%)
- 100ms/token · facebook/opt-125m [max_new_tokens=512, seq_len=512]: 실측 g5.xlarge / 예측 g7e.2xlarge (비용 +23.6%)
- 없음 · facebook/opt-125m [max_new_tokens=512, seq_len=512]: 실측 g5.xlarge / 예측 g7e.2xlarge (비용 +23.6%)
- 100ms/token · google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=128]: 실측 g5.xlarge / 예측 g7e.2xlarge (비용 +19.6%)
- 없음 · google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=128]: 실측 g5.xlarge / 예측 g7e.2xlarge (비용 +19.6%)
- 100ms/token · google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=256]: 실측 g5.xlarge / 예측 g7e.2xlarge (비용 +20.9%)
- 없음 · google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=256]: 실측 g5.xlarge / 예측 g7e.2xlarge (비용 +20.9%)
- 100ms/token · google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=512]: 실측 g5.xlarge / 예측 g7e.2xlarge (비용 +1.1%)
- 없음 · google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=512]: 실측 g5.xlarge / 예측 g7e.2xlarge (비용 +1.1%)
- 50ms/token · google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=128]: 실측 g5.xlarge / 예측 g7e.2xlarge (비용 +12.9%)
- 100ms/token · google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=128]: 실측 g5.xlarge / 예측 g7e.2xlarge (비용 +24.1%)
- 없음 · google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=128]: 실측 g5.xlarge / 예측 g7e.2xlarge (비용 +24.1%)
- 100ms/token · google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=256]: 실측 g5.xlarge / 예측 g7e.2xlarge (비용 +9.5%)
- 없음 · google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=256]: 실측 g5.xlarge / 예측 g7e.2xlarge (비용 +9.5%)
- 100ms/token · google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=512]: 실측 g5.xlarge / 예측 g7e.2xlarge (비용 +17.0%)
- 없음 · google-t5/t5-3b [encoder_seq_len=256, max_new_tokens=512]: 실측 g5.xlarge / 예측 g7e.2xlarge (비용 +11.1%)
- 50ms/token · google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=128]: 실측 g5.xlarge / 예측 g7e.2xlarge (비용 +5.7%)
- 100ms/token · google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=128]: 실측 g5.xlarge / 예측 g7e.2xlarge (비용 +6.7%)
- 없음 · google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=128]: 실측 g5.xlarge / 예측 g7e.2xlarge (비용 +6.7%)
- 50ms/token · google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=256]: 실측 g5.xlarge / 예측 g7e.2xlarge (비용 +9.5%)
- 100ms/token · google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=256]: 실측 g5.xlarge / 예측 g7e.2xlarge (비용 +11.2%)
- 없음 · google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=256]: 실측 g5.xlarge / 예측 g7e.2xlarge (비용 +11.2%)
- 100ms/token · google-t5/t5-3b [encoder_seq_len=512, max_new_tokens=512]: 실측 g5.xlarge / 예측 g7e.2xlarge (비용 +3.5%)
- 50ms/token · google-t5/t5-base [encoder_seq_len=128, max_new_tokens=128]: 실측 g4dn.xlarge / 예측 g6.xlarge (비용 +2.5%)
- 100ms/token · google-t5/t5-base [encoder_seq_len=128, max_new_tokens=128]: 실측 g4dn.xlarge / 예측 g6.xlarge (비용 +2.5%)
- 없음 · google-t5/t5-base [encoder_seq_len=128, max_new_tokens=128]: 실측 g4dn.xlarge / 예측 g6.xlarge (비용 +2.5%)
- 25ms/token · google-t5/t5-base [encoder_seq_len=128, max_new_tokens=256]: 실측 g6.xlarge / 예측 g5.xlarge (비용 +14.1%)
- 50ms/token · google-t5/t5-base [encoder_seq_len=128, max_new_tokens=256]: 실측 g4dn.xlarge / 예측 g6.xlarge (비용 +5.4%)
- 100ms/token · google-t5/t5-base [encoder_seq_len=128, max_new_tokens=256]: 실측 g4dn.xlarge / 예측 g6.xlarge (비용 +5.4%)
- 없음 · google-t5/t5-base [encoder_seq_len=128, max_new_tokens=256]: 실측 g4dn.xlarge / 예측 g6.xlarge (비용 +5.4%)
- 25ms/token · google-t5/t5-base [encoder_seq_len=128, max_new_tokens=512]: 실측 g5.xlarge / 예측 g7e.2xlarge (비용 +49.9%)
- 50ms/token · google-t5/t5-base [encoder_seq_len=256, max_new_tokens=128]: 실측 g5.xlarge / 예측 g6.xlarge (비용 +11.0%)
- 100ms/token · google-t5/t5-base [encoder_seq_len=256, max_new_tokens=128]: 실측 g5.xlarge / 예측 g6.xlarge (비용 +11.0%)
- 없음 · google-t5/t5-base [encoder_seq_len=256, max_new_tokens=128]: 실측 g5.xlarge / 예측 g6.xlarge (비용 +11.0%)
- 50ms/token · google-t5/t5-base [encoder_seq_len=256, max_new_tokens=256]: 실측 g5.xlarge / 예측 g6.xlarge (비용 +24.9%)
- 100ms/token · google-t5/t5-base [encoder_seq_len=256, max_new_tokens=256]: 실측 g5.xlarge / 예측 g6.xlarge (비용 +24.9%)
- 없음 · google-t5/t5-base [encoder_seq_len=256, max_new_tokens=256]: 실측 g5.xlarge / 예측 g6.xlarge (비용 +24.9%)
- 25ms/token · google-t5/t5-base [encoder_seq_len=256, max_new_tokens=512]: 실측 g5.xlarge / 예측 g7e.2xlarge (비용 +42.2%)
- 25ms/token · google-t5/t5-base [encoder_seq_len=512, max_new_tokens=128]: 실측 g6e.xlarge / 예측 g7e.2xlarge (비용 +5.9%)
- 25ms/token · google-t5/t5-base [encoder_seq_len=512, max_new_tokens=256]: 실측 g6e.xlarge / 예측 g7e.2xlarge (비용 +6.6%)
- 25ms/token · google-t5/t5-base [encoder_seq_len=512, max_new_tokens=512]: 실측 g5.xlarge / 예측 g7e.2xlarge (비용 +11.9%)
- 25ms/token · google-t5/t5-small [encoder_seq_len=128, max_new_tokens=128]: 실측 g4dn.xlarge / 예측 g6.xlarge (비용 +7.3%)
- 50ms/token · google-t5/t5-small [encoder_seq_len=128, max_new_tokens=128]: 실측 g4dn.xlarge / 예측 g6.xlarge (비용 +7.3%)
- 100ms/token · google-t5/t5-small [encoder_seq_len=128, max_new_tokens=128]: 실측 g4dn.xlarge / 예측 g6.xlarge (비용 +7.3%)
- 없음 · google-t5/t5-small [encoder_seq_len=128, max_new_tokens=128]: 실측 g4dn.xlarge / 예측 g6.xlarge (비용 +7.3%)
- 25ms/token · google-t5/t5-small [encoder_seq_len=128, max_new_tokens=256]: 실측 g4dn.xlarge / 예측 g6.xlarge (비용 +7.3%)
- 50ms/token · google-t5/t5-small [encoder_seq_len=128, max_new_tokens=256]: 실측 g4dn.xlarge / 예측 g6.xlarge (비용 +7.3%)
- 100ms/token · google-t5/t5-small [encoder_seq_len=128, max_new_tokens=256]: 실측 g4dn.xlarge / 예측 g6.xlarge (비용 +7.3%)
- 없음 · google-t5/t5-small [encoder_seq_len=128, max_new_tokens=256]: 실측 g4dn.xlarge / 예측 g6.xlarge (비용 +7.3%)
- 25ms/token · google-t5/t5-small [encoder_seq_len=128, max_new_tokens=512]: 실측 g4dn.xlarge / 예측 g6.xlarge (비용 +8.2%)
- 50ms/token · google-t5/t5-small [encoder_seq_len=128, max_new_tokens=512]: 실측 g4dn.xlarge / 예측 g6.xlarge (비용 +8.2%)
- 100ms/token · google-t5/t5-small [encoder_seq_len=128, max_new_tokens=512]: 실측 g4dn.xlarge / 예측 g6.xlarge (비용 +8.2%)
- 없음 · google-t5/t5-small [encoder_seq_len=128, max_new_tokens=512]: 실측 g4dn.xlarge / 예측 g6.xlarge (비용 +8.2%)
- 25ms/token · google-t5/t5-small [encoder_seq_len=256, max_new_tokens=512]: 실측 g4dn.xlarge / 예측 g5.xlarge (비용 +3.9%)
- 50ms/token · google-t5/t5-small [encoder_seq_len=256, max_new_tokens=512]: 실측 g4dn.xlarge / 예측 g5.xlarge (비용 +3.9%)
- 100ms/token · google-t5/t5-small [encoder_seq_len=256, max_new_tokens=512]: 실측 g4dn.xlarge / 예측 g5.xlarge (비용 +3.9%)
- 없음 · google-t5/t5-small [encoder_seq_len=256, max_new_tokens=512]: 실측 g4dn.xlarge / 예측 g5.xlarge (비용 +3.9%)
- 25ms/token · google-t5/t5-small [encoder_seq_len=512, max_new_tokens=128]: 실측 g5.xlarge / 예측 g6.xlarge (비용 +19.0%)
- 50ms/token · google-t5/t5-small [encoder_seq_len=512, max_new_tokens=128]: 실측 g5.xlarge / 예측 g6.xlarge (비용 +19.0%)
- 100ms/token · google-t5/t5-small [encoder_seq_len=512, max_new_tokens=128]: 실측 g5.xlarge / 예측 g6.xlarge (비용 +19.0%)
- 없음 · google-t5/t5-small [encoder_seq_len=512, max_new_tokens=128]: 실측 g5.xlarge / 예측 g6.xlarge (비용 +19.0%)
- 25ms/token · google-t5/t5-small [encoder_seq_len=512, max_new_tokens=256]: 실측 g5.xlarge / 예측 g6.xlarge (비용 +25.8%)
- 50ms/token · google-t5/t5-small [encoder_seq_len=512, max_new_tokens=256]: 실측 g5.xlarge / 예측 g6.xlarge (비용 +25.8%)
- 100ms/token · google-t5/t5-small [encoder_seq_len=512, max_new_tokens=256]: 실측 g5.xlarge / 예측 g6.xlarge (비용 +25.8%)
- 없음 · google-t5/t5-small [encoder_seq_len=512, max_new_tokens=256]: 실측 g5.xlarge / 예측 g6.xlarge (비용 +25.8%)
- 50ms · microsoft/resnet-18 [resolution=128]: 실측 g6e.xlarge / 예측 g6.xlarge (비용 +9.5%)
- 100ms · microsoft/resnet-18 [resolution=128]: 실측 g6e.xlarge / 예측 g6.xlarge (비용 +9.5%)
- 없음 · microsoft/resnet-18 [resolution=128]: 실측 g6e.xlarge / 예측 g6.xlarge (비용 +9.5%)
- 50ms · microsoft/resnet-18 [resolution=224]: 실측 g6e.xlarge / 예측 g6.xlarge (비용 +3.6%)
- 100ms · microsoft/resnet-18 [resolution=224]: 실측 g6e.xlarge / 예측 g6.xlarge (비용 +3.6%)
- 없음 · microsoft/resnet-18 [resolution=224]: 실측 g6e.xlarge / 예측 g6.xlarge (비용 +3.6%)
- 50ms · microsoft/resnet-18 [resolution=256]: 실측 g6e.xlarge / 예측 g6.xlarge (비용 +14.4%)
- 100ms · microsoft/resnet-18 [resolution=256]: 실측 g6e.xlarge / 예측 g6.xlarge (비용 +14.4%)
- 없음 · microsoft/resnet-18 [resolution=256]: 실측 g6e.xlarge / 예측 g6.xlarge (비용 +14.4%)
- 50ms · microsoft/resnet-18 [resolution=512]: 실측 g6e.xlarge / 예측 g7e.2xlarge (비용 +11.0%)
- 100ms · microsoft/resnet-18 [resolution=512]: 실측 g6e.xlarge / 예측 g7e.2xlarge (비용 +11.0%)
- 없음 · microsoft/resnet-18 [resolution=512]: 실측 g6e.xlarge / 예측 g7e.2xlarge (비용 +11.0%)
- 50ms · microsoft/resnet-50 [resolution=128]: 실측 g6e.xlarge / 예측 g7e.2xlarge (비용 +8.8%)
- 100ms · microsoft/resnet-50 [resolution=128]: 실측 g6e.xlarge / 예측 g7e.2xlarge (비용 +8.8%)
- 없음 · microsoft/resnet-50 [resolution=128]: 실측 g6e.xlarge / 예측 g7e.2xlarge (비용 +8.8%)
- 50ms · microsoft/resnet-50 [resolution=224]: 실측 g6e.xlarge / 예측 g6.xlarge (비용 +14.3%)
- 100ms · microsoft/resnet-50 [resolution=224]: 실측 g6e.xlarge / 예측 g6.xlarge (비용 +14.3%)
- 없음 · microsoft/resnet-50 [resolution=224]: 실측 g6e.xlarge / 예측 g6.xlarge (비용 +14.3%)
- 50ms · microsoft/resnet-50 [resolution=256]: 실측 g6e.xlarge / 예측 g7e.2xlarge (비용 +9.3%)
- 100ms · microsoft/resnet-50 [resolution=256]: 실측 g6e.xlarge / 예측 g7e.2xlarge (비용 +9.3%)
- 없음 · microsoft/resnet-50 [resolution=256]: 실측 g6e.xlarge / 예측 g7e.2xlarge (비용 +9.3%)
- 50ms · microsoft/resnet-50 [resolution=512]: 실측 g6e.xlarge / 예측 g7e.2xlarge (비용 +11.1%)
- 100ms · microsoft/resnet-50 [resolution=512]: 실측 g6e.xlarge / 예측 g7e.2xlarge (비용 +11.1%)
- 없음 · microsoft/resnet-50 [resolution=512]: 실측 g6e.xlarge / 예측 g7e.2xlarge (비용 +11.1%)
- 25ms/token · openai-community/gpt2 [max_new_tokens=128, seq_len=256]: 실측 g5.xlarge / 예측 g7e.2xlarge (비용 +25.3%)
- 50ms/token · openai-community/gpt2 [max_new_tokens=128, seq_len=256]: 실측 g5.xlarge / 예측 g7e.2xlarge (비용 +25.3%)
- 100ms/token · openai-community/gpt2 [max_new_tokens=128, seq_len=256]: 실측 g5.xlarge / 예측 g7e.2xlarge (비용 +25.3%)
- 없음 · openai-community/gpt2 [max_new_tokens=128, seq_len=256]: 실측 g5.xlarge / 예측 g7e.2xlarge (비용 +25.3%)
- 25ms/token · openai-community/gpt2 [max_new_tokens=256, seq_len=256]: 실측 g5.xlarge / 예측 g7e.2xlarge (비용 +30.3%)
- 50ms/token · openai-community/gpt2 [max_new_tokens=256, seq_len=256]: 실측 g5.xlarge / 예측 g7e.2xlarge (비용 +30.3%)
- 100ms/token · openai-community/gpt2 [max_new_tokens=256, seq_len=256]: 실측 g5.xlarge / 예측 g7e.2xlarge (비용 +30.3%)
- 없음 · openai-community/gpt2 [max_new_tokens=256, seq_len=256]: 실측 g5.xlarge / 예측 g7e.2xlarge (비용 +30.3%)
- 25ms/token · openai-community/gpt2-medium [max_new_tokens=128, seq_len=128]: 실측 g6e.xlarge / 예측 g7e.2xlarge (비용 +10.3%)
- 50ms/token · openai-community/gpt2-medium [max_new_tokens=128, seq_len=128]: 실측 g5.xlarge / 예측 g7e.2xlarge (비용 +21.3%)
- 100ms/token · openai-community/gpt2-medium [max_new_tokens=128, seq_len=128]: 실측 g5.xlarge / 예측 g7e.2xlarge (비용 +21.3%)
- 없음 · openai-community/gpt2-medium [max_new_tokens=128, seq_len=128]: 실측 g5.xlarge / 예측 g7e.2xlarge (비용 +21.3%)
- 25ms/token · openai-community/gpt2-medium [max_new_tokens=128, seq_len=256]: 실측 g5.xlarge / 예측 g7e.2xlarge (비용 +15.3%)
- 50ms/token · openai-community/gpt2-medium [max_new_tokens=128, seq_len=256]: 실측 g5.xlarge / 예측 g7e.2xlarge (비용 +23.2%)
- 100ms/token · openai-community/gpt2-medium [max_new_tokens=128, seq_len=256]: 실측 g5.xlarge / 예측 g7e.2xlarge (비용 +23.2%)
- 없음 · openai-community/gpt2-medium [max_new_tokens=128, seq_len=256]: 실측 g5.xlarge / 예측 g7e.2xlarge (비용 +23.2%)
- 25ms/token · openai-community/gpt2-medium [max_new_tokens=256, seq_len=128]: 실측 g5.xlarge / 예측 g7e.2xlarge (비용 +14.3%)
- 50ms/token · openai-community/gpt2-medium [max_new_tokens=256, seq_len=128]: 실측 g5.xlarge / 예측 g7e.2xlarge (비용 +25.9%)
- 100ms/token · openai-community/gpt2-medium [max_new_tokens=256, seq_len=128]: 실측 g5.xlarge / 예측 g7e.2xlarge (비용 +25.9%)
- 없음 · openai-community/gpt2-medium [max_new_tokens=256, seq_len=128]: 실측 g5.xlarge / 예측 g7e.2xlarge (비용 +25.9%)
- 25ms/token · openai-community/gpt2-medium [max_new_tokens=256, seq_len=256]: 실측 g5.xlarge / 예측 g7e.2xlarge (비용 +31.7%)
- 50ms/token · openai-community/gpt2-medium [max_new_tokens=256, seq_len=256]: 실측 g5.xlarge / 예측 g7e.2xlarge (비용 +26.8%)
- 100ms/token · openai-community/gpt2-medium [max_new_tokens=256, seq_len=256]: 실측 g5.xlarge / 예측 g7e.2xlarge (비용 +26.8%)
- 없음 · openai-community/gpt2-medium [max_new_tokens=256, seq_len=256]: 실측 g5.xlarge / 예측 g7e.2xlarge (비용 +26.8%)
- 50ms/token · openai-community/gpt2-xl [max_new_tokens=128, seq_len=128]: 실측 g5.xlarge / 예측 g7e.2xlarge (비용 +8.0%)
- 100ms/token · openai-community/gpt2-xl [max_new_tokens=128, seq_len=128]: 실측 g5.xlarge / 예측 g7e.2xlarge (비용 +8.0%)
- 없음 · openai-community/gpt2-xl [max_new_tokens=128, seq_len=128]: 실측 g5.xlarge / 예측 g7e.2xlarge (비용 +8.0%)
- 100ms/token · openai-community/gpt2-xl [max_new_tokens=128, seq_len=256]: 실측 g5.xlarge / 예측 g7e.2xlarge (비용 +12.0%)
- 없음 · openai-community/gpt2-xl [max_new_tokens=128, seq_len=256]: 실측 g5.xlarge / 예측 g7e.2xlarge (비용 +12.0%)
- 100ms/token · openai-community/gpt2-xl [max_new_tokens=256, seq_len=128]: 실측 g5.xlarge / 예측 g7e.2xlarge (비용 +13.6%)
- 없음 · openai-community/gpt2-xl [max_new_tokens=256, seq_len=128]: 실측 g5.xlarge / 예측 g7e.2xlarge (비용 +13.6%)
- 50ms/token · openai-community/gpt2-xl [max_new_tokens=256, seq_len=256]: 실측 g5.xlarge / 예측 g7e.2xlarge (비용 +14.0%)
- 100ms/token · openai-community/gpt2-xl [max_new_tokens=256, seq_len=256]: 실측 g6e.xlarge / 예측 g7e.2xlarge (비용 +3.8%)
- 없음 · openai-community/gpt2-xl [max_new_tokens=256, seq_len=256]: 실측 g6e.xlarge / 예측 g7e.2xlarge (비용 +3.8%)

## 3. 손실이 큰 사례 (상위 10, 변형 (가))

| GPU | 조건 | SLO | 실측 선택 | 예측 선택 | 손실 | 원인 후보 (자동 표시, 단정 아님) |
|---|---|---|---|---|---|---|
| g5.xlarge (A10G) | TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=128] | 25ms/token | b32 | b1 | 96.5% | P90 과대예측: 실측 최적 배치의 예측 P90 > 한도 ≥ 실측 지연 |
| g5.xlarge (A10G) | TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=256] | 25ms/token | b32 | b1 | 96.5% | P90 과대예측: 실측 최적 배치의 예측 P90 > 한도 ≥ 실측 지연 |
| g5.xlarge (A10G) | TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=256] | 25ms/token | b32 | b1 | 96.4% | P90 과대예측: 실측 최적 배치의 예측 P90 > 한도 ≥ 실측 지연 |
| g6.xlarge (L4) | TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=128, seq_len=128] | 25ms/token | b32 | b1 | 95.7% | P90 과대예측: 실측 최적 배치의 예측 P90 > 한도 ≥ 실측 지연 |
| g7.2xlarge (RTX PRO 4500) | Qwen/Qwen2-1.5B [max_new_tokens=256, seq_len=512] | 25ms/token | b32 | b1 | 94.6% | P90 과대예측: 실측 최적 배치의 예측 P90 > 한도 ≥ 실측 지연 |
| g7.2xlarge (RTX PRO 4500) | Qwen/Qwen2-1.5B [max_new_tokens=128, seq_len=512] | 25ms/token | b32 | b1 | 94.5% | P90 과대예측: 실측 최적 배치의 예측 P90 > 한도 ≥ 실측 지연 |
| g5.xlarge (A10G) | TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=256] | 25ms/token | b16 | b1 | 93.6% | P90 과대예측: 실측 최적 배치의 예측 P90 > 한도 ≥ 실측 지연 |
| g7.2xlarge (RTX PRO 4500) | google-t5/t5-3b [encoder_seq_len=128, max_new_tokens=256] | 25ms/token | b16 | b1 | 93.4% | P90 과대예측: 실측 최적 배치의 예측 P90 > 한도 ≥ 실측 지연 |
| g5.xlarge (A10G) | TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=256, seq_len=512] | 25ms/token | b16 | b1 | 93.3% | P90 과대예측: 실측 최적 배치의 예측 P90 > 한도 ≥ 실측 지연 |
| g5.xlarge (A10G) | TinyLlama/TinyLlama-1.1B-Chat-v1.0 [max_new_tokens=512, seq_len=512] | 25ms/token | b16 | b1 | 93.3% | P90 과대예측: 실측 최적 배치의 예측 P90 > 한도 ≥ 실측 지연 |

## 4. 변형 (가) vs (나)

| SLO | 변형 | 2% 이내 | 손실 최대 | SLO 위반 | 추천 불가 |
|---|---|---|---|---|---|
| 25ms/token | (가) 예측 P90 ≤ 한도 (제품 현재 동작) | 169/307 | 96.5% | 2 | 27 |
| 25ms/token | (나) 예측 중앙값 × 1.05 ≤ 한도 | 252/307 | 96.7% | 32 | 27 |
| 50ms/token | (가) 예측 P90 ≤ 한도 (제품 현재 동작) | 269/378 | 92.2% | 2 | 18 |
| 50ms/token | (나) 예측 중앙값 × 1.05 ≤ 한도 | 357/396 | 93.1% | 32 | 0 |
| 100ms/token | (가) 예측 P90 ≤ 한도 (제품 현재 동작) | 362/396 | 35.6% | 11 | 0 |
| 100ms/token | (나) 예측 중앙값 × 1.05 ≤ 한도 | 384/396 | 18.0% | 24 | 0 |
| 없음 | (가) 예측 P90 ≤ 한도 (제품 현재 동작) | 424/450 | 20.5% | 0 | 0 |
| 없음 | (나) 예측 중앙값 × 1.05 ≤ 한도 | 424/450 | 20.5% | 0 | 0 |
| 50ms | (가) 예측 P90 ≤ 한도 (제품 현재 동작) | 38/54 | 24.8% | 0 | 0 |
| 50ms | (나) 예측 중앙값 × 1.05 ≤ 한도 | 43/54 | 20.5% | 2 | 0 |
| 100ms | (가) 예측 P90 ≤ 한도 (제품 현재 동작) | 41/54 | 20.5% | 0 | 0 |
| 100ms | (나) 예측 중앙값 × 1.05 ≤ 한도 | 43/54 | 20.5% | 0 | 0 |

(가)는 제품 현재 동작이다. (나)는 시험에서 본 대안일 뿐 제품에 적용하라는 제안이 아니다 — 예측기 P90 계수 등은 `../CloudGPUFit/` 를 고치지 않고 **제안으로만** 적는다 (D5).
