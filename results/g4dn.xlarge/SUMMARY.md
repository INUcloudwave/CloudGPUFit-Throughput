# g4dn.xlarge 본측정 요약 (2026-11-01 16:03~19:30 UTC)

- 인스턴스: g4dn.xlarge (Tesla T4), us-east-1b, AMI `ami-053b4d546beb23324` (Deep Learning Base AMI with Single CUDA, Amazon Linux 2023), driver 595.112.07
- 환경: Python 3.11.18 / torch 2.6.0+cu124 / cuDNN 9.1 (`unset LD_LIBRARY_PATH` — AMI 의 시스템 cuDNN 9.2 대신 torch 동봉판) / transformers 4.45.1 / numpy 2.4.6
- 하네스: `script@e1ba444`, dirty=False, `--strict-env` 통과 (env_pin 경고 0)
- 규모: 7모델 × 배치 {1,8,16,32,64,128} × 반복 3 = 126행, 전부 ok·평형 판정 통과. 소요 3.4시간
- 예측: CloudGPUFit `localPrototype@d667003` (eager_v6), venv-pred (Python 3.11 / torch 2.6 CPU). `compare/`
- 보정: `calibrate/throughput_calibration_g4dn.xlarge.json`

## 결론
1. **지속 부하 하락 없음.** C ÷ A 중앙값 1.001 (b≥8 범위 0.97~1.02). GPU 최고 45℃, sw_power_cap 상태에서도 클럭 안정. Colab(75~81℃)에서 본 하락·출렁임은 환경 탓.
2. **남는 오차는 예측기의 단일 요청 지연(A) 오차이며 모델마다 방향이 다르다.** 예측 vs C 오차(b≥8) 평균 9.7%.
   - ResNet-18/50: 예측이 높음(+2~19%, 배치가 클수록 커짐) — compute 과소예측
   - OPT-125m/350m: 거의 정확(−4~+1%)
   - Qwen2-1.5B, T5-small(b≥32), Wav2Vec2: 예측이 낮음(−8~−20%)
3. **GPU당 단일 보정 계수는 쓰면 안 된다.** `sustained_correction.status = inconclusive`, k(main) 중앙값 1.027 (0.76~1.26), `k_varies_by_model` 경고. 모델 하나씩 빼는 검증에서 보정 후 오차가 9.7% → 10.8%로 오히려 커짐.
4. 반복 3회 간 C 의 CV ≤ 0.4% — 측정 잡음은 예측 오차보다 한 자릿수 이상 작다.
5. 배치 1은 예측이 −32~+60%로 흩어짐(호스트 오버헤드 구간) — `small_batch_not_calibrated`.

## 예측기 담당에게 전달할 것
- 모델별 compute 비율(예측/실측): ResNet 0.83~0.98(과소), Qwen 1.10~1.35, Wav2Vec2 1.13~1.17, T5 b≥32 1.10~1.25(과대)
- P90 예측이 실측보다 +40~+110% 높음 (실측 P90 ≈ median, g4dn 계수 1.334 영향)
- Qwen2 logits 가 transformers 4.45.1 에서 fp32 로 나와 D2H 가 예측식(fp16)의 2배
