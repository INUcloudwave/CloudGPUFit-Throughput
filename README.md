# Throughput — CloudGPUFit 처리량 파트 (실측 데이터 + 측정·분석 코드)

CloudGPUFit 졸업작품에서 **처리량(throughput) 파트**를 맡아 수행한 실측 데이터와,
그 데이터를 측정하고 분석한 코드를 모은 폴더입니다. (담당: Dailiz)

CloudGPUFit 제품 코드(web, orchestrator, 예측기)는 들어 있지 않습니다. 제품 코드는 팀 저장소에서 따로 관리합니다.
`results/` 에는 실제 GPU 에서 측정한 데이터와 그 데이터로 낸 분석 결과만 있습니다(테스트용 합성 데이터는 넣지 않았습니다).

## 한 줄 결론

- **처리량 = 배치 ÷ 배치 1회 지연** 식은 연속으로 계속 처리해도 그대로 성립합니다.
  AWS GPU 6종에서 지속 처리량 ÷ 단일 요청 처리량(C/A) 중앙값이 0.999~1.006이었습니다.
- 그래서 처리량 보정 계수는 쓰지 않습니다. 제품 처리량의 오차는 **예측기의 지연 예측**에서 나옵니다.
- 배치를 키우면 처리량은 늘지만 그 폭이 GPU마다 다르고, 작은 배치는 CPU(호스트), 큰 배치는 GPU 메모리 대역폭이 한계입니다.
- **가장 빠른 GPU가 가장 싼 GPU는 아닙니다.** 지연 기준이 느슨하면 g5(A10G), 빡빡하면 g7e가 비용 1위가 많았습니다.

## 폴더 구조

```
Throughput/
├── README.md                  이 문서
├── docs/
│   ├── HARNESS.md             측정 하네스 설명서 (설계, 처리량 세 정의 A/B/C, 사용법)
│   └── HANDOFF.md             작업 기록·인수인계 문서 (전체 진행 경위, 결과, 명령 모음)
├── models.json                1라운드 측정 모델 카탈로그
├── models_r2.json             2라운드 측정 모델 카탈로그 (13개 모델, 94 실행, 인스턴스당 564조건)
├── requirements.txt           분석용 패키지
├── requirements-measure.lock.txt  GPU 측정 환경 고정 버전
├── measure/                   측정 코드 (GPU 인스턴스에서 실행)
│   ├── harness.py             한 조건을 재는 하네스 (지연, 처리량 A/B/C, GPU 클럭·온도·전력)
│   ├── run_measure.py         모델 하나 측정
│   ├── run_plan.py            카탈로그 기반 일괄 측정 (본측정은 이것으로)
│   ├── workloads/             워크로드별 입력 생성 (이미지, 텍스트, generate 등)
│   ├── env_pin.json           측정 환경 버전 고정값
│   └── thermal_overrides.json GPU별 열 보호 온도
├── common/                    공통 코드 (catalog.py: 모델 카탈로그, results_io.py: 결과 읽기·검증)
├── analysis/                  분석 코드 (노트북에서 실행)
│   ├── analyze.py             처리량 곡선, 최적 배치, SLO별 비용 순위, OOM 지도, C/A
│   ├── round2.py              2라운드(generate) 분석
│   ├── compare.py             실측 ↔ CloudGPUFit 예측 대조 (예측기 필요)
│   ├── calibrate.py           처리량 보정 계수 검증 (결론: 쓰지 않음)
│   ├── agreement.py           예측 곡선으로 고른 배치가 실측과 맞는지 (일치율)
│   ├── recommend.py           실측 곡선 기반 인스턴스 추천 실험
│   ├── recommend_agreement.py 예측으로 고른 추천을 실측으로 평가
│   └── selection.py           최적 배치 선택 공용 규칙
└── results/                   실측 데이터와 분석 결과 (아래 표)
```

## 측정 데이터 (results/)

| 단계 | 시기 | 환경 | 폴더 | 내용 |
|---|---|---|---|---|
| 0. 첫 실측 | 2026-09~10 | Colab T4 | `results_colab/`, `colab-t4-v4/`, `colab-t4-v5/` | ResNet-18/50 등. Colab 환경(느린 CPU, 고온) 때문에 오차가 커서 AWS로 옮김 |
| 1. 1라운드 | 2026-11-09 | AWS g4dn(T4)·g6(L4) | `g4dn.xlarge/`, `g6.xlarge/`, `trial/` | 7개 모델 + BERT, 첫 토큰(forward) 기준. 각 폴더의 `SUMMARY.md`·`compare/`·`calibrate/` 참고. `g6.xlarge_partial_1101/` 은 중단된 앞선 실행으로 분석에서 제외 |
| 1라운드 분석 | | | `analysis_g4dn_g6/`, `analysis_g4dn_g6_full/`, `compare_g4dn.xlarge.*`, `predictions_g4dn.xlarge.json` | 처리량 곡선, C/A, 최적 배치, 예측 대조 |
| **2. 2라운드** | 2026-11-15~16 | **AWS 6종** (g4dn·g5·g6·g6e·g7·g7e) | **`r2/`**, `r2_fix/` | 13개 모델 × 입력 조건 × 배치 1·8·16·32·64·128, HF `generate()` 전체(입력→출력 토큰 전부). 인스턴스당 564행, 총 3,384행 |
| 2라운드 합본 | | | **`r2_measurements_6gpu.csv`** | 6종 전체를 한 표로 (g4dn 은 `r2_fix` 재측정 값 반영). **처음 보기엔 이 파일이 가장 편합니다** |
| 2라운드 분석 | | | **`analysis_r2/`** (최종, 6종) | 처리량 곡선 그래프, `best_batch_summary_r2`(SLO별 비용 1위), `slo_sweep`, `oom_map`, `representative_ca`(C/A) |
| | | | `analysis_r2_prelim/` | 1차 분석(5종)과 예측 대조 `compare/<인스턴스>/` (예측 곡선 원본 포함) |
| | | | `analysis_r2_v2/` | 중간 분석본 (`analysis_r2` 이전) |
| 추천 실험 | 2026-11-17~18 | | `recommend/`, `recommend_agreement/` | 실측 곡선으로 고른 인스턴스, 예측 곡선으로 고른 추천의 실측 평가 |
| 가격 | | us-east-1 온디맨드 | `prices_us-east-1*.json`, `instance_sizes_us-east-1.json` | |

### 2라운드 측정 환경

| 인스턴스 | GPU (VRAM) | torch | 행 | 성공 | OOM |
|---|---|---|---|---|---|
| g4dn.xlarge | T4 (16GB) | 2.6.0+cu124 | 564 | 506 | 58 |
| g5.xlarge | A10G (24GB) | 2.6.0+cu124 | 564 | 529 | 35 |
| g6.xlarge | L4 (24GB) | 2.6.0+cu124 | 564 | 529 | 35 |
| g6e.xlarge | L40S (48GB) | 2.6.0+cu124 | 564 | 554 | 10 |
| g7.2xlarge | RTX PRO 4500 Blackwell (32GB) | 2.7.1+cu128 | 564 | 540 | 24 |
| g7e.2xlarge | RTX PRO 6000 Blackwell (96GB) | 2.7.1+cu128 | 564 | 564 | 0 |

- 공통: us-east-1 온디맨드, Deep Learning Base AMI(AL2023), 드라이버 595.112.07, transformers 4.45.1, fp16, eager, 정적 배치
- 프로토콜: 모델마다 1분 예열 → 조건마다 워밍업(첫 조건 3회, 이후 1회) → 측정 3회(g6만 5회).
  대표 조건(배치 32, 입력 256·출력 128 / 이미지 224)은 60~120초 연속 처리(지속 처리량 C)도 측정
- g7·g7e는 Blackwell(sm_120)이라 torch 2.6.0에 커널이 없어 2.7.1로 측정했습니다.
- g4dn 8조건(Qwen2·TinyLlama 출력 512의 b128, 입력 512의 b64)은 시계 오차로 처음에 실패해 `r2_fix/`에서 다시 측정했습니다.

### 원본(jsonl) 형식

`r2/<인스턴스>/<모델>__<조건>.jsonl` — 파일 하나가 (모델, 입력 조건) 하나, 한 줄이 배치 하나입니다. 주요 필드:

| 필드 | 뜻 |
|---|---|
| `status` | `ok` / `oom`(메모리 부족) / `skipped_oom`(더 작은 배치에서 OOM 이 나 건너뜀) / `error` |
| `latency_median_ms`, `latency_p90_ms`, `latency_max_ms` | 요청 1회(= 배치 1회 전체) 시간. 반복 값은 `latency_samples_ms` |
| `ttft_median_ms`, `tpot_median_ms` | 첫 토큰까지 시간, 토큰 1개 생성 시간 |
| `throughput_rps_single` | 처리량 A = 배치 ÷ 지연 중앙값 |
| `throughput_rps_steady` | 처리량 C = 연속 처리 후반 구간 중앙값 (대표 조건만) |
| `max_memory_reserved_mb` | PyTorch reserved 메모리 최댓값 |
| `env` | GPU·CPU·드라이버·클럭·온도·인스턴스 정보 |

## 실행 방법 (저장소 루트에서)

```bash
pip install -r requirements.txt

# 2라운드 분석 다시 내기 (출력: results/analysis_r2 와 같은 형식)
python -m analysis.analyze --results "results/r2/*/*.jsonl" "results/r2_fix/*/*.jsonl" \
       --prices results/prices_us-east-1_r2.json --slo-per-token-ms 25,50,100 --slo-ms 50,100

# GPU 인스턴스에서 측정 (예: 2라운드 본측정)
pip install -r requirements-measure.lock.txt
python -m measure.run_plan --catalog models_r2.json --roles sweep \
  --repeats 1 --warmup 3 --warmup-rest 1 --iters 5 --sustained-policy representative \
  --thermal-guard-c <GPU별 값> --strict-env --out-dir results
```

- `analysis/compare.py` 와 `agreement.py` 는 CloudGPUFit 실행시간 예측기를 불러야 해서, 예측기가 설치된 별도 환경이 필요합니다. 이미 만든 대조 결과는 `results/analysis_r2_prelim/compare/` 에 있습니다.
- 자세한 명령과 옵션은 `docs/HANDOFF.md` 5장을 참고하세요.

## 주의

- 반복 3회라 P90 은 통계적으로 불안정합니다. 실측으로 SLO 를 판정할 때는 `latency_max_ms` 를 썼습니다.
- 정적 배치(모든 요청이 같은 입력·출력 길이)입니다. vLLM 같은 연속 배치 서빙 엔진은 다르게 동작합니다.
- gr6.4xlarge 는 vCPU 할당량 문제로 측정하지 못했습니다.
- `docs/HANDOFF.md` 는 작업 중에 쓴 기록이라, 일부 추천 로직 설명(목표 사용률 80% 등)은 최종 제품 로직과 다릅니다. 최종 추천 로직은 팀 저장소의 CloudGPUFit 문서를 따릅니다.
