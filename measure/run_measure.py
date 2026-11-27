"""배치 격자 실행 CLI (명령서 03). 오케스트레이션만 한다 — 측정은 harness, 모델/입력은 workload가 한다.

이 파일에 `torch.cuda.Event`나 `AutoModel`이 등장하면 층이 잘못 나뉜 것이다 (§1).
"""

from __future__ import annotations

import argparse
import contextlib
import json
import datetime
import os
import secrets
import sys
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import torch

from measure import harness
from measure import workloads  # noqa: F401  (import 부작용으로 워크로드들을 등록한다)
from measure.workloads import base, registry
from measure.workloads import generate as generate_wl

# predict_eager_runtime.SUPPORTED_BATCH_SIZES 를 그대로 베껴 적음 (D4/W3와 같은 규율).
SUPPORTED_BATCH_SIZES = {1, 8, 16, 32, 64, 128}

# 09 — latency_*/throughput_rps_single/residual_median_ms의 정의가 wall 기준으로 바뀐다 (v3).
# 10 — v4: 필드 추가만(쿨다운·B_cold·반복·순서·전력/클럭 저하 사유). 기존 필드의 정의는 그대로.
# 11 — v5: 필드 추가만(thermal_mode·burn_in·steady_check·condition_start_temp_c, env 확장). 정의 변경 없음.
# 13 — v6: 필드 추가만(thermal_guard_c·thermal_guard_source, env.temp_thresholds_origin). 정의 변경 없음.
# 14-A — v7: 필드 추가만(mode·generate 단계 시간·메모리·model_config·OOM/skipped/fallback 행 등). forward 행의 기존 필드 정의는
#          그대로다. generate 행은 workload_definition="generate_request_e2e_v1" 로 구분한다.
_SCHEMA_VERSION = 7

_THERMAL_GUARD_MARGIN_C = 5  # 10 §2.4 — shutdown 임계값 - 5 이상이면 run 중단
_FALLBACK_BATCH = 16  # 14-A §5.3 — 대표 배치(32)가 OOM 이면 이 배치로 지속 측정한다. 모든 모델·GPU 공통 (사용자 결정)

_ROW_KEYS = (
    "schema_version",
    "status",
    "model",
    "workload_type",
    "dtype",
    "engine_mode",
    "batch_size",
    "params",
    "normalized_params",
    "target_instance",
    "gpu_name",
    "throughput_rps_single",
    "throughput_rps_burst",
    "throughput_rps_steady",
    "throttle_ratio",
    "pipelining_gain",
    "latency_median_ms",
    "latency_p90_ms",
    "latency_min_ms",
    "latency_max_ms",
    "latency_std_ms",
    "gpu_span_median_ms",
    "gpu_span_p90_ms",
    "host_gap_median_ms",
    "h2d_median_ms",
    "compute_median_ms",
    "d2h_median_ms",
    "residual_median_ms",
    "sustained_windows",
    "sustained_total_iters",
    "sustained_duration_s",
    "sustained_tail_cv",
    "sustained_tail_min_rps",
    "sustained_tail_max_rps",
    "sustained_clock_min_mhz",
    "sustained_clock_max_mhz",
    "sustained_power_max_w",
    "sustained_temp_max_c",
    "sustained_throttle_flags",
    "throughput_rps_burst_cold",
    "throttle_ratio_cold",
    "cold_window",
    "cold_window_s",
    "single_warmup_s",
    "cooldown",
    "run_id",
    "repeat_index",
    "condition_index",
    "batch_order",
    "thermal_mode",
    "burn_in",
    "steady_check",
    "condition_start_temp_c",
    "thermal_guard_c",
    "thermal_guard_source",
    "workload_definition",
    # 14-A v7 — 필드 추가만
    "mode",
    "row_kind",
    "max_new_tokens",
    "generated_tokens",
    "input_token_id",
    "pad_token_id_used",
    "ttft_median_ms",
    "decode_median_ms",
    "tpot_median_ms",
    "throughput_tokens_per_s",
    "latency_cv",
    "max_memory_allocated_mb",
    "max_memory_reserved_mb",
    "gpu_memory_total_mb",
    "model_build",
    "model_config",
    "sustained_measured",
    "sustained_calls",
    "call_gpu_metrics",
    "sustained_fallback_from_batch",
    "oom_stage",
    "skipped_due_to_batch",
    "expected_input_bytes",
    "expected_output_bytes",
    "measured_input_bytes",
    "measured_output_bytes",
    "iters",
    "warmup",
    "warmup_used",
    "sustained_window_s",
    "sustained_warmup_s",
    "latency_samples_ms",
    "gpu_span_samples_ms",
    "error_type",
    "error_message",
    "env",
    "warnings",
    "measured_at",
)


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="예측기 검증용 처리량/레이턴시 실측 CLI")
    p.add_argument("--model", required=True, help="HF model id")
    p.add_argument(
        "--workload-type",
        default=None,
        help="명시하면 판별 결과와 대조하고 다르면 예외 (02 §3.1)",
    )
    p.add_argument("--batch-sizes", default="1,8,16,32,64,128")
    p.add_argument(
        "--param",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="워크로드별 파라미터 (여러 번 가능, 정수값). 받는 키는 spec.param_keys로 정해진다 (08 §4.2)",
    )
    p.add_argument("--iters", type=int, default=50, help="A(단일요청)용")
    p.add_argument("--warmup", type=int, default=20, help="A(단일요청)용")
    p.add_argument(
        "--warmup-rest",
        type=int,
        default=None,
        help="15 — 주면 실행(프로세스)의 첫 조건만 --warmup 횟수, 같은 실행의 나머지 조건은 이 횟수만 워밍업한다. "
        "기본(None)은 모든 조건이 --warmup. 0 은 허용하되 경고(이후 조건 워밍업 없음). 예열·지속 측정 워밍업·시간 기반 웜업은 바꾸지 않는다",
    )
    p.add_argument(
        "--mode",
        choices=("forward", "generate"),
        default="forward",
        help="측정 모드 (14-A). forward(기본) = 1라운드 동작 그대로, generate = 답변 생성 포함 요청 단위 처리량 (decoder_llm·text_encdec 만)",
    )
    p.add_argument(
        "--sustained-duration",
        type=float,
        default=None,
        help="C(지속) 측정 길이(초). 생략하면 forward 60, generate 120 (14-A §2.2)",
    )
    p.add_argument("--sustained-window", type=float, default=5.0, help="윈도우 크기(초)")
    p.add_argument("--sustained-warmup", type=float, default=10.0, help="지속 측정 워밍업(초)")
    p.add_argument(
        "--skip-sustained",
        action="store_true",
        help="A만 재고 싶을 때(디버깅용). 기본 경로에서 쓰지 말 것",
    )
    p.add_argument(
        "--no-sustained",
        action="store_true",
        help="C 를 재지 않는다 (14-A §4.3). --skip-sustained 와 달리 디버그용이 아니다 — 행에 sustained_measured=false 만 남기고 경고하지 않는다",
    )
    p.add_argument(
        "--sustained-at",
        default=None,
        metavar="batch=N[,KEY=V...]",
        help="이 배치에서만 C 를 잰다 (14-A §4.4). 예: batch=32. batch 외 키는 이 실행의 --param 과 같아야 한다. "
        "대표 배치가 OOM 이면 배치 16 으로 대체한다 (§5.3)",
    )
    p.add_argument(
        "--burn-in-shared",
        action="store_true",
        help="이 모델의 앞 실행이 이미 예열했다 — 예열을 건너뛰고 행에 burn_in_shared_with_previous_run 정보를 남긴다 "
        "(--no-burn-in 의 burn_in_skipped 경고와 구분). run_plan 이 모델의 첫 실행 뒤에 붙인다",
    )
    p.add_argument("--single-warmup-s", type=float, default=5.0, help="A 앞의 시간 기반 웜업(초) (10 §3)")
    p.add_argument("--cold-window-s", type=float, default=5.0, help="식은 버스트 B_cold 윈도우 길이(초) (10 §4)")
    p.add_argument("--repeats", type=int, default=3, help="조건당 반복 수. 반복이 바깥 루프다 (10 §5.1, 11 §6.1: 표준편차를 내려면 최소 3)")
    p.add_argument("--batch-order", choices=("asc", "desc"), default="asc", help="배치 순서 (10 §5.1)")
    p.add_argument("--cooldown-max-wait-s", type=float, default=120.0, help="쿨다운 최대 대기(초). 넘으면 warning만 (10 §2.2)")
    p.add_argument(
        "--cooldown-target-c",
        type=float,
        default=None,
        help="쿨다운 목표 온도. run_plan이 넘긴다. 생략하면 실행 시작 시 대기 온도+5℃ 를 직접 잰다",
    )
    p.add_argument("--idle-temp-c", type=float, default=None, help="기록용: --cooldown-target-c 를 계산한 대기 온도")
    p.add_argument(
        "--cooldown-source",
        choices=("cli", "run_plan"),
        default="cli",
        help="--cooldown-target-c 의 출처 표기 (10 §9 cooldown.target_source)",
    )
    p.add_argument(
        "--thermal-mode",
        choices=("warm", "cold"),
        default="warm",
        help="warm(기본): 예열 후 쿨다운 없이 연달아 평형 상태를 잰다(보정용 본측정). "
        "cold: 10의 동작(쿨다운 -> B_cold -> A -> 지속, 분석용) (11 §3.1)",
    )
    p.add_argument("--burn-in-min-s", type=float, default=60.0, help="warm 모드 예열 최소 시간(초) (11 §3.2)")
    p.add_argument("--burn-in-max-s", type=float, default=600.0, help="warm 모드 예열 최대 시간(초). 넘으면 warning만")
    p.add_argument("--no-burn-in", action="store_true", help="예열을 건너뛴다(디버그용, warning burn_in_skipped)")
    p.add_argument("--sustained-max-s", type=float, default=240.0, help="평형 판정 연장을 포함한 지속 측정 시간 상한(초) (11 §4)")
    p.add_argument("--no-steady-check", action="store_true", help="평형 판정·연장을 끈다 (11 §4)")
    p.add_argument(
        "--thermal-guard-c",
        type=float,
        default=None,
        help="온도 보호(guard) 온도를 직접 정한다(℃). 주면 shutdown-5 계산을 건너뛰고 장치 값보다 우선한다 (13 §2.3). "
        "장치가 shutdown 을 보고했는데 이 값이 그 이상이면 실행을 거부한다. 기본값 None = 지금과 같음",
    )
    p.add_argument("--strict-env", action="store_true", help="env_pin.json 과 환경이 다르면 측정 전에 종료한다 (11 §5.2)")
    p.add_argument("--out", required=True, help="jsonl 경로. append 모드")
    p.add_argument("--dry-run", action="store_true", help="GPU 없이 §4 까지만")
    p.add_argument("--instance-type", default=None, help="프로브 실패 시 수동 지정")
    args = p.parse_args(argv)
    if args.repeats < 1:
        p.error("--repeats 는 1 이상이어야 합니다")
    if args.thermal_guard_c is not None and args.thermal_guard_c <= 0:
        p.error("--thermal-guard-c 는 0보다 커야 합니다")
    if args.sustained_duration is None:  # 기본값은 모드별로 정한다 — forward 는 1라운드와 같은 60초
        args.sustained_duration = 120.0 if args.mode == "generate" else 60.0
    if args.mode == "generate" and args.thermal_mode == "cold":
        p.error("--mode generate 는 --thermal-mode warm 만 지원합니다 (14-A: 예열 후 연달아 측정)")
    return args


def resolve_thermal_guard(
    env: dict[str, Any], cli_guard_c: float | None
) -> tuple[float | None, str | None, list[str], str | None]:
    """13 §2 — 이번 실행의 guard 온도와 그 출처. (guard_c, source, run_level_warnings, 거부 사유).

    - 주지 않으면(None): shutdown − 5. source = {device,override_table,fallback_table}_shutdown_minus_margin
    - CLI 값: guard 온도 자체. 장치가 shutdown 을 보고했는데(origin=device) 그 이상이면 거부 사유를 돌려준다.
      장치가 보고하지 않았으면 검증할 수 없으므로 경고만 남기고 진행한다 (트랩 G: 보호 장치를 끄는 옵션이 아니다).
    """
    shutdown_c = env.get("gpu_shutdown_temp_c")
    origin = (env.get("temp_thresholds_origin") or {}).get("gpu_shutdown_temp_c")
    if origin is None and shutdown_c is not None:
        # 프로브가 origin 을 못 남긴 경우(이전 캐시 등): 전체 출처가 device 일 때만 장치 값으로 인정한다.
        origin = "device" if env.get("temp_thresholds_source") == "device" else "fallback_table"
    warnings_out: list[str] = []
    if cli_guard_c is None:
        if shutdown_c is None:
            return None, None, warnings_out, None
        return (
            float(shutdown_c - _THERMAL_GUARD_MARGIN_C),
            f"{origin}_shutdown_minus_margin",
            warnings_out,
            None,
        )
    if shutdown_c is not None and cli_guard_c >= shutdown_c:
        if origin == "device":
            return (
                None,
                None,
                warnings_out,
                f"--thermal-guard-c {cli_guard_c:g} 는 장치가 보고한 shutdown 임계값 {shutdown_c}℃ 이상입니다 — "
                "장비 보호를 위해 거부합니다 (13 §2.3, 트랩 G)",
            )
    if origin != "device":
        warnings_out.append(
            f"thermal_guard_cli_unverified: 장치가 shutdown 임계값을 보고하지 않아 --thermal-guard-c {cli_guard_c:g} 를 "
            f"검증하지 못했다(참고: {origin} 값 {shutdown_c}℃). GPU 자체의 하드웨어 보호는 별개로 동작한다"
        )
    return float(cli_guard_c), "cli", warnings_out, None


def _new_run_id() -> str:
    """run_measure 1회 실행마다 하나 — 같은 실행의 반복을 묶는 키 (10 §5.1)."""
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return f"{stamp}-{secrets.token_hex(3)}"


def _fatal(message: str) -> None:
    print(f"run_measure.py: {message}", file=sys.stderr)
    sys.exit(1)


def _warmup_estimate_text(args: argparse.Namespace) -> str:
    """15 — 예상 소요 문구의 워밍업 부분. --warmup-rest 가 있으면 첫 조건과 나머지를 나눠 적는다."""
    if args.warmup_rest is None:
        return f"(워밍업 {args.warmup}"
    return f"(워밍업 첫 조건 {args.warmup}·이후 조건 {args.warmup_rest}"


def _print_time_estimate(
    n_batches: int,
    repeats: int,
    sustained_duration: float,
    sustained_warmup: float,
    skip_sustained: bool,
    *,
    thermal_mode: str,
    cold_window_s: float,
    single_warmup_s: float,
    sustained_max_s: float,
    steady_check: bool,
) -> None:
    n_conditions = n_batches * repeats
    if skip_sustained:
        print(
            f"예상 소요: 약 {n_conditions}개 조건 × A만 (--skip-sustained, 디버깅 경로 — "
            "기본 경로에서는 쓰지 마세요)"
        )
        return
    if thermal_mode == "warm":
        # 11 §9 — 예열(60~240초) + 조건당(빌드 15 + 예열 3 + A 약 8 + 웜업 5 + 지속 웜업+측정, 연장 가능)
        fixed = 15.0 + 3.0 + 8.0 + single_warmup_s + sustained_warmup
        lo = 60.0 + n_conditions * (fixed + sustained_duration)
        hi = 240.0 + n_conditions * (fixed + (max(sustained_duration, sustained_max_s) if steady_check else sustained_duration))
        print(
            f"예상 소요: 약 {lo / 60:.0f}~{hi / 60:.0f}분 (warm 모드, 조건 {n_conditions}개 = 배치 {n_batches} × 반복 {repeats}; "
            "예열 60~240초 + 조건당 빌드·A·웜업 + 지속 측정, 평형 판정 연장 범위)"
        )
        return
    # 10 §11 — 쿨다운 평균 60초는 가정이다. 실제는 Colab 실측으로 다시 추정한다.
    per_condition_s = 60.0 + 3.0 + cold_window_s + single_warmup_s + 3.0 + sustained_duration + sustained_warmup
    total_min = n_conditions * per_condition_s / 60.0
    print(
        f"예상 소요: 약 {total_min:.0f}분 (cold 모드, 조건 {n_conditions}개 = 배치 {n_batches} × 반복 {repeats}, "
        f"조건당 약 {per_condition_s:.0f}초, 쿨다운 평균 60초 가정)"
    )


def _parse_param_args(param_args: list[str]) -> dict[str, int]:
    """`--param KEY=VALUE` 를 정수 dict로 파싱한다. 형식이 틀리면 즉시 종료한다."""
    parsed: dict[str, int] = {}
    for item in param_args:
        if "=" not in item:
            _fatal(f"--param 은 KEY=VALUE 형식이어야 합니다: {item!r}")
            return {}
        key, _, value = item.partition("=")
        try:
            parsed[key] = int(value)
        except ValueError:
            _fatal(f"--param {key}={value!r} 의 값은 정수여야 합니다")
            return {}
    return parsed


def _validate_params(workload_type: str, param_keys: tuple[str, ...], raw_params: dict[str, int]) -> None:
    """받은 키가 spec.param_keys에 없으면 조용히 버리지 않고 즉시 종료한다 (08 §4.2) —
    오타가 측정 조건을 바꾸는 걸 막는다."""
    unknown = [k for k in raw_params if k not in param_keys]
    if unknown:
        _fatal(
            f"workload_type={workload_type!r} 은 --param 키 {unknown} 를 받지 않습니다 "
            f"(받는 키: {list(param_keys)})"
        )


@contextlib.contextmanager
def _meta_safe_autocast():
    """--dry-run(meta) 전용. Qwen2 등 rotary embedding 안의 `torch.autocast(device_type="meta", enabled=False)` 는
    torch 가 meta 의 autocast dtype 을 몰라 `RuntimeError: unsupported scalarType` 로 실패한다 (2026-11-01 확인).
    meta 일 때만 no-op 컨텍스트로 바꾼다 — enabled=False 라 의미가 같고, GPU 측정 경로에는 적용되지 않는다 (D1 무관).
    예측기 generate/export_graph.py 의 meta_safe_autocast 와 같은 처리다.
    """
    original = torch.autocast

    def factory(device_type, *args, **kwargs):
        if device_type == "meta":
            return contextlib.nullcontext()
        return original(device_type, *args, **kwargs)

    torch.autocast = factory
    try:
        yield
    finally:
        torch.autocast = original


@contextlib.contextmanager
def _meta_safe_data_dependent_checks():
    """--dry-run(meta) 전용. BERT 등 `input_ids` 만 받는 인코더의 forward 안에는 값을 CPU로 꺼내는
    검사가 두 곳 있어 meta 에서 `Tensor.item() cannot be called on meta tensors` 로 실패한다 (2026-11-09 확인,
    transformers 4.45.1):

    1. `PreTrainedModel.warn_if_padding_and_no_attention_mask` — attention_mask 가 없고 입력에 pad 토큰이
       있으면 경고만 한다. 출력과 무관.
    2. `modeling_attn_mask_utils._prepare_4d_attention_mask_for_sdpa` — 마스크가 전부 1이면 None 을 돌려
       SDPA 가 마스크 없이 돈다. 아니면 4D 마스크로 펼친다. 둘 다 출력 shape 은 같다.

    meta 텐서일 때만 1은 건너뛰고, 2는 값 검사 없이 4D 마스크로 펼친다(출력 shape 만 필요하다). meta 가 아니면
    원래 함수를 그대로 부른다 — GPU 측정 경로에는 영향이 없다 (D1 무관). GPU 에서는 이 두 검사가 forward 마다
    호스트 동기화를 한 번씩 일으키며, 이는 실측에 그대로 포함된다 (예측기 입력도 input_ids 만이다, M1).
    """
    import sys as _sys  # noqa: PLC0415

    from transformers import modeling_attn_mask_utils as _mask_utils  # noqa: PLC0415
    from transformers import modeling_utils as _modeling_utils  # noqa: PLC0415

    original_warn = _modeling_utils.PreTrainedModel.warn_if_padding_and_no_attention_mask
    original_sdpa_mask = _mask_utils._prepare_4d_attention_mask_for_sdpa

    def warn_wrapper(self, input_ids, attention_mask):
        if input_ids is not None and getattr(input_ids, "device", None) is not None and input_ids.device.type == "meta":
            return None
        return original_warn(self, input_ids, attention_mask)

    def sdpa_mask_wrapper(mask, dtype, tgt_len=None):
        if mask is not None and mask.device.type == "meta":
            return _mask_utils._prepare_4d_attention_mask(mask, dtype, tgt_len)
        return original_sdpa_mask(mask, dtype, tgt_len)

    # 모델 파일은 `from ...modeling_attn_mask_utils import _prepare_4d_attention_mask_for_sdpa` 로 이름을 복사해
    # 가므로, 원래 함수를 가리키는 모든 모듈 속성을 바꾸고 끝나면 되돌린다.
    patched: list[tuple[Any, str]] = []
    for module in list(_sys.modules.values()):
        if module is None:
            continue
        try:
            if getattr(module, "_prepare_4d_attention_mask_for_sdpa", None) is original_sdpa_mask:
                setattr(module, "_prepare_4d_attention_mask_for_sdpa", sdpa_mask_wrapper)
                patched.append((module, "_prepare_4d_attention_mask_for_sdpa"))
        except Exception:  # noqa: BLE001 — 이상한 모듈 객체는 건너뛴다
            continue
    _modeling_utils.PreTrainedModel.warn_if_padding_and_no_attention_mask = warn_wrapper
    try:
        yield
    finally:
        _modeling_utils.PreTrainedModel.warn_if_padding_and_no_attention_mask = original_warn
        for module, name in patched:
            setattr(module, name, original_sdpa_mask)


@contextlib.contextmanager
def _meta_safe_forward():
    """--dry-run(meta) 에서 forward 한 번을 돌리기 위한 우회 묶음. GPU 경로에서는 쓰지 않는다."""
    with _meta_safe_autocast(), _meta_safe_data_dependent_checks():
        yield


def _measured_bytes(built: base.BuiltWorkload, device: str) -> tuple[int, int]:
    """실제로 전송되는 텐서에서 바이트를 잰다 (W1) — 예측기 공식(expected_*)과는 별개다.

    출력 바이트를 알려면 forward를 한 번 돌려야 한다. meta에서는 shape 전파만 일어나
    실 연산이 없으므로 --dry-run에서도 CUDA를 건드리지 않는다 (§4).

    10 §6 — 장치는 run_measure가 정한 `device` 로 판단한다. 첫 파라미터의 device로 판단하면 안 된다:
    Wav2Vec2의 `masked_spec_embed` 는 meta 컨텍스트를 무시하고 CPU에 남아 있어 meta 입력을 cpu로 옮기려다
    실패한다 (05 트랩 W). 입력 텐서의 device로 판단해도 안 된다 — GPU 경로에선 입력이 CPU에 있다.
    """
    measured_input_bytes = sum(t.numel() * t.element_size() for t in built.inputs.values())
    model_device = torch.device(device)
    probe_inputs = {k: v.to(model_device) for k, v in built.inputs.items()}
    with torch.no_grad(), (_meta_safe_forward() if model_device.type == "meta" else contextlib.nullcontext()):
        probe_out = built.model(**probe_inputs)
    output_tensor = built.output_fn(probe_out)
    measured_output_bytes = output_tensor.numel() * output_tensor.element_size()
    del probe_out, output_tensor, probe_inputs
    return measured_input_bytes, measured_output_bytes


def _row_defaults() -> dict[str, Any]:
    row = {key: None for key in _ROW_KEYS}
    row["schema_version"] = _SCHEMA_VERSION
    row["dtype"] = "fp16"
    row["engine_mode"] = "eager"
    row["warnings"] = []
    return row


def _append_row(out_path: Path, row: dict[str, Any]) -> None:
    with open(out_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(row, default=str) + "\n")
        f.flush()
        os.fsync(f.fileno())


class _WarningCapture:
    """11 §8 — `warnings.warn` 으로 낸 경고(09 트랩 D/F/H 등)를 행의 warnings 로 옮긴다.

    트랩 H(11): 파이썬 기본 필터는 같은 위치의 경고를 한 번만 내므로 `simplefilter("always")` 를 건다.
    stderr 출력은 유지한다 — 잡은 경고를 컨텍스트가 끝난 뒤 `warnings.showwarning` 으로 다시 출력한다.
    """

    def __init__(self, sink: list[str]) -> None:
        self._sink = sink
        self._cm: Any = None
        self._caught: list[Any] = []

    def __enter__(self) -> "_WarningCapture":
        self._cm = warnings.catch_warnings(record=True)
        self._caught = self._cm.__enter__()
        warnings.simplefilter("always")
        return self

    def __exit__(self, *exc_info: Any) -> bool:
        self._cm.__exit__(*exc_info)
        for w in self._caught:
            warnings.showwarning(w.message, w.category, w.filename, w.lineno)
            text = str(w.message)
            _merge_warnings(self._sink, [text], category=w.category.__name__)
        return False


def _merge_warnings(sink: list[str], new: list[str], *, category: str | None = None) -> None:
    """같은 내용이 이미 있으면(원문이든 `py_warning:<Category>:<원문>` 이든) 한 번만 남긴다 (11 §8)."""
    for text in new:
        if any(e == text or e.endswith(":" + text) for e in sink):
            continue
        sink.append(f"py_warning:{category}:{text}" if category else text)


def _make_row(
    args: argparse.Namespace,
    workload_type: str,
    run_id: str,
    batch_size: int,
    repeat_index: int,
    condition_index: int,
    params: dict[str, int],
    cooldown_target_c: float | None,
    cooldown_source: str | None,
    idle_c: float | None,
    workload_definition: str,
    thermal_guard: tuple[float | None, str | None] = (None, None),
) -> dict[str, Any]:
    warm = args.thermal_mode == "warm"
    row = _row_defaults()
    row["thermal_guard_c"], row["thermal_guard_source"] = thermal_guard  # 13 §2.4
    # 12 §5 — 예측기 정의 표시. 타입별 현재 정의와 다르면 results_io.definition_is_current() 가 구정의로 본다.
    row["workload_definition"] = workload_definition
    row["mode"] = args.mode
    row["row_kind"] = "condition"
    row["model"] = args.model
    row["workload_type"] = workload_type
    row["batch_size"] = batch_size
    row["iters"] = args.iters
    row["warmup"] = args.warmup
    row["sustained_window_s"] = args.sustained_window
    row["sustained_warmup_s"] = args.sustained_warmup
    row["single_warmup_s"] = args.single_warmup_s
    row["cold_window_s"] = None if warm else args.cold_window_s
    row["run_id"] = run_id
    row["repeat_index"] = repeat_index
    row["condition_index"] = condition_index
    row["batch_order"] = args.batch_order
    row["thermal_mode"] = args.thermal_mode
    row["params"] = params
    # warm 모드엔 쿨다운이 없다 (None). cold 모드의 dry-run 은 10과 같은 자리 dict (값은 None).
    row["cooldown"] = (
        None
        if warm
        else {
            "target_c": cooldown_target_c,
            "target_source": cooldown_source,
            "idle_c": idle_c,
            "start_c": None,
            "end_c": None,
            "waited_s": None,
            "timed_out": None,
        }
    )
    return row


def _run_burn_in(
    spec: Any,
    config: Any,
    model_id: str,
    params: dict[str, int],
    batch_sizes: list[int],
    args: argparse.Namespace,
    slowdown_c: float | None,
    guard_c: float | None,
    run_level_warnings: list[str],
) -> dict[str, Any]:
    """11 §3.2 — 이 실행의 가장 큰 배치로 예열한다. 그 배치가 OOM 이면 다음으로 큰 배치로 내려간다."""
    last_oom: Exception | None = None
    for batch_size in sorted(batch_sizes, reverse=True):
        built = None
        try:
            built = spec.build(config, model_id, batch_size, params, device="cuda")
            harness.set_deterministic_measurement_env()
            captured: list[str] = []
            try:
                with _WarningCapture(captured):
                    result = harness.burn_in(
                        built.model,
                        built.inputs,
                        built.output_fn,
                        min_s=args.burn_in_min_s,
                        max_s=args.burn_in_max_s,
                        temp_slowdown_c=slowdown_c,
                        thermal_guard_c=guard_c,
                    )
            finally:
                _merge_warnings(run_level_warnings, captured)
            _merge_warnings(run_level_warnings, result.warnings)
            if batch_size != max(batch_sizes):
                run_level_warnings.append(f"burn_in_batch_reduced:{max(batch_sizes)}->{batch_size}(OOM)")
            print(
                f"burn-in: batch={result.load_batch_size} {result.duration_s:.0f}s "
                f"temp {result.temp_start_c}->{result.temp_end_c}C passed={result.passed} timed_out={result.timed_out}"
            )
            return {
                "load_batch_size": result.load_batch_size,
                "duration_s": result.duration_s,
                "windows": [list(w) for w in result.windows],
                "temp_start_c": result.temp_start_c,
                "temp_end_c": result.temp_end_c,
                "passed": result.passed,
                "timed_out": result.timed_out,
                "slope_pct_per_min": result.slope_pct_per_min,
                "temp_range_c": result.temp_range_c,
            }
        except torch.cuda.OutOfMemoryError as exc:
            last_oom = exc
        finally:
            del built
            torch.cuda.empty_cache()
    raise RuntimeError(f"burn-in OOM at every batch size: {last_oom}")


def _serialize_windows(windows: list[harness.Window]) -> list[dict[str, Any]]:
    return [
        {
            "index": w.index,
            "elapsed_s": w.elapsed_s,
            "iters": w.iters,
            "throughput_rps": w.throughput_rps,
            "sm_clock_mhz": w.sm_clock_mhz,
            "gpu_temp_c": w.gpu_temp_c,
            "power_draw_w": w.power_draw_w,
            "throttle_reasons": w.throttle_reasons,
        }
        for w in windows
    ]


def _parse_sustained_at(text: str | None, params: dict[str, int]) -> int | None:
    """`--sustained-at batch=32[,KEY=V...]` → 대표 배치. batch 외 키는 이 실행의 --param 과 같아야 한다 (14-A §4.4).
    run_plan 은 대표 params 조합 실행에만 이 인자를 넘기므로, 다르면 호출이 잘못된 것이다 — 조용히 무시하지 않는다."""
    if text is None:
        return None
    batch: int | None = None
    for item in text.split(","):
        key, sep, value = item.strip().partition("=")
        if not sep:
            _fatal(f"--sustained-at 은 KEY=VALUE[,...] 형식이어야 합니다: {text!r}")
            return None
        try:
            number = int(value)
        except ValueError:
            _fatal(f"--sustained-at {key}={value!r} 의 값은 정수여야 합니다")
            return None
        if key in ("batch", "batch_size"):
            batch = number
        elif params.get(key) != number:
            _fatal(f"--sustained-at {key}={number} 가 이 실행의 --param ({key}={params.get(key)}) 과 다릅니다")
            return None
    if batch is None:
        _fatal(f"--sustained-at 에 batch=N 이 없습니다: {text!r}")
    return batch


def _fill_static_error_row(
    row: dict[str, Any],
    env_before: dict[str, Any],
    args: argparse.Namespace,
    warnings_list: list[str],
    status: str,
    error_type: str | None,
    error_message: str | None,
) -> None:
    """측정 없이 남기는 행(예열 thermal_guard error, skipped_oom)의 공통 칸. 13 후속 — 다른 행과 같은 방식
    (env.instance_type, 없으면 --instance-type)으로 target_instance 를 채운다."""
    row["status"] = status
    row["error_type"] = error_type
    row["error_message"] = error_message
    row["warnings"] = list(warnings_list)
    env = dict(env_before)
    if args.instance_type and not env.get("instance_type"):
        env["instance_type"] = args.instance_type
    row["env"] = env
    row["target_instance"] = env.get("instance_type")
    row["gpu_name"] = env.get("gpu_name")
    row["measured_at"] = env_before.get("measured_at")


def _fill_static_fields(row: dict[str, Any], built: Any, mode: str, forward_config_dict: dict[str, Any]) -> None:
    """build 직후 정해지는 칸 (예상 바이트·정규화 파라미터·model_config 등). dry-run 행에도 들어간다."""
    row["normalized_params"] = built.normalized_params
    row["expected_input_bytes"] = built.expected_input_bytes
    row["expected_output_bytes"] = built.expected_output_bytes
    if mode == "generate":
        row["max_new_tokens"] = built.max_new_tokens
        row["input_token_id"] = built.input_token_id
        row["pad_token_id_used"] = built.pad_token_id_used
        row["model_build"] = built.model_build
        row["model_config"] = built.model_config
    else:
        row["model_build"] = "cpu_fp32_then_half"
        row["model_config"] = forward_config_dict


def _fill_generate_single(
    row: dict[str, Any], g: harness.GenerateSingleResult, batch_size: int, built: Any, row_warnings: list[str]
) -> float:
    """generate A 결과를 행에 쓴다. 처리량 = 배치 ÷ 요청 지연(벽시계 중앙값). 반환값: throughput_rps_single."""
    median_s = g.median_ms / 1000.0
    rps = batch_size / median_s
    wall = np.array([x.wall_ms for x in g.samples], dtype=np.float64)
    span = np.array([x.gpu_span_ms for x in g.samples], dtype=np.float64)
    residual = [x.wall_ms - (x.h2d_ms + x.generate_ms + x.d2h_ms) for x in g.samples]
    row["status"] = "ok"
    row["throughput_rps_single"] = rps
    row["throughput_tokens_per_s"] = batch_size * built.max_new_tokens / median_s
    row["latency_median_ms"] = g.median_ms
    row["latency_p90_ms"] = g.p90_ms
    row["latency_min_ms"] = g.min_ms
    row["latency_max_ms"] = g.max_ms
    row["latency_std_ms"] = g.std_ms
    row["latency_cv"] = g.cv
    row["gpu_span_median_ms"] = g.gpu_span_median_ms
    row["gpu_span_p90_ms"] = float(np.percentile(span, 90))
    row["host_gap_median_ms"] = g.host_gap_median_ms
    row["h2d_median_ms"] = g.h2d_median_ms
    row["compute_median_ms"] = g.generate_median_ms  # forward 의 compute(모델 호출 GPU 시간)에 해당 = generate() 호출 전체
    row["d2h_median_ms"] = g.d2h_median_ms
    row["residual_median_ms"] = float(np.percentile(residual, 50))
    row["ttft_median_ms"] = g.ttft_median_ms
    row["decode_median_ms"] = g.decode_median_ms
    row["tpot_median_ms"] = g.tpot_median_ms
    row["generated_tokens"] = g.generated_tokens
    row["measured_output_bytes"] = g.measured_output_bytes
    row["latency_samples_ms"] = [float(x) for x in wall]
    row["gpu_span_samples_ms"] = [float(x) for x in span]
    row["call_gpu_metrics"] = [
        {
            "wall_ms": x.wall_ms,
            "ttft_ms": x.ttft_ms,
            "decode_ms": x.decode_ms,
            "sm_clock_mhz": x.gpu_metrics["sm_clock_mhz"],
            "gpu_temp_c": x.gpu_metrics["gpu_temperature_c"],
            "power_draw_w": x.gpu_metrics["power_draw_w"],
            "throttle_reasons": x.gpu_metrics["throttle_reasons"],
        }
        for x in g.samples
    ]
    _merge_warnings(row_warnings, g.warnings)
    # M3 — expected 와 measured 가 어긋나면 고치지 않고 기록만 한다 (예측기 바이트 공식: 입력 B×2×S×8, 출력 B×N×8)
    if row.get("measured_input_bytes") != built.expected_input_bytes:
        row_warnings.append(
            f"input_bytes mismatch: expected {built.expected_input_bytes} (predictor formula), "
            f"measured {row.get('measured_input_bytes')} (actual tensors)"
        )
    if g.measured_output_bytes != built.expected_output_bytes:
        row_warnings.append(
            f"output_bytes mismatch: expected {built.expected_output_bytes} (predictor formula), "
            f"measured {g.measured_output_bytes} (actual tensor)"
        )
    return rps


def _run_sustained(built: Any, mode: str, args: argparse.Namespace, slowdown_c: float | None, guard_c: float | None, warm: bool):
    """대표 조건의 지속 측정 C. forward 는 기존 measure_sustained 그대로, generate 는 호출 단위 (14-A §4.3)."""
    if mode == "generate":
        return harness.measure_generate_sustained(
            built.run,
            built.inputs,
            batch_size=built.batch_size,
            duration_s=args.sustained_duration,
            warmup_s=args.sustained_warmup,
            temp_slowdown_c=slowdown_c,
            thermal_guard_c=guard_c,
            steady_check=warm and not args.no_steady_check,
            max_s=args.sustained_max_s,
        )
    return harness.measure_sustained(
        built.model,
        built.inputs,
        built.output_fn,
        duration_s=args.sustained_duration,
        window_s=args.sustained_window,
        warmup_s=args.sustained_warmup,
        temp_slowdown_c=slowdown_c,
        thermal_guard_c=guard_c,
        steady_check=warm and not args.no_steady_check,
        max_s=args.sustained_max_s,
    )


def _fill_sustained_fields(
    row: dict[str, Any], sustained: Any, mode: str, cold: Any, throughput_rps_single: float | None
) -> None:
    row["sustained_measured"] = True
    row["throughput_rps_burst"] = sustained.burst_throughput_rps
    row["throughput_rps_steady"] = sustained.steady_throughput_rps
    row["throttle_ratio"] = sustained.throttle_ratio
    if mode == "generate":
        # 호출 하나가 윈도우 하나다. sustained_windows 는 forward 의 5초 윈도우 형식이라 비워 두고 호출별 기록을 따로 둔다.
        row["throttle_ratio_cold"] = None
        row["sustained_windows"] = []
        row["sustained_calls"] = [
            {
                "index": c.index,
                "end_s": c.end_s,
                "duration_ms": c.duration_ms,
                "throughput_rps": c.throughput_rps,
                "sm_clock_mhz": c.sm_clock_mhz,
                "gpu_temp_c": c.gpu_temp_c,
                "power_draw_w": c.power_draw_w,
                "throttle_reasons": c.throttle_reasons,
            }
            for c in sustained.calls
        ]
        row["sustained_total_iters"] = sustained.total_calls
    else:
        # 10 §4.2 — 기존 throttle_ratio(C/B)는 그대로, 식은 버스트 기준은 새 필드 (warm 모드엔 B_cold 가 없다)
        row["throttle_ratio_cold"] = (
            sustained.steady_throughput_rps / cold.throughput_rps
            if cold is not None and cold.throughput_rps > 0
            else None
        )
        row["sustained_windows"] = _serialize_windows(sustained.windows)
        row["sustained_total_iters"] = sustained.total_iters
    row["pipelining_gain"] = (  # 09 W2 — 분자(burst)·분모(single) 모두 벽시계
        sustained.burst_throughput_rps / throughput_rps_single
        if throughput_rps_single
        else None
    )
    row["sustained_duration_s"] = sustained.total_duration_s  # 연장 포함 실제 측정 길이
    row["sustained_tail_cv"] = sustained.tail_cv
    row["sustained_tail_min_rps"] = sustained.tail_min_rps
    row["sustained_tail_max_rps"] = sustained.tail_max_rps
    row["sustained_clock_min_mhz"] = sustained.clock_range_mhz[0]
    row["sustained_clock_max_mhz"] = sustained.clock_range_mhz[1]
    row["sustained_power_max_w"] = sustained.power_max_w
    row["sustained_temp_max_c"] = sustained.temp_max_c
    row["sustained_throttle_flags"] = sustained.throttle_flags
    row["steady_check"] = sustained.steady_check


def _run_generate_burn_in(
    spec: Any,
    config: Any,
    model_id: str,
    params: dict[str, int],
    batch_sizes: list[int],
    rep_batch: int | None,
    args: argparse.Namespace,
    slowdown_c: float | None,
    guard_c: float | None,
    run_level_warnings: list[str],
    holder: dict[str, Any],
) -> dict[str, Any]:
    """14-A §4.2 — generate 예열. 대표 배치(없으면 32, 그것도 없으면 가장 큰 배치)로 `generate()` 를 연달아 호출한다.
    그 배치가 OOM 이면 배치 16, 그다음 더 작은 배치로 내려간다. 만든 모델은 holder["model"] 에 남겨 조건 측정이 재사용한다(§6).
    """
    first = rep_batch if rep_batch in batch_sizes else (32 if 32 in batch_sizes else max(batch_sizes))
    candidates = [first] + [b for b in (_FALLBACK_BATCH,) if b in batch_sizes and b < first]
    candidates += sorted((b for b in batch_sizes if b < min(candidates)), reverse=True)
    last_oom: Exception | None = None
    for batch_size in dict.fromkeys(candidates):
        built = None
        try:
            with base.reuse_model(holder["model"]):
                built = spec.build(config, model_id, batch_size, params, device="cuda")
            holder["model"] = built.model
            harness.set_deterministic_measurement_env()
            captured: list[str] = []
            try:
                with _WarningCapture(captured):
                    result = harness.generate_burn_in(
                        built.run,
                        built.inputs,
                        min_s=args.burn_in_min_s,
                        max_s=args.burn_in_max_s,
                        temp_slowdown_c=slowdown_c,
                        thermal_guard_c=guard_c,
                    )
            finally:
                _merge_warnings(run_level_warnings, captured)
            _merge_warnings(run_level_warnings, result.warnings)
            if batch_size != first:
                run_level_warnings.append(f"burn_in_batch_reduced:{first}->{batch_size}(OOM)")
            print(
                f"burn-in(generate): batch={result.load_batch_size} {result.duration_s:.0f}s "
                f"temp {result.temp_start_c}->{result.temp_end_c}C passed={result.passed} timed_out={result.timed_out}"
            )
            return {
                "load_batch_size": result.load_batch_size,
                "duration_s": result.duration_s,
                "windows": [list(w) for w in result.windows],
                "temp_start_c": result.temp_start_c,
                "temp_end_c": result.temp_end_c,
                "passed": result.passed,
                "timed_out": result.timed_out,
                "slope_pct_per_min": result.slope_pct_per_min,
                "temp_range_c": result.temp_range_c,
            }
        except Exception as exc:  # noqa: BLE001
            if not harness.is_oom_error(exc):
                raise
            last_oom = exc
            if holder["model"] is None:
                raise  # 모델 생성 자체가 OOM — 배치를 줄여도 소용없다
        finally:
            built = None
            harness.free_cuda_memory()
    raise RuntimeError(f"burn-in OOM at every batch size: {last_oom}")


def main(argv: list[str] | None = None) -> None:
    args = _parse_args(argv)

    if args.warmup_rest is not None:
        if args.warmup_rest < 0:
            _fatal(f"--warmup-rest 는 0 이상이어야 합니다: {args.warmup_rest}")
            return
        if args.warmup_rest == 0:
            print(
                "경고: --warmup-rest 0 — 실행의 첫 조건 이후 모든 조건이 워밍업 없이 측정된다 "
                "(새 배치 크기의 메모리 확보 비용이 첫 측정 호출에 섞일 수 있다)",
                file=sys.stderr,
            )

    try:
        batch_sizes = sorted(int(x) for x in args.batch_sizes.split(","))
    except ValueError:
        _fatal(f"--batch-sizes를 파싱할 수 없습니다: {args.batch_sizes!r}")
        return
    if not batch_sizes:
        _fatal("--batch-sizes가 비어 있습니다")
        return

    # GPU 없이 측정을 시작하면 전 행이 error 로 쌓이고 정상 종료된다 (Colab v5 스모크에서 확인, 2026-10-29).
    # --dry-run 이 아니면 측정 전에 멈춘다.
    if not args.dry_run and not torch.cuda.is_available():
        _fatal("CUDA GPU가 없습니다 (torch.cuda.is_available()=False) — --dry-run 이 아니면 측정할 수 없습니다")
        return

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if args.mode == "generate":
        print(
            f"예상 소요: generate — 조건 {len(batch_sizes) * args.repeats}개 × {_warmup_estimate_text(args)} + 측정 {args.iters} 호출); "
            f"호출 1회는 모델·배치·출력 길이에 따라 수 초~수 분. 대표 조건에서만 지속 측정 {args.sustained_duration:.0f}초 이상 "
            "(--sustained-at / --no-sustained 로 제한)"
        )
    else:
        _print_time_estimate(
            len(batch_sizes),
            args.repeats,
            args.sustained_duration,
            args.sustained_warmup,
            args.skip_sustained,
            thermal_mode=args.thermal_mode,
            cold_window_s=args.cold_window_s,
            single_warmup_s=args.single_warmup_s,
            sustained_max_s=args.sustained_max_s,
            steady_check=not args.no_steady_check,
        )

    # 1. config 로드 — 트랩 G: 네트워크 실패를 "모델이 없다"로 읽히지 않게 분명히 적는다.
    try:
        config = base.load_backbone_config(args.model)
    except Exception as exc:  # noqa: BLE001 - 설정 단계 실패는 스택트레이스가 아니라 명확한 메시지로
        _fatal(
            f"config 조회 실패(모델 id가 잘못됐거나 네트워크 문제일 수 있음): "
            f"model={args.model!r}: {type(exc).__name__}: {exc}"
        )
        return

    # 2. workload_type 판정 — meta 디바이스에서 AutoModel 백본을 만들어 판정한다 (02 트랩 A).
    try:
        workload_type = base.probe_workload_type(config, requested=args.workload_type)
    except Exception as exc:  # noqa: BLE001
        _fatal(f"workload_type 판별 실패: {type(exc).__name__}: {exc}")
        return

    # 3. spec 조회 — mode 에 따라 forward / generate 스펙 (14-A)
    mode = args.mode
    if mode == "generate" and workload_type not in ("decoder_llm", "text_encdec"):
        _fatal(f"--mode generate 는 decoder_llm·text_encdec 만 가능합니다 (판별된 workload_type={workload_type!r})")
        return
    spec = registry.get(workload_type, mode)
    if spec is None:
        _fatal(
            f"workload_type={workload_type!r} mode={mode!r} 에 대한 WorkloadSpec이 아직 없습니다 "
            f"(registry.get()이 None). 구현된 키: {registry.all_keys()}"
        )
        return

    params = _parse_param_args(args.param)
    _validate_params(workload_type, spec.param_keys, params)
    workload_definition = getattr(spec, "definition", "v1")  # 12 §5 — 속성이 없는 타입(vision·audio·encoder)은 v1
    rep_batch = _parse_sustained_at(args.sustained_at, params)

    print(f"model={args.model} workload_type={workload_type} mode={mode} batch_sizes={batch_sizes}")

    # 4. 환경 프로브 (실행 전 baseline — 완료 보고의 배치별 온도 추이 판단 근거)
    env_before = harness.probe_environment()
    print("env_before:", {k: v for k, v in env_before.items() if k not in ("measured_at",)})

    device = "meta" if args.dry_run else "cuda"
    warm = args.thermal_mode == "warm"
    run_level_warnings: list[str] = []
    if rep_batch is not None and rep_batch not in batch_sizes:
        run_level_warnings.append(f"sustained_at_batch_not_in_batch_sizes:{rep_batch}")

    # 11 §5.2 — 환경 고정 검사. 불일치마다 모든 행에 warning. --strict-env 면 측정 전에 종료한다
    # (dry-run은 노트북의 CUDA 빌드가 다르므로 검사만 하고 종료하지 않는다 — 11 §11.1-2).
    pin_warnings = harness.check_env_pin(env_before, harness.load_env_pin())
    run_level_warnings.extend(pin_warnings)
    if env_before.get("harness_git_commit") is None:
        run_level_warnings.append("git_info_unavailable")
    if pin_warnings:
        print(f"환경 고정 검사: {pin_warnings}", file=sys.stderr)
        if args.strict_env and not args.dry_run:
            _fatal(f"--strict-env: env_pin 불일치 {pin_warnings} — 측정 전에 종료합니다")
            return
        if args.strict_env and args.dry_run:
            print("--strict-env 이지만 --dry-run 이라 종료하지 않습니다 (경고만)", file=sys.stderr)

    # 10 §2.2 — 쿨다운 목표 (cold 모드 전용). warm 모드에서는 쿨다운 자체를 하지 않는다 (11 §3.1, F9).
    idle_c = args.idle_temp_c
    cooldown_target_c: float | None = None
    cooldown_source: str | None = None
    if not warm:
        if args.cooldown_target_c is not None:
            cooldown_target_c = args.cooldown_target_c
            cooldown_source = args.cooldown_source
        elif not args.dry_run:
            idle_c = harness.measure_idle_temp()
            cooldown_target_c = (idle_c + harness.COOLDOWN_DELTA_C) if idle_c is not None else None
            cooldown_source = "run_measure"
            run_level_warnings.append("idle_temp_measured_by_run_measure")
        if cooldown_target_c is not None:
            print(f"cooldown target={cooldown_target_c}C (source={cooldown_source}, idle={idle_c}C)")

    slowdown_c = env_before.get("gpu_slowdown_temp_c")
    guard_c, guard_source, guard_warnings, guard_refusal = resolve_thermal_guard(env_before, args.thermal_guard_c)
    if guard_refusal:
        _fatal(guard_refusal)
        return
    run_level_warnings.extend(guard_warnings)
    for w in guard_warnings:
        print(f"경고: {w}", file=sys.stderr)
    thermal_guard = (guard_c, guard_source)
    print(f"thermal guard={guard_c}C (source={guard_source})")

    # 10 §5.1 — 반복이 바깥, 배치가 안쪽. 같은 배치를 연달아 재지 않는다.
    ordered_batches = list(reversed(batch_sizes)) if args.batch_order == "desc" else list(batch_sizes)
    run_id = _new_run_id()
    total_conditions = args.repeats * len(ordered_batches)
    condition_index = -1
    aborted = False
    burn_in_record: dict[str, Any] | None = None

    # 14-A §6 — 모델은 한 실행 안에서 한 번만 만들고 배치마다 입력만 새로 만든다.
    shared_model: torch.nn.Module | None = None
    # 14-A §5 — OOM 상태. oom_floor: 이 배치 이상은 재지 않는다. run_dead: 모델 생성 OOM / 연쇄 OOM 이라 실행 전체를 끝낸다.
    oom_floor: int | None = None
    run_dead = False
    consecutive_oom = 0
    # 14-A §5.3 — 대표 조건 대체. 반복(repeat)마다 따로 추적한다.
    ok_batches: dict[int, set[int]] = {}
    cond_index_of: dict[tuple[int, int], int] = {}
    rep_unavailable: dict[int, bool] = {}
    fallback_done: dict[int, bool] = {}
    model_config_dict = generate_wl.jsonable(config.to_dict())  # forward 행의 model_config (실측에 쓴 config 그대로)

    # 11 §3.2 — 예열(burn-in): warm 모드에서 실행당 1회, 첫 조건 전에. 가장 큰 배치로 전력을 최대한 쓴다.
    if warm and args.dry_run:
        pass  # 자리만 만든다 (burn_in=None)
    elif warm and args.burn_in_shared:
        run_level_warnings.append("burn_in_shared_with_previous_run")
    elif warm and args.no_burn_in:
        run_level_warnings.append("burn_in_skipped")
    elif warm and mode == "generate":
        holder: dict[str, Any] = {"model": None}
        try:
            burn_in_record = _run_generate_burn_in(
                spec, config, args.model, params, batch_sizes, rep_batch, args, slowdown_c, guard_c, run_level_warnings, holder
            )
        except harness.ThermalGuardError as exc:
            row = _make_row(
                args, workload_type, run_id, ordered_batches[0], 0, 0, params, None, None, None, workload_definition,
                thermal_guard,
            )
            _fill_static_error_row(row, env_before, args, run_level_warnings, "error", "thermal_guard", str(exc))
            _append_row(out_path, row)
            print(f"burn-in thermal_guard: {exc}", file=sys.stderr)
            aborted = True
        except Exception as exc:  # noqa: BLE001
            if harness.is_oom_error(exc) and holder["model"] is None:
                run_dead = True  # 모델 생성 자체가 OOM — 이 실행의 모든 배치를 skipped_oom 으로 (§5.2)
                run_level_warnings.append(f"burn_in_model_build_oom:{exc}")
            else:
                run_level_warnings.append(f"burn_in_failed:{type(exc).__name__}:{exc}")
            print(f"burn-in 실패: {type(exc).__name__}: {exc}", file=sys.stderr)
        shared_model = holder["model"]
    elif warm:
        try:
            burn_in_record = _run_burn_in(
                spec, config, args.model, params, batch_sizes, args, slowdown_c, guard_c, run_level_warnings
            )
        except harness.ThermalGuardError as exc:
            # 10 §2.4 — 예열 중 guard. 첫 조건 자리에 error 행을 남기고 run 을 멈춘다.
            row = _make_row(
                args, workload_type, run_id, ordered_batches[0], 0, 0, params, None, None, None, workload_definition,
                thermal_guard,
            )
            _fill_static_error_row(row, env_before, args, run_level_warnings, "error", "thermal_guard", str(exc))
            _append_row(out_path, row)
            print(f"burn-in thermal_guard: {exc}", file=sys.stderr)
            aborted = True
        except Exception as exc:  # noqa: BLE001 - 예열 실패가 격자 전체를 죽이지 않는다 (M3)
            run_level_warnings.append(f"burn_in_failed:{type(exc).__name__}:{exc}")
            print(f"burn-in 실패: {type(exc).__name__}: {exc}", file=sys.stderr)

    def _sustained_wanted(batch: int) -> bool:
        """이 배치에서 C 를 재는가 (14-A §4.3~4.4). --skip-sustained(디버그용)는 별개다."""
        if args.skip_sustained or args.no_sustained:
            return False
        return rep_batch is None or batch == rep_batch

    def _fallback_if_ready(repeat_index: int) -> None:
        """§5.3 — 대표 배치가 OOM/skipped 이고 배치 16 의 A 가 성공했으면 배치 16 으로 지속 측정을 한다 (새 행)."""
        nonlocal aborted
        if (
            rep_batch is None
            or rep_batch == _FALLBACK_BATCH
            or not rep_unavailable.get(repeat_index)
            or fallback_done.get(repeat_index)
            or _FALLBACK_BATCH not in ok_batches.get(repeat_index, set())
            or args.skip_sustained
            or args.no_sustained
            or args.dry_run
            or shared_model is None
        ):
            return
        fallback_done[repeat_index] = True
        idx = cond_index_of.get((repeat_index, _FALLBACK_BATCH), condition_index)
        fb_row = _make_row(
            args, workload_type, run_id, _FALLBACK_BATCH, repeat_index, idx, params,
            cooldown_target_c, cooldown_source, idle_c, workload_definition, thermal_guard,
        )
        fb_row["row_kind"] = "sustained_fallback"
        fb_row["sustained_fallback_from_batch"] = rep_batch
        fb_row["burn_in"] = burn_in_record
        fb_warnings = list(run_level_warnings)
        fb_warnings.append(f"sustained_fallback: batch {rep_batch} OOM -> sustained measured at batch {_FALLBACK_BATCH}")
        fb_built = None
        try:
            with base.reuse_model(shared_model):
                fb_built = spec.build(config, args.model, _FALLBACK_BATCH, params, device=device)
            _fill_static_fields(fb_row, fb_built, mode, model_config_dict)
            harness.set_deterministic_measurement_env()
            harness.reset_peak_memory()
            with _WarningCapture(fb_warnings):
                fb_sustained = _run_sustained(fb_built, mode, args, slowdown_c, guard_c, warm)
            _merge_warnings(fb_warnings, fb_sustained.warnings or [])
            env_fb = harness.probe_environment()
            if args.instance_type and not env_fb.get("instance_type"):
                env_fb["instance_type"] = args.instance_type
            fb_row["env"] = env_fb
            fb_row["target_instance"] = env_fb.get("instance_type")
            fb_row["gpu_name"] = env_fb.get("gpu_name")
            fb_row["measured_at"] = env_fb.get("measured_at")
            fb_row["status"] = "ok"
            _fill_sustained_fields(fb_row, fb_sustained, mode, None, None)
            fb_row.update({k: v for k, v in harness.read_peak_memory().items()})
            fb_row["warnings"] = fb_warnings
            _append_row(out_path, fb_row)
            print(f"[fallback] repeat={repeat_index} batch_size={_FALLBACK_BATCH} status=ok "
                  f"throughput_rps_steady={fb_row['throughput_rps_steady']} (대표 배치 {rep_batch} OOM 대체)")
        except harness.ThermalGuardError as exc:
            fb_row["status"] = "error"
            fb_row["error_type"] = "thermal_guard"
            fb_row["error_message"] = str(exc)
            fb_row["warnings"] = fb_warnings
            _append_row(out_path, fb_row)
            print("run_measure.py: thermal guard — 남은 조건을 건너뛰고 종료합니다", file=sys.stderr)
            aborted = True
        except Exception as exc:  # noqa: BLE001
            if harness.is_oom_error(exc):
                print(
                    f"경고: 대표 배치 {rep_batch} 와 대체 배치 {_FALLBACK_BATCH} 모두 OOM — 이 params 는 지속 측정(C)이 없다 "
                    f"(repeat={repeat_index})",
                    file=sys.stderr,
                )
            else:
                fb_row["status"] = "error"
                fb_row["error_type"] = type(exc).__name__
                fb_row["error_message"] = str(exc)
                fb_row["warnings"] = fb_warnings
                _append_row(out_path, fb_row)
                print(f"[fallback] status=error ({type(exc).__name__}: {exc})", file=sys.stderr)
        finally:
            del fb_built
            if device == "cuda":
                harness.free_cuda_memory()

    warmup_paid = [False]  # 15 — 이 실행(프로세스)에서 워밍업을 끝까지 마친 조건이 있는가
    for repeat_index in range(args.repeats):
        if aborted:
            break
        ok_batches.setdefault(repeat_index, set())
        for batch_size in ordered_batches:
            condition_index += 1
            cond_index_of[(repeat_index, batch_size)] = condition_index
            row = _make_row(
                args, workload_type, run_id, batch_size, repeat_index, condition_index, params,
                cooldown_target_c, cooldown_source, idle_c, workload_definition, thermal_guard,
            )
            row["burn_in"] = burn_in_record
            tag = f"[{condition_index + 1}/{total_conditions}] repeat={repeat_index} batch_size={batch_size}"

            row_warnings: list[str] = list(run_level_warnings)
            if batch_size not in SUPPORTED_BATCH_SIZES:  # 트랩 A — 막지 않고 warning만.
                row_warnings.append(
                    "batch_size is outside the validated set {1, 8, 16, 32, 64, 128}"
                )

            # 14-A §5.2 — 앞서 OOM 이 났으면 그보다 큰(같은) 배치는 재지 않는다. 모델 생성이 OOM 이었거나 연쇄 OOM 이면 전부.
            if run_dead or (oom_floor is not None and batch_size >= oom_floor):
                _fill_static_error_row(row, env_before, args, row_warnings, "skipped_oom", None, None)
                row["skipped_due_to_batch"] = oom_floor
                _append_row(out_path, row)
                print(f"{tag} status=skipped_oom (batch {oom_floor} 에서 OOM)")
                if rep_batch is not None and batch_size == rep_batch:
                    rep_unavailable[repeat_index] = True
                    _fallback_if_ready(repeat_index)
                if aborted:
                    break
                continue

            built = None
            # OOM 이 어느 단계에서 났는지 (14-A §5.2 oom_stage): model_build → inputs → warmup → measure → sustained
            stage_box: dict[str, str] = {"name": "model_build" if shared_model is None else "inputs"}
            if not args.dry_run:
                row["condition_start_temp_c"] = harness.read_gpu_temp()  # 11 §3.3 — 모델 빌드 중 식은 정도를 본다
                harness.reset_peak_memory()

            try:
                with base.reuse_model(shared_model):
                    built = spec.build(config, args.model, batch_size, params, device=device)
                shared_model = built.model
                stage_box["name"] = "inputs"
                row_warnings.extend(built.warnings)
                _fill_static_fields(row, built, mode, model_config_dict)

                if mode == "forward":
                    measured_input_bytes, measured_output_bytes = _measured_bytes(built, device)
                    row["measured_input_bytes"] = measured_input_bytes
                    row["measured_output_bytes"] = measured_output_bytes

                    # M3 — expected와 measured가 어긋나면 고치지 않고 기록만 한다 (§5.2).
                    if measured_input_bytes != built.expected_input_bytes:
                        row_warnings.append(
                            f"input_bytes mismatch: expected {built.expected_input_bytes} "
                            f"(predictor formula), measured {measured_input_bytes} (actual tensor)"
                        )
                    if measured_output_bytes != built.expected_output_bytes:
                        row_warnings.append(
                            f"output_bytes mismatch: expected {built.expected_output_bytes} "
                            f"(predictor formula), measured {measured_output_bytes} (actual tensor)"
                        )
                else:
                    # generate: 입력 바이트는 실제 텐서에서 바로 잰다. 출력 바이트는 첫 측정 호출 뒤에 채운다(meta 에서는 실행 불가).
                    row["measured_input_bytes"] = sum(t.numel() * t.element_size() for t in built.inputs.values())

                env = harness.probe_environment()
                if args.instance_type and not env.get("instance_type"):
                    env["instance_type"] = args.instance_type
                row["env"] = env
                row["target_instance"] = env.get("instance_type")
                row["gpu_name"] = env.get("gpu_name")
                row["measured_at"] = env.get("measured_at")

                if args.dry_run:
                    row["status"] = "dry_run"
                    row["warnings"] = row_warnings
                    _append_row(out_path, row)
                    print(f"{tag} status=dry_run")
                    continue

                # --dry-run이 아닐 때만 여기부터 CUDA를 건드린다 (§4).
                harness.set_deterministic_measurement_env()

                cold = None
                if mode == "generate":
                    pass  # 예열(모델당 1회)과 조건별 워밍업 3회가 소프트웨어 예열을 대신한다 (14-A §4.1)
                elif warm:
                    # 11 §3.3 — 순서: 소프트웨어 예열 3회 -> A(시간 웜업) -> 지속(웜업 10초 + 평형 판정).
                    with _WarningCapture(row_warnings):
                        harness.software_preheat(built.model, built.inputs, built.output_fn)
                else:
                    # 10 §4.1 — 순서: 쿨다운 -> B_cold(소프트웨어 예열 3회 포함) -> A(시간 웜업) -> 지속(B, C).
                    # A의 시간 웜업이 GPU를 데우므로 B_cold 뒤에 와야 한다 (10 트랩 B).
                    if cooldown_target_c is not None:
                        cool = harness.cooldown(cooldown_target_c, max_wait_s=args.cooldown_max_wait_s)
                        row["cooldown"].update(
                            start_c=cool.start_c,
                            end_c=cool.end_c,
                            waited_s=cool.waited_s,
                            timed_out=cool.timed_out,
                        )
                        _merge_warnings(row_warnings, cool.warnings)
                    else:
                        row_warnings.append(
                            "cooldown_skipped: no cooldown target (GPU temperature unreadable); B_cold is not 'cold'"
                        )

                    with _WarningCapture(row_warnings):
                        cold = harness.measure_cold_burst(
                            built.model,
                            built.inputs,
                            built.output_fn,
                            duration_s=args.cold_window_s,
                            temp_slowdown_c=slowdown_c,
                            thermal_guard_c=guard_c,
                        )
                    _merge_warnings(row_warnings, cold.warnings)
                    row["throughput_rps_burst_cold"] = cold.throughput_rps
                    row["cold_window"] = {
                        "duration_s": cold.duration_s,
                        "iters": cold.iters,
                        "temp_start_c": cold.temp_start_c,
                        "temp_end_c": cold.temp_end_c,
                        "sm_clock_start_mhz": cold.sm_clock_start_mhz,
                        "sm_clock_end_mhz": cold.sm_clock_end_mhz,
                        "power_end_w": cold.power_end_w,
                        "throttle_reasons_end": cold.throttle_reasons_end,
                    }

                stage_box["name"] = "warmup"
                # 15 §2.1 — 실행(프로세스)의 첫 조건만 --warmup, 나머지는 --warmup-rest. "첫 조건" 은 워밍업을 끝까지 마친 첫 조건이다
                # (OOM 으로 워밍업이 끝나지 못한 조건 다음 조건은 아직 일회성 비용을 치르지 않았으므로 --warmup 을 쓴다). 반복(repeat)마다 다시 세지 않는다.
                warmup_n = args.warmup if (args.warmup_rest is None or not warmup_paid[0]) else args.warmup_rest
                row["warmup_used"] = warmup_n

                def _stage_cb(name: str) -> None:
                    stage_box["name"] = name
                    if name == "measure":
                        warmup_paid[0] = True

                if mode == "generate":
                    with _WarningCapture(row_warnings):
                        gsingle = harness.measure_generate_single(
                            built.run,
                            built.recorder,
                            built.inputs,
                            max_new_tokens=built.max_new_tokens,
                            iters=args.iters,
                            warmup=warmup_n,
                            warmup_s=args.single_warmup_s,
                            stage_cb=_stage_cb,
                        )
                    single = None
                else:
                    with _WarningCapture(row_warnings):
                        single = harness.measure_single_request(
                            built.model,
                            built.inputs,
                            built.output_fn,
                            iters=args.iters,
                            warmup=warmup_n,
                            warmup_s=args.single_warmup_s,
                        )
                    gsingle = None
                warmup_paid[0] = True  # 측정 함수가 돌아왔다 = 워밍업을 끝냈다 (forward 는 단계 콜백이 없다)

                sustained = None
                row["sustained_measured"] = False
                if args.skip_sustained:
                    row_warnings.append(
                        "sustained measurement skipped via --skip-sustained "
                        "(debug only; C is the star of this tool per 00-README T1)"
                    )
                elif _sustained_wanted(batch_size):
                    stage_box["name"] = "sustained"
                    with _WarningCapture(row_warnings):
                        sustained = _run_sustained(built, mode, args, slowdown_c, guard_c, warm)
                    _merge_warnings(row_warnings, sustained.warnings or [])
                # else: 14-A §4.3 — 대표 조건이 아니면 C 를 재지 않는다. 경고·에러가 아니다.

                # A→C 순서를 지킨 뒤 이 배치가 끝난 시점의 env를 다시 찍는다 (트랩 E, 01).
                env_after_batch = harness.probe_environment()
                if args.instance_type and not env_after_batch.get("instance_type"):
                    env_after_batch["instance_type"] = args.instance_type
                row["env"] = env_after_batch
                row["target_instance"] = env_after_batch.get("instance_type")
                row["gpu_name"] = env_after_batch.get("gpu_name")
                row["measured_at"] = env_after_batch.get("measured_at")

                if mode == "generate":
                    throughput_rps_single = _fill_generate_single(row, gsingle, batch_size, built, row_warnings)
                else:
                    throughput_rps_single = batch_size / (single.median_ms / 1000.0)
                    residual_median_ms = float(
                        np.percentile([s.residual_ms for s in single.samples], 50)
                    )

                    row["status"] = "ok"
                    row["throughput_rps_single"] = throughput_rps_single  # 09 W3 — 이제 wall 기준
                    row["latency_median_ms"] = single.median_ms  # wall
                    row["latency_p90_ms"] = single.p90_ms  # wall
                    row["latency_min_ms"] = single.min_ms
                    row["latency_max_ms"] = single.max_ms
                    row["latency_std_ms"] = single.std_ms
                    row["gpu_span_median_ms"] = single.gpu_span_median_ms
                    row["gpu_span_p90_ms"] = single.gpu_span_p90_ms
                    row["host_gap_median_ms"] = single.host_gap_median_ms
                    row["h2d_median_ms"] = single.h2d_median_ms
                    row["compute_median_ms"] = single.compute_median_ms
                    row["d2h_median_ms"] = single.d2h_median_ms
                    row["residual_median_ms"] = residual_median_ms
                    row["latency_samples_ms"] = [s.wall_ms for s in single.samples]
                    row["gpu_span_samples_ms"] = [s.gpu_span_ms for s in single.samples]

                if sustained is not None:
                    _fill_sustained_fields(row, sustained, mode, cold, throughput_rps_single)
                else:
                    row["sustained_windows"] = []
                row.update(harness.read_peak_memory())

                row["warnings"] = row_warnings
                _append_row(out_path, row)
                ok_batches[repeat_index].add(batch_size)
                consecutive_oom = 0
                print(f"{tag} status=ok throughput_rps_steady={row['throughput_rps_steady']}")

                del built, single, gsingle, sustained, cold
                if device == "cuda":
                    harness.free_cuda_memory()

                # 대표 배치(32)가 앞서 OOM 이었고 지금 배치 16 이 성공했다면(내림차순 실행) 대체 지속 측정을 한다.
                if batch_size == _FALLBACK_BATCH:
                    _fallback_if_ready(repeat_index)
                if aborted:
                    break

            except harness.ThermalGuardError as exc:
                # 10 §2.4 — 장비 보호. 이미 쓴 행은 그대로 두고, 이 조건을 error 행으로 남기고 run을 멈춘다.
                row["status"] = "error"
                row["error_type"] = "thermal_guard"
                row["error_message"] = str(exc)
                row["warnings"] = row_warnings
                _append_row(out_path, row)
                print(f"{tag} status=error (thermal_guard: {exc})", file=sys.stderr)
                print("run_measure.py: thermal guard — 남은 조건을 건너뛰고 종료합니다", file=sys.stderr)
                aborted = True
                if device == "cuda":
                    torch.cuda.empty_cache()
                break

            except Exception as exc:  # noqa: BLE001 - R3: 한 조건 실패가 격자 전체를 죽이지 않는다
                if harness.is_oom_error(exc):
                    # 14-A §5 — OOM 은 실패가 아니라 결과다. 단계·그때까지의 최대 메모리를 남기고 계속한다.
                    row["status"] = "oom"
                    row["error_type"] = "oom"
                    row["error_message"] = str(exc)[:500]
                    row["oom_stage"] = stage_box["name"]
                    row.update(harness.read_peak_memory())
                    row["warnings"] = row_warnings + [f"OutOfMemoryError at batch_size={batch_size} (stage={row['oom_stage']})"]
                    _append_row(out_path, row)
                    print(f"{tag} status=oom (stage={row['oom_stage']})")
                    consecutive_oom += 1
                    oom_floor = batch_size if oom_floor is None else min(oom_floor, batch_size)
                    if row["oom_stage"] == "model_build":
                        shared_model = None
                        run_dead = True  # §5.2 — 모델 생성이 OOM 이면 이 실행의 모든 배치를 skipped_oom 으로
                    elif consecutive_oom >= 2:
                        run_dead = True  # 트랩 J — 정리 후에도 연쇄 OOM 이면 이 실행을 끝낸다 (run_plan 이 새 프로세스를 띄운다)
                        row_warnings.append("cascading_oom: remaining batches skipped; run ended")
                    built = None
                    if device == "cuda":
                        harness.free_cuda_memory()
                        torch.cuda.synchronize()
                    if rep_batch is not None and batch_size == rep_batch:
                        rep_unavailable[repeat_index] = True
                        _fallback_if_ready(repeat_index)
                    if aborted:
                        break
                else:
                    row["status"] = "error"
                    row["error_type"] = (
                        "generated_length_mismatch"
                        if isinstance(exc, generate_wl.GeneratedLengthMismatch)
                        else type(exc).__name__
                    )
                    row["error_message"] = str(exc)
                    row["warnings"] = row_warnings
                    _append_row(out_path, row)
                    print(f"{tag} status=error ({type(exc).__name__}: {exc})")
                    if device == "cuda":
                        torch.cuda.empty_cache()

        # 반복이 끝났는데 대표 배치 OOM 의 대체 지속 측정이 못 만들어졌다면 경고 (§5.3: 배치 16 도 OOM 이면 지속 측정 없음 + 경고)
        if rep_unavailable.get(repeat_index) and not fallback_done.get(repeat_index) and not args.dry_run:
            print(
                f"경고: 대표 배치 {rep_batch} 가 OOM 이고 대체 배치 {_FALLBACK_BATCH} 의 A 가 성공하지 못해 지속 측정(C)이 없습니다 "
                f"(repeat={repeat_index})",
                file=sys.stderr,
            )

    # 6. 환경 프로브 — env_after. 마지막 행의 env는 이미 그 배치 직후 값으로 채워져 있으므로
    # (트랩 E, 01) 여기서는 완료 보고용으로 콘솔에만 남긴다.
    env_after = harness.probe_environment()
    print("env_after:", {k: v for k, v in env_after.items() if k not in ("measured_at",)})
    print(f"완료: {out_path}")

    # 이번 run_id 행의 상태 요약. OOM·skipped_oom 은 실패가 아니라 결과다 (14-A §5.2) — 에러만 센다.
    statuses: list[Any] = []
    try:
        with open(out_path, encoding="utf-8") as f:
            for line in f:
                try:
                    r = json.loads(line)
                except ValueError:
                    continue
                if r.get("run_id") == run_id:
                    statuses.append(r.get("status"))
    except OSError:
        pass
    n_ok = statuses.count("ok")
    n_dry = statuses.count("dry_run")
    n_oom = statuses.count("oom")
    n_skipped = statuses.count("skipped_oom")
    n_err = len(statuses) - n_ok - n_dry - n_oom - n_skipped
    print(f"요약: ok={n_ok} dry_run={n_dry} oom={n_oom} skipped_oom={n_skipped} error={n_err} (run_id={run_id})")
    if not args.dry_run and n_ok == 0 and (n_err > 0 or (n_oom + n_skipped) == 0):
        _fatal(f"이번 실행에서 ok 행이 하나도 없습니다 (error={n_err}) — GPU·환경을 확인하세요")
    if args.dry_run and n_dry == 0:
        _fatal(f"dry-run 행이 하나도 통과하지 못했습니다 (error={n_err}) — spec/모델 구성을 확인하세요")


if __name__ == "__main__":
    main()
