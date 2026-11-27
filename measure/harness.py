"""Measurement core (명령서 01; 10에서 쿨다운·B_cold·시간 웜업·전력/클럭 저하 사유 추가). Knows nothing about which model/workload it is timing.

Three throughput definitions (00-README T1), never mixed (D7/H1):
  A. measure_single_request — sync every iteration. Matches the predictor's E2E definition.
  B. burst  — the first window of measure_sustained.
  C. steady — the median of the back half of measure_sustained's windows.

Boundaries: h2d -> kernel(+host schedule) -> d2h -> sync, timed with CUDA events (H3/H4).

09 정정 — A의 "전체 시간"은 이제 벽시계(perf_counter)다. h2d/compute/d2h 구간은 그대로
CUDA event(GPU 타임라인)로 재되, A 전체(median_ms/p90_ms/throughput_rps_single 계산의 기반)는
`synchronize()` 반환까지 포함한 wall 값이다 — 09 W1/W2/W3.
"""

from __future__ import annotations

import datetime
import json
import os
import platform
import re
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
import warnings as _warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch

_EC2_TOKEN_URL = "http://169.254.169.254/latest/api/token"
_EC2_META_BASE = "http://169.254.169.254/latest/meta-data/"

# 전체 프로브(§6)용 — 매 iteration이 아니라 probe_environment() 호출 시에만 쓴다.
_NVIDIA_SMI_FIELDS = (
    "driver_version",
    "name",
    "memory.total",
    "clocks.sm",
    "clocks.mem",
    "temperature.gpu",
    "power.draw",
    "power.limit",
)

# 윈도우별 샘플링용 가벼운 버전 (§6) — 지속 측정 중 매 윈도우 끝에서 호출된다.
_WINDOW_NVIDIA_SMI_FIELDS = ("clocks.sm", "temperature.gpu", "power.draw")

# 10 §8 — 클럭 저하 사유 비트마스크. 최신 드라이버 이름을 먼저, 실패하면 구 이름으로 시도한다.
_THROTTLE_REASON_FIELDS = ("clocks_event_reasons.active", "clocks_throttle_reasons.active")
_THROTTLE_REASON_BITS = (
    (0x4, "sw_power_cap"),
    (0x8, "hw_slowdown"),
    (0x20, "sw_thermal_slowdown"),
    (0x40, "hw_thermal_slowdown"),
    (0x80, "hw_power_brake_slowdown"),
)
# 지금까지 성공한 윈도우 조회 변형(인덱스). None이면 아직 모름. 실패는 캐시하지 않는다.
_window_variant_cache: int | None = None

# 10 §2.3 — 장치가 온도 임계값을 못 알려줄 때만 쓰는 폴백(H100/V100 근거 표, 확정값 아님).
_TEMP_FALLBACKS = {
    "gpu_slowdown_temp_c": 83,
    "gpu_max_operating_temp_c": 85,
    "gpu_shutdown_temp_c": 87,
}
_TEMP_LABELS = {
    "gpu_slowdown_temp_c": "GPU Slowdown Temp",
    "gpu_max_operating_temp_c": "GPU Max Operating Temp",
    "gpu_shutdown_temp_c": "GPU Shutdown Temp",
    "gpu_target_temp_c": "GPU Target Temperature",
}
_temp_threshold_cache: dict[str, Any] | None = None


COOLDOWN_DELTA_C = 5  # 10 §2.2 — T_target = T_idle + 5 (임의값). run_plan/run_measure가 함께 쓴다.


class ThermalGuardError(RuntimeError):
    """10 §2.4 — shutdown 임계값에 근접해 run을 중단한다 (장비 보호, 값 선택이 아니다)."""


@dataclass(frozen=True)
class Sample:
    h2d_ms: float
    compute_ms: float
    d2h_ms: float
    gpu_span_ms: float  # e0->e3 (구 e2e_ms) — GPU 타임라인, 호스트 대기 제외
    wall_ms: float  # perf_counter t0->t1 — A의 전체 시간 (09 W1)
    host_gap_ms: float  # wall - gpu_span (sync 반환 + 호스트 루프)
    residual_ms: float  # wall - (h2d + compute + d2h). 09 트랩 C — 이제 0이 아니다, 억지로 맞추지 않는다.


@dataclass(frozen=True)
class SingleRequestResult:  # A
    samples: list[Sample]
    median_ms: float  # wall 기준 (09 W3)
    p90_ms: float  # wall 기준
    min_ms: float
    max_ms: float
    std_ms: float
    gpu_span_median_ms: float
    gpu_span_p90_ms: float
    host_gap_median_ms: float
    h2d_median_ms: float
    compute_median_ms: float
    d2h_median_ms: float
    iters: int
    warmup: int


@dataclass(frozen=True)
class Window:
    index: int
    elapsed_s: float  # 측정 시작 후 이 윈도우가 끝난 시각
    iters: int
    duration_ms: float
    throughput_rps: float
    sm_clock_mhz: int | None
    gpu_temp_c: int | None
    power_draw_w: float | None = None
    throttle_reasons: dict[str, Any] | None = None  # {"raw": "0x..", "flags": [..]}; 조회 실패면 None (10 트랩 E)


@dataclass(frozen=True)
class SustainedResult:  # B, C
    windows: list[Window]
    burst_throughput_rps: float  # B = windows[0]
    steady_throughput_rps: float  # C = 후반 50% 윈도우의 median
    throttle_ratio: float  # C / B
    total_iters: int
    total_duration_s: float
    warmup_s: float
    tail_cv: float  # 09 §4.4 — 후반 50% 윈도우 처리량의 변동계수 (std / mean)
    tail_min_rps: float
    tail_max_rps: float
    clock_range_mhz: tuple[int | None, int | None]  # 전체 윈도우의 SM 클럭 최소·최대
    power_max_w: float | None = None  # 10 §8
    temp_max_c: int | None = None
    throttle_flags: list[str] | None = None  # 전 윈도우에서 한 번이라도 켜진 플래그의 합집합. 조회 실패면 None
    warnings: list[str] | None = None  # 10 §2.4 — thermal_warm_zone 등 (행 warnings로 옮겨진다)
    steady_check: dict[str, Any] | None = None  # 11 §4 — {passed, extensions, total_duration_s, slope_pct_per_min, tail_cv}


@dataclass(frozen=True)
class BurnInResult:  # 11 §3.2 — 실행당 1회, GPU 열 상태를 평형으로 만든다
    load_batch_size: int
    duration_s: float
    windows: list[tuple]  # (elapsed_s, throughput_rps, gpu_temp_c, sm_clock_mhz, power_draw_w)
    temp_start_c: int | None
    temp_end_c: int | None
    passed: bool
    timed_out: bool
    slope_pct_per_min: float | None
    temp_range_c: int | None
    warnings: list[str]


@dataclass(frozen=True)
class ColdBurstResult:  # B_cold (10 §4)
    throughput_rps: float
    duration_s: float
    iters: int
    temp_start_c: int | None
    temp_end_c: int | None
    sm_clock_start_mhz: int | None
    sm_clock_end_mhz: int | None
    power_end_w: float | None
    throttle_reasons_end: dict[str, Any] | None
    warnings: list[str]


@dataclass(frozen=True)
class CooldownResult:  # 10 §2.2
    target_c: float
    start_c: int | None
    end_c: int | None
    waited_s: float
    timed_out: bool | None  # 온도를 못 읽어 대기하지 못했으면 None
    warnings: list[str]


def _pin_inputs(inputs: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Pin once, outside the measurement loop (트랩 B). Never call inside the loop."""
    pinned: dict[str, torch.Tensor] = {}
    for name, tensor in inputs.items():
        if tensor.device.type != "cpu":
            raise ValueError(
                f"harness expects CPU input tensors; '{name}' is on {tensor.device}"
            )
        pinned[name] = tensor if tensor.is_pinned() else tensor.pin_memory()
    return pinned


def _to_cuda(inputs: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    return {k: v.to("cuda", non_blocking=True) for k, v in inputs.items()}


def _check_output_device(tensor: torch.Tensor) -> torch.Tensor:
    """트랩 F — output_fn이 이미 CPU 텐서를 돌려주면 D2H가 0으로 측정되므로 예외를 던진다."""
    if tensor.device.type != "cuda":
        raise RuntimeError(
            f"output_fn must return a CUDA tensor to measure D2H; got device={tensor.device}"
        )
    return tensor


def _infer_batch_size(inputs: dict[str, torch.Tensor]) -> int:
    """모든 워크로드가 배치를 0번 축에 둔다는 계약(§3)에 의존한다. 못 읽으면 예외."""
    if not inputs:
        raise ValueError("cannot infer batch_size: inputs is empty")
    first = next(iter(inputs.values()))
    if first.dim() == 0:
        raise ValueError("cannot infer batch_size: input tensor is 0-dimensional")
    return int(first.shape[0])


def measure_single_request(
    model: torch.nn.Module,
    inputs: dict[str, torch.Tensor],
    output_fn: Callable[[Any], torch.Tensor],
    *,
    iters: int = 50,
    warmup: int = 20,
    warmup_s: float = 5.0,
) -> SingleRequestResult:
    if iters < 20:
        _warnings.warn(
            f"iters={iters} < 20: p90 is statistically unstable", stacklevel=2
        )

    pinned_inputs = _pin_inputs(inputs)

    e0 = torch.cuda.Event(enable_timing=True)
    e1 = torch.cuda.Event(enable_timing=True)
    e2 = torch.cuda.Event(enable_timing=True)
    e3 = torch.cuda.Event(enable_timing=True)

    samples: list[Sample] = []
    with torch.no_grad():
        # 10 §3 — 반복 웜업 앞에 시간 기반 웜업(sync 포함, A와 같은 연산). 측정 밖이라 타이머를 안 찍는다.
        # 트랩 B(10): 이 웜업은 B_cold 측정 뒤에 와야 한다 (순서는 run_measure가 지킨다).
        if warmup_s > 0:
            warmup_end = time.perf_counter() + warmup_s
            while time.perf_counter() < warmup_end:
                _ = _check_output_device(output_fn(model(**_to_cuda(pinned_inputs)))).to("cpu", non_blocking=True)
                torch.cuda.synchronize()

        for i in range(warmup + iters):
            t0 = time.perf_counter()  # 09 §4.1 — e0.record() 바로 앞. 트랩 B: 사이에 아무것도 넣지 않는다.
            e0.record()
            gpu_inputs = _to_cuda(pinned_inputs)
            e1.record()
            out = model(**gpu_inputs)
            e2.record()
            d2h_tensor = _check_output_device(output_fn(out))
            _ = d2h_tensor.to("cpu", non_blocking=True)
            e3.record()
            torch.cuda.synchronize()  # 트랩 A — 이 줄이 A와 B/C를 가르는 유일한 차이다.
            t1 = time.perf_counter()  # 09 §4.1 — synchronize() 바로 뒤. 트랩 A: 앞에 두면 무의미해진다.

            if i >= warmup:
                h2d_ms = e0.elapsed_time(e1)
                compute_ms = e1.elapsed_time(e2)
                d2h_ms = e2.elapsed_time(e3)
                gpu_span_ms = e0.elapsed_time(e3)
                wall_ms = (t1 - t0) * 1000.0
                if wall_ms < gpu_span_ms:
                    # 09 트랩 A — t1이 synchronize() 앞에 있으면 이 부등식이 깨진다.
                    raise RuntimeError(
                        f"wall_ms ({wall_ms:.4f}) < gpu_span_ms ({gpu_span_ms:.4f}) at sample {i - warmup} "
                        "— timer placement is wrong (09 §4.1)"
                    )
                host_gap_ms = wall_ms - gpu_span_ms
                residual_ms = wall_ms - (h2d_ms + compute_ms + d2h_ms)
                samples.append(
                    Sample(h2d_ms, compute_ms, d2h_ms, gpu_span_ms, wall_ms, host_gap_ms, residual_ms)
                )

    wall_arr = np.array([s.wall_ms for s in samples], dtype=np.float64)
    gpu_span_arr = np.array([s.gpu_span_ms for s in samples], dtype=np.float64)
    host_gap_arr = np.array([s.host_gap_ms for s in samples], dtype=np.float64)
    h2d_arr = np.array([s.h2d_ms for s in samples], dtype=np.float64)
    compute_arr = np.array([s.compute_ms for s in samples], dtype=np.float64)
    d2h_arr = np.array([s.d2h_ms for s in samples], dtype=np.float64)

    median_ms = float(np.percentile(wall_arr, 50))
    p90_ms = float(np.percentile(wall_arr, 90))
    host_gap_median_ms = float(np.percentile(host_gap_arr, 50))

    # 09 §4.3 트랩 C 재정의 — host_gap이 wall의 10%를 넘으면 host-bound 관찰(경고만, 실패 아님).
    if median_ms > 0 and (host_gap_median_ms / median_ms) > 0.10:
        _warnings.warn(
            "09 트랩 E: host-bound: host_gap is "
            f"{host_gap_median_ms / median_ms * 100:.1f}% of wall "
            f"(host_gap_median_ms={host_gap_median_ms:.4f}, wall_median_ms={median_ms:.4f})",
            stacklevel=2,
        )

    if samples and samples[0].wall_ms > 3 * median_ms:
        _warnings.warn(
            "트랩 H: first post-warmup sample "
            f"({samples[0].wall_ms:.4f}ms) exceeds 3x the median ({median_ms:.4f}ms) "
            "- warmup may be insufficient",
            stacklevel=2,
        )

    return SingleRequestResult(
        samples=samples,
        median_ms=median_ms,
        p90_ms=p90_ms,
        min_ms=float(wall_arr.min()),
        max_ms=float(wall_arr.max()),
        std_ms=float(wall_arr.std()),
        gpu_span_median_ms=float(np.percentile(gpu_span_arr, 50)),
        gpu_span_p90_ms=float(np.percentile(gpu_span_arr, 90)),
        host_gap_median_ms=host_gap_median_ms,
        h2d_median_ms=float(np.percentile(h2d_arr, 50)),
        compute_median_ms=float(np.percentile(compute_arr, 50)),
        d2h_median_ms=float(np.percentile(d2h_arr, 50)),
        iters=iters,
        warmup=warmup,
    )


def _decode_throttle_reasons(raw: str) -> dict[str, Any] | None:
    """16진 비트마스크 문자열 -> {"raw", "flags"}. 해석 못 하면 None (10 트랩 E: 빈 목록으로 위장하지 않는다)."""
    try:
        mask = int(raw.strip(), 16)
    except ValueError:
        return None
    flags = [name for bit, name in _THROTTLE_REASON_BITS if mask & bit]
    return {"raw": f"0x{mask:x}", "flags": flags}


def _run_window_query(fields: tuple[str, ...]) -> list[str] | None:
    try:
        proc = subprocess.run(
            ["nvidia-smi", f"--query-gpu={','.join(fields)}", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=5,
            check=True,
        )
    except Exception:
        return None
    lines = [line for line in proc.stdout.strip().splitlines() if line.strip()]
    if not lines:
        return None
    parts = [part.strip() for part in lines[0].split(",")]
    return parts if len(parts) == len(fields) else None


def _probe_window_gpu_metrics() -> dict[str, Any]:
    """가벼운 nvidia-smi 호출 (§6). 실패해도 예외를 던지지 않는다.

    10 §8 — 호출은 윈도우당 1번이다(트랩 F). 클럭 저하 사유 필드 이름이 드라이버마다 달라서
    처음 성공한 변형을 기억해 두고 이후엔 그것만 쓴다. 사유를 못 읽으면 throttle_reasons=None.
    """
    global _window_variant_cache
    result: dict[str, Any] = {
        "sm_clock_mhz": None,
        "gpu_temperature_c": None,
        "power_draw_w": None,
        "throttle_reasons": None,
    }

    # 변형 0,1 = 사유 포함(새 이름/구 이름), 2 = 사유 없음
    variants = [_WINDOW_NVIDIA_SMI_FIELDS + (name,) for name in _THROTTLE_REASON_FIELDS]
    variants.append(_WINDOW_NVIDIA_SMI_FIELDS)
    order = [_window_variant_cache] if _window_variant_cache is not None else list(range(len(variants)))

    parts = None
    for idx in order:
        parts = _run_window_query(variants[idx])
        if parts is not None:
            _window_variant_cache = idx
            break
    if parts is None:
        return result

    sm_clock, temp, power = parts[:3]
    try:
        result["sm_clock_mhz"] = int(float(sm_clock))
    except ValueError:
        pass
    try:
        result["gpu_temperature_c"] = int(float(temp))
    except ValueError:
        pass
    try:
        result["power_draw_w"] = float(power)
    except ValueError:
        pass
    if len(parts) > 3:
        result["throttle_reasons"] = _decode_throttle_reasons(parts[3])
    return result


def _window_from_metrics(
    index: int, elapsed_s: float, iters: int, duration_s: float, batch_size: int, metrics: dict[str, Any]
) -> Window:
    return Window(
        index=index,
        elapsed_s=elapsed_s,
        iters=iters,
        duration_ms=duration_s * 1000.0,
        throughput_rps=(batch_size * iters) / duration_s if duration_s > 0 else 0.0,
        sm_clock_mhz=metrics["sm_clock_mhz"],
        gpu_temp_c=metrics["gpu_temperature_c"],
        power_draw_w=metrics["power_draw_w"],
        throttle_reasons=metrics["throttle_reasons"],
    )


def _check_thermal(
    temp_c: int | None,
    *,
    slowdown_c: float | None,
    guard_c: float | None,
    warnings_out: list[str],
    where: str,
) -> None:
    """10 §2.4 — 경고는 한 번씩만 남기고 값은 버리지 않는다. guard 이상이면 run 중단."""
    if temp_c is None:
        return
    if guard_c is not None and temp_c >= guard_c:
        raise ThermalGuardError(
            f"GPU temperature {temp_c}C >= thermal guard {guard_c}C during {where}; aborting the run to protect the device"
        )
    if slowdown_c is None:
        return
    if temp_c >= slowdown_c:
        msg = f"thermal_slowdown_zone: {temp_c}C >= slowdown threshold {slowdown_c}C ({where})"
    elif temp_c >= slowdown_c - 8:
        msg = f"thermal_warm_zone: {temp_c}C >= slowdown threshold - 8C = {slowdown_c - 8}C ({where})"
    else:
        return
    kind = msg.split(":", 1)[0]
    if not any(w.startswith(kind) for w in warnings_out):
        warnings_out.append(msg)
        _warnings.warn(msg, stacklevel=3)


def _read_gpu_temp() -> int | None:
    parts = _run_window_query(("temperature.gpu",))
    if parts is None:
        return None
    try:
        return int(float(parts[0]))
    except ValueError:
        return None


read_gpu_temp = _read_gpu_temp  # 공개 이름 (run_measure 가 조건 시작 온도를 읽는다, 11 §3.3)


def measure_idle_temp(samples: int = 5, interval_s: float = 1.0) -> int | None:
    """10 §2.2 — 대기 온도 T_idle: 1초 간격 samples회의 중앙값. GPU에 아무 작업도 올리기 전에 부른다."""
    readings: list[int] = []
    for i in range(samples):
        t = _read_gpu_temp()
        if t is not None:
            readings.append(t)
        if i < samples - 1:
            time.sleep(interval_s)
    if not readings:
        return None
    return int(float(np.percentile(readings, 50)))


def cooldown(
    target_c: float,
    *,
    max_wait_s: float = 120.0,
    poll_s: float = 2.0,
    consecutive: int = 2,
) -> CooldownResult:
    """10 §2.2 — poll_s 간격으로 읽어 T <= target_c 가 연속 consecutive회 나오면 종료.

    타임아웃은 실패가 아니다(M3): 그대로 진행하고 warning만 남긴다. 온도를 읽지 못하면 대기하지 않는다.
    """
    warnings_out: list[str] = []
    if target_c > 60:
        warnings_out.append(
            f"cooldown_target_above_60c: target {target_c}C > 60C — idle temperature is already high, "
            "so B_cold is hard to call 'cold'"
        )
    t_start = time.perf_counter()
    start_c: int | None = None
    last_c: int | None = None
    streak = 0
    timed_out: bool | None = False
    while True:
        temp = _read_gpu_temp()
        if temp is None:
            timed_out = None
            warnings_out.append("cooldown_temp_unreadable: could not read GPU temperature; no cooldown was done")
            break
        if start_c is None:
            start_c = temp
        last_c = temp
        streak = streak + 1 if temp <= target_c else 0
        if streak >= consecutive:
            break
        if (time.perf_counter() - t_start) + poll_s > max_wait_s:
            timed_out = True
            warnings_out.append(
                f"cooldown_timeout: last reading {temp}C vs target {target_c}C "
                f"(needs {consecutive} consecutive readings <= target) after {max_wait_s:.0f}s; proceeding (M3)"
            )
            break
        time.sleep(poll_s)
    return CooldownResult(
        target_c=target_c,
        start_c=start_c,
        end_c=last_c,
        waited_s=time.perf_counter() - t_start,
        timed_out=timed_out,
        warnings=warnings_out,
    )


def measure_cold_burst(
    model: torch.nn.Module,
    inputs: dict[str, torch.Tensor],
    output_fn: Callable[[Any], torch.Tensor],
    *,
    duration_s: float = 5.0,
    preheat_iters: int = 3,
    temp_slowdown_c: float | None = None,
    thermal_guard_c: float | None = None,
) -> ColdBurstResult:
    """10 §4 — 쿨다운 직후, 웜업 없이 바로 재는 첫 duration_s 윈도우의 처리량(B_cold).

    측정 루프는 지속 측정의 윈도우와 같다(윈도우 안에서 sync 없음, 끝에서만 sync).
    지속 측정 함수를 재활용하지 않는 이유: tail_cv·throttle_ratio 경고가 윈도우 1개에선 의미가 없다.
    preheat_iters(트랩 C)는 첫 호출의 할당·커널 선택 비용을 빼기 위한 소프트웨어 예열이며 시간은 안 잰다.
    """
    batch_size = _infer_batch_size(inputs)
    pinned_inputs = _pin_inputs(inputs)
    warnings_out: list[str] = []

    with torch.no_grad():
        for _ in range(preheat_iters):
            _ = _check_output_device(output_fn(model(**_to_cuda(pinned_inputs)))).to("cpu", non_blocking=True)
            torch.cuda.synchronize()

        start_metrics = _probe_window_gpu_metrics()  # 타이머 시작 전 (GPU는 sync로 유휴)

        window_start = time.perf_counter()
        iters = 0
        while (time.perf_counter() - window_start) < duration_s:
            gpu_inputs = _to_cuda(pinned_inputs)
            out = model(**gpu_inputs)
            d2h_tensor = _check_output_device(output_fn(out))
            _ = d2h_tensor.to("cpu", non_blocking=True)
            iters += 1
        torch.cuda.synchronize()
        window_end = time.perf_counter()

        end_metrics = _probe_window_gpu_metrics()  # sync 뒤, 다음 타이머 시작 전 (10 트랩 F)

    elapsed = window_end - window_start
    _check_thermal(
        end_metrics["gpu_temperature_c"],
        slowdown_c=temp_slowdown_c,
        guard_c=thermal_guard_c,
        warnings_out=warnings_out,
        where="cold burst",
    )
    return ColdBurstResult(
        throughput_rps=(batch_size * iters) / elapsed if elapsed > 0 else 0.0,
        duration_s=elapsed,
        iters=iters,
        temp_start_c=start_metrics["gpu_temperature_c"],
        temp_end_c=end_metrics["gpu_temperature_c"],
        sm_clock_start_mhz=start_metrics["sm_clock_mhz"],
        sm_clock_end_mhz=end_metrics["sm_clock_mhz"],
        power_end_w=end_metrics["power_draw_w"],
        throttle_reasons_end=end_metrics["throttle_reasons"],
        warnings=warnings_out,
    )


def slope_pct_per_min(elapsed_s: list[float], values: list[float]) -> float | None:
    """11 트랩 C — 처리량을 평균으로 정규화한 뒤 elapsed_s(윈도우 index가 아니다)에 대한 최소제곱 기울기를
    %/분으로 돌려준다. 점이 2개 미만이거나 평균이 0이면 None."""
    if len(values) < 2:
        return None
    mean = float(np.mean(values))
    if mean <= 0:
        return None
    slope_per_s = float(np.polyfit(np.asarray(elapsed_s, dtype=np.float64), np.asarray(values, dtype=np.float64) / mean, 1)[0])
    return slope_per_s * 60.0 * 100.0


def _steady_judgement(windows: list[Window], tol_pct_per_min: float) -> tuple[bool | None, float | None]:
    """C 의 정의와 같은 구간(후반 50% 윈도우)의 기울기로만 판정한다. tail_cv 는 쓰지 않는다 (11 §4).
    후반 윈도우가 3개 미만이면 판정 불가(None)."""
    tail = windows[len(windows) // 2 :]
    if len(tail) < 3:
        return None, None
    slope = slope_pct_per_min([w.elapsed_s for w in tail], [w.throughput_rps for w in tail])
    if slope is None:
        return None, None
    return abs(slope) <= tol_pct_per_min, slope


def software_preheat(
    model: torch.nn.Module,
    inputs: dict[str, torch.Tensor],
    output_fn: Callable[[Any], torch.Tensor],
    *,
    n: int = 3,
) -> None:
    """10 트랩 C — 첫 호출의 할당·커널 선택 비용을 빼기 위한 소프트웨어 예열. 시간은 안 잰다."""
    pinned_inputs = _pin_inputs(inputs)
    with torch.no_grad():
        for _ in range(n):
            _ = _check_output_device(output_fn(model(**_to_cuda(pinned_inputs)))).to("cpu", non_blocking=True)
            torch.cuda.synchronize()


def burn_in(
    model: torch.nn.Module,
    inputs: dict[str, torch.Tensor],
    output_fn: Callable[[Any], torch.Tensor],
    *,
    min_s: float = 60.0,
    max_s: float = 600.0,
    window_s: float = 5.0,
    n_windows: int = 6,
    temp_range_tol_c: float = 2.0,
    slope_tol_pct_per_min: float = 1.0,
    temp_slowdown_c: float | None = None,
    thermal_guard_c: float | None = None,
) -> BurnInResult:
    """11 §3.2 — 지속 측정과 같은 윈도우 루프로 부하를 걸어 GPU 열 상태가 평형이 될 때까지 돈다.

    종료: 경과 >= min_s, 그리고 최근 n_windows 윈도우의 온도 범위 <= temp_range_tol_c, 그리고 같은 구간의
    처리량 기울기 |slope| <= slope_tol_pct_per_min. max_s 를 넘으면 그대로 진행하고 warning (M3).
    트랩 A(11): 이건 조건별 웜업(A 시간 웜업, 지속 측정 10초 웜업)을 대체하지 않는다.
    """
    batch_size = _infer_batch_size(inputs)
    pinned_inputs = _pin_inputs(inputs)
    warnings_out: list[str] = []
    records: list[tuple] = []  # (elapsed_s, throughput_rps, gpu_temp_c, sm_clock_mhz, power_draw_w)
    temp_start = _probe_window_gpu_metrics()["gpu_temperature_c"]
    passed = False
    timed_out = False
    slope: float | None = None
    temp_range: int | None = None
    temp_unreadable_warned = False

    with torch.no_grad():
        start = time.perf_counter()
        while True:
            window_start = time.perf_counter()
            iters = 0
            while (time.perf_counter() - window_start) < window_s:
                out = model(**_to_cuda(pinned_inputs))
                _ = _check_output_device(output_fn(out)).to("cpu", non_blocking=True)
                iters += 1
            torch.cuda.synchronize()
            window_end = time.perf_counter()
            metrics = _probe_window_gpu_metrics()
            duration = window_end - window_start
            records.append(
                (
                    window_end - start,
                    (batch_size * iters) / duration if duration > 0 else 0.0,
                    metrics["gpu_temperature_c"],
                    metrics["sm_clock_mhz"],
                    metrics["power_draw_w"],
                )
            )
            _check_thermal(
                metrics["gpu_temperature_c"],
                slowdown_c=temp_slowdown_c,
                guard_c=thermal_guard_c,
                warnings_out=warnings_out,
                where=f"burn-in window {len(records) - 1}",
            )

            elapsed = window_end - start
            if len(records) >= n_windows:
                recent = records[-n_windows:]
                slope = slope_pct_per_min([r[0] for r in recent], [r[1] for r in recent])
                temps = [r[2] for r in recent]
                if all(t is not None for t in temps):
                    temp_range = int(max(temps) - min(temps))
                    temp_ok = temp_range <= temp_range_tol_c
                else:
                    temp_range = None
                    temp_ok = True  # 온도를 못 읽으면 기울기만으로 판정한다
                    if not temp_unreadable_warned:
                        warnings_out.append("burn_in_temp_unreadable: GPU temperature unreadable; judged by throughput slope only")
                        temp_unreadable_warned = True
                if elapsed >= min_s and temp_ok and slope is not None and abs(slope) <= slope_tol_pct_per_min:
                    passed = True
                    break
            if elapsed >= max_s:
                timed_out = True
                warnings_out.append(
                    f"burn_in_timeout: not at equilibrium after {max_s:.0f}s "
                    f"(slope={slope if slope is None else round(slope, 2)} %/min, temp_range={temp_range}C); proceeding (M3)"
                )
                break

    return BurnInResult(
        load_batch_size=batch_size,
        duration_s=records[-1][0],
        windows=records,
        temp_start_c=temp_start,
        temp_end_c=records[-1][2],
        passed=passed,
        timed_out=timed_out,
        slope_pct_per_min=slope,
        temp_range_c=temp_range,
        warnings=warnings_out,
    )


def measure_sustained(
    model: torch.nn.Module,
    inputs: dict[str, torch.Tensor],
    output_fn: Callable[[Any], torch.Tensor],
    *,
    duration_s: float = 60.0,
    window_s: float = 5.0,
    warmup_s: float = 10.0,
    temp_slowdown_c: float | None = None,
    thermal_guard_c: float | None = None,
    steady_check: bool = False,
    max_s: float = 240.0,
    extend_s: float = 30.0,
    steady_tol_pct_per_min: float = 1.0,
) -> SustainedResult:
    batch_size = _infer_batch_size(inputs)
    pinned_inputs = _pin_inputs(inputs)
    thermal_warnings: list[str] = []
    extensions = 0
    steady_passed: bool | None = None
    steady_slope: float | None = None

    with torch.no_grad():
        # 트랩 D — 워밍업도 시간 기반이다. 반복 횟수 기반이면 작은 모델에서 너무 짧다.
        warmup_end = time.perf_counter() + warmup_s
        while time.perf_counter() < warmup_end:
            gpu_inputs = _to_cuda(pinned_inputs)
            out = model(**gpu_inputs)
            d2h_tensor = _check_output_device(output_fn(out))
            _ = d2h_tensor.to("cpu", non_blocking=True)
        torch.cuda.synchronize()

        windows: list[Window] = []
        run_start = time.perf_counter()
        window_index = 0
        target_s = duration_s
        while True:
            while (time.perf_counter() - run_start) < target_s:
                window_start = time.perf_counter()
                window_iters = 0
                while (time.perf_counter() - window_start) < window_s:
                    # non_blocking 전송이 앞 iteration의 연산과 겹친다 (H1-B/C). 윈도우 안에서는
                    # synchronize()를 절대 하지 않는다 — 하면 A가 되어버린다 (트랩 A).
                    gpu_inputs = _to_cuda(pinned_inputs)
                    out = model(**gpu_inputs)
                    d2h_tensor = _check_output_device(output_fn(out))
                    _ = d2h_tensor.to("cpu", non_blocking=True)
                    window_iters += 1
                torch.cuda.synchronize()  # 윈도우 경계에서만 동기화한다.
                window_end = time.perf_counter()
                window_duration_s = window_end - window_start

                # 트랩 E(01)/F(10) — nvidia-smi는 sync 이후, 다음 윈도우 타이머 시작 전에, 윈도우당 1번만.
                gpu_metrics = _probe_window_gpu_metrics()

                windows.append(
                    _window_from_metrics(
                        window_index,
                        window_end - run_start,
                        window_iters,
                        window_duration_s,
                        batch_size,
                        gpu_metrics,
                    )
                )
                window_index += 1
                # 윈도우를 이미 기록한 뒤에 검사한다 — guard에 걸려도 값을 버리는 게 아니라 run을 멈춘다.
                _check_thermal(
                    gpu_metrics["gpu_temperature_c"],
                    slowdown_c=temp_slowdown_c,
                    guard_c=thermal_guard_c,
                    warnings_out=thermal_warnings,
                    where=f"sustained window {window_index - 1}",
                )

            if not steady_check or not windows:
                break
            # 11 §4 — 평형 판정. 미통과면 extend_s 씩 연장하되 총 측정 시간은 max_s 를 넘지 않는다.
            steady_passed, steady_slope = _steady_judgement(windows, steady_tol_pct_per_min)
            if steady_passed is not False:
                break  # 통과했거나(True) 후반 윈도우가 너무 적어 판정 불가(None) — 연장하지 않는다
            if target_s + extend_s > max_s:
                thermal_warnings.append(
                    f"steady_not_reached: tail slope {steady_slope:.2f} %/min > {steady_tol_pct_per_min} "
                    f"after {target_s:.0f}s (max {max_s:.0f}s); recorded as is (M3)"
                )
                break
            target_s += extend_s
            extensions += 1

    if not windows:
        raise RuntimeError(
            "measure_sustained produced no windows; duration_s is too small relative to window_s"
        )

    total_iters = sum(w.iters for w in windows)
    total_duration_s = sum(w.duration_ms for w in windows) / 1000.0

    burst_throughput_rps = windows[0].throughput_rps
    tail_windows = windows[len(windows) // 2 :]
    tail_rps = [w.throughput_rps for w in tail_windows]
    steady_throughput_rps = float(np.percentile(tail_rps, 50))
    throttle_ratio = (
        steady_throughput_rps / burst_throughput_rps if burst_throughput_rps > 0 else 0.0
    )

    if throttle_ratio > 1.05:
        _warnings.warn(
            f"트랩 D: throttle_ratio={throttle_ratio:.4f} > 1.05 "
            "- the burst window may not have been fully warmed up",
            stacklevel=2,
        )

    # 09 §4.4 — 후반 50% 윈도우 처리량의 변동계수. 클럭 범위를 같이 남겨야 원인이
    # GPU(클럭)인지 호스트인지 구분할 수 있다.
    tail_mean = float(np.mean(tail_rps))
    tail_std = float(np.std(tail_rps))
    tail_cv = (tail_std / tail_mean) if tail_mean > 0 else 0.0
    tail_min_rps = float(min(tail_rps))
    tail_max_rps = float(max(tail_rps))

    clocks = [w.sm_clock_mhz for w in windows if w.sm_clock_mhz is not None]
    clock_range_mhz: tuple[int | None, int | None] = (min(clocks), max(clocks)) if clocks else (None, None)

    if tail_cv > 0.05:
        _warnings.warn(
            f"09 트랩 F: steady windows vary by {tail_cv * 100:.1f}% "
            f"while SM clock range is {clock_range_mhz[0]}-{clock_range_mhz[1]} MHz",
            stacklevel=2,
        )

    # 10 §8 — 요약. 사유 조회가 한 번도 안 됐으면 None(빈 목록과 다르다, 트랩 E).
    powers = [w.power_draw_w for w in windows if w.power_draw_w is not None]
    temps = [w.gpu_temp_c for w in windows if w.gpu_temp_c is not None]
    reason_windows = [w.throttle_reasons for w in windows if w.throttle_reasons is not None]
    throttle_flags = (
        sorted({flag for r in reason_windows for flag in r["flags"]}) if reason_windows else None
    )

    return SustainedResult(
        windows=windows,
        burst_throughput_rps=burst_throughput_rps,
        steady_throughput_rps=steady_throughput_rps,
        throttle_ratio=throttle_ratio,
        total_iters=total_iters,
        total_duration_s=total_duration_s,
        warmup_s=warmup_s,
        tail_cv=tail_cv,
        tail_min_rps=tail_min_rps,
        tail_max_rps=tail_max_rps,
        clock_range_mhz=clock_range_mhz,
        power_max_w=max(powers) if powers else None,
        temp_max_c=max(temps) if temps else None,
        throttle_flags=throttle_flags,
        warnings=thermal_warnings,
        steady_check=(
            {
                "passed": steady_passed,
                "extensions": extensions,
                "total_duration_s": total_duration_s,
                "slope_pct_per_min": steady_slope,
                "tail_cv": tail_cv,
            }
            if steady_check
            else None
        ),
    )


# ----------------------------------------------------------------------------------------------------------------------
# 14-A — generate 워크로드 측정 (요청 단위). forward 쪽 함수(measure_single_request 등)는 건드리지 않는다.
# 이 절은 모델·워크로드를 모른다: `run(gpu_inputs) -> 새 토큰 GPU 텐서` 와 단계 이벤트 기록기(`recorder.marks`)만 받는다.
# ----------------------------------------------------------------------------------------------------------------------

GENERATE_DEFINITION = "generate_request_e2e_v1"


def is_oom_error(exc: BaseException) -> bool:
    """14-A §5.1 — `torch.cuda.OutOfMemoryError`, 또는 메시지에 "out of memory" 가 든 RuntimeError."""
    if isinstance(exc, torch.cuda.OutOfMemoryError):
        return True
    return isinstance(exc, RuntimeError) and "out of memory" in str(exc).lower()


def free_cuda_memory() -> None:
    """14-A §5.2 — OOM 뒤 정리: gc.collect() → empty_cache(). (호출자가 del 로 참조를 먼저 끊는다)"""
    import gc  # noqa: PLC0415

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def reset_peak_memory() -> None:
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()


def read_peak_memory() -> dict[str, Any]:
    """조건 시작 전 reset 한 뒤의 최대 사용량(MB) + GPU 총 메모리(MB). CUDA 가 없으면 전부 None."""
    if not torch.cuda.is_available():
        return {"max_memory_allocated_mb": None, "max_memory_reserved_mb": None, "gpu_memory_total_mb": None}
    mb = 1024.0 * 1024.0
    return {
        "max_memory_allocated_mb": torch.cuda.max_memory_allocated() / mb,
        "max_memory_reserved_mb": torch.cuda.max_memory_reserved() / mb,
        "gpu_memory_total_mb": torch.cuda.get_device_properties(torch.cuda.current_device()).total_memory / mb,
    }


@dataclass(frozen=True)
class GenerateSample:
    wall_ms: float  # 요청 지연: t0 → synchronize 반환 (예측기 predicted_median_ms 와 대조)
    gpu_span_ms: float  # e0 → e_end (GPU 타임라인)
    h2d_ms: float  # e0 → e1
    generate_ms: float  # e1 → e2 (generate() 호출 전체 = ttft + decode + 끝 정리)
    d2h_ms: float  # e2 → e_end
    ttft_ms: float  # e1 → 첫 단계 이벤트 (prefill + 첫 토큰; T5 는 인코더 + 첫 디코더 단계)
    decode_ms: float  # 첫 단계 이벤트 → 마지막 단계 이벤트 (N−1 단계)
    tpot_ms: float | None  # decode_ms / (N−1), N ≥ 2
    host_gap_ms: float  # wall − gpu_span
    n_steps: int  # 단계 이벤트 수 (= N 이어야 한다)
    gpu_metrics: dict[str, Any]  # 호출 직후 1회 probe: 온도·SM 클럭·전력·클럭 제한 사유
    clock_skew_ms: float = 0.0  # 16 — wall < gpu_span 이지만 허용치 안일 때 (gpu_span − wall). 아니면 0. 샘플 값은 보정하지 않는다


@dataclass(frozen=True)
class GenerateSingleResult:  # A (generate 판)
    samples: list[GenerateSample]
    median_ms: float  # wall 기준
    p90_ms: float  # 5회라 참고값 — 14-B 는 SLO 판정에 max 를 쓴다
    min_ms: float
    max_ms: float
    std_ms: float
    cv: float
    n: int
    ttft_median_ms: float
    decode_median_ms: float
    tpot_median_ms: float | None
    h2d_median_ms: float
    generate_median_ms: float
    d2h_median_ms: float
    gpu_span_median_ms: float
    host_gap_median_ms: float
    generated_tokens: int
    measured_input_bytes: int
    measured_output_bytes: int
    iters: int
    warmup: int
    memory: dict[str, Any]
    warnings: list[str]


CLOCK_SKEW_MIN_TOL_MS = 1.0  # 16 §2.1 — 짧은 호출의 허용치(예전 고정값). 이 아래 구간의 동작은 바뀌지 않는다
CLOCK_SKEW_REL_TOL = 1e-4  # 16 §2.1 — 100 ppm. 관측 drift(≈14 ppm, g4dn 8행)의 약 7배


def check_clock_skew(wall_ms: float, gpu_span_ms: float) -> float:
    """16 §2.1 — `wall_ms < gpu_span_ms` 검사(09 트랩 A). CUDA 이벤트 시계와 호스트 perf_counter 시계는 속도가 조금 달라서
    차이가 호출 길이에 비례해 커진다(≈14 ppm) — 허용치를 고정 1ms 로 두면 약 70초 넘는 정상 호출이 에러가 된다.

    허용치 `tol_ms = max(1.0, 1e-4 × gpu_span_ms)`. `gpu_span − wall > tol_ms` 면 타이머 위치 오류로 보고 RuntimeError.
    허용치 안에서 wall < gpu_span 이면 그 차이(ms, 양수)를 돌려주고, 아니면 0.0 이다. 값은 보정하지 않는다.
    """
    tol_ms = max(CLOCK_SKEW_MIN_TOL_MS, CLOCK_SKEW_REL_TOL * gpu_span_ms)
    shortfall = gpu_span_ms - wall_ms
    if shortfall > tol_ms:
        raise RuntimeError(
            f"wall_ms ({wall_ms:.4f}) < gpu_span_ms ({gpu_span_ms:.4f}) by {shortfall:.4f} ms > tol_ms ({tol_ms:.4f}) "
            "— timer placement is wrong"
        )
    return shortfall if shortfall > 0 else 0.0


def clock_skew_warning(samples: list[GenerateSample]) -> str | None:
    """16 §2.1 — 조건의 샘플 중 `wall < gpu_span` 이었던 것이 있으면 최대 차이로 행 warning 한 줄. 없으면 None."""
    worst = max((x.clock_skew_ms for x in samples), default=0.0)
    return f"clock_skew:wall_lt_gpu_span_ms={worst:.3f}" if worst > 0 else None


def _generate_call(
    run: Callable[[dict[str, torch.Tensor]], torch.Tensor],
    recorder: Any,
    pinned_inputs: dict[str, torch.Tensor],
    *,
    n_new_tokens: int,
) -> tuple[GenerateSample, torch.Tensor]:
    """요청 1회 (§3.4): H2D → generate(단계마다 이벤트) → D2H(새 토큰만) → 동기화. 호출 직후 GPU 상태를 1회 읽는다."""
    e0 = torch.cuda.Event(enable_timing=True)
    e1 = torch.cuda.Event(enable_timing=True)
    e2 = torch.cuda.Event(enable_timing=True)
    e_end = torch.cuda.Event(enable_timing=True)

    t0 = time.perf_counter()  # e0.record() 바로 앞 (09 §4.1 트랩 B)
    e0.record()
    gpu_inputs = _to_cuda(pinned_inputs)
    e1.record()
    new_tokens = _check_output_device(run(gpu_inputs))  # 기록기는 run() 안의 StoppingCriteria 가 채운다
    e2.record()
    cpu_tokens = new_tokens.to("cpu", non_blocking=True)
    e_end.record()
    torch.cuda.synchronize()
    t1 = time.perf_counter()  # synchronize() 바로 뒤

    marks = list(recorder.marks)
    if len(marks) != n_new_tokens:
        raise RuntimeError(
            f"step event count {len(marks)} != max_new_tokens {n_new_tokens} — the recorder was not called once per step"
        )
    wall_ms = (t1 - t0) * 1000.0
    gpu_span_ms = e0.elapsed_time(e_end)
    clock_skew_ms = check_clock_skew(wall_ms, gpu_span_ms)  # 09 트랩 A — 허용치는 상대값(16 §2.1)
    ttft_ms = e1.elapsed_time(marks[0])
    decode_ms = marks[0].elapsed_time(marks[-1]) if len(marks) > 1 else 0.0
    sample = GenerateSample(
        wall_ms=wall_ms,
        gpu_span_ms=gpu_span_ms,
        h2d_ms=e0.elapsed_time(e1),
        generate_ms=e1.elapsed_time(e2),
        d2h_ms=e2.elapsed_time(e_end),
        ttft_ms=ttft_ms,
        decode_ms=decode_ms,
        tpot_ms=(decode_ms / (n_new_tokens - 1)) if n_new_tokens >= 2 else None,
        host_gap_ms=wall_ms - gpu_span_ms,
        n_steps=len(marks),
        gpu_metrics=_probe_window_gpu_metrics(),  # 호출이 수 초라 nvidia-smi 오버헤드가 무시된다 (§3.4)
        clock_skew_ms=clock_skew_ms,
    )
    return sample, cpu_tokens


def measure_generate_single(
    run: Callable[[dict[str, torch.Tensor]], torch.Tensor],
    recorder: Any,
    inputs: dict[str, torch.Tensor],
    *,
    max_new_tokens: int,
    iters: int = 5,
    warmup: int = 3,
    warmup_s: float = 0.0,
    intended_short_protocol: bool = True,
    stage_cb: Callable[[str], None] | None = None,
) -> GenerateSingleResult:
    """A 의 generate 판 (14-A §3.4). `warmup` 회 호출 후 `iters` 회 측정, 대표값 = 중앙값.

    warmup_s>0 이면 반복 웜업 앞에 시간 기반 웜업을 한다(이미지 forward 와 같은 의미). generate 는 모델당 예열이 대신하므로
    run_plan 이 `--single-warmup-s 0` 을 넘긴다.
    """
    warn_out: list[str] = []
    if iters < 20:
        text = f"iters={iters} < 20: p90 is statistically unstable"
        if intended_short_protocol:
            text += " (의도된 프로토콜(5회): 14-B 는 SLO 판정에 max 를 쓴다)"
        _warnings.warn(text, stacklevel=2)
        warn_out.append(text)

    pinned_inputs = _pin_inputs(inputs)
    reset_peak_memory()
    samples: list[GenerateSample] = []
    last_tokens: torch.Tensor | None = None

    if stage_cb is not None:
        stage_cb("warmup")  # OOM 이 어느 단계에서 났는지 run_measure 가 oom_stage 로 남긴다 (14-A §5.2)
    if warmup_s > 0:
        warmup_end = time.perf_counter() + warmup_s
        while time.perf_counter() < warmup_end:
            _generate_call(run, recorder, pinned_inputs, n_new_tokens=max_new_tokens)
    for i in range(warmup + iters):
        if i == warmup and stage_cb is not None:
            stage_cb("measure")
        sample, last_tokens = _generate_call(run, recorder, pinned_inputs, n_new_tokens=max_new_tokens)
        if i >= warmup:
            samples.append(sample)

    skew_warning = clock_skew_warning(samples)  # 16 §2.1 — 조건 행에 한 번(샘플 중 최대 차이)
    if skew_warning is not None:
        warn_out.append(skew_warning)

    wall = np.array([x.wall_ms for x in samples], dtype=np.float64)

    def med(values: list[float]) -> float:
        return float(np.percentile(np.array(values, dtype=np.float64), 50))

    tpots = [x.tpot_ms for x in samples if x.tpot_ms is not None]
    median_ms = float(np.percentile(wall, 50))
    mean = float(wall.mean())
    std = float(wall.std())
    result = GenerateSingleResult(
        samples=samples,
        median_ms=median_ms,
        p90_ms=float(np.percentile(wall, 90)),
        min_ms=float(wall.min()),
        max_ms=float(wall.max()),
        std_ms=std,
        cv=(std / mean) if mean > 0 else 0.0,
        n=len(samples),
        ttft_median_ms=med([x.ttft_ms for x in samples]),
        decode_median_ms=med([x.decode_ms for x in samples]),
        tpot_median_ms=med(tpots) if tpots else None,
        h2d_median_ms=med([x.h2d_ms for x in samples]),
        generate_median_ms=med([x.generate_ms for x in samples]),
        d2h_median_ms=med([x.d2h_ms for x in samples]),
        gpu_span_median_ms=med([x.gpu_span_ms for x in samples]),
        host_gap_median_ms=med([x.host_gap_ms for x in samples]),
        generated_tokens=int(last_tokens.shape[1]) if last_tokens is not None else 0,
        measured_input_bytes=sum(t.numel() * t.element_size() for t in inputs.values()),
        measured_output_bytes=(last_tokens.numel() * last_tokens.element_size()) if last_tokens is not None else 0,
        iters=iters,
        warmup=warmup,
        memory=read_peak_memory(),
        warnings=warn_out,
    )
    if samples and samples[0].wall_ms > 3 * median_ms:
        _warnings.warn(
            f"트랩 H: first post-warmup sample ({samples[0].wall_ms:.4f}ms) exceeds 3x the median ({median_ms:.4f}ms)",
            stacklevel=2,
        )
    return result


@dataclass(frozen=True)
class GenerateCall:
    """지속 측정·예열의 호출 1회 기록 (§4.3)."""

    index: int
    end_s: float  # 측정 시작 후 이 호출이 끝난 시각
    duration_ms: float
    throughput_rps: float
    sm_clock_mhz: int | None
    gpu_temp_c: int | None
    power_draw_w: float | None
    throttle_reasons: dict[str, Any] | None


@dataclass(frozen=True)
class GenerateSustainedResult:  # B(burst), C(steady) 의 generate 판
    calls: list[GenerateCall]
    burst_throughput_rps: float  # 워밍업 직후 첫 호출
    steady_throughput_rps: float  # 후반 50% 시간에 끝난 호출들의 처리량 중앙값
    throttle_ratio: float  # C / B
    total_calls: int
    total_duration_s: float
    warmup_s: float
    tail_calls: int
    tail_cv: float
    tail_min_rps: float
    tail_max_rps: float
    clock_range_mhz: tuple[int | None, int | None]
    power_max_w: float | None
    temp_max_c: int | None
    throttle_flags: list[str] | None
    warnings: list[str]
    steady_check: dict[str, Any] | None
    memory: dict[str, Any]


def _gen_call_record(index: int, end_s: float, duration_s: float, batch_size: int, metrics: dict[str, Any]) -> GenerateCall:
    return GenerateCall(
        index=index,
        end_s=end_s,
        duration_ms=duration_s * 1000.0,
        throughput_rps=(batch_size / duration_s) if duration_s > 0 else 0.0,
        sm_clock_mhz=metrics["sm_clock_mhz"],
        gpu_temp_c=metrics["gpu_temperature_c"],
        power_draw_w=metrics["power_draw_w"],
        throttle_reasons=metrics["throttle_reasons"],
    )


def _timed_back_to_back_call(
    run: Callable[[dict[str, torch.Tensor]], torch.Tensor],
    pinned_inputs: dict[str, torch.Tensor],
) -> float:
    """호출 1회의 걸린 시간(초). 호출 **사이**에는 추가 동기화가 없다 — 호출 끝의 D2H(`.to("cpu")`)와 마지막
    `synchronize()` 는 호출의 일부다(요청이 끝났다는 뜻). 단계 이벤트 기록은 지속 측정에서도 A 와 같은 경로를 타도록 켜 둔다."""
    t0 = time.perf_counter()
    gpu_inputs = _to_cuda(pinned_inputs)
    new_tokens = _check_output_device(run(gpu_inputs))
    _ = new_tokens.to("cpu", non_blocking=True)
    torch.cuda.synchronize()
    return time.perf_counter() - t0


def tail_calls_of(calls: list[GenerateCall]) -> list[GenerateCall]:
    """C 의 정의: 측정 시작 후 **후반 50% 시간**에 끝난 호출들 (§4.3). 마지막 호출이 끝난 시각의 절반 이후."""
    if not calls:
        return []
    half = calls[-1].end_s / 2.0
    return [c for c in calls if c.end_s >= half]


def measure_generate_sustained(
    run: Callable[[dict[str, torch.Tensor]], torch.Tensor],
    inputs: dict[str, torch.Tensor],
    *,
    batch_size: int | None = None,
    duration_s: float = 120.0,
    warmup_s: float = 10.0,
    temp_slowdown_c: float | None = None,
    thermal_guard_c: float | None = None,
    steady_check: bool = False,
    max_s: float = 240.0,
    extend_s: float = 30.0,
    steady_tol_pct_per_min: float = 1.0,
    min_tail_calls: int = 5,
) -> GenerateSustainedResult:
    """14-A §4.3 — `generate()` 를 쉬지 않고 연달아 호출한다 (호출 사이 추가 동기화 없음).

    10초 워밍업 뒤 `duration_s`(기본 120초) 이상. 호출마다 (끝난 시각, 걸린 시간, 처리량, 온도·클럭·전력)을 남긴다.
    C = 후반 50% 시간에 끝난 호출들의 처리량 중앙값. 후반 호출이 `min_tail_calls` 개 미만이면 `extend_s` 씩 연장(총 `max_s` 상한),
    그래도 부족하면 경고. 평형 판정(기울기 ≤ 1%/분)은 호출 단위로 같은 규칙이다.
    """
    if batch_size is None:
        batch_size = _infer_batch_size(inputs)
    pinned_inputs = _pin_inputs(inputs)
    warnings_out: list[str] = []
    calls: list[GenerateCall] = []
    extensions = 0
    steady_passed: bool | None = None
    steady_slope: float | None = None

    reset_peak_memory()
    with torch.no_grad():
        warmup_end = time.perf_counter() + warmup_s
        while time.perf_counter() < warmup_end:
            _timed_back_to_back_call(run, pinned_inputs)

        run_start = time.perf_counter()
        target_s = duration_s
        while True:
            while (time.perf_counter() - run_start) < target_s:
                duration = _timed_back_to_back_call(run, pinned_inputs)
                end_s = time.perf_counter() - run_start
                metrics = _probe_window_gpu_metrics()  # 호출 끝난 직후, 다음 호출 타이머 시작 전에 1회
                calls.append(_gen_call_record(len(calls), end_s, duration, batch_size, metrics))
                _check_thermal(
                    metrics["gpu_temperature_c"],
                    slowdown_c=temp_slowdown_c,
                    guard_c=thermal_guard_c,
                    warnings_out=warnings_out,
                    where=f"generate sustained call {len(calls) - 1}",
                )

            tail = tail_calls_of(calls)
            need_more = len(tail) < min_tail_calls
            slope: float | None = None
            if steady_check and len(tail) >= 3:
                slope = slope_pct_per_min([c.end_s for c in tail], [c.throughput_rps for c in tail])
                if slope is not None:
                    steady_slope = slope
                    steady_passed = abs(slope) <= steady_tol_pct_per_min
            if not need_more and (not steady_check or steady_passed is not False):
                break
            if target_s + extend_s > max_s:
                if need_more:
                    warnings_out.append(
                        f"sustained_tail_calls_insufficient: {len(tail)} < {min_tail_calls} calls in the back half after "
                        f"{target_s:.0f}s (max {max_s:.0f}s); recorded as is (M3)"
                    )
                if steady_check and steady_passed is False:
                    warnings_out.append(
                        f"steady_not_reached: tail slope {steady_slope:.2f} %/min > {steady_tol_pct_per_min} "
                        f"after {target_s:.0f}s (max {max_s:.0f}s); recorded as is (M3)"
                    )
                break
            target_s += extend_s
            extensions += 1

    if not calls:
        raise RuntimeError("measure_generate_sustained produced no calls; duration_s is too small relative to one call")

    tail = tail_calls_of(calls)
    tail_rps = [c.throughput_rps for c in tail]
    burst = calls[0].throughput_rps
    steady = float(np.percentile(tail_rps, 50))
    tail_mean = float(np.mean(tail_rps))
    tail_cv = (float(np.std(tail_rps)) / tail_mean) if tail_mean > 0 else 0.0
    if tail_cv > 0.05:
        _warnings.warn(f"09 트랩 F: steady calls vary by {tail_cv * 100:.1f}%", stacklevel=2)

    clocks = [c.sm_clock_mhz for c in calls if c.sm_clock_mhz is not None]
    powers = [c.power_draw_w for c in calls if c.power_draw_w is not None]
    temps = [c.gpu_temp_c for c in calls if c.gpu_temp_c is not None]
    reasons = [c.throttle_reasons for c in calls if c.throttle_reasons is not None]
    total_duration_s = sum(c.duration_ms for c in calls) / 1000.0
    return GenerateSustainedResult(
        calls=calls,
        burst_throughput_rps=burst,
        steady_throughput_rps=steady,
        throttle_ratio=(steady / burst) if burst > 0 else 0.0,
        total_calls=len(calls),
        total_duration_s=total_duration_s,
        warmup_s=warmup_s,
        tail_calls=len(tail),
        tail_cv=tail_cv,
        tail_min_rps=float(min(tail_rps)),
        tail_max_rps=float(max(tail_rps)),
        clock_range_mhz=(min(clocks), max(clocks)) if clocks else (None, None),
        power_max_w=max(powers) if powers else None,
        temp_max_c=max(temps) if temps else None,
        throttle_flags=sorted({f for r in reasons for f in r["flags"]}) if reasons else None,
        warnings=warnings_out,
        steady_check=(
            {
                "passed": steady_passed,
                "extensions": extensions,
                "total_duration_s": total_duration_s,
                "slope_pct_per_min": steady_slope,
                "tail_cv": tail_cv,
                "tail_calls": len(tail),
            }
            if steady_check
            else None
        ),
        memory=read_peak_memory(),
    )


def generate_burn_in(
    run: Callable[[dict[str, torch.Tensor]], torch.Tensor],
    inputs: dict[str, torch.Tensor],
    *,
    min_s: float = 60.0,
    max_s: float = 600.0,
    n_windows: int = 6,
    temp_range_tol_c: float = 2.0,
    temp_slowdown_c: float | None = None,
    thermal_guard_c: float | None = None,
) -> BurnInResult:
    """14-A §4.2 — 대표 조건으로 `generate()` 를 연달아 호출하며 열 평형을 기다린다. 구간 = 호출 1회 (5초보다 길 수 있다).

    종료: 경과 ≥ min_s, 그리고 최근 `n_windows` 구간(호출)의 온도 범위 ≤ `temp_range_tol_c`. max_s 를 넘으면 그대로 진행하고
    warning (M3). 처리량 기울기는 **기록만** 하고 판정에는 쓰지 않는다 — 호출 하나가 수 초~수십 초라 6점 기울기가 호출 간
    변동(CV 1~2%)에 지배돼, 그대로 쓰면 거의 매번 시간 초과가 난다 (명령서 §4.2 가 평형 판정을 온도 범위로 적었다).
    결과 형식은 기존 `BurnInResult` 와 같다 (`windows` 의 한 원소 = 호출 1회).
    """
    batch_size = _infer_batch_size(inputs)
    pinned_inputs = _pin_inputs(inputs)
    warnings_out: list[str] = []
    records: list[tuple] = []  # (elapsed_s, throughput_rps, gpu_temp_c, sm_clock_mhz, power_draw_w)
    temp_start = _probe_window_gpu_metrics()["gpu_temperature_c"]
    passed = False
    timed_out = False
    slope: float | None = None
    temp_range: int | None = None
    temp_unreadable_warned = False

    with torch.no_grad():
        start = time.perf_counter()
        while True:
            duration = _timed_back_to_back_call(run, pinned_inputs)
            end = time.perf_counter()
            metrics = _probe_window_gpu_metrics()
            records.append(
                (
                    end - start,
                    (batch_size / duration) if duration > 0 else 0.0,
                    metrics["gpu_temperature_c"],
                    metrics["sm_clock_mhz"],
                    metrics["power_draw_w"],
                )
            )
            _check_thermal(
                metrics["gpu_temperature_c"],
                slowdown_c=temp_slowdown_c,
                guard_c=thermal_guard_c,
                warnings_out=warnings_out,
                where=f"generate burn-in call {len(records) - 1}",
            )
            elapsed = end - start
            if len(records) >= n_windows:
                recent = records[-n_windows:]
                slope = slope_pct_per_min([r[0] for r in recent], [r[1] for r in recent])
                temps = [r[2] for r in recent]
                if all(t is not None for t in temps):
                    temp_range = int(max(temps) - min(temps))
                    temp_ok = temp_range <= temp_range_tol_c
                else:
                    temp_range = None
                    temp_ok = True
                    if not temp_unreadable_warned:
                        warnings_out.append("burn_in_temp_unreadable: GPU temperature unreadable; judged by elapsed time only")
                        temp_unreadable_warned = True
                if elapsed >= min_s and temp_ok:
                    passed = True
                    break
            if elapsed >= max_s:
                timed_out = True
                warnings_out.append(
                    f"burn_in_timeout: not at equilibrium after {max_s:.0f}s (temp_range={temp_range}C); proceeding (M3)"
                )
                break

    return BurnInResult(
        load_batch_size=batch_size,
        duration_s=records[-1][0],
        windows=records,
        temp_start_c=temp_start,
        temp_end_c=records[-1][2],
        passed=passed,
        timed_out=timed_out,
        slope_pct_per_min=slope,
        temp_range_c=temp_range,
        warnings=warnings_out,
    )


def set_deterministic_measurement_env() -> None:
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.manual_seed(0)
    # 클럭은 고정하지 않는다 (nvidia-smi -lgc) — 클럭이 떨어지는 것 자체가 측정 대상이다 (§5).


def _read_cpu_model() -> str | None:
    """09 §4.5 — /proc/cpuinfo 의 model name (Linux 전용). 없으면 None (macOS 등)."""
    with open("/proc/cpuinfo", encoding="utf-8") as f:
        for line in f:
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    return None


_NA_STRINGS = {"", "n/a", "[n/a]", "[not supported]", "[not available]", "not supported", "unknown error"}


def _clean_smi_value(raw: str) -> str | None:
    """11 트랩 E — nvidia-smi 의 N/A 류 문자열은 None 이다 (10 트랩 A와 같은 규칙)."""
    value = raw.strip()
    return None if value.lower() in _NA_STRINGS else value


def _convert_smi_value(raw: str, kind: str) -> Any:
    value = _clean_smi_value(raw)
    if value is None:
        return None
    if kind == "str":
        return value
    try:
        return float(value) if kind == "float" else int(float(value))
    except ValueError:
        return None


# 11 §5.3 — 환경 키 -> (nvidia-smi --query-gpu 필드, 값 종류). 모두 한 번의 호출에 묶는다.
_EXTRA_GPU_FIELDS: dict[str, tuple[str, str]] = {
    "gpu_uuid": ("uuid", "str"),
    "gpu_serial": ("serial", "str"),
    "vbios_version": ("vbios_version", "str"),
    "pci_bus_id": ("pci.bus_id", "str"),
    "power_limit_default_w": ("power.default_limit", "float"),
    "power_limit_enforced_w": ("enforced.power.limit", "float"),
    "persistence_mode": ("persistence_mode", "str"),
    "compute_mode": ("compute_mode", "str"),
    "ecc_mode_current": ("ecc.mode.current", "str"),
    "clocks_applications_gr_mhz": ("clocks.applications.graphics", "int"),
    "clocks_max_sm_mhz": ("clocks.max.sm", "int"),
}
# 드라이버가 모르는 필드가 하나라도 있으면 nvidia-smi 호출 전체가 실패한다. 처음 한 번만 필드별로 걸러
# 유효한 것만 기억해 두고, 이후 probe는 (기본 + 유효한 추가 필드) 한 번의 호출만 한다 (11 트랩 E).
_valid_extra_keys: list[str] | None = None


def _query_gpu_fields(fields: list[str]) -> tuple[list[str], int] | None:
    """(첫 GPU의 필드 값들, GPU 개수). 호출이 실패하거나 필드 수가 안 맞으면 None."""
    try:
        proc = subprocess.run(
            ["nvidia-smi", f"--query-gpu={','.join(fields)}", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=5,
            check=True,
        )
    except Exception:
        return None
    lines = [line for line in proc.stdout.strip().splitlines() if line.strip()]
    if not lines:
        return None
    parts = [part.strip() for part in lines[0].split(",")]
    return (parts, len(lines)) if len(parts) == len(fields) else None


def _probe_nvidia_smi(result: dict[str, Any]) -> None:
    global _valid_extra_keys
    base_fields = list(_NVIDIA_SMI_FIELDS)

    def _fill(parts: list[str], extra_keys: list[str]) -> None:
        driver, name, mem_total, sm_clock, mem_clock, temp, power_draw, power_limit = parts[: len(base_fields)]
        result["driver_version"] = _clean_smi_value(driver)
        result["gpu_name"] = _clean_smi_value(name)
        for key, raw, is_float in (
            ("gpu_memory_total_mb", mem_total, False),
            ("sm_clock_mhz", sm_clock, False),
            ("mem_clock_mhz", mem_clock, False),
            ("gpu_temperature_c", temp, False),
            ("power_draw_w", power_draw, True),
            ("power_limit_w", power_limit, True),
        ):
            result[key] = _convert_smi_value(raw, "float" if is_float else "int")
        for key, raw in zip(extra_keys, parts[len(base_fields) :]):
            result[key] = _convert_smi_value(raw, _EXTRA_GPU_FIELDS[key][1])

    if _valid_extra_keys is None:
        all_keys = list(_EXTRA_GPU_FIELDS)
        got = _query_gpu_fields(base_fields + [_EXTRA_GPU_FIELDS[k][0] for k in all_keys])
        if got is not None:
            parts, n_lines = got
            result["gpu_count"] = n_lines
            _fill(parts, all_keys)
            _valid_extra_keys = all_keys
            return
        base = _query_gpu_fields(base_fields)
        if base is None:
            return  # nvidia-smi 자체가 없다 — 캐시하지 않는다
        # 모르는 필드가 있다 — 필드별로 한 번만 걸러낸다.
        _valid_extra_keys = [
            key for key, (field, _) in _EXTRA_GPU_FIELDS.items() if _query_gpu_fields([field]) is not None
        ]
    got = _query_gpu_fields(base_fields + [_EXTRA_GPU_FIELDS[k][0] for k in _valid_extra_keys])
    if got is None:
        return
    parts, n_lines = got
    result["gpu_count"] = n_lines
    _fill(parts, _valid_extra_keys)


_imds_cache: dict[str, Any] = {}


def _probe_ec2_instance_type(result: dict[str, Any]) -> None:
    """트랩 B (03)/D (11) — IMDSv2는 토큰(PUT)이 먼저다. 타임아웃은 1초, 실패하면 조용히 None으로 둔다."""
    if _imds_cache:
        result.update(_imds_cache)
        return
    try:
        token_req = urllib.request.Request(
            _EC2_TOKEN_URL,
            method="PUT",
            headers={"X-aws-ec2-metadata-token-ttl-seconds": "60"},
        )
        with urllib.request.urlopen(token_req, timeout=1) as resp:
            token = resp.read().decode().strip()
    except (urllib.error.URLError, OSError, ValueError, TimeoutError):
        return

    def _get(path: str) -> str | None:
        try:
            req = urllib.request.Request(
                _EC2_META_BASE + path, headers={"X-aws-ec2-metadata-token": token}
            )
            with urllib.request.urlopen(req, timeout=1) as resp:
                return resp.read().decode().strip() or None
        except (urllib.error.URLError, OSError, ValueError, TimeoutError):
            return None

    found = {
        "instance_type": _get("instance-type"),
        "ec2_instance_id": _get("instance-id"),
        "ec2_ami_id": _get("ami-id"),
        "ec2_region": _get("placement/region"),
        "ec2_az": _get("placement/availability-zone"),
    }
    result.update(found)
    if found["instance_type"]:  # 성공한 조회만 캐시 (값은 프로세스 동안 변하지 않는다)
        _imds_cache.update(found)


def _parse_temp_value(text: str) -> int | None:
    """트랩 A(10) — 'N/A'를 0으로 읽지 않는다. 숫자로 못 바꾸면 None."""
    m = re.match(r"\s*(\d+)", text)
    return int(m.group(1)) if m else None


def probe_temp_thresholds() -> dict[str, Any]:
    """10 §2.3 — `nvidia-smi -q -d TEMPERATURE` 에서 임계값을 읽는다. 항목별로 못 읽으면 그 항목만 폴백.

    장치가 보고한 값이 1순위, 표(§2.1)의 폴백은 H100/V100 근거라 T4·A10G의 확정값이 아니다.
    11 §5.3 — 같은 출력의 헤더에서 드라이버가 지원하는 CUDA 버전(driver_cuda_version)도 읽는다.
    성공한 조회만 캐시한다.
    """
    global _temp_threshold_cache
    if _temp_threshold_cache is not None:
        return dict(_temp_threshold_cache)

    values: dict[str, int | None] = {key: None for key in _TEMP_LABELS}
    driver_cuda_version: str | None = None
    queried = False
    try:
        proc = subprocess.run(
            ["nvidia-smi", "-q", "-d", "TEMPERATURE"],
            capture_output=True,
            text=True,
            timeout=10,
            check=True,
        )
        queried = True
        for line in proc.stdout.splitlines():
            if ":" not in line:
                continue
            label, _, raw = line.partition(":")
            label = label.strip()
            if label == "CUDA Version" and driver_cuda_version is None:
                driver_cuda_version = _clean_smi_value(raw)
            for key, expected in _TEMP_LABELS.items():
                if label == expected and values[key] is None:
                    values[key] = _parse_temp_value(raw)
    except Exception:
        pass

    from_device = [k for k in _TEMP_FALLBACKS if values[k] is not None]
    # 13 §2 — 키마다 값의 출처를 남긴다(override 표·CLI guard 검사가 "장치가 보고했는가"를 키 단위로 알아야 한다).
    origin: dict[str, str] = {k: ("device" if k in from_device else "fallback_table") for k in _TEMP_FALLBACKS}
    for key, fallback in _TEMP_FALLBACKS.items():
        if values[key] is None:
            values[key] = fallback
    if len(from_device) == len(_TEMP_FALLBACKS):
        source = "device"
    elif not from_device:
        source = "fallback_table"
    else:
        source = "mixed"

    result: dict[str, Any] = {
        **values,
        "temp_thresholds_source": source,
        "temp_thresholds_origin": origin,
        "driver_cuda_version": driver_cuda_version,
    }
    if queried:
        _temp_threshold_cache = dict(result)
    return result


# --------------------------------------------------------------------------
# 13 §2.2 — GPU 이름별 온도 임계값 표 (장치가 보고하지 않은 값에만 쓴다)
# --------------------------------------------------------------------------

_THERMAL_OVERRIDES_PATH = Path(__file__).resolve().parent / "thermal_overrides.json"


def load_thermal_overrides(path: str | Path | None = None) -> dict[str, dict[str, Any]]:
    """thermal_overrides.json 의 gpus 표. 파일이 없거나 깨졌으면 빈 표(= 지금과 같은 동작)."""
    try:
        with open(path or _THERMAL_OVERRIDES_PATH, encoding="utf-8") as f:
            raw = json.load(f)
    except (OSError, ValueError):
        return {}
    gpus = raw.get("gpus") if isinstance(raw, dict) else None
    return gpus if isinstance(gpus, dict) else {}


def apply_thermal_overrides(env: dict[str, Any], overrides: dict[str, dict[str, Any]] | None = None) -> dict[str, Any]:
    """env 의 임계값 중 **장치가 보고하지 않은 값**을 표로 덮는다. device > override 표 > fallback 표 (13 §2.2).

    트랩 A(13) — GPU 이름은 정확히 같은 문자열만 맞는다(부분 일치 금지: "L4" 가 "NVIDIA L40S" 에 걸리면 안 된다).
    표 항목에 shutdown 이 없으면(깨진 항목) 아무것도 바꾸지 않는다. env 를 제자리에서 고치고 돌려준다.
    """
    table = load_thermal_overrides() if overrides is None else overrides
    entry = table.get(env.get("gpu_name")) if env.get("gpu_name") else None
    origin = dict(env.get("temp_thresholds_origin") or {})
    if not isinstance(entry, dict) or not isinstance(entry.get("gpu_shutdown_temp_c"), int):
        return env
    mapping = {
        "gpu_shutdown_temp_c": entry.get("gpu_shutdown_temp_c"),
        "gpu_slowdown_temp_c": entry.get("gpu_slowdown_temp_c"),
    }
    for key, value in mapping.items():
        if isinstance(value, int) and origin.get(key) != "device":
            env[key] = value
            origin[key] = "override_table"
    env["temp_thresholds_origin"] = origin
    kinds = set(origin.values())
    # 표는 shutdown/slowdown 만 준다(max_operating 은 폴백으로 남는다). 장치 값이 하나도 없으면 표 출처로 부른다.
    if kinds == {"device"}:
        env["temp_thresholds_source"] = "device"
    elif "device" in kinds:
        env["temp_thresholds_source"] = "mixed"
    else:
        env["temp_thresholds_source"] = "override_table"
    return env


_REPO_ROOT = Path(__file__).resolve().parents[1]
_git_cache: dict[str, Any] | None = None


def _probe_git() -> dict[str, Any]:
    """11 §5.3 — 하네스 저장소의 커밋·dirty. git이 없거나 저장소가 아니면(zip으로 올린 Colab 등) 둘 다 None."""
    global _git_cache
    if _git_cache is not None:
        return dict(_git_cache)
    info: dict[str, Any] = {"harness_git_commit": None, "harness_git_dirty": None}
    try:
        commit = subprocess.run(
            ["git", "-C", str(_REPO_ROOT), "rev-parse", "HEAD"],
            capture_output=True, text=True, timeout=5, check=True,
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "--no-optional-locks", "-C", str(_REPO_ROOT), "status", "--porcelain"],
            capture_output=True, text=True, timeout=10, check=True,
        ).stdout.strip()
        info["harness_git_commit"] = commit or None
        info["harness_git_dirty"] = bool(dirty) if commit else None
    except Exception:
        pass
    _git_cache = dict(info)
    return info


def _read_os_name() -> str | None:
    try:
        with open("/etc/os-release", encoding="utf-8") as f:
            for line in f:
                if line.startswith("PRETTY_NAME="):
                    return line.split("=", 1)[1].strip().strip('"')
    except OSError:
        pass
    return None


def _pkg_version(name: str) -> str | None:
    try:
        return __import__(name).__version__
    except Exception:
        return None


def probe_environment() -> dict[str, Any]:
    """어느 항목이 실패해도 예외를 던지지 않는다 — 해당 키는 None으로 남는다 (§6)."""
    result: dict[str, Any] = {
        "torch_version": None,
        "cuda_version": None,
        "cudnn_version": None,
        "driver_version": None,
        "gpu_name": None,
        "gpu_count": None,
        "gpu_memory_total_mb": None,
        "sm_clock_mhz": None,
        "mem_clock_mhz": None,
        "gpu_temperature_c": None,
        "power_draw_w": None,
        "power_limit_w": None,
        "instance_type": None,
        "hostname": None,
        "cpu_model": None,
        "cpu_count": None,
        "loadavg_1m": None,
        "gpu_slowdown_temp_c": None,
        "gpu_max_operating_temp_c": None,
        "gpu_shutdown_temp_c": None,
        "gpu_target_temp_c": None,
        "temp_thresholds_source": None,
        "temp_thresholds_origin": None,
        # 11 §5.3
        "python_version": None,
        "transformers_version": None,
        "numpy_version": None,
        "harness_git_commit": None,
        "harness_git_dirty": None,
        **{key: None for key in _EXTRA_GPU_FIELDS},
        "driver_cuda_version": None,
        "os_kernel": None,
        "os_name": None,
        "ec2_instance_id": None,
        "ec2_ami_id": None,
        "ec2_region": None,
        "ec2_az": None,
        "measured_at": None,
    }

    try:
        result["measured_at"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
    except Exception:
        pass
    try:
        result["hostname"] = socket.gethostname()
    except Exception:
        pass
    try:
        result["cpu_model"] = _read_cpu_model()
    except Exception:
        pass
    try:
        result["cpu_count"] = os.cpu_count()
    except Exception:
        pass
    try:
        result["loadavg_1m"] = os.getloadavg()[0]
    except Exception:
        pass
    try:
        result["torch_version"] = torch.__version__
    except Exception:
        pass
    try:
        result["cuda_version"] = torch.version.cuda
    except Exception:
        pass
    try:
        result["cudnn_version"] = torch.backends.cudnn.version()
    except Exception:
        pass
    try:
        result["python_version"] = platform.python_version()
        result["os_kernel"] = platform.release()
        result["os_name"] = _read_os_name()
    except Exception:
        pass
    result["transformers_version"] = _pkg_version("transformers")
    result["numpy_version"] = np.__version__
    try:
        result.update(_probe_git())
    except Exception:
        pass

    _probe_nvidia_smi(result)
    try:
        result.update(probe_temp_thresholds())
    except Exception:
        pass
    try:
        apply_thermal_overrides(result)  # 13 §2.2 — gpu_name 이 정해진 뒤에만 표를 적용할 수 있다
    except Exception:
        pass
    _probe_ec2_instance_type(result)
    return result


# --------------------------------------------------------------------------
# 11 §5 — 환경 고정 검사
# --------------------------------------------------------------------------

_ENV_PIN_PATH = Path(__file__).resolve().parent / "env_pin.json"


def load_env_pin(path: str | Path | None = None) -> dict[str, Any] | None:
    """env_pin.json 을 읽는다. 파일이 없거나 깨졌으면 None (호출자가 env_pin_missing 을 남긴다)."""
    try:
        with open(path or _ENV_PIN_PATH, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def _torch_cuda_build(env: dict[str, Any]) -> str:
    """실제 torch 의 CUDA 빌드 태그. '2.11.0+cu128' -> 'cu128', CPU 빌드면 'cpu'."""
    version = str(env.get("torch_version") or "")
    if "+" in version:
        return version.split("+", 1)[1]
    cuda = env.get("cuda_version")
    return "cu" + str(cuda).replace(".", "") if cuda else "cpu"


def check_env_pin(env: dict[str, Any], pin: dict[str, Any] | None) -> list[str]:
    """11 §5.2 — pin 과 실제 환경이 다른 항목마다 `env_pin_mismatch:<항목>=<실제>(pin <기대>)` 를 돌려준다.

    pin 값이 None/빈 문자열이거나 '<' 로 시작하는 자리표시자면 그 항목은 고정하지 않은 것으로 보고 건너뛴다.
    """
    if pin is None:
        return ["env_pin_missing"]

    def _pinned(key: str) -> str | None:
        value = pin.get(key)
        if value is None:
            return None
        value = str(value).strip()
        return None if not value or value.startswith("<") else value

    def _base(version: Any) -> str:
        return str(version or "none").split("+", 1)[0]

    mismatches: list[str] = []

    def _compare(item: str, actual: str, expected: str | None) -> None:
        if expected is not None and actual != expected:
            mismatches.append(f"env_pin_mismatch:{item}={actual}(pin {expected})")

    py = str(env.get("python_version") or "none")
    expected_py = _pinned("python")
    if expected_py is not None and not (py == expected_py or py.startswith(expected_py + ".")):
        mismatches.append(f"env_pin_mismatch:python={py}(pin {expected_py})")
    _compare("torch", _base(env.get("torch_version")), _pinned("torch"))
    _compare("torch_cuda_build", _torch_cuda_build(env), _pinned("torch_cuda_build"))
    _compare("transformers", str(env.get("transformers_version") or "none"), _pinned("transformers"))
    _compare("numpy", _base(env.get("numpy_version")), _pinned("numpy"))
    return mismatches


def _smoke_test() -> None:
    if not torch.cuda.is_available():
        print(
            "harness.py smoke test requires a CUDA GPU; none detected. "
            "(--dry-run is run_measure.py's job, not harness.py's — see 00-README §'어디서 실행되는가'.)",
            file=sys.stderr,
        )
        sys.exit(1)

    set_deterministic_measurement_env()

    model = torch.nn.Sequential(*[torch.nn.Linear(2048, 2048) if i % 2 == 0 else torch.nn.ReLU() for i in range(16)])
    model = model.half().eval().to("cuda")
    batch = 8
    inputs = {"input": torch.randn(batch, 2048, dtype=torch.float16)}

    def output_fn(out: torch.Tensor) -> torch.Tensor:
        return out

    # 10 §4.1 순서: 쿨다운 -> B_cold(소프트웨어 예열 포함) -> A(시간 웜업) -> 지속. run_measure와 같은 순서.
    thresholds = probe_temp_thresholds()
    slowdown_c = thresholds["gpu_slowdown_temp_c"]
    guard_c = thresholds["gpu_shutdown_temp_c"] - 5
    idle_c = _read_gpu_temp()  # 스모크는 실행 직후 한 번만 읽는다 (본측정의 T_idle은 run_plan이 5회 중앙값으로 잰다)
    cool = cooldown((idle_c if idle_c is not None else 60) + 5, max_wait_s=30.0)
    cold = measure_cold_burst(
        model, inputs, output_fn, temp_slowdown_c=slowdown_c, thermal_guard_c=guard_c
    )
    single = measure_single_request(model, inputs, output_fn)
    sustained = measure_sustained(
        model, inputs, output_fn, duration_s=40.0, temp_slowdown_c=slowdown_c, thermal_guard_c=guard_c,
        steady_check=True, max_s=60.0,  # 11 §4 — 스모크는 연장을 최대 1번만 (60초 상한)
    )

    a_throughput_rps_wall = batch / (single.median_ms / 1000.0)
    a_throughput_rps_gpu_span = batch / (single.gpu_span_median_ms / 1000.0)
    residual_median_ms = float(np.percentile([s.residual_ms for s in single.samples], 50))

    print("=== A: single-request (sync every iteration) ===")
    print(f"wall     median={single.median_ms:.4f} p90={single.p90_ms:.4f}   <- A의 정의 (09 W1/W3)")
    print(f"gpu_span median={single.gpu_span_median_ms:.4f} p90={single.gpu_span_p90_ms:.4f}")
    print(
        f"host_gap median={single.host_gap_median_ms:.4f} "
        f"({single.host_gap_median_ms / single.median_ms * 100:.1f}% of wall)"
    )
    print(
        f"h2d_median_ms={single.h2d_median_ms:.4f} "
        f"compute_median_ms={single.compute_median_ms:.4f} "
        f"d2h_median_ms={single.d2h_median_ms:.4f}"
    )
    print(f"residual median={residual_median_ms:.4f}  (= wall - 구간 합)")
    print(f"throughput_rps_single={a_throughput_rps_wall:.2f}  (wall 기준)")
    print(f"throughput_rps_single_gpu_span={a_throughput_rps_gpu_span:.2f}  (참고: 구 정의)")
    print(f"min_ms={single.min_ms:.4f} max_ms={single.max_ms:.4f} std_ms={single.std_ms:.4f}")

    print("=== cooldown / B_cold (10) ===")
    print(
        f"cooldown target_c={cool.target_c} start_c={cool.start_c} end_c={cool.end_c} "
        f"waited_s={cool.waited_s:.1f} timed_out={cool.timed_out} warnings={cool.warnings}"
    )
    print(
        f"burst_cold_rps={cold.throughput_rps:.2f} duration_s={cold.duration_s:.2f} iters={cold.iters} "
        f"temp {cold.temp_start_c}->{cold.temp_end_c}C clock {cold.sm_clock_start_mhz}->{cold.sm_clock_end_mhz}MHz "
        f"power_end_w={cold.power_end_w} throttle_reasons_end={cold.throttle_reasons_end}"
    )

    print("=== B/C: sustained (time-based windows, duration_s=20 for the smoke test) ===")
    print(
        f"{'idx':>3} {'elapsed_s':>10} {'iters':>6} {'throughput_rps':>15} {'sm_clock_mhz':>13} "
        f"{'gpu_temp_c':>10} {'power_w':>8} throttle_reasons"
    )
    for w in sustained.windows:
        print(
            f"{w.index:>3} {w.elapsed_s:>10.2f} {w.iters:>6} "
            f"{w.throughput_rps:>15.2f} {str(w.sm_clock_mhz):>13} {str(w.gpu_temp_c):>10} "
            f"{str(w.power_draw_w):>8} {w.throttle_reasons}"
        )
    print(f"burst_throughput_rps={sustained.burst_throughput_rps:.2f}")
    print(f"steady_throughput_rps={sustained.steady_throughput_rps:.2f}")
    print(f"throttle_ratio={sustained.throttle_ratio:.4f}")
    print(f"total_iters={sustained.total_iters} total_duration_s={sustained.total_duration_s:.2f}")
    print(f"tail_cv={sustained.tail_cv:.4f} (tail_min_rps={sustained.tail_min_rps:.2f} tail_max_rps={sustained.tail_max_rps:.2f})")
    print(f"clock_range_mhz={sustained.clock_range_mhz}")
    print(
        f"power_max_w={sustained.power_max_w} temp_max_c={sustained.temp_max_c} "
        f"throttle_flags={sustained.throttle_flags} warnings={sustained.warnings}"
    )
    print(f"steady_check={sustained.steady_check}  (11 §4: 기울기 |slope| <= 1%/분 이면 passed)")
    if cold.throughput_rps > 0:
        print(f"throttle_ratio_cold={sustained.steady_throughput_rps / cold.throughput_rps:.4f}")

    print("=== probe_environment() ===")
    for key, value in probe_environment().items():
        print(f"{key}={value}")


if __name__ == "__main__":
    _smoke_test()
