"""처리량 분석 (명령서 06, 13). 예측기 없이 완결된다 — `eager_runtime` 을 import하지 않는다 (D4/§1 OUT).

기본 지표는 throughput_rps_steady(C) 다. A(단일)/B(버스트)는 참고 열로만 싣는다 (A1/T1/D7).

14-B — 2라운드(schema v7) 곡선은 대표 조건 한 점만 C 를 재므로 곡선 전체를 A(`throughput_rps_single`)로 그리고(`_basis == "single"`),
SLO 판정 지연은 측정 5회의 최대값을 쓴다. 1라운드 행은 예전 그대로다. 2라운드 전용 리포트(SLO 단계·비용·OOM 지도 등)는 `analysis/round2.py` 가
만들고, `--slo-per-token-ms`/`--slo-ms` 를 줬을 때만 새 파일을 쓴다.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from analysis import round2
from analysis import selection as selection
from common import results_io

_DEFAULT_SATURATION_THRESHOLD = 0.10

# 13 §3·§4 — 아래 세 값은 모두 **임의로 정한 값**이다 (M3, J5 와 같은 규율). 통계적으로 도출하지 않았다.
_CLOCK_RATIO_WARN = 0.85  # 지속 측정 최저 SM 클럭 ÷ 최대 SM 클럭 이 이 아래면 "클럭 하락" 증거
_TEMP_MARGIN_C = 8  # 지속 측정 최고 온도 ≥ slowdown 임계값 − 8℃ 면 "고온" 증거 (harness 의 thermal_warm_zone 과 같은 8)
_TIE_TOLERANCE = 0.02  # 최적 배치: 최대 처리량의 2% 이내면 동률로 보고 작은 배치를 고른다

# 13 후속 — 아래 값도 **임의로 정한 값이다 (M3)**. 통계적으로 도출하지 않았다.
_DECLINE_THRESHOLD = -0.02  # 증가율 < −2% 이면 "▼ 하락". −2%~0% 는 빈칸(별도 문구 없음)


def _is_decline(g: float | None) -> bool:
    return g is not None and g < _DECLINE_THRESHOLD


def _annotate_basis(rows: list[dict[str, Any]]) -> None:
    """14-B §3.1 — 곡선(인스턴스 × 모델 × params)마다 기준을 정해 행에 `_basis`·`_rps`·`_lat`·`_lat_kind` 를 붙인다.

    1라운드 행(v6 이하)은 언제나 기준 `steady`(C)이고 `_rps == throughput_rps_steady`, `_lat == latency_p90_ms` 라 기존 출력은 그대로다.
    v7 행 중 대표 조건이 아닌 행(`sustained_measured == False`)이 있는 곡선은 `single`(A) 이고 지연은 `latency_max_ms`.
    """
    groups: dict[tuple, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        groups[(r.get("target_instance"), r.get("model"), r.get("workload_type"), results_io.params_key(r.get("params")))].append(r)
    for grp in groups.values():
        basis = results_io.curve_basis(grp)
        for r in grp:
            kind, lat = results_io.slo_latency(r)
            r["_basis"] = basis
            r["_rps"] = results_io.curve_rps(r, basis)
            r["_lat"] = lat
            r["_lat_kind"] = kind


def _rps_of(r: dict[str, Any]) -> float | None:
    v = r["_rps"] if "_rps" in r else r.get("throughput_rps_steady")
    return v if isinstance(v, (int, float)) else None  # 원래 값 그대로 (int 도 int — 1라운드 CSV 가 바뀌지 않게)


def _lat_of(r: dict[str, Any]) -> float | None:
    return r["_lat"] if "_lat" in r else r.get("latency_p90_ms")


def _is_single(r: dict[str, Any]) -> bool:
    return r.get("_basis") == "single"


def _lat_name(rows: list[dict[str, Any]]) -> str:
    """SLO 판정 지연의 이름: 2라운드 = max, 1라운드 = p90."""
    return "max" if any(r.get("_lat_kind") == "max" for r in rows) else "p90"


_P90_NOTE = (
    "p90 은 배치 하나의 처리 지연(A)이다. 요청이 줄을 서서 기다리는 시간은 포함하지 않는다 — "
    "그건 명령서 14(C)의 몫이다."
)


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="배치별 처리량 곡선·포화점·처리량당 비용·SLO 대수 산정")
    p.add_argument(
        "--results",
        required=True,
        nargs="+",
        help="03의 jsonl. 여러 인스턴스를 한 번에 넘길 수 있다. 각 항목은 glob 패턴 허용",
    )
    p.add_argument(
        "--prices",
        default=None,
        help='{"g4dn.xlarge": {"usd_per_hour": 0.526, "region": "us-east-1"}, ...}. '
        "없으면 비용 섹션 생략",
    )
    p.add_argument("--slo-throughput-rps", type=float, default=None)
    p.add_argument("--hours-per-month", type=float, default=730.0)
    p.add_argument(
        "--slo-p90-ms",
        type=float,
        default=None,
        help="배치 하나의 처리 지연 p90 한도(ms). 주면 §8 최적 배치가 이 안의 배치만 고른다 (13 §4). 없으면 지연 조건 없음",
    )
    p.add_argument(
        "--vram-requirements",
        default=None,
        help='VRAM 담당 예측값 json: {"entries": [{"model","params","batch_size","dtype","required_vram_gb","gpu_name"|null}]}. '
        "있으면 GPU 메모리를 넘는 배치를 최적 배치에서 뺀다 (13 §4.1)",
    )
    p.add_argument(
        "--slo-per-token-ms",
        default=None,
        help="14-B §3.3: generate 의 출력 토큰당 지연 한도들(ms), 예: 25,50,100. 조건의 한도 = 값 × max_new_tokens. 주면 2라운드 리포트"
        "(best_batch_summary_r2·slo_sweep·oom_map·representative_ca)를 만든다. 기존 --slo-p90-ms 와 별개다",
    )
    p.add_argument(
        "--slo-ms",
        default=None,
        help="14-B §3.3: 이미지(forward) 2라운드 조건의 지연 한도들(ms), 예: 50,100. 판정 값은 측정 5회의 최대값",
    )
    p.add_argument("--saturation-threshold", type=float, default=_DEFAULT_SATURATION_THRESHOLD)
    p.add_argument("--allow-synthetic", action="store_true", help="합성 입력 허용 (테스트 전용, 트랩 G)")
    p.add_argument("--out-dir", default=None, help="기본값: results_io.default_out_dir() (08 §11 E5)")
    return p.parse_args(argv)


def _fatal(message: str) -> None:
    print(f"analyze.py: {message}", file=sys.stderr)
    sys.exit(1)


# --------------------------------------------------------------------------
# 조건별 그룹핑 (트랩 D) — jsonl 로드/중복 제거는 results_io로 옮겼다 (08 §5.1)
# --------------------------------------------------------------------------


def _condition_key(row: dict[str, Any]) -> tuple:
    """트랩 D — (model, workload_type, params) 가 같은 행끼리만 한 곡선에 묶는다."""
    return (row.get("model"), row.get("workload_type"), results_io.params_key(row.get("params")))


def _slugify(*parts: str) -> str:
    text = "_".join(str(p) for p in parts if p)
    text = re.sub(r"[^A-Za-z0-9._-]+", "-", text).strip("-")
    return text or "unknown"


# --------------------------------------------------------------------------
# 포화점 판정 (§5, 트랩 B)
# --------------------------------------------------------------------------


def _ok_points(rows: list[dict[str, Any]]) -> list[tuple[int, float]]:
    pts = []
    for r in rows:
        if r.get("status") == "ok" and _rps_of(r) is not None:
            pts.append((r["batch_size"], float(_rps_of(r))))
    return sorted(pts, key=lambda x: x[0])


def _growth_rates(ok_points: list[tuple[int, float]]) -> dict[int, float]:
    """배치 배수로 정규화한 증가율 (§5 식, 트랩 B) — 배치를 2배로 키웠을 때 처리량이 몇 % 늘었는가."""
    growth: dict[int, float] = {}
    for (b_prev, r_prev), (b_cur, r_cur) in zip(ok_points, ok_points[1:]):
        if b_prev <= 0 or r_prev <= 0 or b_cur <= b_prev:
            continue
        batch_multiple_minus_1 = (b_cur / b_prev) - 1.0
        if batch_multiple_minus_1 <= 0:
            continue
        raw_growth = (r_cur - r_prev) / r_prev
        growth[b_cur] = raw_growth / batch_multiple_minus_1
    return growth


def _find_saturation(
    ok_points: list[tuple[int, float]], growth: dict[int, float], threshold: float
) -> tuple[int | None, str | None]:
    if len(ok_points) < 3:
        return None, "데이터가 3개 미만이라 포화점을 판정할 수 없다 — 배치를 더 재야 한다"
    for batch, _rps in ok_points[1:]:
        g = growth.get(batch)
        if g is not None and g < threshold:
            return batch, None
    return None, (
        f"마지막 측정 배치({ok_points[-1][0]})까지 증가율이 임계값({threshold * 100:.0f}%) "
        "위였다 — 더 큰 배치를 재야 확정된다 (마지막 배치를 포화점이라 부르지 않는다, §5)"
    )


# --------------------------------------------------------------------------
# 가격 파일 (트랩 F)
# --------------------------------------------------------------------------


def _load_prices(path: str | None) -> dict[str, dict[str, Any]]:
    if not path:
        return {}
    with open(path, encoding="utf-8") as f:
        raw = json.load(f)
    prices: dict[str, dict[str, Any]] = {}
    for instance, entry in raw.items():
        if isinstance(entry, dict) and "usd_per_hour" in entry and entry["usd_per_hour"] is None:
            continue  # 14-B §3.5 — 값이 null 이면 "가격 없음" (0원으로 취급하지 않는다, 트랩 E). 경고 없이 비용 열만 비운다
        if not isinstance(entry, dict) or "region" not in entry or "usd_per_hour" not in entry:
            print(
                f"경고: --prices의 {instance!r} 항목에 region 또는 usd_per_hour가 없어 "
                "받지 않습니다 (트랩 F)",
                file=sys.stderr,
            )
            continue
        prices[instance] = entry
    return prices


# --------------------------------------------------------------------------
# 04 예측값 재사용 (§6.6) — 예측기를 직접 부르지 않는다, 파일만 읽는다
# --------------------------------------------------------------------------


def _pred_key(entry: dict[str, Any]) -> tuple:
    return (
        entry.get("model"),
        entry.get("workload_type"),
        entry.get("batch_size"),
        results_io.params_key(entry.get("params")),
    )


def _load_predictions_for_instance(out_dir: Path, instance: str) -> dict[tuple, dict[str, Any]]:
    path = out_dir / f"predictions_{instance}.json"
    if not path.is_file():
        return {}
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    table = {}
    for entry in data.get("entries", []):
        pred = entry.get("prediction") or {}
        if pred.get("status") != "ok":
            continue
        table[_pred_key(entry)] = pred
    return table


# --------------------------------------------------------------------------
# 그래프 (§6.2, §6.3)
# --------------------------------------------------------------------------


def _plot_throughput_curve(
    path: Path,
    title: str,
    instance_rows: dict[str, list[dict[str, Any]]],
    saturation_by_instance: dict[str, int | None],
) -> None:
    fig, ax = plt.subplots(figsize=(7, 5))
    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]

    for i, (instance, rows) in enumerate(sorted(instance_rows.items())):
        color = colors[i % len(colors)]
        rows_sorted = sorted(rows, key=lambda r: r["batch_size"])
        batches = [r["batch_size"] for r in rows_sorted]
        # 트랩 A — oom/error 행은 y를 NaN으로 둬 선을 끊되, x축에서 사라지게 하지 않는다.
        ys = [
            float(_rps_of(r))
            if r.get("status") == "ok" and _rps_of(r) is not None
            else math.nan
            for r in rows_sorted
        ]
        ax.plot(batches, ys, marker="o", label=instance, color=color)

        sat_batch = saturation_by_instance.get(instance)
        if sat_batch is not None:
            sat_row = next((r for r in rows_sorted if r["batch_size"] == sat_batch), None)
            if sat_row is not None and _rps_of(sat_row) is not None:
                ax.scatter(
                    [sat_batch],
                    [float(_rps_of(sat_row))],
                    marker="*",
                    s=220,
                    color=color,
                    zorder=5,
                    edgecolors="black",
                )

        for r in rows_sorted:
            if r.get("status") in ("oom", "skipped_oom"):
                ax.axvline(x=r["batch_size"], linestyle=":", color=color, alpha=0.5)
                ax.annotate(
                    "OOM",
                    xy=(r["batch_size"], 1.0),
                    xycoords=("data", "axes fraction"),
                    color=color,
                    rotation=90,
                    va="top",
                    ha="right",
                    fontsize=8,
                )

    if len(set(b for rows in instance_rows.values() for b in [r["batch_size"] for r in rows])) > 1:
        ax.set_xscale("log", base=2)
    ax.set_xlabel("batch_size")
    if any(_is_single(r) for rows in instance_rows.values() for r in rows):
        ax.set_ylabel("throughput_rps_single (A, 단일 요청 5회 중앙값)")  # 14-B — 2라운드 곡선은 A
    else:
        ax.set_ylabel("throughput_rps_steady (C, sustained)")
    ax.set_title(title)
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def _plot_throttle_curves(path: Path, title: str, instance_rows: dict[str, list[dict[str, Any]]]) -> Path | None:
    plottable = {
        instance: [r for r in rows if r.get("status") == "ok" and r.get("sustained_windows")]
        for instance, rows in instance_rows.items()
    }
    plottable = {k: v for k, v in plottable.items() if v}
    if not plottable:
        return None

    n = len(plottable)
    fig, axes = plt.subplots(n, 1, figsize=(8, 4 * n), squeeze=False)
    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]

    for row_i, (instance, rows) in enumerate(sorted(plottable.items())):
        ax = axes[row_i][0]
        ax_temp = ax.twinx()
        for i, r in enumerate(sorted(rows, key=lambda r: r["batch_size"])):
            color = colors[i % len(colors)]
            windows = r["sustained_windows"]
            xs = [w["elapsed_s"] for w in windows]
            ys = [w["throughput_rps"] for w in windows]
            ax.plot(xs, ys, marker=".", color=color, label=f"batch={r['batch_size']}")
            temps = [w.get("gpu_temp_c") for w in windows]
            if any(t is not None for t in temps):
                ax_temp.plot(xs, temps, linestyle="--", color=color, alpha=0.4)
        ax.set_xlabel("elapsed_s")
        ax.set_ylabel("throughput_rps (per window)")
        ax_temp.set_ylabel("gpu_temp_c (dashed, right axis)")
        ax.set_title(f"{title} — {instance}")
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


# --------------------------------------------------------------------------
# 13 §3 — 지속 측정 중 증거 (온도·클럭·전력·플래그). 반복 중 최악값을 쓴다 (트랩 E)
# --------------------------------------------------------------------------


def _group_evidence(group_rows: list[dict[str, Any]]) -> dict[str, Any]:
    """같은 (조인 키, run_id) 의 반복 행들에서 최악값: 최고 온도, 최저 클럭, 최대 전력, 플래그 합집합."""
    ok = [r for r in group_rows if r.get("status") == "ok"] or list(group_rows)

    def _vals(key: str) -> list[float]:
        return [r[key] for r in ok if isinstance(r.get(key), (int, float))]

    temps, clocks, powers = _vals("sustained_temp_max_c"), _vals("sustained_clock_min_mhz"), _vals("sustained_power_max_w")
    flag_lists = [r.get("sustained_throttle_flags") for r in ok if isinstance(r.get("sustained_throttle_flags"), list)]
    # 14-B §3.1 — 2라운드는 지속 측정이 대표 조건에만 있다. 없으면 측정 호출마다 남긴 `call_gpu_metrics` 의 최악값을 쓴다.
    if not (temps or clocks or powers or flag_lists):
        for r in ok:
            for call in r.get("call_gpu_metrics") or []:
                if isinstance(call.get("gpu_temp_c"), (int, float)):
                    temps.append(call["gpu_temp_c"])
                if isinstance(call.get("sm_clock_mhz"), (int, float)):
                    clocks.append(call["sm_clock_mhz"])
                if isinstance(call.get("power_draw_w"), (int, float)):
                    powers.append(call["power_draw_w"])
                reasons = call.get("throttle_reasons")
                if isinstance(reasons, dict) and isinstance(reasons.get("flags"), list):
                    flag_lists.append(reasons["flags"])
    return {
        "n": len(ok),
        "temp_max_c": max(temps) if temps else None,
        "clock_min_mhz": min(clocks) if clocks else None,
        "power_max_w": max(powers) if powers else None,
        "throttle_flags": sorted({f for fl in flag_lists for f in fl}) if flag_lists else None,
    }


def _attach_evidence(deduped: list[dict[str, Any]], raw_rows: list[dict[str, Any]]) -> None:
    """dedupe 된(반복을 중앙값으로 묶은) 행은 첫 ok 반복의 온도·클럭만 갖는다. 같은 run 의 원 행들에서 최악값을 다시 모은다.

    results_io 를 고치지 않으려고 여기서 한다 (13 §1 IN). run_id 가 없는 행(v3 이하)은 그 행 자신이 전부다.
    """
    by_run: dict[tuple, list[dict[str, Any]]] = defaultdict(list)
    for r in raw_rows:
        if r.get("run_id") is not None:
            by_run[(results_io.join_key(r), r["run_id"])].append(r)
    for d in deduped:
        group = by_run.get((results_io.join_key(d), d.get("run_id"))) if d.get("run_id") is not None else None
        d["_evidence"] = _group_evidence(group or [d])


def _row_evidence(row: dict[str, Any]) -> dict[str, Any]:
    """행 하나의 증거 + 파생값. clocks_max_sm_mhz / power_limit_w 가 없으면 비율은 None (트랩 D — 0 으로 나누지 않는다)."""
    ev = dict(row.get("_evidence") or _group_evidence([row]))
    env = row.get("env") or {}
    clocks_max = env.get("clocks_max_sm_mhz")
    power_limit = env.get("power_limit_w")
    ev["clock_ratio"] = (
        ev["clock_min_mhz"] / clocks_max
        if ev.get("clock_min_mhz") is not None and isinstance(clocks_max, (int, float)) and clocks_max > 0
        else None
    )
    ev["power_ratio"] = (
        ev["power_max_w"] / power_limit
        if ev.get("power_max_w") is not None and isinstance(power_limit, (int, float)) and power_limit > 0
        else None
    )
    ev["slowdown_c"] = env.get("gpu_slowdown_temp_c")
    ev["slowdown_source"] = env.get("temp_thresholds_source")
    return ev


def _has_any_evidence(ev: dict[str, Any]) -> bool:
    return any(ev.get(k) is not None for k in ("temp_max_c", "clock_min_mhz", "power_max_w", "throttle_flags"))


def _decline_reasons(ev: dict[str, Any]) -> tuple[list[str], bool]:
    """하락 배치에서 (함께 관찰된 증거 목록, 판정 가능한 증거가 하나라도 있었는가). 13 §3.1-2."""
    reasons: list[str] = []
    evaluable = False
    if ev.get("throttle_flags") is not None:
        evaluable = True
        if ev["throttle_flags"]:
            reasons.append("플래그 " + ",".join(ev["throttle_flags"]))
    if ev.get("clock_ratio") is not None:
        evaluable = True
        if ev["clock_ratio"] < _CLOCK_RATIO_WARN:
            reasons.append(f"클럭 비율 {ev['clock_ratio']:.2f} < {_CLOCK_RATIO_WARN}")
    if ev.get("temp_max_c") is not None and isinstance(ev.get("slowdown_c"), (int, float)):
        evaluable = True
        if ev["temp_max_c"] >= ev["slowdown_c"] - _TEMP_MARGIN_C:
            reasons.append(f"최고 온도 {ev['temp_max_c']:g}℃ ≥ slowdown−{_TEMP_MARGIN_C}={ev['slowdown_c'] - _TEMP_MARGIN_C:g}℃")
    return reasons, evaluable


def _evidence_block(
    rows: list[dict[str, Any]], growth: dict[int, float], sat_batch: int | None
) -> list[str]:
    """13 §3.1-2 — 지속 측정 중 증거 표 + 관찰 문장. 관찰만 쓰고 원인을 단정하지 않는다."""
    ok_rows = sorted((r for r in rows if r.get("status") == "ok"), key=lambda r: r["batch_size"])
    evs = {r["batch_size"]: _row_evidence(r) for r in ok_rows}
    has_ev = any(_has_any_evidence(ev) for ev in evs.values())
    # 지속 측정 증거가 없는 옛 행(v3 이하)은 조건 시작 온도(env.gpu_temperature_c)만 있다 — 예전 문장을 그대로 쓴다.
    start_temps = [
        (r["batch_size"], (r.get("env") or {}).get("gpu_temperature_c"))
        for r in sorted(rows, key=lambda r: r["batch_size"])
        if (r.get("env") or {}).get("gpu_temperature_c") is not None
    ]
    if not has_ev and not start_temps:
        return ["온도 데이터 없음(dry-run 또는 env 프로브 실패) — 포화/스로틀링 구분 불가."]

    out: list[str] = []
    if has_ev:
        out += [
            "",
            "지속 측정 중 증거 (트랩 E: 반복 중 **최악값** — 최고 온도, 최저 SM 클럭, 최대 전력, 플래그 합집합):",
            "",
            "| batch | 최고 온도(℃) | SM 클럭 최소(MHz) | clock_ratio | 전력 최대/한도 | 플래그 |",
            "|---|---|---|---|---|---|",
        ]
    for r in (ok_rows if has_ev else []):
        ev = evs[r["batch_size"]]
        flags = ev["throttle_flags"]
        out.append(
            "| {b} | {t} | {c} | {cr} | {pr} | {fl} |".format(
                b=r["batch_size"],
                t=_fmt(ev["temp_max_c"], 0),
                c=_fmt(ev["clock_min_mhz"], 0),
                cr=_fmt(ev["clock_ratio"], 2) if ev["clock_ratio"] is not None else "판정 불가",
                pr=_fmt(ev["power_ratio"], 2),
                fl=("—" if flags is None else (", ".join(flags) if flags else "없음")),
            )
        )
    if has_ev:
        out.extend(_evidence_footnotes(evs))

    declines = sorted(b for b, g in growth.items() if _is_decline(g) and b in evs)
    if declines:
        out.extend(_decline_sentences(declines, evs))
        return out

    temps = [(b, ev["temp_max_c"]) for b, ev in sorted(evs.items()) if ev["temp_max_c"] is not None]
    label = "지속 측정 최고 온도"
    if temps:
        out.append("")
    else:
        temps, label = start_temps, "시작 온도"  # 옛 행: 예전 출력과 같게(빈 줄 없음)
    if not temps:
        out.append("")
        out.append("온도 데이터 없음 — 포화/스로틀링 구분 불가.")
        return out
    out.append(f"온도 이력(트랩 E, batch→{label}): " + ", ".join(f"{b}→{t:g}℃" for b, t in temps))
    first_t, last_t = temps[0][1], temps[-1][1]
    if last_t - first_t >= 15:
        what = "지속 측정 최고 온도가 " if label != "시작 온도" else "온도가 "
        out.append(
            f"→ {what}{first_t:g}℃에서 {last_t:g}℃로 크게 올라, 곡선이 꺾인 것이 "
            "**포화 때문인지 스로틀링 때문인지 이 데이터만으로는 구분되지 않는다.**"
        )
    else:
        out.append("→ 온도 상승이 크지 않아, 곡선이 꺾였다면 포화로 보는 게 타당하다.")
    return out


def _evidence_footnotes(evs: dict[int, dict[str, Any]]) -> list[str]:
    out = [""]
    out.append(
        f"(`clock_ratio < {_CLOCK_RATIO_WARN}` 와 `최고 온도 ≥ slowdown − {_TEMP_MARGIN_C}℃` 는 **임의로 정한 값이다 (M3)** — "
        "통계적으로 도출하지 않았다. 처리량이 오르는 배치에서는 플래그·클럭 하락이 있어도 아무 경고도 붙이지 않는다 (트랩 B).)"
    )
    sample_ev = next(iter(evs.values()))
    if sample_ev.get("slowdown_c") is not None and sample_ev.get("slowdown_source") not in (None, "device"):
        out.append(
            f"(slowdown 임계값 {sample_ev['slowdown_c']}℃ 의 출처는 `{sample_ev['slowdown_source']}` — 장치가 보고한 값이 아니다.)"
        )
    return out


def _decline_sentences(declines: list[int], evs: dict[int, dict[str, Any]]) -> list[str]:
    """하락 배치마다 증거를 나눠 관찰만 쓴다 (13 §3.1-2). 원인을 단정하지 않는다."""
    out: list[str] = []
    with_ev: list[str] = []
    without_ev: list[str] = []
    unknown: list[str] = []
    for b in declines:
        reasons, evaluable = _decline_reasons(evs[b])
        if reasons:
            with_ev.append(f"batch={b} ({'; '.join(reasons)})")
        elif evaluable:
            without_ev.append(f"batch={b}")
        else:
            unknown.append(f"batch={b}")
    if with_ev:
        out.append("")
        out.append(
            "→ 처리량 하락 구간 " + ", ".join(with_ev) + "에서 전력 제한/클럭 하락/고온이 함께 관찰됐다 — "
            "**포화가 아니라 하락이다. 원인을 하나로 단정할 수 없다.**"
        )
    if without_ev:
        out.append("")
        out.append(
            "→ 증거 없이 하락했다 (" + ", ".join(without_ev) + ") — 측정 잡음·순서 효과를 의심한다 "
            "(`--batch-order desc` 로 재확인 권장)."
        )
    if unknown:
        out.append("")
        out.append(
            "→ 하락했지만 (" + ", ".join(unknown) + ") 판정에 쓸 증거가 없다 — 플래그 없음, clock_ratio 판정 불가"
            "(clocks_max_sm_mhz 또는 클럭 없음), slowdown 임계값 없음 (트랩 D). 원인은 이 데이터로 알 수 없다."
        )
    return out


# --------------------------------------------------------------------------
# 13 §4 — 지연 SLO·VRAM 안에서 최적 배치 (E)
# --------------------------------------------------------------------------


def _load_vram_requirements(path: str | None) -> dict[tuple, list[tuple[str | None, float]]]:
    """(model, params_key, batch_size, dtype|None) -> [(gpu_name|None, required_vram_gb)]. 없으면 빈 표."""
    if not path:
        return {}
    with open(path, encoding="utf-8") as f:
        raw = json.load(f)
    table: dict[tuple, list[tuple[str | None, float]]] = defaultdict(list)
    for i, e in enumerate(raw.get("entries", []) if isinstance(raw, dict) else []):
        gb = e.get("required_vram_gb")
        if not isinstance(gb, (int, float)) or e.get("model") is None or e.get("batch_size") is None:
            print(f"경고: --vram-requirements 의 entries[{i}] 에 model/batch_size/required_vram_gb 가 없어 받지 않습니다", file=sys.stderr)
            continue
        table[(e["model"], results_io.params_key(e.get("params")), int(e["batch_size"]), e.get("dtype"))].append(
            (e.get("gpu_name"), float(gb))
        )
    return dict(table)


def _vram_lookup(
    table: dict[tuple, list[tuple[str | None, float]]],
    model: str,
    params_json: str,
    batch: int,
    dtype: str | None,
    gpu_name: str | None,
) -> float | None:
    """GPU 를 지정한 항목이 있으면 그것, 없으면 gpu_name=null 항목. 같은 급이 여럿이면 큰 값(보수적)."""
    cands: list[tuple[str | None, float]] = []
    for want_dtype in (dtype, None):
        cands.extend(table.get((model, params_json, batch, want_dtype), []))
    specific = [gb for g, gb in cands if g is not None and g == gpu_name]
    generic = [gb for g, gb in cands if g is None]
    pool = specific or generic
    return max(pool) if pool else None


def _select_best_batch(
    model: str,
    params_json: str,
    rows: list[dict[str, Any]],
    slo_p90_ms: float | None,
    vram_table: dict[tuple, list[tuple[str | None, float]]],
) -> dict[str, Any]:
    """13 §4.2 — 후보(ok·C 있음) → p90 ≤ SLO → VRAM ≤ GPU 메모리 → C 최대, 2% 이내면 작은 배치."""
    cands = sorted(
        (r for r in rows if r.get("status") == "ok" and _rps_of(r) is not None),
        key=lambda r: r["batch_size"],
    )
    lat_name = _lat_name(cands)  # 1라운드 = p90, 2라운드 = max (14-B 트랩 B)
    total_gb = None
    for r in cands:
        mem_mb = (r.get("env") or {}).get("gpu_memory_total_mb")
        if isinstance(mem_mb, (int, float)):
            total_gb = mem_mb / 1024.0
            break
    gpu_name = next(((r.get("env") or {}).get("gpu_name") for r in cands if (r.get("env") or {}).get("gpu_name")), None)

    kept: list[dict[str, Any]] = []
    excluded: list[tuple[int, str]] = []
    vram_state: dict[int, str] = {}
    for r in cands:
        b = r["batch_size"]
        p90 = _lat_of(r)
        if slo_p90_ms is not None and (p90 is None or p90 > slo_p90_ms):
            excluded.append((b, f"{lat_name} {_fmt(p90)}ms > {slo_p90_ms:g}ms" if p90 is not None else f"{lat_name} 없음"))
            continue
        if vram_table:
            need = _vram_lookup(vram_table, model, params_json, b, r.get("dtype"), gpu_name)
            if need is None:
                vram_state[b] = "VRAM 미확인"
            elif total_gb is None:
                vram_state[b] = "VRAM 미확인"
            elif need > total_gb:
                excluded.append((b, f"VRAM {need:g}GB > GPU {total_gb:.1f}GiB"))
                continue
            else:
                vram_state[b] = f"OK ({need:g}GB ≤ {total_gb:.1f}GiB)"
        else:
            vram_state[b] = "—"
        kept.append(r)

    result: dict[str, Any] = {
        "best": None,
        "vram": "—",
        "excluded": excluded,
        "message": None,
        "n_candidates": len(cands),
        "gpu_total_gib": total_gb,
    }
    if kept:
        top = max(_rps_of(r) for r in kept)
        near = [r for r in kept if _rps_of(r) >= top * (1.0 - _TIE_TOLERANCE)]
        best = min(near, key=lambda r: r["batch_size"])
        result["best"] = best
        result["vram"] = vram_state.get(best["batch_size"], "—")
        result["tie_note"] = (
            f"최대 처리량 batch={max(kept, key=lambda r: _rps_of(r))['batch_size']} 와 "
            f"{_TIE_TOLERANCE * 100:.0f}% 이내라 작은 배치를 골랐다"
            if _rps_of(best) < top
            else None
        )
        return result

    if not cands:
        result["message"] = "처리량(C)을 잰 ok 배치가 없다"
    else:
        smallest = min(cands, key=lambda r: _lat_of(r) if _lat_of(r) is not None else math.inf)
        which = []
        if slo_p90_ms is not None and any(lat_name in why for _b, why in excluded):
            which.append(f"SLO({lat_name} ≤ {slo_p90_ms:g}ms)")
        if any("VRAM" in why for _b, why in excluded):
            which.append("VRAM")
        result["message"] = (
            f"{' / '.join(which) or '조건'}를 만족하는 배치 없음 — 가장 작은 {lat_name} = "
            f"{_fmt(_lat_of(smallest))}ms (batch={smallest['batch_size']})"
        )
    return result


def _model_label(model: str, params: dict[str, Any]) -> str:
    """compare 와 같은 표기: 입력 길이 같은 params 가 있으면 `model [seq_len=64]` (13 §6-7)."""
    if not params:
        return str(model)
    return f"{model} [" + ", ".join(f"{k}={params[k]}" for k in sorted(params)) + "]"


def _best_batch_section(
    model: str,
    params_json: str,
    by_instance: dict[str, list[dict[str, Any]]],
    args: argparse.Namespace,
    prices: dict[str, dict[str, Any]],
    vram_table: dict[tuple, list[tuple[str | None, float]]],
) -> tuple[list[str], dict[str, dict[str, Any]]]:
    """조건 md 의 `## 8. 최적 배치 (지연 SLO)` 와, 요약 파일용 인스턴스별 결과."""
    md = ["## 8. 최적 배치 (지연 SLO)", ""]
    md.append(
        f"조건: p90 ≤ {args.slo_p90_ms:g}ms" if args.slo_p90_ms is not None else "조건: 지연 조건 없음 (`--slo-p90-ms` 미지정)"
    )
    md.append(
        "VRAM 필터: " + ("`--vram-requirements` 적용 (없는 배치는 'VRAM 미확인'으로 남긴다)" if vram_table else "없음")
    )
    md.append(
        f"선택 규칙: 후보 중 rps(지속) 최대. 차이가 **{_TIE_TOLERANCE * 100:.0f}% 이내**면 작은 배치 "
        "(이 2% 는 **임의로 정한 값이다 (M3)**)."
    )
    md.append("")

    results: dict[str, dict[str, Any]] = {}
    for instance in sorted(by_instance):
        sel = _select_best_batch(model, params_json, by_instance[instance], args.slo_p90_ms, vram_table)
        price_entry = prices.get(instance)
        best = sel["best"]
        if best is not None and price_entry is not None and float(price_entry["usd_per_hour"]) > 0:
            sel["rps_per_dollar"] = _rps_of(best) / float(price_entry["usd_per_hour"])
        else:
            sel["rps_per_dollar"] = None
        if best is not None and args.slo_throughput_rps is not None and _rps_of(best) > 0:
            sel["n_instances"] = math.ceil(args.slo_throughput_rps / _rps_of(best))
            sel["monthly"] = (
                sel["n_instances"] * float(price_entry["usd_per_hour"]) * args.hours_per_month if price_entry else None
            )
        else:
            sel["n_instances"] = sel["monthly"] = None
        results[instance] = sel

    show_price = bool(prices) and any(r["rps_per_dollar"] is not None for r in results.values())
    show_slo = args.slo_throughput_rps is not None
    all_rows = [r for rows in by_instance.values() for r in rows]
    single = any(_is_single(r) for r in all_rows)
    header = ["인스턴스", "최적 배치", "rps(A, 단일)" if single else "rps(지속)", f"{_lat_name(all_rows)} 지연(ms)", "VRAM"]
    if show_price:
        header.append("rps per $/h")
    if show_slo:
        header += ["필요 대수", "월 비용"]
    header.append("제외된 배치 / 비고")
    md.append("| " + " | ".join(header) + " |")
    md.append("|" + "---|" * len(header))
    for instance in sorted(results):
        sel = results[instance]
        best = sel["best"]
        notes = [f"b{b}: {why}" for b, why in sel["excluded"]]
        if sel.get("tie_note"):
            notes.append(sel["tie_note"])
        if best is None:
            cells = [instance, "**없음**", "—", "—", "—"]
            notes.insert(0, sel["message"] or "")
        else:
            cells = [
                instance,
                f"**{best['batch_size']}**",
                _fmt(_rps_of(best)),
                _fmt(_lat_of(best)),
                sel["vram"],
            ]
        if show_price:
            cells.append(_fmt(sel["rps_per_dollar"]))
        if show_slo:
            cells += [
                str(sel["n_instances"]) if sel["n_instances"] is not None else "—",
                _fmt(sel["monthly"], 0) if sel["monthly"] is not None else "—",
            ]
        cells.append("; ".join(n for n in notes if n) or "—")
        md.append("| " + " | ".join(cells) + " |")
    md.append("")
    md.append(_P90_NOTE)
    if single:
        md.append("2라운드 곡선은 단일 요청(A) 5회 중앙값이고 지연 판정은 측정 5회의 **최대값**이다 (D-14k). SLO 단계별 표는 `--slo-per-token-ms`/`--slo-ms` 를 주면 나온다.")
    if show_slo:
        md.append(
            f"필요 대수 = ceil({args.slo_throughput_rps} / rps_steady). **선형 확장을 가정한다 (A2).**"
        )
    return md, results


def _write_best_batch_summary(
    out_dir: Path,
    records: list[dict[str, Any]],
    args: argparse.Namespace,
    vram_table: dict[tuple, list[tuple[str | None, float]]],
) -> tuple[Path, Path]:
    """13 §4.3 — 조건을 가로지르는 요약. 행 = (model, params, workload_type), 열 = 인스턴스마다 [배치, rps, p90, rps per $/h]."""
    # target_instance 를 알 수 없는 행(예열 중 중단된 error 행 등)은 어느 인스턴스의 값인지 몰라 열로 만들 수 없다.
    unknown_label = "(알 수 없음)"
    n_unknown = sum(1 for rec in records if unknown_label in rec["results"])
    for rec in records:
        rec["results"] = {k: v for k, v in rec["results"].items() if k != unknown_label}
    instances = sorted({inst for rec in records for inst in rec["results"]})
    records = sorted(records, key=lambda rec: (rec["label"], rec["workload_type"]))

    csv_rows: list[dict[str, Any]] = []
    md = ["# 최적 배치 요약 (지연 SLO)", ""]
    md.append(
        f"조건: p90 ≤ {args.slo_p90_ms:g}ms" if args.slo_p90_ms is not None else "조건: 지연 조건 없음 (`--slo-p90-ms` 미지정)"
    )
    md.append("VRAM 필터: " + ("적용" if vram_table else "없음"))
    md.append(
        f"기준 지표: rps(지속, C). 동률 판정 {_TIE_TOLERANCE * 100:.0f}% 는 임의값이다 (M3). "
        "실측 행만 쓴다 — 측정하지 않은 인스턴스는 '—' 로 남기고 예측값으로 채우지 않는다 (트랩 F)."
    )
    md.append("")
    head = ["model", "workload"]
    for inst in instances:
        head += [f"{inst} 배치", f"{inst} rps", f"{inst} p90(ms)", f"{inst} rps per $/h"]
    head.append("rps per $/h 최고 인스턴스")
    md.append("| " + " | ".join(head) + " |")
    md.append("|" + "---|" * len(head))

    for rec in records:
        cells = [rec["label"], rec["workload_type"]]
        csv_row: dict[str, Any] = {
            "model": rec["model"],
            "workload_type": rec["workload_type"],
            "params": json.dumps(rec["params"], sort_keys=True),
        }
        best_inst, best_val = None, None
        for inst in instances:
            sel = rec["results"].get(inst)
            if sel is None:
                cells += ["—", "—", "—", "—"]
                csv_row.update({f"{inst}__best_batch": None, f"{inst}__rps": None, f"{inst}__p90_ms": None, f"{inst}__rps_per_usd_h": None, f"{inst}__vram": None})
                continue
            best = sel["best"]
            if best is None:
                cells += ["없음", "—", "—", "—"]
                csv_row.update({f"{inst}__best_batch": None, f"{inst}__rps": None, f"{inst}__p90_ms": None, f"{inst}__rps_per_usd_h": None, f"{inst}__vram": sel["message"]})
                continue
            cells += [
                str(best["batch_size"]),
                _fmt(_rps_of(best)),
                _fmt(_lat_of(best)),
                _fmt(sel["rps_per_dollar"]),
            ]
            csv_row.update(
                {
                    f"{inst}__best_batch": best["batch_size"],
                    f"{inst}__rps": _rps_of(best),
                    f"{inst}__p90_ms": _lat_of(best),
                    f"{inst}__rps_per_usd_h": sel["rps_per_dollar"],
                    f"{inst}__vram": sel["vram"],
                }
            )
            if sel["rps_per_dollar"] is not None and (best_val is None or sel["rps_per_dollar"] > best_val):
                best_inst, best_val = inst, sel["rps_per_dollar"]
        cells.append(best_inst if best_inst is not None else "—")
        csv_row["best_instance_by_rps_per_usd_h"] = best_inst
        md.append("| " + " | ".join(cells) + " |")
        csv_rows.append(csv_row)

    md.append("")
    md.append(_P90_NOTE)
    inferred_total: dict[str, int] = {}
    for rec in records:
        for inst, n in rec.get("inferred", {}).items():
            inferred_total[inst] = inferred_total.get(inst, 0) + n
    if inferred_total:
        md.append(
            "※ target_instance 가 None 인 행 ("
            + ", ".join(f"{i} {n}개" for i, n in sorted(inferred_total.items()))
            + ")은 `env.instance_type` 으로 대신 묶었다 (결과 파일은 고치지 않았다, M3)."
        )
    if n_unknown:
        md.append(f"(target_instance 를 알 수 없는 조건 {n_unknown}개는 열로 만들 수 없어 요약에서 뺐다 — 조건별 md 에는 남아 있다.)")
    if not any(sel["rps_per_dollar"] is not None for rec in records for sel in rec["results"].values()):
        md.append("(`--prices` 가 없거나 해당 인스턴스 가격이 없어 rps per $/h 는 비웠다.)")

    md_path = out_dir / "best_batch_summary.md"
    csv_path = out_dir / "best_batch_summary.csv"
    md_path.write_text("\n".join(md) + "\n", encoding="utf-8")
    _write_csv(csv_path, csv_rows)
    return md_path, csv_path


# --------------------------------------------------------------------------
# 리포트 조립
# --------------------------------------------------------------------------


def _fmt(x: Any, nd: int = 2) -> str:
    if x is None:
        return "—"
    if isinstance(x, (int, float)):
        return f"{x:.{nd}f}"
    return str(x)


STATUS_LABEL = {"ok": None, "oom": "OOM", "skipped_oom": "OOM(건너뜀)", "error": "ERROR", "dry_run": "DRY_RUN"}


def _throughput_table_single(rows: list[dict[str, Any]], growth: dict[int, float], sat_batch: int | None) -> list[str]:
    """14-B §3.1 — 2라운드(A 기준) 곡선 표. OOM 배치는 곡선에서 빠지고 표에만 'OOM' 으로 남는다. 토큰/초는 generate 행에만 있다."""
    lines = ["기준: **A (단일 요청 5회 중앙값)**. 지연 max 는 SLO 판정 값이다 (측정 5회의 최대값, D-14k). 처리량 정의: " + selection.BASIS_NOTE]
    lines.append("")
    lines.append("| batch | rps(A) | 토큰/초 | 지연 median(ms) | 지연 max(ms) | TTFT(ms) | TPOT(ms) | C(대표 조건만) | 증가율 | 포화 |")
    lines.append("|---|---|---|---|---|---|---|---|---|---|")
    for r in sorted(rows, key=lambda r: r["batch_size"]):
        status_label = STATUS_LABEL.get(r.get("status"))
        b = r["batch_size"]
        if status_label:
            lines.append(f"| {b} | {status_label} | {status_label} | — | — | — | — | — | — | |")
            continue
        g = growth.get(b)
        if _is_decline(g):
            mark = "▼ 하락"
        elif sat_batch == b:
            mark = "★ 포화"
        else:
            mark = ""
        lines.append(
            "| {b} | {a} | {tok} | {med} | {mx} | {ttft} | {tpot} | {c} | {g} | {mark} |".format(
                b=b,
                a=_fmt(_rps_of(r)),
                tok=_fmt(r.get("throughput_tokens_per_s"), 1),
                med=_fmt(r.get("latency_median_ms"), 1),
                mx=_fmt(r.get("latency_max_ms"), 1),
                ttft=_fmt(r.get("ttft_median_ms"), 1),
                tpot=_fmt(r.get("tpot_median_ms"), 2),
                c=_fmt(r.get("throughput_rps_steady")) if r.get("sustained_measured") else "—",
                g=_fmt_pct(g),
                mark=mark,
            )
        )
    return lines


def _throughput_table(rows: list[dict[str, Any]], growth: dict[int, float], sat_batch: int | None) -> list[str]:
    if any(_is_single(r) for r in rows):
        return _throughput_table_single(rows, growth, sat_batch)
    lines = ["| batch | rps(지속) | rps(버스트) | rps(단일) | throttle | p90 지연(ms) | 증가율 | 포화 |"]
    lines.append("|---|---|---|---|---|---|---|---|")
    for r in sorted(rows, key=lambda r: r["batch_size"]):
        status_label = STATUS_LABEL.get(r.get("status"))
        b = r["batch_size"]
        if status_label:
            lines.append(f"| {b} | {status_label} | {status_label} | {status_label} | — | — | — | |")
            continue
        g = growth.get(b)
        if _is_decline(g):
            mark = "▼ 하락"  # 13 §3.1 — 배치를 키웠는데 처리량이 크게 줄었다. 포화가 아니다
        elif sat_batch == b:
            mark = "★ 포화"
        else:
            mark = ""
        lines.append(
            "| {b} | {c} | {burst} | {single} | {th} | {p90} | {g} | {mark} |".format(
                b=b,
                c=_fmt(r.get("throughput_rps_steady")),
                burst=_fmt(r.get("throughput_rps_burst")),
                single=_fmt(r.get("throughput_rps_single")),
                th=_fmt(r.get("throttle_ratio"), 3),
                p90=_fmt(r.get("latency_p90_ms")),
                g=_fmt_pct(g),
                mark=mark,
            )
        )
    return lines


def _fmt_pct(x: float | None) -> str:
    if x is None:
        return "—"
    sign = "+" if x >= 0 else ""
    return f"{sign}{x * 100:.1f}%"


def _representative(
    ok_points: list[tuple[int, float]],
    sat_batch: int | None,
    growth: dict[int, float],
) -> tuple[int | None, float | None, bool, str | None]:
    """비용/필요 대수/해석 표에 쓸 대표 배치 → (배치, rps, 확정 여부, 종류).

    - ★ 포화(증가율 ≥ 하락 기준): 그 포화 배치 (기존 규칙)
    - ▼ 하락이 시작되는 배치를 포화 탐색이 돌려줬다면: 그 **이전까지의 최고 처리량 배치** ("pre_decline_peak")
    - 포화가 없으면: 가장 큰 ok 배치 (미확정)
    """
    if sat_batch is not None:
        if _is_decline(growth.get(sat_batch)):
            before = [pt for pt in ok_points if pt[0] < sat_batch]
            if before:
                peak_b, peak_r = max(before, key=lambda x: x[1])
                return peak_b, peak_r, True, "pre_decline_peak"
        return sat_batch, dict(ok_points).get(sat_batch), True, "saturation"
    if ok_points:
        b, r = ok_points[-1]
        return b, r, False, "largest_unconfirmed"
    return None, None, False, None


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _process_condition(
    cond_key: tuple,
    cond_rows: list[dict[str, Any]],
    args: argparse.Namespace,
    prices: dict[str, dict[str, Any]],
    out_dir: Path,
    params_in_slug: bool = False,
    vram_table: dict[tuple, list[tuple[str | None, float]]] | None = None,
    round2_curves: list[dict[str, Any]] | None = None,
    round2_tiers: tuple[list[float], list[float]] | None = None,
    round2_prices: dict[str, float | None] | None = None,
) -> dict[str, Any]:
    model, workload_type, params_json = cond_key
    params = json.loads(params_json)

    by_instance: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in cond_rows:
        by_instance[r.get("target_instance") or "(알 수 없음)"].append(r)

    saturation_by_instance: dict[str, int | None] = {}
    saturation_note_by_instance: dict[str, str | None] = {}
    growth_by_instance: dict[str, dict[int, float]] = {}

    for instance, rows in by_instance.items():
        ok_points = _ok_points(rows)
        growth = _growth_rates(ok_points)
        sat_batch, note = _find_saturation(ok_points, growth, args.saturation_threshold)
        saturation_by_instance[instance] = sat_batch
        saturation_note_by_instance[instance] = note
        growth_by_instance[instance] = growth

    # 2026-11-09: 같은 (model, workload_type) 이 params(입력 길이 등)별로 여럿이면 파일이 서로 덮어쓰지 않게
    # params 를 붙인다. 조건이 하나뿐이면 예전 이름 그대로다(기존 결과·R1 기준선 파일명 유지).
    slug = (
        _slugify(model, workload_type, *(f"{k}-{params[k]}" for k in sorted(params)))
        if params_in_slug
        else _slugify(model, workload_type)
    )

    md: list[str] = []
    md.append(f"# 처리량 분석 — {model} ({workload_type})")
    md.append("")
    md.append(f"params: `{params}`")
    cond_single = any(_is_single(r) for r in cond_rows)
    if cond_single:
        md.append(
            "기준 지표: **throughput_rps_single (A, 단일 요청 5회 중앙값)** — 2라운드는 대표 조건 한 점만 C 를 재므로 곡선 전체를 A 로 그린다 "
            "(한 곡선에 A 와 C 를 섞지 않는다, 14-B 트랩 A). 대표 조건 C/A 는 `representative_ca.md`."
        )
    else:
        md.append(
            f"기준 지표: **throughput_rps_steady (C, 지속)** — A(단일)/B(버스트)는 참고 열로만 싣는다 (A1)"
        )
    md.append(
        f"포화점 판정 임계값: **{args.saturation_threshold * 100:.0f}%** "
        "— 배치를 2배로 키웠을 때 처리량 증가율이 이 아래로 떨어지면 포화로 본다. "
        "**이 값은 임의로 정한 것이다 (M3) — 통계적으로 도출된 값이 아니다.**"
    )
    md.append(
        f"하락(▼) 판정 임계값: **증가율 < {_DECLINE_THRESHOLD * 100:.0f}%** — 배치를 키웠는데 처리량이 이만큼 이상 줄면 포화가 아니라 하락으로 본다. "
        "**이 값도 임의로 정한 것이다 (M3) — 통계적으로 도출된 값이 아니다.**"
    )
    md.append(f"측정 인스턴스: {sorted(by_instance.keys())}")
    inferred_by_instance: dict[str, int] = {}
    for instance, irows in by_instance.items():
        n_inf = sum(1 for r in irows if r.get("_instance_inferred"))
        if n_inf:
            inferred_by_instance[instance] = n_inf
    if inferred_by_instance:
        md.append(
            "※ target_instance 가 None 이라 `env.instance_type` 으로 대신 묶은 행: "
            + ", ".join(f"{i} {n}개" for i, n in sorted(inferred_by_instance.items()))
            + " (결과 파일은 고치지 않았다)."
        )
    md.append("")

    md.append("## 1. 배치별 처리량 표")
    for instance in sorted(by_instance.keys()):
        rows = by_instance[instance]
        md.append("")
        md.append(f"### {instance}")
        md.extend(_throughput_table(rows, growth_by_instance[instance], saturation_by_instance[instance]))
        sat_batch = saturation_by_instance[instance]
        growth = growth_by_instance[instance]
        if sat_batch is not None:
            sat_p90 = next(
                (_lat_of(r) for r in rows if r["batch_size"] == sat_batch), None
            )
            points = _ok_points(rows)
            sat_rps = dict(points).get(sat_batch)
            md.append("")
            if _is_decline(growth.get(sat_batch)):
                # 13 §3.1-1 — _find_saturation 이 반환한 배치가 ▼ 하락이면 포화가 아니라 하락의 시작이다.
                # 최고 처리량은 대표 배치 규칙(그 이전까지의 최고)과 같은 값을 쓴다 — §4·§5·§7 과 같은 배치를 말한다.
                peak_batch, peak_rps, _c, _k = _representative(points, sat_batch, growth)
                md.append(
                    f"**하락 시작: batch={sat_batch} (최고 처리량은 batch={peak_batch}, rps={_fmt(peak_rps)}), "
                    f"하락 배치의 rps_steady={_fmt(sat_rps)}, 그때 p90 지연={_fmt(sat_p90)}ms**"
                    if not any(_is_single(r) for r in rows)
                    else f"**하락 시작: batch={sat_batch} (최고 처리량은 batch={peak_batch}, rps(A)={_fmt(peak_rps)}), "
                    f"하락 배치의 rps(A)={_fmt(sat_rps)}, 그때 max 지연={_fmt(sat_p90)}ms**"
                )
            else:
                md.append(
                    f"**포화점: batch={sat_batch} (rps_steady={_fmt(sat_rps)}), "
                    f"그때 p90 지연={_fmt(sat_p90)}ms**"
                    if not any(_is_single(r) for r in rows)
                    else f"**포화점: batch={sat_batch} (rps(A)={_fmt(sat_rps)}), 그때 max 지연={_fmt(sat_p90)}ms**"
                )
                later = sorted(b for b, g in growth.items() if _is_decline(g) and b > sat_batch)
                if later:
                    md.append(f"(이후 batch={', '.join(str(b) for b in later)} 에서 처리량이 줄었다 — 표의 ▼ 하락)")
        else:
            md.append("")
            md.append(f"**포화점: 미확정** — {saturation_note_by_instance[instance]}")

        md.extend(_evidence_block(rows, growth, sat_batch))

    md.append("")
    md.append("## 2. 처리량 곡선 그래프")
    curve_path = out_dir / f"throughput_curve_{slug}.png"
    _plot_pending = (curve_path, f"{model} ({workload_type}) — " + ("throughput_rps_single (A)" if cond_single else "throughput_rps_steady"))
    md.append(f"![throughput curve]({curve_path.name})")

    md.append("")
    md.append("## 3. 스로틀링 곡선")
    throttle_path = out_dir / f"throttle_{slug}.png"
    result_path = _plot_throttle_curves(throttle_path, f"{model} ({workload_type})", by_instance)
    if result_path is not None:
        md.append(f"![throttle curve]({throttle_path.name})")
    else:
        md.append("생략 — `sustained_windows`가 있는 `ok` 행이 없다(예: dry-run만 있음).")

    # 대표값(비용/SLO 표용): 포화점, 없으면 가장 큰 ok 배치
    representative: dict[str, tuple[int | None, float | None, bool, str | None]] = {}
    for instance, rows in by_instance.items():
        representative[instance] = _representative(
            _ok_points(rows), saturation_by_instance[instance], growth_by_instance[instance]
        )

    # 별표는 대표 배치에 찍는다 — ★ 포화면 포화 배치, ▼ 하락이 시작되면 그 직전 최고 배치(§4·§5·§7 과 같은 배치)
    _plot_throughput_curve(
        _plot_pending[0], _plot_pending[1], by_instance,
        {inst: (rep[0] if rep[2] else None) for inst, rep in representative.items()},
    )

    md.append("")
    md.append("## 4. 처리량당 비용")
    if not prices:
        md.append("생략 — `--prices` 가 주어지지 않았다.")
    else:
        cost_rows = []
        for instance, (rep_batch, rep_rps, confirmed, rep_kind) in representative.items():
            price_entry = prices.get(instance)
            if rep_rps is None or price_entry is None:
                continue
            usd_per_hour = float(price_entry["usd_per_hour"])
            rps_per_dollar = rep_rps / usd_per_hour if usd_per_hour > 0 else None
            monthly = usd_per_hour * args.hours_per_month
            cost_rows.append(
                {
                    "instance": instance,
                    "region": price_entry.get("region"),
                    "batch": rep_batch,
                    "confirmed": confirmed,
                    "kind": rep_kind,
                    "rps": rep_rps,
                    "usd_per_hour": usd_per_hour,
                    "rps_per_dollar": rps_per_dollar,
                    "monthly_usd": monthly,
                }
            )
        if not cost_rows:
            md.append("생략 — 이 조건(모델/워크로드)에 해당하는 인스턴스의 가격이 `--prices`에 없다.")
        else:
            cost_rows.sort(key=lambda r: r["rps_per_dollar"] or 0, reverse=True)
            md.append(
                "| 인스턴스 | 리전 | 포화 배치 | " + ("rps (A, 단일)" if cond_single else "rps (지속)") + " | $/h | rps per $/h | 월 $ (1대) |"
            )
            md.append("|---|---|---|---|---|---|---|")
            for c in cost_rows:
                batch_note = f"{c['batch']}" + ("" if c["confirmed"] else " (미확정, 참고용)")
                if c["kind"] == "pre_decline_peak":
                    batch_note += " (하락 직전 최고)"
                md.append(
                    "| {i} | {reg} | {b} | {r} | {p} | {rd} | {m} |".format(
                        i=c["instance"],
                        reg=c["region"],
                        b=batch_note,
                        r=_fmt(c["rps"]),
                        p=_fmt(c["usd_per_hour"], 3),
                        rd=_fmt(c["rps_per_dollar"]),
                        m=_fmt(c["monthly_usd"], 0),
                    )
                )
            md.append("")
            md.append("→ `rps per $/h` 로 정렬 — 이 표가 \"어느 인스턴스냐\"에 답한다.")

    md.append("")
    md.append("## 5. 필요 대수")
    if args.slo_throughput_rps is None:
        md.append("생략 — `--slo-throughput-rps` 가 주어지지 않았다.")
    else:
        slo_rows = []
        for instance, (rep_batch, rep_rps, confirmed, rep_kind) in representative.items():
            if rep_rps is None or rep_rps <= 0:
                continue
            n_instances = math.ceil(args.slo_throughput_rps / rep_rps)
            price_entry = prices.get(instance)
            monthly = (
                n_instances * float(price_entry["usd_per_hour"]) * args.hours_per_month
                if price_entry
                else None
            )
            p90 = next(
                (_lat_of(r) for r in by_instance[instance] if r["batch_size"] == rep_batch),
                None,
            )
            slo_rows.append(
                {
                    "instance": instance,
                    "rps": rep_rps,
                    "n": n_instances,
                    "monthly": monthly,
                    "p90": p90,
                }
            )
        if not slo_rows:
            md.append("생략 — 어떤 인스턴스도 성공한 지속 측정값이 없다.")
        else:
            slo_rows.sort(key=lambda r: (r["monthly"] if r["monthly"] is not None else r["n"]))
            md.append("| 인스턴스 | 1대 rps | 필요 대수 | 월 비용 | " + ("max" if cond_single else "p90") + " 지연(ms) |")
            md.append("|---|---|---|---|---|")
            for s in slo_rows:
                md.append(
                    "| {i} | {r} | {n} | {m} | {p} |".format(
                        i=s["instance"],
                        r=_fmt(s["rps"]),
                        n=s["n"],
                        m=_fmt(s["monthly"], 0) if s["monthly"] is not None else "—",
                        p=_fmt(s["p90"]),
                    )
                )
            md.append("")
            pre = [i for i, rep in representative.items() if rep[3] == "pre_decline_peak"]
            if pre:
                md.append(
                    "대표 배치: " + ", ".join(f"{i}=b{representative[i][0]}" for i in sorted(pre))
                    + " — ▼ 하락이 시작되기 직전까지의 최고 처리량 배치 (포화점이 아니다)."
                )
            md.append(
                f"필요 대수 = ceil({args.slo_throughput_rps} / rps_steady). "
                "**선형 확장을 가정한다 — 로드밸런서·네트워크·콜드스타트는 무시한 근사값이다 (A2).**"
            )

    md.append("")
    md.append("## 6. 제품 교정 계수 (07의 입력)")
    calib_csv_rows: list[dict[str, Any]] = []
    for instance in sorted(by_instance.keys()):
        rows = by_instance[instance]
        pred_table = _load_predictions_for_instance(out_dir, instance)
        has_pred_cols = bool(pred_table)
        md.append("")
        md.append(f"### {instance}")
        header = "| workload | 배치 | A→B (pipelining) | B→C (throttle) | A→C (종합) |"
        if has_pred_cols:
            header += " host_enqueue_raw_ms(pred) | kernel_sum_ms(pred) | predicted_e2e_ms(pred) |"
        md.append(header)
        sep = "|---|---|---|---|---|"
        if has_pred_cols:
            sep += "---|---|---|"
        md.append(sep)
        for r in sorted(rows, key=lambda r: r["batch_size"]):
            if r.get("status") != "ok":
                continue
            if _is_single(r):
                continue  # 14-B §1 OUT — 2라운드는 보정계수를 새로 만들지 않는다 (1라운드 결론 유지)
            a_to_b = r.get("pipelining_gain")
            b_to_c = r.get("throttle_ratio")
            single = r.get("throughput_rps_single")
            steady = r.get("throughput_rps_steady")
            a_to_c = (
                (steady / single)
                if single not in (None, 0) and steady is not None
                else (a_to_b * b_to_c if a_to_b is not None and b_to_c is not None else None)
            )
            row_line = "| {w} | {b} | {ab} | {bc} | {ac} |".format(
                w=workload_type,
                b=r["batch_size"],
                ab=_fmt(a_to_b, 3),
                bc=_fmt(b_to_c, 3),
                ac=_fmt(a_to_c, 3),
            )
            csv_row = {
                "instance": instance,
                "model": model,
                "workload_type": workload_type,
                "batch_size": r["batch_size"],
                "pipelining_gain_A_to_B": a_to_b,
                "throttle_ratio_B_to_C": b_to_c,
                "A_to_C": a_to_c,
                "host_enqueue_raw_ms_pred": None,
                "kernel_sum_ms_pred": None,
                "predicted_e2e_ms_pred": None,
            }
            # 13 §3.2 — 새 열은 뒤에만 붙인다 (기존 열의 순서·이름은 그대로)
            ev = _row_evidence(r)
            g_here = growth_by_instance[instance].get(r["batch_size"])
            csv_row["decline"] = None if g_here is None else _is_decline(g_here)
            csv_row["clock_ratio"] = ev["clock_ratio"]
            csv_row["temp_max_c"] = ev["temp_max_c"]
            csv_row["throttle_flags"] = None if ev["throttle_flags"] is None else ",".join(ev["throttle_flags"])
            csv_row["power_ratio"] = ev["power_ratio"]
            if has_pred_cols:
                key = (model, workload_type, r["batch_size"], params_json)
                pred = pred_table.get(key)
                bd = (pred or {}).get("breakdown") or {}
                row_line += " {h} | {k} | {e} |".format(
                    h=_fmt(bd.get("host_enqueue_raw_ms")),
                    k=_fmt(bd.get("kernel_sum_ms")),
                    e=_fmt(bd.get("predicted_e2e_ms")),
                )
                csv_row["host_enqueue_raw_ms_pred"] = bd.get("host_enqueue_raw_ms")
                csv_row["kernel_sum_ms_pred"] = bd.get("kernel_sum_ms")
                csv_row["predicted_e2e_ms_pred"] = bd.get("predicted_e2e_ms")
            md.append(row_line)
            calib_csv_rows.append(csv_row)
        if not has_pred_cols:
            md.append(
                "(04가 저장한 `predictions_{}.json`이 없어 예측기 breakdown 열은 비웠다)".format(instance)
            )

    if cond_single:
        md.append("")
        md.append("(2라운드(A 기준) 인스턴스는 이 표에서 뺐다 — 보정계수는 만들지 않는다. 대표 조건의 C/A 는 `representative_ca.md`.)")
    md.append("")
    md.append("## 7. 해석 (관찰과 분리, A3)")
    interp_lines = []
    for instance in sorted(by_instance.keys()):
        sat_batch = saturation_by_instance[instance]
        rep_batch, rep_rps, _confirmed, rep_kind = representative[instance]
        if rep_kind == "pre_decline_peak":
            interp_lines.append(
                f"- **{model}** 은 **{instance}** 에서 배치 **{rep_batch}** 일 때 초당 **{_fmt(rep_rps)}**건이 최고다 "
                f"({'throughput_rps_single(A)' if _is_single(by_instance[instance][0]) else 'throughput_rps_steady'} 기준). 배치 **{sat_batch}** 부터는 처리량이 줄었다 — 포화가 아니라 하락이다."
            )
        elif sat_batch is not None:
            rps = dict(_ok_points(by_instance[instance])).get(sat_batch)
            interp_lines.append(
                f"- **{model}** 은 **{instance}** 에서 배치 **{sat_batch}** 일 때 "
                f"초당 **{_fmt(rps)}**건이 한계다 ({'throughput_rps_single(A)' if _is_single(by_instance[instance][0]) else 'throughput_rps_steady'} 기준)."
            )
        else:
            interp_lines.append(
                f"- **{instance}** 은 포화점이 미확정이다 — {saturation_note_by_instance[instance]}"
            )
    md.extend(interp_lines or ["(해석할 데이터 없음)"])

    md.append("")
    best_md, best_results = _best_batch_section(model, params_json, by_instance, args, prices, vram_table or {})
    r2_curves = [c for c in (round2_curves or []) if (c["model"], c["workload_type"], c["params_json"]) == cond_key and c["points"]]
    if r2_curves and round2_tiers is not None:
        # 14-B §3.6-1 — 2라운드 조건은 SLO 단계별 표(+ 토큰/초·비용 절)로 대체한다. 요약 파일용 best_results 는 위에서 그대로 만들었다.
        md.extend(round2.condition_sections({c["instance"]: c for c in r2_curves}, round2_tiers[0], round2_tiers[1], round2_prices or {}))
    else:
        md.extend(best_md)

    md_path = out_dir / f"analysis_{slug}.md"
    md_path.write_text("\n".join(md) + "\n", encoding="utf-8")

    csv_path = out_dir / f"analysis_{slug}.csv"
    _write_csv(csv_path, calib_csv_rows)

    print(f"작성: {md_path}")
    print(f"작성: {csv_path}")
    print(f"작성: {curve_path}")
    if result_path is not None:
        print(f"작성: {throttle_path}")

    return {
        "model": model,
        "workload_type": workload_type,
        "params": params,
        "label": _model_label(model, params),
        "inferred": inferred_by_instance,
        "results": best_results,
    }


def _write_round2_reports(
    out_dir: Path,
    curves: list[dict[str, Any]],
    deduped: list[dict[str, Any]],
    fallback_rows: list[dict[str, Any]],
    per_token_ms: list[float],
    ms_tiers: list[float],
    prices: dict[str, float | None],
) -> None:
    """14-B §3.6 — best_batch_summary_r2, slo_sweep, oom_map, representative_ca, 그림 2개."""
    paths = []
    paths.extend(round2.write_best_batch_summary_r2(out_dir, curves, per_token_ms, ms_tiers, prices))
    paths.extend(round2.write_slo_sweep(out_dir, curves, per_token_ms, ms_tiers, prices)[:2])
    paths.extend(round2.write_oom_map(out_dir, curves))
    ca_rows = round2.representative_ca_rows(deduped, fallback_rows)
    paths.extend(round2.write_representative_ca(out_dir, ca_rows))
    fig1 = round2.plot_normalized_curves(out_dir / "normalized_throughput_curves_r2.png", curves)
    fig2 = round2.plot_cost_bars(out_dir / "cost_rank_r2.png", curves, 50.0, prices, 50.0)
    paths.extend(p for p in (fig1, fig2) if p is not None)
    for pth in paths:
        print(f"작성: {pth}")
    if not any(v is not None for v in prices.values()):
        print("경고: 가격이 있는 인스턴스가 없어 비용 열은 '가격 없음' 이다 (--prices results/prices_us-east-1_r2.json 의 값을 채운다).", file=sys.stderr)


def main(argv: list[str] | None = None) -> None:
    args = _parse_args(argv)

    result_paths = results_io.expand_patterns(args.results)
    input_is_synthetic = any(results_io.is_synthetic(p) for p in result_paths)
    out_dir = Path(args.out_dir) if args.out_dir is not None else results_io.default_out_dir(input_is_synthetic)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 14-B — v7 의 sustained_fallback 행은 곡선·조건 리포트에 섞지 않고 대표 조건 C/A 에만 쓴다. v7 의 oom·skipped_oom 행은 표에 'OOM' 으로
    # 남기고(곡선에서는 빠진다) OOM 지도에 쓴다. (v6 이하의 oom 행은 예전부터 이렇게 표에 남았다)
    all_rows = results_io.load_rows(result_paths, allow_synthetic=args.allow_synthetic, include_aux_rows=True)
    fallback_rows = [r for r in all_rows if r.get("row_kind") == "sustained_fallback"]
    rows = [r for r in all_rows if r.get("row_kind") != "sustained_fallback"]
    if not rows:
        _fatal("sustained_fallback 행을 빼고 나니 읽은 실측 행이 0개입니다")
    # 13 후속 — target_instance 가 None 인 행(옛 결과의 예열 중 guard error 행 등)은 env.instance_type 으로 대신 묶는다.
    # 메모리 안에서만 바꾼다(결과 파일은 고치지 않는다, M3). 조인 키가 target_instance 를 쓰므로 dedupe 전에 해야 한다.
    for r in rows:
        if not r.get("target_instance"):
            inferred = (r.get("env") or {}).get("instance_type")
            if inferred:
                r["target_instance"] = inferred
                r["_instance_inferred"] = True
    deduped, dropped = results_io.dedupe_latest(rows)
    if dropped:
        print(f"중복으로 버린 행: {dropped}개 (measured_at이 가장 최근인 것만 사용)")
    _annotate_basis(deduped)  # 14-B §3.1 — 곡선의 기준(A/C)과 SLO 판정 지연

    conditions: dict[tuple, list[dict[str, Any]]] = defaultdict(list)
    for r in deduped:
        conditions[_condition_key(r)].append(r)

    # 13 §3 — dedupe 가 반복을 중앙값으로 묶으며 버리는 지속 측정 증거(온도·클럭)를, 같은 run 의 원 행에서 최악값으로 다시 모은다.
    _attach_evidence(deduped, rows)

    prices = _load_prices(args.prices)
    vram_table = _load_vram_requirements(args.vram_requirements)

    # 14-B — 2라운드 리포트는 새 CLI 인자(--slo-per-token-ms / --slo-ms)를 줬을 때만 만든다 (§9-1: 인자가 없으면 새 파일 없음).
    per_token_ms = selection.parse_slo_list(args.slo_per_token_ms, flag="--slo-per-token-ms")
    ms_tiers = selection.parse_slo_list(args.slo_ms, flag="--slo-ms")
    want_round2 = args.slo_per_token_ms is not None or args.slo_ms is not None
    r2_curves = round2.build_curves(deduped)
    r2_prices = selection.load_price_file(args.prices)
    if r2_curves and not want_round2:
        print(
            "참고: 2라운드(v7) 행이 있다 — `--slo-per-token-ms 25,50,100 --slo-ms 50,100` 을 주면 SLO 단계별 최적 배치·비용·OOM 지도 등 "
            "2라운드 리포트를 추가로 만든다.",
            file=sys.stderr,
        )

    variants: dict[tuple, int] = defaultdict(int)
    for model, workload_type, _params_json in conditions:
        variants[(model, workload_type)] += 1
    best_records: list[dict[str, Any]] = []
    for cond_key, cond_rows in conditions.items():
        best_records.append(
            _process_condition(
                cond_key, cond_rows, args, prices, out_dir,
                params_in_slug=variants[(cond_key[0], cond_key[1])] > 1,
                vram_table=vram_table,
                round2_curves=r2_curves,
                round2_tiers=(per_token_ms, ms_tiers) if want_round2 else None,
                round2_prices=r2_prices,
            )
        )

    # 13 §4.3 — 조건을 가로지르는 요약 (출력 폴더 1개당 1개)
    md_path, csv_path = _write_best_batch_summary(out_dir, best_records, args, vram_table)
    print(f"작성: {md_path}")
    print(f"작성: {csv_path}")

    if want_round2:
        if not r2_curves:
            print("2라운드(v7) 곡선이 없어 *_r2·slo_sweep·oom_map·representative_ca 를 만들지 않았다.", file=sys.stderr)
        else:
            _write_round2_reports(out_dir, r2_curves, deduped, fallback_rows, per_token_ms, ms_tiers, r2_prices)


if __name__ == "__main__":
    main()
