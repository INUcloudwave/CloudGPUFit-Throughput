"""보정 아티팩트 + 가설 검증 (명령서 07, §11 정정 반영). CPU에서 돈다.

`eager_runtime` 을 import하지 않는다 (D4/§1 OUT, 인수기준 10) — 예측값은 04가 저장한
`predictions_<target>.json` 에서만 읽는다. LightGBM을 재학습하지 않는다 (트랩 A).

§11 E1 — throttle_ratio(가설 2)는 타깃마다 그 타깃 행(rows_t)만으로 적합·판정한다.
§11 E2 — pipelining_gain(가설 1)의 단일함수 적합은 전 타깃 공통이어도 되지만,
         fallback 표(table_by_workload_batch/table_by_batch)는 타깃별 rows_t로 만든다.
"""

from __future__ import annotations

import argparse
import datetime
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from common import catalog as catalog_module  # 08 §7 정정 — --calibration/--holdout-models 생략 시 카탈로그의 role에서 읽는다
from common import results_io

_DEFAULT_HYPOTHESIS_THRESHOLD = 0.10
_MODEL_SPREAD_WARN_THRESHOLD = 0.15
_Y_RANGE_WARN_THRESHOLD = 0.05  # E4 — y 범위가 이보다 좁으면 residual_std_ratio가 잡음에 취약하다는 경고

# 03/predict_eager_runtime.py 가 강제하는 검증 격자값. 워크로드별로 어느 params 키를
# 확인해야 하는지만 여기 적는다 — 모델 이름은 하드코딩하지 않는다 (인수기준 15).
_GRID_PARAM_DEFAULTS: dict[str, dict[str, int]] = {
    "vision_cls": {"resolution": 224},
    "decoder_llm": {"seq_len": 128},
    "text_encoder": {"seq_len": 128},
    "text_encdec": {"encoder_seq_len": 128, "decoder_seq_len": 1},  # 12 §5-6 — 예측기 v6 기본값 (첫 토큰). v4 까지는 128
    "audio_encoder": {"audio_samples": 32000},
}

# E5 — 이 명령서가 만드는 산출물 파일명 패턴. 합성 입력 실행 후 results/ 최상위에
# 잘못 남아있으면 그리로(out_dir) 옮긴다(삭제 금지).
_OUTPUT_GLOB_PATTERNS = ["throughput_calibration_*.json", "calibration_report.md", "hypothesis_*.png"]


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="처리량 보정 계수 산출 + 아키텍처 축 가설 검증")
    p.add_argument("--results", required=True, nargs="+", help="03의 jsonl. 콤마 구분 다중 glob 또는 인자 여러 개 (04와 동일 규칙, 16)")
    p.add_argument("--predictions", required=True, help="04가 저장한 예측 json. 콤마 구분 다중 glob")
    p.add_argument(
        "--calibration-models",
        default=None,
        help="콤마 구분 모델 id 목록. 생략하면 카탈로그(--catalog)의 role=calibration에서 읽는다 (08 §7)",
    )
    p.add_argument(
        "--holdout-models",
        default=None,
        help="콤마 구분 모델 id 목록. 생략하면 카탈로그(--catalog)의 role=holdout에서 읽는다 (08 §7)",
    )
    p.add_argument("--catalog", default=str(catalog_module._DEFAULT_CATALOG_PATH))
    p.add_argument("--allow-synthetic", action="store_true", help="합성 입력 허용 (테스트 전용, 트랩 G)")
    p.add_argument(
        "--allow-env-mismatch",
        action="store_true",
        help="env_pin_mismatch 경고가 붙은 행도 직접 보정 계수에 쓴다 (테스트 전용, 11 §7.5)",
    )
    p.add_argument("--run-stage", choices=["stage1", "stage2"], default=None)
    p.add_argument(
        "--out-dir",
        default=None,
        help="기본값: 실측이면 results/, 합성(--allow-synthetic)이면 results/fixtures/out/ (E5)",
    )
    return p.parse_args(argv)


def _fatal(message: str) -> None:
    print(f"calibrate.py: {message}", file=sys.stderr)
    sys.exit(1)


def _split_csv(value: str) -> list[str]:
    return [v.strip() for v in value.split(",") if v.strip()]


# --------------------------------------------------------------------------
# 파일 로드/중복 제거/합성 데이터 차단은 results_io로 옮겼다 (08 §5.1).
# 여기 남은 것은 calibrate.py 고유의 조인 키(타깃 제외)와 예측 status 집계뿐이다.
# --------------------------------------------------------------------------


def _pred_join_key(model: str, workload_type: str, batch_size: int, params: dict[str, Any] | None) -> tuple:
    return (model, workload_type, batch_size, results_io.params_key(params))


def _split_predictions_by_status(
    all_predictions_by_target: dict[str, dict[tuple, dict[str, Any]]],
) -> tuple[dict[str, dict[tuple, dict[str, Any]]], dict[str, int]]:
    """results_io.load_predictions는 status와 무관하게 전부 돌려준다. 트랩 E —
    "ok"만 계수 계산에 쓰고, 나머지는 타깃별로 개수만 센다."""
    ok_by_target: dict[str, dict[tuple, dict[str, Any]]] = defaultdict(dict)
    error_counts: dict[str, int] = defaultdict(int)
    for target, table in all_predictions_by_target.items():
        for key, pred in table.items():
            if pred.get("status") == "ok":
                ok_by_target[target][key] = pred
            else:
                error_counts[target] += 1
    return dict(ok_by_target), dict(error_counts)


def _is_grid_compliant(row: dict[str, Any]) -> bool:
    """트랩 I — resolution/seq_len 등이 검증 격자값이 아니면 계수 계산에서 뺀다.
    params(원본 CLI 인자)가 아니라 normalized_params(실제 적용된 값)로 판정한다."""
    defaults = _GRID_PARAM_DEFAULTS.get(row.get("workload_type"))
    if not defaults:
        return True
    normalized = row.get("normalized_params") or {}
    return all(normalized.get(k) == v for k, v in defaults.items())


# --------------------------------------------------------------------------
# 보정 계수 산출 (§4) — 전부 호출자가 넘긴 rows(이미 타깃 하나로 필터된 것)만 본다
# --------------------------------------------------------------------------


def _model_agnostic_by_batch(
    rows: list[dict[str, Any]],
) -> tuple[dict[int, float], dict[int, float], dict[int, float], dict[int, float], int]:
    """batch -> calibration 모델들의 (median, spread). pipelining/throttle 각각.
    호출자가 이미 target 하나로 필터한 rows_t를 넘겨야 한다 (E1)."""
    by_batch_models: dict[int, dict[str, tuple[float, float]]] = defaultdict(dict)
    for r in rows:
        single, burst, steady = (
            r.get("throughput_rps_single"),
            r.get("throughput_rps_burst"),
            r.get("throughput_rps_steady"),
        )
        if not single or not burst or not steady:
            continue
        by_batch_models[r["batch_size"]][r["model"]] = (burst / single, steady / burst)

    pipelining_by_batch: dict[int, float] = {}
    throttle_by_batch: dict[int, float] = {}
    pipelining_spread: dict[int, float] = {}
    throttle_spread: dict[int, float] = {}
    n_rows = 0
    for batch, model_map in sorted(by_batch_models.items()):
        n_rows += len(model_map)
        pgs = [v[0] for v in model_map.values()]
        trs = [v[1] for v in model_map.values()]
        med_pg, med_tr = statistics.median(pgs), statistics.median(trs)
        pipelining_by_batch[batch] = med_pg
        throttle_by_batch[batch] = med_tr
        pipelining_spread[batch] = (max(pgs) - min(pgs)) / med_pg if med_pg else 0.0
        throttle_spread[batch] = (max(trs) - min(trs)) / med_tr if med_tr else 0.0
    return pipelining_by_batch, throttle_by_batch, pipelining_spread, throttle_spread, n_rows


def _workload_batch_table(
    rows: list[dict[str, Any]],
) -> tuple[dict[str, dict[int, float]], dict[str, dict[int, float]]]:
    """가설 기각 시 fallback (§5.2) — (workload_type, batch)로 쪼갠 median 표.
    호출자가 이미 target 하나로 필터한 rows_t를 넘겨야 한다 (E1/E2)."""
    by_wt_batch_models: dict[str, dict[int, dict[str, tuple[float, float]]]] = defaultdict(
        lambda: defaultdict(dict)
    )
    for r in rows:
        single, burst, steady = (
            r.get("throughput_rps_single"),
            r.get("throughput_rps_burst"),
            r.get("throughput_rps_steady"),
        )
        if not single or not burst or not steady:
            continue
        by_wt_batch_models[r["workload_type"]][r["batch_size"]][r["model"]] = (
            burst / single,
            steady / burst,
        )

    pipelining: dict[str, dict[int, float]] = defaultdict(dict)
    throttle: dict[str, dict[int, float]] = defaultdict(dict)
    for wt, batch_map in by_wt_batch_models.items():
        for batch, model_map in batch_map.items():
            pipelining[wt][batch] = statistics.median(v[0] for v in model_map.values())
            throttle[wt][batch] = statistics.median(v[1] for v in model_map.values())
    return dict(pipelining), dict(throttle)


# --------------------------------------------------------------------------
# 가설 검증 (§5)
# --------------------------------------------------------------------------


def _pipelining_points(
    rows: list[dict[str, Any]],
    predictions_by_target: dict[str, dict[tuple, dict[str, Any]]],
) -> tuple[list[dict[str, Any]], int, int]:
    points: list[dict[str, Any]] = []
    missing = 0
    total = 0
    for r in rows:
        total += 1
        target = r.get("target_instance")
        pred = (predictions_by_target.get(target) or {}).get(
            _pred_join_key(r["model"], r["workload_type"], r["batch_size"], r.get("params"))
        )
        bd = (pred or {}).get("breakdown") or {}
        predicted_e2e = bd.get("predicted_e2e_ms")
        host_enqueue = bd.get("host_enqueue_raw_ms")
        single, burst = r.get("throughput_rps_single"), r.get("throughput_rps_burst")
        if pred is not None and predicted_e2e and host_enqueue is not None and single and burst:
            points.append(
                {
                    "x": host_enqueue / predicted_e2e,
                    "y": burst / single,
                    "model": r["model"],
                    "workload_type": r["workload_type"],
                    "target": target,
                    "batch": r["batch_size"],
                }
            )
        else:
            missing += 1
    return points, missing, total


def _throttle_points(
    rows: list[dict[str, Any]],
    predictions_by_target: dict[str, dict[tuple, dict[str, Any]]],
) -> tuple[list[dict[str, Any]], int, int]:
    """E1 — 호출자가 이미 target 하나로 필터한 rows_t를 넘겨야 한다."""
    points: list[dict[str, Any]] = []
    missing = 0
    total = 0
    for r in rows:
        total += 1
        target = r.get("target_instance")
        pred = (predictions_by_target.get(target) or {}).get(
            _pred_join_key(r["model"], r["workload_type"], r["batch_size"], r.get("params"))
        )
        bd = (pred or {}).get("breakdown") or {}
        predicted_e2e = bd.get("predicted_e2e_ms")
        kernel_sum = bd.get("kernel_sum_ms")
        burst, steady = r.get("throughput_rps_burst"), r.get("throughput_rps_steady")
        if pred is not None and predicted_e2e and kernel_sum is not None and burst and steady:
            points.append(
                {
                    "x": kernel_sum / predicted_e2e,
                    "y": steady / burst,
                    "model": r["model"],
                    "workload_type": r["workload_type"],
                    "target": target,
                    "batch": r["batch_size"],
                }
            )
        else:
            missing += 1
    return points, missing, total


def _check_group_divergence(
    points: list[dict[str, Any]], residuals: np.ndarray, group_field: str, residual_std: float
) -> tuple[bool, dict[str, float]]:
    """트랩 F — p-value 없이, 그룹별 잔차 평균의 퍼짐을 잔차 표준편차와 비교하는 비공식 휴리스틱."""
    by_group: dict[str, list[float]] = defaultdict(list)
    for p, res in zip(points, residuals):
        by_group[p[group_field]].append(float(res))
    means = {g: float(np.mean(v)) for g, v in by_group.items()}
    diverges = False
    if len(means) >= 2 and residual_std > 0:
        diverges = (max(means.values()) - min(means.values())) > residual_std
    return diverges, means


def _fit_and_judge(
    points: list[dict[str, Any]],
    n_workload_types: int,
    missing: int,
    total: int,
    divergence_fields: list[str],
    threshold: float = _DEFAULT_HYPOTHESIS_THRESHOLD,
) -> dict[str, Any]:
    """divergence_fields 각각으로 그룹을 나눠 잔차를 비교하고, 하나라도 갈리면 채택하지 않는다 (E2)."""
    threshold_note = f"임계값 {threshold} 은 임의로 정한 값이다 (M3, §5.2) — 통계 검정 아님(트랩 F)"
    base = {"threshold": threshold, "note": threshold_note, "n_points": len(points)}

    # 트랩 H — deferred 검사가 §5.2 판정보다 먼저 돈다.
    if n_workload_types <= 1:
        return {
            **base,
            "verdict": "deferred",
            "reason": "calibration 모델의 workload_type이 1종 — 아키텍처 축 질문 자체가 성립하지 않는다 (§5.3, 트랩 H)",
        }
    if total > 0 and missing / total > 0.5:
        return {
            **base,
            "verdict": "deferred",
            "reason": f"가설에 쓸 breakdown이 없는 점이 과반이다 ({missing}/{total})",
        }
    if len(points) < 2:
        return {**base, "verdict": "undetermined", "reason": "포인트가 2개 미만이라 회귀를 적합할 수 없다"}

    xs = np.array([p["x"] for p in points], dtype=np.float64)
    ys = np.array([p["y"] for p in points], dtype=np.float64)
    slope, intercept = (float(v) for v in np.polyfit(xs, ys, 1))
    residuals = ys - (slope * xs + intercept)
    residual_std = float(np.std(residuals))
    y_range = float(ys.max() - ys.min())
    residual_std_ratio = (residual_std / y_range) if y_range > 0 else None

    # E4 — y_range가 좁으면 residual_std_ratio가 잡음에 취약하다. 판정 기준 자체는 바꾸지 않는다(M3).
    y_range_warning = y_range < _Y_RANGE_WARN_THRESHOLD

    divergence_by_field: dict[str, dict[str, Any]] = {}
    diverges = False
    for field in divergence_fields:
        field_diverges, means = _check_group_divergence(points, residuals, field, residual_std)
        divergence_by_field[field] = {"diverges": field_diverges, "group_mean_residuals": means}
        diverges = diverges or field_diverges

    if residual_std_ratio is None:
        verdict = "undetermined"
    elif residual_std_ratio <= threshold and not diverges:
        verdict = "accepted"
    elif diverges:
        verdict = "rejected"
    else:
        verdict = "undetermined"

    result = {
        **base,
        "verdict": verdict,
        "residual_std_ratio": residual_std_ratio,
        "residual_std": residual_std,
        "y_range": y_range,
        "fit": f"y = {intercept:.4f} + {slope:.4f} * x",
        "slope": slope,
        "intercept": intercept,
        "divergence_by_group": divergence_by_field,
        "groups_diverge_informal": diverges,
    }
    if y_range_warning:
        result["y_range_warning"] = (
            f"y_range={y_range:.4f} < {_Y_RANGE_WARN_THRESHOLD} — residual_std_ratio가 "
            "작은 잡음에도 커질 수 있다 (E4). 판정 기준 자체는 바꾸지 않았다."
        )
    return result


def _plot_hypothesis(
    path: Path,
    title: str,
    points: list[dict[str, Any]],
    fit_info: dict[str, Any],
    xlabel: str,
    ylabel: str,
    color_by: str,
) -> None:
    fig, ax = plt.subplots(figsize=(8, 5.5))
    if not points:
        ax.text(0.5, 0.5, "no points", ha="center", va="center", transform=ax.transAxes)
    else:
        groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for p in points:
            groups[p[color_by]].append(p)
        colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
        for i, (g, pts) in enumerate(sorted(groups.items())):
            ax.scatter([p["x"] for p in pts], [p["y"] for p in pts], label=str(g), color=colors[i % len(colors)])
        slope = fit_info.get("slope")
        if slope is not None:
            xs_all = [p["x"] for p in points]
            xline = np.linspace(min(xs_all), max(xs_all), 50)
            yline = slope * xline + fit_info["intercept"]
            ax.plot(xline, yline, linestyle="--", color="black", alpha=0.6, label="fit")
        ax.legend(fontsize=8)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(f"{title}\nverdict: {fit_info.get('verdict')}", fontsize=10)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def _plot_hypothesis_by_target(
    path: Path,
    title: str,
    points_by_target: dict[str, list[dict[str, Any]]],
    judge_by_target: dict[str, dict[str, Any]],
    xlabel: str,
    ylabel: str,
) -> None:
    """E1/인수기준 18 — 타깃별 패널, 패널 안에서는 workload_type으로 색을 나눈다."""
    targets = sorted(points_by_target.keys())
    n = max(1, len(targets))
    fig, axes = plt.subplots(1, n, figsize=(6.5 * n, 5.5), squeeze=False)
    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]

    for i, target in enumerate(targets):
        ax = axes[0][i]
        points = points_by_target[target]
        judge = judge_by_target.get(target, {})
        if not points:
            ax.text(0.5, 0.5, "no points", ha="center", va="center", transform=ax.transAxes)
        else:
            groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
            for p in points:
                groups[p["workload_type"]].append(p)
            for j, (g, pts) in enumerate(sorted(groups.items())):
                ax.scatter([p["x"] for p in pts], [p["y"] for p in pts], label=str(g), color=colors[j % len(colors)])
            slope = judge.get("slope")
            if slope is not None:
                xs_all = [p["x"] for p in points]
                xline = np.linspace(min(xs_all), max(xs_all), 50)
                yline = slope * xline + judge["intercept"]
                ax.plot(xline, yline, linestyle="--", color="black", alpha=0.6, label="fit")
            ax.legend(fontsize=7)
        ax.set_xlabel(xlabel)
        if i == 0:
            ax.set_ylabel(ylabel)
        ax.set_title(f"{target}\nverdict: {judge.get('verdict')}", fontsize=9)
        ax.grid(True, alpha=0.3)

    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


# --------------------------------------------------------------------------
# holdout 검증 (§4.1)
# --------------------------------------------------------------------------


def _coefficient_lookup(
    form: str,
    batch: int,
    workload_type: str,
    x_value: float | None,
    by_batch: dict[int, float],
    by_workload_batch: dict[str, dict[int, float]],
    fit_info: dict[str, Any],
) -> float | None:
    if form == "single_variable_fit":
        if x_value is None:
            return None
        return fit_info["slope"] * x_value + fit_info["intercept"]
    if form == "table_by_workload_batch":
        return (by_workload_batch.get(workload_type) or {}).get(batch)
    return by_batch.get(batch)


def _holdout_validation(
    holdout_rows_t: list[dict[str, Any]],
    predictions_by_target: dict[str, dict[tuple, dict[str, Any]]],
    pipelining_form: str,
    pipelining_by_batch: dict[int, float],
    pipelining_by_wt_batch: dict[str, dict[int, float]],
    pipelining_fit: dict[str, Any],
    throttle_form: str,
    throttle_by_batch: dict[int, float],
    throttle_by_wt_batch: dict[str, dict[int, float]],
    throttle_fit: dict[str, Any],
) -> dict[str, Any]:
    """호출자가 이미 target 하나로 필터한 holdout_rows_t를 넘겨야 한다."""
    before_errs, after_errs, per_batch = [], [], []
    skipped_no_pred = 0
    skipped_no_coeff = 0
    for r in holdout_rows_t:
        target = r.get("target_instance")
        pred = (predictions_by_target.get(target) or {}).get(
            _pred_join_key(r["model"], r["workload_type"], r["batch_size"], r.get("params"))
        )
        if pred is None:
            skipped_no_pred += 1
            continue
        bd = pred.get("breakdown") or {}
        predicted_e2e = bd.get("predicted_e2e_ms")
        predicted_median_ms = pred.get("predicted_median_ms")
        measured_steady = r.get("throughput_rps_steady")
        batch = r["batch_size"]
        if not predicted_median_ms or not measured_steady:
            continue

        pg_x = (
            (bd.get("host_enqueue_raw_ms") / predicted_e2e)
            if predicted_e2e and bd.get("host_enqueue_raw_ms") is not None
            else None
        )
        tr_x = (
            (bd.get("kernel_sum_ms") / predicted_e2e)
            if predicted_e2e and bd.get("kernel_sum_ms") is not None
            else None
        )
        pg = _coefficient_lookup(
            pipelining_form, batch, r["workload_type"], pg_x, pipelining_by_batch, pipelining_by_wt_batch, pipelining_fit
        )
        tr = _coefficient_lookup(
            throttle_form, batch, r["workload_type"], tr_x, throttle_by_batch, throttle_by_wt_batch, throttle_fit
        )
        if pg is None or tr is None:
            skipped_no_coeff += 1
            continue

        predicted_rps = batch / (predicted_median_ms / 1000.0)
        calibrated_rps = predicted_rps * pg * tr
        before_pct = (predicted_rps - measured_steady) / measured_steady * 100.0
        after_pct = (calibrated_rps - measured_steady) / measured_steady * 100.0
        before_errs.append(before_pct)
        after_errs.append(after_pct)
        per_batch.append(
            {"model": r["model"], "batch_size": batch, "before_error_pct": before_pct, "after_error_pct": after_pct}
        )

    def _mean_abs(xs: list[float]) -> float | None:
        return float(np.mean(np.abs(xs))) if xs else None

    def _mean(xs: list[float]) -> float | None:
        return float(np.mean(xs)) if xs else None

    mape_before, mape_after = _mean_abs(before_errs), _mean_abs(after_errs)
    return {
        "holdout_rows": len(per_batch),
        "holdout_mape_before": mape_before,
        "holdout_mape_after": mape_after,
        "holdout_mpe_before": _mean(before_errs),
        "holdout_mpe_after": _mean(after_errs),
        "holdout_improved": (mape_after < mape_before) if (mape_before is not None and mape_after is not None) else None,
        "per_batch": per_batch,
        "skipped_no_prediction": skipped_no_pred,
        "skipped_no_coefficient": skipped_no_coeff,
    }


# --------------------------------------------------------------------------
# 11 §7 — 직접 보정 계수 k_sus = C ÷ P. 기존 가설 1·2 는 그대로 두고 *추가*만 한다 (D7).
# --------------------------------------------------------------------------

_TAU = 0.05  # 임의값 — v4 같은 장비 반복 차이 상한 (11 §7.3)
_BOOTSTRAP_N = 2000  # 임의값
_MIN_MODELS = 3  # 11 §7.4 샘플 기준 (main 구간)
_MIN_CONDITIONS = 10
_SMALL_IQR_RATIO = 0.15
_K_MODEL_RANGE_WARN = 0.10


def _stats_block(values: list[float], models: list[str]) -> dict[str, Any] | None:
    if not values:
        return None
    arr = np.asarray(values, dtype=np.float64)
    q25, q75 = (float(x) for x in np.percentile(arr, [25, 75]))
    return {
        "n_conditions": int(arr.size),
        "n_models": len(set(models)),
        "median": float(np.median(arr)),
        "mean": float(arr.mean()),
        "std": float(arr.std(ddof=1)) if arr.size > 1 else None,
        "iqr": [q25, q75],
        "min": float(arr.min()),
        "max": float(arr.max()),
    }


def _bootstrap_ci(values: list[float]) -> list[float] | None:
    """중앙값의 부트스트랩 95% 구간 (조건 단위 재표본, seed 0)."""
    if len(values) < 2:
        return None
    arr = np.asarray(values, dtype=np.float64)
    rng = np.random.default_rng(0)
    medians = np.median(arr[rng.integers(0, arr.size, size=(_BOOTSTRAP_N, arr.size))], axis=1)
    lo, hi = (float(x) for x in np.percentile(medians, [2.5, 97.5]))
    return [lo, hi]


def _judge_near_one(values: list[float], models: list[str]) -> dict[str, Any]:
    """11 §7.3 — `no_correction` / `apply` / `inconclusive` / `insufficient`.

    판정은 `|median−1| ≤ τ` 와 부트스트랩 CI 가 1을 포함하는지로 한다. 값이 모두 1 근처일 때 y_range 가 좁아져
    의미 없는 값이 나오던 `residual_std / y_range` 를 쓰지 않는다.
    """
    block = _stats_block(values, models)
    if block is None or block["n_models"] < _MIN_MODELS or block["n_conditions"] < _MIN_CONDITIONS:
        return {"status": "insufficient", "stats": block, "ci95": None}
    ci = _bootstrap_ci(values)
    median = block["median"]
    contains_one = ci is not None and ci[0] <= 1.0 <= ci[1]
    if abs(median - 1.0) <= _TAU and contains_one:
        status = "no_correction"
    elif abs(median - 1.0) > _TAU and ci is not None and not contains_one:
        status = "apply"
    else:
        status = "inconclusive"
    return {"status": status, "stats": block, "ci95": ci}


def _prediction_sources(prediction_paths: list[Path]) -> dict[str, dict[str, Any]]:
    """트랩 G(11) — 예측 json 의 predictor_source/predictor_version 을 타깃별로 읽는다 (load_predictions 는 버린다)."""
    out: dict[str, dict[str, Any]] = {}
    for path in prediction_paths:
        try:
            data = json.loads(Path(path).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        out[data.get("target")] = {
            "predictor_source": data.get("predictor_source"),
            "predictor_version": data.get("predictor_version"),
        }
    return out


def _compute_sustained_correction(
    target: str,
    deduped_rows: list[dict[str, Any]],
    predictions_by_target: dict[str, dict[tuple, dict[str, Any]]],
    model_universe: set[str],
    allow_env_mismatch: bool,
    predictor_info: dict[str, Any] | None,
) -> dict[str, Any]:
    """타깃 하나의 k_sus = C ÷ P 블록(11 §7.6 형식 + 분석용 보조 정보). 행은 모두 집계 행(dedupe 후)이다."""
    excluded = {
        "not_in_universe_or_target": 0, "off_grid": 0, "not_ok": 0, "not_warm": 0,
        "steady_not_passed": 0, "env_pin_mismatch": 0, "no_prediction": 0, "other_software_fp": 0,
        "stale_workload_definition": 0,
    }
    warnings_out: list[str] = []
    candidates: list[dict[str, Any]] = []
    for r in deduped_rows:
        if r.get("target_instance") != target or r.get("model") not in model_universe:
            excluded["not_in_universe_or_target"] += 1
            continue
        if not _is_grid_compliant(r):
            excluded["off_grid"] += 1
        elif r.get("status") != "ok":
            excluded["not_ok"] += 1
        elif not results_io.definition_is_current(r):
            excluded["stale_workload_definition"] += 1  # 12 §5-5 — 옛 OPT·T5 정의의 행은 v6 예측과 묶지 않는다
        elif r.get("thermal_mode") != "warm":
            excluded["not_warm"] += 1
        elif (r.get("steady_check") or {}).get("passed") is not True:
            excluded["steady_not_passed"] += 1
        elif not allow_env_mismatch and any(str(w).startswith("env_pin_mismatch") for w in (r.get("warnings") or [])):
            excluded["env_pin_mismatch"] += 1
        else:
            candidates.append(r)

    if excluded["stale_workload_definition"]:
        warnings_out.append(
            f"stale_workload_definition: 예측기 v6 와 정의가 다른 행 {excluded['stale_workload_definition']}개를 직접 보정 계수 입력에서 제외했다 "
            "(옛 decoder_llm 백본·text_encdec decoder 128 실측; 삭제하지 않았다)"
        )

    # §7.5 — 한 software_fp 의 행으로만. 여러 개면 행이 가장 많은 것(동률이면 지문 사전순)을 쓴다.
    fp_counts: dict[str, int] = defaultdict(int)
    for r in candidates:
        fp_counts[results_io.env_fingerprint(r)["software_fp"]] += 1
    chosen_fp = None
    if fp_counts:
        chosen_fp = sorted(fp_counts.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]
        if len(fp_counts) > 1:
            dropped_fps = {fp: n for fp, n in fp_counts.items() if fp != chosen_fp}
            excluded["other_software_fp"] = sum(dropped_fps.values())
            warnings_out.append(
                f"software_fp 가 {len(fp_counts)}개 섞여 있어 행이 가장 많은 {chosen_fp}({fp_counts[chosen_fp]}행)만 썼다; "
                f"제외: {dropped_fps}"
            )
    pts: list[dict[str, Any]] = []
    for r in candidates:
        if results_io.env_fingerprint(r)["software_fp"] != chosen_fp:
            continue
        pred = (predictions_by_target.get(target) or {}).get(
            _pred_join_key(r["model"], r["workload_type"], r["batch_size"], r.get("params"))
        )
        predicted = (pred or {}).get("predicted_throughput_rps")
        if predicted is None and pred and pred.get("predicted_median_ms"):
            predicted = r["batch_size"] / (pred["predicted_median_ms"] / 1000.0)
        single, burst, steady = (r.get(k) for k in ("throughput_rps_single", "throughput_rps_burst", "throughput_rps_steady"))
        if not predicted or not single or not steady:
            excluded["no_prediction"] += 1
            continue
        pts.append(
            {
                "model": r["model"],
                "batch": r["batch_size"],
                "P": float(predicted),
                "A": float(single),
                "B": float(burst) if burst else None,
                "C": float(steady),
                "k": float(steady) / float(predicted),
                "a": float(predicted) / float(single),
                "d": float(steady) / float(single),
            }
        )

    main_pts = [p for p in pts if p["batch"] >= 8]
    small_pts = [p for p in pts if p["batch"] == 1]

    def _block(points: list[dict[str, Any]], key: str) -> dict[str, Any] | None:
        return _stats_block([p[key] for p in points], [p["model"] for p in points])

    # --- k_sus 판정 (main 구간)
    k_values = [p["k"] for p in main_pts]
    judged = _judge_near_one(k_values, [p["model"] for p in main_pts])
    main_block = _block(main_pts, "k")
    if main_block is not None:
        main_block["ci95"] = judged["ci95"]
    small_block = _block(small_pts, "k")
    if small_block is not None:
        median = small_block["median"]
        iqr = small_block["iqr"][1] - small_block["iqr"][0]
        small_block["flag"] = "small_batch_not_calibrated" if median and iqr / median > _SMALL_IQR_RATIO else None

    by_model_main: dict[str, dict[str, Any]] = {}
    by_model_small: dict[str, dict[str, Any]] = {}
    for store, points in ((by_model_main, main_pts), (by_model_small, small_pts)):
        for m in sorted({p["model"] for p in points}):
            ks = [p["k"] for p in points if p["model"] == m]
            store[m] = {"median": float(np.median(ks)), "n": len(ks)}
    medians = [v["median"] for v in by_model_main.values()]
    if len(medians) >= 2 and max(medians) - min(medians) >= _K_MODEL_RANGE_WARN:
        warnings_out.append(
            f"k_varies_by_model: 모델별 k 중앙값 범위 {max(medians) - min(medians):.3f} ≥ {_K_MODEL_RANGE_WARN} "
            "— 단일 계수 가정이 흔들린다 (모델 축이 필요할 수 있다, F5/F6)"
        )

    # --- 모델 하나씩 빼는 검증 (leave-one-model-out)
    loo: dict[str, Any] | None = None
    loo_models = sorted({p["model"] for p in main_pts})
    if len(loo_models) >= 2:
        before_all: list[float] = []
        after_all: list[float] = []
        loo_by_model: dict[str, Any] = {}
        for m in loo_models:
            others = [p["k"] for p in main_pts if p["model"] != m]
            k_m = float(np.median(others))
            held = [p for p in main_pts if p["model"] == m]
            before = [abs(p["P"] - p["C"]) / p["C"] * 100.0 for p in held]
            after = [abs(p["P"] * k_m - p["C"]) / p["C"] * 100.0 for p in held]
            before_all += before
            after_all += after
            loo_by_model[m] = {
                "k_used": k_m, "n": len(held),
                "before_mape_mean": float(np.mean(before)), "after_mape_mean": float(np.mean(after)),
            }

        def _sd(xs: list[float]) -> float | None:
            return float(np.std(xs, ddof=1)) if len(xs) > 1 else None

        loo = {
            "units": "percent (|P−C|/C × 100)",
            "n": len(before_all),
            "before_mape_mean": float(np.mean(before_all)), "before_mape_std": _sd(before_all),
            "after_mape_mean": float(np.mean(after_all)), "after_mape_std": _sd(after_all),
            "by_model": loo_by_model,
        }

    # --- pipelining_gain 은 전 구간에 같은 규칙 (B/A ≈ 1 확인용)
    pg_pts = [p for p in pts if p["B"]]
    pg = _judge_near_one([p["B"] / p["A"] for p in pg_pts], [p["model"] for p in pg_pts])

    status = judged["status"]
    block: dict[str, Any] = {
        "definition": "k = C_measured_steady / P_predicted; corrected = P * k",
        "status": status,
        "value": main_block["median"] if main_block else None,
        "applies_to": "batch_size >= 8",
        "do_not_apply": status == "insufficient",
        "main": main_block,
        "small": small_block,
        "decomposition_main": {
            "pred_over_A_median": float(np.median([p["a"] for p in main_pts])) if main_pts else None,
            "C_over_A_median": float(np.median([p["d"] for p in main_pts])) if main_pts else None,
        },
        "by_model": by_model_main,
        "by_model_small": by_model_small,
        "loo": loo,
        "pipelining_gain_check": {
            "status": pg["status"],
            "median": pg["stats"]["median"] if pg["stats"] else None,
            "ci95": pg["ci95"],
            "n_conditions": pg["stats"]["n_conditions"] if pg["stats"] else 0,
        },
        "software_fp": chosen_fp,
        "thermal_mode": "warm",
        "predictor_source": (predictor_info or {}).get("predictor_source"),
        "predictor_version": (predictor_info or {}).get("predictor_version"),
        "tau": _TAU,
        "bootstrap": {"n": _BOOTSTRAP_N, "seed": 0, "unit": "condition"},
        "sample_criterion": {"main_min_models": _MIN_MODELS, "main_min_conditions": _MIN_CONDITIONS},
        "excluded_rows": excluded,
        "n_rows_used": len(pts),
        "warnings": warnings_out,
    }
    source = block["predictor_source"]
    if not source or not (source or {}).get("commit"):
        warnings_out.append(
            "predictor_commit_unknown: 예측 json 의 predictor_source.commit 이 비어 있다 (예: B1 우회 복사본) — 그대로 기록한다"
        )
    if status == "insufficient":
        warnings_out.append(
            f"insufficient: main 구간 모델 {main_block['n_models'] if main_block else 0}개/조건 "
            f"{main_block['n_conditions'] if main_block else 0}개 (기준: 모델 ≥{_MIN_MODELS}, 조건 ≥{_MIN_CONDITIONS}) — 적용 금지"
        )
    return block


def _sustained_report_lines(target: str, block: dict[str, Any], artifact_written: bool, gpu_name: str | None) -> list[str]:
    def f(x: Any, nd: int = 3) -> str:
        return "—" if x is None else (f"{x:.{nd}f}" if isinstance(x, float) else str(x))

    lines = [f"## 직접 보정 계수 (C ÷ 예측) — {target}" + (f" ({gpu_name})" if gpu_name else "")]
    if not artifact_written:
        lines.append(
            "> ⚠️ **분석용 표 — 이 타깃은 카탈로그의 AWS 타깃이 아니라 아티팩트에 쓰지 않았다** "
            "(Colab 등은 세션마다 장비·CUDA 빌드가 달라진다, 트랩 F)."
        )
    lines.append(
        f"- 정의: k = C ÷ P (P = 예측 처리량, C = 평형 지속 처리량). 예측에 곱하면 평형 처리량. "
        f"사용 행 {block['n_rows_used']}개 (warm · 평형 판정 통과 · 격자 준수 · 한 software_fp={block['software_fp']}); 제외 {block['excluded_rows']}"
    )
    main, small = block["main"], block["small"]
    lines.append(
        f"- **판정(main, batch≥8): `{block['status']}`**, k 중앙값 = {f(block['value'])}"
        + (" — **적용 금지(insufficient)**" if block["do_not_apply"] else "")
    )
    if main:
        lines.append(
            f"  - main: 조건 {main['n_conditions']}개 / 모델 {main['n_models']}개, 중앙값 {f(main['median'])}, "
            f"평균 {f(main['mean'])} ± {f(main['std'])}, IQR [{f(main['iqr'][0])}, {f(main['iqr'][1])}], "
            f"범위 [{f(main['min'])}, {f(main['max'])}], 부트스트랩 95% CI {block['main'].get('ci95') and [round(v, 3) for v in block['main']['ci95']]}"
        )
    if small:
        lines.append(
            f"  - small(batch=1, 별도 보고): 조건 {small['n_conditions']}개, 중앙값 {f(small['median'])}, "
            f"IQR [{f(small['iqr'][0])}, {f(small['iqr'][1])}], 범위 [{f(small['min'])}, {f(small['max'])}]"
            + (f" — **{small['flag']}** (배치 1에 계수를 쓰지 말 것)" if small.get("flag") else "")
        )
    dec = block["decomposition_main"]
    lines.append(
        f"- 분해(main): k = C/P = (C/A) ÷ (P/A) — P/A 중앙값 {f(dec['pred_over_A_median'])}, "
        f"C/A 중앙값 {f(dec['C_over_A_median'])} (예측기 오차 쪽과 지속 하락 쪽을 구분)"
    )
    pgc = block["pipelining_gain_check"]
    lines.append(
        f"- pipelining_gain(B/A, 전 구간) 같은 규칙: `{pgc['status']}`, 중앙값 {f(pgc['median'])}, CI "
        f"{pgc['ci95'] and [round(v, 3) for v in pgc['ci95']]}, n={pgc['n_conditions']}"
        + (" → **B/A ≈ 1 확인** (계수에서 제외)" if pgc["status"] == "no_correction" else "")
    )
    if block["by_model"] or block["by_model_small"]:
        lines.append("")
        lines.append("| model | main k 중앙값 | n | small(b1) k 중앙값 | n |")
        lines.append("|---|---|---|---|---|")
        for m in sorted(set(block["by_model"]) | set(block["by_model_small"])):
            mm, ms = block["by_model"].get(m), block["by_model_small"].get(m)
            lines.append(
                f"| {m} | {f(mm and mm['median'])} | {mm['n'] if mm else '-'} | {f(ms and ms['median'])} | {ms['n'] if ms else '-'} |"
            )
        lines.append("")
    loo = block["loo"]
    if loo:
        lines.append(
            f"- 모델 하나씩 빼는 검증(LOO, main): 오차율 보정 전 {f(loo['before_mape_mean'], 1)}% ± {f(loo['before_mape_std'], 1)}% → "
            f"보정 후 {f(loo['after_mape_mean'], 1)}% ± {f(loo['after_mape_std'], 1)}% (n={loo['n']} 조건)"
        )
        for m, v in loo["by_model"].items():
            lines.append(
                f"  - {m} 제외 학습 k={f(v['k_used'])}: {f(v['before_mape_mean'], 1)}% → {f(v['after_mape_mean'], 1)}% (n={v['n']})"
            )
    else:
        lines.append("- 모델 하나씩 빼는 검증: main 구간 모델이 2개 미만이라 건너뜀")
    lines.append(
        f"- τ={_TAU}, 부트스트랩 {_BOOTSTRAP_N}회(조건 단위 재표본, seed 0), IQR/중앙값 {_SMALL_IQR_RATIO}, 모델 범위 {_K_MODEL_RANGE_WARN}, "
        f"샘플 기준(모델 ≥{_MIN_MODELS}, 조건 ≥{_MIN_CONDITIONS}) 은 **모두 임의로 정한 값이다** (M3)."
    )
    src = block.get("predictor_source") or {}
    lines.append(f"- 예측기: commit={src.get('commit')!r}, dirty={src.get('dirty')!r}, version={block.get('predictor_version')!r}")
    for w in block["warnings"]:
        lines.append(f"- ⚠️ {w}")
    lines.append("")
    return lines


# --------------------------------------------------------------------------
# 메인
# --------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> None:
    args = _parse_args(argv)

    cat = catalog_module.load_catalog(args.catalog)
    if args.calibration_models is None or args.holdout_models is None:
        if args.calibration_models is None:
            calibration_models = catalog_module.model_ids_by_roles(cat, ["calibration"])
            print(f"--calibration-models 생략 — 카탈로그에서 읽음: {calibration_models}")
        if args.holdout_models is None:
            holdout_models = catalog_module.model_ids_by_roles(cat, ["holdout"])
            print(f"--holdout-models 생략 — 카탈로그에서 읽음: {holdout_models}")
    if args.calibration_models is not None:
        calibration_models = _split_csv(args.calibration_models)
    if args.holdout_models is not None:
        holdout_models = _split_csv(args.holdout_models)

    overlap = set(calibration_models) & set(holdout_models)
    if overlap:
        _fatal(f"--calibration-models 와 --holdout-models 에 같은 모델이 있습니다: {sorted(overlap)} (K2)")
    role_models = set(calibration_models) | set(holdout_models)

    result_paths = results_io.expand_patterns(args.results)
    prediction_paths = results_io.expand_patterns(args.predictions)
    input_is_synthetic = any(
        results_io.is_synthetic(p) for p in result_paths + prediction_paths
    )

    # E5 — 합성 입력이면 기본 out-dir을 바꾼다. 사용자가 --out-dir을 명시하면 그게 우선한다.
    out_dir = Path(args.out_dir) if args.out_dir is not None else results_io.default_out_dir(input_is_synthetic)
    out_dir.mkdir(parents=True, exist_ok=True)
    if input_is_synthetic:
        moved = results_io.migrate_stray_outputs(Path("results"), out_dir, _OUTPUT_GLOB_PATTERNS)
        if moved:
            print(
                f"경고(E5): results/ 최상위에 있던 이전 산출물을 {out_dir}/ 로 이동했습니다: {moved}",
                file=sys.stderr,
            )

    rows = results_io.load_rows(result_paths, allow_synthetic=args.allow_synthetic)
    deduped, dropped_rows = results_io.dedupe_latest_detailed(rows)
    all_predictions_by_target = results_io.load_predictions(prediction_paths, allow_synthetic=args.allow_synthetic)
    predictions_by_target, prediction_error_counts = _split_predictions_by_status(all_predictions_by_target)

    # 역할(calibration/holdout)에 속한 모델의 행만 이 도구의 "입력"이다 (인수기준 19의 분모).
    deduped_role_rows = [r for r in deduped if r.get("model") in role_models]
    dup_dropped_by_target: dict[str, int] = defaultdict(int)
    for r in dropped_rows:
        if r.get("model") in role_models:
            dup_dropped_by_target[r.get("target_instance")] += 1

    targets = sorted(
        {r["target_instance"] for r in deduped_role_rows if r.get("model") in calibration_models and r.get("target_instance")}
    )
    if not targets:
        _fatal("calibration 모델의 실측 행에 target_instance가 없습니다 — 계수를 계산할 수 없습니다 (K4)")

    # ---- 타깃별 1차 분해: off_grid/oom/measure_error/ok, calib_ok_t/holdout_ok_t (E3) ----
    per_target: dict[str, dict[str, Any]] = {}
    for target in targets:
        rows_t_all = [r for r in deduped_role_rows if r["target_instance"] == target]
        off_grid_t = [r for r in rows_t_all if not _is_grid_compliant(r)]
        grid_t = [r for r in rows_t_all if _is_grid_compliant(r)]
        oom_t = [r for r in grid_t if r.get("status") == "oom"]
        measure_error_t = [r for r in grid_t if r.get("status") not in ("ok", "oom")]
        ok_t = [r for r in grid_t if r.get("status") == "ok"]
        calib_ok_t = [r for r in ok_t if r["model"] in calibration_models]
        holdout_ok_t = [r for r in ok_t if r["model"] in holdout_models]
        per_target[target] = {
            "rows_t_all": rows_t_all,
            "off_grid_t": off_grid_t,
            "oom_t": oom_t,
            "measure_error_t": measure_error_t,
            "calib_ok_t": calib_ok_t,
            "holdout_ok_t": holdout_ok_t,
        }

    if not any(per_target[t]["calib_ok_t"] for t in targets):
        _fatal("calibration 모델의 성공(ok) 실측 행이 하나도 없습니다 — 계수를 계산할 수 없습니다 (K4)")

    off_grid_total = sum(len(per_target[t]["off_grid_t"]) for t in targets)
    if off_grid_total:
        print(f"경고: params가 검증 격자값과 달라 계수 계산에서 제외한 행 {off_grid_total}개 (트랩 I)", file=sys.stderr)

    calib_ok_all = [r for t in targets for r in per_target[t]["calib_ok_t"]]  # E2 — pipelining 전 타깃 합산용
    calib_workload_types = sorted({r["workload_type"] for r in calib_ok_all})
    run_stage = args.run_stage or ("stage1" if len(calib_workload_types) == 1 else "stage2")
    n_wt = len(calib_workload_types)

    # ---- 가설 1 (pipelining) — 전 타깃 공통으로 적합해도 된다 (E2). 이탈 판정은
    #      workload_type과 target 각각으로 본다. ----
    pipelining_pts, pipelining_missing, pipelining_total = _pipelining_points(calib_ok_all, predictions_by_target)
    pipelining_judge = _fit_and_judge(
        pipelining_pts, n_wt, pipelining_missing, pipelining_total, divergence_fields=["workload_type", "target"]
    )
    pipelining_form = {"accepted": "single_variable_fit", "rejected": "table_by_workload_batch"}.get(
        pipelining_judge["verdict"], "table_by_batch"
    )
    if pipelining_form == "single_variable_fit":
        pipelining_judge["fit_targets"] = targets  # E2 — 적합에 쓴 타깃 목록을 남긴다

    _plot_hypothesis(
        out_dir / "hypothesis_pipelining.png",
        "Hypothesis 1: pipelining_gain (A->B) - is an architecture axis needed?",
        pipelining_pts,
        pipelining_judge,
        xlabel="host_enqueue_raw_ms / predicted_e2e_ms",
        ylabel="throughput_rps_burst / throughput_rps_single",
        color_by="model",
    )

    # ---- 가설 2 (throttle) — 타깃마다 따로 (E1). ----
    throttle_pts_by_target: dict[str, list[dict[str, Any]]] = {}
    throttle_judge_by_target: dict[str, dict[str, Any]] = {}
    for target in targets:
        rows_t = per_target[target]["calib_ok_t"]
        n_wt_t = len({r["workload_type"] for r in rows_t})
        pts, missing_t, total_t = _throttle_points(rows_t, predictions_by_target)
        judge_t = _fit_and_judge(pts, n_wt_t, missing_t, total_t, divergence_fields=["workload_type"])
        throttle_pts_by_target[target] = pts
        throttle_judge_by_target[target] = judge_t
        # 인수기준 17 — 이 타깃의 throttle 계산에 실제로 쓰인 행의 target_instance 집합을 눈으로 확인한다.
        used_targets = sorted({p["target"] for p in pts})
        print(f"[debug] throttle({target}): 계산에 쓴 포인트 {len(pts)}개, target_instance 집합={used_targets}")

    _plot_hypothesis_by_target(
        out_dir / "hypothesis_throttle.png",
        "Hypothesis 2: throttle_ratio (B->C) - is an architecture axis needed? (per target)",
        throttle_pts_by_target,
        throttle_judge_by_target,
        xlabel="kernel_sum_ms / predicted_e2e_ms",
        ylabel="throughput_rps_steady / throughput_rps_burst",
    )

    # ---- 11 §7 직접 보정 계수 (타깃별). 역할 구분 없이 calibration+holdout+coverage 전부를 쓴다.
    sustained_universe = set(catalog_module.model_ids_by_roles(cat, ["calibration", "holdout", "coverage"])) | role_models
    catalog_instances = {t["instance"] for t in cat.get("targets", [])}
    predictor_info_by_target = _prediction_sources(prediction_paths)
    sustained_by_target: dict[str, dict[str, Any]] = {}
    for target in targets:
        sustained_by_target[target] = _compute_sustained_correction(
            target,
            deduped,
            predictions_by_target,
            sustained_universe,
            args.allow_env_mismatch,
            predictor_info_by_target.get(target),
        )

    generated_at = datetime.datetime.now(datetime.timezone.utc).isoformat()
    report_lines: list[str] = []
    report_lines.append(
        f"# 처리량 보정 계수 + 가설 검증 — run_stage={run_stage}, "
        f"입력={'합성 픽스처' if input_is_synthetic else '실제 GPU 실측'}"
    )
    report_lines.append("")
    report_lines.append("> " + "  \n> ".join(results_io.DEFINITION_LINES))  # 11 §10
    if input_is_synthetic:
        report_lines.append("")
        report_lines.append("> ⚠️ **이 리포트는 `--allow-synthetic` 으로 합성 데이터를 받아들여 만들어졌다 — 실제 결론이 아니다.**")
    if run_stage == "stage1":
        report_lines.append("")
        report_lines.append("> **1차 실행 — 이 아티팩트는 계수 확정본이 아니다 (파이프라인 결함을 찾는 것이 목적).**")
    report_lines.append("")
    report_lines.append(f"생성 시각: {generated_at}")
    report_lines.append(f"calibration_models: {calibration_models}")
    report_lines.append(f"holdout_models: {holdout_models}")
    report_lines.append(f"타깃: {targets}")
    report_lines.append(f"중복으로 버린 실측 행(전체): {sum(dup_dropped_by_target.values())}")
    report_lines.append("")
    for target in targets:
        gpu_for_report = next((r.get("gpu_name") for r in per_target[target]["calib_ok_t"] if r.get("gpu_name")), None)
        report_lines.extend(
            _sustained_report_lines(target, sustained_by_target[target], target in catalog_instances, gpu_for_report)
        )
    report_lines.append("## 참고 (구 방식: pipelining_gain × throttle_ratio — 11에서 직접 보정 계수로 대체)")
    report_lines.append("")
    report_lines.append("## 가설 검증")
    report_lines.append(
        f"- 가설 1 (pipelining, 전 타깃 공통): verdict=**{pipelining_judge['verdict']}**, "
        f"residual_std_ratio={pipelining_judge.get('residual_std_ratio')}, "
        f"y_range={pipelining_judge.get('y_range')}, n={pipelining_judge.get('n_points')}"
    )
    report_lines.append(f"  - {pipelining_judge.get('reason') or pipelining_judge.get('note')}")
    if pipelining_judge.get("y_range_warning"):
        report_lines.append(f"  - ⚠️ {pipelining_judge['y_range_warning']}")
    for target in targets:
        jt = throttle_judge_by_target[target]
        report_lines.append(
            f"- 가설 2 (throttle, {target}): verdict=**{jt['verdict']}**, "
            f"residual_std_ratio={jt.get('residual_std_ratio')}, y_range={jt.get('y_range')}, n={jt.get('n_points')}"
        )
        report_lines.append(f"  - {jt.get('reason') or jt.get('note')}")
        if jt.get("y_range_warning"):
            report_lines.append(f"  - ⚠️ {jt['y_range_warning']}")
    report_lines.append(
        f"- 임계값 {_DEFAULT_HYPOTHESIS_THRESHOLD} 은 **임의로 정한 값이다** (M3, §5.2) — "
        "표본이 작아 통계적 유의성 검정을 하지 않았다 (트랩 F)."
    )
    report_lines.append("")
    report_lines.append("![hypothesis pipelining](hypothesis_pipelining.png)")
    report_lines.append("![hypothesis throttle](hypothesis_throttle.png)")
    report_lines.append("")

    for target in targets:
        pt = per_target[target]
        rows_t = pt["calib_ok_t"]
        pipelining_by_batch, throttle_by_batch, pipelining_spread, throttle_spread, calibration_rows = (
            _model_agnostic_by_batch(rows_t)
        )
        # E2 — fallback 표는 타깃별 rows_t로만 만든다 (전 타깃 공통 값을 재사용하지 않는다).
        pipelining_by_wt_batch, _ = _workload_batch_table(rows_t) if pipelining_form == "table_by_workload_batch" else ({}, {})
        throttle_judge_t = throttle_judge_by_target[target]
        throttle_form_t = {"accepted": "single_variable_fit", "rejected": "table_by_workload_batch"}.get(
            throttle_judge_t["verdict"], "table_by_batch"
        )
        _, throttle_by_wt_batch = _workload_batch_table(rows_t) if throttle_form_t == "table_by_workload_batch" else ({}, {})

        holdout_rows_t = pt["holdout_ok_t"]
        holdout_result = _holdout_validation(
            holdout_rows_t,
            predictions_by_target,
            pipelining_form,
            pipelining_by_batch,
            pipelining_by_wt_batch,
            pipelining_judge,
            throttle_form_t,
            throttle_by_batch,
            throttle_by_wt_batch,
            throttle_judge_t,
        )

        if pipelining_form == "single_variable_fit":
            pipelining_block = {
                "form": "single_variable_fit",
                "feature": "host_enqueue_raw_ms/predicted_e2e_ms",
                "fit": {
                    "slope": pipelining_judge["slope"],
                    "intercept": pipelining_judge["intercept"],
                    "equation": pipelining_judge["fit"],
                },
                "fit_targets": pipelining_judge.get("fit_targets", targets),
            }
        elif pipelining_form == "table_by_workload_batch":
            pipelining_block = {
                "form": "table_by_workload_batch",
                "by_workload_batch": {
                    wt: {str(b): v for b, v in batch_map.items()} for wt, batch_map in pipelining_by_wt_batch.items()
                },
            }
        else:
            pipelining_block = {
                "form": "table_by_batch",
                "by_batch": {str(b): v for b, v in pipelining_by_batch.items()},
                "model_spread": {str(b): v for b, v in pipelining_spread.items()},
            }

        if throttle_form_t == "single_variable_fit":
            throttle_block = {
                "form": "single_variable_fit",
                "feature": "kernel_sum_ms/predicted_e2e_ms",
                "fit": {
                    "slope": throttle_judge_t["slope"],
                    "intercept": throttle_judge_t["intercept"],
                    "equation": throttle_judge_t["fit"],
                },
            }
        elif throttle_form_t == "table_by_workload_batch":
            throttle_block = {
                "form": "table_by_workload_batch",
                "by_workload_batch": {
                    wt: {str(b): v for b, v in batch_map.items()} for wt, batch_map in throttle_by_wt_batch.items()
                },
            }
        else:
            throttle_block = {
                "form": "table_by_batch",
                "by_batch": {str(b): v for b, v in throttle_by_batch.items()},
                "model_spread": {str(b): v for b, v in throttle_spread.items()},
            }

        gpu_name = next((r.get("gpu_name") for r in rows_t if r.get("gpu_name")), None)
        duration_sample = next((r.get("sustained_duration_s") for r in rows_t if r.get("sustained_duration_s")), None)
        window_sample = next((r.get("sustained_window_s") for r in rows_t if r.get("sustained_window_s")), None)

        excluded_rows_t = {
            "duplicate": dup_dropped_by_target.get(target, 0),
            "oom": len(pt["oom_t"]),
            "measure_error": len(pt["measure_error_t"]),
            "prediction_error": prediction_error_counts.get(target, 0),
            "off_grid_params": len(pt["off_grid_t"]),
            "holdout_skipped_no_prediction": holdout_result["skipped_no_prediction"],
            "holdout_skipped_no_coefficient": holdout_result["skipped_no_coefficient"],
        }
        # 인수기준 19 — (dup+off_grid+oom+measure_error+ok) 가 그 타깃의 전체 입력 행 수와 맞는다.
        total_input_t = len(pt["rows_t_all"]) + dup_dropped_by_target.get(target, 0)
        reconciled = (
            excluded_rows_t["duplicate"]
            + excluded_rows_t["off_grid_params"]
            + excluded_rows_t["oom"]
            + excluded_rows_t["measure_error"]
            + len(pt["calib_ok_t"])
            + len(pt["holdout_ok_t"])
        )
        print(f"[debug] {target}: 입력 {total_input_t}행 = 제외 합계 {reconciled}행 (일치={total_input_t == reconciled})")

        artifact = {
            "schema_version": 1,
            "target_instance": target,
            "gpu_name": gpu_name,
            "method": "measured_sustained_ratio",
            "measurement_duration_s": duration_sample,
            "measurement_window_s": window_sample,
            "pipelining_gain": pipelining_block,
            "throttle_ratio": throttle_block,
            "calibration_models": calibration_models,
            "calibration_rows": calibration_rows,
            "holdout_models": holdout_models,
            "holdout_rows": holdout_result["holdout_rows"],
            "holdout_mape_before": holdout_result["holdout_mape_before"],
            "holdout_mape_after": holdout_result["holdout_mape_after"],
            "holdout_mpe_before": holdout_result["holdout_mpe_before"],
            "holdout_mpe_after": holdout_result["holdout_mpe_after"],
            "holdout_improved": holdout_result["holdout_improved"],
            "holdout_per_batch": holdout_result["per_batch"],
            "run_stage": run_stage,
            "input_is_synthetic": input_is_synthetic,
            "excluded_rows": excluded_rows_t,
            "hypothesis_single_variable": {
                "pipelining": pipelining_judge,
                "throttle": throttle_judge_t,
            },
            "interpolation_rule": (
                "측정되지 않은 배치는 인접한 두 배치의 로그 선형 보간. 격자 밖은 가장 가까운 "
                "끝값으로 clamp (외삽 금지). calibrate.py는 이 규칙을 적용하지 않는다 — 문서로만 남긴다 (§4)."
            ),
            "application": (
                "sustained_rps = (batch_size / predicted_median_ms * 1000) * pipelining_gain * throttle_ratio"
            ),
            "generated_at": generated_at,
            "source_results": [str(p) for p in result_paths],
            "source_predictions": [str(p) for p in prediction_paths],
        }

        # 11 트랩 F — AWS 타깃(카탈로그에 등록된 인스턴스)만 아티팩트에 쓴다. Colab 등은 분석용 표로만 낸다.
        if target in catalog_instances:
            artifact["sustained_correction"] = sustained_by_target[target]

        artifact_path = out_dir / f"throughput_calibration_{target}.json"
        artifact_path.write_text(json.dumps(artifact, indent=2, default=str, ensure_ascii=False), encoding="utf-8")
        print(f"작성: {artifact_path}")

        report_lines.append(f"## {target}" + (f" ({gpu_name})" if gpu_name else ""))
        report_lines.append(f"- calibration_rows={calibration_rows}, holdout_rows={holdout_result['holdout_rows']}")
        report_lines.append(f"- excluded_rows={excluded_rows_t} (입력 {total_input_t}행과 합계 일치={total_input_t == reconciled})")
        report_lines.append(
            f"- holdout MAPE 보정 전 → 후: {holdout_result['holdout_mape_before']} → "
            f"{holdout_result['holdout_mape_after']} (improved={holdout_result['holdout_improved']})"
        )
        spread_warnings = [
            b for b, s in {**pipelining_spread, **throttle_spread}.items() if s > _MODEL_SPREAD_WARN_THRESHOLD
        ]
        if spread_warnings:
            report_lines.append(
                f"- ⚠️ model_spread가 {_MODEL_SPREAD_WARN_THRESHOLD}를 넘는 배치: {sorted(set(spread_warnings))} "
                "— 모델 무관 계수라는 전제가 이 배치들에서 흔들린다."
            )
        else:
            report_lines.append(f"- model_spread 전부 {_MODEL_SPREAD_WARN_THRESHOLD} 이내.")
        report_lines.append("")

    report_path = out_dir / "calibration_report.md"
    report_path.write_text("\n".join(report_lines) + "\n", encoding="utf-8")
    print(f"작성: {report_path}")


if __name__ == "__main__":
    main()
