"""예측 처리량 vs 실측 처리량 (명령서 04). CPU에서 돈다.

D4의 유일한 예외 — 이 파일만 `eager_runtime` 을 import한다. 그것도 `--predictions` 가
주어지면 아예 import하지 않는다 (import는 실제로 예측이 필요할 때만, 지연 임포트로 한다).
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

from common import results_io

_REPO_ROOT = Path(__file__).resolve().parents[1]  # analysis/ 의 상위 = 저장소 루트

# 이 하네스는 CloudGPUFit 저장소 밖(같은 레벨)에 있다. 예측기 위치는 아래 순서로 찾는다:
#   1) --eager-runtime-root
#   2) $CLOUDGPUFIT_ROOT/orchestrator/eager_runtime
#   3) <이 파일의 상위 폴더>/CloudGPUFit/orchestrator/eager_runtime
# 실행 위치(cwd)와 무관하게 동작하도록 파일 위치 기준으로 해석한다.
_EAGER_RUNTIME_SUBPATH = Path("orchestrator") / "eager_runtime"


def _default_eager_runtime_root() -> Path:
    env_root = os.environ.get("CLOUDGPUFIT_ROOT")
    if env_root:
        return Path(env_root).expanduser().resolve() / _EAGER_RUNTIME_SUBPATH
    return (_REPO_ROOT.parent / "CloudGPUFit" / _EAGER_RUNTIME_SUBPATH).resolve()


def _predictor_source(eager_runtime_root: str | Path, target: str | None = None) -> dict[str, Any]:
    """예측값을 낸 CloudGPUFit 커밋을 기록한다 — 저장소가 나뉘어 재현성을 따로 남겨야 한다.

    12 §6.1 — 11 트랩 G 가 요구한 정보를 더한다: 브랜치 이름, 타깃 manifest 의 predictor_version,
    first_token_calibration 파일 존재 여부(manifest 가 가리키지만 파일이 없으면 보정 없이 예측이 나간다).
    """
    root = Path(eager_runtime_root).resolve()
    info: dict[str, Any] = {"eager_runtime_root": str(root), "commit": None, "dirty": None, "branch": None}
    try:
        commit = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "HEAD"],
            capture_output=True, text=True, timeout=10, check=True,
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "--no-optional-locks", "-C", str(root), "status", "--porcelain", "--", "."],
            capture_output=True, text=True, timeout=10, check=True,
        ).stdout.strip()
        branch = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "--abbrev-ref", "HEAD"],
            capture_output=True, text=True, timeout=10, check=True,
        ).stdout.strip()
        info["commit"] = commit or None
        info["dirty"] = bool(dirty)
        info["branch"] = branch or None
    except Exception as exc:  # noqa: BLE001 — 기록 실패가 예측을 막으면 안 된다
        info["error"] = f"{type(exc).__name__}: {exc}"
    if target:
        target_dir = root / "targets" / target
        try:
            manifest = json.loads((target_dir / "runtime_manifest.json").read_text(encoding="utf-8"))
            info["predictor_version"] = manifest.get("predictor_version")
            ft_name = (manifest.get("environment") or {}).get("EAGER_FIRST_TOKEN_CALIBRATION_FILE")
            info["first_token_calibration_file"] = ft_name
            info["first_token_calibration_exists"] = (
                bool((target_dir / ft_name).is_file()) if ft_name else False
            )
        except Exception as exc:  # noqa: BLE001
            info["predictor_version"] = None
            info["manifest_error"] = f"{type(exc).__name__}: {exc}"
    return info


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="예측 처리량 vs 실측 처리량 대조 리포트")
    p.add_argument(
        "--results",
        required=True,
        nargs="+",
        help="03이 만든 jsonl. 콤마로 여러 개 또는 인자를 여러 개로(16), 각 항목은 glob 패턴 허용",
    )
    p.add_argument(
        "--target",
        default=None,
        help="생략 시 각 행의 target_instance 별로 묶어 타깃마다 리포트를 만든다",
    )
    p.add_argument(
        "--eager-runtime-root",
        default=None,
        help="예측기 경로. 생략 시 $CLOUDGPUFIT_ROOT 또는 ../CloudGPUFit 아래 orchestrator/eager_runtime",
    )
    p.add_argument(
        "--predictions",
        default=None,
        help="예측을 미리 뽑아둔 json (results/predictions_<target>.json 형식). "
        "주어지면 예측기를 import조차 하지 않는다",
    )
    p.add_argument("--allow-synthetic", action="store_true", help="합성 입력 허용 (테스트 전용, 트랩 G)")
    p.add_argument("--out-dir", default=None, help="기본값: results_io.default_out_dir() (08 §11 E5)")
    return p.parse_args(argv)


def _fatal(message: str) -> None:
    print(f"compare.py: {message}", file=sys.stderr)
    sys.exit(1)


# --------------------------------------------------------------------------
# 예측용 조인 키 — target_instance를 뺀다 (한 리포트 = 하나의 target 안에서만 쓴다).
# results_io.join_key 는 target_instance를 포함하므로(04/06/07 공용 조인 키) 여기서는 쓰지 않는다.
# --------------------------------------------------------------------------


def _pred_key(row_or_pred: dict[str, Any]) -> tuple:
    return (
        row_or_pred.get("model"),
        row_or_pred.get("workload_type") or row_or_pred.get("type"),
        row_or_pred.get("batch_size"),
        results_io.params_key(row_or_pred.get("params")),
    )


def _group_by_target(
    rows: list[dict[str, Any]], explicit_target: str | None
) -> dict[str, list[dict[str, Any]]]:
    if explicit_target:
        return {explicit_target: rows}

    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    skipped = 0
    for r in rows:
        t = r.get("target_instance")
        if not t:
            skipped += 1
            continue
        groups[t].append(r)
    if skipped:
        print(
            f"경고: target_instance가 없는 실측 행 {skipped}개는 --target 없이는 "
            "어느 리포트에도 넣을 수 없어 건너뜁니다.",
            file=sys.stderr,
        )
    return dict(groups)


# --------------------------------------------------------------------------
# 예측값 생성 (§4) — 이 함수들만 eager_runtime을 만진다
# --------------------------------------------------------------------------


def _import_eager_runtime(eager_runtime_root: str):
    root = Path(eager_runtime_root).resolve()
    if not root.is_dir():
        _fatal(f"--eager-runtime-root 경로가 없습니다: {root}")
    parent = str(root.parent)
    if parent not in sys.path:
        sys.path.insert(0, parent)
    try:
        from eager_runtime import available_targets, predict_runtime  # noqa: PLC0415
    except Exception as exc:  # noqa: BLE001
        _fatal(f"eager_runtime import 실패: {type(exc).__name__}: {exc}")
        raise  # pragma: no cover - _fatal exits
    return predict_runtime, available_targets


def _request_for_row(r: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """실측 행 → 예측기 요청 (14-B §2.1). (요청, 건너뜀 사유 | None).

    - 1라운드 행: 예전과 똑같다 (`model_config` 를 싣지 않는다 — 기존 예측값·캐시가 바뀌지 않는다).
    - generate 행: `params.mode="generate"`, `<seq_len|encoder_seq_len>`, `max_new_tokens`, 그리고 **행에 저장된 `model_config` 를
      그대로** 넘긴다 (14-A §6). Hub 에서 받지 않는다 — 실측과 예측이 같은 구조를 쓴다. 행에 없으면 그 행은 제외한다.
    - v7 forward(이미지) 행: `model_config` 가 있으면 넘긴다. `params.resolution` 그대로.
    """
    request: dict[str, Any] = {
        "model": r.get("model"),
        "type": r.get("workload_type"),
        "dtype": "fp16",
        "batch_size": r.get("batch_size"),
        "params": r.get("params") or {},
    }
    if results_io.is_generate_row(r):
        if not r.get("model_config"):
            return request, {
                "status": "skipped",
                "skip_reason": "model_config_missing",
                "error": "행에 model_config 가 없어 예측하지 않았다 (14-B §2.1: Hub 에서 받지 않는다)",
                "error_type": "model_config_missing",
            }
        request["params"] = {**(r.get("params") or {}), "mode": "generate"}
        request["model_config"] = r["model_config"]
    elif results_io.is_round2_row(r) and r.get("model_config"):
        request["model_config"] = r["model_config"]
    return request, None


def _predict_for_target(
    rows: list[dict[str, Any]],
    target: str,
    eager_runtime_root: str,
) -> dict[tuple, dict[str, Any]]:
    """유니크한 (model, workload_type, batch_size, params) 조합마다 딱 한 번만 예측한다 (트랩 E)."""
    predict_runtime, available_targets = _import_eager_runtime(eager_runtime_root)

    installed = available_targets()
    if target not in installed:
        _fatal(
            f"target={target!r} 은 설치된 프로파일이 아닙니다. 설치된 목록: {installed}"
        )

    unique: dict[tuple, dict[str, Any]] = {}
    for r in rows:
        key = _pred_key(r)
        unique.setdefault(key, r)

    predictions: dict[tuple, dict[str, Any]] = {}
    total = len(unique)
    for i, (key, r) in enumerate(unique.items(), start=1):
        print(
            f"[예측 {i}/{total}] model={r.get('model')} batch={r.get('batch_size')} "
            f"target={target}..."
        )
        request, skip = _request_for_row(r)
        if skip is not None:
            predictions[key] = skip  # 14-B §2.1 — config 없는 generate 행은 Hub 에서 받지 않고 제외한다
            continue
        # C3 — predict_runtime()을 호출만 한다. raise_on_error=True를 주지 않는다.
        pred = predict_runtime(request, target=target)
        predictions[key] = pred
    return predictions


def _load_predictions_file(
    paths: list[Path], *, allow_synthetic: bool
) -> tuple[str | None, dict[tuple, dict[str, Any]]]:
    """results_io.load_predictions 를 씀 — 04가 저장한 파일 하나엔 타깃이 하나뿐이라고 가정한다."""
    by_target = results_io.load_predictions(paths, allow_synthetic=allow_synthetic)
    if not by_target:
        return None, {}
    if len(by_target) > 1:
        _fatal(f"--predictions 파일에 타깃이 여럿입니다({list(by_target)}) — 파일 하나에 타깃 하나를 기대합니다")
    target = next(iter(by_target))
    return target, by_target[target]


def _save_predictions_file(
    path: Path,
    target: str,
    rows: list[dict[str, Any]],
    predictions: dict[tuple, dict[str, Any]],
    predictor_source: dict[str, Any] | None = None,
) -> None:
    unique: dict[tuple, dict[str, Any]] = {}
    for r in rows:
        key = _pred_key(r)
        if key in unique:
            continue
        unique[key] = r

    entries = []
    for key, r in unique.items():
        entry = {
            "model": r.get("model"),
            "workload_type": r.get("workload_type"),
            "batch_size": r.get("batch_size"),
            "params": r.get("params") or {},
            "prediction": predictions.get(key, {}),
        }
        if results_io.is_generate_row(r):
            # 14-B §2.1 — 캐시 키(`_pred_key`)는 params 를 이미 포함하고 generate 행의 params 에는 max_new_tokens 가 들어 있다.
            # 읽는 사람이 알아보도록 mode 도 남긴다 (generate 행에만 — 1라운드 캐시 형식은 그대로).
            entry["mode"] = "generate"
            entry["max_new_tokens"] = (r.get("params") or {}).get("max_new_tokens")
        entries.append(entry)
    payload = {
        "target": target,
        "predictor_source": predictor_source,
        # 11 트랩 G / 12 §6.1 — calibrate 가 아티팩트에 적는 값. manifest 에서 읽은 예측기 버전.
        "predictor_version": (predictor_source or {}).get("predictor_version"),
        "entries": entries,
    }
    path.write_text(json.dumps(payload, indent=2, default=str, ensure_ascii=False), encoding="utf-8")


# --------------------------------------------------------------------------
# 오차 지표 (§6) + 조인 결과 조립
# --------------------------------------------------------------------------


def _num(x: Any) -> float | None:
    if x is None:
        return None
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    if v != v:  # NaN
        return None
    return v


def _pct_error(predicted: float | None, measured: float | None) -> float | None:
    """부호를 유지한다 (M3/§6) — 과대/과소 추정을 구분해야 한다."""
    if predicted is None or measured is None or measured == 0:
        return None
    return (predicted - measured) / measured * 100.0


def _ratio(predicted: float | None, measured: float | None) -> float | None:
    if predicted is None or measured is None or measured == 0:
        return None
    return predicted / measured


def _breakdown(pred: dict[str, Any]) -> dict[str, Any]:
    return pred.get("breakdown") or {}


_FALLBACK_TEXT = "only Prefill latency is predicted"


def _prediction_exclusion(pred: dict[str, Any], is_generate: bool) -> str | None:
    """generate 행에 대한 예측이 **대체 예측(prefill 만)** 이면 사유, 아니면 None (14-B §2.3, 트랩 D).

    예측기 표시 방법 (CloudGPUFit `c153bb2` `eager_runtime/generate/service.py` 의 `fallback_result`, 해당 파일 안 `FALLBACK_WARNING` 등):
    `prediction_scope == "generate_prefill_fallback"`, `generation_coverage == "prefill_only"`, `decode_included == False`,
    `generate_fallback_reason`, (타깃에 generate 산출물이 없으면) `generate_target_status == "validation_pending_forward_graph"`,
    warnings 에 "...only Prefill latency is predicted...". 하나라도 걸리면 제외한다.
    """
    if not is_generate or pred.get("status") != "ok":
        return None
    warnings = " ".join(str(w) for w in (pred.get("warnings") or []))
    if (
        pred.get("prediction_scope") != "generate_request_e2e"
        or pred.get("decode_included") is False
        or pred.get("generation_coverage") == "prefill_only"
        or pred.get("generate_target_status") == "validation_pending_forward_graph"
        or pred.get("generate_fallback_reason")
        or _FALLBACK_TEXT in warnings
    ):
        return "prefill_fallback"
    return None


def _build_joined_rows(
    rows: list[dict[str, Any]], predictions: dict[tuple, dict[str, Any]]
) -> list[dict[str, Any]]:
    joined = []
    # 10 §7 — 정렬은 model -> batch_size (모델이 둘 이상이면 같은 배치가 모델별로 묶여 나온다)
    # 2026-11-09: 같은 모델의 params(입력 길이 등)별 행이 섞이지 않게 model -> params -> batch_size.
    # params 가 모두 비어 있으면 예전 순서와 같다.
    def _sort_key(r: dict[str, Any]) -> tuple:
        params = r.get("params") or {}
        return (
            str(r.get("model") or ""),
            tuple((k, params[k]) for k in sorted(params)),
            r.get("batch_size") or 0,
        )

    for r in sorted(rows, key=_sort_key):
        pred = predictions.get(_pred_key(r), {"status": "error", "error": "no prediction found"})
        pred_status = pred.get("status")
        pred_ok = pred_status == "ok"
        meas_ok = r.get("status") == "ok"
        # 12 §5 — 실측 행의 정의가 예측기 v6 와 다르면 대조는 무효다. 행은 지우지 않고 표시하며 오차 계산에서만 뺀다.
        # generate 행은 generate 예측과 대조하므로 `generate_request_e2e_v1` 이면 현재 정의다 (14-B §2.3).
        stale = not results_io.definition_matches_prediction(r)
        is_gen = results_io.is_generate_row(r)
        # 14-B §2.3 — 예측기가 prefill 대체 예측을 낸 행은 generate 실측과 비교하면 오차가 수십 배로 보인다 (트랩 D) → 제외
        excluded_reason = _prediction_exclusion(pred, is_gen)
        comparable = pred_ok and meas_ok and not stale and excluded_reason is None
        both_ok = comparable

        bd = _breakdown(pred) if pred_ok else {}
        predicted_throughput = _num(pred.get("predicted_throughput_rps")) if pred_ok else None
        predicted_median = _num(pred.get("predicted_median_ms")) if pred_ok else None
        predicted_p90 = _num(pred.get("predicted_p90_ms")) if pred_ok else None

        measured_single = _num(r.get("throughput_rps_single"))
        measured_steady = _num(r.get("throughput_rps_steady"))
        # 14-B §2.2 — generate 분해: prefill(TTFT)·decode·토큰당(TPOT). 오차 정의는 같다 (예측 − 실측) ÷ 실측
        pred_prefill = _num(bd.get("prefill_ms")) if is_gen else None
        pred_decode = _num(bd.get("decode_ms")) if is_gen else None
        decode_steps = _num(bd.get("decode_steps")) if is_gen else None
        pred_tpot = (pred_decode / decode_steps) if pred_decode is not None and decode_steps else None
        meas_ttft = _num(r.get("ttft_median_ms"))
        meas_decode = _num(r.get("decode_median_ms"))
        meas_tpot = _num(r.get("tpot_median_ms"))
        kind, slo_latency = results_io.slo_latency(r)
        measured_median = _num(r.get("latency_median_ms"))
        measured_p90 = _num(r.get("latency_p90_ms"))
        measured_h2d = _num(r.get("h2d_median_ms"))
        measured_d2h = _num(r.get("d2h_median_ms"))
        measured_compute = _num(r.get("compute_median_ms"))

        kernel_sum = _num(bd.get("kernel_sum_ms"))
        exposed_schedule = _num(bd.get("exposed_schedule_ms"))
        compute_pred_combined = (
            (kernel_sum or 0.0) + (exposed_schedule or 0.0)
            if kernel_sum is not None or exposed_schedule is not None
            else None
        )

        joined.append(
            {
                "model": r.get("model"),
                "params": r.get("params") or {},
                "stale_definition": stale,
                "workload_definition": r.get("workload_definition") or "v1",
                "raw_predicted_median_ms": _num(pred.get("raw_predicted_median_ms")) if pred_ok else None,
                "batch_size": r.get("batch_size"),
                "measured_status": r.get("status"),
                # 10 §7 — 반복 수와 C 퍼짐. 집계되지 않은 행(반복 없음)은 1 / None
                "repeat_count": r.get("repeat_count") or 1,
                "steady_spread": (r.get("repeat_spread") or {}).get("steady"),
                # 11 §6.3 — n / 평균 / 표준편차 / CV (집계되지 않은 행은 n=1, std·cv 없음)
                "steady_mean": (results_io.steady_stats(r) or {}).get("mean"),
                "steady_std": (results_io.steady_stats(r) or {}).get("std"),
                "steady_cv": (results_io.steady_stats(r) or {}).get("cv"),
                "thermal_mode": r.get("thermal_mode"),
                "steady_check": r.get("steady_check"),
                "software_fp": results_io.env_fingerprint(r)["software_fp"],
                "prediction_status": pred_status,
                "both_ok": both_ok,
                # 14-B — generate / v7 필드. 1라운드 행에서는 전부 None·False 이고 CSV 에도 열이 생기지 않는다.
                "is_v7": results_io.is_round2_row(r),
                "mode": (r.get("mode") or "forward") if results_io.is_round2_row(r) else None,
                "max_new_tokens": r.get("max_new_tokens"),
                "generated_tokens": r.get("generated_tokens"),
                # steady = C 를 잰 행(1라운드·2라운드 대표 조건), single = 2라운드 그 외 (A 5회)
                "measured_basis": (
                    ("steady" if r.get("sustained_measured") is not False and measured_steady is not None else "single")
                    if results_io.is_round2_row(r)
                    else "steady"
                ),
                "measured_slo_latency_ms": slo_latency,
                "measured_slo_latency_kind": kind,
                "measured_latency_max_ms": _num(r.get("latency_max_ms")),
                "measured_ttft_ms": meas_ttft,
                "measured_decode_ms": meas_decode,
                "measured_tpot_ms": meas_tpot,
                "predicted_prefill_ms": pred_prefill,
                "predicted_decode_ms": pred_decode,
                "predicted_tpot_ms": pred_tpot,
                "prefill_error_pct": _pct_error(pred_prefill, meas_ttft) if both_ok else None,
                "decode_error_pct": _pct_error(pred_decode, meas_decode) if both_ok else None,
                "tpot_error_pct": _pct_error(pred_tpot, meas_tpot) if both_ok else None,
                "prediction_experimental": (
                    bool(is_gen and pred_ok and pred.get("architecture_validation_status") not in (None, "validated"))
                ),
                "prediction_excluded_reason": excluded_reason or (
                    "model_config_missing" if pred_status == "skipped" else ("prediction_failed" if is_gen and not pred_ok else None)
                ),
                # §7 1. 처리량
                "predicted_throughput_rps": predicted_throughput,
                "measured_throughput_rps_single": measured_single,
                "throughput_error_pct": _pct_error(predicted_throughput, measured_single)
                if both_ok
                else None,
                "measured_throughput_rps_steady": measured_steady,
                "pred_vs_steady_gap_pct": _pct_error(predicted_throughput, measured_steady)
                if comparable and measured_steady is not None
                else None,
                "throttle_ratio": _num(r.get("throttle_ratio")),
                # 11 §2 — 오차율의 실측 대상은 C. P/C 와 |P−C|/C. 분해: 예측기 오차 P/A−1, 지속 하락 C/A
                "p_over_c": _ratio(predicted_throughput, measured_steady) if comparable else None,
                "error_rate_pct": (
                    abs(predicted_throughput - measured_steady) / measured_steady * 100.0
                    if comparable and predicted_throughput is not None and measured_steady
                    else None
                ),
                "predictor_error_pct": _pct_error(predicted_throughput, measured_single) if both_ok else None,
                "c_over_a": _ratio(measured_steady, measured_single) if meas_ok else None,
                "measured_throughput_rps_burst_cold": _num(r.get("throughput_rps_burst_cold")),
                "throttle_ratio_cold": _num(r.get("throttle_ratio_cold")),
                # §7 2. 지연시간
                "predicted_median_ms": predicted_median,
                "measured_median_ms": measured_median,
                "median_error_pct": _pct_error(predicted_median, measured_median) if both_ok else None,
                "predicted_p90_ms": predicted_p90,  # 트랩 C — 이미 보정된 값
                "measured_p90_ms": measured_p90,
                "p90_error_pct": _pct_error(predicted_p90, measured_p90) if both_ok else None,
                # §7 3. 구간별 비율
                "predicted_h2d_ms": _num(bd.get("h2d_ms")),
                "measured_h2d_ms": measured_h2d,
                "h2d_ratio": _ratio(_num(bd.get("h2d_ms")), measured_h2d) if both_ok else None,
                "predicted_compute_ms": compute_pred_combined,  # 트랩 B
                "measured_compute_ms": measured_compute,
                "compute_ratio": _ratio(compute_pred_combined, measured_compute)
                if both_ok
                else None,
                "predicted_d2h_ms": _num(bd.get("d2h_ms")),
                "measured_d2h_ms": measured_d2h,
                "d2h_ratio": _ratio(_num(bd.get("d2h_ms")), measured_d2h) if both_ok else None,
                "predicted_sync_ms": _num(bd.get("sync_ms")),  # 트랩 D — 참고만, 오차 계산 안 함
                # 09 §6.1 — host_gap_median_ms로 근사 대조 가능. MAPE에는 넣지 않는다
                # (host_gap엔 sync 반환 말고도 Python 루프 비용이 섞여 있다).
                "measured_host_gap_ms": _num(r.get("host_gap_median_ms")),
                "sync_ratio": _ratio(_num(bd.get("sync_ms")), _num(r.get("host_gap_median_ms"))),
                "host_schedule_scale": _num(bd.get("host_schedule_scale")),
                "host_schedule_policy": bd.get("host_schedule_policy"),
                # §7 4. 정의 간 격차
                "measured_throughput_rps_burst": _num(r.get("throughput_rps_burst")),
                "pipelining_gain": _num(r.get("pipelining_gain")),
                # §7 5. 관찰
                "input_bytes_mismatch": any(
                    "input_bytes mismatch" in w for w in (r.get("warnings") or [])
                ),
                "output_bytes_mismatch": any(
                    "output_bytes mismatch" in w for w in (r.get("warnings") or [])
                ),
                "measured_warnings": r.get("warnings") or [],
                "predicted_warnings": pred.get("warnings") or [],
                "prediction_error": pred.get("error") if not pred_ok else None,
                "prediction_error_type": pred.get("error_type") if not pred_ok else None,
            }
        )
    return joined


def _mean(values: list[float]) -> float | None:
    values = [v for v in values if v is not None]
    if not values:
        return None
    return sum(values) / len(values)


def _summarize(joined: list[dict[str, Any]]) -> dict[str, Any]:
    ok_rows = [j for j in joined if j["both_ok"]]
    abs_errors = [abs(j["throughput_error_pct"]) for j in ok_rows if j["throughput_error_pct"] is not None]
    signed_errors = [j["throughput_error_pct"] for j in ok_rows if j["throughput_error_pct"] is not None]
    gap_vs_steady = [
        j["pred_vs_steady_gap_pct"] for j in ok_rows if j["pred_vs_steady_gap_pct"] is not None
    ]
    err_rates = [j["error_rate_pct"] for j in ok_rows if j["error_rate_pct"] is not None]
    return {
        "n_ok": len(ok_rows),
        "n_total": len(joined),
        "error_rate_mean": _mean(err_rates),
        "error_rate_std": (
            (sum((e - sum(err_rates) / len(err_rates)) ** 2 for e in err_rates) / (len(err_rates) - 1)) ** 0.5
            if len(err_rates) > 1
            else None
        ),
        "error_rate_n": len(err_rates),
        "mape_vs_a": _mean(abs_errors),
        "mpe_vs_a": _mean(signed_errors),
        "mean_gap_vs_c": _mean(gap_vs_steady),
    }


def _compute_summary(joined: list[dict[str, Any]]) -> dict[str, Any]:
    """전체 요약 + 모델별 요약 (10 §7). 전체 값은 예전과 같은 키를 그대로 쓴다."""
    summary = _summarize(joined)
    # 2026-11-09: 입력 길이 등 params 가 다르면 다른 조건으로 요약한다 (params 가 비면 예전 키 = 모델 id 그대로).
    models = sorted({_condition_label(j) for j in joined})
    summary["by_model"] = {m: _summarize([j for j in joined if _condition_label(j) == m]) for m in models}
    return summary


# --------------------------------------------------------------------------
# 리포트 생성 (§7)
# --------------------------------------------------------------------------


def _fmt(x: Any, nd: int = 2) -> str:
    if x is None:
        return "—"
    if isinstance(x, bool):
        return str(x)
    if isinstance(x, (int, float)):
        return f"{x:.{nd}f}"
    return str(x)


def _fmt_pct(x: float | None) -> str:
    if x is None:
        return "—"
    sign = "+" if x >= 0 else ""
    return f"{sign}{x:.1f}%"


def _fmt_spread(x: float | None) -> str:
    return "-" if x is None else f"{x * 100:.1f}%"


def _condition_label(j: dict[str, Any]) -> str:
    """``model`` 또는 params 가 있으면 ``model [seq_len=512]`` (2026-11-09). params 가 비면 예전처럼 모델 id 만."""
    params = j.get("params") or {}
    label = str(j["model"])
    if params:
        label += " [" + ", ".join(f"{k}={params[k]}" for k in sorted(params)) + "]"
    return label


def _model_label(j: dict[str, Any]) -> str:
    """구정의 행은 모델 열에 표시한다 (12 §5). 지우지 않는다 (M3). params 표시는 `_condition_label`."""
    label = _condition_label(j)
    return f"{label} ⚠구정의({j['workload_definition']})" if j.get("stale_definition") else label


def _steady_label(check: dict[str, Any] | None) -> str:
    """평형 판정 열. 집계 행이면 통과 반복 수를, 연장이 있었으면 횟수를 같이 적는다."""
    if not check:
        return "-"
    passed = check.get("passed")
    word = "통과" if passed is True else ("미통과" if passed is False else "판정불가")
    extra = []
    if check.get("n_checked"):
        extra.append(f"{check.get('n_passed')}/{check['n_checked']}")
    if check.get("extensions"):
        extra.append(f"연장 {check['extensions']}")
    return word + (f" ({', '.join(extra)})" if extra else "")


def _build_markdown(
    target: str,
    target_gpu: str | None,
    measured_instances: list[str],
    gpu_name: str | None,
    joined: list[dict[str, Any]],
    summary: dict[str, Any],
    dropped_duplicates: int,
    mismatch_warning: str | None,
    torch_version: str | None,
    driver_version: str | None,
    measured_at_sample: str | None,
    env_warnings: list[str] | None = None,
) -> str:
    lines: list[str] = []
    # 10 §7 — 예측 타깃의 GPU(예측 결과의 target_gpu)와 실측 인스턴스의 GPU를 따로 적는다.
    header = f"# 예측 처리량 vs 실측 처리량 — 예측 타깃 {target}"
    if target_gpu:
        header += f" ({target_gpu})"
    measured_label = ", ".join(measured_instances) if measured_instances else "알 수 없음"
    header += f" / 실측 {measured_label}"
    if gpu_name:
        header += f" ({gpu_name})"
    lines.append(header)
    lines.append("")
    lines.append("> " + "  \n> ".join(results_io.DEFINITION_LINES))  # 11 §10
    lines.append("")
    lines.append(
        f"측정: {measured_at_sample or '알 수 없음'}, torch {torch_version or '알 수 없음'}, "
        f"driver {driver_version or '알 수 없음'}"
    )
    n_ok = sum(1 for j in joined if j["measured_status"] == "ok")
    n_oom = sum(1 for j in joined if j["measured_status"] == "oom")
    n_error = sum(1 for j in joined if j["measured_status"] == "error")
    n_dry = sum(1 for j in joined if j["measured_status"] == "dry_run")
    pred_ok_count = sum(1 for j in joined if j["prediction_status"] == "ok")
    lines.append(
        f"실측 행 {len(joined)}개 (ok {n_ok} / oom {n_oom} / error {n_error} / dry_run {n_dry}), "
        f"예측 성공 {pred_ok_count}개"
    )
    lines.append(f"중복으로 버린 실측 행: {dropped_duplicates}")
    if mismatch_warning:
        lines.append("")
        lines.append(f"> ⚠️ **{mismatch_warning}**")
    for w in env_warnings or []:
        lines.append("")
        lines.append(f"> ⚠️ **{w}**")
    lines.append("")

    # 1. 처리량
    lines.append("## 1. 처리량 ★")
    lines.append(
        "| model | batch | n | 예측 P | A 중앙값 | C 중앙값 | C 평균 ± 표준편차 | C CV | P/C | 오차율(%) | 평형 판정 |"
    )
    lines.append("|---|---|---|---|---|---|---|---|---|---|---|")
    for j in joined:
        mean_std = (
            f"{_fmt(j['steady_mean'])} ± {_fmt(j['steady_std'])}"
            if j["steady_std"] is not None
            else (f"{_fmt(j['steady_mean'])} ± -" if j["steady_mean"] is not None else "—")
        )
        lines.append(
            "| {m} | {b} | {n} | {pr} | {ma} | {mc} | {ms} | {cv} | {pc} | {er} | {sc} |".format(
                m=_model_label(j),
                b=j["batch_size"],
                n=j["repeat_count"],
                pr=_fmt(j["predicted_throughput_rps"]),
                ma=_fmt(j["measured_throughput_rps_single"]),
                mc=_fmt(j["measured_throughput_rps_steady"]),
                ms=mean_std,
                cv=_fmt_spread(j["steady_cv"]),
                pc=_fmt(j["p_over_c"], 3),
                er=_fmt(j["error_rate_pct"], 1),
                sc=_steady_label(j["steady_check"]),
            )
        )
    lines.append("")

    def _summary_lines(label: str, sm: dict[str, Any]) -> list[str]:
        mape = _fmt_pct(sm["mape_vs_a"]) if sm["mape_vs_a"] is not None else "—"
        mpe = _fmt_pct(sm["mpe_vs_a"]) if sm["mpe_vs_a"] is not None else "—"
        gap = _fmt_pct(sm["mean_gap_vs_c"]) if sm["mean_gap_vs_c"] is not None else "—"
        word = "" if sm["mean_gap_vs_c"] is None else ("높다" if sm["mean_gap_vs_c"] >= 0 else "낮다")
        er_mean, er_std = sm.get("error_rate_mean"), sm.get("error_rate_std")
        er = (
            f"{er_mean:.1f}% ± {er_std:.1f}%" if er_mean is not None and er_std is not None
            else (f"{er_mean:.1f}% ± -" if er_mean is not None else "—")
        )
        return [
            f"요약 [{label}]: 오차율(|P−C|/C) 평균 ± 표준편차 {er} (n={sm.get('error_rate_n', 0)} 조건)",
            f"      예측 vs A → MAPE {mape} / MPE {mpe} (n={sm['n_ok']}/{sm['n_total']})",
            f"      예측 vs C → 예측이 실제 지속 처리량보다 평균 {gap} {word}",
        ]

    for model_name, model_summary in summary["by_model"].items():
        lines.extend(_summary_lines(model_name, model_summary))
    lines.extend(_summary_lines("전체", summary))
    lines.append("")
    lines.append("→ \"예측 vs A\" 가 유도식의 정확도.")
    lines.append("→ \"예측 vs C\" 가 제품 사용자가 실제로 겪는 괴리.")
    lines.append("")

    # 2. 지연시간
    lines.append("## 2. 지연시간 (처리량 오차의 원인 진단)")
    lines.append("| model | batch | pred_median | meas_median | err% | pred_p90 | meas_p90 | err% |")
    lines.append("|---|---|---|---|---|---|---|---|")
    for j in joined:
        lines.append(
            "| {m} | {b} | {pm} | {mm} | {me} | {pp} | {mp} | {pe} |".format(
                m=_model_label(j),
                b=j["batch_size"],
                pm=_fmt(j["predicted_median_ms"]),
                mm=_fmt(j["measured_median_ms"]),
                me=_fmt_pct(j["median_error_pct"]),
                pp=_fmt(j["predicted_p90_ms"]),
                mp=_fmt(j["measured_p90_ms"]),
                pe=_fmt_pct(j["p90_error_pct"]),
            )
        )
    lines.append("")

    # 3. 구간별 비율
    lines.append("## 3. 구간별 비율 (predicted / measured)")
    lines.append("| model | batch | h2d | compute | d2h | host_gap (실측) | sync_ms (예측) | 비율 | 비고 |")
    lines.append("|---|---|---|---|---|---|---|---|---|")
    for j in joined:
        note_parts = []
        if j.get("host_schedule_scale") is not None:
            note_parts.append(
                f"host_schedule_scale={_fmt(j['host_schedule_scale'], 3)}"
                f"({j.get('host_schedule_policy')})"
            )
        note = "; ".join(note_parts)
        lines.append(
            "| {m} | {b} | {h} | {c} | {d} | {hg} | {sm} | {sr} | {n} |".format(
                m=_model_label(j),
                b=j["batch_size"],
                h=_fmt(j["h2d_ratio"], 3),
                c=_fmt(j["compute_ratio"], 3),
                d=_fmt(j["d2h_ratio"], 3),
                hg=_fmt(j.get("measured_host_gap_ms")),
                sm=_fmt(j.get("predicted_sync_ms")),
                sr=_fmt(j.get("sync_ratio"), 3),
                n=note,
            )
        )
    lines.append("")
    lines.append("→ compute 열이 1.0에서 크게 벗어나면 host_schedule_scale 을 의심한다.")
    lines.append("→ h2d/d2h 열이 벗어나면 bytes 정의 또는 대역폭 상수를 의심한다.")
    lines.append(
        "→ host_gap/sync_ms는 09부터 근사 대조가 가능하다 (04 트랩 D 갱신) — "
        "**MAPE에는 넣지 않는다**: host_gap엔 sync 반환 말고도 Python 루프 비용이 섞여 있어 "
        "정의가 정확히 같지 않다."
    )
    lines.append("")

    # 4. 정의 간 격차
    lines.append("## 4. 정의 간 격차 (예측기에 대응값 없음)")
    lines.append(
        "| model | batch | A(단일) | B(버스트) | B_cold | C(지속) | pipelining_gain | throttle_ratio | throttle_ratio_cold | 예측기 오차 P/A−1 | 지속 하락 C/A |"
    )
    lines.append("|---|---|---|---|---|---|---|---|---|---|---|")
    for j in joined:
        lines.append(
            "| {m} | {b} | {a} | {bb} | {bc} | {c} | {pg} | {th} | {thc} | {pe} | {ca} |".format(
                m=_model_label(j),
                pe=_fmt_pct(j["predictor_error_pct"]),
                ca=_fmt(j["c_over_a"], 3),
                bc=_fmt(j["measured_throughput_rps_burst_cold"]),
                thc=_fmt(j["throttle_ratio_cold"], 3),
                b=j["batch_size"],
                a=_fmt(j["measured_throughput_rps_single"]),
                bb=_fmt(j["measured_throughput_rps_burst"]),
                c=_fmt(j["measured_throughput_rps_steady"]),
                pg=_fmt(j["pipelining_gain"], 3),
                th=_fmt(j["throttle_ratio"], 3),
            )
        )
    lines.append("")
    lines.append("→ A→B 가 파이프라이닝 이득, B→C 가 스로틀링.")
    lines.append("→ 제품의 처리량을 현실화하려면 이 두 계수가 필요하다.")
    lines.append("")

    # 5. 관찰
    lines.append("## 5. 관찰 (해석 아님)")
    bytes_mismatch_batches = [
        f"{j['model']} b{j['batch_size']}"
        for j in joined
        if j["input_bytes_mismatch"] or j["output_bytes_mismatch"]
    ]
    lines.append(
        f"- bytes 불일치가 있었던 조건: {bytes_mismatch_batches if bytes_mismatch_batches else '없음'}"
    )
    pred_warn_lines = [
        f"  - {j['model']} batch={j['batch_size']}: {w}"
        for j in joined
        for w in j["predicted_warnings"]
    ]
    lines.append("- 예측기 warnings 원문:")
    lines.extend(pred_warn_lines or ["  - 없음"])
    meas_warn_lines = [
        f"  - {j['model']} batch={j['batch_size']}: {w}" for j in joined for w in j["measured_warnings"]
    ]
    lines.append("- 실측 warnings 원문:")
    lines.extend(meas_warn_lines or ["  - 없음"])
    oom_batches = [f"{j['model']} b{j['batch_size']}" for j in joined if j["measured_status"] == "oom"]
    lines.append(f"- OOM이 난 배치: {oom_batches if oom_batches else '없음'}")
    error_batches = [
        f"{j['model']} batch={j['batch_size']} ({j['prediction_error_type']}: {j['prediction_error']})"
        for j in joined
        if j["prediction_status"] not in (None, "ok")
    ]
    lines.append(f"- 예측 실패한 배치: {error_batches if error_batches else '없음'}")

    return "\n".join(lines) + "\n"


def _abs_mean_range(values: list[float]) -> str:
    vals = [abs(v) for v in values if v is not None]
    if not vals:
        return "—"
    return f"{sum(vals) / len(vals):.1f}% ({min(vals):.1f}~{max(vals):.1f})"


def _median(values: list[float]) -> float | None:
    vals = sorted(v for v in values if v is not None)
    if not vals:
        return None
    mid = len(vals) // 2
    return vals[mid] if len(vals) % 2 else (vals[mid - 1] + vals[mid]) / 2.0


def _generate_sections(joined: list[dict[str, Any]], aux_rows: list[dict[str, Any]]) -> list[str]:
    """14-B §2.2~2.4 — v7 행이 있을 때만 붙는 절. 1라운드 리포트에는 나타나지 않는다."""
    v7 = [j for j in joined if j.get("is_v7")]
    gen = [j for j in v7 if j.get("mode") == "generate"]
    lines: list[str] = ["", "## 6. 2라운드 대조 (schema v7)", ""]
    lines.append(
        "오차 = (예측 − 실측) ÷ 실측. 처리량 오차는 **측정 기준(`measured_basis`)** 에 따른다: `single` = 2라운드 그 외 조건(A, 측정 5회 중앙값), "
        "`steady` = C 를 잰 대표 조건. 2라운드의 처리량 오차는 single 기준이다 — 1라운드에서 C/A ≈ 1 을 확인했기 때문 (대표 조건 C/A 는 `analyze` 의 `representative_ca.md`). "
        "p90 오차는 기록만 하고 요약 판정에 쓰지 않는다 (예측기가 `p90_status=diagnostic_uncalibrated` 로 표시)."
    )
    lines.append(results_io_note())
    lines.append("")
    if gen:
        lines.append("### 6.1 generate — 요청 지연·prefill·decode 상세")
        lines.append("")
        lines.append("| model | batch | 기준 | 예측 지연 | 실측 지연 | 지연 오차 | prefill 예측/실측 | prefill 오차 | decode 예측/실측 | decode 오차 | TPOT 오차 | 처리량 오차 | 비고 |")
        lines.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
        for j in gen:
            note = []
            if j["prediction_experimental"]:
                note.append("⚠예측기 미검증 구조")
            if j["prediction_excluded_reason"]:
                note.append(f"제외: {j['prediction_excluded_reason']}")
            lines.append(
                "| {m} | {b} | {bs} | {pm} | {mm} | {me} | {pp}/{mp} | {pe} | {pd}/{md} | {de} | {te} | {th} | {n} |".format(
                    m=_model_label(j), b=j["batch_size"], bs=j["measured_basis"],
                    pm=_fmt(j["predicted_median_ms"], 1), mm=_fmt(j["measured_median_ms"], 1), me=_fmt_pct(j["median_error_pct"]),
                    pp=_fmt(j["predicted_prefill_ms"], 1), mp=_fmt(j["measured_ttft_ms"], 1), pe=_fmt_pct(j["prefill_error_pct"]),
                    pd=_fmt(j["predicted_decode_ms"], 1), md=_fmt(j["measured_decode_ms"], 1), de=_fmt_pct(j["decode_error_pct"]),
                    te=_fmt_pct(j["tpot_error_pct"]), th=_fmt_pct(j["throughput_error_pct"]), n="; ".join(note),
                )
            )
        lines.append("")
        lines.append("### 6.2 generate — 모델별 평균 절대오차 (범위), 배치 1 과 배치 8 이상")
        lines.append("")
        lines.append("| model | 구분 | n | 요청 지연 | prefill | decode(토큰당 TPOT) |")
        lines.append("|---|---|---|---|---|---|")
        for model in sorted({j["model"] for j in gen}):
            for label, pick in (("배치 1", lambda b: b == 1), ("배치 ≥ 8", lambda b: b >= 8)):
                sel_rows = [j for j in gen if j["model"] == model and j["both_ok"] and pick(j["batch_size"])]
                if not sel_rows:
                    continue
                lines.append(
                    f"| {model} | {label} | {len(sel_rows)} | {_abs_mean_range([j['median_error_pct'] for j in sel_rows])} | "
                    f"{_abs_mean_range([j['prefill_error_pct'] for j in sel_rows])} | {_abs_mean_range([j['tpot_error_pct'] for j in sel_rows])} |"
                )
        lines.append("")
        lines.append("### 6.3 오차가 어디서 나나 — prefill vs decode (부호 있는 오차의 중앙값)")
        lines.append("")
        lines.append("| model | n | prefill 오차 중앙값 | decode 오차 중앙값 | 더 큰 쪽 |")
        lines.append("|---|---|---|---|---|")
        for model in sorted({j["model"] for j in gen}):
            rows_m = [j for j in gen if j["model"] == model and j["both_ok"]]
            if not rows_m:
                continue
            pe = _median([j["prefill_error_pct"] for j in rows_m])
            de = _median([j["decode_error_pct"] for j in rows_m])
            bigger = "—" if pe is None or de is None else ("prefill" if abs(pe) > abs(de) else "decode")
            lines.append(f"| {model} | {len(rows_m)} | {_fmt_pct(pe)} | {_fmt_pct(de)} | {bigger} |")
        lines.append("")
        lines.append("→ 예측기 담당에게 넘길 근거다. 부호가 +면 예측이 실측보다 크다 (과대 예측).")
        lines.append("")
    images = [j for j in v7 if j.get("mode") == "forward" and "resolution" in (j.get("params") or {})]
    if images:
        lines.append("### 6.4 이미지 — 해상도별 처리량 오차 (예측 vs A)")
        lines.append("")
        lines.append("| model | 해상도 | n | 평균 절대오차 (범위) | 비고 |")
        lines.append("|---|---|---|---|---|")
        for model in sorted({j["model"] for j in images}):
            for res in sorted({j["params"]["resolution"] for j in images if j["model"] == model}):
                rows_r = [j for j in images if j["model"] == model and j["params"]["resolution"] == res and j["both_ok"]]
                if not rows_r:
                    continue
                note = "" if res == 224 else "224 외 해상도는 예측기 미검증 구간 (예측기는 경고만 낸다)"
                lines.append(f"| {model} | {res} | {len(rows_r)} | {_abs_mean_range([j['throughput_error_pct'] for j in rows_r])} | {note} |")
        lines.append("")
    excluded = [j for j in v7 if j["prediction_excluded_reason"] or (j["both_ok"] is False and j["measured_status"] == "ok")]
    lines.append("### 6.5 대조에서 제외한 행")
    lines.append("")
    if excluded or aux_rows:
        for j in excluded:
            lines.append(f"- {_model_label(j)} b{j['batch_size']}: {j['prediction_excluded_reason'] or ('예측 ' + str(j['prediction_status']))}")
        by_kind: dict[str, list[str]] = defaultdict(list)
        for r in aux_rows:
            kind = "sustained_fallback" if r.get("row_kind") == "sustained_fallback" else str(r.get("status"))
            by_kind[kind].append(f"{_condition_label({'model': r.get('model'), 'params': r.get('params')})} b{r.get('batch_size')}")
        for kind in sorted(by_kind):
            lines.append(f"- 실측 `{kind}` 행 {len(by_kind[kind])}개 (대조 대상 아님): " + ", ".join(by_kind[kind][:20]) + (" …" if len(by_kind[kind]) > 20 else ""))
    else:
        lines.append("없음")
    lines.append("")
    return lines


def results_io_note() -> str:
    return "지연은 배치 하나의 처리 시간이다. 요청이 대기열에서 기다리는 시간은 포함하지 않는다."


def _build_csv_rows(joined: list[dict[str, Any]]) -> list[dict[str, Any]]:
    # 2026-11-09: params 가 있는 행(입력 길이별 측정 등)이 하나라도 있으면 model 바로 뒤에 params 열을 둔다.
    # 모든 행의 params 가 비어 있으면 열을 만들지 않는다 — 기존 리포트(g4dn·g6·픽스처 기준선)와 바이트 단위로 같다.
    with_params = any(j.get("params") for j in joined)
    with_v7 = any(j.get("is_v7") for j in joined)  # 14-B — v7 행이 있을 때만 새 열을 뒤에 붙인다 (1라운드 CSV 는 바이트 단위로 같다)
    rows = []
    for j in joined:
        head: dict[str, Any] = {"model": j["model"]}
        if with_params:
            head["params"] = results_io.params_key(j.get("params")) if j.get("params") else ""
        v7_cols: dict[str, Any] = {}
        if with_v7:
            v7_cols = {
                "mode": j["mode"],
                "max_new_tokens": j["max_new_tokens"],
                "generated_tokens": j["generated_tokens"],
                "measured_basis": j["measured_basis"],
                "measured_slo_latency_ms": j["measured_slo_latency_ms"],
                "measured_slo_latency_kind": j["measured_slo_latency_kind"],
                "measured_latency_max_ms": j["measured_latency_max_ms"],
                "measured_ttft_ms": j["measured_ttft_ms"],
                "predicted_prefill_ms": j["predicted_prefill_ms"],
                "prefill_error_pct": j["prefill_error_pct"],
                "measured_decode_ms": j["measured_decode_ms"],
                "predicted_decode_ms": j["predicted_decode_ms"],
                "decode_error_pct": j["decode_error_pct"],
                "measured_tpot_ms": j["measured_tpot_ms"],
                "predicted_tpot_ms": j["predicted_tpot_ms"],
                "tpot_error_pct": j["tpot_error_pct"],
                "prediction_experimental": j["prediction_experimental"],
                "prediction_excluded_reason": j["prediction_excluded_reason"],
            }
        rows.append(
            {
                **head,
                "workload_definition": j["workload_definition"],
                "stale_definition": j["stale_definition"],
                "raw_predicted_median_ms": j["raw_predicted_median_ms"],
                "batch_size": j["batch_size"],
                "measured_status": j["measured_status"],
                "prediction_status": j["prediction_status"],
                "repeat_count": j["repeat_count"],
                "steady_spread": j["steady_spread"],
                "steady_mean": j["steady_mean"],
                "steady_std": j["steady_std"],
                "steady_cv": j["steady_cv"],
                "thermal_mode": j["thermal_mode"],
                "steady_check_passed": (j["steady_check"] or {}).get("passed"),
                "software_fp": j["software_fp"],
                "p_over_c": j["p_over_c"],
                "error_rate_pct": j["error_rate_pct"],
                "predicted_throughput_rps": j["predicted_throughput_rps"],
                "measured_throughput_rps_single": j["measured_throughput_rps_single"],
                "throughput_error_pct": j["throughput_error_pct"],
                "measured_throughput_rps_steady": j["measured_throughput_rps_steady"],
                "pred_vs_steady_gap_pct": j["pred_vs_steady_gap_pct"],
                "measured_throughput_rps_burst": j["measured_throughput_rps_burst"],
                "measured_throughput_rps_burst_cold": j["measured_throughput_rps_burst_cold"],
                "pipelining_gain": j["pipelining_gain"],
                "throttle_ratio": j["throttle_ratio"],
                "throttle_ratio_cold": j["throttle_ratio_cold"],
                "predicted_median_ms": j["predicted_median_ms"],
                "measured_median_ms": j["measured_median_ms"],
                "median_error_pct": j["median_error_pct"],
                "predicted_p90_ms": j["predicted_p90_ms"],
                "measured_p90_ms": j["measured_p90_ms"],
                "p90_error_pct": j["p90_error_pct"],
                "h2d_ratio": j["h2d_ratio"],
                "compute_ratio": j["compute_ratio"],
                "d2h_ratio": j["d2h_ratio"],
                "measured_host_gap_ms": j.get("measured_host_gap_ms"),
                "predicted_sync_ms": j.get("predicted_sync_ms"),
                "sync_ratio": j.get("sync_ratio"),
                "host_schedule_scale": j["host_schedule_scale"],
                "host_schedule_policy": j["host_schedule_policy"],
                **v7_cols,
            }
        )
    return rows


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    import csv

    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


# --------------------------------------------------------------------------
# 타깃 하나 처리
# --------------------------------------------------------------------------


def _env_mix_warnings(all_rows: list[dict[str, Any]], deduped: list[dict[str, Any]], target: str) -> list[str]:
    """11 §6.3 — 같은 target_instance 안에서 환경·GPU 개체·열 모드가 섞였는지, 평형 판정 미통과가 몇 행인지.

    섞임은 중복으로 버려진 run 까지 포함한 전체 행에서 센다(버려진 run 이 다른 환경이면 그것도 섞임이다).
    """
    from collections import Counter

    ok_all = [r for r in all_rows if r.get("status") == "ok"]
    out: list[str] = []
    fps = Counter(results_io.env_fingerprint(r)["software_fp"] for r in ok_all)
    if len(fps) >= 2:
        detail = ", ".join(f"{fp}: {n}행" for fp, n in fps.most_common())
        out.append(f"mixed_env: software_fp {{{detail}}} — 같은 {target} 안에서 소프트웨어 스택이 섞였다 (F7: 다른 CUDA 빌드·날짜면 C가 7~16% 달라진다)")
    hw = Counter(results_io.env_fingerprint(r)["hardware_id"] for r in ok_all if results_io.env_fingerprint(r)["hardware_id"])
    if len(hw) >= 2:
        out.append(f"mixed_gpu_unit: gpu_uuid {len(hw)}개 {{{', '.join(f'{h[:12]}: {n}행' for h, n in hw.most_common())}}} — 같은 인스턴스 타입의 다른 GPU 개체")
    modes = Counter(r.get("thermal_mode") or "(없음: v4 이하)" for r in ok_all)
    if len(modes) >= 2:
        out.append(f"mixed_thermal_mode: {dict(modes)} — warm·cold 의 A 를 섞어 비교하지 말 것 (11 트랩 B)")
    stale_by_model = Counter(str(r.get("model")) for r in deduped if not results_io.definition_matches_prediction(r))
    for model_name, n in sorted(stale_by_model.items()):
        out.append(
            f"stale_workload_definition: {model_name} {n}행 — 예측기 v6와 정의가 달라 대조 무효 "
            "(표에는 남기고 오차 요약에서 제외했다)"
        )
    not_passed = [r for r in deduped if r.get("status") == "ok" and (r.get("steady_check") or {}).get("passed") is False]
    if not_passed:
        out.append(f"steady_check.passed == false 인 행 {len(not_passed)}개 (표의 '평형 판정' 열 참고; 행은 버리지 않았다)")
    return out


def _process_target(
    target: str,
    rows: list[dict[str, Any]],
    args: argparse.Namespace,
    predictions_override: dict[tuple, dict[str, Any]] | None,
    out_dir: Path,
    aux_rows: list[dict[str, Any]] | None = None,
) -> None:
    deduped, dropped = results_io.dedupe_latest(rows)

    mismatched_targets = sorted(
        {r.get("target_instance") for r in deduped if r.get("target_instance") not in (None, target)}
    )
    mismatch_warning = None
    if mismatched_targets:
        mismatch_warning = (
            f"실측 환경({mismatched_targets})이 예측 타깃({target!r})과 다릅니다 — "
            "호스트가 달라 h2d/d2h·디스패치 값이 어긋나는 게 정상입니다 (트랩 G)."
        )

    if predictions_override is not None:
        predictions = predictions_override
    else:
        predictions = _predict_for_target(deduped, target, args.eager_runtime_root)
        predictor_source = _predictor_source(args.eager_runtime_root, target)
        _save_predictions_file(
            out_dir / f"predictions_{target}.json", target, deduped, predictions, predictor_source
        )

    joined = _build_joined_rows(deduped, predictions)
    summary = _compute_summary(joined)
    env_warnings = _env_mix_warnings(rows, deduped, target)

    gpu_name = next((r.get("gpu_name") for r in deduped if r.get("gpu_name")), None)
    measured_instances = sorted({r["target_instance"] for r in deduped if r.get("target_instance")})
    # 10 §7 — 타깃 GPU 이름은 예측 결과의 target_gpu 에 있다 (실측 GPU 이름과 섞지 않는다)
    target_gpu = next(
        (
            p.get("target_gpu")
            for p in predictions.values()
            if isinstance(p, dict) and p.get("status") == "ok" and p.get("target_gpu")
        ),
        None,
    )
    torch_version = next(
        (
            (r.get("env") or {}).get("torch_version")
            for r in deduped
            if (r.get("env") or {}).get("torch_version")
        ),
        None,
    )
    driver_version = next(
        (
            (r.get("env") or {}).get("driver_version")
            for r in deduped
            if (r.get("env") or {}).get("driver_version")
        ),
        None,
    )
    measured_at_sample = next((r.get("measured_at") for r in deduped if r.get("measured_at")), None)

    md = _build_markdown(
        target,
        target_gpu,
        measured_instances,
        gpu_name,
        joined,
        summary,
        dropped,
        mismatch_warning,
        torch_version,
        driver_version,
        measured_at_sample,
        env_warnings,
    )
    if any(j.get("is_v7") for j in joined):
        md = md.rstrip("\n") + "\n" + "\n".join(_generate_sections(joined, aux_rows or [])) + "\n"
    md_path = out_dir / f"compare_{target}.md"
    md_path.write_text(md, encoding="utf-8")

    csv_rows = _build_csv_rows(joined)
    csv_path = out_dir / f"compare_{target}.csv"
    _write_csv(csv_path, csv_rows)

    print(f"작성: {md_path}")
    print(f"작성: {csv_path}")
    if summary["mape_vs_a"] is not None:
        print(f"  MAPE(예측 vs A) = {summary['mape_vs_a']:.2f}%  (n={summary['n_ok']}/{summary['n_total']})")
    if summary["mean_gap_vs_c"] is not None:
        print(f"  평균 예측-vs-C 격차 = {summary['mean_gap_vs_c']:+.2f}%")


def main(argv: list[str] | None = None) -> None:
    args = _parse_args(argv)
    if args.eager_runtime_root is None:
        args.eager_runtime_root = str(_default_eager_runtime_root())

    result_paths = results_io.expand_patterns(args.results)
    prediction_paths = results_io.expand_patterns(args.predictions) if args.predictions else []
    input_is_synthetic = any(results_io.is_synthetic(p) for p in result_paths + prediction_paths)

    out_dir = Path(args.out_dir) if args.out_dir is not None else results_io.default_out_dir(input_is_synthetic)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 14-B §2.3 — oom·skipped_oom·sustained_fallback 행은 대조 대상이 아니다. 따로 읽어 md 의 "제외한 행" 목록에만 쓴다.
    all_rows = results_io.load_rows(result_paths, allow_synthetic=args.allow_synthetic, include_aux_rows=True)
    rows, aux_rows = results_io.split_aux_rows(all_rows)
    if not rows:
        _fatal("보조 행(oom·skipped_oom·sustained_fallback)을 빼고 나니 대조할 실측 행이 0개입니다")

    predictions_override = None
    predictions_file_target = None
    if args.predictions:
        predictions_file_target, predictions_override = _load_predictions_file(
            prediction_paths, allow_synthetic=args.allow_synthetic
        )

    explicit_target = args.target or predictions_file_target
    groups = _group_by_target(rows, explicit_target)
    if not groups:
        _fatal(
            "행에 target_instance가 없고 --target/--predictions도 타깃을 특정하지 못했습니다"
        )

    aux_groups = {t: [r for r in aux_rows if r.get("target_instance") == t] for t in groups}
    for target, target_rows in groups.items():
        _process_target(target, target_rows, args, predictions_override, out_dir, aux_groups.get(target))


if __name__ == "__main__":
    main()
