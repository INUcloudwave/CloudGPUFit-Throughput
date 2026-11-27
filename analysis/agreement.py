"""예측기 일치율 (명령서 14-B §4) — "예측값만 보고 고른 배치·GPU 를 따르면 실측 최적 대비 얼마나 손해인가".

입력은 compare 가 만든 대조 CSV(인스턴스별)다. **예측기를 다시 부르지 않는다** (D4). 실측값은 손대지 않는다 (M3).
출발점은 `Claude outputs/agreement_trial/agreement_trial.py`(Notion `예측기 일치율 시험`)이고, 같은 규칙으로 1라운드 결과를 재현한다 (§9-2).

규칙 (`analysis/selection.py` 와 공유 — 실측 선택과 예측 선택이 같은 규칙이어야 한다):
  - 곡선 = (GPU, 모델, params). SLO 단계마다 한도 안에서 처리량 최대 배치, 최대의 2% 이내면 작은 배치.
  - 실측 선택: 실측 지연 ≤ 한도 (1라운드 = p90, 2라운드 = 5회 최대값) 로 실측 처리량 최대.
  - 예측 선택: **두 변형**
      (가) 예측 P90 ≤ 한도 (제품 현재 동작),
      (나) 예측 중앙값 × 1.05 ≤ 한도 (1.05 는 1라운드 실측 p90/중앙값 최대값에서 온 임의값).
  - 손실 = 1 − (예측이 고른 배치의 실측 처리량 ÷ SLO 안 실측 **최대** 처리량). 분모는 2% 동률 규칙으로 고른 배치가 아니다 (트랩 F).
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

from analysis import selection as sel
from common import results_io

_REPO_ROOT = Path(__file__).resolve().parents[1]

VARIANTS = {
    "가": "예측 P90 ≤ 한도 (제품 현재 동작)",
    "나": f"예측 중앙값 × {sel.MEDIAN_TO_P90_FACTOR} ≤ 한도",
}


def _fatal(message: str) -> None:
    print(f"agreement.py: {message}", file=sys.stderr)
    sys.exit(1)


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="예측기 일치율: 예측만 보고 고른 배치·GPU 의 실측 손실")
    p.add_argument(
        "--compare", required=True, nargs="+",
        help="compare 가 만든 대조 CSV (compare_<인스턴스>.csv). 여러 개·glob 허용, 같은 인스턴스의 CSV 는 곡선을 합친다",
    )
    p.add_argument("--prices", default=None, help="가격 파일 (analyze 와 같은 형식). 없으면 GPU 선택 비용 열을 비운다. null 값 = 가격 없음")
    p.add_argument("--slo-per-token-ms", default=None, help="generate 의 출력 토큰당 지연 한도들(ms), 예: 25,50,100")
    p.add_argument("--slo-ms", default=None, help="generate 가 아닌 조건(이미지·1라운드 첫 토큰)의 지연 한도들(ms), 예: 50,100")
    p.add_argument("--no-slo-none", action="store_true", help="'SLO 없음' 단계를 계산하지 않는다 (기본은 계산)")
    p.add_argument("--allow-synthetic", action="store_true", help="합성 입력 허용 (테스트 전용, 트랩 G)")
    p.add_argument("--out-dir", default=None, help="기본값: results_io.default_out_dir() (08 §11 E5)")
    return p.parse_args(argv)


# --------------------------------------------------------------------------
# 입력 읽기
# --------------------------------------------------------------------------


def _f(x: Any) -> float | None:
    if x is None or x == "":
        return None
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if v == v else None


def _instance_of(path: Path) -> str:
    stem = path.stem
    return stem[len("compare_"):] if stem.startswith("compare_") else stem


def gpu_names() -> dict[str, str]:
    """카탈로그의 targets 에서 {인스턴스: GPU 이름} (표시용). 없으면 빈 표."""
    names: dict[str, str] = {}
    for fname in ("models.json", "models_r2.json"):
        path = _REPO_ROOT / fname
        if path.is_file():
            try:
                for t in json.loads(path.read_text(encoding="utf-8")).get("targets", []):
                    names.setdefault(t["instance"], t.get("gpu", ""))
            except (OSError, ValueError, KeyError):
                continue
    return names


def load_points(paths: list[Path], excluded_rows: list[dict[str, Any]] | None = None) -> list[dict[str, Any]]:
    """대조 CSV 행 → 점. 측정·예측이 모두 ok 이고 구정의가 아니고 대체 예측이 아닌 행만 (14-B §2.3). 곡선의 기준(A/C)은 곡선마다 정한다.

    `excluded_rows` 를 넘기면 뺀 행마다 {instance, model, params, batch, reason} 을 덧붙인다 (명령서 18 이 조건을 뺀 이유를 센다).
    넘기지 않으면 예전과 완전히 같다."""
    points: list[dict[str, Any]] = []
    excluded: dict[str, int] = defaultdict(int)

    def drop(reason: str, instance: str, r: dict[str, Any]) -> None:
        excluded[reason] += 1
        if excluded_rows is not None:
            excluded_rows.append({
                "instance": instance, "model": r.get("model"), "params": r.get("params") or "{}",
                "batch": r.get("batch_size"), "reason": reason,
                "measured_status": r.get("measured_status"), "prediction_status": r.get("prediction_status"),
            })

    for path in paths:
        instance = _instance_of(path)
        with open(path, encoding="utf-8", newline="") as f:
            for r in csv.DictReader(f):
                if r.get("measured_status") != "ok" or r.get("prediction_status") != "ok":
                    drop("상태 ok 아님", instance, r)
                    continue
                if str(r.get("stale_definition")).lower() == "true":
                    drop("구정의", instance, r)
                    continue
                if r.get("prediction_excluded_reason"):
                    drop(r["prediction_excluded_reason"], instance, r)
                    continue
                params = r.get("params") or ""
                n_new = _f(r.get("max_new_tokens"))
                points.append(
                    {
                        "instance": instance,
                        "model": r["model"],
                        "params": params if params else "{}",
                        "batch": int(float(r["batch_size"])),
                        "mode": r.get("mode") or "forward",
                        "n_new": int(n_new) if n_new else None,
                        "basis_row": r.get("measured_basis") or "steady",
                        "m_steady": _f(r.get("measured_throughput_rps_steady")),
                        "m_single": _f(r.get("measured_throughput_rps_single")),
                        # SLO 판정 지연: v7 은 최대값, 1라운드는 p90 (compare 가 `measured_slo_latency_ms` 를 쓴 경우 그것)
                        "m_lat": _f(r.get("measured_slo_latency_ms")) if r.get("measured_slo_latency_ms") not in (None, "") else _f(r.get("measured_p90_ms")),
                        "m_lat_kind": r.get("measured_slo_latency_kind") or "p90",
                        "p_rps": _f(r.get("predicted_throughput_rps")),
                        "p_p90": _f(r.get("predicted_p90_ms")),
                        "p_median": _f(r.get("predicted_median_ms")),
                    }
                )
    if excluded:
        print("agreement.py: 제외한 대조 행 — " + ", ".join(f"{k} {v}개" for k, v in sorted(excluded.items())), file=sys.stderr)
    return points


def build_curves(points: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """곡선별로 묶고 기준(A/C)을 정한다. 곡선 안에 `measured_basis == single` 행이 있으면 전체를 A 로 (14-B 트랩 A)."""
    groups: dict[tuple, list[dict[str, Any]]] = defaultdict(list)
    for p in points:
        groups[(p["instance"], p["model"], p["params"])].append(p)
    curves: list[dict[str, Any]] = []
    for (inst, model, params), pts in groups.items():
        basis = "single" if any(p["basis_row"] == "single" for p in pts) else "steady"
        curve_pts = []
        for p in sorted(pts, key=lambda p: p["batch"]):
            m_rps = p["m_single"] if basis == "single" else p["m_steady"]
            if m_rps is None or p["m_lat"] is None or p["p_rps"] is None:
                continue
            curve_pts.append(
                {
                    "batch": p["batch"], "m_rps": m_rps, "m_lat": p["m_lat"], "p_rps": p["p_rps"],
                    "p_lat_a": p["p_p90"],
                    "p_lat_b": p["p_median"] * sel.MEDIAN_TO_P90_FACTOR if p["p_median"] is not None else None,
                    "p_p90": p["p_p90"],
                }
            )
        if not curve_pts:
            continue
        curves.append(
            {
                "instance": inst, "model": model, "params": params, "basis": basis, "points": curve_pts,
                "mode": pts[0]["mode"], "n_new": pts[0]["n_new"], "lat_kind": pts[0]["m_lat_kind"],
            }
        )
    return sorted(curves, key=lambda c: (c["model"], c["params"], c["instance"]))


def _tiers(curve: dict[str, Any], per_token: list[float], ms: list[float], include_none: bool) -> list[tuple[str, float | None]]:
    tiers: list[tuple[str, float | None]] = []
    if curve["mode"] == "generate":
        if curve["n_new"]:
            tiers += [(sel.tier_label(t, per_token=True), t * curve["n_new"]) for t in per_token]
    else:
        tiers += [(sel.tier_label(t, per_token=False), t) for t in ms]
    if include_none:
        tiers.append((sel.NO_SLO, None))
    return tiers


# --------------------------------------------------------------------------
# 계산
# --------------------------------------------------------------------------


def _decline_before(points: list[dict[str, Any]], batch: int) -> bool:
    """실측 곡선에서 `batch` 가 정점 뒤의 하락 구간인가 (실측 처리량이 이전 배치보다 2% 넘게 줄었다)."""
    pts = sorted(points, key=lambda p: p["batch"])
    for prev, cur in zip(pts, pts[1:]):
        if cur["batch"] == batch and cur["m_rps"] < prev["m_rps"] * (1 - sel.TIE_TOLERANCE):
            return True
    return False


def evaluate_batch_choices(curves: list[dict[str, Any]], per_token: list[float], ms: list[float], include_none: bool) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for c in curves:
        for label, limit in _tiers(c, per_token, ms, include_none):
            m = sel.pick_best(c["points"], "m_rps", "m_lat", limit)
            for variant, lat_key in (("가", "p_lat_a"), ("나", "p_lat_b")):
                p = sel.pick_best(c["points"], "p_rps", lat_key, limit)
                rec: dict[str, Any] = {
                    "instance": c["instance"], "model": c["model"], "params": c["params"], "mode": c["mode"], "basis": c["basis"],
                    "slo": label, "limit_ms": limit, "variant": variant,
                    "m_batch": m["best"]["batch"] if m["best"] else None,
                    "p_batch": p["best"]["batch"] if p["best"] else None,
                    "m_max_rps": m["top"], "p_pick_m_rps": p["best"]["m_rps"] if p["best"] else None,
                    "loss": None, "match": None, "near": None, "violation": None, "unrecommendable": False, "unmeasurable": m["best"] is None,
                    "cause": None,
                }
                if m["best"] is not None and p["best"] is None:
                    rec["unrecommendable"] = True  # 실측으로는 만족 배치가 있는데 예측으로는 없다 — 따로 센다
                if m["best"] is not None and p["best"] is not None:
                    picked = p["best"]
                    rec["loss"] = 1.0 - picked["m_rps"] / m["top"]
                    rec["match"] = m["best"]["batch"] == picked["batch"]
                    rec["near"] = picked["m_rps"] >= m["top"] * (1.0 - sel.TIE_TOLERANCE)
                    rec["violation"] = limit is not None and picked["m_lat"] > limit
                    if not rec["near"]:
                        # 원인 후보 자동 표시 (§4.2-9) — 후보일 뿐 단정하지 않는다
                        mb = m["best"]
                        if limit is not None and mb["p_p90"] is not None and mb["p_p90"] > limit >= mb["m_lat"]:
                            rec["cause"] = "P90 과대예측: 실측 최적 배치의 예측 P90 > 한도 ≥ 실측 지연"
                        elif picked["batch"] > mb["batch"] and _decline_before(c["points"], picked["batch"]):
                            rec["cause"] = "하락 미반영: 실측 하락(▼) 배치보다 큰 배치를 골랐다"
                        else:
                            rec["cause"] = "그 외"
                out.append(rec)
    return out


def evaluate_gpu_choices(
    curves: list[dict[str, Any]], prices: dict[str, float | None], per_token: list[float], ms: list[float], include_none: bool
) -> list[dict[str, Any]]:
    """조건마다 비용(요청당, generate 는 같은 N 이라 토큰당과 순위가 같다)이 가장 낮은 GPU 를 실측·예측으로 각각."""
    by_cond: dict[tuple, dict[str, dict[str, Any]]] = defaultdict(dict)
    for c in curves:
        by_cond[(c["model"], c["params"])][c["instance"]] = c
    out: list[dict[str, Any]] = []
    for (model, params), by_inst in sorted(by_cond.items()):
        sample = next(iter(by_inst.values()))
        for label, _lim in _tiers(sample, per_token, ms, include_none):
            for variant, lat_key in (("가", "p_lat_a"), ("나", "p_lat_b")):
                m_cost: dict[str, float] = {}
                p_cost: dict[str, float] = {}
                real_cost_of_pred: dict[str, float] = {}
                no_price: list[str] = []
                for inst, c in by_inst.items():
                    limit = dict(_tiers(c, per_token, ms, include_none)).get(label)
                    if label != sel.NO_SLO and label not in dict(_tiers(c, per_token, ms, include_none)):
                        continue
                    price = prices.get(inst)
                    m = sel.pick_best(c["points"], "m_rps", "m_lat", limit)["best"]
                    p = sel.pick_best(c["points"], "p_rps", lat_key, limit)["best"]
                    if m is None or p is None:
                        continue
                    if price is None:
                        no_price.append(inst)  # 가격 없음 — 순위에서 뺀다 (트랩 E)
                        continue
                    m_cost[inst] = price / m["m_rps"]
                    p_cost[inst] = price / p["p_rps"]
                    real_cost_of_pred[inst] = price / p["m_rps"]  # 예측 선택(GPU+배치)의 실제 비용
                if len(m_cost) < 2:
                    continue
                m_gpu = min(m_cost, key=lambda k: (m_cost[k], k))
                p_gpu = min(p_cost, key=lambda k: (p_cost[k], k))
                common = sorted(m_cost)
                out.append(
                    {
                        "model": model, "params": params, "slo": label, "variant": variant, "n_gpus": len(common),
                        "m_gpu": m_gpu, "p_gpu": p_gpu, "match": m_gpu == p_gpu,
                        "cost_loss": real_cost_of_pred[p_gpu] / m_cost[m_gpu] - 1.0,
                        "spearman": sel.spearman([m_cost[i] for i in common], [p_cost[i] for i in common]),
                        "no_price": ",".join(sorted(no_price)) or None,
                    }
                )
    return out


# --------------------------------------------------------------------------
# 요약·리포트
# --------------------------------------------------------------------------


def summarize_batch(recs: list[dict[str, Any]]) -> dict[str, Any]:
    done = [r for r in recs if r["loss"] is not None]
    losses = [r["loss"] for r in done]
    return {
        "n": len(done),
        "match": sum(1 for r in done if r["match"]),
        "near": sum(1 for r in done if r["near"]),
        "loss_median": sel.median(losses),
        "loss_max": max(losses) if losses else None,
        "violations": sum(1 for r in done if r["violation"]),
        "unrecommendable": sum(1 for r in recs if r["unrecommendable"]),
        "unmeasurable": sum(1 for r in recs if r["unmeasurable"]),
    }


def summarize_gpu(recs: list[dict[str, Any]]) -> dict[str, Any]:
    losses = [r["cost_loss"] for r in recs]
    sp = [r["spearman"] for r in recs if r["spearman"] is not None]
    return {
        "n": len(recs),
        "match": sum(1 for r in recs if r["match"]),
        "cost_loss_median": sel.median(losses),
        "cost_loss_max": max(losses) if losses else None,
        "spearman_median": sel.median(sp),
        "spearman_n": len(sp),
    }


def _pct(x: float | None, signed: bool = False) -> str:
    if x is None:
        return "—"
    return f"{x * 100:+.1f}%" if signed else f"{x * 100:.1f}%"


def build_report(
    batch_recs: list[dict[str, Any]],
    gpu_recs: list[dict[str, Any]],
    labels: dict[str, str],
    slo_labels: list[str],
    price_note: str,
) -> list[str]:
    def inst_label(i: str) -> str:
        return f"{i} ({labels[i]})" if labels.get(i) else i

    pooled_b = summarize_batch([r for r in batch_recs if r["variant"] == "가"])
    pooled_g = summarize_gpu([r for r in gpu_recs if r["variant"] == "가"])
    md: list[str] = []
    md.append(
        f"예측기 추천을 따르면 실측 최적 대비 처리량 손실 중앙값 {_pct(pooled_b['loss_median'])}, 비용 손실 중앙값 {_pct(pooled_g['cost_loss_median'])} "
        f"(SLO {' / '.join(slo_labels)} 합산, 변형 (가) 예측 P90 기준; 조건 {pooled_b['n']}개 곡선×단계, GPU 선택 {pooled_g['n']}건)."
    )
    md.append("")
    md.append("# 예측기 일치율 — 예측만 보고 고른 최적 배치·GPU 는 실측 최적과 얼마나 다른가")
    md.append("")
    md.append("실측값은 손대지 않았다 (M3). 예측기를 다시 부르지 않고 compare 의 대조 CSV 만 썼다. 고르는 규칙은 analyze 의 최적 배치와 같다: 한도 안에서 처리량 최대, 최대의 2% 이내면 작은 배치 (이 2% 는 임의값, M3).")
    md.append("")
    md.append("- **배치 손실** = 1 − (예측이 고른 배치의 실측 처리량 ÷ SLO 안 실측 **최대** 처리량). 분모는 2% 동률 규칙으로 고른 배치가 아니라 최대값이다 (트랩 F).")
    md.append("- **2% 이내** = 예측이 고른 배치의 실측 처리량이 실측 최대의 98% 이상. **SLO 위반** = 예측이 고른 배치의 실측 지연이 한도 초과. **추천 불가** = 실측으로는 만족 배치가 있는데 예측으로는 없음.")
    md.append("- **지연 판정 값**: 실측은 1라운드 = 측정 50회의 p90, 2라운드 = 측정 5회의 최대값. 예측은 변형 (가) = 예측 P90 (제품 현재 동작, 예측기가 `diagnostic_uncalibrated` 로 표시), 변형 (나) = 예측 중앙값 × "
              f"{sel.MEDIAN_TO_P90_FACTOR} (**1.05 는 1라운드 실측 p90/중앙값 최대값에서 온 임의값이다**).")
    md.append("- **비용 손실** = 예측 선택(GPU+배치)의 실제 비용 ÷ 실측 최저 비용 − 1. 비용 = 시간당 $ ÷ 처리량 (generate 는 같은 조건 안에서 출력 토큰 수가 같아 토큰당 비용과 순위가 같다). " + price_note)
    md.append("- 실측 SLO 를 넘긴 선택(SLO 위반)은 한도 밖의 더 빠른 배치를 골랐다는 뜻이라 손실이 음수일 수 있다 — 그 사례는 `SLO 위반` 열에 따로 센다.")
    md.append(f"- {sel.LATENCY_NOTE}")
    md.append("")
    md.append("## 1. 배치 선택 — GPU별·SLO 단계별·변형별")
    md.append("")
    md.append("| 변형 | SLO | GPU | 곡선 | 정확 일치 | 2% 이내 | 손실 중앙값 | 손실 최대 | SLO 위반 | 추천 불가 | 실측 불가 |")
    md.append("|---|---|---|---|---|---|---|---|---|---|---|")
    for variant in ("가", "나"):
        for slo in slo_labels:
            for inst in sorted({r["instance"] for r in batch_recs}):
                recs = [r for r in batch_recs if r["variant"] == variant and r["slo"] == slo and r["instance"] == inst]
                if not recs:
                    continue
                s = summarize_batch(recs)
                md.append(
                    f"| ({variant}) | {slo} | {inst_label(inst)} | {s['n']} | {s['match']}/{s['n']} | {s['near']}/{s['n']} | {_pct(s['loss_median'])} | "
                    f"{_pct(s['loss_max'])} | {s['violations']} | {s['unrecommendable']} | {s['unmeasurable']} |"
                )
    md.append("")
    md.append("## 2. GPU 선택 — 비용이 가장 낮은 GPU")
    md.append("")
    if gpu_recs:
        md.append("| 변형 | SLO | 조건 | 1위 일치 | 비용 손실 중앙값 | 비용 손실 최대 | 순위 상관 중앙값 (GPU 3종 이상) |")
        md.append("|---|---|---|---|---|---|---|")
        for variant in ("가", "나"):
            for slo in slo_labels:
                recs = [r for r in gpu_recs if r["variant"] == variant and r["slo"] == slo]
                if not recs:
                    continue
                s = summarize_gpu(recs)
                sp = f"{s['spearman_median']:.2f} (n={s['spearman_n']})" if s["spearman_median"] is not None else "—"
                md.append(
                    f"| ({variant}) | {slo} | {s['n']} | {s['match']}/{s['n']} | {_pct(s['cost_loss_median'], True)} | {_pct(s['cost_loss_max'], True)} | {sp} |"
                )
        mism = [r for r in gpu_recs if r["variant"] == "가" and not r["match"]]
        if mism:
            md.append("")
            md.append("1위가 달랐던 조건 (변형 (가)):")
            md.append("")
            for r in mism:
                md.append(f"- {r['slo']} · {sel.condition_label(r['model'], json.loads(r['params']))}: 실측 {r['m_gpu']} / 예측 {r['p_gpu']} (비용 {_pct(r['cost_loss'], True)})")
        no_price = sorted({i for r in gpu_recs for i in (r["no_price"] or "").split(",") if i})
        if no_price:
            md.append("")
            md.append(f"가격이 없어 순위에서 뺀 GPU: {', '.join(no_price)} (0원으로 취급하지 않았다).")
    else:
        md.append("GPU 선택을 비교할 수 없다 — 가격이 있는 GPU 가 2종 미만이거나 `--prices` 가 없다.")
    md.append("")
    md.append("## 3. 손실이 큰 사례 (상위 10, 변형 (가))")
    md.append("")
    worst = sorted((r for r in batch_recs if r["variant"] == "가" and r["loss"] is not None and r["loss"] > 0), key=lambda r: -r["loss"])[:10]
    if worst:
        md.append("| GPU | 조건 | SLO | 실측 선택 | 예측 선택 | 손실 | 원인 후보 (자동 표시, 단정 아님) |")
        md.append("|---|---|---|---|---|---|---|")
        for r in worst:
            md.append(
                f"| {inst_label(r['instance'])} | {sel.condition_label(r['model'], json.loads(r['params']))} | {r['slo']} | b{r['m_batch']} | b{r['p_batch']} | "
                f"{_pct(r['loss'])}{' ⚠SLO 위반' if r['violation'] else ''} | {r['cause'] or '(2% 이내)'} |"
            )
    else:
        md.append("손실이 있는 사례가 없다.")
    md.append("")
    md.append("## 4. 변형 (가) vs (나)")
    md.append("")
    md.append("| SLO | 변형 | 2% 이내 | 손실 최대 | SLO 위반 | 추천 불가 |")
    md.append("|---|---|---|---|---|---|")
    for slo in slo_labels:
        for variant in ("가", "나"):
            s = summarize_batch([r for r in batch_recs if r["variant"] == variant and r["slo"] == slo])
            if s["n"] == 0 and s["unrecommendable"] == 0:
                continue
            md.append(f"| {slo} | ({variant}) {VARIANTS[variant]} | {s['near']}/{s['n']} | {_pct(s['loss_max'])} | {s['violations']} | {s['unrecommendable']} |")
    md.append("")
    md.append("(가)는 제품 현재 동작이다. (나)는 시험에서 본 대안일 뿐 제품에 적용하라는 제안이 아니다 — 예측기 P90 계수 등은 `../CloudGPUFit/` 를 고치지 않고 **제안으로만** 적는다 (D5).")
    return md


def main(argv: list[str] | None = None) -> None:
    args = _parse_args(argv)
    paths = results_io.expand_patterns(args.compare)
    synthetic = any(results_io.is_synthetic(p) for p in paths)
    results_io.check_synthetic_guard(paths, args.allow_synthetic)
    out_dir = Path(args.out_dir) if args.out_dir is not None else results_io.default_out_dir(synthetic)
    out_dir.mkdir(parents=True, exist_ok=True)

    per_token = sel.parse_slo_list(args.slo_per_token_ms, flag="--slo-per-token-ms")
    ms = sel.parse_slo_list(args.slo_ms, flag="--slo-ms")
    include_none = not args.no_slo_none
    if not per_token and not ms and not include_none:
        _fatal("SLO 단계가 하나도 없습니다")

    prices = sel.load_price_file(args.prices)
    curves = build_curves(load_points(paths))
    if not curves:
        _fatal("비교할 곡선이 없습니다 — 대조 CSV 에 측정·예측이 모두 ok 인 행이 없습니다")

    batch_recs = evaluate_batch_choices(curves, per_token, ms, include_none)
    gpu_recs = evaluate_gpu_choices(curves, prices, per_token, ms, include_none) if prices else []

    slo_labels: list[str] = []
    for r in batch_recs:
        if r["slo"] not in slo_labels:
            slo_labels.append(r["slo"])
    price_note = (
        "가격 파일: " + (args.prices or "없음") + ("." if prices else " — 가격이 없어 GPU 선택은 계산하지 않았다.")
    )
    md = build_report(batch_recs, gpu_recs, gpu_names(), slo_labels, price_note)

    batch_csv = out_dir / "agreement_batch.csv"
    gpu_csv = out_dir / "agreement_gpu.csv"
    md_path = out_dir / "agreement.md"
    sel.write_csv(batch_csv, batch_recs)
    sel.write_csv(gpu_csv, gpu_recs)
    md_path.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"작성: {md_path}")
    print(f"작성: {batch_csv}")
    print(f"작성: {gpu_csv}")
    print(md[0])


if __name__ == "__main__":
    main()
