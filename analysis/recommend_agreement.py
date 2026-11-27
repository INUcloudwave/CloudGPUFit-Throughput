"""추천 일치율 — 예측 곡선으로 고른 구성을 실측 곡선으로 평가한다 (명령서 18).

제품은 예측 곡선으로 추천한다. 예측으로 고른 구성(종류·대수)이 실측에서 요청량을 감당하는지를, 정책 값
(지연 여유 배수 `margin`·목표 사용률 `target`·동급 기준 `similar_pct`)의 격자마다 센다. **근거를 내는 데까지다** —
기본값을 바꾸지 않고, 권장 조합을 코드가 고르지 않는다 (§9).

- 실측 곡선 = `recommend.load_conditions` (jsonl, 앞 N샘플, 16 의 대체 규칙). 줄이지 않는다 (트랩 A)
- 예측 곡선 = 대조 CSV(`agreement.load_points` 의 제외 규칙). 예측기를 다시 부르지 않는다 (`eager_runtime` 을 import 하지 않는다, D4)
- 조건마다 두 곡선이 모두 있고 가격이 있는 인스턴스만 후보 (트랩 B). 후보 2개 미만이면 조건을 뺀다
- 여유 배수는 예측 곡선에만 (트랩 C), 목표 사용률은 두 추천에 같은 값 (트랩 D). 비용은 전부 시간당 (17 트랩 M)

실행:
    python -m analysis.recommend_agreement --results "results/r2/*/*.jsonl" "results/r2_fix/*/*.jsonl" \\
        --compare "results/analysis_r2_prelim/compare/*/compare_*.csv" --prices results/prices_us-east-1_r2.json
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from analysis import agreement
from analysis import recommend as rec
from analysis import round2
from analysis import selection as sel
from common import results_io

_EPS = 1e-9

# 분류 (§4.2) — 칸마다 정확히 하나
MEAS_IMPOSSIBLE = "실측 불가"
PRED_IMPOSSIBLE = "추천 불가"
SLO_VIOLATION = "SLO 위반"
OVERFLOW = "넘침"
TIGHT = "여유 부족"
NORMAL = "정상"
CLASSES = (MEAS_IMPOSSIBLE, PRED_IMPOSSIBLE, SLO_VIOLATION, OVERFLOW, TIGHT, NORMAL)
FAILURES = (SLO_VIOLATION, OVERFLOW)

# 실패 원인 (§4.3)
CAUSE_SPLIT = "SLO 경계에서 배치가 갈림"
CAUSE_OVERPRED = "같은 배치의 처리량 과대 예측"
CAUSE_NO_BATCH = "실측에서 쓸 수 있는 배치 없음"

DEFAULT_GEN_DEMANDS = "0.5,1,2,3,5,7,10,15,20,30,50,100"
DEFAULT_IMG_DEMANDS = "10,100,1000,10000"


def _fatal(message: str) -> None:
    print(f"recommend_agreement.py: {message}", file=sys.stderr)
    sys.exit(1)


def _num(x: Any) -> float | None:
    return float(x) if isinstance(x, (int, float)) and not isinstance(x, bool) and x == x else None


def _pkey(params: str | dict | None) -> str:
    """대조 CSV 의 params 문자열과 jsonl 의 params 를 같은 키로 (`results_io.params_key`)."""
    if isinstance(params, str):
        try:
            params = json.loads(params) if params else {}
        except ValueError:
            return params
    return results_io.params_key(params)


# --------------------------------------------------------------------------
# 입력
# --------------------------------------------------------------------------


def load_predicted(paths: list[Path]) -> tuple[dict[tuple, dict[str, list[dict[str, Any]]]], list[dict[str, Any]], list[dict[str, Any]]]:
    """대조 CSV → {(모델, params_key): {인스턴스: [점]}} (예측 곡선 재료), 뺀 행 목록, 원 점 목록.
    점 = {batch, p_rps, p_p90, p_median, m_rps, m_lat, mode, n_new}. m_* 는 시험용 경로(`--measured-from-compare`)에만 쓴다 (트랩 H)."""
    excluded: list[dict[str, Any]] = []
    pts = agreement.load_points(paths, excluded_rows=excluded)
    out: dict[tuple, dict[str, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    for p in pts:
        out[(p["model"], _pkey(p["params"]))][p["instance"]].append(p)
    return out, excluded, pts


def predicted_curve(points: list[dict[str, Any]], variant: str) -> list[dict[str, float]]:
    """(가) p90: lat = 예측 P90 (배수 없음, 트랩 G). (나) median: lat = 예측 중앙값 — 여유 배수는 prepare_type(latency_margin=) 에서 곱한다."""
    key = "p_p90" if variant == "p90" else "p_median"
    out = []
    for p in points:
        rps, lat = _num(p.get("p_rps")), _num(p.get(key))
        if rps is None or lat is None or rps <= 0:
            continue
        out.append({"batch": int(p["batch"]), "rps": rps, "lat": lat})
    return sorted(out, key=lambda x: x["batch"])


def measured_from_compare(pred: dict[tuple, dict[str, list[dict[str, Any]]]]) -> list[dict[str, Any]]:
    """**시험용 경로** (§7-4): 실측 곡선을 대조 CSV 의 실측 열(A 처리량·SLO 판정 지연)로 만든다. §8 참고값 재현 확인에만 쓴다."""
    conds = []
    for (model, pk), by_inst in pred.items():
        any_pt = next(iter(next(iter(by_inst.values()))))
        params = json.loads(pk)
        curves = {}
        for inst, pts in by_inst.items():
            cur = [{"batch": int(p["batch"]), "rps": p["m_single"], "lat": p["m_lat"]} for p in pts
                   if _num(p.get("m_single")) is not None and _num(p.get("m_lat")) is not None]
            if cur:
                curves[inst] = sorted(cur, key=lambda x: x["batch"])
        conds.append({
            "model": model, "workload_type": None, "params": params, "params_json": pk, "mode": any_pt["mode"], "n_new": any_pt["n_new"],
            "label": sel.condition_label(model, params), "curves": curves,
        })
    return sorted(conds, key=lambda c: (c["mode"] != "generate", c["label"]))


def stale_check(conds: list[dict[str, Any]], csv_points: list[dict[str, Any]], excluded: list[dict[str, Any]]) -> dict[str, Any]:
    """트랩 I — 실측(jsonl)에 ok 점이 있는데 대조 CSV 에 실측 ok 행이 없는 (인스턴스·조건·배치) 수. CSV 가 실측 파일보다 낡았다는 신호."""
    csv_ok = {(p["instance"], p["model"], _pkey(p["params"]), int(p["batch"])) for p in csv_points}
    csv_ok |= {(e["instance"], e["model"], _pkey(e["params"]), int(float(e["batch"]))) for e in excluded if e.get("measured_status") == "ok"}
    csv_err = {(e["instance"], e["model"], _pkey(e["params"]), int(float(e["batch"]))) for e in excluded if e.get("measured_status") not in (None, "ok")}
    missing, stale = Counter(), Counter()
    for c in conds:
        for inst, pts in c["curves"].items():
            for p in pts:
                key = (inst, c["model"], c["params_json"], int(p["batch"]))
                if key in csv_ok:
                    continue
                if key in csv_err:
                    stale[inst] += 1
                else:
                    missing[inst] += 1
    return {"missing": missing, "stale": stale}


# --------------------------------------------------------------------------
# 평가 (§4) — 순수 함수
# --------------------------------------------------------------------------


def classify(
    d: float, target: float, rm: dict[str, Any], rp: dict[str, Any], pm: dict[str, rec.Prepared]
) -> tuple[str, float | None]:
    """§4.2 — (분류, 실측 사용률 u_m). 분류는 정확히 하나. 불가 종류가 있으면 u_m 을 계산하지 않는다 (트랩 F)."""
    if rm["status"] != "ok":
        return MEAS_IMPOSSIBLE, None
    if rp["status"] != "ok":
        return PRED_IMPOSSIBLE, None
    counts = rp["cheapest"]["counts"]
    if any(k not in pm or not pm[k].ok for k in counts):
        return SLO_VIOLATION, None
    u = d / sum(n * pm[k].cap for k, n in counts.items())
    if u > 1.0 * (1.0 + _EPS):
        return OVERFLOW, u
    if u > target * (1.0 + _EPS):
        return TIGHT, u
    return NORMAL, u


def _max_usable_batch(p: rec.Prepared) -> int | None:
    return max(int(x["batch"]) for x in p.usable) if p.ok and p.usable else None


def failure_cause(counts: dict[str, int], pp: dict[str, rec.Prepared], pm: dict[str, rec.Prepared]) -> dict[str, Any]:
    """§4.3 원인 — 구성 안에서 `예측 cap ÷ 실측 cap` 이 가장 큰 종류(실측 불가 종류가 있으면 그 종류). 용량 배치가 다르면 '배치가 갈림',
    같으면 '처리량 과대 예측'. 시험 코드의 규칙(쓸 수 있는 최대 배치 비교)도 함께 남긴다."""
    per = {}
    for k in counts:
        p, m = pp[k], pm.get(k)
        m_ok = m is not None and m.ok
        per[k] = {
            "ratio": (p.cap / m.cap) if m_ok and m.cap > 0 else math.inf,
            "p_cap_batch": p.cap_batch, "m_cap_batch": m.cap_batch if m_ok else None,
            "p_max_batch": _max_usable_batch(p), "m_max_batch": _max_usable_batch(m) if m_ok else None, "m_ok": m_ok,
        }
    worst = max(per, key=lambda k: (per[k]["ratio"], k))
    w = per[worst]
    if not w["m_ok"]:
        cause = trial = CAUSE_NO_BATCH
    else:
        cause = CAUSE_SPLIT if w["p_cap_batch"] != w["m_cap_batch"] else CAUSE_OVERPRED
        trial = CAUSE_SPLIT if (w["p_max_batch"] or 0) > (w["m_max_batch"] or 0) else CAUSE_OVERPRED
    return {"type": worst, "ratio": w["ratio"], "cause": cause, "cause_trial_rule": trial, "per_type": per}


def similar_bundle(
    rp: dict[str, Any], pp: dict[str, rec.Prepared], d: float, opt: rec.Options, pcts: list[float]
) -> dict[float, list[dict[str, int]]]:
    """§4.4 — 예측 추천의 동급 묶음: 비용이 R_p 의 (1 + s/100) 배 이내인 최소 구성 + R_p 자신 (s 마다)."""
    base = rp["cheapest"]
    cands = rec.min_configs(pp, d, max_types=opt.max_types, target=opt.target_utilization)
    costs = [(c, sum(n * pp[k].price for k, n in c.items())) for c in cands]
    out = {}
    for s in pcts:
        limit = base["cost_hour"] * (1.0 + s / 100.0) * (1.0 + _EPS)
        bundle = {rec.config_name(base["counts"]): base["counts"]}
        for c, x in costs:
            if x <= limit:
                bundle.setdefault(rec.config_name(c), c)
        out[s] = list(bundle.values())
    return out


def evaluate_cell(
    d: float, limit: float | None, target: float, rm: dict[str, Any], rp: dict[str, Any],
    pm: dict[str, rec.Prepared], pp: dict[str, rec.Prepared], opt: rec.Options, similar_pcts: list[float],
) -> dict[str, Any]:
    """칸 하나 (§4.2·§4.3·§4.4)."""
    cls, u = classify(d, target, rm, rp, pm)
    cell: dict[str, Any] = {"class": cls, "u_m": u}
    if cls in (MEAS_IMPOSSIBLE, PRED_IMPOSSIBLE):
        return cell
    c_m, c_p = rm["cheapest"], rp["cheapest"]
    counts = c_p["counts"]
    cost_p = sum(n * pm[k].price for k, n in counts.items())  # 가격은 예측·실측 준비에서 같다
    cell.update({
        "config_p": c_p["name"], "config_m": c_m["name"], "cost_p": cost_p, "cost_m": c_m["cost_hour"],
        "cost_diff": cost_p / c_m["cost_hour"] - 1.0,  # 음수를 자르지 않는다 (트랩 E)
        "config_match": counts == c_m["counts"], "types_match": set(counts) == set(c_m["counts"]),
        "verdict_p": c_p["verdict"],
    })
    if cls in FAILURES:
        cell.update(failure_cause(counts, pp, pm))
    else:
        e = rec.evaluate_config(counts, pm, d, limit, wait_factor=opt.wait_factor)
        op_p = {k: v["op_batch"] for k, v in c_p["per_type"].items()}
        op_m = {k: v["op_batch"] for k, v in e["per_type"].items()}
        cell.update({"op_batch_p": op_p, "op_batch_m": op_m, "op_match": op_p == op_m,
                     "op_type_matches": sum(op_p[k] == op_m[k] for k in op_p), "op_types": len(op_p), "verdict_m": e["verdict"]})
    bundles = similar_bundle(rp, pp, d, opt, similar_pcts)
    cell["similar"] = {
        s: {"size": len(b), "config_in": any(c == c_m["counts"] for c in b), "types_in": any(set(c) == set(c_m["counts"]) for c in b)}
        for s, b in bundles.items()
    }
    return cell


def grid_points(margins: list[float], targets: list[float], with_p90: bool) -> list[tuple[str, float | None, float]]:
    """§3 — (가) × targets + (나) × margins × targets. 변형 'p90' 은 margin 이 없다 (None)."""
    g: list[tuple[str, float | None, float]] = []
    if with_p90:
        g += [("p90", None, t) for t in targets]
    g += [("median", m, t) for m in margins for t in targets]
    return g


def grid_label(variant: str, margin: float | None, target: float) -> str:
    return f"(가) P90 · target {target:g}" if variant == "p90" else f"(나) 중앙값 × {margin:g} · target {target:g}"


# --------------------------------------------------------------------------
# 집계
# --------------------------------------------------------------------------


def _q(vals: list[float], q: float) -> float | None:
    if not vals:
        return None
    v = sorted(vals)
    return v[min(len(v) - 1, int(q * (len(v) - 1)))]


def summarize(cells: list[dict[str, Any]]) -> dict[str, Any]:
    cls = Counter(c["class"] for c in cells)
    assert sum(cls.values()) == len(cells)
    diffs = [c["cost_diff"] for c in cells if "cost_diff" in c]
    fails = [c for c in cells if c["class"] in FAILURES]
    over_u = [c["u_m"] for c in cells if c["class"] == OVERFLOW]
    neg = [c for c in cells if c.get("cost_diff", 0) < -_EPS]
    ok_cells = [c for c in cells if "op_match" in c]
    evaluated = len(cells) - cls[MEAS_IMPOSSIBLE]
    return {
        "cells": len(cells), "evaluated": evaluated, **{k: cls.get(k, 0) for k in CLASSES},
        "failures": len(fails), "failure_rate": len(fails) / evaluated if evaluated else None,
        "tight_09": sum(1 for c in cells if c["class"] in (TIGHT, NORMAL) and c["u_m"] is not None and 0.9 * (1 + _EPS) < c["u_m"] <= 1 + _EPS),
        "config_match": sum(1 for c in cells if c.get("config_match")), "types_match": sum(1 for c in cells if c.get("types_match")),
        "with_both": len(diffs),
        "cost_diff_median": sel.median(diffs), "cost_diff_mean": (sum(diffs) / len(diffs)) if diffs else None,
        "cost_diff_p90": _q(diffs, 0.9), "cost_diff_max": max(diffs) if diffs else None,
        "cost_diff_negative": len(neg), "negative_and_failed": sum(1 for c in neg if c["class"] in FAILURES),
        "overflow_u_median": sel.median(over_u), "overflow_u_max": max(over_u) if over_u else None,
        "op_match": sum(1 for c in ok_cells if c["op_match"]), "op_cells": len(ok_cells),
        "op_type_matches": sum(c["op_type_matches"] for c in ok_cells), "op_types": sum(c["op_types"] for c in ok_cells),
    }


def dominated(rows: list[dict[str, Any]], fail_key: str = "failures", cost_key: str = "cost_diff_mean") -> set[int]:
    """§5-1 경계선 — 다른 칸보다 실패도 많고(같거나 많고) 비용 차이도 큰(같거나 큰) 칸, 적어도 하나는 엄격히. 인덱스 집합."""
    out = set()
    for i, a in enumerate(rows):
        for j, b in enumerate(rows):
            if i == j or a[cost_key] is None or b[cost_key] is None:
                continue
            if b[fail_key] <= a[fail_key] and b[cost_key] <= a[cost_key] + _EPS and (b[fail_key] < a[fail_key] or b[cost_key] < a[cost_key] - _EPS):
                out.add(i)
                break
    return out


def tier_group(cond: dict[str, Any], tier: str) -> str:
    return tier if cond["mode"] == "generate" else "이미지"


# --------------------------------------------------------------------------
# 실행
# --------------------------------------------------------------------------


def _parse_list(text: str, flag: str, *, lo: float = 0.0, hi: float = math.inf, lo_open: bool = True) -> list[float]:
    vals = []
    for item in str(text).split(","):
        item = item.strip()
        if not item:
            continue
        try:
            v = float(item)
        except ValueError:
            _fatal(f"{flag}: 숫자가 아닌 값 {item!r}")
        ok = (v > lo if lo_open else v >= lo) and v <= hi and math.isfinite(v)
        if not ok:
            _fatal(f"{flag}: 범위 밖 값 {item!r}")
        vals.append(v)
    if not vals:
        _fatal(f"{flag}: 값이 비어 있습니다")
    return vals


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="추천 일치율 — 예측 곡선으로 고른 구성을 실측 곡선으로 평가 (명령서 18)")
    p.add_argument("--results", required=True, nargs="+", help="2라운드 jsonl 패턴 (실측 곡선, 17 과 같다)")
    p.add_argument("--compare", required=True, nargs="+", help="대조 CSV 패턴 (예측 곡선). 인스턴스 = 파일 이름 compare_<인스턴스>.csv")
    p.add_argument("--prices", required=True)
    p.add_argument("--slo-per-token-ms", default=None, help="기본 25,50,100")
    p.add_argument("--slo-ms", default=None, help="기본 50,100")
    p.add_argument("--demand-rps", default=DEFAULT_GEN_DEMANDS)
    p.add_argument("--image-demand-rps", default=DEFAULT_IMG_DEMANDS)
    p.add_argument("--max-samples", type=int, default=3)
    p.add_argument("--max-types", type=int, default=2)
    p.add_argument("--hours-per-month", type=float, default=sel.HOURS_PER_MONTH, help="이 리포트는 시간당만 쓴다 (17 과의 인자 호환)")
    p.add_argument("--margins", default="1.0,1.05,1.1,1.2,1.3", help="(나) 변형의 여유 배수 목록 (≥ 1)")
    p.add_argument("--targets", default="1.0,0.9,0.8,0.7", help="목표 사용률 목록 (0 초과 1 이하)")
    p.add_argument("--similar-pcts", default="5,10,20", help="동급 기준 목록 (%%)")
    p.add_argument("--no-p90", action="store_true", help="(가) 변형을 계산하지 않는다")
    p.add_argument("--measured-from-compare", action="store_true",
                   help="**시험용**: 실측 곡선을 대조 CSV 의 실측 열로 만든다 (§8 참고값 재현 확인 전용, 트랩 H). 기본은 jsonl")
    p.add_argument("--only", default=None)
    p.add_argument("--only-params", default=None)
    p.add_argument("--out-dir", default=None)
    p.add_argument("--allow-synthetic", action="store_true")
    return p.parse_args(argv)


def run(args: argparse.Namespace) -> dict[str, Any]:
    started = time.perf_counter()
    if args.max_types not in (1, 2):
        _fatal(f"--max-types 는 1 또는 2 (받은 값 {args.max_types})")
    if args.max_samples < 0:
        _fatal("--max-samples 는 0 이상")
    margins = _parse_list(args.margins, "--margins", lo=1.0, lo_open=False)
    targets = _parse_list(args.targets, "--targets", hi=1.0)
    pcts = _parse_list(args.similar_pcts, "--similar-pcts", lo=0.0, lo_open=False)
    gen_d = _parse_list(args.demand_rps, "--demand-rps")
    img_d = _parse_list(args.image_demand_rps, "--image-demand-rps")
    per_token = sel.parse_slo_list(args.slo_per_token_ms, flag="--slo-per-token-ms") if args.slo_per_token_ms else list(sel.DEFAULT_SLO_PER_TOKEN_MS)
    ms = sel.parse_slo_list(args.slo_ms, flag="--slo-ms") if args.slo_ms else list(sel.DEFAULT_SLO_MS)

    prices = rec.load_prices(args.prices)
    result_paths = results_io.expand_patterns(args.results)
    compare_paths = results_io.expand_patterns(args.compare)
    synthetic = results_io.check_synthetic_guard(result_paths + compare_paths, args.allow_synthetic)
    out_dir = Path(args.out_dir) if args.out_dir else results_io.default_out_dir(synthetic) / "recommend_agreement"
    out_dir.mkdir(parents=True, exist_ok=True)

    pred, excluded_rows, csv_points = load_predicted(compare_paths)
    if args.measured_from_compare:
        conds = measured_from_compare(pred)
        info = {"skipped_round1_rows": 0}
    else:
        conds, info = rec.load_conditions(result_paths, allow_synthetic=args.allow_synthetic, max_samples=args.max_samples)
    stale = stale_check(conds, csv_points, excluded_rows) if not args.measured_from_compare else {"missing": Counter(), "stale": Counter()}
    conds = rec.filter_conditions(conds, args.only, args.only_params)

    # 조건을 뺀 이유 (§2.1)
    excl_by_cond: dict[tuple, Counter] = defaultdict(Counter)
    for e in excluded_rows:
        excl_by_cond[(e["model"], _pkey(e["params"]))][e["reason"] if e["reason"] != "상태 ok 아님" else (
            "예측 실패" if e.get("prediction_status") != "ok" else "실측 상태 ok 아님(대조 CSV)")] += 1
    dropped: Counter = Counter()
    used: list[dict[str, Any]] = []
    for c in conds:
        key = (c["model"], c["params_json"])
        p_by = pred.get(key, {})
        cands = sorted(i for i in c["curves"] if i in p_by and prices.get(i) is not None and predicted_curve(p_by[i], "median"))
        if len(cands) < 2:
            if not p_by:
                why = excl_by_cond.get(key)
                dropped["예측 없음 — " + (why.most_common(1)[0][0] if why else "대조 CSV 에 조건 없음")] += 1
            else:
                dropped["두 곡선이 모두 있는 인스턴스 2개 미만"] += 1
            continue
        used.append({**c, "cands": cands, "pred": {i: p_by[i] for i in cands}})

    grid = grid_points(margins, targets, not args.no_p90)
    rows: list[dict[str, Any]] = []
    for c in used:
        types_m = {i: rec.TypeCurve(i, prices[i], c["curves"][i]) for i in c["cands"]}  # 실측은 전체 곡선 (트랩 A)
        pred_curves = {v: {i: rec.TypeCurve(i, prices[i], predicted_curve(c["pred"][i], v)) for i in c["cands"]} for v in ("p90", "median")}
        for tier, limit in round2.tiers_for(c, per_token, ms):
            if limit is None:
                continue  # SLO 없음 단계는 평가하지 않는다 (지연 변형의 차이가 없다 — §8 의 2,448칸 정의와 같다)
            pm = {i: rec.prepare_type(t, limit) for i, t in types_m.items()}  # 실측에는 배수를 곱하지 않는다 (트랩 C)
            pp_cache: dict[tuple, dict[str, rec.Prepared]] = {}
            for d in (gen_d if c["mode"] == "generate" else img_d):
                rm_cache: dict[float, dict[str, Any]] = {}
                for variant, margin, target in grid:
                    opt = rec.Options(target_utilization=target, max_types=args.max_types)
                    if target not in rm_cache:
                        rm_cache[target] = rec.recommend(pm, d, limit, opt)
                    pk = (variant, margin)
                    if pk not in pp_cache:
                        pp_cache[pk] = {i: rec.prepare_type(t, limit, latency_margin=margin or 1.0) for i, t in pred_curves[variant].items()}
                    pp = pp_cache[pk]
                    rp = rec.recommend(pp, d, limit, opt)
                    cell = evaluate_cell(d, limit, target, rm_cache[target], rp, pm, pp, opt, pcts)
                    cell.update({"model": c["model"], "params": c["params_json"], "label": c["label"], "mode": c["mode"], "tier": tier,
                                 "tier_group": tier_group(c, tier), "limit_ms": limit, "demand_rps": d, "variant": variant, "margin": margin,
                                 "target": target, "grid": grid_label(variant, margin, target)})
                    rows.append(cell)

    by_grid: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_grid[r["grid"]].append(r)
    summary = []
    for variant, margin, target in grid:
        g = grid_label(variant, margin, target)
        s = summarize(by_grid[g])
        summary.append({"grid": g, "variant": variant, "margin": margin, "target": target, **s})
    n_cells = {s["cells"] for s in summary}
    if len(n_cells) > 1:
        _fatal(f"격자 칸마다 칸 수가 다르다 {n_cells} — 로직 오류")

    meta = {
        "conditions_total": len(conds), "conditions_used": len(used), "dropped": dropped, "stale": stale,
        "excluded_rows": Counter(e["reason"] for e in excluded_rows), "info": info, "per_token": per_token, "ms": ms,
        "candidates": Counter(len(c["cands"]) for c in used), "pcts": pcts, "measured_from_compare": args.measured_from_compare,
        "max_samples": args.max_samples,
    }
    written = write_outputs(out_dir, rows, summary, meta, args)
    for p in written:
        print(f"작성: {p}")
    print(f"조건 {len(used)}/{len(conds)}개 · 격자 {len(grid)}칸 × {next(iter(n_cells)) if n_cells else 0}칸 · {time.perf_counter() - started:.1f}초")
    return {"rows": rows, "summary": summary, "meta": meta, "out_dir": out_dir}


# --------------------------------------------------------------------------
# 출력 (§5)
# --------------------------------------------------------------------------


def _pct(x: float | None, nd: int = 0, signed: bool = True) -> str:
    if x is None:
        return "—"
    return f"{x * 100:+.{nd}f}%" if signed else f"{x * 100:.{nd}f}%"


def header(meta: dict[str, Any], args: argparse.Namespace) -> list[str]:
    st = meta["stale"]
    lines = [
        f"- {sel.LATENCY_NOTE}",
        f"- {sel.VCPU_NOTE}",
        "- g7 은 torch 2.7.1·8 vCPU 라 다른 인스턴스와 측정 조건이 다르다",
        "- 비용은 온디맨드 **시간당** 가격으로만 계산한다 (월 환산 없음). 요청이 고르게 들어온다고 가정한다",
        "- 예측 추천 = 예측 곡선으로 고른 최저 비용안 `C`, 실측 최적 = 실측 곡선으로 고른 최저 비용안. 두 추천은 같은 후보 인스턴스·같은 목표 사용률로 고른다. "
        "여유 배수는 예측 곡선에만 곱한다(실측은 그대로, M3)",
        "- 분류(칸마다 하나): 실측 불가 / 추천 불가(예측이 SLO 불가) / **SLO 위반**(C 의 종류가 실측에서 쓸 수 있는 배치가 없음) / **넘침**(실측 사용률 u_m > 1) / "
        "여유 부족(target < u_m ≤ 1) / 정상. 실패 = SLO 위반 + 넘침. 표는 관찰이다 — '예측기가 틀렸다' 가 아니라 '예측 곡선으로 고른 구성이 실측에서 모자랐다' 이다",
        "- 비용 차이 = C 의 시간당 비용 ÷ 실측 최적의 시간당 비용 − 1. 음수(예측이 더 싸게 고름)는 자르지 않는다 — 대개 실패와 같이 나온다",
        f"- **임의값**: SLO 단계(출력 토큰당 {'·'.join(f'{v:g}' for v in meta['per_token'])}ms, 이미지 {'·'.join(f'{v:g}' for v in meta['ms'])}ms), "
        "여유 배수·목표 사용률·동급 기준의 후보 값, 2% 동률(용량 배치). **권장값을 이 리포트가 정하지 않는다** — 고르는 것은 사용자다",
        f"- 조건: {meta['conditions_used']}/{meta['conditions_total']}개 사용 (후보 인스턴스 수 분포 "
        + ", ".join(f"{k}종 {v}" for k, v in sorted(meta["candidates"].items())) + "). 뺀 조건: "
        + (", ".join(f"{k} {v}" for k, v in sorted(meta["dropped"].items())) or "없음"),
        "- 대조 CSV 에서 뺀 행(agreement 규칙): " + (", ".join(f"{k} {v}" for k, v in sorted(meta["excluded_rows"].items())) or "없음"),
        "- SLO 없음 단계는 평가하지 않는다 (지연 변형·여유 배수와 무관 — §8 의 칸 정의와 같다)",
    ]
    if meta["measured_from_compare"]:
        lines.append("- **시험용 경로**: 실측 곡선을 대조 CSV 의 실측 열로 만들었다 (`--measured-from-compare`, §8 참고값 재현 확인 전용). 기본은 jsonl")
    else:
        lines.append(f"- 실측 곡선: jsonl, 측정 앞 {meta['max_samples']}샘플(0 = 행의 값), 16 의 대체 규칙(재측정 행이 실패 행을 대체). 예측이 없는 배치도 실측 곡선에는 남는다")
        if st["stale"] or st["missing"]:
            lines.append(
                "- **대조 CSV 가 실측보다 낡았다 (트랩 I)**: 실측 ok 인데 CSV 에서 실측이 error 인 점 "
                + (", ".join(f"{k} {v}" for k, v in sorted(st["stale"].items())) or "0")
                + " · CSV 에 행이 없는 점 " + (", ".join(f"{k} {v}" for k, v in sorted(st["missing"].items())) or "0")
                + " — 이 점들의 예측은 쓰지 못했다. compare 를 다시 돌리면 들어온다"
            )
    return lines


def _summary_cells(s: dict[str, Any]) -> list[str]:
    return [
        str(s["evaluated"]), str(s[PRED_IMPOSSIBLE]), str(s[SLO_VIOLATION]), str(s[OVERFLOW]), str(s[TIGHT]), str(s[NORMAL]),
        f"{s['failures']} ({_pct(s['failure_rate'], 1, False)})", str(s["tight_09"]), str(s["config_match"]),
        f"{_pct(s['cost_diff_median'])} · {_pct(s['cost_diff_mean'])} · {_pct(s['cost_diff_p90'])} · {_pct(s['cost_diff_max'])}",
        f"{s['cost_diff_negative']} ({s['negative_and_failed']})",
    ]


SUMMARY_COLS = ["평가", "추천 불가", "SLO 위반", "넘침", "여유 부족", "정상", "실패 (비율)", "0.9<u_m≤1", "구성 일치",
                "비용 차이 중앙값·평균·p90·최대", "음수 (그중 실패)"]


def write_outputs(out_dir: Path, rows: list[dict[str, Any]], summary: list[dict[str, Any]], meta: dict[str, Any], args: argparse.Namespace) -> list[Path]:
    written = []
    head = header(meta, args)
    md = ["# 추천 일치율 — 예측 곡선으로 고른 구성을 실측으로 평가 (명령서 18)", "", *head, ""]

    md += ["## 1. 격자 요약", "", f"칸 수 = 격자 한 칸마다 {summary[0]['cells'] if summary else 0}. 실패 비율의 분모 = 평가(실측 불가 제외).", "",
           "| 변형 · margin · target | " + " | ".join(SUMMARY_COLS) + " |", "|" + "---|" * (len(SUMMARY_COLS) + 1)]
    for s in summary:
        md.append(f"| {s['grid']} | " + " | ".join(_summary_cells(s)) + " |")
    md.append("")

    # SLO 단계별
    groups = []
    for r in rows:
        if r["tier_group"] not in groups:
            groups.append(r["tier_group"])
    md += ["## 2. SLO 단계별 — 넘침·SLO 위반과 넘친 칸의 실측 사용률", "",
           "| 변형 · margin · target | 단계 | 칸 | SLO 위반 | 넘침 | u_m 중앙값 | u_m 최대 | 여유 부족 | 비용 차이 중앙값 |", "|---|---|---|---|---|---|---|---|---|"]
    by = defaultdict(list)
    for r in rows:
        by[(r["grid"], r["tier_group"])].append(r)
    for s in summary:
        for gname in groups:
            x = summarize(by[(s["grid"], gname)]) if by[(s["grid"], gname)] else None
            if x:
                md.append(f"| {s['grid']} | {gname} | {x['cells']} | {x[SLO_VIOLATION]} | {x[OVERFLOW]} | {sel.fmt(x['overflow_u_median'], 2)} | "
                          f"{sel.fmt(x['overflow_u_max'], 2)} | {x[TIGHT]} | {_pct(x['cost_diff_median'])} |")
    md.append("")

    # 인스턴스별 · 원인
    insts = sorted({r["type"] for r in rows if r["class"] in FAILURES})
    md += ["## 3. 실패 칸의 원인이 된 종류 (구성 안에서 `예측 cap ÷ 실측 cap` 이 가장 큰 종류)", "",
           "셀 = 횟수 (그 종류의 예측 cap ÷ 실측 cap 중앙값). SLO 위반 칸은 실측에서 쓸 수 있는 배치가 없는 종류(비율 ∞).", "",
           "| 변형 · margin · target | " + " | ".join(rec._short(i) for i in insts) + " |", "|" + "---|" * (len(insts) + 1)]
    cause_rows = []
    for s in summary:
        fails = [r for r in by_grid(rows, s["grid"]) if r["class"] in FAILURES]
        cells = []
        for i in insts:
            ratios = [r["ratio"] for r in fails if r["type"] == i]
            fin = [x for x in ratios if math.isfinite(x)]
            cells.append(f"{len(ratios)} ({sel.fmt(sel.median(fin), 2)})" if ratios else "0")
        md.append(f"| {s['grid']} | " + " | ".join(cells) + " |")
        cc = Counter(r["cause"] for r in fails)
        ct = Counter(r["cause_trial_rule"] for r in fails)
        cause_rows.append((s["grid"], cc, ct, len(fails), [r["ratio"] for r in fails if math.isfinite(r["ratio"])]))
    md += ["", "## 4. 실패의 원인", "",
           f"규칙(§4.3): 원인 종류의 **용량 배치**(2% 동률로 고른 배치)가 예측·실측에서 다르면 '{CAUSE_SPLIT}', 같으면 '{CAUSE_OVERPRED}'. "
           "괄호 = 시험 코드의 규칙(쓸 수 있는 **최대** 배치가 예측에서 더 크면 갈림).", "",
           f"| 변형 · margin · target | 실패 | {CAUSE_SPLIT} | {CAUSE_OVERPRED} | {CAUSE_NO_BATCH} | 원인 종류의 예측÷실측 cap 중앙값 · p90 |", "|---|---|---|---|---|---|"]
    for g, cc, ct, n, ratios in cause_rows:
        md.append(f"| {g} | {n} | {cc[CAUSE_SPLIT]} ({ct[CAUSE_SPLIT]}) | {cc[CAUSE_OVERPRED]} ({ct[CAUSE_OVERPRED]}) | {cc[CAUSE_NO_BATCH]} | "
                  f"{sel.fmt(sel.median(ratios), 2)} · {sel.fmt(_q(ratios, 0.9), 2)} |")
    md.append("")

    # 경계선
    dom = dominated(summary)
    md += ["## 5. 경계선 — 실패와 비용 차이", "",
           "비용 축은 비용 차이 **평균**이다(중앙값은 대부분 0% 라 칸을 가르지 못한다). ✗ = 다른 칸보다 실패가 같거나 많고 비용 차이도 같거나 큰 칸(지배당함). "
           "권장값을 정하지 않는다.", "",
           "| 변형 · margin · target | 실패 | 실패 비율 | 비용 차이 평균 | 중앙값 | p90 | 지배당함 |", "|---|---|---|---|---|---|---|"]
    for idx, s in enumerate(summary):
        md.append(f"| {s['grid']} | {s['failures']} | {_pct(s['failure_rate'], 1, False)} | {_pct(s['cost_diff_mean'], 1)} | {_pct(s['cost_diff_median'])} | "
                  f"{_pct(s['cost_diff_p90'])} | {'✗' if idx in dom else ''} |")
    md.append("")

    # 동급
    pcts = meta["pcts"]
    md += ["## 6. 동급 기준의 근거 (§4.4)", "",
           "예측 추천의 동급 묶음(비용이 R_p 의 1 + s/100 배 이내인 최소 구성 + R_p) 안에 실측 최적의 구성이 들어 있는 비율. 괄호 = 종류 집합 기준. 분모 = 두 추천이 다 있는 칸.", "",
           "| 변형 · margin · target | " + " | ".join(f"{s:g}%: 포함 (종류) · 묶음 평균 크기" for s in pcts) + " |", "|" + "---|" * (len(pcts) + 1)]
    sim_rows = []
    for s in summary:
        cells_g = [r for r in by_grid(rows, s["grid"]) if "similar" in r]
        parts = []
        for p in pcts:
            n = len(cells_g)
            inc = sum(1 for r in cells_g if r["similar"][p]["config_in"])
            inc_t = sum(1 for r in cells_g if r["similar"][p]["types_in"])
            size = sum(r["similar"][p]["size"] for r in cells_g) / n if n else None
            parts.append(f"{_pct(inc / n if n else None, 1, False)} ({_pct(inc_t / n if n else None, 1, False)}) · {sel.fmt(size, 2)}")
            sim_rows.append({"grid": s["grid"], "similar_pct": p, "cells": n, "config_in": inc, "types_in": inc_t, "mean_bundle_size": size})
        md.append(f"| {s['grid']} | " + " | ".join(parts) + " |")
    md.append("")

    # 운영 배치·판정
    md += ["## 7. 운영 배치 일치·판정 라벨 교차표 (실패 칸 제외)", "",
           "운영 배치 = 예측이 고른 종류별 운영 배치 vs 같은 구성을 실측으로 평가했을 때의 운영 배치. 판정 = 예측 판정 → 실측 판정 (통과·경계).", "",
           "| 변형 · margin · target | 칸 | 운영 배치 일치 (칸) | (종류 단위) | 통과→통과 | 통과→경계 | 경계→통과 | 경계→경계 |", "|---|---|---|---|---|---|---|---|"]
    for s in summary:
        ok = [r for r in by_grid(rows, s["grid"]) if "op_match" in r]
        x = Counter((r["verdict_p"], r["verdict_m"]) for r in ok)
        P, E = sel.VERDICT_PASS, sel.VERDICT_EDGE
        md.append(f"| {s['grid']} | {len(ok)} | {_pct(s['op_match'] / len(ok) if ok else None, 1, False)} | "
                  f"{_pct(s['op_type_matches'] / s['op_types'] if s['op_types'] else None, 1, False)} | {x[(P, P)]} | {x[(P, E)]} | {x[(E, P)]} | {x[(E, E)]} |")
    md.append("")
    path = out_dir / "recommend_agreement.md"
    path.write_text("\n".join(md) + "\n", encoding="utf-8")
    written.append(path)

    # csv
    csv_sum = []
    for idx, s in enumerate(summary):
        csv_sum.append({k: (round(v, 6) if isinstance(v, float) else v) for k, v in s.items()} | {"dominated": idx in dom})
    p2 = out_dir / "recommend_agreement.csv"
    sel.write_csv(p2, csv_sum)
    written.append(p2)
    p_sim = out_dir / "recommend_agreement_similar.csv"
    sel.write_csv(p_sim, sim_rows)
    written.append(p_sim)

    flat = []
    for r in rows:
        flat.append({
            "model": r["model"], "params": r["params"], "mode": r["mode"], "slo_tier": r["tier"], "limit_ms": r["limit_ms"], "demand_rps": r["demand_rps"],
            "variant": r["variant"], "margin": r["margin"], "target": r["target"], "class": r["class"], "u_m": r["u_m"],
            "config_pred": r.get("config_p"), "config_meas": r.get("config_m"), "cost_pred_usd_hour": r.get("cost_p"), "cost_meas_usd_hour": r.get("cost_m"),
            "cost_diff": r.get("cost_diff"), "config_match": r.get("config_match"), "types_match": r.get("types_match"),
            "op_match": r.get("op_match"), "verdict_pred": r.get("verdict_p"), "verdict_meas": r.get("verdict_m"),
            "cause": r.get("cause"), "cause_trial_rule": r.get("cause_trial_rule"), "cause_type": r.get("type"),
            "cause_cap_ratio": (r["ratio"] if math.isfinite(r["ratio"]) else "inf") if "ratio" in r else None,
            "cause_cap_batch_pred": r["per_type"][r["type"]]["p_cap_batch"] if "type" in r else None,
            "cause_cap_batch_meas": r["per_type"][r["type"]]["m_cap_batch"] if "type" in r else None,
        })
    p3 = out_dir / "recommend_agreement_rows.csv"
    sel.write_csv(p3, flat)
    written.append(p3)

    p4 = plot_frontier(out_dir / "recommend_agreement_frontier.png", summary, dom)
    if p4:
        written.append(p4)
    return written


def by_grid(rows: list[dict[str, Any]], g: str) -> list[dict[str, Any]]:
    return [r for r in rows if r["grid"] == g]


def plot_frontier(path: Path, summary: list[dict[str, Any]], dom: set[int]) -> Path | None:
    pts = [(i, s) for i, s in enumerate(summary) if s["cost_diff_mean"] is not None and s["failure_rate"] is not None]
    if not pts:
        return None
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(9, 6))
    for i, s in pts:
        color = "#9aa0a6" if i in dom else ("#d93025" if s["variant"] == "p90" else "#1a73e8")
        ax.scatter(s["cost_diff_mean"] * 100, s["failure_rate"] * 100, c=color, s=36, zorder=3)
        label = (f"P90 t{s['target']:g}" if s["variant"] == "p90" else f"m{s['margin']:g} t{s['target']:g}")
        ax.annotate(label, (s["cost_diff_mean"] * 100, s["failure_rate"] * 100), fontsize=7, xytext=(3, 3), textcoords="offset points")
    ax.set_xlabel("cost difference vs measured optimum, mean (%)")
    ax.set_ylabel("failure rate (SLO violation + overflow, %)")
    ax.set_title("Recommendation agreement: predicted-curve picks evaluated on measured curves")
    ax.grid(alpha=0.3)
    from matplotlib.lines import Line2D

    ax.legend(handles=[Line2D([], [], marker="o", ls="", color="#1a73e8", label="median x margin"),
                       Line2D([], [], marker="o", ls="", color="#d93025", label="P90"),
                       Line2D([], [], marker="o", ls="", color="#9aa0a6", label="dominated")], loc="upper right")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


def main(argv: list[str] | None = None) -> None:
    run(_parse_args(argv))


if __name__ == "__main__":
    main()
