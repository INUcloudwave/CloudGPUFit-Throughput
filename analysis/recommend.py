"""인스턴스 추천 — 요청량 → 대수·배치·비용 (명령서 17).

곡선(인스턴스 × 모델 × params 의 배치별 점)에서 SLO 를 만족하는 구성({종류: 대수}, 종류는 최대 2개) 중
**시간당 비용**이 가장 싼 것(최저 비용안)과, 예산 안에서 처리 시간 T 가 가장 짧은 것(예산 활용안)을 고른다.
월 환산(시간당 × hours_per_month)은 표시용이다 — 순위·예산 비교·절감률은 전부 시간당 값으로 한다 (트랩 M).

로직은 곡선의 출처와 무관하다: 점마다 `batch`·`rps`(요청/초, T2)·`lat`(SLO 판정 지연 ms) 셋만 읽는다 (§2.1).
명령서 18 은 예측 곡선을 같은 형식(`TypeCurve`)으로 넣어 같은 함수를 부른다.

`eager_runtime` 을 import 하지 않는다 (D4). 실측을 보정하지 않는다 (M3) — `--latency-margin` 은 실측에서 1.0 만 허용한다.

실행:
    python -m analysis.recommend --results "results/r2/*/*.jsonl" "results/r2_fix/*/*.jsonl" \\
        --prices results/prices_us-east-1_r2.json --demand-rps 0.5,1,2,3,5,7,10,15,20,30,50,100 \\
        --slo-per-token-ms 50 --slo-ms 100 --max-samples 3
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import statistics
import sys
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

from analysis import round2
from analysis import selection as sel
from common import results_io

# 같은 비용·지연으로 볼 상대 허용치 (부동소수 비교용 — 임의값이 아니라 계산 오차 흡수)
_EPS = 1e-9


def _fatal(message: str) -> None:
    print(f"recommend.py: {message}", file=sys.stderr)
    sys.exit(1)


# --------------------------------------------------------------------------
# §2.1 곡선의 내부 형식 — 18 이 예측 점을 같은 형식으로 넣는다
# --------------------------------------------------------------------------


@dataclass
class TypeCurve:
    """후보 종류(인스턴스 타입) 하나의 곡선. points = [{"batch": int, "rps": 요청/초, "lat": SLO 판정 지연 ms}]."""

    name: str
    price: float  # 시간당 $ (null 인 종류는 TypeCurve 를 만들지 않는다 — 트랩 B)
    points: list[dict[str, float]]
    borrowed_from: str | None = None  # 크기 파일의 perf_base 곡선을 빌렸으면 그 이름 (§9: 차용 표시)
    ram_gb: float | None = None


@dataclass
class Prepared:
    """§3 — SLO 단계 하나에 대한 종류별 준비 결과."""

    name: str
    price: float
    ok: bool
    usable: list[dict[str, float]] = field(default_factory=list)  # 쓸 수 있는 배치 (batch 오름차순)
    cap: float = 0.0  # 한계 처리량 = 쓸 수 있는 배치의 rps 최댓값 (트랩 C)
    cap_batch: int | None = None  # 용량 배치 = pick_best 가 고른 배치 (2% 동률, 표시용)
    reason: str | None = None  # 불가 사유
    min_lat_point: dict[str, float] | None = None  # 불가일 때 가장 짧은 지연의 점
    borrowed_from: str | None = None


def prepare_type(tc: TypeCurve, limit_ms: float | None, *, latency_margin: float = 1.0, batch_cap: int | None = None) -> Prepared:
    """§3 — 쓸 수 있는 배치 = `lat × latency_margin ≤ 한도` 이고 `batch ≤ batch_cap`. 판정은 T 로만 한다 (트랩 D)."""
    pts = [p for p in tc.points if batch_cap is None or p["batch"] <= batch_cap]
    if not pts:
        return Prepared(tc.name, tc.price, False, reason=f"batch_cap({batch_cap}) 안의 측정 배치 없음", borrowed_from=tc.borrowed_from)
    eff = [{"batch": p["batch"], "rps": p["rps"], "lat": p["lat"] * latency_margin} for p in pts]
    pick = sel.pick_best(eff, "rps", "lat", limit_ms)
    if pick["best"] is None:
        return Prepared(
            tc.name, tc.price, False, reason="만족 배치 없음", min_lat_point=pick["smallest_latency_point"], borrowed_from=tc.borrowed_from
        )
    usable = sorted((p for p in eff if limit_ms is None or p["lat"] <= limit_ms), key=lambda p: p["batch"])
    return Prepared(
        tc.name, tc.price, True, usable=usable, cap=float(pick["top"]), cap_batch=int(pick["best"]["batch"]), borrowed_from=tc.borrowed_from
    )


# --------------------------------------------------------------------------
# §4 구성
# --------------------------------------------------------------------------


def config_name(counts: dict[str, int]) -> str:
    """이름순 비교에도 쓰는 표기: `g4dn.xlarge×1 + g5.xlarge×1` (종류 이름순)."""
    return " + ".join(f"{k}×{counts[k]}" for k in sorted(counts))


def operating_point(p: Prepared, u: float) -> dict[str, float]:
    """§4.1 — 운영 배치 = 쓸 수 있는 배치 중 `rps ≥ u × cap` 인 가장 작은 배치."""
    threshold = u * p.cap * (1.0 - _EPS)
    for pt in p.usable:
        if pt["rps"] >= threshold:
            return pt
    return max(p.usable, key=lambda pt: pt["rps"])  # u ≤ 1 이면 닿지 않는다 (cap 의 점이 항상 만족)


def evaluate_config(
    counts: dict[str, int], preps: dict[str, Prepared], demand: float, limit_ms: float | None, *, wait_factor: float = sel.WAIT_FACTOR
) -> dict[str, Any]:
    """구성 하나를 평가한다. 요청은 처리 능력에 비례해 나눈다 (트랩 E), 구성의 T = 종류별 T 의 최댓값 (트랩 F)."""
    capacity = sum(n * preps[k].cap for k, n in counts.items())
    u = demand / capacity
    per_type: dict[str, dict[str, Any]] = {}
    for k in sorted(counts):
        p = preps[k]
        op = operating_point(p, u)
        per_type[k] = {
            "n": counts[k],
            "cap": p.cap,
            "cap_batch": p.cap_batch,
            "per_instance_rps": u * p.cap,
            "op_batch": int(op["batch"]),
            "T": op["lat"],
            "share_pct": 100.0 * counts[k] * p.cap / capacity,
            "borrowed_from": p.borrowed_from,
            "price": p.price,
        }
    t = max(v["T"] for v in per_type.values())
    cost = sum(n * preps[k].price for k, n in counts.items())
    return {
        "counts": dict(counts),
        "name": config_name(counts),
        "n_types": len(counts),
        "cost_hour": cost,
        "capacity": capacity,
        "u": u,
        "per_type": per_type,
        "T": t,
        "wait_T": wait_factor * t,
        "verdict": sel.verdict_label(t, limit_ms, wait_factor),
    }


def _cost(counts: dict[str, int], preps: dict[str, Prepared]) -> float:
    return sum(n * preps[k].price for k, n in counts.items())


def min_configs(
    preps: dict[str, Prepared], demand: float, *, max_types: int = 2, target: float = sel.TARGET_UTILIZATION
) -> list[dict[str, int]]:
    """§4.3 최소 구성. **대수 상한이 없다** — 대수가 몇 대든 성립하는 최소 구성은 전부 후보다 (`--max-instances` 는 예산 활용안 탐색에만).

    대수는 목표 사용률을 반영한 처리량 `c = cap × target` 으로 구한다 (§11 정정). 한 종류: n = ⌈요청량 ÷ c⌉.
    두 종류 (i, j): 필요 대수가 적은 쪽 a 를 1 .. ⌈요청량 ÷ c_a⌉ − 1 로 돌리고 b = ⌈(요청량 − a × c_a) ÷ c_b⌉.
    이것이 (a, b 의 최소) 쌍 전체 = 파레토 경계라서 비용 최소 탐색에 충분하다. 성립 조건 = Σ 대수 × cap × target ≥ 요청량.
    """
    ok = sorted(k for k, p in preps.items() if p.ok)
    eff = {k: preps[k].cap * target for k in ok}
    need = {k: sel.instances_needed(demand, eff[k]) for k in ok}
    out: list[dict[str, int]] = [{k: need[k]} for k in ok]
    if max_types >= 2:
        for i, j in itertools.combinations(ok, 2):
            a, b = (i, j) if need[i] <= need[j] else (j, i)
            for na in range(1, need[a]):
                rest = demand - na * eff[a]
                nb = sel.instances_needed(rest, eff[b]) if rest > 0 else 0
                if nb >= 1:
                    out.append({a: na, b: nb})
    return out


def budget_configs(
    preps: dict[str, Prepared], demand: float, budget_hour: float, *, max_types: int = 2, max_instances: int = 64,
    target: float = sel.TARGET_UTILIZATION,
) -> tuple[list[dict[str, int]], bool]:
    """§4.3 예산 활용안 탐색용 — 예산 안에서 대수를 늘린 구성까지 (트랩 G). 성립하고 예산 안인 것만.

    탐색 폭 때문에 한 종류의 대수를 `max_instances` 까지만 늘린다. (구성 목록, 잘렸는지) — 예산으로는 더 살 수 있는데
    상한에서 멈춘 적이 있으면 True (그 행에 경고를 남긴다)."""
    ok = sorted(k for k, p in preps.items() if p.ok)
    limit = budget_hour * (1.0 + _EPS)
    truncated = False

    def afford(price: float, money: float) -> int:
        nonlocal truncated
        if money <= 0:
            return 0
        n = math.floor(money / price * (1.0 + _EPS))
        if n > max_instances:
            truncated = True
            return max_instances
        return n

    out: list[dict[str, int]] = []
    for k in ok:
        n_min = sel.instances_needed(demand, preps[k].cap * target)
        for n in range(n_min, afford(preps[k].price, limit) + 1):
            out.append({k: n})
    if max_types >= 2:
        for i, j in itertools.combinations(ok, 2):
            pi, pj = preps[i], preps[j]
            for ni in range(1, afford(pi.price, limit) + 1):
                rest = demand - ni * pi.cap * target  # 성립 = Σ 대수 × cap × target ≥ 요청량
                nj_min = max(1, sel.instances_needed(rest, pj.cap * target)) if rest > 0 else 1
                nj_max = afford(pj.price, limit - ni * pi.price)
                for nj in range(nj_min, nj_max + 1):
                    out.append({i: ni, j: nj})
    return out, truncated


def _cheapest_key(e: dict[str, Any]) -> tuple:
    """§4.4 최저 비용안: 시간당 비용 → 종류 수 → T → 이름."""
    return (e["n_types"], e["T"], e["name"])


def _pick_cheapest(
    cands: list[dict[str, int]], preps: dict[str, Prepared], demand: float, limit_ms: float | None, wait_factor: float
) -> dict[str, Any] | None:
    """비용 최소를 찾고, 비용이 같은(상대 1e-9) 것만 평가해서 종류 수 → T → 이름으로 고른다."""
    if not cands:
        return None
    costs = [_cost(c, preps) for c in cands]
    low = min(costs)
    tied = [c for c, x in zip(cands, costs) if x <= low * (1.0 + _EPS)]
    evals = [evaluate_config(c, preps, demand, limit_ms, wait_factor=wait_factor) for c in tied]
    return min(evals, key=_cheapest_key)


def _budget_key(e: dict[str, Any]) -> tuple:
    """§4.4 예산 활용안: T → 사용률 u → 시간당 비용 → 이름."""
    return (round(e["T"], 9), round(e["u"], 12), round(e["cost_hour"], 9), e["name"])


@dataclass
class Options:
    wait_factor: float = sel.WAIT_FACTOR
    similar_pct: float = sel.SIMILAR_PCT
    max_types: int = 2
    max_instances: int = 64  # 예산 활용안 탐색의 한 종류 대수 상한 (최저 비용안·한 종류 최저에는 상한이 없다)
    target_utilization: float = sel.TARGET_UTILIZATION  # 대수 계산에만 cap × target (운영 배치·T·사용률 표시는 실제 cap)
    budget_hour: float | None = None
    latency_margin: float = 1.0
    batch_cap: int | None = None
    max_similar_listed: int = 5


def recommend(preps: dict[str, Prepared], demand: float, limit_ms: float | None, opt: Options) -> dict[str, Any]:
    """조건 하나 × SLO 단계 하나 × 요청량 하나의 추천 (§4.4). 빈칸을 남기지 않는다 — 상태와 사유를 적는다."""
    infeasible = {k: p for k, p in preps.items() if not p.ok}
    out: dict[str, Any] = {
        "status": "ok",
        "infeasible_types": len(infeasible),
        "infeasible": {k: {"reason": p.reason, "min_lat_point": p.min_lat_point} for k, p in infeasible.items()},
        "cheapest": None,
        "cheapest_over_budget": None,
        "single": None,
        "single_over_budget": None,
        "savings_pct": None,
        "budget_plan": None,
        "budget_same": None,
        "similar": [],
        "similar_count": 0,
        "runner_up_gap_pct": None,
        "budget_search_truncated": False,
        "min_latency": None,
    }
    if len(infeasible) == len(preps):
        # 어떤 종류도 SLO 를 못 맞춘다 — 가장 짧은 지연(종류·배치)을 보여 준다
        best = None
        for k, p in sorted(infeasible.items()):
            m = p.min_lat_point
            if m is not None and (best is None or m["lat"] < best[2]):
                best = (k, int(m["batch"]), m["lat"])
        out["status"] = "slo_impossible"
        out["min_latency"] = best
        return out

    cands = min_configs(preps, demand, max_types=opt.max_types, target=opt.target_utilization)
    singles = [c for c in cands if len(c) == 1]

    def in_budget(cs: list[dict[str, int]]) -> list[dict[str, int]]:
        if opt.budget_hour is None:
            return cs
        return [c for c in cs if _cost(c, preps) <= opt.budget_hour * (1.0 + _EPS)]

    pool = in_budget(cands)
    over = not pool and opt.budget_hour is not None
    pool = pool or cands
    cheapest = _pick_cheapest(pool, preps, demand, limit_ms, opt.wait_factor)
    out["cheapest"] = cheapest
    if over:
        out["cheapest_over_budget"] = cheapest["cost_hour"] - opt.budget_hour

    if singles:
        s_pool = in_budget(singles)
        s_over = not s_pool and opt.budget_hour is not None
        single = _pick_cheapest(s_pool or singles, preps, demand, limit_ms, opt.wait_factor)
        out["single"] = single
        if s_over:
            out["single_over_budget"] = single["cost_hour"] - opt.budget_hour
        out["savings_pct"] = 100.0 * (1.0 - cheapest["cost_hour"] / single["cost_hour"])

    # 동급: 시간당 비용이 최저 비용안의 (1 + similar_pct/100) 배 이내 (최저 비용안 자신은 빼고 센다)
    threshold = cheapest["cost_hour"] * (1.0 + opt.similar_pct / 100.0) * (1.0 + _EPS)
    seen = {cheapest["name"]}
    similar = []
    other_costs = []
    for c in pool:
        name = config_name(c)
        if name in seen:
            continue
        seen.add(name)
        cost = _cost(c, preps)
        other_costs.append(cost)
        if cost <= threshold:
            similar.append(evaluate_config(c, preps, demand, limit_ms, wait_factor=opt.wait_factor))
    similar.sort(key=lambda e: (round(e["T"], 9), round(e["cost_hour"], 9), e["name"]))
    out["similar_count"] = len(similar)
    out["similar"] = similar[: opt.max_similar_listed]
    if other_costs:
        out["runner_up_gap_pct"] = 100.0 * (min(other_costs) / cheapest["cost_hour"] - 1.0)

    if opt.budget_hour is not None:
        ext, truncated = budget_configs(
            preps, demand, opt.budget_hour, max_types=opt.max_types, max_instances=opt.max_instances, target=opt.target_utilization
        )
        out["budget_search_truncated"] = truncated
        if ext:
            plan = min((evaluate_config(c, preps, demand, limit_ms, wait_factor=opt.wait_factor) for c in ext), key=_budget_key)
            out["budget_plan"] = plan
            out["budget_same"] = plan["name"] == cheapest["name"]
    return out


def check_family_order(result: dict[str, Any], preps: dict[str, Prepared]) -> list[str]:
    """트랩 J — 크기 파일에서 빌린 큰 크기가 최저 비용안에 들어갔는데 그 perf_base(작은 크기)도 후보였으면 경고.
    성능이 같으니 가격이 같거나 더 싸지 않은 한 일어나면 안 된다 → 가격 파일을 의심한다."""
    warns = []
    best = result.get("cheapest")
    if not best:
        return warns
    for k, v in best["per_type"].items():
        base = v.get("borrowed_from")
        if base and base in preps and preps[base].ok:
            warns.append(
                f"{k} 가 같은 성능의 {base} 를 이겼다 (시간당 {sel.fmt_usd_hour(preps[k].price)} vs {sel.fmt_usd_hour(preps[base].price)}) — 가격 파일을 확인하세요 (트랩 J)"
            )
    return warns


def breakpoints(
    preps: dict[str, Prepared], limit_ms: float | None, grid: list[float], opt: Options
) -> list[dict[str, Any]]:
    """§5-2 — 요청량 눈금마다 최저 비용안의 종류 집합. 집합이 바뀌는 곳에서 구간을 끊는다 (예산은 보지 않는다)."""
    segs: list[dict[str, Any]] = []
    no_budget = Options(**{**opt.__dict__, "budget_hour": None})
    for d in grid:
        r = recommend(preps, d, limit_ms, no_budget)
        if r["status"] == "slo_impossible":
            label = "SLO 불가"
        else:
            label = " + ".join(sorted(r["cheapest"]["counts"]))
        if segs and segs[-1]["types"] == label:
            segs[-1]["to"] = d
        else:
            segs.append({"types": label, "from": d, "to": d})
    return segs


def log_grid(lo: float, hi: float, step: float = 0.01) -> list[float]:
    """lo 부터 (1 + step) 배씩 hi 까지 (트랩 L: 눈금 해상도라 경계는 '약')."""
    out = []
    k = 0
    while True:
        d = lo * (1.0 + step) ** k
        if d > hi * (1.0 + _EPS):
            break
        out.append(d)
        k += 1
    return out


# --------------------------------------------------------------------------
# §2.2 측정 샘플 수 맞추기 + 실측 행 → 곡선
# --------------------------------------------------------------------------


def derive_point(row: dict[str, Any], max_samples: int) -> tuple[float | None, float | None, bool]:
    """(rps, lat, trimmed). max_samples>0 이면 `latency_samples_ms` 의 앞 N개로 중앙값·최댓값을 다시 구한다.
    rps = batch ÷ (중앙값/1000), lat = 최댓값. 샘플이 없거나 N=0 이면 행의 값(`throughput_rps_single`, `latency_max_ms`).
    원본 행은 고치지 않는다."""
    samples = row.get("latency_samples_ms") or []
    batch = row["batch_size"]
    if max_samples <= 0 or not samples:
        rps = row.get("throughput_rps_single")
        lat = row.get("latency_max_ms")
        return (float(rps) if isinstance(rps, (int, float)) else None, float(lat) if isinstance(lat, (int, float)) else None, False)
    s = [float(x) for x in samples[:max_samples]]
    med = statistics.median(s)
    return (batch / (med / 1000.0) if med > 0 else None, max(s), len(samples) > max_samples)


def load_conditions(
    paths: list[Path], *, allow_synthetic: bool, max_samples: int
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """실측 jsonl → 조건(모델 × params) 목록. 조건 = {model, workload_type, params, mode, n_new, label, curves: {인스턴스: points}}.
    16 의 대체 규칙이 들어 있는 `results_io.load_rows` 로 읽는다. 1라운드 행은 건너뛰고 개수를 센다."""
    rows = results_io.load_rows(paths, allow_synthetic=allow_synthetic)
    for r in rows:  # analyze 와 같은 처리 — 메모리 안에서만 (M3)
        if not r.get("target_instance"):
            inferred = (r.get("env") or {}).get("instance_type")
            if inferred:
                r["target_instance"] = inferred
    v7 = [r for r in rows if results_io.is_round2_row(r)]
    info: dict[str, Any] = {"skipped_round1_rows": len(rows) - len(v7), "trimmed": Counter(), "samples_by_instance": defaultdict(Counter)}
    if not v7:
        _fatal("2라운드(schema v7) 행이 없습니다 — 이 명령서는 2라운드 곡선만 다룬다")
    conds: dict[tuple, dict[str, Any]] = {}
    for curve in round2.build_curves(v7):
        pts: list[dict[str, float]] = []
        batches = set()
        for p in curve["points"]:
            row = p["row"]
            if p["batch"] in batches:
                _fatal(
                    f"{curve['instance']} {sel.condition_label(curve['model'], curve['params'])} 배치 {p['batch']} 의 ok 행이 둘 이상입니다 "
                    "(반복 측정) — 추천은 반복 1회 곡선만 다룬다"
                )
            batches.add(p["batch"])
            info["samples_by_instance"][curve["instance"]][len(row.get("latency_samples_ms") or [])] += 1
            rps, lat, trimmed = derive_point(row, max_samples)
            if trimmed:
                info["trimmed"][curve["instance"]] += 1
            if rps is None or lat is None:
                continue
            pts.append({"batch": int(p["batch"]), "rps": rps, "lat": lat})
        key = (curve["model"], curve["workload_type"], curve["params_json"])
        cond = conds.setdefault(
            key,
            {
                "model": curve["model"], "workload_type": curve["workload_type"], "params": curve["params"], "params_json": curve["params_json"],
                "mode": curve["mode"], "n_new": curve["n_new"], "label": sel.condition_label(curve["model"], curve["params"]), "curves": {},
            },
        )
        if pts:
            cond["curves"][curve["instance"]] = sorted(pts, key=lambda x: x["batch"])
    out = sorted(conds.values(), key=lambda c: (c["mode"] != "generate", c["label"]))
    return out, info


# --------------------------------------------------------------------------
# 가격·크기 파일
# --------------------------------------------------------------------------


def _check_positive_prices(raw: dict[str, Any], path: str, key: str = "usd_per_hour") -> None:
    """트랩 B — 0·음수 가격은 실행 거부 (null 은 "가격 없음" 으로 허용)."""
    for name, entry in raw.items():
        if name.startswith("_") or not isinstance(entry, dict):
            continue
        v = entry.get(key)
        if v is None:
            continue
        if isinstance(v, bool) or not isinstance(v, (int, float)) or v <= 0:
            _fatal(f"{path}: {name}.{key} = {v!r} — 가격은 양수 또는 null 이어야 합니다 (0원으로 보지 않는다, 트랩 B)")


def load_prices(path: str) -> dict[str, float | None]:
    with open(path, encoding="utf-8") as f:
        raw = json.load(f)
    _check_positive_prices(raw, path)
    return sel.load_price_file(path)


def load_sizes(path: str | None) -> tuple[dict[str, dict[str, Any]], dict[str, float | None]]:
    """(크기 {이름: {perf_base, vcpu, ram_gb, usd_per_hour}}, 측정 인스턴스 RAM {이름: ram_gb}). 파일이 없으면 둘 다 빈 dict."""
    if not path:
        return {}, {}
    with open(path, encoding="utf-8") as f:
        raw = json.load(f)
    _check_positive_prices(raw, path)
    sizes: dict[str, dict[str, Any]] = {}
    for name, entry in raw.items():
        if name.startswith("_"):
            continue
        if not isinstance(entry, dict) or not entry.get("perf_base"):
            _fatal(f"{path}: {name} 에 perf_base 가 없습니다")
        sizes[name] = entry
    measured_ram = {k: (v or {}).get("ram_gb") for k, v in (raw.get("_measured") or {}).items()}
    return sizes, measured_ram


def build_type_curves(
    cond: dict[str, Any],
    prices: dict[str, float | None],
    sizes: dict[str, dict[str, Any]],
    measured_ram: dict[str, float | None],
    *,
    min_ram_gb: float | None,
    excluded: Counter,
) -> dict[str, TypeCurve]:
    """조건 하나의 후보 종류. 가격 null·perf_base 곡선 없음·RAM 부족은 후보에서 빼고 `excluded` 에 센다."""
    out: dict[str, TypeCurve] = {}

    def ram_ok(ram: float | None) -> bool:
        return min_ram_gb is None or (isinstance(ram, (int, float)) and ram >= min_ram_gb)

    for inst, pts in sorted(cond["curves"].items()):
        price = prices.get(inst)
        if price is None:
            excluded["측정 인스턴스 가격 없음"] += 1
            continue
        ram = measured_ram.get(inst)
        if not ram_ok(ram):
            excluded["RAM 조건 미달·미기재 (측정 인스턴스)"] += 1
            continue
        out[inst] = TypeCurve(inst, price, pts, None, ram)
    for name, entry in sorted(sizes.items()):
        if name in cond["curves"]:
            continue  # 측정한 인스턴스 자신은 크기 파일로 덮지 않는다
        base = entry["perf_base"]
        price = entry.get("usd_per_hour")
        if price is None:
            excluded["크기 가격 없음"] += 1
            continue
        if base not in cond["curves"]:
            excluded["크기 perf_base 곡선 없음"] += 1
            continue
        if not ram_ok(entry.get("ram_gb")):
            excluded["RAM 조건 미달·미기재 (크기)"] += 1
            continue
        out[name] = TypeCurve(name, float(price), cond["curves"][base], base, entry.get("ram_gb"))
    return out


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------


def _parse_float_list(text: str, flag: str) -> list[float]:
    out = []
    for item in text.split(","):
        item = item.strip()
        if not item:
            continue
        try:
            v = float(item)
        except ValueError:
            _fatal(f"{flag}: 숫자가 아닌 값 {item!r}")
        if not v > 0 or not math.isfinite(v):
            _fatal(f"{flag}: 0보다 큰 값만 받는다 (받은 값 {item!r})")
        out.append(v)
    if not out:
        _fatal(f"{flag}: 값이 비어 있습니다")
    return out


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="인스턴스 추천 — 요청량 → 대수·배치·비용 (명령서 17)")
    p.add_argument("--results", required=True, nargs="+", help="2라운드 jsonl 패턴(여러 개). 16 의 대체 규칙이 적용된다")
    p.add_argument("--prices", required=True, help="가격 파일 (results/prices_us-east-1_r2.json)")
    p.add_argument("--sizes", default=None, help="크기 파일 (results/instance_sizes_us-east-1.json). 없으면 측정한 인스턴스만")
    p.add_argument("--min-ram-gb", type=float, default=None, help="RAM 이 이 값 미만이거나 기재되지 않은 후보를 뺀다")
    demand = p.add_mutually_exclusive_group(required=True)
    demand.add_argument("--demand-rps", default=None, help="요청량(요청/초) 목록, 예 0.1,1,10,100")
    demand.add_argument("--demand-monthly", default=None, help="월 요청 수 목록. ÷ (hours × 3600) 으로 요청/초로 바꾼다")
    p.add_argument(
        "--image-demand-rps", default=None,
        help="이미지 조건의 요청량(장/초) 목록. 없으면 --demand-rps(또는 --demand-monthly 환산값)를 그대로 쓴다",
    )
    p.add_argument("--peak-factor", type=float, default=1.0, help="피크 배수. 요청량에 곱한다")
    p.add_argument("--slo-per-token-ms", default=None, help="generate 출력 토큰당 한도 (× max_new_tokens = 요청 한도). 기본 25,50,100")
    p.add_argument("--slo-ms", default=None, help="이미지 요청 한도 ms. 기본 50,100")
    budget = p.add_mutually_exclusive_group()
    budget.add_argument("--budget-usd-hour", type=float, default=None, help="시간당 예산 상한")
    budget.add_argument("--budget-usd-month", type=float, default=None, help="월 예산 상한 (÷ hours_per_month 로 시간당으로 바꿔 비교)")
    p.add_argument("--hours-per-month", type=float, default=sel.HOURS_PER_MONTH, help=f"월 환산 시간 수 (표시·월 입력 변환에만). 기본 {sel.HOURS_PER_MONTH:g} (24 × 30, 제품과 같음)")
    p.add_argument("--batch-cap", type=int, default=None, help="운영 가능한 최대 배치")
    p.add_argument(
        "--target-utilization", type=float, default=sel.TARGET_UTILIZATION,
        help="목표 사용률 (0 초과 1 이하, 기본 0.8 — 임의값). 대수 = ⌈요청량 ÷ (cap × target)⌉. 운영 배치·T·표시 사용률은 실제 cap 기준",
    )
    p.add_argument("--max-types", type=int, default=2, help="한 구성에 섞는 종류 수 (1 또는 2)")
    p.add_argument("--wait-factor", type=float, default=sel.WAIT_FACTOR, help="대기 포함 최악 = 이 값 × T (임의값)")
    p.add_argument("--similar-pct", type=float, default=sel.SIMILAR_PCT, help="비용이 1위의 이 %% 이내면 동급 (임의값)")
    p.add_argument("--latency-margin", type=float, default=1.0, help="판정 전 지연에 곱하는 여유 배수. 실측 곡선에는 1.0 만 허용 (M3)")
    p.add_argument(
        "--max-instances", type=int, default=64,
        help="예산 활용안 탐색의 대수 상한(한 종류, 탐색 폭 제한). 최저 비용안·한 종류 최저에는 상한이 없다. 상한에서 탐색이 잘린 행은 경고",
    )
    p.add_argument("--max-samples", type=int, default=3, help="latency_samples_ms 의 앞 N개만 쓴다 (0 = 행의 값 그대로)")
    p.add_argument("--breakpoint-range", default="0.05,300", help="구간표의 요청량 범위 lo,hi (1%% 로그 눈금)")
    p.add_argument("--image-breakpoint-range", default=None, help="이미지 조건의 구간표 범위. 없으면 --breakpoint-range")
    p.add_argument("--no-breakpoints", action="store_true", help="구간표를 만들지 않는다")
    p.add_argument("--only", default=None, help="이 모델 id 만")
    p.add_argument("--only-params", default=None, help="16 의 형식: max_new_tokens=128,seq_len=256")
    p.add_argument("--detail", action="store_true", help="조건마다 recommend_<model>_<params>.md (전체 후보 표)")
    p.add_argument("--out-dir", default=None)
    p.add_argument("--allow-synthetic", action="store_true")
    return p.parse_args(argv)


def _validate(args: argparse.Namespace) -> None:
    """§2.3 — 잘못된 값은 조용히 버리지 않고 실행 거부."""
    if not (0.0 < args.target_utilization <= 1.0) or not math.isfinite(args.target_utilization):
        _fatal(f"--target-utilization 은 0 초과 1 이하 (받은 값 {args.target_utilization})")
    if args.max_types not in (1, 2):
        _fatal(f"--max-types 는 1 또는 2 (받은 값 {args.max_types})")
    if args.latency_margin != 1.0:
        _fatal(f"--latency-margin={args.latency_margin} — 실측 곡선에는 1.0 만 허용한다 (M3, 트랩 K). 예측 곡선용 자리다 (명령서 18)")
    for flag, v in (("--budget-usd-hour", args.budget_usd_hour), ("--budget-usd-month", args.budget_usd_month)):
        if v is not None and not v > 0:
            _fatal(f"{flag} 는 0보다 커야 합니다 (받은 값 {v})")
    for flag, v in (("--peak-factor", args.peak_factor), ("--hours-per-month", args.hours_per_month), ("--wait-factor", args.wait_factor)):
        if not v > 0:
            _fatal(f"{flag} 는 0보다 커야 합니다 (받은 값 {v})")
    if args.similar_pct < 0:
        _fatal(f"--similar-pct 는 0 이상 (받은 값 {args.similar_pct})")
    if args.max_instances < 1:
        _fatal(f"--max-instances 는 1 이상 (받은 값 {args.max_instances})")
    if args.batch_cap is not None and args.batch_cap < 1:
        _fatal(f"--batch-cap 는 1 이상 (받은 값 {args.batch_cap})")
    if args.max_samples < 0:
        _fatal(f"--max-samples 는 0 이상 (받은 값 {args.max_samples})")
    if args.min_ram_gb is not None and not args.min_ram_gb > 0:
        _fatal(f"--min-ram-gb 는 0보다 커야 합니다 (받은 값 {args.min_ram_gb})")


def _range(text: str, flag: str) -> tuple[float, float]:
    vals = _parse_float_list(text, flag)
    if len(vals) != 2 or vals[0] >= vals[1]:
        _fatal(f"{flag}: lo,hi (lo < hi) 형식이어야 합니다 (받은 값 {text!r})")
    return vals[0], vals[1]


def _coerce_like(text: str, sample: Any) -> Any:
    if isinstance(sample, bool):
        if text.lower() in ("true", "1"):
            return True
        if text.lower() in ("false", "0"):
            return False
        raise ValueError(text)
    if isinstance(sample, int):
        return int(text)
    if isinstance(sample, float):
        return float(text)
    return text


def filter_conditions(conds: list[dict[str, Any]], only: str | None, only_params: str | None) -> list[dict[str, Any]]:
    """`--only`·`--only-params` (16 과 같은 형식·같은 규칙: 값은 데이터의 타입으로 비교, 0개면 에러)."""
    out = conds
    if only:
        out = [c for c in out if c["model"] == only]
        if not out:
            _fatal(f"--only={only!r} 에 맞는 조건이 없습니다")
    if only_params:
        wanted = []
        for item in only_params.split(","):
            item = item.strip()
            if not item:
                continue
            key, sep, text = item.partition("=")
            if not sep or not key.strip() or not text.strip():
                _fatal(f"--only-params 항목 {item!r} 의 형식이 '키=값' 이 아닙니다")
            key, text = key.strip(), text.strip()
            samples = [c["params"][key] for c in out if key in c["params"]]
            if not samples:
                _fatal(f"--only-params 의 키 {key!r} 를 가진 조건이 없습니다")
            try:
                wanted.append((key, _coerce_like(text, samples[0])))
            except ValueError:
                _fatal(f"--only-params {key}={text!r} 를 데이터 값 타입({type(samples[0]).__name__})으로 읽지 못했습니다")
        out = [c for c in out if all(k in c["params"] and c["params"][k] == v for k, v in wanted)]
        if not out:
            _fatal(f"--only-params {only_params} 에 맞는 조건이 0개입니다")
    return out


# --------------------------------------------------------------------------
# 출력
# --------------------------------------------------------------------------


def _short(name: str) -> str:
    """md 표시용 짧은 이름: g4dn.xlarge → g4dn, 측정 인스턴스가 아닌 크기는 그대로."""
    return name.split(".")[0] if name.endswith(".xlarge") or name == "g7.2xlarge" else name


def _cfg_text(e: dict[str, Any] | None, *, with_batch: bool = False) -> str:
    if e is None:
        return "—"
    parts = []
    for k, v in e["per_type"].items():
        mark = "†" if v.get("borrowed_from") else ""
        parts.append(f"{_short(k)}{mark} {v['n']}" + (f" · b{v['op_batch']}" if with_batch else ""))
    return " + ".join(parts)


def _batches_text(e: dict[str, Any] | None) -> str:
    if e is None:
        return "—"
    return " / ".join(f"b{v['op_batch']}" for v in e["per_type"].values())


def _share_text(e: dict[str, Any] | None) -> str:
    if e is None or e["n_types"] < 2:
        return "—"
    return " / ".join(f"{v['share_pct']:.0f}%" for v in e["per_type"].values())


def _ms(x: float | None) -> str:
    return "—" if x is None else f"{x:,.0f}"


def _rate_unit(mode: str) -> str:
    return "요청/초" if mode == "generate" else "장/초"


def header_lines(info: dict[str, Any], args: argparse.Namespace, excluded: Counter) -> list[str]:
    """모든 md 머리말 (§5)."""
    trimmed = ", ".join(
        f"{inst} 은 측정 {max(info['samples_by_instance'][inst])}회 중 앞 {args.max_samples}회" for inst in sorted(info["trimmed"])
    )
    lines = [
        f"- {sel.LATENCY_NOTE}",
        f"- {sel.VCPU_NOTE}",
        f"- 비용의 기준은 온디맨드 시간당 가격이다. 월 환산은 시간당 × {args.hours_per_month:g}시간(24시간 상시 가동 가정)이다. 요청이 고르게 들어온다고 가정한다. "
        "금액 셀은 `시간당 (월 환산)` 이다. 순위·예산 비교·절감률은 시간당 값으로 한다",
        f"- 대기 포함 최악(`wait×T`, wait = {args.wait_factor:g})은 앞 배치를 기다리는 최악의 경우를 가정한 값이고 실측으로 검증하지 않았다. 판정은 처리 시간 T 로 한다",
        "- g7 은 torch 2.7.1·8 vCPU 라 다른 인스턴스와 측정 조건이 다르다",
        f"- **임의값**: SLO 단계(출력 토큰당 {args.slo_per_token_ms_list}ms, 이미지 {args.slo_ms_list}ms), 2% 동률(용량 배치 표시), "
        f"동급 = 1위의 {args.similar_pct:g}% 이내, wait_factor = {args.wait_factor:g}, 목표 사용률 = {args.target_utilization:g} (J5)",
        f"- 목표 사용률 {args.target_utilization:g}: 한 대의 한계 처리량(cap)을 이 비율까지만 쓴다 — 대수 = ⌈요청량 ÷ (cap × {args.target_utilization:g})⌉, "
        "성립 = Σ 대수 × cap × target ≥ 요청량. 근거는 예측기 오차(실측 대조에서 g6e·g7 을 10~17% 빠르게 봄)와 불규칙 도착 시 대기 증가에서 어림한 값이다. "
        "권장 배치·T·분배 비율·사용률 열은 실제 cap 기준이다 (사용률 ≤ 목표 사용률)",
        "- 곡선은 단일 요청 측정(A)이다. "
        + (f"처리량 = 배치 ÷ (앞 {args.max_samples}개 샘플 중앙값), SLO 판정 지연 = 앞 {args.max_samples}개 최댓값 (파생 값 — 원본 행은 그대로). " if args.max_samples else "처리량·지연은 행의 값 그대로. ")
        + (f"{trimmed}." if trimmed else ""),
        "- 판정: 통과 = T ≤ 한도 이고 wait×T ≤ 한도, 경계 = T ≤ 한도 < wait×T. 요청은 처리 능력에 비례해 나눈다. 섞는 구성의 T 는 종류별 T 의 최댓값",
        "- 실측 곡선에는 여유 배수를 곱하지 않았다 (`--latency-margin` = 1.0, M3). OOM·건너뜀 배치는 점이 아니다 — VRAM 조건은 이것으로 반영된다",
    ]
    if args.sizes:
        lines.append(
            "- † = 크기 파일의 `perf_base` 곡선을 빌린 크기(같은 GPU·vCPU·RAM 만 다름). 크기 실험은 T4 한 패밀리·8xlarge 까지다 — 다른 패밀리는 '같다고 가정' 이다"
        )
    if excluded:
        lines.append("- 후보에서 뺀 종류(조건 × 종류 기준 개수): " + ", ".join(f"{k} {v}" for k, v in sorted(excluded.items())))
    if args.budget_hour is not None:
        lines.append(
            f"- 예산: 시간당 {sel.fmt_cost_pair(args.budget_hour, args.hours_per_month)}. 예산 활용안 탐색의 대수 상한: 한 종류 {args.max_instances}대 "
            "(탐색 폭 제한 — 예산으로 더 살 수 있는데 상한에서 멈춘 행은 ⚠ 표시). 최저 비용안·한 종류 최저에는 대수 상한이 없다"
        )
    if info["skipped_round1_rows"]:
        lines.append(f"- 1라운드 행 {info['skipped_round1_rows']}개는 대상이 아니라 건너뛰었다")
    lines.append("- 배치를 키웠는데 처리량이 줄어든 곡선이 있어도 원인을 단정하지 않는다 (13 §3)")
    return lines


def _status_text(r: dict[str, Any], args: argparse.Namespace) -> str:
    if r["status"] == "slo_impossible":
        m = r["min_latency"]
        return "SLO 불가" + (f" (최소 지연 {_ms(m[2])}ms @ {_short(m[0])} b{m[1]})" if m else "")
    return ""


def summary_rows(results: list[dict[str, Any]], hours: float) -> list[dict[str, Any]]:
    out = []
    for x in results:
        r = x["result"]
        c, s, b = r["cheapest"], r["single"], r["budget_plan"]

        def cost(e):
            return (round(e["cost_hour"], 6), round(e["cost_hour"] * hours, 2)) if e else (None, None)

        ch, cm = cost(c)
        sh, sm = cost(s)
        bh, bm = cost(b)
        out.append(
            {
                "model": x["cond"]["model"], "params": x["cond"]["params_json"], "mode": x["cond"]["mode"], "slo_tier": x["tier"],
                "limit_ms": x["limit"], "demand_rps": x["demand"],
                "demand_tok_s": x["demand"] * x["cond"]["n_new"] if x["cond"]["mode"] == "generate" and x["cond"]["n_new"] else None,
                "status": r["status"], "status_note": x["note"], "hours_per_month": hours, "target_utilization": x["target"],
                "config": c["name"] if c else None, "op_batches": _batches_text(c) if c else None, "T_ms": c["T"] if c else None,
                "wait_T_ms": c["wait_T"] if c else None, "verdict": c["verdict"] if c else None,
                "cost_usd_hour": ch, "cost_usd_month": cm, "utilization": c["u"] if c else None, "share": _share_text(c) if c else None,
                "over_budget_usd_hour": r["cheapest_over_budget"],
                "single_config": s["name"] if s else None, "single_cost_usd_hour": sh, "single_cost_usd_month": sm,
                "single_over_budget_usd_hour": r["single_over_budget"], "savings_pct": r["savings_pct"],
                "budget_config": b["name"] if b else None, "budget_op_batches": _batches_text(b) if b else None,
                "budget_T_ms": b["T"] if b else None, "budget_wait_T_ms": b["wait_T"] if b else None, "budget_verdict": b["verdict"] if b else None,
                "budget_cost_usd_hour": bh, "budget_cost_usd_month": bm, "budget_utilization": b["u"] if b else None,
                "budget_same_as_cheapest": r["budget_same"],
                "budget_search_truncated": r["budget_search_truncated"] if x.get("budget") else None,
                "similar_count": r["similar_count"], "similar_configs": "; ".join(e["name"] for e in r["similar"]) or None,
                "runner_up_gap_pct": r["runner_up_gap_pct"], "infeasible_types": r["infeasible_types"],
                "borrowed_sizes": "; ".join(f"{k}<-{v['borrowed_from']}" for k, v in (c or {}).get("per_type", {}).items() if v.get("borrowed_from")) or None,
            }
        )
    return out


def write_summary(out_dir: Path, results: list[dict[str, Any]], head: list[str], args: argparse.Namespace) -> tuple[Path, Path]:
    hours = args.hours_per_month
    csv_path = out_dir / "recommend_summary.csv"
    sel.write_csv(csv_path, summary_rows(results, hours))
    md = ["# 인스턴스 추천 — 요청량별 최저 비용안·예산 활용안 (명령서 17)", "", *head, ""]
    by_cond: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for x in results:
        by_cond[x["cond"]["label"]].append(x)
    budget = args.budget_hour is not None
    for label, xs in by_cond.items():
        cond = xs[0]["cond"]
        unit = _rate_unit(cond["mode"])
        md += [f"## {label}", ""]
        cols = [f"SLO", unit, "최저 비용안", "권장 배치", "T ms", "wait×T ms", "판정", "시간당 (월 환산)", "사용률", "분배", "한 종류 최저", "한 종류 비용", "절감률", "동급", "불가 종류"]
        if budget:
            cols += ["예산 활용안", "배치", "T ms", "판정", "비용"]
        md += ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
        for x in xs:
            r = x["result"]
            c, s, b = r["cheapest"], r["single"], r["budget_plan"]
            demand = f"{x['demand']:g}" + (f" ({x['demand'] * cond['n_new']:,.0f} 토큰/초)" if cond["mode"] == "generate" and cond["n_new"] else "")
            if c is None:
                cells = [x["tier"], demand, _status_text(r, args)] + ["—"] * (len(cols) - 3)
                md.append("| " + " | ".join(cells) + " |")
                continue
            cost = sel.fmt_cost_pair(c["cost_hour"], hours)
            if r["cheapest_over_budget"] is not None:
                cost += f" 예산 초과(+{sel.fmt_usd_hour(r['cheapest_over_budget'])}/h)"
            cells = [
                x["tier"], demand, _cfg_text(c), _batches_text(c), _ms(c["T"]), _ms(c["wait_T"]), c["verdict"] or "—", cost,
                f"{c['u'] * 100:.0f}%", _share_text(c),
                _cfg_text(s) if s else "—",
                (sel.fmt_cost_pair(s["cost_hour"], hours) + (" 예산 초과" if r["single_over_budget"] is not None else "")) if s else "—",
                f"{r['savings_pct']:.1f}%" if r["savings_pct"] is not None else "—",
                str(r["similar_count"]), str(r["infeasible_types"]),
            ]
            if budget:
                cut = f" ⚠ 탐색 상한 {args.max_instances}대에서 잘림" if r["budget_search_truncated"] else ""
                if b is None:
                    cells += ["예산 안 구성 없음" + cut, "—", "—", "—", "—"]
                elif r["budget_same"]:
                    cells += ["같음" + cut, "—", "—", "—", "—"]
                else:
                    cells += [_cfg_text(b) + cut, _batches_text(b), _ms(b["T"]), b["verdict"] or "—", sel.fmt_cost_pair(b["cost_hour"], hours)]
            md.append("| " + " | ".join(cells) + " |")
        md.append("")
    md_path = out_dir / "recommend_summary.md"
    md_path.write_text("\n".join(md) + "\n", encoding="utf-8")
    return md_path, csv_path


def write_breakpoints(out_dir: Path, bps: list[dict[str, Any]], head: list[str]) -> tuple[Path, Path]:
    rows = []
    for x in bps:
        for mode_label, segs in (("한 종류", x["single"]), ("섞기 허용", x["mixed"])):
            for s in segs:
                rows.append({"model": x["cond"]["model"], "params": x["cond"]["params_json"], "slo_tier": x["tier"], "configs": mode_label,
                             "from_rps_approx": round(s["from"], 6), "to_rps_approx": round(s["to"], 6), "types": s["types"]})
    csv_path = out_dir / "recommend_breakpoints.csv"
    sel.write_csv(csv_path, rows)

    def chain(segs: list[dict[str, Any]], unit: str) -> str:
        parts = []
        for i, s in enumerate(segs):
            types = " + ".join(_short(t) for t in s["types"].split(" + ")) if "+" in s["types"] or "." in s["types"] else s["types"]
            if i < len(segs) - 1:
                parts.append(f"{types} (~약 {s['to']:.3g})")
            else:
                parts.append(types)
        return " → ".join(parts)

    md = [
        "# 요청량 구간별 최저 비용안의 종류 (명령서 17 §5-2)", "", *head,
        "- 요청량을 로그 눈금(1% 간격)으로 훑어 최저 비용안의 **종류 집합**이 바뀌는 지점을 적었다. 눈금 해상도라 경계는 **약** 이다 — "
        "눈금 사이의 짧은 구간은 빠질 수 있다 (트랩 L). `(~약 X)` = 그 종류가 최저인 마지막 눈금. 예산은 보지 않는다", "",
    ]
    by_cond: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for x in bps:
        by_cond[x["cond"]["label"]].append(x)
    for label, xs in by_cond.items():
        unit = _rate_unit(xs[0]["cond"]["mode"])
        md += [f"## {label}", "", f"| SLO | 범위 ({unit}) | 한 종류만 | 섞기 허용 |", "|---|---|---|---|"]
        for x in xs:
            md.append(f"| {x['tier']} | {x['range'][0]:g} ~ {x['range'][1]:g} | {chain(x['single'], unit)} | {chain(x['mixed'], unit)} |")
        md.append("")
    md_path = out_dir / "recommend_breakpoints.md"
    md_path.write_text("\n".join(md) + "\n", encoding="utf-8")
    return md_path, csv_path


def _counter_text(c: Counter) -> str:
    return ", ".join(f"{_short(k)} {v}" for k, v in sorted(c.items(), key=lambda kv: (-kv[1], kv[0]))) or "—"


def write_winners(out_dir: Path, results: list[dict[str, Any]], head: list[str], tier_order: list[str]) -> Path:
    md = ["# 최저 비용안에 들어간 종류 횟수 (명령서 17 §5-3)", "", *head,
          "- 셀 = 최저 비용안에 그 종류가 들어간 조건 수. 섞는 구성은 들어간 종류마다 한 번씩 센다. 불가 = SLO 불가", ""]
    for mode, title in (("generate", "generate"), ("forward", "이미지")):
        xs = [x for x in results if x["cond"]["mode"] == mode]
        if not xs:
            continue
        n_cond = len({x["cond"]["label"] for x in xs})
        unit = _rate_unit(mode)
        md += [f"## {title} ({n_cond}조건)", ""]
        for tier in [t for t in tier_order if any(x["tier"] == t for x in xs)]:
            md += [f"### SLO {tier}", "", f"| {unit} | 한 종류 기준 | 섞기 허용 기준 | 불가 | 판정 통과 / 경계 (섞기 허용) |", "|---|---|---|---|---|"]
            for demand in sorted({x["demand"] for x in xs if x["tier"] == tier}):
                single, mixed, verdicts = Counter(), Counter(), Counter()
                bad = 0
                for x in xs:
                    if x["tier"] != tier or x["demand"] != demand:
                        continue
                    r = x["result"]
                    if r["cheapest"] is None:
                        bad += 1
                        continue
                    if r["single"]:
                        for k in r["single"]["counts"]:
                            single[k] += 1
                    for k in r["cheapest"]["counts"]:
                        mixed[k] += 1
                    verdicts[r["cheapest"]["verdict"] or "—"] += 1
                vtext = f"{verdicts.get(sel.VERDICT_PASS, 0)} / {verdicts.get(sel.VERDICT_EDGE, 0)}" if tier != sel.NO_SLO else "—"
                md.append(f"| {demand:g} | {_counter_text(single)} | {_counter_text(mixed)} | {bad} | {vtext} |")
            md.append("")
    path = out_dir / "recommend_winners.md"
    path.write_text("\n".join(md) + "\n", encoding="utf-8")
    return path


def mix_stats(xs: list[dict[str, Any]]) -> dict[str, Any]:
    """섞는 쪽이 더 싼 건수·절감률 중앙값·10% 초과·최대·자주 나오는 조합. 1위-2위 비용 차이 분포(18 의 동급 기준 근거)도."""
    n = 0
    savings = []
    combos: Counter = Counter()
    gaps = []
    for x in xs:
        r = x["result"]
        if r["cheapest"] is None or r["single"] is None:
            continue
        n += 1
        if r["runner_up_gap_pct"] is not None:
            gaps.append(r["runner_up_gap_pct"])
        if r["cheapest"]["n_types"] == 2 and r["savings_pct"] is not None and r["savings_pct"] > 1e-6:
            savings.append(r["savings_pct"])
            combos[" + ".join(_short(k) for k in sorted(r["cheapest"]["counts"]))] += 1
    savings.sort()
    gaps.sort()

    def pct(vals: list[float], q: float) -> float | None:
        if not vals:
            return None
        return vals[min(len(vals) - 1, int(q * (len(vals) - 1) + 0.5))]

    return {
        "n": n, "cheaper": len(savings), "median": sel.median(savings), "over10": sum(1 for s in savings if s > 10.0),
        "max": savings[-1] if savings else None, "combos": combos.most_common(10),
        "gap": {"n": len(gaps), "p10": pct(gaps, 0.1), "p25": pct(gaps, 0.25), "p50": pct(gaps, 0.5), "p75": pct(gaps, 0.75), "p90": pct(gaps, 0.9),
                "within5": sum(1 for g in gaps if g <= 5.0), "within10": sum(1 for g in gaps if g <= 10.0)},
    }


def write_mix(out_dir: Path, results: list[dict[str, Any]], head: list[str], tier_order: list[str]) -> Path:
    md = ["# 섞는 구성 요약 (명령서 17 §5-4)", "", *head,
          "- 절감률 = 1 − (섞기 허용 최저 비용 ÷ 한 종류 최저 비용), 시간당 기준. '건수' = 조건 × 요청량", ""]
    for mode, title in (("generate", "generate"), ("forward", "이미지")):
        xs_mode = [x for x in results if x["cond"]["mode"] == mode]
        if not xs_mode:
            continue
        md += [f"## {title}", "", "| SLO | 건수 | 섞는 쪽이 더 싼 건수 | 절감률 중앙값 | 10% 초과 | 최대 |", "|---|---|---|---|---|---|"]
        stats = {}
        for tier in [t for t in tier_order if any(x["tier"] == t for x in xs_mode)]:
            s = mix_stats([x for x in xs_mode if x["tier"] == tier])
            stats[tier] = s
            md.append(f"| {tier} | {s['n']} | {s['cheaper']} | {sel.fmt(s['median'], 1)}% | {s['over10']} | {sel.fmt(s['max'], 1)}% |")
        md.append("")
        for tier, s in stats.items():
            if s["combos"]:
                md += [f"### {title} · SLO {tier} — 자주 나오는 조합 (상위 10)", "", "| 조합 | 건수 |", "|---|---|"]
                md += [f"| {k} | {v} |" for k, v in s["combos"]]
                md.append("")
        md += [f"### {title} — 1위와 2위(다른 구성)의 시간당 비용 차이 % (명령서 18 의 동급 기준 근거)", "",
               "| SLO | 건수 | p10 | p25 | 중앙값 | p75 | p90 | 5% 이내 | 10% 이내 |", "|---|---|---|---|---|---|---|---|---|"]
        for tier, s in stats.items():
            g = s["gap"]
            md.append(f"| {tier} | {g['n']} | {sel.fmt(g['p10'], 1)} | {sel.fmt(g['p25'], 1)} | {sel.fmt(g['p50'], 1)} | {sel.fmt(g['p75'], 1)} | "
                      f"{sel.fmt(g['p90'], 1)} | {g['within5']} | {g['within10']} |")
        md.append("")
    path = out_dir / "recommend_mix.md"
    path.write_text("\n".join(md) + "\n", encoding="utf-8")
    return path


def _slug(cond: dict[str, Any]) -> str:
    s = str(cond["model"]).replace("/", "-")
    for k in sorted(cond["params"]):
        s += f"_{k}-{cond['params'][k]}"
    return s


def write_detail(out_dir: Path, cond: dict[str, Any], items: list[dict[str, Any]], head: list[str], args: argparse.Namespace) -> Path:
    """§5-5 — 조건 하나의 요청량별 전체 후보 표: 종류별 한 종류 구성 + 종류 쌍마다 가장 싼 섞는 구성."""
    hours = args.hours_per_month
    unit = _rate_unit(cond["mode"])
    md = [f"# {cond['label']} — 요청량별 전체 후보 (명령서 17 §5-5)", "", *head,
          "- 셀 = 대수 · 운영 배치 · T ms · 시간당 (월 환산). 섞는 구성은 종류 쌍마다 가장 싼 것 하나", ""]
    for it in items:
        preps, tier, limit = it["preps"], it["tier"], it["limit"]
        names = sorted(preps)
        md += [f"## SLO {tier}" + (f" (한도 {limit:,.0f}ms)" if limit is not None else ""), ""]
        for k in names:
            p = preps[k]
            md.append(
                f"- {_short(k)}{'†' if p.borrowed_from else ''}: "
                + (f"한계 처리량 {p.cap:.3g} {unit} (용량 배치 b{p.cap_batch}) · 대수 계산용 {p.cap * args.target_utilization:.3g} "
                   f"(× 목표 사용률 {args.target_utilization:g}), 단가 {sel.fmt_usd_hour(p.price)}/h" if p.ok
                   else f"불가 — {p.reason}" + (f" (최소 지연 {_ms(p.min_lat_point['lat'])}ms @b{int(p.min_lat_point['batch'])})" if p.min_lat_point else ""))
            )
        md.append("")
        ok = [k for k in names if preps[k].ok]
        md += ["| " + unit + " | " + " | ".join(_short(k) for k in ok) + " | 섞는 구성 (쌍별 최저, 싼 순 상위 5) | 최저 비용안 |",
               "|" + "---|" * (len(ok) + 3)]
        for demand in it["demands"]:
            cells = [f"{demand:g}"]
            for k in ok:
                n = sel.instances_needed(demand, preps[k].cap * args.target_utilization)
                e = evaluate_config({k: n}, preps, demand, limit, wait_factor=args.wait_factor)
                cells.append(f"{n} · b{e['per_type'][k]['op_batch']} · {_ms(e['T'])} · {sel.fmt_cost_pair(e['cost_hour'], hours)}")
            cands = min_configs(preps, demand, max_types=2, target=args.target_utilization)
            best_pair: dict[tuple, dict[str, int]] = {}
            for c in cands:
                if len(c) != 2:
                    continue
                key = tuple(sorted(c))
                if key not in best_pair or _cost(c, preps) < _cost(best_pair[key], preps) - _EPS:
                    best_pair[key] = c
            pairs = sorted(best_pair.values(), key=lambda c: (_cost(c, preps), config_name(c)))[:5]
            cells.append("<br>".join(
                f"{_cfg_text(e := evaluate_config(c, preps, demand, limit, wait_factor=args.wait_factor), with_batch=True)} · {_ms(e['T'])} · "
                f"{sel.fmt_cost_pair(e['cost_hour'], hours)}" for c in pairs) or "—")
            r = it["by_demand"][demand]
            cells.append(_cfg_text(r["cheapest"]) if r["cheapest"] else _status_text(r, args))
            md.append("| " + " | ".join(cells) + " |")
        md.append("")
    path = out_dir / f"recommend_{_slug(cond)}.md"
    path.write_text("\n".join(md) + "\n", encoding="utf-8")
    return path


# --------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------


def run(args: argparse.Namespace) -> dict[str, Any]:
    started = time.perf_counter()
    _validate(args)
    hours = args.hours_per_month
    if args.demand_rps is not None:
        demands = _parse_float_list(args.demand_rps, "--demand-rps")
    else:
        demands = [m / (hours * 3600.0) for m in _parse_float_list(args.demand_monthly, "--demand-monthly")]
    image_demands = _parse_float_list(args.image_demand_rps, "--image-demand-rps") if args.image_demand_rps else list(demands)
    demands = [d * args.peak_factor for d in demands]
    image_demands = [d * args.peak_factor for d in image_demands]
    args.budget_hour = args.budget_usd_hour if args.budget_usd_hour is not None else (
        args.budget_usd_month / hours if args.budget_usd_month is not None else None)
    per_token = selection_list(args.slo_per_token_ms, "--slo-per-token-ms", sel.DEFAULT_SLO_PER_TOKEN_MS)
    ms = selection_list(args.slo_ms, "--slo-ms", sel.DEFAULT_SLO_MS)
    args.slo_per_token_ms_list = "·".join(f"{v:g}" for v in per_token)
    args.slo_ms_list = "·".join(f"{v:g}" for v in ms)
    bp_range = _range(args.breakpoint_range, "--breakpoint-range")
    img_bp_range = _range(args.image_breakpoint_range, "--image-breakpoint-range") if args.image_breakpoint_range else bp_range

    prices = load_prices(args.prices)
    sizes, measured_ram = load_sizes(args.sizes)
    paths = results_io.expand_patterns(args.results)
    synthetic = results_io.check_synthetic_guard(paths, args.allow_synthetic)
    out_dir = Path(args.out_dir) if args.out_dir else results_io.default_out_dir(synthetic) / "recommend"
    out_dir.mkdir(parents=True, exist_ok=True)

    conds, info = load_conditions(paths, allow_synthetic=args.allow_synthetic, max_samples=args.max_samples)
    if info["skipped_round1_rows"]:
        print(f"1라운드 행 {info['skipped_round1_rows']}개는 대상이 아니라 건너뛰었습니다")
    conds = filter_conditions(conds, args.only, args.only_params)

    opt = Options(
        wait_factor=args.wait_factor, similar_pct=args.similar_pct, max_types=args.max_types, max_instances=args.max_instances,
        budget_hour=args.budget_hour, latency_margin=args.latency_margin, batch_cap=args.batch_cap,
        target_utilization=args.target_utilization,
    )
    excluded: Counter = Counter()
    results: list[dict[str, Any]] = []
    bps: list[dict[str, Any]] = []
    warnings_out: list[str] = []
    detail_items: dict[str, list[dict[str, Any]]] = defaultdict(list)
    n_size_candidates = 0
    tier_order: list[str] = []
    for cond in conds:
        types = build_type_curves(cond, prices, sizes, measured_ram, min_ram_gb=args.min_ram_gb, excluded=excluded)
        n_size_candidates += sum(1 for t in types.values() if t.borrowed_from)
        if not types:
            warnings_out.append(f"{cond['label']}: 후보 종류가 없습니다 (가격·RAM·perf_base 조건)")
            continue
        image = cond["mode"] != "generate"
        cond_demands = image_demands if image else demands
        for tier, limit in round2.tiers_for(cond, per_token, ms):
            if tier not in tier_order:
                tier_order.append(tier)
            preps = {k: prepare_type(t, limit, latency_margin=opt.latency_margin, batch_cap=opt.batch_cap) for k, t in types.items()}
            by_demand = {}
            for d in cond_demands:
                r = recommend(preps, d, limit, opt)
                warnings_out += [f"{cond['label']} {tier} {d:g}: {w}" for w in check_family_order(r, preps)]
                if r["budget_search_truncated"]:
                    warnings_out.append(
                        f"{cond['label']} {tier} {d:g}{_rate_unit(cond['mode'])}: 예산 활용안 탐색이 대수 상한({opt.max_instances})에서 잘렸다 "
                        "— 예산으로는 더 늘릴 수 있다 (--max-instances 를 키우면 다시 본다)"
                    )
                results.append({"cond": cond, "tier": tier, "limit": limit, "demand": d, "result": r, "note": _status_text(r, args),
                                "budget": opt.budget_hour is not None, "target": opt.target_utilization})
                by_demand[d] = r
            if args.detail:
                detail_items[cond["label"]].append({"preps": preps, "tier": tier, "limit": limit, "demands": cond_demands, "by_demand": by_demand})
            if not args.no_breakpoints:
                lo, hi = img_bp_range if image else bp_range
                grid = log_grid(lo, hi)
                bps.append({
                    "cond": cond, "tier": tier, "range": (lo, hi),
                    "single": breakpoints(preps, limit, grid, Options(**{**opt.__dict__, "max_types": 1})),
                    "mixed": breakpoints(preps, limit, grid, Options(**{**opt.__dict__, "max_types": max(opt.max_types, 1)})),
                })

    if args.sizes:
        print(f"크기 후보: {n_size_candidates}개 (조건 × 크기). 제외: " + (", ".join(f"{k} {v}" for k, v in sorted(excluded.items())) or "없음"))
    elif excluded:
        print("후보에서 뺀 종류: " + ", ".join(f"{k} {v}" for k, v in sorted(excluded.items())))
    tier_order = [t for t in tier_order if t != sel.NO_SLO] + ([sel.NO_SLO] if sel.NO_SLO in tier_order else [])  # "없음" 은 맨 뒤
    head = header_lines(info, args, excluded)
    written = [*write_summary(out_dir, results, head, args)]
    if bps:
        written += [*write_breakpoints(out_dir, bps, head)]
    written.append(write_winners(out_dir, results, head, tier_order))
    written.append(write_mix(out_dir, results, head, tier_order))
    for cond in conds:
        if cond["label"] in detail_items:
            written.append(write_detail(out_dir, cond, detail_items[cond["label"]], head, args))
    for p in written:
        print(f"작성: {p}")
    if warnings_out:
        uniq = list(dict.fromkeys(warnings_out))
        print(f"경고 {len(uniq)}개:", file=sys.stderr)
        for w in uniq[:50]:
            print(f"  - {w}", file=sys.stderr)
        if len(uniq) > 50:
            print(f"  … 외 {len(uniq) - 50}개", file=sys.stderr)
    print(f"조건 {len(conds)}개 · 행 {len(results)}개 · {time.perf_counter() - started:.1f}초")
    return {"results": results, "breakpoints": bps, "out_dir": out_dir, "excluded": excluded, "warnings": warnings_out, "info": info}


def selection_list(text: str | None, flag: str, default: Iterable[float]) -> list[float]:
    return sel.parse_slo_list(text, flag=flag) if text is not None else list(default)


def main(argv: list[str] | None = None) -> None:
    run(_parse_args(argv))


if __name__ == "__main__":
    main()
