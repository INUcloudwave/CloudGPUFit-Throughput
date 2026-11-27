"""2라운드(schema v7) 분석 — 곡선·SLO 단계·세 가지 최적 배치·비용·OOM 지도·대표 조건 C/A·그림 (명령서 14-B §3).

`analyze.py` 가 부른다. 예측기 없이 완결된다 (`eager_runtime` 을 import 하지 않는다, D4). 실측 행만 쓴다 — 측정하지 않은 칸을
예측값으로 채우지 않는다 (14-B §5, M3).

용어:
  - 곡선(Curve) = 한 인스턴스 × 한 모델 × 한 params 의 배치별 점들. 기준(basis)은 `results_io.curve_basis`:
    2라운드 대표 조건 한 점만 C 를 재므로 곡선은 A(`throughput_rps_single`)로 그리고, C 는 §3.7(대표 조건 C/A)에만 쓴다.
  - SLO 단계 = (라벨, 지연 한도 ms | None). generate 는 출력 토큰당 한도 × `max_new_tokens`, 이미지는 ms 그대로.
"""

from __future__ import annotations

import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from analysis import selection as sel  # noqa: E402
from common import results_io  # noqa: E402

REP_BATCH = 32  # 14-A §2.2 / D-14e — 대표 조건 배치


# --------------------------------------------------------------------------
# 곡선 만들기
# --------------------------------------------------------------------------


def _num(x: Any) -> float | None:
    return float(x) if isinstance(x, (int, float)) and not isinstance(x, bool) and x == x else None


def _point(row: dict[str, Any], basis: str, n_new: int | None) -> dict[str, Any]:
    rps = results_io.curve_rps(row, basis)
    tok = _num(row.get("throughput_tokens_per_s"))
    if basis == "single":
        if tok is None and rps is not None and n_new:
            tok = rps * n_new
    else:  # C 기준 곡선(--sustained-policy all): 토큰/초도 C 에서 계산한다 — A 의 값을 섞지 않는다
        tok = rps * n_new if rps is not None and n_new else None
    kind, lat_slo = results_io.slo_latency(row)
    return {
        "batch": row["batch_size"],
        "rps": rps,
        "tok_s": tok,
        "lat_median": _num(row.get("latency_median_ms")),
        "lat_max": _num(row.get("latency_max_ms")),
        "lat_p90": _num(row.get("latency_p90_ms")),
        "lat_slo": lat_slo,
        "lat_slo_kind": kind,
        "ttft": _num(row.get("ttft_median_ms")),
        "tpot": _num(row.get("tpot_median_ms")),
        "mem_alloc": _num(row.get("max_memory_allocated_mb")),
        "mem_total": _num(row.get("gpu_memory_total_mb")),
        "row": row,
    }


def build_curves(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """v7 행이 있는 (인스턴스, 모델, params) 마다 곡선 하나. 점은 ok 행, `failed` 는 oom·skipped_oom 행."""
    groups: dict[tuple, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        if not results_io.is_round2_row(r) or r.get("row_kind") == "sustained_fallback":
            continue
        groups[(r.get("target_instance") or "(알 수 없음)", r.get("model"), r.get("workload_type"), results_io.params_key(r.get("params")))].append(r)
    curves: list[dict[str, Any]] = []
    for (instance, model, wtype, params_json), grp in sorted(groups.items(), key=lambda kv: (str(kv[0][1]), kv[0][3], kv[0][0])):
        ok_rows = [r for r in grp if r.get("status") == "ok"]
        basis = results_io.curve_basis(grp) if ok_rows else "single"
        mode = "generate" if any(results_io.is_generate_row(r) for r in grp) else "forward"
        n_new = next((int(r["max_new_tokens"]) for r in grp if r.get("max_new_tokens")), None)
        points = sorted((_point(r, basis, n_new) for r in ok_rows if results_io.curve_rps(r, basis) is not None), key=lambda p: p["batch"])
        failed = sorted(
            ({"batch": r["batch_size"], "status": r["status"], "stage": r.get("oom_stage"), "from": r.get("skipped_due_to_batch"),
              "mem_alloc": _num(r.get("max_memory_allocated_mb")), "mem_total": _num(r.get("gpu_memory_total_mb"))}
             for r in grp if r.get("status") in ("oom", "skipped_oom")),
            key=lambda f: f["batch"],
        )
        curves.append(
            {
                "instance": instance, "model": model, "workload_type": wtype, "params": json.loads(params_json),
                "params_json": params_json, "mode": mode, "n_new": n_new, "basis": basis, "points": points,
                "failed": failed, "rows": grp,
            }
        )
    return curves


def tiers_for(curve: dict[str, Any], per_token_ms: list[float], ms: list[float]) -> list[tuple[str, float | None]]:
    """이 곡선에 적용할 SLO 단계 [(라벨, 한도 ms | None)]. 마지막은 항상 "없음". generate 는 토큰당 한도 × N."""
    tiers: list[tuple[str, float | None]] = []
    if curve["mode"] == "generate":
        n = curve["n_new"]
        if n:
            tiers += [(sel.tier_label(t, per_token=True), t * n) for t in per_token_ms]
    else:
        tiers += [(sel.tier_label(t, per_token=False), t) for t in ms]
    tiers.append((sel.NO_SLO, None))
    return tiers


def all_tier_labels(curves: list[dict[str, Any]], per_token_ms: list[float], ms: list[float]) -> list[str]:
    labels: list[str] = []
    for t in per_token_ms:
        if any(c["mode"] == "generate" for c in curves):
            labels.append(sel.tier_label(t, per_token=True))
    for t in ms:
        if any(c["mode"] != "generate" for c in curves):
            labels.append(sel.tier_label(t, per_token=False))
    labels.append(sel.NO_SLO)
    return labels


def _rate(point: dict[str, Any] | None, curve: dict[str, Any]) -> float | None:
    """비용 계산용 초당 단위 수: generate = 출력 토큰/초, 이미지 = 장/초."""
    if point is None:
        return None
    return point["tok_s"] if curve["mode"] == "generate" else point["rps"]


def evaluate(
    curve: dict[str, Any], tiers: list[tuple[str, float | None]], prices: dict[str, float | None]
) -> dict[str, dict[str, Any]]:
    """SLO 단계마다 최적 배치와 그 점의 처리량·지연·비용. 가격이 없으면 비용은 None (순위에서 빠진다)."""
    out: dict[str, dict[str, Any]] = {}
    usd = prices.get(curve["instance"])
    for label, limit in tiers:
        r = sel.pick_best(curve["points"], "rps", "lat_slo", limit)
        best = r["best"]
        entry: dict[str, Any] = {"limit_ms": limit, "pick": r, "best": best, "price_known": usd is not None}
        if best is not None:
            rate = _rate(best, curve)
            entry["cost_per_million"] = sel.cost_per_million(usd, rate)
            entry["cost_per_1k_requests"] = sel.cost_per_thousand_requests(usd, best["rps"]) if curve["mode"] == "generate" else None
        else:
            entry["cost_per_million"] = entry["cost_per_1k_requests"] = None
        out[label] = entry
    return out


def _unit(mode: str) -> tuple[str, str]:
    """(처리량 단위, 비용 단위)"""
    return ("토큰/초", "$/100만 토큰") if mode == "generate" else ("장/초", "$/100만 장")


def _group_curves(curves: list[dict[str, Any]]) -> dict[tuple, dict[str, dict[str, Any]]]:
    """(모델, workload_type, params_json) → {인스턴스: 곡선}"""
    g: dict[tuple, dict[str, dict[str, Any]]] = defaultdict(dict)
    for c in curves:
        g[(c["model"], c["workload_type"], c["params_json"])][c["instance"]] = c
    return g


def _cell(entry: dict[str, Any] | None, curve: dict[str, Any]) -> str:
    if entry is None:
        return "—"
    best = entry["best"]
    if best is None:
        smallest = entry["pick"]["smallest_latency_point"]
        return "만족 배치 없음" + (f" (최소 지연 {sel.fmt(smallest['lat_slo'], 0)}ms @b{smallest['batch']})" if smallest else "")
    rate = _rate(best, curve)
    unit_rate = f"{sel.fmt(rate, 1)}"
    cost = entry["cost_per_million"]
    return f"b{best['batch']} · {unit_rate} · {sel.fmt(best['lat_slo'], 0)}ms · " + (f"${cost:.3f}" if cost is not None else "가격 없음")


# --------------------------------------------------------------------------
# 조건별 md 절 (analyze 의 조건 리포트에 붙는다)
# --------------------------------------------------------------------------


def condition_sections(
    curves_by_instance: dict[str, dict[str, Any]],
    per_token_ms: list[float],
    ms: list[float],
    prices: dict[str, float | None],
) -> list[str]:
    """`## 8. 최적 배치 (SLO 단계)` 와 `## 9. 토큰/초·비용`. 2라운드(v7) 조건에만 붙는다."""
    any_curve = next(iter(curves_by_instance.values()))
    mode = any_curve["mode"]
    tput_unit, cost_unit = _unit(mode)
    md: list[str] = ["## 8. 최적 배치 (SLO 단계)", ""]
    md.append(f"곡선 기준: **{'A (단일 요청 5회 중앙값)' if any_curve['basis'] == 'single' else 'C (지속)'}** — 한 곡선 안에서 A 와 C 를 섞지 않는다.")
    md.append(
        f"선택 규칙: 한도 안의 배치 중 처리량 최대, 최대의 **{sel.TIE_TOLERANCE * 100:.0f}% 이내**면 작은 배치 (이 2% 는 임의값이다, M3). "
        + sel.SLO_VALUE_NOTE
    )
    md.append("")
    labels = all_tier_labels(list(curves_by_instance.values()), per_token_ms, ms)
    for label in labels:
        md.append(f"### SLO {label}")
        md.append("")
        md.append(f"| 인스턴스 | 최적 배치 | {tput_unit} | 지연 max(ms) | 한도(ms) | {cost_unit} | " + ("1,000요청당 $ | " if mode == "generate" else "") + "비고 |")
        md.append("|" + "---|" * (8 if mode == "generate" else 7))
        ranked: dict[str, float | None] = {}
        rows_md: list[str] = []
        for inst in sorted(curves_by_instance):
            c = curves_by_instance[inst]
            tiers = dict(tiers_for(c, per_token_ms, ms))
            if label not in tiers:
                continue
            e = evaluate(c, [(label, tiers[label])], prices)[label]
            best = e["best"]
            ranked[inst] = e["cost_per_million"]
            note = []
            if best is None:
                note.append(_cell(e, c))
            elif e["pick"]["tied_with_larger"]:
                note.append("최대 처리량의 2% 이내라 작은 배치")
            if best is not None and not e["price_known"]:
                note.append("가격 없음")
            failed = [f for f in c["failed"] if f["status"] == "oom"]
            if failed:
                note.append("OOM: " + ", ".join(f"b{f['batch']}({f['stage']})" for f in failed))
            row = [inst]
            if best is None:
                row += ["**없음**", "—", "—", sel.fmt(e["limit_ms"], 0), "—"] + (["—"] if mode == "generate" else [])
            else:
                row += [
                    f"**{best['batch']}**", sel.fmt(_rate(best, c), 1), sel.fmt(best["lat_slo"], 0),
                    sel.fmt(e["limit_ms"], 0), f"{e['cost_per_million']:.3f}" if e["cost_per_million"] is not None else "가격 없음",
                ] + ([f"{e['cost_per_1k_requests']:.3f}" if e["cost_per_1k_requests"] is not None else "가격 없음"] if mode == "generate" else [])
            row.append("; ".join(note) or "—")
            rows_md.append("| " + " | ".join(row) + " |")
        md.extend(rows_md)
        order = sel.rank_by_cost(ranked)
        md.append("")
        if order:
            first_cost = order[0][1]
            md.append("비용 순위: " + " < ".join(f"{i} (×{v / first_cost:.2f})" for i, v in order) + f" — 1위 **{order[0][0]}**")
        else:
            md.append("비용 순위: 가격 없음 — 비용을 비교할 수 없다 (`--prices` 를 확인).")
        md.append("")
    md.append("## 9. 토큰/초·비용" if mode == "generate" else "## 9. 장/초·비용")
    md.append("")
    md.append(
        "토큰/초 = 배치 × `generated_tokens` ÷ 요청 지연 (입력 토큰을 더하지 않는다). "
        + ("100만 출력 토큰당 $ = 시간당 $ ÷ (토큰/초 × 3600) × 10⁶ (주 지표), 1,000요청당 $ 병기." if mode == "generate" else "100만 장당 $ = 시간당 $ ÷ (장/초 × 3600) × 10⁶.")
    )
    md.append("")
    head = f"| 인스턴스 | batch | 요청/초 | {tput_unit} | 지연 median(ms) | 지연 max(ms) |" + (" TTFT(ms) | TPOT(ms) |" if mode == "generate" else "")
    md.append(head)
    md.append("|" + "---|" * (head.count("|") - 1))
    for inst in sorted(curves_by_instance):
        c = curves_by_instance[inst]
        for p in c["points"]:
            cells = [inst, str(p["batch"]), sel.fmt(p["rps"]), sel.fmt(_rate(p, c), 1), sel.fmt(p["lat_median"], 1), sel.fmt(p["lat_max"], 1)]
            if mode == "generate":
                cells += [sel.fmt(p["ttft"], 1), sel.fmt(p["tpot"], 2)]
            md.append("| " + " | ".join(cells) + " |")
        for f in c["failed"]:
            label_f = "OOM" if f["status"] == "oom" else f"OOM 건너뜀(b{f['from']} 이후)"
            md.append(f"| {inst} | {f['batch']} | {label_f} | | | |" + (" | |" if mode == "generate" else ""))
    md.append("")
    md.append(sel.LATENCY_NOTE + " " + sel.BASIS_NOTE)
    md.append(sel.VCPU_NOTE)
    return md


# --------------------------------------------------------------------------
# best_batch_summary_r2
# --------------------------------------------------------------------------


def _group_label(key: tuple) -> str:
    return sel.condition_label(key[0], json.loads(key[2]))


def write_best_batch_summary_r2(
    out_dir: Path, curves: list[dict[str, Any]], per_token_ms: list[float], ms: list[float], prices: dict[str, float | None]
) -> tuple[Path, Path]:
    groups = _group_curves(curves)
    instances = sorted({c["instance"] for c in curves})
    labels = all_tier_labels(curves, per_token_ms, ms)
    csv_rows: list[dict[str, Any]] = []
    md = ["# 최적 배치 요약 (2라운드, SLO 단계별)", ""]
    md.append("곡선 기준: **A (단일 요청 5회 중앙값)**, 대표 조건 C 는 `representative_ca.md`. " + sel.SLO_VALUE_NOTE)
    md.append(
        f"동률 판정 {sel.TIE_TOLERANCE * 100:.0f}% 는 임의값이다 (M3). 측정하지 않은 인스턴스는 '—', 가격이 없으면 '가격 없음' — 예측값·0원으로 채우지 않는다."
    )
    md.append(sel.LATENCY_NOTE + " " + sel.BASIS_NOTE)
    md.append("셀 = `최적 배치 · 처리량(토큰/초 또는 장/초) · 지연 max(ms) · 비용($/100만 토큰 또는 장)`. 'SLO 없음' 열이 처리량 최대 배치다.")
    md.append("")
    evals: dict[tuple, dict[str, dict[str, dict[str, Any]]]] = {}
    for key, by_inst in groups.items():
        evals[key] = {}
        for inst, c in by_inst.items():
            evals[key][inst] = evaluate(c, tiers_for(c, per_token_ms, ms), prices)
    for label in labels:
        md.append(f"## SLO {label}")
        md.append("")
        head = ["모델 [params]", "단위"] + instances + ["비용 1위"]
        md.append("| " + " | ".join(head) + " |")
        md.append("|" + "---|" * len(head))
        for key in sorted(groups, key=lambda k: (_group_label(k))):
            by_inst = groups[key]
            mode = next(iter(by_inst.values()))["mode"]
            if label != sel.NO_SLO and ((mode == "generate") != label.endswith("ms/token")):
                continue
            cells = [_group_label(key), _unit(mode)[0] + " / " + _unit(mode)[1]]
            costs: dict[str, float | None] = {}
            for inst in instances:
                c = by_inst.get(inst)
                e = evals[key].get(inst, {}).get(label) if c else None
                cells.append(_cell(e, c) if c else "—")
                if e is not None:
                    costs[inst] = e["cost_per_million"]
            order = sel.rank_by_cost(costs)
            cells.append(order[0][0] if order else "가격 없음")
            md.append("| " + " | ".join(cells) + " |")
        md.append("")
    for key in sorted(groups, key=_group_label):
        by_inst = groups[key]
        mode = next(iter(by_inst.values()))["mode"]
        for label in labels:
            if label != sel.NO_SLO and ((mode == "generate") != label.endswith("ms/token")):
                continue
            row: dict[str, Any] = {"model": key[0], "workload_type": key[1], "params": key[2], "mode": mode, "slo": label}
            costs = {}
            for inst in instances:
                c = by_inst.get(inst)
                e = evals[key].get(inst, {}).get(label) if c else None
                best = e["best"] if e else None
                row[f"{inst}__batch"] = best["batch"] if best else None
                row[f"{inst}__rps"] = best["rps"] if best else None
                row[f"{inst}__tokens_per_s"] = best["tok_s"] if best else None
                row[f"{inst}__latency_max_ms"] = best["lat_slo"] if best else None
                row[f"{inst}__cost_per_million"] = e["cost_per_million"] if e else None
                row[f"{inst}__cost_per_1k_requests"] = e["cost_per_1k_requests"] if e else None
                row[f"{inst}__status"] = (
                    "측정 안 함" if c is None else ("ok" if best else ("만족 배치 없음" if c["points"] else "전부 OOM"))
                )
                if e is not None:
                    costs[inst] = e["cost_per_million"]
            order = sel.rank_by_cost(costs)
            row["cost_first_instance"] = order[0][0] if order else None
            csv_rows.append(row)
    md.append(sel.VCPU_NOTE)
    md_path, csv_path = out_dir / "best_batch_summary_r2.md", out_dir / "best_batch_summary_r2.csv"
    md_path.write_text("\n".join(md) + "\n", encoding="utf-8")
    sel.write_csv(csv_path, csv_rows)
    return md_path, csv_path


# --------------------------------------------------------------------------
# slo_sweep
# --------------------------------------------------------------------------


def write_slo_sweep(
    out_dir: Path, curves: list[dict[str, Any]], per_token_ms: list[float], ms: list[float], prices: dict[str, float | None]
) -> tuple[Path, Path, list[dict[str, Any]]]:
    groups = _group_curves(curves)
    csv_rows: list[dict[str, Any]] = []
    flips: list[dict[str, Any]] = []
    md = ["# SLO 를 풀수록 최적 배치·1위 GPU 가 어떻게 바뀌나", ""]
    md.append(sel.SLO_VALUE_NOTE + " " + sel.LATENCY_NOTE + " " + sel.BASIS_NOTE)
    md.append("")
    for key in sorted(groups, key=_group_label):
        by_inst = groups[key]
        mode = next(iter(by_inst.values()))["mode"]
        sample = next(iter(by_inst.values()))
        tiers = tiers_for(sample, per_token_ms, ms)
        # 엄격한 → 느슨한 순서: 한도 오름차순, 없음 마지막
        tiers_sorted = sorted(tiers, key=lambda t: (t[1] is None, t[1] or 0))
        instances = sorted(by_inst)
        md.append(f"## {_group_label(key)} ({mode})")
        md.append("")
        md.append("| SLO | " + " | ".join(f"{i} 최적 배치" for i in instances) + " | 비용 1위 |")
        md.append("|" + "---|" * (len(instances) + 2))
        first_by_tier: dict[str, str | None] = {}
        batches_by_tier: dict[str, dict[str, int | None]] = {}
        for label, _limit in tiers_sorted:
            costs: dict[str, float | None] = {}
            cells = [label]
            batches_by_tier[label] = {}
            for inst in instances:
                c = by_inst[inst]
                limit = dict(tiers_for(c, per_token_ms, ms))[label]
                e = evaluate(c, [(label, limit)], prices)[label]
                best = e["best"]
                batches_by_tier[label][inst] = best["batch"] if best else None
                cells.append(f"b{best['batch']}" if best else "없음")
                costs[inst] = e["cost_per_million"]
                csv_rows.append(
                    {
                        "model": key[0], "params": key[2], "mode": mode, "slo": label, "limit_ms": limit, "instance": inst,
                        "best_batch": best["batch"] if best else None, "rps": best["rps"] if best else None,
                        "tokens_per_s": best["tok_s"] if best else None, "latency_max_ms": best["lat_slo"] if best else None,
                        "cost_per_million": e["cost_per_million"], "cost_per_1k_requests": e["cost_per_1k_requests"],
                    }
                )
            order = sel.rank_by_cost(costs)
            first_by_tier[label] = order[0][0] if order else None
            cells.append(order[0][0] if order else "가격 없음")
            md.append("| " + " | ".join(cells) + " |")
        md.append("")
        firsts = {v for v in first_by_tier.values() if v is not None}
        if len(firsts) > 1:
            flips.append({"condition": _group_label(key), "first_by_tier": dict(first_by_tier)})
        for row in csv_rows:
            if row["model"] == key[0] and row["params"] == key[2]:
                row["cost_first_instance"] = first_by_tier.get(row["slo"])
    md.append("## 추천 GPU 가 뒤집히는 조건")
    md.append("")
    if flips:
        md.append("SLO 단계에 따라 비용 1위 GPU 가 바뀌는 조건 (가격이 있는 GPU 끼리만 비교):")
        md.append("")
        for f in flips:
            md.append(f"- **{f['condition']}**: " + ", ".join(f"{t} → {g or '가격 없음'}" for t, g in f["first_by_tier"].items()))
    else:
        md.append("없음 — 모든 조건에서 SLO 단계를 풀어도 비용 1위 GPU 가 같다 (또는 가격이 없어 비교할 수 없다).")
    md.append("")
    md.append(sel.VCPU_NOTE)
    md_path, csv_path = out_dir / "slo_sweep.md", out_dir / "slo_sweep.csv"
    md_path.write_text("\n".join(md) + "\n", encoding="utf-8")
    sel.write_csv(csv_path, csv_rows)
    return md_path, csv_path, flips


# --------------------------------------------------------------------------
# oom_map
# --------------------------------------------------------------------------


def write_oom_map(out_dir: Path, curves: list[dict[str, Any]]) -> tuple[Path, Path]:
    csv_rows: list[dict[str, Any]] = []
    md = ["# OOM 지도 — 성공한 최대 배치와 메모리", ""]
    md.append(
        "GPU × 모델 × params 마다 성공한 최대 배치, 그 배치의 최대 메모리(`max_memory_allocated_mb`), GPU 총 메모리 대비 비율, "
        "처음 실패한 배치와 단계. VRAM 담당 전달용이다. 메모리는 측정 중 PyTorch 가 할당한 최댓값이고 CUDA 컨텍스트·단편화 여유는 포함하지 않는다."
    )
    md.append("")
    md.append("| 인스턴스 | 모델 [params] | 성공 최대 배치 | 최대 메모리(MB) | GPU 메모리(MB) | 비율 | 처음 실패(배치·단계) | 건너뜀 |")
    md.append("|---|---|---|---|---|---|---|---|")
    for c in sorted(curves, key=lambda c: (c["instance"], sel.condition_label(c["model"], c["params"]))):
        label = sel.condition_label(c["model"], c["params"])
        top = c["points"][-1] if c["points"] else None
        oom = [f for f in c["failed"] if f["status"] == "oom"]
        skipped = [f for f in c["failed"] if f["status"] == "skipped_oom"]
        mem = top["mem_alloc"] if top else None
        total = (top["mem_total"] if top else None) or next((f["mem_total"] for f in c["failed"] if f["mem_total"]), None)
        ratio = mem / total if mem is not None and total else None
        first_fail = oom[0] if oom else None
        oom_mem = first_fail["mem_alloc"] if first_fail else None
        md.append(
            "| {i} | {m} | {b} | {mem} | {tot} | {r} | {ff} | {sk} |".format(
                i=c["instance"], m=label, b=("b" + str(top["batch"])) if top else "**전부 실패**",
                mem=sel.fmt(mem, 0), tot=sel.fmt(total, 0), r=f"{ratio * 100:.1f}%" if ratio is not None else "—",
                ff=f"b{first_fail['batch']} ({first_fail['stage']})" if first_fail else "—",
                sk=", ".join(f"b{f['batch']}" for f in skipped) or "—",
            )
        )
        csv_rows.append(
            {
                "instance": c["instance"], "model": c["model"], "workload_type": c["workload_type"], "params": c["params_json"],
                "max_ok_batch": top["batch"] if top else None, "max_ok_memory_allocated_mb": mem,
                "max_ok_memory_reserved_mb": _num(top["row"].get("max_memory_reserved_mb")) if top else None,
                "gpu_memory_total_mb": total, "memory_ratio": ratio,
                "first_oom_batch": first_fail["batch"] if first_fail else None,
                "first_oom_stage": first_fail["stage"] if first_fail else None,
                "first_oom_memory_allocated_mb": oom_mem,
                "skipped_batches": ",".join(str(f["batch"]) for f in skipped) or None,
                "n_ok_batches": len(c["points"]),
            }
        )
    md.append("")
    md.append("성공 최대 배치가 6개 격자(1·8·16·32·64·128)의 마지막이 아니면 그 위 배치는 OOM 이거나 OOM 뒤라 건너뛴 것이다. OOM 행은 곡선에서 빼고 표에만 남긴다.")
    md_path, csv_path = out_dir / "oom_map.md", out_dir / "oom_map.csv"
    md_path.write_text("\n".join(md) + "\n", encoding="utf-8")
    sel.write_csv(csv_path, csv_rows)
    return md_path, csv_path


# --------------------------------------------------------------------------
# representative_ca — 대표 조건 C/A
# --------------------------------------------------------------------------


def _worst_gpu_evidence(*rows: dict[str, Any] | None) -> dict[str, Any]:
    """C 행(과 같은 조건의 A 행)이 남긴 GPU 증거의 최악값: 최고 온도, 최저 클럭, 최대 전력, 클럭 제한 사유 합집합.

    측정 호출마다 남긴 `call_gpu_metrics` 와 지속 측정 요약(`sustained_*`)을 함께 본다. 값이 하나도 없으면 None (0 으로 채우지 않는다).
    """
    temps: list[float] = []
    clocks: list[float] = []
    powers: list[float] = []
    flags: set[str] = set()
    seen_flags = False

    def num(v: Any) -> bool:
        return isinstance(v, (int, float)) and not isinstance(v, bool)

    for r in rows:
        if not r:
            continue
        for call in r.get("call_gpu_metrics") or []:
            if num(call.get("gpu_temp_c")):
                temps.append(call["gpu_temp_c"])
            if num(call.get("sm_clock_mhz")):
                clocks.append(call["sm_clock_mhz"])
            if num(call.get("power_draw_w")):
                powers.append(call["power_draw_w"])
            reasons = call.get("throttle_reasons")
            if isinstance(reasons, dict) and isinstance(reasons.get("flags"), list):
                seen_flags = True
                flags.update(reasons["flags"])
        if num(r.get("sustained_temp_max_c")):
            temps.append(r["sustained_temp_max_c"])
        if num(r.get("sustained_clock_min_mhz")):
            clocks.append(r["sustained_clock_min_mhz"])
        if num(r.get("sustained_power_max_w")):
            powers.append(r["sustained_power_max_w"])
        if isinstance(r.get("sustained_throttle_flags"), list):
            seen_flags = True
            flags.update(r["sustained_throttle_flags"])
    return {
        "temp_max_c": max(temps) if temps else None,
        "clock_min_mhz": min(clocks) if clocks else None,
        "power_max_w": max(powers) if powers else None,
        "throttle_flags": sorted(flags) if seen_flags else None,
    }


def representative_ca_rows(rows: list[dict[str, Any]], fallback_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """대표 조건(C 를 잰 행)의 C/A. 대체 배치(16)로 잰 행은 같은 조건의 정상 행(배치 16)의 A 를 쓰고 `fallback=True`."""
    cond_rows = [r for r in rows if r.get("status") == "ok" and results_io.is_round2_row(r) and r.get("row_kind") != "sustained_fallback"]
    a_by_key: dict[tuple, dict[str, Any]] = {}
    for r in cond_rows:
        a_by_key[(r.get("target_instance"), r.get("model"), results_io.params_key(r.get("params")), r["batch_size"])] = r
    out: dict[tuple, dict[str, Any]] = {}

    def add(r: dict[str, Any], a_row: dict[str, Any] | None, fb: bool) -> None:
        c = _num(r.get("throughput_rps_steady"))
        a = _num((a_row or r).get("throughput_rps_single"))
        if c is None or a is None or a <= 0:
            return
        key = (r.get("target_instance"), r.get("model"), results_io.params_key(r.get("params")), r["batch_size"])
        prev = out.get(key)
        if prev is not None and (prev["measured_at"] or "") >= (r.get("measured_at") or ""):
            return
        out[key] = {
            "instance": r.get("target_instance"), "model": r.get("model"), "workload_type": r.get("workload_type"),
            "params": results_io.params_key(r.get("params")), "batch_size": r["batch_size"], "a_rps": a, "c_rps": c, "c_over_a": c / a,
            "fallback": fb, "fallback_from_batch": r.get("sustained_fallback_from_batch"),
            "measured_at": r.get("measured_at"),
            "burst_over_a": (_num(r.get("throughput_rps_burst")) / a) if _num(r.get("throughput_rps_burst")) else None,
            **_worst_gpu_evidence(r, a_row),
        }

    for r in cond_rows:
        if _num(r.get("throughput_rps_steady")) is not None and r.get("sustained_measured") is not False:
            add(r, r, False)
    for r in fallback_rows:
        if r.get("status") == "ok":
            key = (r.get("target_instance"), r.get("model"), results_io.params_key(r.get("params")), r["batch_size"])
            add(r, a_by_key.get(key), True)
    return sorted(out.values(), key=lambda d: (str(d["instance"]), str(d["model"]), d["params"], d["batch_size"]))


def _fmt_evidence(r: dict[str, Any]) -> tuple[str, str, str, str]:
    temp = "기록 없음" if r.get("temp_max_c") is None else f"{r['temp_max_c']:g} °C"
    clock = "기록 없음" if r.get("clock_min_mhz") is None else f"{r['clock_min_mhz']:g} MHz"
    power = "기록 없음" if r.get("power_max_w") is None else f"{r['power_max_w']:g} W"
    flags = r.get("throttle_flags")
    reason = "기록 없음" if flags is None else (", ".join(flags) if flags else "없음")
    return temp, clock, power, reason


def write_representative_ca(out_dir: Path, ca_rows: list[dict[str, Any]]) -> tuple[Path, Path]:
    md = ["# 대표 조건 C/A — 새 GPU 에서도 지속 하락이 없는가", ""]
    md.append(
        "C/A = `throughput_rps_steady`(대표 조건 지속 측정) ÷ `throughput_rps_single`(같은 조건 단일 요청). "
        f"**GPU 판정**: 그 GPU 대표 조건들의 **C/A 중앙값**이 1±{sel.CA_TOLERANCE:g} 안이면 'A 로 충분', 밖이면 "
        "'이 GPU 는 C 조건 확대 필요' (D-14e, 0.05 는 임의값). "
        f"**C 확대 대상 모델**: GPU 판정과 별개로, C/A 가 1±{sel.CA_TOLERANCE:g} 을 벗어난 모델(조건)은 아래 목록에 따로 표시한다 — "
        "중앙값이 안에 있어도 일부 모델이 지속 하락하면 이 목록에 남는다."
    )
    md.append("대체 배치(16)로 잰 행은 `대체` 로 표시한다 (대표 배치 32 가 OOM 이었던 조건).")
    md.append("")
    by_inst: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in ca_rows:
        by_inst[str(r["instance"])].append(r)
    for r in ca_rows:
        r["expand_model"] = abs(r["c_over_a"] - 1) > sel.CA_TOLERANCE
    md.append("## GPU별 요약")
    md.append("")
    md.append("| 인스턴스 | 조건 수 | C/A 중앙값 | 최소 | 최대 | GPU 판정 (중앙값 기준) | C 확대 대상 모델 수 |")
    md.append("|---|---|---|---|---|---|---|")
    for inst in sorted(by_inst):
        vals = [r["c_over_a"] for r in by_inst[inst]]
        med, lo, hi = sel.median(vals), min(vals), max(vals)
        ok = abs(med - 1) <= sel.CA_TOLERANCE
        verdict = "A 로 충분" if ok else "이 GPU 는 C 조건 확대 필요"
        n_exp = sum(1 for r in by_inst[inst] if r["expand_model"])
        md.append(f"| {inst} | {len(vals)} | {med:.3f} | {lo:.3f} | {hi:.3f} | **{verdict}** | {n_exp} / {len(vals)} |")
        for r in by_inst[inst]:
            r["gpu_verdict"] = verdict
    md.append("")
    md.append("## C 확대 대상 모델 (C/A 가 1±%g 밖)" % sel.CA_TOLERANCE)
    md.append("")
    expand = [r for r in ca_rows if r["expand_model"]]
    if expand:
        md.append("온도·클럭·전력·제한 사유는 그 모델 C 행(대체 행이면 같은 조건 A 행 포함)의 측정 호출 중 **최악값**이다 (최고 온도, 최저 SM 클럭, 최대 전력, 제한 사유 합집합). 값이 없으면 '기록 없음' 이지 0 이 아니다.")
        md.append("")
        md.append("| 인스턴스 | 모델 [params] | 배치 | C/A | 최고 온도 | 최저 클럭 | 최대 전력 | 클럭 제한 사유 | GPU 판정 |")
        md.append("|---|---|---|---|---|---|---|---|---|")
        for r in expand:
            temp, clock, power, reason = _fmt_evidence(r)
            fb = " (대체)" if r["fallback"] else ""
            md.append(
                f"| {r['instance']} | {sel.condition_label(r['model'], json.loads(r['params']))} | {r['batch_size']}{fb} | {r['c_over_a']:.3f} | "
                f"{temp} | {clock} | {power} | {reason} | {r['gpu_verdict']} |"
            )
    else:
        md.append("없음 — 모든 대표 조건의 C/A 가 1±%g 안이다." % sel.CA_TOLERANCE)
    md.append("")
    for inst in sorted(by_inst):
        md.append(f"## {inst}")
        md.append("")
        md.append("| 모델 [params] | 배치 | A (요청/초) | C (요청/초) | C/A | 비고 |")
        md.append("|---|---|---|---|---|---|")
        for r in by_inst[inst]:
            note = []
            if r["fallback"]:
                note.append(f"대체 (대표 배치 {r['fallback_from_batch']} OOM)")
            if r["expand_model"]:
                note.append("C 확대 대상 (1±0.05 밖)")
            md.append(
                f"| {sel.condition_label(r['model'], json.loads(r['params']))} | {r['batch_size']} | {r['a_rps']:.2f} | {r['c_rps']:.2f} | "
                f"{r['c_over_a']:.3f} | {'; '.join(note) or '—'} |"
            )
        md.append("")
    if not ca_rows:
        md.append("대표 조건(C 를 잰 v7 행)이 없다.")
    md.append(sel.LATENCY_NOTE)
    md_path, csv_path = out_dir / "representative_ca.md", out_dir / "representative_ca.csv"
    md_path.write_text("\n".join(md) + "\n", encoding="utf-8")
    csv_rows = [
        {**{k: v for k, v in r.items() if k != "throttle_flags"},
         "throttle_flags": "" if r.get("throttle_flags") is None else ";".join(r["throttle_flags"]),
         "throttle_flags_recorded": r.get("throttle_flags") is not None}
        for r in ca_rows
    ]
    sel.write_csv(csv_path, csv_rows)
    return md_path, csv_path


# --------------------------------------------------------------------------
# 그림 (§3.6-5)
# --------------------------------------------------------------------------


def is_representative_params(params: dict[str, Any]) -> bool:
    """그림에 쓸 대표 입출력: LLM·T5 입력 256·출력 128, 이미지 224(또는 params 없음 — ViT)."""
    if "max_new_tokens" in params:
        seq = params.get("seq_len", params.get("encoder_seq_len"))
        return seq == 256 and params["max_new_tokens"] == 128
    if "resolution" in params:
        return params["resolution"] == 224
    return not params


def plot_normalized_curves(path: Path, curves: list[dict[str, Any]]) -> Path | None:
    """GPU별 정규화 처리량 곡선 — 모델마다 칸 하나, GPU 마다 선 하나. y = 그 GPU 곡선의 최고값 대비 (곡선 모양·포화·하락 비교)."""
    reps = [c for c in curves if is_representative_params(c["params"]) and c["points"]]
    models = sorted({c["model"] for c in reps})
    if not models:
        return None
    ncols = min(4, len(models))
    nrows = math.ceil(len(models) / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.2 * ncols, 3.4 * nrows), squeeze=False)
    instances = sorted({c["instance"] for c in reps})
    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    for ax, model in zip(axes.flat, models):
        for i, inst in enumerate(instances):
            c = next((c for c in reps if c["model"] == model and c["instance"] == inst), None)
            if c is None:
                continue
            top = max(p["rps"] for p in c["points"])
            ax.plot([p["batch"] for p in c["points"]], [p["rps"] / top for p in c["points"]], marker="o", label=inst, color=colors[i % len(colors)])
            for f in c["failed"]:
                if f["status"] == "oom":
                    ax.axvline(f["batch"], linestyle=":", color=colors[i % len(colors)], alpha=0.5)
        ax.set_xscale("log", base=2)
        ax.set_title(model.split("/")[-1], fontsize=9)
        ax.set_ylim(0, 1.05)
        ax.grid(True, alpha=0.3)
    for ax in list(axes.flat)[len(models):]:
        ax.axis("off")
    axes.flat[0].legend(fontsize=7)
    fig.supxlabel("batch_size")
    fig.supylabel("정규화 처리량 (그 GPU 곡선의 최고값 = 1, 단일 요청 A)")
    fig.suptitle("GPU별 정규화 처리량 곡선 — 대표 입출력 (입력 256·출력 128 / 이미지 224)", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


def plot_cost_bars(
    path: Path, curves: list[dict[str, Any]], per_token_ms: float, prices: dict[str, float | None], ms_for_images: float | None = 50.0
) -> Path | None:
    """대표 조건의 GPU별 비용 막대 (generate 는 출력 토큰당 `per_token_ms` SLO 안, 이미지는 `ms_for_images`). 가격 없는 GPU 는 막대를 그리지 않는다."""
    reps = [c for c in curves if is_representative_params(c["params"]) and c["points"]]
    models = sorted({c["model"] for c in reps})
    instances = sorted({c["instance"] for c in reps})
    data: dict[str, dict[str, float]] = {}
    for c in reps:
        if c["mode"] == "generate":
            if not c["n_new"]:
                continue
            limit = per_token_ms * c["n_new"]
        else:
            if ms_for_images is None:
                continue
            limit = ms_for_images
        e = evaluate(c, [("x", limit)], prices)["x"]
        if e["cost_per_million"] is not None:
            data.setdefault(c["model"], {})[c["instance"]] = e["cost_per_million"]
    models = [m for m in models if m in data]
    if not models:
        return None
    fig, ax = plt.subplots(figsize=(max(6, 1.4 * len(models) + 3), 4.2))
    width = 0.8 / max(1, len(instances))
    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    for i, inst in enumerate(instances):
        xs = [j + i * width for j, m in enumerate(models) if inst in data[m]]
        ys = [data[m][inst] for m in models if inst in data[m]]
        ax.bar(xs, ys, width=width, label=inst, color=colors[i % len(colors)])
    ax.set_xticks([j + 0.4 - width / 2 for j in range(len(models))])
    ax.set_xticklabels([m.split("/")[-1] for m in models], rotation=30, ha="right", fontsize=8)
    ax.set_ylabel("$ / 100만 토큰(이미지는 100만 장)")
    ax.set_title(f"GPU별 비용 — 대표 조건, SLO {per_token_ms:g}ms/token (이미지 {ms_for_images:g}ms), 낮을수록 좋다", fontsize=9)
    ax.legend(fontsize=7)
    ax.grid(True, axis="y", alpha=0.3)
    fig.text(0.01, 0.01, "가격이 없는 GPU 는 막대를 그리지 않았다 (0원 취급 안 함).", fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path
