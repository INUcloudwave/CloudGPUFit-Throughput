"""jsonl/예측 json 읽기, 중복 제거, 합성 데이터 차단을 한 곳에 모은다 (명령서 08 §5.1).

`compare.py` 의 `_load_measured_rows`/`_params_key`/`_join_key`/`_dedupe_latest` 를
기준으로 삼았다 — `analyze.py` 의 동명 함수와 로직은 완전히 같았고, 유일한 차이는
`--results` 인자 타입(콤마 구분 문자열 vs 이미 나뉜 리스트)이었다. `expand_patterns` 가
둘 다 받도록 해서 그 차이를 흡수한다 (완료 보고 §2).

`eager_runtime` 을 import하지 않는다 — 예측기 호출부는 그대로 `compare.py` 에 남는다.
"""

from __future__ import annotations

import glob
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any


def _fatal(message: str) -> None:
    print(f"results_io: {message}", file=sys.stderr)
    sys.exit(1)


# 12 §5 — 타입별 "현재 예측기 정의". 이 표는 이 한 곳에만 둔다 (run_measure 는 행에 spec.definition 을 쓸 뿐이다).
# 표에 없는 타입은 정의가 바뀌지 않은 것이라 "v1" 이 현재다. 예측기가 정의를 바꾸면 여기만 고친다.
CURRENT_WORKLOAD_DEFINITIONS: dict[str, str] = {
    "decoder_llm": "first_token_logits_v6",
    "text_encdec": "first_token_logits_v6",
}


def definition_is_current(row: dict[str, Any]) -> bool:
    """행의 workload_definition 이 예측기 v6 의 현재 정의와 같은가. 필드가 없는 행(v5 이하)은 v1 로 본다.

    v4 까지의 OPT(백본 last_hidden_state)·T5(decoder 128, hidden)는 v1 이라 여기서 False 가 된다 — 같은
    (model, batch, params) 로 새 예측과 조용히 묶이는 것을 막는다 (M3: 행은 지우지 않고 표시만 한다).
    """
    expected = CURRENT_WORKLOAD_DEFINITIONS.get(row.get("workload_type"), "v1")
    return (row.get("workload_definition") or "v1") == expected


# 14-B — generate 행의 정의 문자열 (측정 하네스 measure/workloads/generate.py DEFINITION 과 같다)
GENERATE_DEFINITION = "generate_request_e2e_v1"


def is_generate_row(row: dict[str, Any]) -> bool:
    return (row.get("mode") or "forward") == "generate"


def definition_matches_prediction(row: dict[str, Any]) -> bool:
    """compare 가 쓴다 (14-B §2.3). generate 행은 generate 예측과 대조하므로 `generate_request_e2e_v1` 이면 현재 정의다.

    `definition_is_current` 는 일부러 그대로 둔다 — 그건 "첫 토큰 정의"의 현재 여부라서 generate 행은 False 이고, calibrate 등
    기존 코드가 generate 행을 첫 토큰 예측·보정 계수와 묶지 않게 막는 가드다 (14-A 트랩 E).
    """
    if is_generate_row(row):
        return (row.get("workload_definition") or "v1") == GENERATE_DEFINITION
    return definition_is_current(row)


# --------------------------------------------------------------------------
# 14-B — 곡선의 기준(A/C)과 SLO 판정 지연 (명령서 §3.1·§3.3)
# --------------------------------------------------------------------------


def is_round2_row(row: dict[str, Any]) -> bool:
    """schema v7 이상 = 2라운드 하네스(14-A)가 쓴 행. 반복 1·측정 5회라서 지연 SLO 판정에 최대값을 쓴다 (D-14k)."""
    return (row.get("schema_version") or 0) >= 7


def curve_basis(rows: list[dict[str, Any]]) -> str:
    """한 곡선(인스턴스 × 모델 × params)의 처리량 기준. 곡선 안에서 A 와 C 를 섞지 않는다 (14-B 트랩 A).

    - ``"single"`` (A): v7 행 중 ``sustained_measured == False`` 인 ok 행이 하나라도 있으면. 대표 조건 배치만 C 를 재므로
      그 점만 C 를 쓰면 곡선에서 튄다 — 곡선 전체를 A 로 그린다.
    - ``"steady"`` (C): 그 외 전부. 1라운드 행(v6 이하)은 언제나 여기라서 기존 동작과 같다. v7 이라도 모든 조건에서 C 를 쟀으면(`--sustained-policy all`) C.
    """
    for r in rows:
        if r.get("status") == "ok" and is_round2_row(r) and r.get("sustained_measured") is False:
            return "single"
    return "steady"


def curve_rps(row: dict[str, Any], basis: str) -> float | None:
    key = "throughput_rps_single" if basis == "single" else "throughput_rps_steady"
    v = row.get(key)
    return v if isinstance(v, (int, float)) and not isinstance(v, bool) else None  # 원래 값 그대로 (int 도 int 로 — 1라운드 CSV 가 바뀌지 않게)


def slo_latency(row: dict[str, Any]) -> tuple[str, float | None]:
    """(종류, 값). v7 은 측정 5회의 최대값(`latency_max_ms`), 그 이전은 측정 50회의 p90 (14-B 트랩 B)."""
    if is_round2_row(row):
        v = row.get("latency_max_ms")
        return "max", v if isinstance(v, (int, float)) else None
    v = row.get("latency_p90_ms")
    return "p90", v if isinstance(v, (int, float)) else None


def is_synthetic(path: Path) -> bool:
    """트랩 G (07) — synthetic_* 파일명이거나 fixtures/ 아래에 있으면 합성으로 본다."""
    return path.name.startswith("synthetic_") or "fixtures" in path.parts


def expand_patterns(arg: str | list[str]) -> list[Path]:
    """콤마 구분 문자열(04/07 방식) 또는 이미 나뉜 리스트(06 방식) 둘 다 받는다. 리스트의 각 항목도 콤마로 나뉜다(16 — 여러 `--results`)."""
    items = [arg] if isinstance(arg, str) else list(arg)
    patterns = [p.strip() for item in items for p in item.split(",") if p.strip()]
    paths: list[Path] = []
    for pattern in patterns:
        matches = sorted(glob.glob(pattern))
        if matches:
            paths.extend(Path(m) for m in matches)
        elif Path(pattern).is_file():
            paths.append(Path(pattern))
        else:
            _fatal(f"패턴이 아무 파일도 찾지 못했습니다: {pattern!r}")
    return paths


def check_synthetic_guard(paths: list[Path], allow_synthetic: bool) -> bool:
    """합성 데이터 차단은 여기 한 곳에서만 한다. 허용 안 됐는데 섞이면 즉시 종료."""
    flagged = [p for p in paths if is_synthetic(p)]
    if flagged and not allow_synthetic:
        _fatal(
            "합성 데이터로 보이는 입력이 있습니다 (파일명이 synthetic_ 로 시작하거나 fixtures/ 아래): "
            f"{[str(p) for p in flagged]} — 실측이 아니라면 --allow-synthetic 로 명시하세요 (트랩 G)"
        )
    return bool(flagged)


def default_out_dir(input_is_synthetic: bool) -> Path:
    """07 §11 E5 — 합성 입력이면 results/fixtures/out/, 아니면 results/."""
    return Path("results/fixtures/out/") if input_is_synthetic else Path("results/")


def migrate_stray_outputs(source_dir: Path, out_dir: Path, patterns: list[str]) -> list[str]:
    """07 §11 E5 — 합성 실행 전, source_dir 최상위에 예전에 잘못 생긴 산출물을 out_dir로
    옮긴다(삭제 금지). patterns는 호출자(compare.py/analyze.py/calibrate.py)의 산출물
    파일명 패턴 — 스크립트마다 다르므로 호출자가 넘긴다."""
    if out_dir.resolve() == source_dir.resolve() or not source_dir.is_dir():
        return []
    moved = []
    for pattern in patterns:
        for p in source_dir.glob(pattern):
            if p.is_file():
                dest = out_dir / p.name
                p.rename(dest)
                moved.append(str(dest))
    return moved


def params_key(params: dict[str, Any] | None) -> str:
    return json.dumps(params or {}, sort_keys=True)


def join_key(row: dict[str, Any]) -> tuple:
    """(model, workload_type, target_instance, batch_size, params) — 04/06/07이 공유하는 조인 키."""
    return (
        row.get("model"),
        row.get("workload_type"),
        row.get("target_instance"),
        row.get("batch_size"),
        params_key(row.get("params")),
    )


# 14-A §6 — schema v7 의 보조 행. 기존 집계(analyze 의 배치 곡선·compare·calibrate)에 섞이지 않게 load_rows 가 기본으로 거른다.
#   - status "oom" / "skipped_oom" (v7 이상): 큰 모델·큰 배치가 메모리에 안 올라간 결과. 14-B 가 따로 다룬다.
#   - row_kind "sustained_fallback": 대표 배치(32)가 OOM 이라 배치 16 으로 잰 지속 측정(C) 전용 행. A 필드가 비어 있고
#     같은 (모델, 배치, params) 의 정상 조건 행과 조인 키가 같아서 섞이면 안 된다.
# v6 이하 행의 oom 은 예전처럼 그대로 둔다 (analyze·compare 가 OOM 표시를 만든다) — 1라운드 출력이 바뀌면 안 된다.
def is_v7_aux_row(row: dict[str, Any]) -> bool:
    if row.get("row_kind") == "sustained_fallback":
        return True
    status = row.get("status")
    if status == "skipped_oom":
        return True
    return status == "oom" and (row.get("schema_version") or 0) >= 7


def split_aux_rows(rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """(집계용 행, v7 보조 행). 14-B 가 보조 행(oom·skipped_oom·sustained_fallback)을 따로 쓰려면 `include_aux_rows=True` 로 읽고 이걸로 가른다."""
    main = [r for r in rows if not is_v7_aux_row(r)]
    aux = [r for r in rows if is_v7_aux_row(r)]
    return main, aux


# 16 §2.3 — 재측정 행이 실패 행을 대체한다. 원본 jsonl 은 고치지 않고 로더에서만 error 행을 뺀다.
def _supersede_key(row: dict[str, Any]) -> tuple:
    """(target_instance, model, params_key, batch_size). target_instance 가 비면(옛 error 행) env.instance_type 으로 대신한다."""
    target = row.get("target_instance") or (row.get("env") or {}).get("instance_type")
    return (target, row.get("model"), params_key(row.get("params")), row.get("batch_size"))


def _is_condition_row(row: dict[str, Any]) -> bool:
    return row.get("row_kind", "condition") != "sustained_fallback"


def supersede_error_rows(sourced: list[tuple[dict[str, Any], Path]]) -> tuple[list[tuple[dict[str, Any], Path]], int]:
    """16 §2.3 — 같은 키에 `status=error` 행과 그보다 **나중 run_id** 의 `status ∈ {ok, oom}` 행이 있으면 error 행을 뺀다.
    (남은 (행, 파일) 쌍, 뺀 error 행 개수).

    - run_id 는 `YYYYMMDDTHHMMSSZ-<hex>` 라 문자열 순서가 시간 순서다. run_id 가 없는 행은 대체되지 않는다.
    - 같은 키에 ok 조건 행이 **서로 다른 run_id** 로 둘 이상이면 에러로 끝낸다(조용히 하나 고르지 않는다) — 2라운드(schema v7) 행만.
      같은 run_id 안의 여러 행은 `--repeats` 반복이라 정상이고, 1라운드(v6 이하)는 반복·재측정 중복을 `dedupe_latest` 가 이미 다룬다.
    - error 행만 있으면 그대로 남는다. sustained_fallback 행은 키가 정상 조건 행과 겹치므로 건드리지 않는다.
    """
    ok_by_key: dict[tuple, dict[str, tuple[dict[str, Any], Path]]] = {}
    later_by_key: dict[tuple, list[str]] = {}
    for row, path in sourced:
        if not _is_condition_row(row):
            continue
        status = row.get("status")
        run_id = row.get("run_id")
        if status in ("ok", "oom") and run_id:
            later_by_key.setdefault(_supersede_key(row), []).append(run_id)
        if status == "ok" and row.get("row_kind") == "condition" and is_round2_row(row) and run_id:
            runs = ok_by_key.setdefault(_supersede_key(row), {})
            if run_id not in runs:
                runs[run_id] = (row, path)
    for key, runs in ok_by_key.items():
        if len(runs) > 1:
            (id_a, (_, path_a)), (id_b, (_, path_b)) = list(runs.items())[:2]
            _fatal(
                f"같은 조건에 status=ok 행이 둘 이상입니다 (키={key}): {path_a} (run_id={id_a}), {path_b} (run_id={id_b}) — "
                "재측정은 실패(error) 행만 대체한다. 조용히 하나를 고르지 않으니 한쪽 파일을 --results 에서 빼세요"
            )

    kept: list[tuple[dict[str, Any], Path]] = []
    superseded = 0
    for row, path in sourced:
        run_id = row.get("run_id")
        if row.get("status") == "error" and _is_condition_row(row) and run_id:
            if any(later > run_id for later in later_by_key.get(_supersede_key(row), ())):
                superseded += 1
                continue
        kept.append((row, path))
    return kept, superseded


def load_rows(paths: list[Path], *, allow_synthetic: bool, include_aux_rows: bool = False) -> list[dict[str, Any]]:
    check_synthetic_guard(paths, allow_synthetic)
    sourced: list[tuple[dict[str, Any], Path]] = []
    for path in paths:
        with open(path, encoding="utf-8") as f:
            for line_no, line in enumerate(f, start=1):
                line = line.strip()
                if not line:
                    continue
                try:
                    sourced.append((json.loads(line), path))
                except json.JSONDecodeError as exc:
                    _fatal(f"{path}:{line_no}: jsonl 파싱 실패: {exc}")
    if not sourced:
        _fatal("읽은 실측 행이 0개입니다")
    sourced, superseded = supersede_error_rows(sourced)
    if superseded:
        print(f"results_io: superseded_error_rows={superseded} (재측정 행이 있는 실패 행을 분석에서 제외했습니다 — 원본 파일은 그대로, 16 §2.3)")
    rows = [row for row, _ in sourced]
    if not rows:
        _fatal("읽은 실측 행이 0개입니다")

    if not include_aux_rows:
        rows, aux_rows = split_aux_rows(rows)
        if aux_rows:
            kinds = {
                "oom": sum(1 for r in aux_rows if r.get("status") == "oom"),
                "skipped_oom": sum(1 for r in aux_rows if r.get("status") == "skipped_oom"),
                "sustained_fallback": sum(1 for r in aux_rows if r.get("row_kind") == "sustained_fallback"),
            }
            print(
                f"results_io: v7 보조 행 {len(aux_rows)}개를 집계에서 제외했습니다 {kinds} "
                "(oom·skipped_oom·sustained_fallback — 14-B 가 따로 다룬다)",
                file=sys.stderr,
            )
        if not rows:
            _fatal("보조 행(oom·skipped_oom·sustained_fallback)을 빼고 나니 읽은 실측 행이 0개입니다")

    # 09 §5 — v2(schema_version<3) ok 행은 latency_*/throughput_rps_single이 GPU event
    # 기준(wall이 아님)이다. 거부하지 않고 경고 + 행에 태그만 남긴다 (합성 픽스처가 v2다).
    legacy_count = 0
    for row in rows:
        if row.get("status") == "ok" and (row.get("schema_version") or 0) < 3:
            row.setdefault("warnings", [])
            if not any("legacy_single_definition" in w for w in row["warnings"]):
                row["warnings"].append(
                    "legacy_single_definition: schema_version<3 — latency_*/throughput_rps_single "
                    "은 GPU event(e0->e3) 기준이지 wall 기준이 아니다 (09 정정 이전 행)"
                )
            legacy_count += 1
    if legacy_count:
        print(
            f"results_io: 경고 — schema_version<3 인 ok 행 {legacy_count}개에 "
            "'legacy_single_definition' 경고를 붙였습니다 (09 §5)",
            file=sys.stderr,
        )
    return rows


# --------------------------------------------------------------------------
# 반복 집계 (10 §5.2) — dedupe_latest* 의 이름과 반환 형식은 그대로다 (analyze/calibrate가 수정 없이 받는다).
# --------------------------------------------------------------------------

# 반복 값의 중앙값을 취하는 필드. 비율(pipelining_gain 등)은 중앙값끼리 다시 계산한다.
_MEDIAN_FIELDS = (
    "throughput_rps_single",
    "throughput_rps_burst",
    "throughput_rps_steady",
    "throughput_rps_burst_cold",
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
)
_SPREAD_FIELDS = {
    "single": "throughput_rps_single",
    "burst": "throughput_rps_burst",
    "steady": "throughput_rps_steady",
    "burst_cold": "throughput_rps_burst_cold",
}


def _median(values: list[float]) -> float | None:
    vals = sorted(v for v in values if isinstance(v, (int, float)) and v == v)
    if not vals:
        return None
    mid = len(vals) // 2
    return float(vals[mid]) if len(vals) % 2 else (vals[mid - 1] + vals[mid]) / 2.0


def _ratio(num: float | None, den: float | None) -> float | None:
    if num is None or den is None or den == 0:
        return None
    return num / den


def _repeat_sort_key(r: dict[str, Any]) -> tuple:
    return (r.get("repeat_index") if r.get("repeat_index") is not None else 0, r.get("measured_at") or "")


# 11 §10 — compare·calibrate 리포트 맨 위에 고정 출력하는 정의 문구.
DEFINITION_LINES = (
    "처리량 정의: 초당 처리 건수(rps) = batch ÷ 1회 forward 벽시계 시간 (H2D·D2H 포함).",
    "한 건 = 입력 1개 (이미지 1장 / 128토큰 문장 1개 / 오디오 2초). 토큰/초가 아니며, 디코딩(generate)은 포함하지 않는다.",
    "오차율 = |예측 − 실측| ÷ 실측. 실측 = 평형 지속 처리량 C (thermal_mode=warm, 평형 판정 통과).",
    "오차율은 예측기 출력과 실제 인스턴스 실측의 차이이며, 예측기 내부 ML 모델의 학습 오차가 아니다.",
)


_REPEAT_CV_WARN = 0.05  # 11 §6.2 — v4 같은 장비 반복 차이 2~5% 의 상한에서 정한 임의값


def repeat_stats(values: list[float | None]) -> dict[str, Any] | None:
    """반복 값들의 {n, mean, std, cv, min, max, median}. std 는 표본표준편차(n-1), n=1 이면 std·cv 는 None (11 §6.2)."""
    vals = [float(v) for v in values if isinstance(v, (int, float)) and v == v]
    if not vals:
        return None
    n = len(vals)
    mean = sum(vals) / n
    std = (sum((v - mean) ** 2 for v in vals) / (n - 1)) ** 0.5 if n > 1 else None
    return {
        "n": n,
        "mean": mean,
        "std": std,
        "cv": (std / mean) if std is not None and mean else None,
        "min": min(vals),
        "max": max(vals),
        "median": _median(vals),
    }


def steady_stats(row: dict[str, Any]) -> dict[str, Any] | None:
    """행의 C 통계. 집계 행이면 repeat_stats.steady, 집계되지 않은 행이면 n=1 짜리를 만든다."""
    st = (row.get("repeat_stats") or {}).get("steady")
    if st is not None:
        return st
    return repeat_stats([row.get("throughput_rps_steady")])


def env_fingerprint(row: dict[str, Any]) -> dict[str, Any]:
    """11 §5.4 — 읽을 때 계산한다(행에 쓰지 않는다). 없는 항목은 'None' 문자열로 넣어 해시하므로 v4 행에도 계산된다.

    software_fp : 소프트웨어 스택 지문 (같으면 같은 스택에서 잰 것)
    hardware_id : GPU 개체 id (gpu_uuid, 없으면 None)
    platform    : ec2_ami_id 또는 'colab' 또는 None
    """
    env = row.get("env") or {}
    keys = (
        "python_version", "torch_version", "cuda_version", "cudnn_version",
        "transformers_version", "numpy_version", "driver_version",
    )
    material = "|".join(f"{k}={env.get(k)}" for k in keys)
    target = str(row.get("target_instance") or env.get("instance_type") or "")
    platform_id = env.get("ec2_ami_id") or ("colab" if target.startswith("colab") else None)
    return {
        "software_fp": hashlib.sha1(material.encode("utf-8")).hexdigest()[:10],
        "hardware_id": env.get("gpu_uuid"),
        "platform": platform_id,
    }


def aggregate_repeats(run_rows: list[dict[str, Any]]) -> dict[str, Any]:
    """같은 조인 키·같은 run_id 의 반복 행들을 집계 행 하나로 합친다 (10 §5.2).

    M3 — 퍼짐이 크다고 반복을 빼지 않는다. 퍼짐은 repeat_spread 에 그대로 남는다 (10 트랩 D).
    """
    rows = sorted(run_rows, key=_repeat_sort_key)
    if len(rows) == 1:
        return rows[0]

    ok_rows = [r for r in rows if r.get("status") == "ok"]
    if not ok_rows:
        return rows[-1]  # ok가 0개면 마지막 반복 행을 그대로

    agg = dict(ok_rows[0])  # 그 외 필드(sustained_windows, cold_window, env 포함)는 첫 ok 반복의 값
    for key in _MEDIAN_FIELDS:
        agg[key] = _median([r.get(key) for r in ok_rows])

    # 중앙값끼리 다시 계산 — C = A x (B/A) x (C/B) 가 집계 행에서도 정확히 성립하게 (반복별 비율의 중앙값이 아니다)
    agg["pipelining_gain"] = _ratio(agg["throughput_rps_burst"], agg["throughput_rps_single"])
    agg["throttle_ratio"] = _ratio(agg["throughput_rps_steady"], agg["throughput_rps_burst"])
    agg["throttle_ratio_cold"] = _ratio(agg["throughput_rps_steady"], agg["throughput_rps_burst_cold"])

    agg["repeat_count"] = len(ok_rows)
    # 11 §6.2 — 대표값은 중앙값 그대로(D7), 옆에 n/평균/표준편차/CV 를 남긴다. repeat_spread 도 유지한다.
    agg["repeat_stats"] = {
        name: repeat_stats([r.get(field) for r in ok_rows]) for name, field in _SPREAD_FIELDS.items()
    }
    spread: dict[str, float | None] = {}
    for name, field in _SPREAD_FIELDS.items():
        vals = [r.get(field) for r in ok_rows if r.get(field) is not None]
        med = _median(vals)
        spread[name] = (max(vals) - min(vals)) / med if len(vals) >= 2 and med else None
    agg["repeat_spread"] = spread
    agg["repeat_rows"] = [
        {
            "repeat_index": r.get("repeat_index"),
            "condition_index": r.get("condition_index"),
            "status": r.get("status"),
            "measured_at": r.get("measured_at"),
        }
        for r in rows
    ]

    # 평형 판정(11 §4)은 반복 전부가 통과해야 통과다. 판정 정보가 없는 반복(v4 이하)이 섞이면 None.
    checks = [r.get("steady_check") for r in ok_rows]
    if any(c is not None for c in checks):
        passes = [None if c is None else c.get("passed") for c in checks]
        first = next(c for c in checks if c is not None)
        agg["steady_check"] = {
            **first,
            "passed": (
                all(p is True for p in passes)
                if all(p is not None for p in passes)
                else (False if any(p is False for p in passes) else None)
            ),
            "n_checked": len(passes),
            "n_passed": sum(1 for p in passes if p is True),
            "extensions": sum((c or {}).get("extensions") or 0 for c in checks),
        }

    merged: list[str] = []
    for r in ok_rows:
        for w in r.get("warnings") or []:
            if w not in merged:
                merged.append(w)
    if len(ok_rows) != len(rows):
        merged.append("partial_repeats")
    steady_cv = (agg["repeat_stats"].get("steady") or {}).get("cv")
    if steady_cv is not None and steady_cv > _REPEAT_CV_WARN:
        merged.append("repeat_cv_high")
    agg["warnings"] = merged
    return agg


def _group_runs(rows: list[dict[str, Any]]) -> list[tuple[tuple, list[dict[str, Any]]]]:
    """조인 키 -> run 들. run_id 가 없는 행(v3 이하)은 행마다 별도 run 으로 본다 (10 §5.2-1)."""
    by_key: dict[tuple, dict[Any, list[dict[str, Any]]]] = {}
    for idx, r in enumerate(rows):
        run_key = r.get("run_id") or ("__row__", idx)
        by_key.setdefault(join_key(r), {}).setdefault(run_key, []).append(r)
    return [(k, list(runs.values())) for k, runs in by_key.items()]


def dedupe_latest(rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], int]:
    """같은 run 의 반복은 집계 행 하나로 합치고(버린 것으로 세지 않는다), 서로 다른 run 이 같은 조인 키면
    measured_at 이 가장 최근인 run 하나만 남긴다 (03 트랩 F). (남은 행, 버린 run 개수)."""
    deduped, dropped = dedupe_latest_detailed(rows)
    return deduped, len(dropped)


def dedupe_latest_detailed(rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """dedupe_latest 와 같은 규칙이지만 버려진 run 을 돌려준다(run 하나당 집계 행 하나) — 07이 타깃별로
    duplicate 개수를 다시 세려면(§11 E3) 버려진 행이 어느 타깃 것인지 알아야 한다.
    run_id 가 없거나 반복이 1개면 예전과 완전히 같은 결과다."""
    deduped: list[dict[str, Any]] = []
    dropped: list[dict[str, Any]] = []
    for _, runs in _group_runs(rows):
        aggregated = [aggregate_repeats(run) for run in runs]
        if len(aggregated) > 1:
            # 정렬 키는 run 안에서 가장 최근 measured_at. (집계 행의 measured_at 은 첫 ok 반복의 값이라 쓰지 않는다)
            keyed = sorted(
                zip(aggregated, runs),
                key=lambda pair: max((r.get("measured_at") or "") for r in pair[1]),
            )
            aggregated = [agg for agg, _ in keyed]
            dropped.extend(aggregated[:-1])
        deduped.append(aggregated[-1])
    return deduped, dropped


def load_predictions(paths: list[Path], *, allow_synthetic: bool) -> dict[str, dict[tuple, dict[str, Any]]]:
    """04가 저장한 형식만 읽는다: {"target":..., "entries":[{model, workload_type,
    batch_size, params, prediction}]}. status가 "ok"가 아닌 항목도 그대로 담아 돌려준다 —
    제외·집계(트랩 E)는 호출자(compare.py/calibrate.py)의 몫이다."""
    check_synthetic_guard(paths, allow_synthetic)
    by_target: dict[str, dict[tuple, dict[str, Any]]] = defaultdict(dict)
    for path in paths:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        target = data.get("target")
        for entry in data.get("entries", []):
            key = (
                entry.get("model"),
                entry.get("workload_type"),
                entry.get("batch_size"),
                params_key(entry.get("params")),
            )
            by_target[target][key] = entry.get("prediction") or {}
    return dict(by_target)
