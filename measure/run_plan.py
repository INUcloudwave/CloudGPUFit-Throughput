"""카탈로그를 읽어 현재 인스턴스에서 잴 모델을 한 번에 돌리는 러너 (명령서 08 §5.2).

`run_measure.py` 를 **서브프로세스로** 부른다 — 한 모델이 CUDA 상태를 망가뜨려도
다음 모델이 깨끗하게 시작해야 한다 (import해서 같은 프로세스로 부르지 않는다).
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

from common import catalog as catalog_module
from measure import harness
from measure import workloads  # noqa: F401  (워크로드 등록 부작용 — mode 별 등록 확인에 쓴다)
from measure.workloads import registry as registry_module

_REPO_ROOT = Path(__file__).resolve().parents[1]  # measure/ 의 상위 = 저장소 루트


def _fatal(message: str) -> None:
    print(f"run_plan.py: {message}", file=sys.stderr)
    sys.exit(1)


def _slugify_model_id(model_id: str, params: dict[str, Any] | None = None) -> str:
    """06의 슬러그 규칙과 같은 함수를 쓴다 (§5.2) — model_id의 '/'만 '--'로 바꾼다.

    2026-11-09: params 가 있으면(param_grid 로 펼친 항목) ``__seq_len-512`` 처럼 붙인다 — 입력 길이별 결과가
    한 파일에 섞이지 않게. params 가 비어 있으면 예전 이름 그대로다.
    """
    return catalog_module.run_slug(model_id, params)


def _run_label(model_id: str, params: dict[str, Any] | None) -> str:
    if not params:
        return model_id
    return model_id + " [" + ", ".join(f"{k}={params[k]}" for k in sorted(params)) + "]"


def _count_new_rows(path: str, offset: int) -> dict[str, int]:
    """이번 서브프로세스가 jsonl 에 덧붙인 행의 상태별 개수 (offset 바이트 뒤부터)."""
    counts = {"ok": 0, "oom": 0, "skipped_oom": 0, "sustained_fallback": 0}
    try:
        with open(path, "rb") as f:
            f.seek(offset)
            data = f.read().decode("utf-8", errors="replace")
    except OSError:
        return counts
    for line in data.splitlines():
        try:
            row = json.loads(line)
        except ValueError:
            continue
        status = row.get("status")
        if row.get("row_kind") == "sustained_fallback":
            counts["sustained_fallback"] += 1
        elif status in counts:
            counts[status] += 1
    return counts


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="카탈로그 기반 배치 실행 러너")
    p.add_argument(
        "--roles",
        default=None,
        help="콤마 구분 role 목록 (calibration,holdout,coverage,reuse_check,code_only,predictor_check,sweep). --only와 함께 못 쓴다",
    )
    p.add_argument("--only", default=None, help="이 모델 id 하나만 실행 (role 필터를 건너뛴다)")
    p.add_argument(
        "--only-params",
        default=None,
        help="16 — 펼친 params 가 모든 키=값을 만족하는 실행만 남긴다. 형식: max_new_tokens=512,seq_len=512. "
        "--only·--batch-sizes 와 함께 쓸 수 있다. 맞는 실행이 0개면 에러",
    )
    p.add_argument("--dry-run", action="store_true", help="GPU 없이 spec만 확인한다")
    p.add_argument("--force", action="store_true", help="현재 인스턴스가 카탈로그에 measure:true로 없어도 진행")
    p.add_argument("--catalog", default=str(catalog_module._DEFAULT_CATALOG_PATH))
    p.add_argument("--prices", default=None, help="비용 추정에 쓸 가격 파일 (06과 같은 형식)")
    p.add_argument("--out-dir", default="results")
    p.add_argument("--instance-type", default=None, help="probe_environment() 실패 시 수동 지정")
    p.add_argument("--iters", type=int, default=50)
    p.add_argument("--warmup", type=int, default=20)
    p.add_argument(
        "--warmup-rest",
        type=int,
        default=None,
        help="15 — 실행(run_measure 프로세스)마다 첫 조건만 --warmup 횟수, 같은 실행의 나머지 조건은 이 횟수. 기본(None)이면 run_measure 에 넘기지 않는다(모든 조건이 --warmup)",
    )
    p.add_argument(
        "--sustained-duration",
        type=float,
        default=None,
        help="C(지속) 측정 길이(초). 생략하면 모드별 기본값(forward 60, generate 120)을 run_measure 가 정한다 (14-A §2.2)",
    )
    p.add_argument(
        "--sustained-policy",
        choices=("all", "representative"),
        default="all",
        help="all(기본, 1라운드와 같음): 모든 조건에서 C 를 잰다. representative(14-A §4.4): 카탈로그 sustained_at 의 대표 params 조합 실행에만 "
        "--sustained-at batch=N 을 넘기고 나머지 실행에는 --no-sustained 를 넘긴다. 이때 한 모델의 첫 실행만 예열하고 "
        "뒤 실행은 --burn-in-shared 로 예열을 건너뛴다 (예열 모델당 1회, D-14b)",
    )
    p.add_argument("--sustained-window", type=float, default=5.0)
    p.add_argument("--sustained-warmup", type=float, default=10.0)
    p.add_argument("--batch-sizes", default=None, help="생략하면 카탈로그의 batch_sizes")
    # 10 — run_measure로 그대로 넘기는 프로토콜 인자들 (기본값은 run_measure와 같다)
    p.add_argument("--repeats", type=int, default=3)  # 11 §6.1 — 표준편차를 내려면 최소 3
    p.add_argument("--batch-order", choices=("asc", "desc"), default="asc")
    p.add_argument(
        "--single-warmup-s",
        type=float,
        default=5.0,
        help="이미지(forward) 실행의 시간 기반 웜업(초). generate 실행에는 항상 0 을 넘긴다 — 모델당 예열이 대신한다 (14-A §4.1)",
    )
    p.add_argument("--cold-window-s", type=float, default=5.0)
    p.add_argument("--cooldown-max-wait-s", type=float, default=120.0)
    # 11 §9 — 열 모드·예열·평형 판정·환경 고정
    p.add_argument("--thermal-mode", choices=("warm", "cold"), default="warm")
    p.add_argument(
        "--thermal-guard-c",
        type=float,
        default=None,
        help="run_measure 의 --thermal-guard-c 를 그대로 넘긴다(13 §2.3). 기본 None = 지금과 같음",
    )
    p.add_argument("--burn-in-min-s", type=float, default=60.0)
    p.add_argument("--burn-in-max-s", type=float, default=600.0)
    p.add_argument("--no-burn-in", action="store_true")
    p.add_argument("--sustained-max-s", type=float, default=240.0)
    p.add_argument("--no-steady-check", action="store_true")
    p.add_argument("--strict-env", action="store_true")
    p.add_argument(
        "--cooldown-target-c",
        type=float,
        default=None,
        help="cold 모드에서 대기 온도 측정 대신 쿨다운 목표를 직접 지정한다(대기 온도가 높은 Colab 등). target_source='cli'",
    )
    return p.parse_args(argv)


def _select_models(catalog: dict[str, Any], roles: list[str] | None, only: str | None) -> list[dict[str, Any]]:
    if only:
        selected = [m for m in catalog["models"] if m["id"] == only]
        if not selected:
            _fatal(f"--only={only!r} 가 카탈로그에 없습니다")
        return selected
    if not roles:
        _fatal("--roles 또는 --only 중 하나는 있어야 합니다")
    return [m for m in catalog["models"] if m["role"] in roles]


def _coerce_like(text: str, sample: Any) -> Any:
    """16 §2.2 — 명령줄 문자열을 카탈로그 값의 타입으로 바꾼다 (문자열 비교가 아니라 값 비교). 못 바꾸면 ValueError."""
    if isinstance(sample, bool):  # bool 은 int 의 하위 타입이라 먼저 본다
        lowered = text.strip().lower()
        if lowered in ("true", "1"):
            return True
        if lowered in ("false", "0"):
            return False
        raise ValueError(f"bool 이 아닙니다: {text!r}")
    if isinstance(sample, int):
        return int(text)
    if isinstance(sample, float):
        return float(text)
    return text


def parse_only_params(spec: str) -> list[tuple[str, str]]:
    """`k=v,k=v` → [(k, v), ...] (문자열 그대로). 형식이 틀리거나 같은 키가 두 번이면 에러."""
    pairs: list[tuple[str, str]] = []
    for item in spec.split(","):
        item = item.strip()
        if not item:
            continue
        if "=" not in item:
            _fatal(f"--only-params 항목 {item!r} 의 형식이 '키=값' 이 아닙니다")
        key, _, value = item.partition("=")
        key, value = key.strip(), value.strip()
        if not key or not value:
            _fatal(f"--only-params 항목 {item!r} 의 키 또는 값이 비어 있습니다")
        if any(k == key for k, _ in pairs):
            _fatal(f"--only-params 에 키 {key!r} 가 두 번 나옵니다")
        pairs.append((key, value))
    if not pairs:
        _fatal("--only-params 가 비어 있습니다")
    return pairs


def filter_by_params(runs: list[dict[str, Any]], spec: str) -> list[dict[str, Any]]:
    """16 §2.2 — 펼친 실행 중 모든 키=값을 만족하는 것만 남긴다. 값은 카탈로그 값 타입으로 비교한다.
    어느 실행에도 없는 키, 타입으로 못 바꾸는 값, 맞는 실행 0개는 에러."""
    wanted: list[tuple[str, Any]] = []
    for key, text in parse_only_params(spec):
        samples = [m["params"][key] for m in runs if key in (m.get("params") or {})]
        if not samples:
            _fatal(f"--only-params 의 키 {key!r} 를 가진 실행이 없습니다 (선택된 실행의 params 키: "
                   f"{sorted({k for m in runs for k in (m.get('params') or {})})})")
        try:
            value = _coerce_like(text, samples[0])
        except ValueError as exc:
            _fatal(f"--only-params {key}={text!r} 를 카탈로그 값 타입({type(samples[0]).__name__})으로 읽지 못했습니다: {exc}")
        wanted.append((key, value))
    kept = [m for m in runs if all(k in (m.get("params") or {}) and m["params"][k] == v for k, v in wanted)]
    if not kept:
        shown = ",".join(f"{k}={v}" for k, v in wanted)
        _fatal(f"--only-params {shown} 에 맞는 실행이 0개입니다")
    return kept


def main(argv: list[str] | None = None) -> None:
    args = _parse_args(argv)
    catalog = catalog_module.load_catalog(args.catalog)

    if not args.dry_run:
        import torch  # noqa: PLC0415 — harness 가 이미 import 한다

        if not torch.cuda.is_available():
            _fatal("CUDA GPU가 없습니다 (torch.cuda.is_available()=False) — --dry-run 이 아니면 측정할 수 없습니다")

    env = harness.probe_environment()
    instance_type = args.instance_type or env.get("instance_type")

    target_entry = next((t for t in catalog["targets"] if t["instance"] == instance_type), None)
    if not args.dry_run and (target_entry is None or not target_entry.get("measure")):
        if not args.force:
            _fatal(
                f"현재 인스턴스({instance_type!r})가 카탈로그에 measure:true로 등록돼 있지 않습니다. "
                "--force로 무시하거나 --instance-type으로 지정하세요."
            )
        print(
            f"경고: {instance_type!r} 이 카탈로그에 measure:true가 아니지만 --force로 진행합니다.",
            file=sys.stderr,
        )

    roles = [r.strip() for r in args.roles.split(",") if r.strip()] if args.roles else None
    # 14-A §4.4 — 모델별로 대표 조건이 들어 있는 params 조합부터, 나머지는 입력·출력 오름차순. sustained_at 이 없으면 펼친 순서 그대로다.
    selected = catalog_module.expand_with_order(_select_models(catalog, roles, args.only))
    if args.only_params:
        selected = filter_by_params(selected, args.only_params)  # 16 §2.2 — 순서(대표 조합 먼저)는 그대로 둔다

    registry_status = catalog_module.registry_status(catalog)

    def _registered(m: dict[str, Any]) -> bool:
        if registry_status.get(m["workload_type"]) != "registered":
            return False
        return registry_module.get(m["workload_type"], catalog_module.model_mode(m)) is not None

    to_run = [m for m in selected if _registered(m)]
    skipped = [m for m in selected if not _registered(m)]

    if skipped:
        print("건너뜀 (workload_type 미등록):")
        for m in skipped:
            print(f"  - {_run_label(m['id'], m.get('params'))} ({m['workload_type']}): {registry_status.get(m['workload_type'])}")

    if not to_run:
        print("실행할 모델이 없습니다 — 등록된 workload_type을 가진 모델이 선택 범위에 없습니다.")
        return

    batch_sizes_str = args.batch_sizes or ",".join(str(b) for b in catalog.get("batch_sizes", []))
    n_batches = len(batch_sizes_str.split(","))
    # 10 §11 — 조건당 쿨다운(평균 60초 가정) + 예열·B_cold + A + 지속. 쿨다운 평균은 Colab 실측으로 다시 추정한다.
    warm = args.thermal_mode == "warm"
    est_duration = args.sustained_duration if args.sustained_duration is not None else 60.0  # 추정용 — 실행 인자는 아래에서 따로 정한다
    n_generate_runs = sum(1 for m in to_run if catalog_module.model_mode(m) == "generate")
    if n_generate_runs:
        print(
            f"참고: generate 실행 {n_generate_runs}개 포함 — 호출 1회가 수 초~수 분이라 아래 예상 소요는 forward 기준이다. "
            "generate 의 소요는 §8 시험 측정(g6, Qwen)으로 다시 추정한다."
        )
    if warm:
        # 11 §9 — 예열(첫 모델 240초 + 이후 모델 60초) + 조건당(빌드 15 + A 8 + 웜업 + 지속 60~240). 연장 가능성을 범위로.
        fixed = 15.0 + 3.0 + 8.0 + args.single_warmup_s + args.sustained_warmup
        longest = est_duration if args.no_steady_check else max(est_duration, args.sustained_max_s)
        burn_lo = 60.0 * len(to_run)
        burn_hi = 240.0 + 60.0 * (len(to_run) - 1)
        n_cond = len(to_run) * n_batches * args.repeats
        lo_min = (burn_lo + n_cond * (fixed + est_duration)) / 60.0
        hi_min = (burn_hi + n_cond * (fixed + longest)) / 60.0
        total_min = (lo_min + hi_min) / 2.0
        per_model_min = total_min / len(to_run)
        estimate_text = (
            f"예상 소요: 약 {lo_min:.0f}~{hi_min:.0f}분 (warm 모드, 모델 {len(to_run)}개 × 배치 {n_batches}개 × 반복 {args.repeats}; "
            "예열 첫 모델 60~240초·이후 60초 근처 + 조건당 빌드·A·웜업·지속 측정, 평형 판정 연장 범위)"
        )
    else:
        per_condition_s = (
            60.0 + 3.0 + args.cold_window_s + args.single_warmup_s + 3.0
            + est_duration + args.sustained_warmup
        )
        per_model_min = n_batches * args.repeats * per_condition_s / 60.0
        total_min = len(to_run) * per_model_min
        estimate_text = (
            f"예상 소요: 약 {total_min:.0f}분 (cold 모드, 모델 {len(to_run)}개 × 배치 {n_batches}개 × 반복 {args.repeats} × "
            f"조건당 약 {per_condition_s:.0f}초 = {per_model_min:.0f}분/모델, 쿨다운 평균 60초 가정)"
        )

    prices = {}
    if args.prices:
        with open(args.prices, encoding="utf-8") as f:
            prices = json.load(f)
    price_entry = prices.get(instance_type) if instance_type else None
    cost_note = ""
    if price_entry and not args.dry_run:
        usd_per_hour = float(price_entry.get("usd_per_hour", 0))
        cost_note = f", 약 ${(total_min / 60.0) * usd_per_hour:.2f}"

    print(estimate_text + cost_note)
    if args.warmup_rest is not None:
        # 15 §2.3 — 워밍업을 나눈 효과: 실행 하나(= 배치 × 반복 조건)의 호출 수. 시간으로 바꾸지 않는다(호출 시간은 모델마다 다르다).
        n_cond_run = n_batches * args.repeats
        before = n_cond_run * (args.warmup + args.iters)
        after = (args.warmup + args.iters) + (n_cond_run - 1) * (args.warmup_rest + args.iters)
        print(
            f"워밍업 분할 (--warmup {args.warmup} --warmup-rest {args.warmup_rest}): 실행 하나 = 조건 {n_cond_run}개, "
            f"측정 호출 {before}회 → {after}회 ({(after - before) / before * 100:+.0f}%). 위 예상 소요 시간에는 워밍업 호출 수가 들어 있지 않다 — 이 줄이 변화량이다."
        )
    if args.dry_run:
        print("--dry-run — GPU를 켜기 전에 노트북에서 spec만 확인한다 (§5.2).")

    out_root = Path(args.out_dir) / (instance_type or "unknown-instance")
    if not args.dry_run:
        out_root.mkdir(parents=True, exist_ok=True)

    # 10 §2.2 — 대기 온도 T_idle 은 여기서 한 번만 잰다(첫 모델 로드 전, GPU에 아무것도 올리기 전).
    # 모델마다 run_measure가 재면 두 번째 모델부터는 앞 모델의 열이 남은 상태가 "대기 온도"가 된다.
    cooldown_args: list[str] = []
    if warm:
        pass  # warm 모드에는 쿨다운이 없다 — 대기 온도 측정·쿨다운 인자 전달을 건너뛴다 (11 §9, F9)
    elif args.cooldown_target_c is not None:
        cooldown_args = ["--cooldown-target-c", str(args.cooldown_target_c), "--cooldown-source", "cli"]
    elif not args.dry_run:
        idle_c = harness.measure_idle_temp()
        if idle_c is None:
            print("경고: GPU 온도를 읽지 못해 쿨다운 목표를 정하지 못했습니다 — run_measure가 각자 처리합니다", file=sys.stderr)
        else:
            target_c = idle_c + harness.COOLDOWN_DELTA_C
            print(f"대기 온도 T_idle={idle_c}C → 쿨다운 목표 {target_c}C (모든 모델 공통)")
            cooldown_args = [
                "--cooldown-target-c", str(target_c),
                "--idle-temp-c", str(idle_c),
                "--cooldown-source", "run_plan",
            ]

    failures: list[str] = []
    oom_counts = {"ok": 0, "oom": 0, "skipped_oom": 0, "sustained_fallback": 0}
    oom_runs: list[str] = []
    previous_model_id: str | None = None
    for i, m in enumerate(to_run, start=1):
        model_id = m["id"]
        params = m.get("params") or {}
        param_args = [item for k, v in params.items() for item in ("--param", f"{k}={v}")]
        mode = catalog_module.model_mode(m)
        representative = args.sustained_policy == "representative"
        first_run_of_model = model_id != previous_model_id
        previous_model_id = model_id

        slug = _slugify_model_id(model_id, params)
        if args.dry_run:
            out_path = f"/tmp/run_plan_dry_{slug}.jsonl"
        else:
            out_path = str(out_root / f"{slug}.jsonl")

        cmd = [
            sys.executable,
            "-m",
            "measure.run_measure",
            "--model",
            model_id,
            "--batch-sizes",
            batch_sizes_str,
            "--iters",
            str(args.iters),
            "--warmup",
            str(args.warmup),
            "--mode",
            mode,
            "--sustained-window",
            str(args.sustained_window),
            "--sustained-warmup",
            str(args.sustained_warmup),
            "--repeats",
            str(args.repeats),
            "--batch-order",
            args.batch_order,
            "--single-warmup-s",
            # 14-A §4.1 — generate 는 시간 기반 웜업을 생략한다(모델당 예열 + 조건당 워밍업 3회가 대신). 이미지는 인자 그대로.
            "0" if mode == "generate" else str(args.single_warmup_s),
            "--cold-window-s",
            str(args.cold_window_s),
            "--cooldown-max-wait-s",
            str(args.cooldown_max_wait_s),
            "--thermal-mode",
            args.thermal_mode,
            "--burn-in-min-s",
            str(args.burn_in_min_s),
            "--burn-in-max-s",
            str(args.burn_in_max_s),
            "--sustained-max-s",
            str(args.sustained_max_s),
            *cooldown_args,
            "--out",
            out_path,
            *param_args,
        ]
        for flag, enabled in (
            ("--no-burn-in", args.no_burn_in),
            ("--no-steady-check", args.no_steady_check),
            ("--strict-env", args.strict_env),
            ("--dry-run", args.dry_run),
        ):
            if enabled:
                cmd.append(flag)
        if args.warmup_rest is not None:
            cmd += ["--warmup-rest", str(args.warmup_rest)]  # 15 — None 이면 넘기지 않는다(명령 줄이 1라운드와 같다)
        if args.instance_type:
            cmd += ["--instance-type", args.instance_type]
        if args.thermal_guard_c is not None:
            cmd += ["--thermal-guard-c", str(args.thermal_guard_c)]
        # 지속 측정 길이: 명시했으면 그 값, 아니면 run_measure 가 모드별 기본값(forward 60, generate 120)을 정한다.
        if args.sustained_duration is not None:
            cmd += ["--sustained-duration", str(args.sustained_duration)]
        if representative:
            # 14-A §4.4 — 대표 params 조합 실행에만 --sustained-at, 나머지 실행에는 --no-sustained.
            # 대표 조합은 expand_with_order 가 모델마다 맨 앞에 둔다.
            rep_params = catalog_module.sustained_at_for_params(m, params)
            at = m.get("sustained_at") or {}
            if rep_params is not None and "batch_size" in at:
                cmd += ["--sustained-at", f"batch={at['batch_size']}"]
            else:
                cmd.append("--no-sustained")
            if not first_run_of_model:
                cmd.append("--burn-in-shared")  # 예열은 모델당 1회 (D-14b) — 모델의 첫(=대표) 실행이 이미 데웠다

        print(f"[{i}/{len(to_run)}] $ {' '.join(cmd)}")
        # 서브프로세스로 부른다 — import해서 같은 프로세스로 부르면 한 모델의 CUDA 상태
        # 오염이 다음 모델로 전파된다 (§5.2).
        offset = Path(out_path).stat().st_size if Path(out_path).exists() else 0
        result = subprocess.run(cmd, cwd=_REPO_ROOT)
        run_counts = _count_new_rows(out_path, offset)
        for key, n in run_counts.items():
            oom_counts[key] += n
        if run_counts["oom"] or run_counts["skipped_oom"]:
            oom_runs.append(f"{_run_label(model_id, params)} (oom {run_counts['oom']}, skipped {run_counts['skipped_oom']})")
        if result.returncode != 0:
            failures.append(_run_label(model_id, params))
            print(
                f"경고: {_run_label(model_id, params)} 실행이 실패했습니다 (exit={result.returncode}) — 다음 모델로 계속",
                file=sys.stderr,
            )

    # 14-A §5.2 — OOM 은 실패가 아니라 결과다. 마지막 요약에 개수를 낸다.
    print(
        f"요약: ok 행 {oom_counts['ok']}개, OOM {oom_counts['oom']}개, skipped_oom {oom_counts['skipped_oom']}개, "
        f"sustained_fallback {oom_counts['sustained_fallback']}개"
    )
    for label in oom_runs:
        print(f"  OOM 발생 실행: {label}")
    if failures:
        print(f"완료 (실패 {len(failures)}개): {failures}")
    else:
        print("완료: 전부 성공")


if __name__ == "__main__":
    main()
