"""모델·타깃 카탈로그 로더 + 검증 (명령서 08 §3).

`orchestrator/` 를 import하지 않는다 (D4와 같은 규율). `_PRODUCT_SUPPORTED_TYPES` 는
`orchestrator/runtime_adapter.py` 의 `SUPPORTED_WORKLOAD_TYPES` (12 이전 이름: `_SUPPORTED_CLOUDGPUFIT_TYPES`) 를 그대로 베껴 적은
값이다 — 원본이 바뀌면 `models.json` 의 `workload_types.*.product_supported` 를 손으로 맞춘다.

`--check` 는 네트워크를 쓰지 않는다. HF config 대조는 `run_measure.py --dry-run` 의 일이다.
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path
from typing import Any

_DEFAULT_CATALOG_PATH = Path(__file__).resolve().parents[1] / "models.json"  # 저장소 루트
_VALID_ROLES = {"calibration", "holdout", "coverage", "reuse_check", "code_only", "predictor_check", "sweep"}
# sweep (14-A, 2라운드): GPU 7종 × 모델 13종 × 입출력 격자 실측. predictor_check 와 같은 취급이다 — 보정·holdout 분리
# 규칙 4(제품 경로에 적용할 계수)에서 빠지고 calibrate 의 k 풀에도 들어가지 않는다.
_VALID_MODES = {"forward", "generate"}
_GENERATE_WORKLOAD_TYPES = {"decoder_llm", "text_encdec"}  # 14-A §2.4 — generate 는 이 둘만
# predictor_check (2026-11-09): 제품이 아직 받지 않는 타입(product_supported=false)이라도 **실측해서 예측기와
# 직접 대조**한다. 제품 경로에 적용할 계수를 뽑는 게 아니라 "제품에서 열어도 되는가"의 근거를 만드는 역할이라
# 규칙 4(계수 적용처 없음)에서 빠지고, calibrate 의 k 풀(calibration/holdout/coverage)에도 들어가지 않는다.

# predict_eager_runtime.SUPPORTED_BATCH_SIZES 를 그대로 베껴 적음 (03/04/07과 같은 규율).
# models.json 이 이 값을 읽어가지는 않는다 — run_measure.py 는 카탈로그 없이도 단독으로
# 돌아야 하므로(§3.2), 두 값이 달라지면 여기서 경고만 한다.
_RUN_MEASURE_BATCH_SIZES = {1, 8, 16, 32, 64, 128}


def load_catalog(path: str | Path = _DEFAULT_CATALOG_PATH) -> dict[str, Any]:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def models_by_role(catalog: dict[str, Any], role: str) -> list[dict[str, Any]]:
    return [m for m in catalog["models"] if m["role"] == role]


def model_ids_by_roles(catalog: dict[str, Any], roles: list[str]) -> list[str]:
    return [m["id"] for m in catalog["models"] if m["role"] in roles]


def expand_param_grid(models: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """`param_grid` 가 있는 모델을 조합마다 한 항목으로 펼친다 (2026-11-09, BERT 입력 길이별 측정).

    예: ``{"params": {}, "param_grid": {"seq_len": [64, 128]}}`` → params 가 ``{"seq_len": 64}`` 인 항목과
    ``{"seq_len": 128}`` 인 항목 둘. ``param_grid`` 가 없는 모델은 그대로 돌려준다(복사본).
    키 순서는 ``sorted`` 로 고정한다 — 실행 순서·파일 이름이 json 키 순서에 따라 바뀌지 않게.
    """
    expanded: list[dict[str, Any]] = []
    for m in models:
        grid = m.get("param_grid") or {}
        base_params = dict(m.get("params") or {})
        if not grid:
            entry = dict(m)
            entry["params"] = base_params
            expanded.append(entry)
            continue
        keys = sorted(grid)
        for combo in itertools.product(*(grid[k] for k in keys)):
            entry = {k: v for k, v in m.items() if k != "param_grid"}
            entry["params"] = {**base_params, **dict(zip(keys, combo))}
            expanded.append(entry)
    return expanded


def run_slug(model_id: str, params: dict[str, Any] | None) -> str:
    """결과 파일 이름. model_id 의 '/' 를 '--' 로 바꾸고(06 규칙), params 가 있으면 ``__key-value`` 를 붙인다.

    params 가 비어 있으면 예전 이름 그대로다 — 기존 결과 파일 이름은 바뀌지 않는다.
    """
    slug = model_id.replace("/", "--")
    for key in sorted(params or {}):
        slug += f"__{key}-{params[key]}"
    return slug


def model_mode(model: dict[str, Any]) -> str:
    """카탈로그 항목의 측정 모드 (14-A §2.4). 필드가 없으면 forward — 1라운드 카탈로그(models.json)와 같다."""
    return str(model.get("mode") or "forward")


def param_keys_of(model: dict[str, Any]) -> set[str]:
    """이 모델 항목이 받는 params 키 = `params` 키 ∪ `param_grid` 키."""
    return set(model.get("params") or {}) | set(model.get("param_grid") or {})


def sustained_at_for_params(model: dict[str, Any], params: dict[str, Any]) -> dict[str, Any] | None:
    """14-A §4.4 — 이 params 조합이 `sustained_at` 의 대표 조건을 **담고 있으면** (batch_size 를 뺀) 대표 params 를
    돌려준다. 담고 있지 않으면 None. `sustained_at` 이 없는 항목도 None."""
    at = model.get("sustained_at")
    if not at:
        return None
    rep = {k: v for k, v in at.items() if k != "batch_size"}
    return rep if all(params.get(k) == v for k, v in rep.items()) else None


def expand_with_order(models: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """`expand_param_grid` + 실행 순서 (14-A §4.4): 모델 순서는 유지하고, 한 모델 안에서는 **대표 조건이 들어 있는
    조합을 맨 앞**에 두고 나머지는 params 값(입력·출력) 오름차순. `sustained_at` 이 없는 모델은 펼친 순서 그대로다
    (기존 동작 — 1라운드 순서는 바뀌지 않는다)."""
    expanded = expand_param_grid(models)
    out: list[dict[str, Any]] = []
    by_model: dict[str, list[dict[str, Any]]] = {}
    order: list[str] = []
    for m in expanded:
        if m["id"] not in by_model:
            by_model[m["id"]] = []
            order.append(m["id"])
        by_model[m["id"]].append(m)
    for mid in order:
        group = by_model[mid]
        if group and group[0].get("sustained_at"):
            def key(m: dict[str, Any]) -> tuple:
                rep = sustained_at_for_params(m, m.get("params") or {}) is not None
                params = m.get("params") or {}
                return (0 if rep else 1, tuple(params[k] for k in sorted(params)))
            group = sorted(group, key=key)
        out.extend(group)
    return out


def registry_status(catalog: dict[str, Any]) -> dict[str, str]:
    """워크로드 타입별로 workloads 레지스트리에 등록돼 있는지 본다 (§3.3-6).
    미등록은 에러가 아니라 "not yet implemented" 로만 표시한다 — 05 전에는 vision_cls만 있는 게 정상이다."""
    from measure import workloads  # noqa: F401  (등록 부작용)
    from measure.workloads import registry

    return {
        wt: ("registered" if registry.get(wt) is not None else "not yet implemented")
        for wt in catalog.get("workload_types", {})
    }


def check(catalog: dict[str, Any]) -> list[str]:
    """§3.3 인수기준 1~5. 네트워크를 쓰지 않는다. 실패 사유 목록을 돌려준다(비어있으면 통과)."""
    errors: list[str] = []
    models = catalog.get("models", [])
    workload_types = catalog.get("workload_types", {})

    # 1. 모델 id 중복 없음
    ids = [m["id"] for m in models]
    dup_ids = {i for i in ids if ids.count(i) > 1}
    if dup_ids:
        errors.append(f"중복된 모델 id: {sorted(dup_ids)}")

    # 2. 모든 workload_type 이 workload_types 에 선언돼 있음
    for m in models:
        if m.get("workload_type") not in workload_types:
            errors.append(f"{m['id']}: workload_type={m.get('workload_type')!r} 이 workload_types에 없음")

    # 3. calibration 과 holdout 에 같은 id 없음 (07 K2와 같은 규칙)
    calib_ids = {m["id"] for m in models if m.get("role") == "calibration"}
    holdout_ids = {m["id"] for m in models if m.get("role") == "holdout"}
    overlap = calib_ids & holdout_ids
    if overlap:
        errors.append(f"calibration과 holdout에 같은 id: {sorted(overlap)}")

    # 5. role 값이 다섯 가지 중 하나
    for m in models:
        if m.get("role") not in _VALID_ROLES:
            errors.append(f"{m['id']}: role={m.get('role')!r} 이 유효한 값이 아님 ({sorted(_VALID_ROLES)})")

    # 6. param_grid 형식 (2026-11-09): 값은 비어 있지 않은 양의 정수 목록, params 와 키가 겹치지 않음
    for m in models:
        grid = m.get("param_grid")
        if grid is None:
            continue
        if not isinstance(grid, dict) or not grid:
            errors.append(f"{m['id']}: param_grid 는 비어 있지 않은 객체여야 함")
            continue
        overlap_keys = set(grid) & set(m.get("params") or {})
        if overlap_keys:
            errors.append(f"{m['id']}: param_grid 와 params 에 같은 키: {sorted(overlap_keys)}")
        for key, values in grid.items():
            if (
                not isinstance(values, list)
                or not values
                or any(isinstance(v, bool) or not isinstance(v, int) or v <= 0 for v in values)
                or len(set(values)) != len(values)
            ):
                errors.append(f"{m['id']}: param_grid.{key} 는 중복 없는 양의 정수 목록이어야 함 (받은 값: {values!r})")

    # 7. mode / sustained_at (14-A §2.4)
    for m in models:
        mode = m.get("mode", "forward")
        if mode not in _VALID_MODES:
            errors.append(f"{m['id']}: mode={mode!r} 이 유효한 값이 아님 ({sorted(_VALID_MODES)})")
            continue
        if mode == "generate" and m.get("workload_type") not in _GENERATE_WORKLOAD_TYPES:
            errors.append(
                f"{m['id']}: mode='generate' 는 {sorted(_GENERATE_WORKLOAD_TYPES)} 만 가능 (받은 값: {m.get('workload_type')!r})"
            )
        at = m.get("sustained_at")
        if at is None:
            continue
        if not isinstance(at, dict) or not at:
            errors.append(f"{m['id']}: sustained_at 은 비어 있지 않은 객체여야 함")
            continue
        allowed = param_keys_of(m) | {"batch_size"}
        extra = set(at) - allowed
        if extra:
            errors.append(f"{m['id']}: sustained_at 의 키 {sorted(extra)} 는 params/param_grid 키 + batch_size 에 없음")
        for key, value in at.items():
            if key == "batch_size":
                if value not in set(catalog.get("batch_sizes", [])):
                    errors.append(f"{m['id']}: sustained_at.batch_size={value!r} 가 카탈로그 batch_sizes 에 없음")
            elif key in (m.get("param_grid") or {}):
                if value not in m["param_grid"][key]:
                    errors.append(f"{m['id']}: sustained_at.{key}={value!r} 가 param_grid.{key} 안에 없음")
            elif key in (m.get("params") or {}):
                if value != m["params"][key]:
                    errors.append(f"{m['id']}: sustained_at.{key}={value!r} 가 params.{key}={m['params'][key]!r} 와 다름")

    # 4. calibration/holdout/coverage 인데 product_supported: false 인 타입이면 실패
    #    (predictor_check 는 일부러 제외 — 제품 미지원 타입을 예측기와 직접 대조하는 역할이다)
    for m in models:
        role = m.get("role")
        if role not in {"calibration", "holdout", "coverage"}:
            continue
        wt_info = workload_types.get(m.get("workload_type"), {})
        if not wt_info.get("product_supported", False):
            errors.append(
                f"{m['id']}: role={role!r} 인데 workload_type={m.get('workload_type')!r} 은 "
                "product_supported=false — 계수를 뽑아도 적용할 곳이 없다 (§3.2)"
            )

    return errors


def count_conditions(catalog: dict[str, Any]) -> tuple[int, int]:
    """(펼친 실행 수, 조건 수 = 실행 수 × 배치 수). 실행 하나 = 모델 1개 × params 1조합."""
    runs = len(expand_param_grid(catalog.get("models", [])))
    return runs, runs * len(catalog.get("batch_sizes", []))


def _warn_batch_size_mismatch(catalog: dict[str, Any]) -> str | None:
    catalog_batches = set(catalog.get("batch_sizes", []))
    if catalog_batches != _RUN_MEASURE_BATCH_SIZES:
        return (
            f"models.json의 batch_sizes={sorted(catalog_batches)} 가 run_measure.py의 "
            f"검증 격자={sorted(_RUN_MEASURE_BATCH_SIZES)} 와 다르다"
        )
    return None


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="모델·타깃 카탈로그 로더 + 검증")
    p.add_argument("--catalog", default=str(_DEFAULT_CATALOG_PATH))
    p.add_argument("--check", action="store_true", help="§3.3 검증만 하고 끝낸다")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = _parse_args(argv)
    catalog = load_catalog(args.catalog)

    if not args.check:
        print(json.dumps(catalog, indent=2, ensure_ascii=False))
        return

    errors = check(catalog)
    for e in errors:
        print(f"FAIL: {e}")

    for wt, status in sorted(registry_status(catalog).items()):
        print(f"INFO: workload_type={wt}: {status}")

    warn = _warn_batch_size_mismatch(catalog)
    if warn:
        print(f"WARN: {warn}")

    n_runs, n_conditions = count_conditions(catalog)
    print(f"INFO: 펼친 실행 {n_runs}개 × 배치 {len(catalog.get('batch_sizes', []))}개 = 인스턴스당 {n_conditions}조건")

    if errors:
        print(f"catalog.py --check: 실패 ({len(errors)}건)", file=sys.stderr)
        sys.exit(1)
    print("catalog.py --check: 통과")


if __name__ == "__main__":
    main()
