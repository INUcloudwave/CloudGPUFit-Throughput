"""workload_type -> WorkloadSpec. 워크로드별 분기는 여기 들어오지 않는다 (M2)."""

from __future__ import annotations

from .base import WorkloadSpec

_REGISTRY: dict[str, WorkloadSpec] = {}


def _key(workload_type: str, mode: str) -> str:
    # forward 는 예전 키 그대로(1라운드 코드·테스트가 `registry.get("vision_cls")` 로 부른다). 다른 모드만 접미사.
    return workload_type if mode == "forward" else f"{workload_type}:{mode}"


def register(workload_type: str, spec: WorkloadSpec, *, mode: str = "forward") -> None:
    _REGISTRY[_key(workload_type, mode)] = spec


def get(workload_type: str, mode: str = "forward") -> WorkloadSpec | None:
    return _REGISTRY.get(_key(workload_type, mode))


def all_types() -> list[str]:
    """forward 모드로 등록된 workload_type (catalog.registry_status 가 쓴다 — 1라운드 동작 그대로)."""
    return sorted(k for k in _REGISTRY if ":" not in k)


def all_keys() -> list[str]:
    return sorted(_REGISTRY)
