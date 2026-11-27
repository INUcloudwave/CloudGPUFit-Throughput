"""최적 배치 선택·SLO 단계·비용 단위 — analyze 의 2라운드 리포트(`round2.py`)와 예측기 일치율(`agreement.py`)이 함께 쓴다 (명령서 14-B).

여기 규칙은 한 곳에만 둔다: 실측 최적 배치와 "예측값만으로 고른" 최적 배치가 같은 규칙으로 골라져야 비교가 성립한다.
`eager_runtime` 을 import 하지 않는다 (D4).
"""

from __future__ import annotations

import json
import math
import sys
from typing import Any, Iterable

# 13 §4.2 — 최대 처리량의 2% 이내면 동률로 보고 작은 배치를 고른다. **임의로 정한 값이다 (M3)**.
TIE_TOLERANCE = 0.02

# 14-B §3.3 (D-14h) — 임의로 정한 SLO 단계라고 리포트에 적는다 (J5 규율).
DEFAULT_SLO_PER_TOKEN_MS = (25.0, 50.0, 100.0)
DEFAULT_SLO_MS = (50.0, 100.0)

# 14-B §4.2 — 변형 (나): 예측 중앙값 × 1.05 ≤ 한도. 1.05 는 1라운드 실측 p90/중앙값 최대값에서 온 **임의값**이다.
MEDIAN_TO_P90_FACTOR = 1.05

CA_TOLERANCE = 0.05  # 14-B §3.7 — C/A 가 1±0.05 안이면 "A 로 충분". 임의값 (D-14e)

NO_SLO = "없음"


def parse_slo_list(text: str | None, *, flag: str) -> list[float]:
    """`--slo-ms 50,100` → [50.0, 100.0]. 양수만 받는다. 잘못된 값은 조용히 버리지 않고 종료한다."""
    if text is None:
        return []
    out: list[float] = []
    for item in str(text).split(","):
        item = item.strip()
        if not item:
            continue
        try:
            value = float(item)
        except ValueError:
            print(f"{flag}: 숫자가 아닌 값 {item!r}", file=sys.stderr)
            sys.exit(1)
        if value <= 0:
            print(f"{flag}: 0보다 커야 합니다 (받은 값 {item!r})", file=sys.stderr)
            sys.exit(1)
        out.append(value)
    return out


def tier_label(value: float | None, *, per_token: bool) -> str:
    if value is None:
        return NO_SLO
    text = f"{value:g}"
    return f"{text}ms/token" if per_token else f"{text}ms"


def pick_best(
    points: Iterable[dict[str, Any]],
    rps_key: str,
    latency_key: str,
    limit_ms: float | None,
    *,
    tie: float = TIE_TOLERANCE,
) -> dict[str, Any]:
    """한도(`limit_ms`, None = SLO 없음) 안의 점 중 처리량 최대 배치 — 최대의 `tie` 이내면 작은 배치 (13 §4.2).

    반환: ``best``(고른 점 또는 None), ``top``(한도 안 점들의 최대 처리량 — 손실의 분모, 14-B 트랩 F),
    ``feasible``(한도 안 점 개수), ``smallest_latency_point``(한도 안에 하나도 없을 때 설명용).
    처리량이나 지연 값이 없는 점은 후보가 아니다 (예측값으로 빈칸을 채우지 않는다).
    """
    pts = [
        p for p in points
        if isinstance(p.get(rps_key), (int, float)) and isinstance(p.get(latency_key), (int, float))
    ]
    feasible = [p for p in pts if limit_ms is None or p[latency_key] <= limit_ms]
    result: dict[str, Any] = {
        "best": None,
        "top": None,
        "feasible": len(feasible),
        "candidates": len(pts),
        "smallest_latency_point": None,
        "tied_with_larger": False,
    }
    if feasible:
        top = max(p[rps_key] for p in feasible)
        near = [p for p in feasible if p[rps_key] >= top * (1.0 - tie)]
        best = min(near, key=lambda p: p["batch"])
        result["best"] = best
        result["top"] = top
        result["tied_with_larger"] = best[rps_key] < top
    elif pts:
        result["smallest_latency_point"] = min(pts, key=lambda p: p[latency_key])
    return result


def spearman(a: list[float], b: list[float]) -> float | None:
    """스피어만 순위 상관 (동률은 평균 순위). 점이 3개 미만이거나 한쪽이 상수면 None."""
    if len(a) != len(b) or len(a) < 3:
        return None

    def ranks(values: list[float]) -> list[float]:
        order = sorted(range(len(values)), key=lambda i: values[i])
        out = [0.0] * len(values)
        i = 0
        while i < len(order):
            j = i
            while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
                j += 1
            avg = (i + j) / 2.0 + 1.0
            for k in range(i, j + 1):
                out[order[k]] = avg
            i = j + 1
        return out

    ra, rb = ranks(a), ranks(b)
    ma, mb = sum(ra) / len(ra), sum(rb) / len(rb)
    cov = sum((x - ma) * (y - mb) for x, y in zip(ra, rb))
    va = math.sqrt(sum((x - ma) ** 2 for x in ra))
    vb = math.sqrt(sum((y - mb) ** 2 for y in rb))
    if va == 0 or vb == 0:
        return None
    return cov / (va * vb)


# --------------------------------------------------------------------------
# 가격 — 값은 코드에 넣지 않는다 (14-B §3.5). null 은 "가격 없음"이다 (트랩 E: 0원으로 보지 않는다)
# --------------------------------------------------------------------------


def load_price_file(path: str | None) -> dict[str, float | None]:
    """{instance: usd_per_hour | None}. 파일에 키는 있고 값이 null 이면 None, 파일에 키가 없으면 결과에도 없다.

    analyze 의 `_load_prices` 와 같은 형식({"inst": {"usd_per_hour": 0.526, "region": "us-east-1"}})을 읽는다.
    """
    if not path:
        return {}
    with open(path, encoding="utf-8") as f:
        raw = json.load(f)
    out: dict[str, float | None] = {}
    for instance, entry in raw.items():
        if instance.startswith("_"):  # "_comment" 같은 메모 키
            continue
        if not isinstance(entry, dict) or "usd_per_hour" not in entry:
            continue
        value = entry["usd_per_hour"]
        out[instance] = float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) and value > 0 else None
    return out


def cost_per_million(usd_per_hour: float | None, per_second: float | None) -> float | None:
    """100만 단위(출력 토큰 또는 장)당 $ = 시간당 $ ÷ (초당 개수 × 3600) × 10⁶."""
    if usd_per_hour is None or not per_second or per_second <= 0:
        return None
    return usd_per_hour / (per_second * 3600.0) * 1e6


def cost_per_thousand_requests(usd_per_hour: float | None, requests_per_s: float | None) -> float | None:
    """1,000요청당 $ = 시간당 $ ÷ (요청/초 × 3600) × 10³."""
    if usd_per_hour is None or not requests_per_s or requests_per_s <= 0:
        return None
    return usd_per_hour / (requests_per_s * 3600.0) * 1e3


def rank_by_cost(costs: dict[str, float | None]) -> list[tuple[str, float]]:
    """비용 오름차순. 가격 없음(None)은 순위에서 뺀다 — 0원으로 취급하지 않는다 (14-B 트랩 E)."""
    return sorted(((k, v) for k, v in costs.items() if v is not None), key=lambda kv: (kv[1], kv[0]))


def median(values: list[float]) -> float | None:
    vals = sorted(v for v in values if isinstance(v, (int, float)) and v == v)
    if not vals:
        return None
    mid = len(vals) // 2
    return float(vals[mid]) if len(vals) % 2 else (vals[mid - 1] + vals[mid]) / 2.0


def condition_label(model: str, params: dict[str, Any] | None) -> str:
    """compare·analyze 와 같은 표기: ``model [k=v, ...]`` (키 정렬). params 가 비면 모델 id 만."""
    if not params:
        return str(model)
    return f"{model} [" + ", ".join(f"{k}={params[k]}" for k in sorted(params)) + "]"


def fmt(x: Any, nd: int = 2) -> str:
    if x is None:
        return "—"
    if isinstance(x, bool):
        return str(x)
    if isinstance(x, (int, float)):
        return f"{x:.{nd}f}"
    return str(x)


def write_csv(path, rows: list[dict[str, Any]]) -> None:
    import csv

    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields: list[str] = []
    for r in rows:
        for k in r:
            if k not in fields:
                fields.append(k)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


# 모든 2라운드 표에 붙일 문장 (14-B §3.6-6)
LATENCY_NOTE = "지연은 배치 하나의 처리 시간이다. 요청이 대기열에서 기다리는 시간은 포함하지 않는다."
BASIS_NOTE = "2라운드 처리량은 단일 요청 측정(A) 5회 중앙값이다."
SLO_VALUE_NOTE = (
    "SLO 판정에는 2라운드는 측정 5회의 최대값(`latency_max_ms`), 1라운드는 측정 50회의 p90 을 쓴다. "
    "SLO 단계 값(출력 토큰당 25·50·100ms, 이미지 50·100ms)은 **임의로 정한 값이다 (J5)**."
)
VCPU_NOTE = (
    "인스턴스 비교: g4dn·g5·g6·g6e 는 4 vCPU, g7·g7e 는 8 vCPU, gr6 는 16 vCPU 라 CPU 조건이 다르다 — 특히 배치 1 비교에서 "
    "GPU 만의 차이로 단정하지 않는다."
)



# --------------------------------------------------------------------------
# 17 — 인스턴스 추천(요청량 → 대수·배치·비용) 공용 도우미. 기존 함수의 동작은 바꾸지 않는다.
# 계산 기준은 시간당 비용이다. 월 환산은 표시용이다 (명령서 17 §4.1, 사용자 결정 2026-11-17).
# --------------------------------------------------------------------------

# 월 환산 시간 수 기본값 = 720 (24시간 × 30일). 표시용 환산과 월 단위 입력(`--budget-usd-month`·`--demand-monthly`)의 변환에만 쓴다.
# 제품(`web/lib/workloadSchema.ts` BUDGET_HOURS_PER_MONTH = 720)과 같은 값 (명령서 17 §11 정정, 2026-11-17 사용자 결정).
HOURS_PER_MONTH = 720.0

# 17 §11 — 목표 사용률: 한 대의 한계 처리량(cap)을 이 비율까지만 쓴다 (대수 = ⌈요청량 ÷ (cap × target)⌉).
# 예측기 오차(실측 대조에서 g6e·g7 을 10~17% 빠르게 봄)와 불규칙 도착 시 대기 증가에서 어림한 **임의값** (J5). 18 에서 다시 확인한다.
TARGET_UTILIZATION = 0.8

# 17 §2.3 — 임의값 (J5 규율: 리포트에 임의값이라고 적는다)
SIMILAR_PCT = 10.0  # 비용이 1위의 이 % 이내면 "동급"
WAIT_FACTOR = 2.0  # 대기 포함 최악 = 이 값 × T (실측으로 검증하지 않았다)

# 17 트랩 A — ⌈요청량 ÷ 처리량⌉ 의 부동소수 오차 허용치(상대값)
CEIL_REL_TOL = 1e-9

VERDICT_PASS = "통과"
VERDICT_EDGE = "경계"


def instances_needed(demand_rps: float, cap_rps: float) -> int:
    """요청량을 감당하는 최소 대수 ⌈demand ÷ cap⌉ (트랩 A: 정확히 정수배면 한 대 더 잡지 않는다). demand ≤ 0 이면 0."""
    if cap_rps <= 0:
        raise ValueError(f"cap_rps 는 0보다 커야 합니다 (받은 값 {cap_rps})")
    if demand_rps <= 0:
        return 0
    x = demand_rps / cap_rps
    return max(1, math.ceil(x * (1.0 - CEIL_REL_TOL)))


def covers(capacity_rps: float, demand_rps: float) -> bool:
    """Σ 대수 × cap ≥ 요청량 (상대 허용치 1e-9)."""
    return capacity_rps >= demand_rps * (1.0 - CEIL_REL_TOL)


def hourly_cost(counts: dict[str, int], prices: dict[str, float]) -> float:
    """구성의 시간당 비용 = Σ 대수 × 시간당 단가. 가격이 없는 종류가 들어오면 KeyError (0원으로 보지 않는다, 트랩 B)."""
    return sum(n * prices[name] for name, n in counts.items())


def monthly_cost(usd_per_hour: float | None, hours_per_month: float = HOURS_PER_MONTH) -> float | None:
    """월 환산 = 시간당 × hours_per_month (24시간 상시 가동 가정). 표시용 — 순위·예산 비교에 쓰지 않는다 (트랩 M)."""
    return None if usd_per_hour is None else usd_per_hour * hours_per_month


def verdict_label(t_ms: float, limit_ms: float | None, wait_factor: float = WAIT_FACTOR) -> str | None:
    """17 §4.2 — 통과: T ≤ 한도 이고 wait×T ≤ 한도. 경계: T ≤ 한도 < wait×T. SLO 없음이면 None. T > 한도는 성립하지 않는 구성이라 ValueError."""
    if limit_ms is None:
        return None
    if t_ms > limit_ms:
        raise ValueError(f"T={t_ms} > 한도 {limit_ms} — 성립하지 않는 구성은 라벨을 붙이지 않는다")
    return VERDICT_PASS if wait_factor * t_ms <= limit_ms else VERDICT_EDGE


def fmt_usd_hour(x: float | None) -> str:
    """시간당 금액: 소수 2자리, 1달러 미만은 3자리 (17 §5 비용 표기)."""
    if x is None:
        return "—"
    return f"${x:,.3f}" if abs(x) < 1.0 else f"${x:,.2f}"


def fmt_usd_month(x: float | None) -> str:
    """월 환산 금액: 정수 달러."""
    return "—" if x is None else f"${x:,.0f}"


def fmt_cost_pair(usd_per_hour: float | None, hours_per_month: float = HOURS_PER_MONTH) -> str:
    """md 표의 금액 셀: `시간당 (월 환산)` — 예 `$0.805 ($588)`."""
    if usd_per_hour is None:
        return "—"
    return f"{fmt_usd_hour(usd_per_hour)} ({fmt_usd_month(monthly_cost(usd_per_hour, hours_per_month))})"
