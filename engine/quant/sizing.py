"""
fractional-Kelly 포지션 사이징.

왜: 현재 시스템은 confidence를 사이징에 전혀 안 쓰고 모든 진입을 1계약 고정한다(엣지 크기
무시). Kelly는 엣지·배당률로 최적 베팅비율을 주지만, 풀 Kelly는 추정오차에 취약해 파산
위험이 크다. 따라서 ① **분수 Kelly**(¼~½)와 ② **추정 불확실성 축소**(승률 신뢰구간이
넓으면 사이즈↓)를 적용한다. 작은 표본에서 과베팅을 막는 게 핵심.

입력: 보정확률 p(SL 전 TP), 손익비 b=tp_r/1.0(R), p의 표준오차(불확실성).
출력: 정수 계약수. 동적 risk cap(core.py)이 별도 하드상한이므로 여기선 엣지비례만.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional


def kelly_fraction(p: float, b: float) -> float:
    """이진 베팅 Kelly 비율 f* = (b·p − (1−p)) / b = p − (1−p)/b. 음수면 0(엣지 없음)."""
    if b <= 0:
        return 0.0
    f = p - (1.0 - p) / b
    return max(0.0, f)


def uncertainty_shrink(p: float, n: float, conf: float = 0.90) -> float:
    """승률 추정 불확실성 축소계수(0~1). Wilson 하한/점추정 비율로, 표본이 작거나 p가
    경계에 가까우면 1보다 작아져 베팅을 줄인다. n=라벨표본수."""
    if n < 5 or p <= 0:
        return 0.0
    z = 1.2815621 if conf >= 0.90 else 1.0   # ~90% 단측
    # Wilson 하한
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = (z / denom) * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    lower = max(0.0, centre - half)
    return max(0.0, min(1.0, lower / p)) if p > 0 else 0.0


@dataclass
class SizeDecision:
    contracts: int
    kelly_raw: float
    kelly_used: float        # 분수·축소 적용 후
    shrink: float
    reason: str


def size(p: float, tp_r: float, n_samples: float,
         kelly_fraction_cap: float = 0.25, max_contracts: int = 3,
         capital_units: float = 1.0) -> SizeDecision:
    """
    포지션 사이즈 산출.
      p              : 보정확률(SL 전 TP 도달)
      tp_r           : 손익비(R). b = tp_r (SL=1R 기준)
      n_samples      : 확률 추정에 쓰인 라벨 표본수(불확실성 축소용)
      kelly_fraction_cap: 분수 Kelly 상한(¼ 기본)
      max_contracts  : 계약수 상한(동적 risk cap이 추가 하드상한)
      capital_units  : 1계약을 정수화하는 스케일(자본/리스크단위). 보수적 기본 1.0.

    엣지가 비용·불확실성을 넘지 못하면 0계약(진입 안 함).
    """
    f_raw = kelly_fraction(p, tp_r)
    if f_raw <= 0:
        return SizeDecision(0, f_raw, 0.0, 0.0, "no_edge")
    shrink = uncertainty_shrink(p, n_samples)
    f_used = f_raw * kelly_fraction_cap * shrink
    raw_contracts = f_used * capital_units * max_contracts / max(kelly_fraction_cap, 1e-9)
    # 위 식은 f_used 비율을 max_contracts로 정수화: f_used가 cap이면 max_contracts.
    contracts = int(min(max_contracts, math.floor(raw_contracts + 1e-9)))
    if contracts < 1:
        # 엣지가 있으나 1계약 미만 → 얇은 엣지: 보수적으로 0(진입 보류) 또는 1.
        # 불확실성 축소 후에도 양(+)이면 최소 1계약 허용, 아니면 0.
        contracts = 1 if (f_raw > 0 and shrink > 0.5) else 0
    reason = f"kelly {f_raw:.3f}×{kelly_fraction_cap}×shrink{shrink:.2f}={f_used:.3f}"
    return SizeDecision(contracts, f_raw, f_used, shrink, reason)
