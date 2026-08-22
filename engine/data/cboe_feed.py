"""
CBOE delayed_quotes 옵션 피드 — VRP/GEX 공통 입력(IV term-structure + 감마노출).

데이터축 확장(2026-06-23 probe_data_sources 검증): 무료·무로그인·UA헤더만·15분지연.
IV+전체 greeks+OI 미리계산 제공, 0DTE 포함. NQ/CL/GC를 프록시 ETF(QQQ/USO/GLD)로 커버.
15분 지연이지만 **포지셔닝(IV레짐/감마)은 느려 지연에 강함**(방향예측과 다름 — 6개 모델 기각 교훈).

전체 옵션 응답은 2~13MB라 저장 안 함. 경량 추출만:
  iv_term : 만기별 ATM IV(0DTE~30DTE) — VRP 지평정합(이전 30일 ^VXN 단일 → 기각, 이제 해결)
  gex     : 제로감마·감마월·총감마노출 — H1 자석의 '측정된' 버전(placebo로 죽은 가정레벨과 구분)

라이브는 snapshot()만 호출(캐시·백오프). 분석/백테스트는 archive jsonl 시계열 사용.
"""
from __future__ import annotations

import datetime as _dt
import logging
import math
import re
import time
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import requests

logger = logging.getLogger("CBOEFeed")

_UA = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                     "(KHTML, like Gecko) Chrome/124.0 Safari/537.36",
       "Accept": "application/json"}
_BASE = "https://cdn.cboe.com/api/global/delayed_quotes/options/{}.json"
_QUOTE = "https://cdn.cboe.com/api/global/delayed_quotes/quotes/{}.json"
# 변동성 텀구조 지수 — quote 경로는 **실시간(~12초)**, 옵션 체인(15분)과 다름.
# VIX1D=0DTE IV 시장집계(실시간), 1D/9D/30D/3M=기간구조, VVIX=vol-of-vol. atr_pct(후행)와 직교 선행축.
_VOL_INDICES = ["_VIX1D", "_VIX9D", "_VIX", "_VIX3M", "_VVIX"]
_OCC = re.compile(r"^([A-Z]+)(\d{6})([CP])(\d{8})$")
_TTL = 600.0          # 10분 캐시(15분 지연이라 잦은 fetch 불필요)
_BACKOFF_BASE = 300.0
_BACKOFF_CAP = 3600.0
# VRP term-structure에서 뽑을 목표 DTE(최근접 만기로 채움)
_TARGET_DTE = [0, 1, 2, 3, 5, 7, 14, 30]


@dataclass
class VolTerm:
    """CBOE 실시간 변동성 텀구조(12초 지연). VRP(VIX1D=0DTE IV)·기간구조 새 축."""
    ts: str
    vix1d: float
    vix9d: float
    vix: float
    vix3m: float
    vvix: float

    @property
    def slope_1d_30d(self) -> float:
        return self.vix1d - self.vix      # 음=콘탱고(평온), 양=백워데이션(스트레스)

    @property
    def slope_9d_3m(self) -> float:
        return self.vix9d - self.vix3m


@dataclass
class CBOESnapshot:
    ts: str
    symbol: str          # 자산(MNQ/CL/GC)
    etf: str             # 프록시(QQQ/USO/GLD)
    spot: float
    iv_term: Dict[int, float]      # {dte: atm_iv} (ATM 단순추출, 보조)
    gex_total: float
    zero_gamma: Optional[float]
    gamma_wall: Optional[float]
    gex_0dte_total: float = 0.0    # 0DTE만 합산(감마월 지배적)
    n_options: int = 0
    # model-free implied vol(VIX식 전체 OTM 가중합, %). CBOE 미발표 자산별 0DTE 변동성지수.
    mf_iv_short: Optional[float] = None     # 최단만기(0DTE 또는 1DTE) model-free IV
    mf_iv_short_dte: Optional[int] = None
    mf_iv_30: Optional[float] = None        # ~30일 model-free IV(텀 비교)
    mf_slope: Optional[float] = None        # mf_iv_short − mf_iv_30 (자산별 텀 기울기)


def _parse_opt(sym_str: str):
    m = _OCC.match(sym_str)
    if not m:
        return None
    _root, ymd, cp, strike = m.groups()
    try:
        exp = _dt.datetime.strptime(ymd, "%y%m%d").date()
    except ValueError:
        return None
    return exp, cp, int(strike) / 1000.0


def model_free_iv(rows, spot: float, T_years: float, r: float = 0.045) -> Optional[float]:
    """VIX식 model-free implied volatility(연율 %). 한 만기의 옵션들(rows=(cp,K,o))로.
    σ² = (2/T)Σ ΔK_i/K_i²·e^{rT}·Q(K_i) − (1/T)(F/K0−1)². 100·√σ² 반환.
    분산스왑 복제(Demeterfi 1999/VIX 백서) — 분포가정 없음. bid/ask 없는 옵션 제외. 불가시 None."""
    if T_years <= 0 or not rows:
        return None
    calls: Dict[float, float] = {}
    puts: Dict[float, float] = {}
    for cp, K, o in rows:
        bid = float(o.get("bid") or 0)
        ask = float(o.get("ask") or 0)
        if bid <= 0 or ask <= 0 or ask < bid:
            continue
        mid = 0.5 * (bid + ask)
        (calls if cp == "C" else puts)[K] = mid
    common = sorted(set(calls) & set(puts))
    if len(common) < 3:
        return None
    # 1) ATM forward F = K + e^{rT}(C−P), |C−P| 최소 행사가에서(put-call parity)
    k_atm = min(common, key=lambda k: abs(calls[k] - puts[k]))
    F = k_atm + math.exp(r * T_years) * (calls[k_atm] - puts[k_atm])
    # 2) K0 = F 직하 행사가
    all_K = sorted(set(calls) | set(puts))
    below = [k for k in all_K if k <= F]
    if not below:
        return None
    K0 = below[-1]
    # 3) OTM 선택: K<K0 풋, K>K0 콜, K0는 콜·풋 평균
    contrib: Dict[float, float] = {}
    for k in all_K:
        if k < K0 and k in puts:
            contrib[k] = puts[k]
        elif k > K0 and k in calls:
            contrib[k] = calls[k]
        elif k == K0 and k in calls and k in puts:
            contrib[k] = 0.5 * (calls[k] + puts[k])
    ks = sorted(contrib)
    if len(ks) < 3:
        return None
    # 4) ΔK_i 가중합
    erT = math.exp(r * T_years)
    s = 0.0
    for i, k in enumerate(ks):
        if i == 0:
            dK = ks[1] - ks[0]
        elif i == len(ks) - 1:
            dK = ks[-1] - ks[-2]
        else:
            dK = 0.5 * (ks[i + 1] - ks[i - 1])
        s += (dK / (k * k)) * erT * contrib[k]
    var = (2.0 / T_years) * s - (1.0 / T_years) * ((F / K0 - 1.0) ** 2)
    if var <= 0:
        return None
    return 100.0 * math.sqrt(var)


def _T_years(dte: int, intraday_frac: float = 0.27) -> float:
    """잔존만기(연). 만기 당일은 ~16:00 마감이라 intraday_frac일 잔여 근사.
    0DTE(dte=0)는 약 0.27일(6.5h/24)분, 그 외 dte+0.27일. 하한으로 발산 방지."""
    days = max(dte + intraday_frac, intraday_frac)
    return max(days / 365.0, 1.0 / (365.0 * 48.0))


def extract_mf_iv(by_exp: Dict, spot: float, today: _dt.date):
    """최단만기 + ~30일 model-free IV 추출. (mf_short, short_dte, mf_30, slope)."""
    exps = sorted(e for e in by_exp if (e - today).days >= 0)
    if not exps:
        return None, None, None, None
    mf_short = mf_short_dte = None
    for e in exps:
        dte = (e - today).days
        v = model_free_iv(by_exp[e], spot, _T_years(dte))
        if v is not None:
            mf_short, mf_short_dte = round(v, 3), dte
            break
    # ~30일 근접 만기
    near30 = min(exps, key=lambda e: abs((e - today).days - 30))
    mf_30 = model_free_iv(by_exp[near30], spot, _T_years((near30 - today).days))
    mf_30 = round(mf_30, 3) if mf_30 is not None else None
    slope = round(mf_short - mf_30, 3) if (mf_short is not None and mf_30 is not None) else None
    return mf_short, mf_short_dte, mf_30, slope


def extract_iv_term(by_exp: Dict, spot: float, today: _dt.date) -> Dict[int, float]:
    """만기별 ATM IV → 목표 DTE에 최근접 만기로 매핑. VRP 입력."""
    raw = {}  # dte -> atm_iv
    for exp, rows in by_exp.items():
        dte = (exp - today).days
        if dte < 0:
            continue
        strikes = {K for _cp, K, _o in rows}
        if not strikes:
            continue
        atm_K = min(strikes, key=lambda k: abs(k - spot))
        ivs = [float(o.get("iv") or 0) for _cp, K, o in rows
               if abs(K - atm_K) < 1e-6 and (o.get("iv") or 0) > 0]
        if ivs:
            raw[dte] = sum(ivs) / len(ivs)
    if not raw:
        return {}
    avail = sorted(raw)
    out = {}
    for tgt in _TARGET_DTE:
        near = min(avail, key=lambda d: abs(d - tgt))
        out[tgt] = round(raw[near], 5)
    return out


def extract_gex(by_exp: Dict, spot: float, today: _dt.date) -> Tuple[float, Optional[float], Optional[float], float]:
    """strike별 net 감마노출(전체만기 합산) → 총GEX·제로감마·감마월 + 0DTE 합산.
    딜러 부호 단순가정 call=+ / put=−(표준 근사; 정밀 부호는 GEX 검증단계서). dollar gamma.
    반환: (gex_total, zero_gamma, gamma_wall, gex_0dte_total)."""
    gex_by_K: Dict[float, float] = defaultdict(float)
    gex_0dte = 0.0
    for exp, rows in by_exp.items():
        dte = (exp - today).days
        if dte < 0:
            continue
        for cp, K, o in rows:
            g = float(o.get("gamma") or 0)
            oi = float(o.get("open_interest") or 0)
            if g <= 0 or oi <= 0:
                continue
            sign = 1.0 if cp == "C" else -1.0
            dollar_gamma = sign * g * oi * 100.0 * spot * spot * 0.01
            gex_by_K[K] += dollar_gamma
            if dte == 0:
                gex_0dte += dollar_gamma
    if not gex_by_K:
        return 0.0, None, None, 0.0
    Ks = sorted(gex_by_K)
    cum = 0.0
    cum_list = []
    for k in Ks:
        cum += gex_by_K[k]
        cum_list.append(cum)
    # 제로감마: 누적 부호 전환 strike
    zg = None
    for i in range(1, len(cum_list)):
        a, b = cum_list[i - 1], cum_list[i]
        if (a <= 0 < b) or (a >= 0 > b):
            zg = Ks[i]
            break
    wall = max(Ks, key=lambda k: abs(gex_by_K[k]))
    return float(sum(gex_by_K.values())), zg, wall, float(gex_0dte)


class CBOEFeed:
    def __init__(self):
        self._cache: Dict[str, Tuple[float, dict]] = {}
        self._backoff_until: Dict[str, float] = {}
        self._backoff_n: Dict[str, int] = {}

    def _fetch_raw(self, etf: str) -> Optional[dict]:
        now = time.time()
        c = self._cache.get(etf)
        if c and now - c[0] < _TTL:
            return c[1]
        if now < self._backoff_until.get(etf, 0):
            return c[1] if c else None
        try:
            r = requests.get(_BASE.format(etf), headers=_UA, timeout=15)
            if r.status_code != 200:
                raise RuntimeError(f"HTTP {r.status_code}")
            d = r.json()
            self._cache[etf] = (now, d)
            self._backoff_n[etf] = 0
            return d
        except Exception as e:
            n = self._backoff_n.get(etf, 0) + 1
            self._backoff_n[etf] = n
            self._backoff_until[etf] = now + min(_BACKOFF_BASE * (2 ** (n - 1)), _BACKOFF_CAP)
            logger.warning("CBOE fetch %s failed (%s), backoff %d", etf, e, n)
            return c[1] if c else None

    def fetch_vol_term(self) -> Optional[VolTerm]:
        """실시간 VIX 텀구조(VIX1D/9D/VIX/VIX3M/VVIX). 12초 지연. 자산무관 시장 전체."""
        vals = {}
        ts = None
        for s in _VOL_INDICES:
            try:
                r = requests.get(_QUOTE.format(s), headers=_UA, timeout=10)
                if r.status_code != 200:
                    continue
                d = r.json()
                cp = d.get("data", {}).get("current_price") or d.get("data", {}).get("close")
                if cp:
                    vals[s.strip("_").lower()] = float(cp)
                    ts = d.get("timestamp") or ts
            except Exception as e:
                logger.debug("CBOE vol idx %s failed: %s", s, e)
        if len(vals) < 5:
            return None
        return VolTerm(ts=ts or _dt.datetime.utcnow().isoformat(),
                       vix1d=vals["vix1d"], vix9d=vals["vix9d"], vix=vals["vix"],
                       vix3m=vals["vix3m"], vvix=vals["vvix"])

    def snapshot(self, symbol: str, etf: str) -> Optional[CBOESnapshot]:
        """자산(MNQ/CL/GC) + 프록시 ETF(QQQ/USO/GLD) → 경량 IV/GEX 스냅샷."""
        d = self._fetch_raw(etf)
        if not d:
            return None
        data = d.get("data", {})
        spot = (data.get("close") or data.get("current_price")
                or data.get("last_trade_price") or 0.0)
        opts = data.get("options", [])
        if not spot or not opts:
            return None
        by_exp = defaultdict(list)
        for o in opts:
            p = _parse_opt(o.get("option", ""))
            if p is None:
                continue
            exp, cp, K = p
            by_exp[exp].append((cp, K, o))
        today = _dt.date.today()
        iv_term = extract_iv_term(by_exp, spot, today)
        gex_total, zg, wall, gex_0dte = extract_gex(by_exp, spot, today)
        mf_short, mf_short_dte, mf_30, mf_slope = extract_mf_iv(by_exp, spot, today)
        return CBOESnapshot(
            ts=d.get("timestamp") or _dt.datetime.utcnow().isoformat(),
            symbol=symbol, etf=etf, spot=float(spot), iv_term=iv_term,
            gex_total=gex_total, zero_gamma=zg, gamma_wall=wall,
            gex_0dte_total=gex_0dte, n_options=len(opts),
            mf_iv_short=mf_short, mf_iv_short_dte=mf_short_dte,
            mf_iv_30=mf_30, mf_slope=mf_slope)
