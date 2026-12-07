"""차트 패턴: 지지/저항, 캔들 패턴, 돌파/VCP/트렌드 템플릿."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .indicators import atr, sma


def pivots(df: pd.DataFrame, left: int = 5, right: int | None = None):
    right = left if right is None else right
    w = left + right + 1
    hmax = df["High"].rolling(w, center=True).max()
    lmin = df["Low"].rolling(w, center=True).min()
    if left != right:  # 비대칭은 shift로 보정
        hmax = df["High"].rolling(w).max().shift(-right)
        lmin = df["Low"].rolling(w).min().shift(-right)
    ph = (df["High"] == hmax).fillna(False)
    pl = (df["Low"] == lmin).fillna(False)
    return ph, pl


def support_resistance(df: pd.DataFrame, lookback: int = 300, left: int = 5, max_each: int = 4):
    """피벗 고/저점을 군집화해 주요 지지/저항 레벨 산출."""
    d = df.tail(lookback)
    if len(d) < 2 * left + 5:
        return []
    ph, pl = pivots(d, left)
    pts = [(float(d["High"].iloc[i]), i) for i in np.where(ph.values)[0]]
    pts += [(float(d["Low"].iloc[i]), i) for i in np.where(pl.values)[0]]
    if not pts:
        return []
    last = float(d["Close"].iloc[-1])
    a = atr(d).iloc[-1]
    a = float(a) if pd.notna(a) else last * 0.01
    tol = max(a * 0.6, last * 0.004)

    pts.sort()
    clusters: list[list[tuple[float, int]]] = [[pts[0]]]
    for p in pts[1:]:
        mean = np.mean([x[0] for x in clusters[-1]])
        if p[0] - mean <= tol:
            clusters[-1].append(p)
        else:
            clusters.append([p])

    n = len(d)
    levels = []
    for cl in clusters:
        price = float(np.mean([x[0] for x in cl]))
        touches = len(cl)
        last_i = max(x[1] for x in cl)
        recency = 1 - (n - last_i) / n  # 0~1
        levels.append(
            {
                "price": price,
                "touches": touches,
                "strength": touches + 1.5 * recency,
                "type": "지지" if price < last else "저항",
                "dist_pct": (price / last - 1) * 100,
            }
        )
    sup = sorted([l for l in levels if l["type"] == "지지"], key=lambda x: -x["price"])
    res = sorted([l for l in levels if l["type"] == "저항"], key=lambda x: x["price"])
    # 가까운 것 중 강도 높은 것 우선
    sup = sorted(sup[: max_each * 2], key=lambda x: -x["strength"])[:max_each]
    res = sorted(res[: max_each * 2], key=lambda x: -x["strength"])[:max_each]
    return sorted(sup + res, key=lambda x: -x["price"])


CANDLE_LABELS = {
    "bull_engulf": ("상승장악형", 1),
    "bear_engulf": ("하락장악형", -1),
    "hammer": ("망치형", 1),
    "shooting_star": ("유성형", -1),
    "morning_star": ("샛별형", 1),
    "evening_star": ("석별형", -1),
    "doji": ("도지", 0),
}


def candle_patterns(df: pd.DataFrame) -> pd.DataFrame:
    o, h, l, c = df["Open"], df["High"], df["Low"], df["Close"]
    body = (c - o).abs()
    rng = (h - l).replace(0, np.nan)
    upper = h - np.maximum(o, c)
    lower = np.minimum(o, c) - l
    po, pc = o.shift(), c.shift()
    downtrend = c.shift(1) < c.shift(6)
    uptrend = c.shift(1) > c.shift(6)
    avg_body = body.rolling(20).mean()

    out = pd.DataFrame(index=df.index)
    out["bull_engulf"] = (pc < po) & (c > o) & (c >= po) & (o <= pc) & (body > body.shift()) & downtrend
    out["bear_engulf"] = (pc > po) & (c < o) & (o >= pc) & (c <= po) & (body > body.shift()) & uptrend
    out["hammer"] = (lower >= 2 * body) & (upper <= 0.25 * rng) & (body > 0.05 * rng) & downtrend
    out["shooting_star"] = (upper >= 2 * body) & (lower <= 0.25 * rng) & (body > 0.05 * rng) & uptrend
    big_down2 = (c.shift(2) < o.shift(2)) & (body.shift(2) > avg_body)
    small1 = body.shift(1) < 0.5 * avg_body
    out["morning_star"] = big_down2 & small1 & (c > o) & (c > (o.shift(2) + c.shift(2)) / 2)
    big_up2 = (c.shift(2) > o.shift(2)) & (body.shift(2) > avg_body)
    out["evening_star"] = big_up2 & small1 & (c < o) & (c < (o.shift(2) + c.shift(2)) / 2)
    out["doji"] = body <= 0.1 * rng
    return out.fillna(False)


def breakout_signals(df: pd.DataFrame, n: int = 20, vol_mult: float = 1.5):
    hh = df["High"].rolling(n).max().shift(1)
    ll = df["Low"].rolling(n).min().shift(1)
    vma = df["Volume"].rolling(20).mean()
    vol_ok = df["Volume"] > vol_mult * vma
    up = (df["Close"] > hh) & vol_ok
    down = (df["Close"] < ll) & vol_ok
    return up.fillna(False), down.fillna(False)


def trend_template(df: pd.DataFrame) -> dict:
    """마크 미너비니 트렌드 템플릿 (일봉 기준)."""
    if len(df) < 220:
        return {"ok": False, "checks": [], "passed": 0, "note": "데이터 부족 (일봉 220개 이상 필요)"}
    c = df["Close"]
    s50, s150, s200 = sma(c, 50), sma(c, 150), sma(c, 200)
    last = c.iloc[-1]
    hi52 = df["High"].tail(252).max()
    lo52 = df["Low"].tail(252).min()
    checks = [
        ("종가 > 150일선 & 200일선", last > s150.iloc[-1] and last > s200.iloc[-1]),
        ("150일선 > 200일선", s150.iloc[-1] > s200.iloc[-1]),
        ("200일선 1개월 이상 상승", s200.iloc[-1] > s200.iloc[-22]),
        ("50일선 > 150일선 > 200일선", s50.iloc[-1] > s150.iloc[-1] > s200.iloc[-1]),
        ("종가 > 50일선", last > s50.iloc[-1]),
        ("52주 저점 대비 +30% 이상", last >= lo52 * 1.30),
        ("52주 고점 대비 -25% 이내", last >= hi52 * 0.75),
    ]
    passed = sum(bool(x[1]) for x in checks)
    return {"ok": passed == len(checks), "checks": checks, "passed": passed, "note": ""}


def trend_template_series(df: pd.DataFrame) -> pd.Series:
    c = df["Close"]
    s50, s150, s200 = sma(c, 50), sma(c, 150), sma(c, 200)
    hi52 = df["High"].rolling(252, min_periods=200).max()
    lo52 = df["Low"].rolling(252, min_periods=200).min()
    ok = (
        (c > s150) & (c > s200) & (s150 > s200) & (s200 > s200.shift(21))
        & (s50 > s150) & (c > s50) & (c >= lo52 * 1.3) & (c >= hi52 * 0.75)
    )
    return ok.fillna(False)


def detect_vcp(df: pd.DataFrame, lookback: int = 120) -> dict:
    """변동성 수축 패턴(VCP) 단순 탐지."""
    d = df.tail(lookback)
    res = {"detected": False, "depths": [], "pivot": None, "note": ""}
    if len(d) < 40:
        res["note"] = "데이터 부족"
        return res
    ph, pl = pivots(d, 3)
    swings = [(i, "H", float(d["High"].iloc[i])) for i in np.where(ph.values)[0]]
    swings += [(i, "L", float(d["Low"].iloc[i])) for i in np.where(pl.values)[0]]
    swings.sort()
    # 같은 유형 연속은 극값만 유지
    comp: list[tuple[int, str, float]] = []
    for s in swings:
        if comp and comp[-1][1] == s[1]:
            if (s[1] == "H" and s[2] > comp[-1][2]) or (s[1] == "L" and s[2] < comp[-1][2]):
                comp[-1] = s
        else:
            comp.append(s)
    contractions = []
    for a, b in zip(comp, comp[1:]):
        if a[1] == "H" and b[1] == "L":
            contractions.append({"hi_i": a[0], "lo_i": b[0], "hi": a[2], "lo": b[2], "depth": (a[2] - b[2]) / a[2] * 100})
    if len(contractions) < 2:
        res["note"] = "수축 구간 부족"
        return res
    last = contractions[-4:]
    depths = [x["depth"] for x in last]
    decreasing = all(depths[i + 1] < depths[i] * 1.05 for i in range(len(depths) - 1))
    v = d["Volume"]
    v_first = v.iloc[last[0]["hi_i"]: last[0]["lo_i"] + 1].mean()
    v_last = v.iloc[last[-1]["hi_i"]: last[-1]["lo_i"] + 1].mean()
    vol_dry = v_last < v_first
    pivot = last[-1]["hi"]
    close = float(d["Close"].iloc[-1])
    res.update(
        {
            "depths": [round(x, 1) for x in depths],
            "pivot": pivot,
            "vol_dry": bool(vol_dry),
            "detected": bool(decreasing and depths[-1] <= 12 and vol_dry and close >= last[-1]["lo"]),
            "near_pivot_pct": (close / pivot - 1) * 100,
        }
    )
    return res


def current_setups(df: pd.DataFrame) -> list[str]:
    """최근 봉 기준 감지된 셋업 설명 목록."""
    out = []
    up, down = breakout_signals(df)
    if up.iloc[-1]:
        out.append("🚀 20봉 신고가 거래량 동반 돌파")
    if down.iloc[-1]:
        out.append("🔻 20봉 신저가 거래량 동반 이탈")
    rng = df["High"] - df["Low"]
    if len(df) > 7 and rng.iloc[-1] == rng.tail(7).min():
        out.append("🤏 NR7 (최근 7봉 중 최소 변동폭 → 큰 움직임 임박 가능)")
    if len(df) > 2 and df["High"].iloc[-1] < df["High"].iloc[-2] and df["Low"].iloc[-1] > df["Low"].iloc[-2]:
        out.append("📦 인사이드 바 (변동성 수축)")
    cp = candle_patterns(df.tail(30))
    for key, (label, bias) in CANDLE_LABELS.items():
        if cp[key].iloc[-1]:
            icon = "🟢" if bias > 0 else ("🔴" if bias < 0 else "⚪")
            out.append(f"{icon} 캔들: {label}")
    return out
