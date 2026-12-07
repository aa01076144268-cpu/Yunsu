"""사이클 분석: 와인스타인 4단계, 와이코프 국면, 추세 국면, 주기(FFT) 분석."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .indicators import adx, atr, sma

STAGE_INFO = {
    0: ("판단 불가", "데이터 부족", "rgba(150,150,150,0.0)"),
    1: ("1단계: 바닥 다지기 (매집)", "관망 · 저항선 돌파와 이동평균 상승 전환 대기", "rgba(140,140,140,0.13)"),
    2: ("2단계: 상승 추세", "매수 · 보유 구간 (눌림목 매수 유효)", "rgba(0,180,90,0.13)"),
    3: ("3단계: 천장권 (분산)", "차익 실현 · 비중 축소 · 신규 매수 자제", "rgba(255,160,0,0.15)"),
    4: ("4단계: 하락 추세", "매수 금지 · 현금 보유 (반등은 매도 기회)", "rgba(230,50,50,0.13)"),
}


def stage_params(interval: str) -> tuple[int, int]:
    """(이동평균 길이, 기울기 측정 봉수)"""
    if interval == "1wk":
        return 30, 4
    return 150, 20


def weinstein_stage(df: pd.DataFrame, ma_len: int = 150, slope_bars: int = 20) -> pd.DataFrame:
    c = df["Close"]
    ma = sma(c, ma_len)
    slope = ma / ma.shift(slope_bars) - 1
    atr_pct = (atr(df) / c).rolling(100, min_periods=20).median()
    th = (0.15 * atr_pct * np.sqrt(slope_bars)).bfill().fillna(0.01)

    stage = np.zeros(len(df), dtype=int)
    last_trend = 0
    cv, mv, sv, tv = c.values, ma.values, slope.values, th.values
    for i in range(len(df)):
        if np.isnan(mv[i]) or np.isnan(sv[i]):
            continue
        if cv[i] > mv[i] and sv[i] > tv[i]:
            s = 2
        elif cv[i] < mv[i] and sv[i] < -tv[i]:
            s = 4
        elif last_trend == 2:
            s = 3
        elif last_trend == 4:
            s = 1
        else:
            s = 1 if cv[i] < mv[i] else 3
        if s in (2, 4):
            last_trend = s
        stage[i] = s
    return pd.DataFrame({"stage": stage, "ma": ma, "slope": slope}, index=df.index)


def market_regime(df: pd.DataFrame, intraday: bool = False) -> dict:
    """추세 강도(ADX) + 이평 배열 + 변동성 국면."""
    c = df["Close"]
    a, pdi, mdi = adx(df)
    fast, slow = sma(c, 20), sma(c, 60)
    adx_v = float(a.iloc[-1]) if pd.notna(a.iloc[-1]) else np.nan
    bull = c.iloc[-1] > fast.iloc[-1] > slow.iloc[-1]
    bear = c.iloc[-1] < fast.iloc[-1] < slow.iloc[-1]
    if np.isnan(adx_v):
        trend = "판단 불가"
    elif adx_v >= 25 and bull:
        trend = "강한 상승 추세"
    elif adx_v >= 25 and bear:
        trend = "강한 하락 추세"
    elif bull:
        trend = "약한 상승 추세"
    elif bear:
        trend = "약한 하락 추세"
    else:
        trend = "횡보 (박스권)"

    atr_pct = atr(df) / c
    window = atr_pct.tail(250).dropna()
    if len(window) > 20:
        pct_rank = float((window < window.iloc[-1]).mean() * 100)
    else:
        pct_rank = np.nan
    if np.isnan(pct_rank):
        vol = "판단 불가"
    elif pct_rank >= 80:
        vol = "고변동성 (리스크 확대, 포지션 축소 권장)"
    elif pct_rank <= 20:
        vol = "저변동성 (수축 → 큰 시세 분출 가능)"
    else:
        vol = "보통"
    strategy_hint = {
        "강한 상승 추세": "추세추종 · 돌파 · 눌림목 매수 전략 유리",
        "약한 상승 추세": "눌림목 매수 · 지지선 근처 분할 매수",
        "횡보 (박스권)": "박스 하단 매수/상단 매도 · 평균회귀(RSI, 볼린저) 전략 유리",
        "약한 하락 추세": "신규 매수 자제 · 반등 시 비중 축소",
        "강한 하락 추세": "현금 보유 · 역추세 매매 금지",
    }.get(trend, "")
    return {
        "trend": trend,
        "adx": adx_v,
        "pdi": float(pdi.iloc[-1]) if pd.notna(pdi.iloc[-1]) else np.nan,
        "mdi": float(mdi.iloc[-1]) if pd.notna(mdi.iloc[-1]) else np.nan,
        "vol_regime": vol,
        "vol_pct_rank": pct_rank,
        "hint": strategy_hint,
    }


def wyckoff_analysis(df: pd.DataFrame, window: int = 60) -> dict:
    """와이코프 국면 휴리스틱 추정."""
    if len(df) < window + 20:
        return {"phase": "판단 불가", "sub_phase": "", "events": [], "explain": "데이터 부족"}
    rng = df.tail(window)
    prior = df.iloc[-(window * 2): -window] if len(df) >= window * 2 else df.iloc[: -window]
    ref = rng.iloc[:-10]  # 이벤트 판별용 박스 (최근 10봉 제외)
    box_hi, box_lo = float(ref["High"].max()), float(ref["Low"].min())

    y = np.log(rng["Close"].values)
    x = np.arange(len(y))
    slope, intercept = np.polyfit(x, y, 1)
    fitted = slope * x + intercept
    ss_res = float(((y - fitted) ** 2).sum())
    ss_tot = float(((y - y.mean()) ** 2).sum()) or 1e-12
    r2 = 1 - ss_res / ss_tot
    a, _, _ = adx(df)
    adx_v = float(a.iloc[-1]) if pd.notna(a.iloc[-1]) else 0.0
    prior_ret = float(prior["Close"].iloc[-1] / prior["Close"].iloc[0] - 1) if len(prior) > 5 else 0.0

    up = rng["Close"] > rng["Close"].shift()
    up_vol = float(rng.loc[up, "Volume"].sum())
    dn_vol = float(rng.loc[~up, "Volume"].sum()) or 1.0
    vol_ratio = up_vol / dn_vol

    events = []
    vma = df["Volume"].rolling(20).mean()
    recent = df.tail(10)
    for ts, row in recent.iterrows():
        vm = vma.loc[ts]
        if row["Low"] < box_lo and row["Close"] > box_lo:
            events.append((ts, "스프링 (지지 이탈 후 회복)", float(row["Low"]), 1))
        if row["High"] > box_hi and row["Close"] < box_hi:
            events.append((ts, "업스러스트 (저항 돌파 실패)", float(row["High"]), -1))
        if row["Close"] > box_hi and pd.notna(vm) and row["Volume"] > 1.5 * vm:
            events.append((ts, "SOS 강세 신호 (대량 거래 돌파)", float(row["Close"]), 1))
        if row["Close"] < box_lo and pd.notna(vm) and row["Volume"] > 1.5 * vm:
            events.append((ts, "SOW 약세 신호 (대량 거래 이탈)", float(row["Close"]), -1))
    # 같은 유형 이벤트는 가장 최근 것만 유지
    latest = {}
    for e in events:
        latest[e[1]] = e
    events = sorted(latest.values(), key=lambda e: e[0])

    trending = adx_v >= 25 and r2 >= 0.5
    has = lambda k: any(k in e[1] for e in events)
    if trending and slope > 0:
        phase, sub = "마크업 (상승 국면)", "Phase E: 박스를 벗어나 추세 진행"
        explain = "추세가 뚜렷한 상승 구간입니다. 눌림목(되돌림) 매수 관점이 유효합니다."
    elif trending and slope < 0:
        phase, sub = "마크다운 (하락 국면)", "Phase E: 하락 추세 진행"
        explain = "추세가 뚜렷한 하락 구간입니다. 바닥을 예단하지 말고 관망하세요."
    else:
        if prior_ret < -0.05 or (abs(prior_ret) <= 0.05 and vol_ratio >= 1.1):
            phase = "매집 (Accumulation) 가능성"
            if has("SOS"):
                sub = "Phase D: 강세 신호(SOS) 출현 → 마크업 임박"
            elif has("스프링"):
                sub = "Phase C: 스프링 출현 → 매수 관심 구간"
            else:
                sub = "Phase B: 박스권 형성 중 (물량 흡수)"
            explain = "하락 이후 박스권에서 거래량이 상승일에 더 많다면 세력 매집 신호로 해석합니다."
        elif prior_ret > 0.05 or (abs(prior_ret) <= 0.05 and vol_ratio <= 0.9):
            phase = "분산 (Distribution) 가능성"
            if has("SOW"):
                sub = "Phase D: 약세 신호(SOW) 출현 → 마크다운 위험"
            elif has("업스러스트"):
                sub = "Phase C: 업스러스트(UTAD) → 고점 경계"
            else:
                sub = "Phase B: 고점 박스권 (물량 분산 가능)"
            explain = "상승 이후 박스권에서 하락일 거래량이 많다면 세력 분산(물량 넘기기) 신호입니다."
        else:
            phase, sub = "중립 박스권", "방향성 불명확"
            explain = "뚜렷한 선행 추세나 거래량 편향이 없습니다. 박스 이탈 방향을 확인하세요."
    return {
        "phase": phase,
        "sub_phase": sub,
        "events": events,
        "box_hi": box_hi,
        "box_lo": box_lo,
        "vol_ratio": vol_ratio,
        "prior_ret": prior_ret * 100,
        "r2": r2,
        "adx": adx_v,
        "explain": explain,
    }


def hp_filter(y: np.ndarray, cutoff_period: float) -> np.ndarray:
    """Hodrick-Prescott 필터로 cutoff보다 긴 주기(추세)를 추출."""
    n = len(y)
    lam = 1.0 / (4.0 * (1.0 - np.cos(2 * np.pi / cutoff_period)) ** 2)
    D = np.zeros((n - 2, n))
    idx = np.arange(n - 2)
    D[idx, idx], D[idx, idx + 1], D[idx, idx + 2] = 1.0, -2.0, 1.0
    return np.linalg.solve(np.eye(n) + lam * D.T @ D, y)


def dominant_cycle(close: pd.Series, min_period: int = 8, max_bars: int = 512) -> dict | None:
    """HP 필터로 추세 제거 → FFT로 지배적 주기 탐색 → 사인파 적합으로 현재 위상 추정."""
    s = close.dropna()
    n = min(len(s), max_bars)
    if n < 64:
        return None
    y_raw = np.log(s.values[-n:])
    cutoff = min(n / 3, 150)
    trend = hp_filter(y_raw, cutoff)
    y = y_raw - trend
    win = np.hanning(n)
    nfft = 8 * n  # 제로패딩으로 주기 해상도 향상
    spec = np.abs(np.fft.rfft((y - y.mean()) * win, n=nfft)) ** 2
    freqs = np.fft.rfftfreq(nfft)
    periods = np.where(freqs > 0, 1 / np.where(freqs > 0, freqs, 1), np.inf)
    max_period = cutoff * 0.9
    mask = (periods >= min_period) & (periods <= max_period)
    if not mask.any():
        return None
    p_sel, pw_sel = periods[mask], spec[mask]
    # 국소 최대(peak)만 후보로
    peak_idx = [i for i in range(len(pw_sel))
                if (i == 0 or pw_sel[i] >= pw_sel[i - 1]) and (i == len(pw_sel) - 1 or pw_sel[i] >= pw_sel[i + 1])]
    peak_idx.sort(key=lambda i: -pw_sel[i])
    total = pw_sel.sum()
    # 피크 주변(±15%) 에너지를 해당 주기의 비중으로 계산
    top = []
    for i in peak_idx[:3]:
        band = (p_sel > p_sel[i] * 0.85) & (p_sel < p_sel[i] * 1.15)
        top.append((float(p_sel[i]), float(pw_sel[band].sum() / total)))
    period = top[0][0]

    L = int(min(n, max(3 * period, 60)))
    yy = y[-L:]
    t = np.arange(L)
    w = 2 * np.pi / period
    A = np.column_stack([np.sin(w * t), np.cos(w * t), np.ones(L)])
    (a, b, c0), *_ = np.linalg.lstsq(A, yy, rcond=None)
    amp = float(np.hypot(a, b))
    phi = float(np.arctan2(b, a))
    theta = (w * (L - 1) + phi) % (2 * np.pi)  # sin(theta)
    rising = theta >= 1.5 * np.pi or theta < 0.5 * np.pi
    to_peak = ((0.5 * np.pi - theta) % (2 * np.pi)) / w
    to_trough = ((1.5 * np.pi - theta) % (2 * np.pi)) / w
    sin_now = np.sin(theta)
    if sin_now > 0.7:
        pos = "주기상 고점권"
    elif sin_now < -0.7:
        pos = "주기상 저점권"
    elif rising:
        pos = "상승 구간 (저점 → 고점)"
    else:
        pos = "하락 구간 (고점 → 저점)"

    fit_vals = a * np.sin(w * t) + b * np.cos(w * t) + c0
    fit = pd.Series(np.exp(trend[-L:] + fit_vals), index=s.index[-L:])
    ahead = int(round(period / 2))
    tf = np.arange(L, L + ahead)
    # 2) 추세는 마지막 기울기로 선형 연장
    slope_last = trend[-1] - trend[-2]
    trend_f = trend[-1] + slope_last * (tf - (L - 1))
    proj = np.exp(trend_f + a * np.sin(w * tf) + b * np.cos(w * tf) + c0)
    return {
        "period": period,
        "top": top,
        "strength": top[0][1],
        "amp_pct": (np.exp(amp) - 1) * 100,
        "position": pos,
        "rising": bool(rising),
        "bars_to_peak": float(to_peak),
        "bars_to_trough": float(to_trough),
        "periods": p_sel,
        "power": pw_sel / pw_sel.sum(),
        "fit": fit,
        "proj": proj,
    }
