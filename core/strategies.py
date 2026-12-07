"""유명 트레이더 전략 모음 (백테스트용)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .backtest import Trade, _finalize, simulate_signals
from .cycles import stage_params, weinstein_stage
from .indicators import sma
from .patterns import trend_template_series


def _cross_up(a: pd.Series, b: pd.Series) -> pd.Series:
    return (a > b) & (a.shift() <= b.shift())


def _sim(df, entries, exits, cfg, **kw):
    stop = kw.pop("stop_pct", None)
    if cfg.get("stop_pct"):
        stop = cfg["stop_pct"]
    return simulate_signals(
        df, entries, exits, fee=cfg["fee"], stop_pct=stop,
        eod_exit=cfg.get("eod_exit", False), **kw,
    )


# ---------------- 신호형 전략 ----------------
def s_ma_cross(df, p, cfg):
    f, s = sma(df["Close"], int(p["fast"])), sma(df["Close"], int(p["slow"]))
    return _sim(df, _cross_up(f, s), _cross_up(s, f), cfg)


def s_turtle(df, p, cfg):
    hh = df["High"].rolling(int(p["entry_n"])).max().shift(1)
    ll = df["Low"].rolling(int(p["exit_n"])).min().shift(1)
    return _sim(df, df["Close"] > hh, df["Close"] < ll, cfg, stop_atr=p["atr_stop"])


def s_rsi2(df, p, cfg):
    trend = df["Close"] > sma(df["Close"], int(p["trend_ma"]))
    ent = trend & (df["RSI2"] < p["rsi_buy"])
    ext = df["Close"] > sma(df["Close"], int(p["exit_ma"]))
    return _sim(df, ent, ext, cfg)


def s_bb_revert(df, p, cfg):
    ent = df["Close"] < df["BB_LOW"]
    ext = df["Close"] > df["BB_MID"]
    return _sim(df, ent, ext, cfg, stop_pct=p["stop_pct"] / 100)


def s_macd(df, p, cfg):
    trend = df["Close"] > sma(df["Close"], int(p["trend_ma"]))
    ent = _cross_up(df["MACD"], df["MACD_SIG"]) & trend
    ext = _cross_up(df["MACD_SIG"], df["MACD"])
    return _sim(df, ent, ext, cfg)


def s_minervini(df, p, cfg):
    tt = trend_template_series(df)
    hh = df["High"].rolling(int(p["base_n"])).max().shift(1)
    vol_ok = df["Volume"] > p["vol_mult"] * df["VOL_MA20"]
    ent = tt & (df["Close"] > hh) & vol_ok
    ext = df["Close"] < df["SMA50"]
    return _sim(df, ent, ext, cfg, stop_pct=p["stop_pct"] / 100)


def s_weinstein(df, p, cfg):
    ma_len, sb = stage_params(cfg["interval"])
    st = weinstein_stage(df, ma_len, sb)
    stage = st["stage"]
    ent = (stage == 2) & (stage.shift() != 2)
    ext = df["Close"] < st["ma"]
    return _sim(df, ent, ext, cfg)


def s_darvas(df, p, cfg):
    n = int(p["box_n"])
    top = df["High"].rolling(n).max().shift(1)
    bottom = df["Low"].rolling(n).min().shift(1)
    narrow = (top / bottom - 1) < p["max_box_pct"] / 100
    ent = narrow & (df["Close"] > top) & (df["Volume"] > df["VOL_MA20"])
    ext = df["Close"] < bottom
    return _sim(df, ent, ext, cfg)


def s_livermore(df, p, cfg):
    """제시 리버모어: 50일 피벗(신고가) 거래량 돌파 매수, 20일선 이탈 또는 -8% 손절."""
    hh = df["High"].rolling(int(p["pivot_n"])).max().shift(1)
    vol_ok = df["Volume"] > p["vol_mult"] * df["VOL_MA20"]
    ent = (df["Close"] > hh) & vol_ok
    ext = df["Close"] < df["SMA20"]
    return _sim(df, ent, ext, cfg, stop_pct=p["stop_pct"] / 100)


def s_oneil(df, p, cfg):
    """윌리엄 오닐: 52주 신고가 근접(-15% 이내) + 50일선 위 + 거래량 급증(1.5배) 20일 돌파, -7% 손절/50일선 이탈."""
    hi52 = df["High"].rolling(252, min_periods=120).max().shift(1)
    hh20 = df["High"].rolling(int(p["base_n"])).max().shift(1)
    near_hi = df["Close"] >= hi52 * (1 - p["near_hi_pct"] / 100)
    vol_ok = df["Volume"] > p["vol_mult"] * df["VOL_MA20"]
    ent = near_hi & (df["Close"] > df["SMA50"]) & (df["Close"] > hh20) & vol_ok
    ext = df["Close"] < df["SMA50"]
    return _sim(df, ent, ext, cfg, stop_pct=p["stop_pct"] / 100)


def s_qullamaggie(df, p, cfg):
    """크리스티안 쿨라매기: 60일 저점 대비 +30% 이상 급등 주도주가 EMA10>EMA20 위 5일 고점 돌파 시 매수, EMA10 이탈 매도."""
    lo60 = df["Low"].rolling(60, min_periods=40).min().shift(1)
    strong = df["Close"] >= lo60 * (1 + p["min_gain_pct"] / 100)
    ema_ok = (df["EMA10"] > df["EMA20"]) & (df["Close"] > df["EMA10"])
    hh5 = df["High"].rolling(int(p["break_n"])).max().shift(1)
    ent = strong & ema_ok & (df["Close"] > hh5) & (df["Volume"] > df["VOL_MA20"])
    ext = df["Close"] < df["EMA10"]
    return _sim(df, ent, ext, cfg, stop_pct=p["stop_pct"] / 100)


def s_vwap_pullback(df, p, cfg):
    if "VWAP" not in df:
        return []
    up = (df["EMA9"] > df["EMA20"]) & (df["Close"] > df["VWAP"])
    touch = df["Low"] <= df["VWAP"] * (1 + p["touch_pct"] / 100)
    ent = up & touch & (df["Close"] > df["Open"])
    ext = df["Close"] < df["VWAP"]
    return simulate_signals(
        df, ent, ext, fee=cfg["fee"], stop_pct=(cfg.get("stop_pct") or p["stop_pct"] / 100),
        take_pct=p["take_pct"] / 100, eod_exit=True,
    )


# ---------------- 맞춤 체결형 전략 ----------------
def s_vol_breakout(df, p, cfg):
    """래리 윌리엄스 변동성 돌파: 시가 + k×전일범위 돌파 시 매수, 다음날 시가 매도."""
    o, h, l, c = (df[k].to_numpy(float) for k in ("Open", "High", "Low", "Close"))
    k = p["k"]
    ma = sma(df["Close"], int(p["ma_filter"])).to_numpy(float) if p["ma_filter"] > 0 else None
    trades = []
    for i in range(1, len(df) - 1):
        target = o[i] + k * (h[i - 1] - l[i - 1])
        if ma is not None and (np.isnan(ma[i - 1]) or o[i] < ma[i - 1]):
            continue
        if h[i] >= target:
            entry = max(target, o[i])
            stop = entry * (1 - cfg["stop_pct"]) if cfg.get("stop_pct") else None
            if stop and l[i] <= stop:
                trades.append(Trade(i, i, entry, stop, "손절"))
            else:
                trades.append(Trade(i, i + 1, entry, o[i + 1], "익일 시가 청산"))
    return _finalize(trades, cfg["fee"])


def s_orb(df, p, cfg):
    """오프닝 레인지 돌파: 장 초반 N분 고가 돌파 매수, 레인지 저가 손절, R배수 익절 또는 장마감 청산."""
    if not cfg.get("intraday"):
        return []
    minutes = {"1m": 1, "2m": 2, "5m": 5, "15m": 15, "30m": 30, "60m": 60}.get(cfg["interval"], 5)
    n_bars = max(1, int(round(p["or_minutes"] / minutes)))
    o, h, l, c = (df[k].to_numpy(float) for k in ("Open", "High", "Low", "Close"))
    dates = np.array(df.index.date)
    trades = []
    starts = np.r_[0, np.where(dates[1:] != dates[:-1])[0] + 1, len(df)]
    for s, e in zip(starts[:-1], starts[1:]):
        if e - s <= n_bars + 1:
            continue
        orh, orl = h[s: s + n_bars].max(), l[s: s + n_bars].min()
        risk = orh - orl
        if risk <= 0:
            continue
        for i in range(s + n_bars, e):
            if h[i] > orh:
                entry = max(orh, o[i])
                stop = orl if p["stop_mode"] == 0 else (orh + orl) / 2
                target = entry + p["r_mult"] * (entry - stop)
                exit_i, exit_p, why = e - 1, c[e - 1], "장마감 청산"
                for j in range(i, e):
                    if l[j] <= stop and j > i or (j == i and c[j] < stop):
                        exit_i, exit_p, why = j, min(stop, o[j]) if j > i else stop, "손절"
                        break
                    if h[j] >= target:
                        exit_i, exit_p, why = j, max(target, o[j]) if j > i else target, "익절"
                        break
                trades.append(Trade(i, exit_i, entry, exit_p, why))
                break
    return _finalize(trades, cfg["fee"])


# tf: "daily"=일/주봉, "intraday"=분봉, "all"
STRATEGIES = {
    "rsi2": {
        "name": "RSI(2) 눌림 매수 (래리 코너스)", "tf": "all", "func": s_rsi2,
        "params": {"trend_ma": 200, "rsi_buy": 10, "exit_ma": 5},
        "desc": "장기 상승 추세(200MA 위)에서 RSI(2)가 10 미만으로 과매도되면 매수, 5MA 위로 회복 시 매도. 높은 승률로 유명한 평균회귀 전략.",
    },
    "vol_breakout": {
        "name": "변동성 돌파 (래리 윌리엄스)", "tf": "daily", "func": s_vol_breakout,
        "params": {"k": 0.5, "ma_filter": 5},
        "desc": "당일 시가 + k×전일 변동폭을 돌파하면 매수, 다음날 시가 매도. 이동평균 필터(시가가 MA 위일 때만)로 노이즈 감소.",
    },
    "turtle": {
        "name": "터틀 트레이딩 (리처드 데니스)", "tf": "all", "func": s_turtle,
        "params": {"entry_n": 20, "exit_n": 10, "atr_stop": 2.0},
        "desc": "20봉 최고가 돌파 매수, 10봉 최저가 이탈 매도, 2N(ATR) 손절. 승률은 낮지만 큰 추세에서 큰 수익.",
    },
    "minervini": {
        "name": "트렌드 템플릿 돌파 (마크 미너비니)", "tf": "daily", "func": s_minervini,
        "params": {"base_n": 20, "vol_mult": 1.4, "stop_pct": 8},
        "desc": "트렌드 템플릿 7조건 충족 + 베이스 고점 거래량 돌파 시 매수, 50일선 이탈 또는 -8% 손절.",
    },
    "weinstein": {
        "name": "2단계 진입 (스탠 와인스타인)", "tf": "daily", "func": s_weinstein,
        "params": {},
        "desc": "와인스타인 2단계(상승 추세) 전환 시 매수, 30주(150일)선 이탈 시 매도.",
    },
    "darvas": {
        "name": "박스 돌파 (니콜라스 다바스)", "tf": "all", "func": s_darvas,
        "params": {"box_n": 15, "max_box_pct": 15},
        "desc": "좁은 박스(15봉, 폭 15% 이내) 상단을 거래량 동반 돌파 시 매수, 박스 하단 이탈 시 매도.",
    },
    "livermore": {
        "name": "피벗 포인트 돌파 (제시 리버모어)", "tf": "daily", "func": s_livermore,
        "params": {"pivot_n": 50, "vol_mult": 1.3, "stop_pct": 8},
        "desc": "50일 신고가(피벗)를 거래량 1.3배와 함께 돌파하면 매수, 20일선 이탈 또는 -8% 손절.",
    },
    "oneil": {
        "name": "신고가 모멘텀 (윌리엄 오닐)", "tf": "daily", "func": s_oneil,
        "params": {"base_n": 20, "near_hi_pct": 15, "vol_mult": 1.5, "stop_pct": 7},
        "desc": "52주 고점 -15% 이내·50일선 위 강세주가 거래량 1.5배로 20일 고점 돌파 시 매수, -7% 손절 또는 50일선 이탈 매도.",
    },
    "qullamaggie": {
        "name": "급등 주도주 돌파 (쿨라매기)", "tf": "daily", "func": s_qullamaggie,
        "params": {"min_gain_pct": 30, "break_n": 5, "stop_pct": 7},
        "desc": "최근 60일 저점 대비 +30% 이상 급등한 주도주가 10/20EMA 위에서 5일 고점 돌파 시 매수, 10EMA 이탈 매도.",
    },
    "ma_cross": {
        "name": "골든크로스 (이동평균 교차)", "tf": "all", "func": s_ma_cross,
        "params": {"fast": 20, "slow": 60},
        "desc": "단기 이동평균이 장기 이동평균을 상향 돌파하면 매수, 하향 돌파하면 매도. 가장 기본적인 추세추종.",
    },
    "macd": {
        "name": "MACD 시그널 교차 + 추세 필터", "tf": "all", "func": s_macd,
        "params": {"trend_ma": 60},
        "desc": "가격이 60MA 위에 있을 때 MACD가 시그널선을 상향 돌파하면 매수, 하향 돌파 시 매도.",
    },
    "bb_revert": {
        "name": "볼린저 밴드 평균회귀 (존 볼린저)", "tf": "all", "func": s_bb_revert,
        "params": {"stop_pct": 8},
        "desc": "종가가 하단 밴드 아래로 내려가면 매수, 중심선 회복 시 매도. 박스권에서 유리.",
    },
    "orb": {
        "name": "오프닝 레인지 돌파 (ORB, 단타)", "tf": "intraday", "func": s_orb,
        "params": {"or_minutes": 30, "r_mult": 2.0, "stop_mode": 0},
        "desc": "장 시작 후 N분 고가를 돌파하면 매수, 레인지 저가(stop_mode=0) 또는 중간값(1) 손절, 2R 익절 또는 장마감 청산.",
    },
    "vwap_pullback": {
        "name": "VWAP 눌림목 (단타)", "tf": "intraday", "func": s_vwap_pullback,
        "params": {"touch_pct": 0.1, "stop_pct": 1.0, "take_pct": 2.0},
        "desc": "EMA9>EMA20 상승 흐름에서 VWAP까지 눌린 후 양봉 지지 시 매수, VWAP 이탈/손절/익절/장마감 청산.",
    },
}


def applicable(key: str, intraday: bool) -> bool:
    tf = STRATEGIES[key]["tf"]
    return tf == "all" or (tf == "intraday") == intraday


def run_strategy(key: str, df: pd.DataFrame, cfg: dict, params: dict | None = None):
    spec = STRATEGIES[key]
    p = {**spec["params"], **(params or {})}
    return spec["func"](df, p, cfg)
