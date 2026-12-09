"""기술적 지표 계산."""
from __future__ import annotations

import numpy as np
import pandas as pd


def sma(s: pd.Series, n: int) -> pd.Series:
    return s.rolling(n, min_periods=n).mean()


def ema(s: pd.Series, n: int) -> pd.Series:
    return s.ewm(span=n, adjust=False, min_periods=n).mean()


def rsi(close: pd.Series, n: int = 14) -> pd.Series:
    d = close.diff()
    gain = d.clip(lower=0.0)
    loss = (-d).clip(lower=0.0)
    ag = gain.ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    al = loss.ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    out = 100 - 100 / (1 + ag / al)
    return out.where(al != 0, 100.0)


def macd(close: pd.Series, fast=12, slow=26, signal=9):
    line = ema(close, fast) - ema(close, slow)
    sig = line.ewm(span=signal, adjust=False).mean()
    return line, sig, line - sig


def bollinger(close: pd.Series, n=20, k=2.0):
    mid = sma(close, n)
    sd = close.rolling(n, min_periods=n).std()
    up, low = mid + k * sd, mid - k * sd
    width = (up - low) / mid
    pctb = (close - low) / (up - low)
    return mid, up, low, width, pctb


def true_range(df: pd.DataFrame) -> pd.Series:
    pc = df["Close"].shift()
    return pd.concat(
        [df["High"] - df["Low"], (df["High"] - pc).abs(), (df["Low"] - pc).abs()], axis=1
    ).max(axis=1)


def atr(df: pd.DataFrame, n: int = 14) -> pd.Series:
    return true_range(df).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()


def adx(df: pd.DataFrame, n: int = 14):
    up = df["High"].diff()
    dn = -df["Low"].diff()
    plus_dm = pd.Series(np.where((up > dn) & (up > 0), up, 0.0), index=df.index)
    minus_dm = pd.Series(np.where((dn > up) & (dn > 0), dn, 0.0), index=df.index)
    atr_ = atr(df, n)
    pdi = 100 * plus_dm.ewm(alpha=1 / n, adjust=False, min_periods=n).mean() / atr_
    mdi = 100 * minus_dm.ewm(alpha=1 / n, adjust=False, min_periods=n).mean() / atr_
    dx = 100 * (pdi - mdi).abs() / (pdi + mdi).replace(0, np.nan)
    return dx.ewm(alpha=1 / n, adjust=False, min_periods=n).mean(), pdi, mdi


def stochastic(df: pd.DataFrame, n=14, d=3):
    ll = df["Low"].rolling(n).min()
    hh = df["High"].rolling(n).max()
    k = 100 * (df["Close"] - ll) / (hh - ll).replace(0, np.nan)
    return k, k.rolling(d).mean()


def obv(df: pd.DataFrame) -> pd.Series:
    sign = np.sign(df["Close"].diff()).fillna(0)
    return (sign * df["Volume"]).cumsum()


def vwap(df: pd.DataFrame) -> pd.Series:
    """일중 VWAP (매일 초기화)."""
    tp = (df["High"] + df["Low"] + df["Close"]) / 3
    key = df.index.date
    cum_pv = (tp * df["Volume"]).groupby(key).cumsum()
    cum_v = df["Volume"].groupby(key).cumsum()
    return cum_pv / cum_v.replace(0, np.nan)


def add_indicators(df: pd.DataFrame, intraday: bool = False) -> pd.DataFrame:
    d = df.copy()
    c = d["Close"]
    for n in (5, 20, 50, 60, 120, 150, 200):
        d[f"SMA{n}"] = sma(c, n)
    d["EMA9"] = ema(c, 9)
    d["EMA10"] = ema(c, 10)
    d["EMA20"] = ema(c, 20)
    d["RSI14"] = rsi(c, 14)
    d["RSI2"] = rsi(c, 2)
    d["MACD"], d["MACD_SIG"], d["MACD_HIST"] = macd(c)
    d["BB_MID"], d["BB_UP"], d["BB_LOW"], d["BB_WIDTH"], d["BB_PCTB"] = bollinger(c)
    d["ATR14"] = atr(d, 14)
    d["ATR_PCT"] = d["ATR14"] / c * 100
    d["ADX"], d["PDI"], d["MDI"] = adx(d, 14)
    d["STOCH_K"], d["STOCH_D"] = stochastic(d)
    d["OBV"] = obv(d)
    d["VOL_MA20"] = sma(d["Volume"], 20)
    if intraday:
        d["VWAP"] = vwap(d)
    return d


def add_daily_indicators_fast(df: pd.DataFrame) -> pd.DataFrame:
    """일봉 스캔 전용 초경량 지표 계산 (10대 트레이더 전략 필수 지표만 계산)."""
    d = df.copy()
    c = d["Close"]
    for n in (5, 20, 50, 60, 150, 200):
        d[f"SMA{n}"] = sma(c, n)
    d["EMA10"] = ema(c, 10)
    d["EMA20"] = ema(c, 20)
    d["RSI2"] = rsi(c, 2)
    d["BB_MID"], d["BB_UP"], d["BB_LOW"], _, _ = bollinger(c)
    d["ATR14"] = atr(d, 14)
    d["VOL_MA20"] = sma(d["Volume"], 20)
    return d
