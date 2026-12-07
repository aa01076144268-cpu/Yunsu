"""백테스트 엔진: 신호 기반 시뮬레이터 + 성과 지표."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class Trade:
    entry_idx: int
    exit_idx: int
    entry_price: float
    exit_price: float
    reason: str
    ret: float = 0.0  # 수수료 차감 후 수익률


def _finalize(trades: list[Trade], fee: float) -> list[Trade]:
    for t in trades:
        t.ret = t.exit_price / t.entry_price * (1 - fee) - 1
    return trades


def simulate_signals(
    df: pd.DataFrame,
    entries: pd.Series,
    exits: pd.Series,
    fee: float = 0.0025,
    stop_pct: float | None = None,
    stop_atr: float | None = None,
    take_pct: float | None = None,
    eod_exit: bool = False,
    max_hold: int | None = None,
) -> list[Trade]:
    """신호는 봉 마감에 확인, 다음 봉 시가에 체결. 손절/익절은 장중 체결 가정."""
    o, h, l, c = (df[k].to_numpy(float) for k in ("Open", "High", "Low", "Close"))
    ent = entries.reindex(df.index).fillna(False).to_numpy(bool)
    ext = exits.reindex(df.index).fillna(False).to_numpy(bool)
    atr_v = df["ATR14"].to_numpy(float) if "ATR14" in df else None
    dates = np.array(df.index.date) if eod_exit else None
    n = len(df)
    trades: list[Trade] = []
    in_pos = False
    entry_i, entry_p, stop, take = 0, 0.0, None, None

    def last_bar_of_day(i: int) -> bool:
        return i == n - 1 or dates[i + 1] != dates[i]

    for i in range(1, n):
        if not in_pos and ent[i - 1]:
            if eod_exit and dates[i] != dates[i - 1]:
                pass  # 전일 신호로 다음날 진입하지 않음 (당일 청산 원칙)
            else:
                in_pos, entry_i, entry_p = True, i, o[i]
                stop = None
                if stop_pct:
                    stop = entry_p * (1 - stop_pct)
                if stop_atr and atr_v is not None and not np.isnan(atr_v[i - 1]):
                    s2 = entry_p - stop_atr * atr_v[i - 1]
                    stop = max(stop, s2) if stop else s2
                take = entry_p * (1 + take_pct) if take_pct else None
                if l[i] <= (stop or -1):
                    trades.append(Trade(entry_i, i, entry_p, stop, "손절"))
                    in_pos = False
                    continue
                if eod_exit and last_bar_of_day(i):
                    trades.append(Trade(entry_i, i, entry_p, c[i], "장마감 청산"))
                    in_pos = False
                continue
        if in_pos:
            px, why = None, ""
            if ext[i - 1]:
                px, why = o[i], "청산 신호"
            elif stop is not None and o[i] <= stop:
                px, why = o[i], "손절(갭)"
            elif stop is not None and l[i] <= stop:
                px, why = stop, "손절"
            elif take is not None and h[i] >= take:
                px, why = max(o[i], take), "익절"
            elif max_hold and i - entry_i >= max_hold:
                px, why = c[i], "보유기간 만료"
            elif eod_exit and last_bar_of_day(i):
                px, why = c[i], "장마감 청산"
            if px is not None:
                trades.append(Trade(entry_i, i, entry_p, px, why))
                in_pos = False
    if in_pos:
        trades.append(Trade(entry_i, n - 1, entry_p, c[-1], "보유중(평가)"))
    return _finalize(trades, fee)


def equity_from_trades(df: pd.DataFrame, trades: list[Trade]) -> pd.Series:
    c = df["Close"].to_numpy(float)
    n = len(c)
    eq = np.ones(n)
    cash, last = 1.0, 0
    for t in sorted(trades, key=lambda x: x.entry_idx):
        eq[last: t.entry_idx] = cash
        for j in range(t.entry_idx, t.exit_idx):
            eq[j] = cash * c[j] / t.entry_price
        cash *= 1 + t.ret
        last = t.exit_idx
    eq[last:] = cash
    return pd.Series(eq, index=df.index)


def bars_per_year(df: pd.DataFrame, interval: str) -> float:
    if interval == "1d":
        return 252.0
    if interval == "1wk":
        return 52.0
    per_day = pd.Series(df.index.date).value_counts().median()
    return float(per_day) * 252.0


def compute_metrics(df: pd.DataFrame, trades: list[Trade], interval: str) -> dict:
    eq = equity_from_trades(df, trades)
    rets = np.array([t.ret for t in trades])
    n = len(rets)
    wins, losses = rets[rets > 0], rets[rets <= 0]
    years = max((df.index[-1] - df.index[0]).total_seconds() / (365.25 * 86400), 1e-9)
    total = eq.iloc[-1] - 1
    bar_ret = eq.pct_change().fillna(0)
    bpy = bars_per_year(df, interval)
    sharpe = bar_ret.mean() / bar_ret.std() * np.sqrt(bpy) if bar_ret.std() > 0 else 0.0
    mdd = float((eq / eq.cummax() - 1).min())
    in_bars = sum(max(t.exit_idx - t.entry_idx, 1) for t in trades)
    # 최대 연속 손실
    streak = mx = 0
    for r in rets:
        streak = streak + 1 if r <= 0 else 0
        mx = max(mx, streak)
    avg_w = wins.mean() if len(wins) else 0.0
    avg_l = losses.mean() if len(losses) else 0.0
    t_stat = rets.mean() / rets.std(ddof=1) * np.sqrt(n) if n > 2 and rets.std(ddof=1) > 0 else 0.0
    bh = df["Close"].iloc[-1] / df["Open"].iloc[0] - 1
    return {
        "거래수": n,
        "승률(%)": len(wins) / n * 100 if n else 0.0,
        "평균수익(%)": avg_w * 100,
        "평균손실(%)": avg_l * 100,
        "손익비": abs(avg_w / avg_l) if avg_l else (np.inf if avg_w else 0.0),
        "기대값(%)": rets.mean() * 100 if n else 0.0,
        "PF": wins.sum() / abs(losses.sum()) if losses.sum() != 0 else (np.inf if len(wins) else 0.0),
        "총수익률(%)": total * 100,
        "연환산(%)": ((1 + total) ** (1 / years) - 1) * 100 if total > -1 else -100.0,
        "MDD(%)": mdd * 100,
        "샤프": float(sharpe),
        "시장노출(%)": in_bars / len(df) * 100,
        "최대연속손실": mx,
        "신뢰도(t)": float(t_stat),
        "단순보유(%)": bh * 100,
        "_equity": eq,
    }


def split_metrics(df: pd.DataFrame, trades: list[Trade], interval: str, split: float = 0.7):
    """앞 70%(학습) / 뒤 30%(검증) 구간별 성과 → 과최적화 점검."""
    cut = int(len(df) * split)
    a = [t for t in trades if t.entry_idx < cut]
    b = [t for t in trades if t.entry_idx >= cut]

    def quick(ts):
        if not ts:
            return {"거래수": 0, "승률(%)": np.nan, "기대값(%)": np.nan}
        r = np.array([t.ret for t in ts])
        return {"거래수": len(r), "승률(%)": (r > 0).mean() * 100, "기대값(%)": r.mean() * 100}

    return quick(a), quick(b)
