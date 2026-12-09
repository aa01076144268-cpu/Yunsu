"""일봉 추세·사이클 기반 10대 유명 트레이더 전략별 현재 매수/매도 신호 및 기준가 계산."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .backtest import compute_metrics
from .cycles import weinstein_stage
from .patterns import support_resistance, trend_template, trend_template_series
from .strategies import run_strategy


SIMPLE_STRATEGIES = [
    {
        "key": "weinstein",
        "trader": "Stage-2 추세 전환",
        "title": "150일 이평 국면 돌파",
        "style": "중기 추세",
        "summary": "150일 이동평균선 상향 돌파 및 2단계 상승 국면 진입 시 매수, 150일선 이탈 시 청산",
    },
    {
        "key": "livermore",
        "trader": "50일 피벗 돌파",
        "title": "중기 저항선 거래량 돌파",
        "style": "중기 돌파",
        "summary": "50일 최고가(피벗)를 평균 거래량 1.3배 이상으로 돌파 시 매수, 20일선 이탈 또는 -8% 손절",
    },
    {
        "key": "turtle",
        "trader": "돈치안 채널 돌파",
        "title": "20일 고점 돌파 · 10일 청산",
        "style": "추세 추종",
        "summary": "20일 최고가 돌파 시 매수, 10일 최저가 이탈 또는 2ATR 트레일링 스톱 청산",
    },
    {
        "key": "oneil",
        "trader": "52주 신고가 모멘텀",
        "title": "신고가 근접 대량거래 돌파",
        "style": "주도주 모멘텀",
        "summary": "52주 고점 대비 -15% 이내·50일선 상회 종목이 거래량 1.5배로 20일 고점 돌파 시 매수, -7% 손절",
    },
    {
        "key": "minervini",
        "trader": "정배열 주도주",
        "title": "7팩터 정배열 거래량 돌파",
        "style": "성장주 스윙",
        "summary": "장기 이동평균 정배열 7개 조건 충족 후 거래량 동반 20일 고점 돌파 시 매수, 50일선 이탈/-8% 손절",
    },
    {
        "key": "qullamaggie",
        "trader": "단기 EMA 모멘텀",
        "title": "강세 주도주 단기 돌파",
        "style": "단기 모멘텀",
        "summary": "60일 저점 대비 +30% 이상 강세 종목이 10/20EMA 상단에서 5일 고점 돌파 시 매수, 10EMA 이탈 청산",
    },
    {
        "key": "darvas",
        "trader": "변동성 수축 박스",
        "title": "15일 좁은 박스 상단 돌파",
        "style": "박스 돌파",
        "summary": "15일 가격 변동폭이 15% 이내로 수축된 후 거래량 동반 상단 돌파 시 매수, 박스 하단 이탈 청산",
    },
    {
        "key": "rsi2",
        "trader": "RSI-2 과매도 회귀",
        "title": "상승장 단기 눌림 반등",
        "style": "단기 평균회귀",
        "summary": "200일선 상회 상승 추세에서 RSI(2) 10 미만 과매도 눌림 시 매수, 5일선 회복 시 단기 청산",
    },
    {
        "key": "bb_revert",
        "trader": "볼린저 밴드 회귀",
        "title": "하단 밴드 이탈 반등",
        "style": "박스권 회귀",
        "summary": "종가가 볼린저 하단 밴드를 이탈해 과매도 진입 시 매수, 20일 중심선 회복 시 청산(-8% 손절)",
    },
    {
        "key": "vol_breakout",
        "trader": "변동성 돌파",
        "title": "전일 변동폭 비례 당일 돌파",
        "style": "초단기 스윙",
        "summary": "5일선 상회 상태에서 당일 시가 + 전일 변동폭×0.5 돌파 및 종가 유지 시 매수, 익일 시가 청산",
    },
]


def _fmt_p(v: float, kr: bool) -> str:
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "-"
    return f"{v:,.0f}원" if kr else f"${v:,.2f}"


def _fmt_ret(r: float) -> str:
    return f"{r * 100:+.1f}%"


def _position_status(df: pd.DataFrame, trades: list, key: str) -> tuple[str, str, float | None]:
    """현재 포지션 상태 반환: (status_code, 최근 거래 요약, 진입가)."""
    n = len(df)
    if not trades or key == "vol_breakout":
        return "WAIT", "관망 중", None
    last_t = trades[-1]
    if last_t.reason == "보유중(평가)":
        if last_t.entry_idx >= n - 2:
            return "BUY_NOW", f"최근 진입 ({_fmt_ret(last_t.ret)})", last_t.entry_price
        return "HOLD", f"보유 중 (진입가 대비 {_fmt_ret(last_t.ret)})", last_t.entry_price
    if last_t.exit_idx >= n - 2:
        return "SELL_NOW", f"최근 청산 ({last_t.reason}, {_fmt_ret(last_t.ret)})", None
    return "WAIT", "관망 중", None


GROWTH_THEMES = {
    "반도체 · AI칩", "바이오 · 제약", "로봇 · 자동차", "2차전지 · 소재",
    "AI · 반도체", "AI 소프트웨어 · 빅테크", "양자 · 로봇 · 자율주행",
    "바이오 · 헬스케어", "원자력 · 전력 · 데이터센터",
}


def _quick_metrics(trades: list) -> dict:
    """스캔용 초고속 성과 요약 (equity curve / Sharpe 생략)."""
    n = len(trades)
    if n == 0:
        return {"거래수": 0, "승률(%)": 0.0, "기대값(%)": 0.0, "총수익률(%)": 0.0}
    rets = np.array([t.ret for t in trades], dtype=float)
    return {
        "거래수": n,
        "승률(%)": float((rets > 0).mean() * 100),
        "기대값(%)": float(rets.mean() * 100),
        "총수익률(%)": float((np.prod(1.0 + rets) - 1.0) * 100),
    }


def evaluate_daily_signals(
    df: pd.DataFrame,
    kr: bool,
    fee: float = 0.0025,
    macro: dict | None = None,
    theme: str = "기타",
    fast_scan: bool = False,
) -> dict:
    """일봉 DataFrame에 대해 10대 트레이더 전략 + 거시 경제 환경을 반영한 최종 매수/매도 판단 계산."""
    n = len(df)
    last = df.iloc[-1]
    prev = df.iloc[-2] if n >= 2 else last
    close = float(last["Close"])

    st_df = weinstein_stage(df, 150, 20)
    cur_stage = int(st_df["stage"].iloc[-1])
    ma150 = float(st_df["ma"].iloc[-1]) if pd.notna(st_df["ma"].iloc[-1]) else np.nan

    hh5 = float(df["High"].tail(5).max())
    hh15 = float(df["High"].tail(15).max())
    ll15 = float(df["Low"].tail(15).min())
    hh20 = float(df["High"].tail(20).max())
    ll10 = float(df["Low"].tail(10).min())
    hh50 = float(df["High"].tail(50).max())
    hi52 = float(df["High"].tail(252).max())
    lo60 = float(df["Low"].tail(60).min())

    sma5 = float(last["SMA5"]) if pd.notna(last.get("SMA5")) else np.nan
    sma20 = float(last["SMA20"]) if pd.notna(last.get("SMA20")) else np.nan
    sma50 = float(last["SMA50"]) if pd.notna(last.get("SMA50")) else np.nan
    sma60 = float(last["SMA60"]) if pd.notna(last.get("SMA60")) else np.nan
    sma200 = float(last["SMA200"]) if pd.notna(last.get("SMA200")) else np.nan
    ema10 = float(last["EMA10"]) if pd.notna(last.get("EMA10")) else np.nan
    ema20 = float(last["EMA20"]) if pd.notna(last.get("EMA20")) else np.nan
    bb_low = float(last["BB_LOW"]) if pd.notna(last.get("BB_LOW")) else np.nan
    bb_mid = float(last["BB_MID"]) if pd.notna(last.get("BB_MID")) else np.nan
    rsi2 = float(last["RSI2"]) if pd.notna(last.get("RSI2")) else np.nan
    atr14 = float(last["ATR14"]) if pd.notna(last.get("ATR14")) else np.nan
    vol_ma20 = float(last["VOL_MA20"]) if pd.notna(last.get("VOL_MA20")) else np.nan
    vol_now = float(last["Volume"])

    tt = trend_template(df)
    tt_now = bool(trend_template_series(df).iloc[-1])

    cfg = {"fee": fee, "stop_pct": None, "eod_exit": False, "intraday": False, "interval": "1d"}
    cards = []

    for spec in SIMPLE_STRATEGIES:
        key = spec["key"]
        trades = run_strategy(key, df, cfg)
        metrics = _quick_metrics(trades) if fast_scan else compute_metrics(df, trades, "1d")
        status, note, entry_p = _position_status(df, trades, key)
        action_guide = ""
        buy_target_str = "-"
        sell_target_str = "-"
        ref_buy_p = entry_p if entry_p else close

        if key == "weinstein":
            prev_stage = int(st_df["stage"].iloc[-2]) if n >= 2 else cur_stage
            if status in ("WAIT", "SELL_NOW") and cur_stage == 2 and prev_stage != 2:
                status = "BUY_NOW"
                note = "오늘 2단계(상승 추세) 진입 신호!"
            elif status == "HOLD" and pd.notna(ma150) and close < ma150:
                status = "SELL_NOW"
                note = "150일선 이탈 → 매도 신호"

            buy_target_str = f"진입 {_fmt_p(entry_p, kr)}" if (status == "HOLD" and entry_p) else (f"{_fmt_p(close, kr)} (신호)" if status == "BUY_NOW" else f"{_fmt_p(ma150, kr)} 돌파")
            sell_target_str = f"{_fmt_p(ma150, kr)} 이탈"
            if status in ("BUY_NOW", "HOLD"):
                action_guide = f"150일선({_fmt_p(ma150, kr)}) 아래로 내려가면 매도"
            elif cur_stage == 2:
                action_guide = f"현재 2단계 상승 중 · 150일선({_fmt_p(ma150, kr)}) 위 유지 시 긍정적"
            else:
                action_guide = f"150일선({_fmt_p(ma150, kr)}) 돌파 및 상승 전환 시 매수"

        elif key == "livermore":
            hh50_prev = float(df["High"].iloc[-51:-1].max()) if n > 51 else hh50
            vol_ok = pd.notna(vol_ma20) and vol_now > 1.3 * vol_ma20
            if status in ("WAIT", "SELL_NOW") and close > hh50_prev and vol_ok:
                status = "BUY_NOW"
                note = f"50일 피벗({_fmt_p(hh50_prev, kr)}) 거래량 돌파!"
            elif status == "HOLD" and pd.notna(sma20) and close < sma20:
                status = "SELL_NOW"
                note = f"20일선({_fmt_p(sma20, kr)}) 이탈 → 매도"

            b_ref = entry_p if (status == "HOLD" and entry_p) else (close if status == "BUY_NOW" else hh50)
            stop8 = b_ref * 0.92
            sell_lv = max(sma20, stop8) if (pd.notna(sma20) and sma20 < b_ref) else stop8
            buy_target_str = f"진입 {_fmt_p(entry_p, kr)}" if (status == "HOLD" and entry_p) else (f"{_fmt_p(close, kr)} (신호)" if status == "BUY_NOW" else f"{_fmt_p(hh50, kr)} 돌파")
            sell_target_str = f"{_fmt_p(sell_lv, kr)} 이탈"
            if status in ("BUY_NOW", "HOLD"):
                action_guide = f"20일선({_fmt_p(sma20, kr)}) 이탈 또는 손절가({_fmt_p(stop8, kr)}) 시 매도"
            else:
                dist = (hh50 / close - 1) * 100
                action_guide = f"50일 피벗 {_fmt_p(hh50, kr)} (+{max(dist, 0):.1f}%) 거래량 동반 돌파 시 매수"

        elif key == "turtle":
            hh20_prev = float(df["High"].iloc[-21:-1].max()) if n > 21 else hh20
            ll10_prev = float(df["Low"].iloc[-11:-1].min()) if n > 11 else ll10
            if status in ("WAIT", "SELL_NOW") and close > hh20_prev:
                status = "BUY_NOW"
                note = f"20일 고점({_fmt_p(hh20_prev, kr)}) 돌파!"
            elif status == "HOLD" and close < ll10_prev:
                status = "SELL_NOW"
                note = f"10일 저점({_fmt_p(ll10_prev, kr)}) 이탈!"

            b_ref = entry_p if (status == "HOLD" and entry_p) else (close if status == "BUY_NOW" else hh20)
            stop_atr = (b_ref - 2 * atr14) if pd.notna(atr14) else b_ref * 0.93
            stop_line = max(ll10, stop_atr)
            buy_target_str = f"진입 {_fmt_p(entry_p, kr)}" if (status == "HOLD" and entry_p) else (f"{_fmt_p(close, kr)} (신호)" if status == "BUY_NOW" else f"{_fmt_p(hh20, kr)} 돌파")
            sell_target_str = f"{_fmt_p(stop_line, kr)} 이탈"
            if status in ("BUY_NOW", "HOLD"):
                action_guide = f"10일 저점({_fmt_p(ll10, kr)}) 또는 손절가({_fmt_p(stop_line, kr)}) 이탈 시 매도"
            else:
                dist = (hh20 / close - 1) * 100
                action_guide = f"20일 최고가 {_fmt_p(hh20, kr)} (+{max(dist, 0):.1f}%) 돌파 시 매수"

        elif key == "oneil":
            hh20_prev = float(df["High"].iloc[-21:-1].max()) if n > 21 else hh20
            near_hi = close >= hi52 * 0.85
            above50 = pd.notna(sma50) and close > sma50
            vol_ok = pd.notna(vol_ma20) and vol_now > 1.5 * vol_ma20
            if status in ("WAIT", "SELL_NOW") and near_hi and above50 and close > hh20_prev and vol_ok:
                status = "BUY_NOW"
                note = "52주 고점 근접 + 대량 거래 돌파!"
            elif status == "HOLD" and pd.notna(sma50) and close < sma50:
                status = "SELL_NOW"
                note = f"50일선({_fmt_p(sma50, kr)}) 이탈 → 매도"

            buy_lv = max(hh20, sma50) if pd.notna(sma50) else hh20
            b_ref = entry_p if (status == "HOLD" and entry_p) else (close if status == "BUY_NOW" else buy_lv)
            stop7 = b_ref * 0.93
            sell_lv = max(sma50, stop7) if (pd.notna(sma50) and sma50 < b_ref) else stop7
            buy_target_str = f"진입 {_fmt_p(entry_p, kr)}" if (status == "HOLD" and entry_p) else (f"{_fmt_p(close, kr)} (신호)" if status == "BUY_NOW" else f"{_fmt_p(buy_lv, kr)} 돌파")
            sell_target_str = f"{_fmt_p(sell_lv, kr)} (-7%/50선)"
            if status in ("BUY_NOW", "HOLD"):
                action_guide = f"50일선({_fmt_p(sma50, kr)}) 이탈 또는 -7% 손절({_fmt_p(stop7, kr)})"
            elif near_hi and above50:
                action_guide = f"신고가 근접! {_fmt_p(hh20, kr)} 대량거래(1.5배) 돌파 시 매수"
            else:
                gap52 = (close / hi52 - 1) * 100
                action_guide = f"52주 고점 대비 {gap52:.1f}% · 50일선({_fmt_p(sma50, kr)}) 위 강세 전환 대기"

        elif key == "minervini":
            hh20_prev = float(df["High"].iloc[-21:-1].max()) if n > 21 else hh20
            vol_ok = pd.notna(vol_ma20) and vol_now > 1.4 * vol_ma20
            if status in ("WAIT", "SELL_NOW") and tt_now and close > hh20_prev and vol_ok:
                status = "BUY_NOW"
                note = "정배열 7/7 + 거래량 동반 돌파!"
            elif status == "HOLD" and pd.notna(sma50) and close < sma50:
                status = "SELL_NOW"
                note = f"50일선({_fmt_p(sma50, kr)}) 이탈 → 매도"

            buy_lv = max(hh20, sma50) if pd.notna(sma50) else hh20
            b_ref = entry_p if (status == "HOLD" and entry_p) else (close if status == "BUY_NOW" else buy_lv)
            stop8 = b_ref * 0.92
            sell_lv = max(sma50, stop8) if (pd.notna(sma50) and sma50 < b_ref) else stop8
            buy_target_str = f"진입 {_fmt_p(entry_p, kr)}" if (status == "HOLD" and entry_p) else (f"{_fmt_p(close, kr)} (신호)" if status == "BUY_NOW" else f"{_fmt_p(buy_lv, kr)} 돌파")
            sell_target_str = f"{_fmt_p(sell_lv, kr)} (-8%/50선)"
            if status in ("BUY_NOW", "HOLD"):
                action_guide = f"50일선({_fmt_p(sma50, kr)}) 이탈 또는 손절가({_fmt_p(stop8, kr)}) 시 매도"
            elif tt["ok"]:
                action_guide = f"추세 조건 7/7 충족! {_fmt_p(hh20, kr)} 거래량 돌파 시 매수"
            else:
                action_guide = f"주도주 정배열 조건 {tt['passed']}/7 충족 (7/7 만족 전까지 대기)"

        elif key == "qullamaggie":
            hh5_prev = float(df["High"].iloc[-6:-1].max()) if n > 6 else hh5
            gain60 = (close / lo60 - 1) * 100 if lo60 > 0 else 0.0
            ema_ok = pd.notna(ema10) and pd.notna(ema20) and ema10 > ema20 and close > ema10
            vol_ok = pd.notna(vol_ma20) and vol_now > vol_ma20
            if status in ("WAIT", "SELL_NOW") and gain60 >= 30 and ema_ok and close > hh5_prev and vol_ok:
                status = "BUY_NOW"
                note = f"60일 +{gain60:.0f}% 급등주 5일 고점 돌파!"
            elif status == "HOLD" and pd.notna(ema10) and close < ema10:
                status = "SELL_NOW"
                note = f"10EMA({_fmt_p(ema10, kr)}) 이탈 → 매도"

            buy_target_str = f"진입 {_fmt_p(entry_p, kr)}" if (status == "HOLD" and entry_p) else (f"{_fmt_p(close, kr)} (신호)" if status == "BUY_NOW" else f"{_fmt_p(hh5, kr)} 돌파")
            sell_target_str = f"{_fmt_p(ema10, kr)} 이탈"
            if status in ("BUY_NOW", "HOLD"):
                action_guide = f"10EMA({_fmt_p(ema10, kr)}) 종가 이탈 시 매도"
            elif gain60 >= 30 and ema_ok:
                action_guide = f"강세 모멘텀(+{gain60:.0f}%)! 5일 고점 {_fmt_p(hh5, kr)} 돌파 시 매수"
            else:
                action_guide = f"60일 저점 대비 +{gain60:.0f}% (강한 주도주 +30% & 10EMA 위 대기)"

        elif key == "darvas":
            hh15_prev = float(df["High"].iloc[-16:-1].max()) if n > 16 else hh15
            ll15_prev = float(df["Low"].iloc[-16:-1].min()) if n > 16 else ll15
            box_pct = (hh15_prev / ll15_prev - 1) * 100 if ll15_prev > 0 else 99.0
            vol_ok = pd.notna(vol_ma20) and vol_now > vol_ma20
            if status in ("WAIT", "SELL_NOW") and box_pct < 15 and close > hh15_prev and vol_ok:
                status = "BUY_NOW"
                note = f"좁은 박스({box_pct:.1f}%) 상단 돌파!"
            elif status == "HOLD" and close < ll15_prev:
                status = "SELL_NOW"
                note = f"박스 하단({_fmt_p(ll15_prev, kr)}) 이탈 → 매도"

            buy_target_str = f"진입 {_fmt_p(entry_p, kr)}" if (status == "HOLD" and entry_p) else (f"{_fmt_p(close, kr)} (신호)" if status == "BUY_NOW" else f"{_fmt_p(hh15, kr)} 상단")
            sell_target_str = f"{_fmt_p(ll15, kr)} 하단"
            if status in ("BUY_NOW", "HOLD"):
                action_guide = f"15일 박스 하단({_fmt_p(ll15, kr)}) 이탈 시 매도"
            else:
                cur_box = (hh15 / ll15 - 1) * 100 if ll15 > 0 else 99.0
                if cur_box < 15:
                    action_guide = f"좁은 박스({cur_box:.1f}%) 형성 중 · 상단 {_fmt_p(hh15, kr)} 돌파 시 매수"
                else:
                    action_guide = f"현재 박스 폭 {cur_box:.1f}% (15% 이내로 좁혀질 때까지 대기)"

        elif key == "rsi2":
            above200 = pd.notna(sma200) and close > sma200
            if status in ("WAIT", "SELL_NOW") and above200 and pd.notna(rsi2) and rsi2 < 10:
                status = "BUY_NOW"
                note = f"200일선 위 단기 과매도(RSI2={rsi2:.1f}) → 매수!"
            elif status == "HOLD" and pd.notna(sma5) and close > sma5:
                status = "SELL_NOW"
                note = f"5일선({_fmt_p(sma5, kr)}) 회복 → 차익 실현"

            pull_est = float(df["Low"].tail(5).min())
            buy_target_str = (
                f"진입 {_fmt_p(entry_p, kr)}"
                if (status == "HOLD" and entry_p)
                else (f"{_fmt_p(close, kr)} (신호)" if status == "BUY_NOW" else (f"{_fmt_p(pull_est, kr)} 부근" if above200 else f"200선({_fmt_p(sma200, kr)}) 위 대기"))
            )
            sell_target_str = f"익절 {_fmt_p(sma5, kr)}"
            if status in ("BUY_NOW", "HOLD"):
                action_guide = f"5일선({_fmt_p(sma5, kr)}) 위로 올라오면 매도"
            elif not above200:
                action_guide = f"200일선({_fmt_p(sma200, kr)}) 아래라 대기 중 (장기 하락 구간)"
            else:
                action_guide = f"현재 RSI(2)={rsi2:.0f} → 10 아래로 눌릴 때 매수 대기"

        elif key == "bb_revert":
            if status in ("WAIT", "SELL_NOW") and pd.notna(bb_low) and close < bb_low:
                status = "BUY_NOW"
                note = f"볼린저 하단({_fmt_p(bb_low, kr)}) 이탈 과매도 → 반등 매수!"
            elif status == "HOLD" and pd.notna(bb_mid) and close > bb_mid:
                status = "SELL_NOW"
                note = f"볼린저 중심선({_fmt_p(bb_mid, kr)}) 회복 → 매도"

            b_ref = entry_p if (status == "HOLD" and entry_p) else (close if status == "BUY_NOW" else (bb_low if pd.notna(bb_low) else close))
            stop8 = b_ref * 0.92
            buy_target_str = f"진입 {_fmt_p(entry_p, kr)}" if (status == "HOLD" and entry_p) else (f"{_fmt_p(close, kr)} (신호)" if status == "BUY_NOW" else f"{_fmt_p(bb_low, kr)} 이하")
            sell_target_str = f"익절 {_fmt_p(bb_mid, kr)} / 손절 {_fmt_p(stop8, kr)}"
            if status in ("BUY_NOW", "HOLD"):
                action_guide = f"중심선({_fmt_p(bb_mid, kr)}) 도달 시 익절 / 손절 {_fmt_p(stop8, kr)}"
            else:
                action_guide = f"하단 밴드 {_fmt_p(bb_low, kr)} 아래로 과매도 시 반등 매수"

        elif key == "vol_breakout":
            prev_rng = float(prev["High"] - prev["Low"])
            today_target = float(last["Open"]) + 0.5 * prev_rng
            prev_ma5 = float(prev["SMA5"]) if pd.notna(prev.get("SMA5")) else np.nan
            ma5_ok = pd.notna(prev_ma5) and float(last["Open"]) >= prev_ma5
            hit_today = ma5_ok and float(last["High"]) >= today_target and close >= today_target
            next_rng = float(last["High"] - last["Low"])
            est_next_buy = close + 0.5 * next_rng
            if hit_today:
                status = "BUY_NOW"
                note = f"오늘 기준가({_fmt_p(today_target, kr)}) 돌파 유지 → 내일 시가 매도"
                action_guide = "내일 장 시작 시가(시초가)에 매도"
                buy_target_str = f"{_fmt_p(today_target, kr)} (돌파)"
                sell_target_str = "익일 시초가 매도"
            elif not ma5_ok:
                status = "WAIT"
                note = f"시가가 5일선({_fmt_p(prev_ma5, kr)}) 아래라 진입 안 함"
                action_guide = f"5일선({_fmt_p(sma5, kr)}) 위에서 시가 + {_fmt_p(0.5 * next_rng, kr)} 돌파 시 매수"
                buy_target_str = f"예상 {_fmt_p(est_next_buy, kr)}"
                sell_target_str = "익일 시초가 매도"
            else:
                status = "WAIT"
                note = f"오늘 기준가 {_fmt_p(today_target, kr)} 미달"
                action_guide = f"다음 거래일: 시가 + {_fmt_p(0.5 * next_rng, kr)} 돌파 시 매수"
                buy_target_str = f"예상 {_fmt_p(est_next_buy, kr)}"
                sell_target_str = "익일 시초가 매도"

        cards.append(
            {
                **spec,
                "status": status,
                "note": note,
                "action_guide": action_guide,
                "buy_target": buy_target_str,
                "sell_target": sell_target_str,
                "trades": trades,
                "metrics": metrics,
            }
        )

    # 종합 판단 계산 (10대 트레이더 + 거시 경제 환경 반영)
    n_buy = sum(1 for c in cards if c["status"] == "BUY_NOW")
    n_hold = sum(1 for c in cards if c["status"] == "HOLD")
    n_sell = sum(1 for c in cards if c["status"] == "SELL_NOW")

    m_score = int(macro["score"]) if macro else 0
    by_name = macro.get("by_name", {}) if macro else {}
    tnx = by_name.get("미 10년물 금리")
    vix = by_name.get("VIX (공포지수)")
    fx = by_name.get("원/달러 환율")
    high_rate = bool(tnx and tnx["last"] >= 4.75)
    high_vix = bool(vix and vix["last"] >= 20)
    high_fx = bool(kr and fx and fx["last"] >= 1400)
    rate_sensitive = theme in GROWTH_THEMES

    macro_notes: list[str] = []
    if macro:
        w_title = macro["weather"][0]
        if m_score >= 25:
            macro_notes.append(f"거시 환경 양호({w_title}) → 추세·돌파 신뢰도 높음")
        elif m_score < -35:
            macro_notes.append(f"거시 역풍({w_title}, {m_score:+d}점) → 보수적 기준 적용(소액·짧은 대응)")
        elif m_score < -10:
            macro_notes.append(f"거시 경계({w_title}, {m_score:+d}점) → 분할 매수·엄격한 손절 필요")
        else:
            macro_notes.append(f"거시 혼조({w_title}) → 종목 선별 대응")
        if high_rate and rate_sensitive:
            macro_notes.append(f"고금리(미10년물 {tnx['last']:.2f}%)로 성장/기술주 변동성 확대 유의")
        if high_vix:
            macro_notes.append(f"VIX {vix['last']:.1f} 경계 구간 → 손절선 타이트하게 관리")
        if high_fx:
            macro_notes.append(f"원/달러 {fx['last']:,.0f}원 고환율 → 외국인 수급 변동 유의")
    macro_summary = " · ".join(macro_notes) if macro_notes else "거시 중립 기준"

    if cur_stage == 4 and n_buy == 0:
        verdict = (
            "진입 보류 · 하락 추세 (Stage 4)",
            "error",
            "일봉 추세가 4단계(하락 국면)입니다. 추세 반전이 확인될 때까지 현금 비중을 유지하는 방어적 대응이 유효합니다.",
        )
    elif cur_stage == 4 and n_buy >= 1:
        verdict = (
            "하락 추세 내 단기 반등 시그널 (보수적 접근)",
            "warning",
            f"장기 추세는 하락(4단계)이나 {n_buy}개 퀀트 모델에서 단기 과매도 반등 시그널이 감지되었습니다. 단기 트레이딩 또는 관망을 권장합니다.",
        )
    elif m_score < -35 and n_buy >= 1:
        if cur_stage == 2 and n_buy >= 2:
            verdict = (
                "매수 시그널 · 거시 역풍 돌파 (분할 진입)",
                "success",
                f"거시 지표는 약세({m_score:+d}점)이나 2단계 상승 추세에서 {n_buy}개 모델이 동시 매수 시그널을 발생시켰습니다. 평소 절반 이하 비중으로 분할 진입을 권장합니다.",
            )
        else:
            verdict = (
                "단기 매수 시그널 · 거시 경계 (비중 축소)",
                "warning",
                f"{n_buy}개 모델에서 매수 시그널이 발생했으나 거시 환경이 약세({m_score:+d}점)입니다. 추격 매수를 자제하고 소액·단기 관점으로 제한 대응하세요.",
            )
    elif n_buy >= 2 or (cur_stage == 2 and n_buy >= 1):
        extra = " 거시 경계 구간이므로 분할 진입 및 손절 기준 준수가 필요합니다." if m_score < -10 else ""
        verdict = (
            "매수 시그널 포착",
            "success",
            f"10개 정량 모델 중 {n_buy}개 매수 시그널, {n_hold}개 포지션 유지 상태입니다.{extra} 하단 진입·손절 기준가를 참고하세요.",
        )
    elif n_sell >= 2 or (cur_stage == 3 and n_sell >= 1) or (m_score < -35 and n_sell >= 1):
        verdict = (
            "매도 · 비중 축소 시그널",
            "warning",
            f"추세 둔화와 함께 {n_sell}개 모델에서 청산 시그널이 발생했습니다. 보유 포지션의 차익 실현 또는 비중 축소를 검토하세요.",
        )
    elif n_hold >= 3 or (cur_stage == 2 and n_hold >= 1):
        if m_score < -35:
            verdict = (
                "포지션 유지 · 거시 역풍 경계 (일부 익절 검토)",
                "warning",
                f"개별 추세는 2단계 상승({n_hold}개 모델 유지)이나 거시 환경이 약세({m_score:+d}점)입니다. 수익 방어를 위해 트레일링 스톱을 상향 조정하세요.",
            )
        else:
            verdict = (
                "상승 추세 유지 구간 (Hold)",
                "info",
                f"2단계 상승 추세가 지속 중이며 {n_hold}개 모델이 포지션을 유지하고 있습니다. 신규 진입은 눌림목 또는 재돌파 시점을 대기하세요.",
            )
    elif cur_stage == 1:
        verdict = (
            "바닥 다지기 · 관망 (Stage 1)",
            "info",
            "하락 이후 매집·횡보 구간(1단계)입니다. 150일 이동평균선 돌파 및 추세 전환 확인 후 접근하는 것이 안전합니다.",
        )
    elif cur_stage == 3:
        verdict = (
            "고점권 경계 · 신규 진입 자제 (Stage 3)",
            "warning",
            "상승 탄력이 둔화된 3단계(분산 가능 구간)입니다. 신규 매수는 보수적으로 보고 지지선 이탈 여부를 점검하세요.",
        )
    else:
        verdict = (
            "중립 · 관망 (시그널 대기)",
            "info",
            "현재 뚜렷한 진입·청산 시그널이 없습니다. 하단 정량 모델별 진입 기준가 도달 여부를 추적하세요.",
        )

    levels = support_resistance(df)
    sup = [l for l in levels if l["type"] == "지지"]
    res = [l for l in levels if l["type"] == "저항"]
    nearest_sup = max(sup, key=lambda l: l["price"]) if sup else None
    nearest_res = min(res, key=lambda l: l["price"]) if res else None
    stop_ref = close - 2 * atr14 if pd.notna(atr14) else close * 0.93

    # 매수 관점 (단기/짧게 vs 스윙 vs 중장기 보유) & 대략적 전망
    long_keys = {"weinstein", "minervini", "oneil", "livermore"}
    swing_keys = {"turtle", "darvas", "qullamaggie"}
    short_keys = {"rsi2", "bb_revert", "vol_breakout"}
    buy_keys = {c["key"] for c in cards if c["status"] == "BUY_NOW"}
    hold_keys = {c["key"] for c in cards if c["status"] == "HOLD"}
    active_keys = buy_keys | hold_keys
    atr_pct = (atr14 / close * 100) if pd.notna(atr14) and close > 0 else 2.0

    if cur_stage == 4 and not buy_keys:
        horizon_short = "관망"
        horizon_tag = "⏸ 관망 (진입 보류)"
        horizon_reason = "일봉 4단계(하락 추세) 구간입니다. 바닥을 미리 잡기보다 150일선 회복 등 추세 전환을 확인한 뒤 접근하세요."
    elif cur_stage == 2 and (bool(active_keys & long_keys) or tt["ok"]):
        if m_score < -35:
            horizon_short = "스윙"
            horizon_tag = "🌊 스윙 · 분할 보유 (거시 약세 반영)"
            horizon_reason = (
                "개별 차트는 2단계 상승 주도주지만 현재 거시 환경이 약세입니다. "
                "무작정 길게 버티기보다 소액 분할로 접근하고 20일선·50일선 기준으로 수익을 지키며 대응하세요."
            )
        else:
            horizon_short = "중장기"
            horizon_tag = "🌳 중장기 추세 보유 (수주 ~ 수개월)"
            horizon_reason = (
                "일봉 2단계 상승 추세와 중장기 추세·주도주 조건이 맞물려 있습니다. "
                "50일선·150일선이 깨지지 않는 한 추세를 길게 끌고 가는 관점이 유리합니다."
            )
    elif buy_keys and buy_keys.issubset(short_keys):
        horizon_short = "단기(짧게)"
        horizon_tag = "⚡ 단기 · 짧게 대응 (1 ~ 5일)"
        if cur_stage == 2 and m_score >= -10:
            horizon_reason = (
                "상승 추세 속 단기 눌림·변동성 돌파 신호입니다. "
                "5일선 회복이나 단기 반등(+3~7%) 구간에서 1차 수익을 챙기고, 일부만 추세로 가져가세요."
            )
        else:
            horizon_reason = (
                "거시 환경이 불안정하거나 장기 상승 추세(2단계)가 미확정인 상태의 단기 반등·돌파 신호입니다. "
                "길게 보유하기보다 짧게 끊어 치고 손절가를 엄격히 지키는 대응이 안전합니다."
            )
    elif bool(active_keys & swing_keys) or (cur_stage in (1, 2, 3) and bool(buy_keys)):
        if cur_stage == 3 or atr_pct >= 5.5 or m_score < -35:
            horizon_short = "단기~스윙"
            horizon_tag = "⚡ 단기~스윙 짧게 대응 (3일 ~ 2주)"
            horizon_reason = (
                "돌파 신호가 나왔으나 거시 약세·고점권(3단계) 또는 높은 변동성 구간입니다. "
                "중장기 보유보다는 10~20일선 이탈 전까지 짧게 수익을 챙기는 전략이 안전합니다."
            )
        else:
            horizon_short = "스윙"
            horizon_tag = "🌊 스윙 대응 (1 ~ 4주)"
            horizon_reason = (
                "돌파·추세 파동을 노리는 스윙 구간입니다. "
                "10~20일선(또는 직전 저점) 이탈 전까지 보유하며 저항선 부근에서 분할 익절하세요."
            )
    elif cur_stage == 2:
        if m_score < -35:
            horizon_short = "스윙"
            horizon_tag = "🌊 스윙 관망 (거시 약세 · 눌림 대기)"
            horizon_reason = (
                "개별 추세(2단계)는 좋으나 거시 시장이 약세입니다. 보유 중이면 수익 방어, "
                "신규 진입은 거시 안정이나 확실한 눌림목까지 기다리세요."
            )
        else:
            horizon_short = "중장기"
            horizon_tag = "🌳 중장기 보유 · 눌림 대기"
            horizon_reason = (
                "일봉 2단계 상승 추세는 살아 있습니다. 보유 중이면 50일선 기준으로 중장기 유지, "
                "신규 매수는 눌림목이나 돌파 신호를 기다리세요."
            )
    else:
        horizon_short = "관망"
        horizon_tag = "⏸ 관망 (방향 확인 후 진입)"
        horizon_reason = "아직 뚜렷한 상승 추세나 매수 신호가 없습니다. 150일선 돌파 또는 매수 신호 출현 후 진입하세요."

    # 거시 변동성이 크면 손절 기준을 1.5ATR로 더 타이트하게 안내
    if high_vix or m_score < -35:
        stop_ref = close - 1.5 * atr14 if pd.notna(atr14) else close * 0.95

    stop_pct = (stop_ref / close - 1) * 100
    stop_lbl = "1.5ATR(거시경계)" if (high_vix or m_score < -35) else "2ATR"
    if nearest_res:
        outlook_line = (
            f"상승 시 1차 목표(저항선) {_fmt_p(nearest_res['price'], kr)} ({nearest_res['dist_pct']:+.1f}%) · "
            f"이탈 시 방어({stop_lbl}) {_fmt_p(stop_ref, kr)} ({stop_pct:.1f}%)"
        )
    else:
        target_est = close + 3 * atr14 if pd.notna(atr14) else close * 1.1
        t_pct = (target_est / close - 1) * 100
        outlook_line = (
            f"상방 저항 없음(신고가 영역 · 1차 참고 목표 {_fmt_p(target_est, kr)}, +{t_pct:.1f}%) · "
            f"이탈 시 방어({stop_lbl}) {_fmt_p(stop_ref, kr)} ({stop_pct:.1f}%)"
        )

    # ---------------- 각 매수 관점별 매수·매도 타점 3종 (단기 / 스윙 / 중장기) ----------------
    atr_v = atr14 if pd.notna(atr14) and atr14 > 0 else close * 0.025
    lo5 = float(df["Low"].tail(5).min())
    hi5 = float(df["High"].tail(5).max())

    def _make_plan(key, title, period_txt, fit, buy_p, buy_note, tgt_p, tgt_note, stp_p, stp_note):
        buy_p = float(buy_p)
        tgt_p = float(max(tgt_p, buy_p * 1.02))
        stp_p = float(min(stp_p, buy_p * 0.985))
        up_pct = (tgt_p / buy_p - 1) * 100
        dn_pct = (stp_p / buy_p - 1) * 100
        rr = abs(up_pct / dn_pct) if dn_pct != 0 else 0.0
        return {
            "key": key,
            "title": title,
            "period": period_txt,
            "fit": fit,
            "buy_price": buy_p,
            "buy_dist_pct": (buy_p / close - 1) * 100,
            "buy_note": buy_note,
            "target_price": tgt_p,
            "target_pct": up_pct,
            "target_note": tgt_note,
            "stop_price": stp_p,
            "stop_pct": dn_pct,
            "stop_note": stp_note,
            "rr": rr,
        }

    # 1) ⚡ 단기 (1~5일)
    if buy_keys & short_keys:
        s_buy, s_buy_note = close, "현재가 부근 진입 (단기 신호)"
    elif pd.notna(sma5) and sma5 < close:
        s_buy, s_buy_note = sma5, "5일선 눌림 매수"
    else:
        s_buy, s_buy_note = max(lo5, close - 0.5 * atr_v), "단기 5일 지지선 눌림"
    s_tgt = min(nearest_res["price"], s_buy + 2.0 * atr_v) if (nearest_res and nearest_res["price"] > s_buy * 1.025) else (s_buy + 1.5 * atr_v)
    s_tgt_note = "단기 저항 / +1.5ATR 익절"
    s_stp = max(s_buy - 1.0 * atr_v, lo5 * 0.99)
    if s_stp >= s_buy * 0.99:
        s_stp = s_buy - 1.0 * atr_v
    s_stp_note = "5일 저점 / -1ATR 타이트 손절"
    if cur_stage == 4 and not (buy_keys & short_keys):
        s_fit = "⏸ 관망"
    elif "단기" in horizon_short:
        s_fit = "✅ 추천 관점"
    elif cur_stage in (1, 2, 3):
        s_fit = "🟡 분할 대응"
    else:
        s_fit = "⚠️ 주의"
    plan_short = _make_plan("short", "단기 트레이딩", "1 ~ 5일", s_fit, s_buy, s_buy_note, s_tgt, s_tgt_note, s_stp, s_stp_note)

    # 2) 🌊 스윙 (1~4주)
    if buy_keys & swing_keys:
        w_buy, w_buy_note = close, "현재가 부근 진입 (돌파 신호)"
    elif cur_stage == 2 and pd.notna(sma20) and sma20 <= close:
        w_buy, w_buy_note = sma20, "20일선 눌림목 매수"
    else:
        w_buy, w_buy_note = hh20, "20일 신고가 돌파 매수"
    w_tgt = nearest_res["price"] if (nearest_res and nearest_res["price"] > w_buy * 1.05) else (w_buy + 3.0 * atr_v)
    w_tgt_note = "주요 저항선 / +3ATR 분할 익절"
    w_stp_mult = 1.5 if (high_vix or m_score < -35) else 2.0
    w_stp = min(ll10, w_buy - w_stp_mult * atr_v) if ll10 < w_buy * 0.97 else (w_buy - w_stp_mult * atr_v)
    w_stp = max(w_stp, w_buy * 0.90)  # 최대 -10% 이내 방어
    w_stp_note = f"10일 저점 / -{w_stp_mult}ATR 손절"
    if cur_stage == 4:
        w_fit = "⏸ 관망"
    elif "스윙" in horizon_short:
        w_fit = "✅ 추천 관점"
    elif cur_stage == 2:
        w_fit = "🟡 가능"
    else:
        w_fit = "⚠️ 돌파 확인 후"
    plan_swing = _make_plan("swing", "중단기 스윙", "1 ~ 4주", w_fit, w_buy, w_buy_note, w_tgt, w_tgt_note, w_stp, w_stp_note)

    # 3) 🌳 중장기 (수주~수개월)
    if cur_stage == 2 and (bool(active_keys & long_keys) or tt["ok"]):
        l_buy = sma50 if (pd.notna(sma50) and sma50 < close and (close / sma50 - 1) <= 0.08) else close
        l_buy_note = "50일선 지지 분할 매수" if l_buy != close else "2단계 추세 분할 진입"
    elif pd.notna(ma150) and close < ma150:
        l_buy, l_buy_note = ma150, "150일선(2단계) 돌파 확인 후 매수"
    else:
        l_buy = sma60 if pd.notna(sma60) else close
        l_buy_note = "60일선 지지 분할 매수"
    l_tgt = max(hi52, l_buy + 5.0 * atr_v) if hi52 > l_buy * 1.08 else (l_buy + 5.0 * atr_v)
    l_tgt_note = "52주 고점 돌파 · 추세 유지 시 보유"
    if pd.notna(sma50) and sma50 < l_buy * 0.97 and sma50 > l_buy * 0.85:
        l_stp, l_stp_note = sma50, "50일선 종가 이탈 시 정리"
    elif pd.notna(ma150) and ma150 < l_buy * 0.97 and ma150 > l_buy * 0.82:
        l_stp, l_stp_note = ma150, "150일선(장기 추세) 이탈 시 정리"
    else:
        l_stp, l_stp_note = l_buy * 0.92, "-8% 추세 훼손 손절"
    if cur_stage == 4:
        l_fit = "❌ 진입 금지"
    elif horizon_short == "중장기":
        l_fit = "✅ 추천 관점"
    elif cur_stage == 2 and m_score < -35:
        l_fit = "🟡 거시 안정 후 확대"
    elif cur_stage == 2:
        l_fit = "🟡 분할 보유"
    else:
        l_fit = "⚠️ 2단계 전환 대기"
    plan_long = _make_plan("long", "중장기 추세 보유", "수주 ~ 수개월", l_fit, l_buy, l_buy_note, l_tgt, l_tgt_note, l_stp, l_stp_note)

    plans = [plan_short, plan_swing, plan_long]
    rec_plan = plan_long if horizon_short == "중장기" else (plan_swing if "스윙" in horizon_short else plan_short)

    return {
        "stage": cur_stage,
        "stage_df": st_df,
        "cards": cards,
        "verdict": verdict,
        "nearest_sup": nearest_sup,
        "nearest_res": nearest_res,
        "stop_ref": stop_ref,
        "stop_label": stop_lbl,
        "macro_summary": macro_summary,
        "ma": {"20": sma20, "60": sma60, "150": ma150},
        "horizon": {
            "short": horizon_short,
            "tag": horizon_tag,
            "reason": horizon_reason,
            "outlook": outlook_line,
        },
        "plans": plans,
        "rec_plan": rec_plan,
    }
