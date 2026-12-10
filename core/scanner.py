"""국내·해외 114+ 종목 초고속 실시간 스캔, 10대 트레이더 매수 추천 및 테마별 사이클 분석 엔진."""
from __future__ import annotations

from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

from .cycles import STAGE_INFO
from .data import (INVERSE_TICKERS, KR_STOCKS, US_STOCKS, apply_live_bar,
                   fetch_naver_realtime_kr, fetch_ohlcv, fetch_ohlcv_batch,
                   fetch_us_realtime_batch, is_korean, resolve_ticker,
                   theme_of)
from .indicators import add_daily_indicators_fast
from .patterns import trend_template
from .signals import GROWTH_THEMES, evaluate_daily_signals


def fetch_base_histories(
    scope: str = "전체",
    extra_queries: list[str] | None = None,
) -> dict[str, tuple[str, str, pd.DataFrame]]:
    """2년치 일봉 히스토리를 배치 1회 호출로 초고속 수집 (1시간 캐시 대상)."""
    targets: list[tuple[str, str, str]] = []
    if scope in ("전체", "국내"):
        targets += [(nm, tk, theme_of(tk)) for nm, tk in KR_STOCKS.items()]
    if scope in ("전체", "해외"):
        targets += [(nm, tk, theme_of(tk)) for nm, tk in US_STOCKS.items()]

    seen = {tk for _, tk, _ in targets}
    for q in (extra_queries or []):
        tk = resolve_ticker(q)
        if tk and tk not in seen:
            targets.append((q.strip(), tk, theme_of(tk)))
            seen.add(tk)

    tks = [tk for _, tk, _ in targets]
    batch = fetch_ohlcv_batch(tks, period="2y", interval="1d")

    out: dict[str, tuple[str, str, pd.DataFrame]] = {}
    for nm, tk, th in targets:
        df = batch.get(tk)
        if df is None or len(df) < 160:
            df = fetch_ohlcv(tk, interval="1d", period="2y", live_kr=False)
        if df is not None and len(df) >= 160:
            out[tk] = (nm, th, df)
    return out


def _overlay_us_2d(base_df: pd.DataFrame, latest_df: pd.DataFrame | None) -> pd.DataFrame:
    if latest_df is None or latest_df.empty:
        return base_df
    row = latest_df.iloc[-1]
    quote = {
        "open": float(row["Open"]),
        "high": float(row["High"]),
        "low": float(row["Low"]),
        "close": float(row["Close"]),
        "volume": float(row["Volume"]),
        "prev_close": float(latest_df["Close"].iloc[-2]) if len(latest_df) >= 2 else None,
        "state": "OPEN",
    }
    return apply_live_bar(base_df, quote, tz_hours=-5)


def _analyze_df(
    name: str,
    ticker: str,
    theme: str,
    raw: pd.DataFrame,
    macro: dict | None = None,
    session_tag: str = "",
) -> dict | None:
    if raw is None or len(raw) < 160:
        return None
    kr = is_korean(ticker)
    # 스캔은 최근 275봉(1년+여유)만 계산해 2배 고속화 (200일선·52주 신고가 조건 모두 충족)
    d = add_daily_indicators_fast(raw.tail(275))
    fee = 0.0025 if kr else 0.0010
    sig = evaluate_daily_signals(d, kr=kr, fee=fee, macro=macro, theme=theme, fast_scan=True)

    last, prev = d.iloc[-1], d.iloc[-2]
    close = float(last["Close"])
    chg = (close / float(prev["Close"]) - 1) * 100
    ret20 = (close / float(d["Close"].iloc[-21]) - 1) * 100 if len(d) > 21 else 0.0
    ret60 = (close / float(d["Close"].iloc[-61]) - 1) * 100 if len(d) > 61 else 0.0
    stage = sig["stage"]

    buy_cards = [c for c in sig["cards"] if c["status"] == "BUY_NOW"]
    hold_cards = [c for c in sig["cards"] if c["status"] == "HOLD"]
    sell_cards = [c for c in sig["cards"] if c["status"] == "SELL_NOW"]

    hh20 = float(d["High"].tail(20).max())
    dist_hh20 = (hh20 / close - 1) * 100
    ma150 = sig["ma"]["150"]
    dist_ma150 = (ma150 / close - 1) * 100 if pd.notna(ma150) else 99.0
    tt = trend_template(d)

    buy_names = [c["trader"].split(" (")[0] for c in buy_cards]
    hold_names = [c["trader"].split(" (")[0] for c in hold_cards]

    ref_cards = [c for c in (buy_cards or hold_cards) if c["metrics"]["거래수"] >= 3]
    avg_win = float(np.mean([c["metrics"]["승률(%)"] for c in ref_cards])) if ref_cards else np.nan
    avg_exp = float(np.mean([c["metrics"]["기대값(%)"] for c in ref_cards])) if ref_cards else np.nan

    tier = "NONE"
    reason = ""
    score = 0.0
    short_plan = None
    is_inverse = ticker in INVERSE_TICKERS
    m_score = int(macro["score"]) if macro else 0
    tnx = (macro or {}).get("by_name", {}).get("미 10년물 금리")
    high_rate = bool(tnx and tnx["last"] >= 4.75)

    sma20 = sig["ma"]["20"]
    sma60 = sig["ma"]["60"]
    atr14 = float(last["ATR14"]) if pd.notna(last.get("ATR14")) and last["ATR14"] > 0 else close * 0.025

    allow_buy = stage != 4 and len(buy_cards) >= 1 and chg > -3.5
    if allow_buy and m_score < -35 and stage == 3 and len(buy_cards) < 2:
        allow_buy = False

    if allow_buy:
        tier = "BUY"
        score = 60 + 22 * len(buy_cards) + (28 if stage == 2 else 0) + 4 * len(hold_cards)
        if stage == 3:
            score -= 12
        if m_score >= 25:
            score += 8
        elif m_score < -35:
            score -= 10
        if high_rate and theme in GROWTH_THEMES:
            score -= 5
        if pd.notna(avg_exp) and avg_exp > 0:
            score += min(avg_exp * 2.5, 15)
        main_card = buy_cards[0]
        reason = f"{', '.join(buy_names)} 매수 신호 · {main_card['action_guide']}"
    elif stage == 2 and len(sell_cards) == 0 and (len(hold_cards) >= 2 or dist_hh20 <= 4.0 or tt["ok"] or ret20 >= 5.0):
        tier = "WATCH"
        score = 35 + 7 * len(hold_cards) + (15 if tt["ok"] else 0) + (10 if dist_hh20 <= 4.0 else 0) + min(max(ret20, 0), 15)
        parts = []
        if tt["ok"]:
            parts.append("주도주 정배열 7/7")
        if dist_hh20 <= 4.0:
            parts.append(f"20일 돌파 임박(+{max(dist_hh20, 0):.1f}%)")
        if hold_names:
            parts.append(f"{', '.join(hold_names[:3])} 보유 중")
        if not parts:
            parts.append(f"2단계 상승 · 20일 {ret20:+.1f}%")
        reason = " · ".join(parts)
    elif stage == 1 and 0 < dist_ma150 <= 4.0 and ret20 >= 3.0 and len(sell_cards) == 0:
        tier = "WATCH"
        score = 30 + min(ret20, 15)
        reason = f"바닥 탈출 임박 (150일선 돌파까지 +{dist_ma150:.1f}%, 최근 20일 {ret20:+.1f}%)"
    elif (
        not is_inverse
        and stage == 4
        and len(buy_cards) == 0
        and pd.notna(sma20)
        and pd.notna(sma60)
        and close < sma20
        and ((sma20 < sma60 and ret20 <= -4.0) or (ret20 <= -8.0 and ret60 <= -12.0))
    ):
        tier = "SHORT"
        ll20 = float(d["Low"].tail(20).min())
        near_low = (close / ll20 - 1) * 100 <= 3.0
        full_bear = bool(pd.notna(ma150) and close < sma20 < sma60 < ma150)
        score = 50 + min(abs(ret20), 25) + min(abs(ret60) * 0.4, 20) + (15 if full_bear else 0) + (10 if near_low else 0) + (8 if len(sell_cards) >= 1 else 0)
        parts = ["4단계 하락 추세"]
        if full_bear:
            parts.append("완전 역배열(20<60<150선)")
        if near_low:
            parts.append("20일 신저가 부근 약세")
        parts.append(f"20일 {ret20:+.1f}% · 60일 {ret60:+.1f}%")
        reason = " · ".join(parts)

        sup_lv = sig["nearest_sup"]["price"] if sig.get("nearest_sup") else None
        s_tgt = sup_lv if (sup_lv and sup_lv < close * 0.95) else max(close - 2.5 * atr14, close * 0.80)
        s_stp = min(float(sma20), close + 1.5 * atr14) if float(sma20) > close * 1.015 else (close + 1.5 * atr14)
        short_plan = {
            "entry_price": close,
            "target_price": float(s_tgt),
            "target_pct": abs((float(s_tgt) / close - 1) * 100),  # 하락 수익률(+)
            "stop_price": float(s_stp),
            "stop_pct": (float(s_stp) / close - 1) * 100,         # 상방 손절폭(+)
        }

    stop_pct = (sig["stop_ref"] / close - 1) * 100
    return {
        "market": "🇰🇷 국내" if kr else "🇺🇸 해외",
        "is_kr": kr,
        "theme": theme,
        "name": name,
        "ticker": ticker,
        "price": close,
        "chg": chg,
        "ret20": ret20,
        "ret60": ret60,
        "stage": stage,
        "stage_label": STAGE_INFO[stage][0].split(" (")[0],
        "tier": tier,
        "score": round(score, 1),
        "n_buy": len(buy_cards),
        "n_hold": len(hold_cards),
        "n_sell": len(sell_cards),
        "buy_strats": ", ".join(buy_names) if buy_names else "-",
        "hold_strats": ", ".join(hold_names) if hold_names else "-",
        "reason": reason,
        "stop_ref": sig["stop_ref"],
        "stop_pct": stop_pct,
        "stop_label": sig["stop_label"],
        "macro_summary": sig["macro_summary"],
        "horizon_short": sig["horizon"]["short"],
        "horizon_tag": sig["horizon"]["tag"],
        "horizon_reason": sig["horizon"]["reason"],
        "outlook": sig["horizon"]["outlook"],
        "rec_plan": sig["rec_plan"],
        "short_plan": short_plan,
        "is_inverse": is_inverse,
        "session_tag": session_tag,
        "avg_win": avg_win,
        "avg_exp": avg_exp,
        "date": d.index[-1].strftime("%Y-%m-%d"),
    }


def summarize_themes(results: list[dict]) -> list[dict]:
    """스캔된 종목 결과를 테마별로 집계해 테마 사이클·유망 점수·추천/대장주 산출."""
    groups: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for r in results:
        if r["theme"] in ("기타", "국내 지수 · 인버스 ETF", "미국 지수 · 숏/인버스 ETF"):
            continue
        groups[(r["market"], r["theme"])].append(r)

    summaries = []
    for (market, theme), items in groups.items():
        n = len(items)
        if n == 0:
            continue
        s1 = sum(1 for x in items if x["stage"] == 1)
        s2 = sum(1 for x in items if x["stage"] == 2)
        s3 = sum(1 for x in items if x["stage"] == 3)
        s4 = sum(1 for x in items if x["stage"] == 4)
        s2_pct = s2 / n * 100
        s4_pct = s4 / n * 100
        avg_r20 = float(np.mean([x["ret20"] for x in items]))
        avg_r60 = float(np.mean([x["ret60"] for x in items]))
        n_buy = sum(1 for x in items if x["tier"] == "BUY")
        n_watch = sum(1 for x in items if x["tier"] == "WATCH")

        if s2_pct >= 45 or (s2_pct >= 30 and avg_r20 > 0):
            cycle_label = "🔥 2단계: 상승 주도 테마"
            cycle_tier = "LEADING"
            cycle_guide = "자금이 몰리는 유망 상승 테마입니다. 테마 내 매수 신호·대장주 중심으로 공략하세요."
        elif ((s1 + s2) / n >= 0.45 and avg_r20 >= 2.0 and s4_pct < 45) or avg_r20 >= 8.0:
            cycle_label = "🌱 1→2단계: 바닥 반등 · 순환매"
            cycle_tier = "TURNING"
            cycle_guide = "낙폭 이후 강한 매수세가 유입되는 순환매 초입입니다. 테마 대장주부터 추세 전환을 확인하세요."
        elif s4_pct >= 50:
            cycle_label = "❄️ 4단계: 하락 침체 테마"
            cycle_tier = "DECLINING"
            cycle_guide = "대부분 종목이 하락 추세입니다. 테마 전체가 돌아설 때까지 쉬는 것이 안전합니다."
        elif s3 >= max(s1, s2, s4) or (s2_pct >= 20 and avg_r20 < 0):
            cycle_label = "⚠️ 3단계: 고점 숨고르기"
            cycle_tier = "TOPPING"
            cycle_guide = "상승 탄력이 둔화된 구간입니다. 신규 추격 매수는 주의하고 선별 대응하세요."
        else:
            cycle_label = "⬜ 1단계: 바닥 다지기 · 혼조"
            cycle_tier = "BASING"
            cycle_guide = "종목별 차별화·횡보 구간입니다. 개별 매수 신호가 뜬 강한 종목만 선별하세요."

        theme_score = (
            s2_pct * 0.7
            + avg_r20 * 2.2
            + avg_r60 * 0.35
            + n_buy * 12
            + n_watch * 6
            - s4_pct * 0.45
        )

        ranked = sorted(
            items,
            key=lambda x: (
                -{"BUY": 3, "WATCH": 2, "NONE": 1, "SHORT": 0}[x["tier"]],
                -x["score"],
                -(1 if x["stage"] == 2 else 0),
                -x["ret20"],
            ),
        )
        summaries.append(
            {
                "market": market,
                "is_kr": items[0]["is_kr"],
                "theme": theme,
                "count": n,
                "s1": s1,
                "s2": s2,
                "s3": s3,
                "s4": s4,
                "s2_pct": s2_pct,
                "s4_pct": s4_pct,
                "avg_r20": avg_r20,
                "avg_r60": avg_r60,
                "n_buy": n_buy,
                "n_watch": n_watch,
                "cycle_label": cycle_label,
                "cycle_tier": cycle_tier,
                "cycle_guide": cycle_guide,
                "theme_score": round(theme_score, 1),
                "stocks": ranked,
                "leaders": ranked[:3],
            }
        )

    summaries.sort(key=lambda x: -x["theme_score"])
    return summaries


def scan_with_realtime(
    base_map: dict[str, tuple[str, str, pd.DataFrame]],
    macro: dict | None = None,
) -> tuple[list[dict], list[dict]]:
    """캐시된 2년치 히스토리에 실시간 시세(국내 네이버 + 미국 1분봉 프리·정규·애프터)를 얹어 초고속 재분석."""
    kr_tks = [tk for tk in base_map if is_korean(tk)]
    us_tks = [tk for tk in base_map if not is_korean(tk)]

    with ThreadPoolExecutor(max_workers=2) as ex:
        f_kr = ex.submit(fetch_naver_realtime_kr, kr_tks) if kr_tks else None
        f_us = ex.submit(fetch_us_realtime_batch, us_tks) if us_tks else None
        naver_live = f_kr.result() if f_kr else {}
        us_live = f_us.result() if f_us else {}

    results: list[dict] = []
    for tk, (nm, th, df_2y) in base_map.items():
        try:
            if is_korean(tk):
                q = naver_live.get(tk)
                df = apply_live_bar(df_2y, q, tz_hours=9)
                sess_tag = "실시간" if (q and q.get("state") == "OPEN") else ""
            else:
                q = us_live.get(tk)
                df = apply_live_bar(df_2y, q, tz_hours=-5)
                sess_tag = q.get("state", "") if q else ""
            res = _analyze_df(nm, tk, th, df, macro=macro, session_tag=sess_tag)
            if res is not None:
                results.append(res)
        except Exception:
            continue

    results.sort(key=lambda r: (-{"BUY": 3, "WATCH": 2, "SHORT": 1, "NONE": 0}[r["tier"]], -r["score"], -r["ret20"]))
    themes = summarize_themes(results)
    return results, themes


def scan_market(
    scope: str = "전체",
    extra_queries: list[str] | None = None,
    macro: dict | None = None,
) -> tuple[list[dict], list[dict]]:
    """단발 호출용 헬퍼."""
    base = fetch_base_histories(scope=scope, extra_queries=extra_queries)
    return scan_with_realtime(base, macro=macro)
