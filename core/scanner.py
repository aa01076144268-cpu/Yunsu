"""국내·해외 110+ 종목 자동 스캔, 10대 트레이더 매수 추천 및 테마별 사이클 분석 엔진."""
from __future__ import annotations

from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import pandas as pd

from .cycles import STAGE_INFO
from .data import (KR_STOCKS, US_STOCKS, fetch_ohlcv, is_korean,
                   resolve_ticker, theme_of)
from .indicators import add_indicators
from .patterns import trend_template
from .signals import GROWTH_THEMES, evaluate_daily_signals


def _analyze_one(name: str, ticker: str, theme: str, macro: dict | None = None) -> dict | None:
    raw = fetch_ohlcv(ticker, interval="1d", period="2y")
    if raw.empty or len(raw) < 160:
        return None
    kr = is_korean(ticker)
    d = add_indicators(raw, intraday=False)
    fee = 0.0025 if kr else 0.0010
    sig = evaluate_daily_signals(d, kr=kr, fee=fee, macro=macro, theme=theme)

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
    m_score = int(macro["score"]) if macro else 0
    tnx = (macro or {}).get("by_name", {}).get("미 10년물 금리")
    high_rate = bool(tnx and tnx["last"] >= 4.75)

    # 추세·스윙 + 거시 환경 반영 매수 추천:
    # - 4단계(하락장) 및 당일 급락(-3.5% 이하) 제외
    # - 거시 약세(m_score < -35)에서는 3단계 천장권의 단독 신호를 제외하고, 2단계 상승·다수 신호·바닥 반등 위주로 엄선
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
        "avg_win": avg_win,
        "avg_exp": avg_exp,
        "date": d.index[-1].strftime("%Y-%m-%d"),
    }


def summarize_themes(results: list[dict]) -> list[dict]:
    """스캔된 종목 결과를 테마별로 집계해 테마 사이클·유망 점수·추천/대장주 산출."""
    groups: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for r in results:
        if r["theme"] == "기타":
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

        # 테마 사이클 판정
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

        # 테마 내 대장/추천 종목 정렬 (매수추천 > 매수임박 > 2단계 > 20일수익률)
        ranked = sorted(
            items,
            key=lambda x: (
                -{"BUY": 2, "WATCH": 1, "NONE": 0}[x["tier"]],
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


def scan_market(
    scope: str = "전체",
    extra_queries: list[str] | None = None,
    macro: dict | None = None,
    max_workers: int = 12,
    progress_cb=None,
) -> tuple[list[dict], list[dict]]:
    """국내/해외/전체 종목을 병렬 분석해 (종목 리스트, 테마 사이클 요약 리스트) 반환."""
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

    results: list[dict] = []
    total = len(targets)
    done = 0

    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        futs = {ex.submit(_analyze_one, nm, tk, th, macro): (nm, tk) for nm, tk, th in targets}
        for fut in as_completed(futs):
            done += 1
            if progress_cb:
                progress_cb(done, total, futs[fut][0])
            try:
                res = fut.result()
                if res is not None:
                    results.append(res)
            except Exception:
                continue

    results.sort(key=lambda r: (-{"BUY": 2, "WATCH": 1, "NONE": 0}[r["tier"]], -r["score"], -r["ret20"]))
    themes = summarize_themes(results)
    return results, themes
