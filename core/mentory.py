"""멘토리 전략 기반 52주 저점 분석 · 가격대별 추정 투자자 매수 분포(발바닥~머리) 모듈."""
from __future__ import annotations

import numpy as np
import pandas as pd

# 미국 시가총액 TOP 10 초대형주 (멘토리 핵심 유니버스)
US_TOP10_TICKERS: list[str] = [
    "NVDA",
    "AAPL",
    "MSFT",
    "AMZN",
    "GOOGL",
    "META",
    "TSLA",
    "AVGO",
    "BRK-B",
    "LLY",
]

# 국내 대표 대형주 (참고 필터용)
KR_LARGE_TICKERS: list[str] = [
    "005930.KS",  # 삼성전자
    "000660.KS",  # SK하이닉스
    "373220.KS",  # LG에너지솔루션
    "207940.KS",  # 삼성바이오로직스
    "005380.KS",  # 현대차
    "000270.KS",  # 기아
    "068270.KS",  # 셀트리온
    "105560.KS",  # KB금융
    "035420.KS",  # NAVER
    "012450.KS",  # 한화에어로스페이스
    "329180.KS",  # HD현대중공업
    "034020.KS",  # 두산에너빌리티
]

ZONE_META = {
    "발바닥": ("🦶 발바닥 구간", "#10b981", "52주 최저점 바짝 아래·근처 — 대다수 투자자가 손실권인 극저점 구간"),
    "무릎": ("🦵 무릎 구간", "#22c55e", "52주 저점 인접 — 멘토리 전략 기준 분할 매수 핵심 구간"),
    "허리": ("🧍 허리 구간", "#f59e0b", "52주 중간 가격대 — 자칫 오래 물릴 수 있어 신규 진입 보류 권장"),
    "어깨": ("💪 어깨 구간", "#f97316", "52주 고점 인접 — 추격 매수 금지 · 보유 중이면 분할 매도 검토"),
    "머리": ("👑 머리 구간", "#ef4444", "52주 최고점 부근 — 절대 추격 금지 · 수익 실현(+20% 원금회수) 점검"),
}


def classify_body_zone(pos_52w_pct: float, profit_holder_pct: float) -> str:
    """52주 가격 위치(0~100%)와 추정 수익 투자자 비율(0~100%)을 결합해 발바닥~머리 구간 판정."""
    # 가격 위치 65% + 거래량 누적 분위(수익 투자자 비율) 35% 가중
    blended = 0.65 * pos_52w_pct + 0.35 * profit_holder_pct
    if blended < 16.0 or pos_52w_pct <= 12.0:
        return "발바닥"
    if blended < 36.0 or (pos_52w_pct <= 28.0 and profit_holder_pct < 45.0):
        return "무릎"
    if blended < 66.0:
        return "허리"
    if blended < 84.0:
        return "어깨"
    return "머리"


def analyze_52w_and_distribution(df_daily: pd.DataFrame, bins: int = 20) -> dict | None:
    """최근 1년(약 252거래일) 일봉으로 52주 고·저점 위치 및 거래량 가중 투자자 매수 분포 산출."""
    if df_daily is None or len(df_daily) < 20:
        return None

    w = df_daily.tail(252).copy()
    w = w.dropna(subset=["High", "Low", "Close", "Volume"])
    if len(w) < 20:
        return None

    close = float(w["Close"].iloc[-1])
    high_52w = float(w["High"].max())
    low_52w = float(w["Low"].min())
    span = high_52w - low_52w
    pos_52w_pct = ((close - low_52w) / span * 100.0) if span > 0 else 50.0
    pos_52w_pct = float(np.clip(pos_52w_pct, 0.0, 100.0))

    from_low_pct = ((close / low_52w - 1.0) * 100.0) if low_52w > 0 else 0.0
    from_high_pct = ((close / high_52w - 1.0) * 100.0) if high_52w > 0 else 0.0

    # 최근 1년 고점·저점 날짜
    high_date = w["High"].idxmax().strftime("%Y-%m-%d")
    low_date = w["Low"].idxmin().strftime("%Y-%m-%d")

    # 1년 거래량 가중 매수 분포 (Typical Price = (H+L+C)/3 기준)
    tp = (w["High"].to_numpy(float) + w["Low"].to_numpy(float) + w["Close"].to_numpy(float)) / 3.0
    vol = np.maximum(w["Volume"].to_numpy(float), 0.0)
    total_vol = float(vol.sum())

    if total_vol <= 0:
        # 거래량 정보가 없는 경우 일수 균등 가중으로 대체
        vol = np.ones_like(tp)
        total_vol = float(vol.sum())

    avg_cost_1y = float(np.sum(tp * vol) / total_vol)
    avg_cost_gap_pct = ((close / avg_cost_1y - 1.0) * 100.0) if avg_cost_1y > 0 else 0.0

    # 현재가보다 아래에서 체결된 거래량 비율 = 추정 수익 투자자 비율
    profit_vol = float(vol[tp <= close].sum())
    profit_holder_pct = float(np.clip(profit_vol / total_vol * 100.0, 0.0, 100.0))
    loss_holder_pct = 100.0 - profit_holder_pct

    # 가격대별 히스토그램 (bins 구간)
    edges = np.linspace(low_52w, high_52w if span > 0 else low_52w * 1.01, bins + 1)
    bin_vols = np.zeros(bins, dtype=float)
    idxs = np.clip(np.searchsorted(edges, tp, side="right") - 1, 0, bins - 1)
    for bi, v in zip(idxs, vol):
        bin_vols[bi] += v
    bin_pcts = (bin_vols / total_vol) * 100.0
    bin_mids = (edges[:-1] + edges[1:]) / 2.0

    # 각 구간별 신체 라벨 (발바닥~머리)
    profile_rows = []
    for i in range(bins):
        rel_pct = ((bin_mids[i] - low_52w) / span * 100.0) if span > 0 else 50.0
        if rel_pct < 20:
            z = "발바닥"
        elif rel_pct < 40:
            z = "무릎"
        elif rel_pct < 65:
            z = "허리"
        elif rel_pct < 85:
            z = "어깨"
        else:
            z = "머리"
        profile_rows.append(
            {
                "low": float(edges[i]),
                "high": float(edges[i + 1]),
                "mid": float(bin_mids[i]),
                "vol_pct": float(bin_pcts[i]),
                "zone": z,
                "is_current": bool(edges[i] <= close <= edges[i + 1]) or (i == bins - 1 and close >= edges[i]),
            }
        )

    # 최대 매물대(POC: Point of Control)
    poc_idx = int(np.argmax(bin_vols))
    poc_price = float(bin_mids[poc_idx])
    poc_pct = float(bin_pcts[poc_idx])

    zone_key = classify_body_zone(pos_52w_pct, profit_holder_pct)
    zone_label, zone_color, zone_desc = ZONE_META[zone_key]

    # 멘토리 전략 기준 판정
    if zone_key == "발바닥":
        mentory_tier = "STRONG_BUY"
        mentory_badge = "🟢 적극 분할 매수 구간"
        mentory_action = (
            "52주 최저점과 무릎 아래(발바닥)까지 내려온 저평가 구간입니다. "
            "단, 52주 저점을 일시 이탈할 수 있으므로 올인하지 말고 3~5회 분할 매수로 평단가를 낮추세요."
        )
    elif zone_key == "무릎":
        mentory_tier = "BUY_ZONE"
        mentory_badge = "🟢 분할 매수 시작 구간"
        mentory_action = (
            "52주 저점 근처·무릎 가격대입니다. 더 떨어지길 기다리다 놓치기 쉬운 자리이므로 "
            "소량부터 분할 매수를 시작하고 추가 하락 시 비중을 늘리는 전략이 적합합니다."
        )
    elif zone_key == "허리":
        mentory_tier = "WAIT"
        mentory_badge = "⚪ 중간 구간 · 신규 매수 보류"
        mentory_action = (
            "52주 저점과 고점의 중간(허리) 구간입니다. 멘토리 원칙상 자칫 오래 물릴 수 있는 가격대이므로 "
            "신규 매수는 보류하고 52주 저점·무릎 부근까지 기다리는 것이 안전합니다."
        )
    elif zone_key == "어깨":
        mentory_tier = "AVOID"
        mentory_badge = "🟠 고점 인접 · 추격 매수 금지"
        mentory_action = (
            "52주 고점에 가까운 어깨 구간입니다. 신규 추격 매수는 피하고, "
            "기존 보유자라면 수익 구간(+20% 단위)에서 분할 매도로 수익을 챙길 시점을 점검하세요."
        )
    else:
        mentory_tier = "SELL_CHECK"
        mentory_badge = "🔴 52주 최고점권 · 분할 매도 점검"
        mentory_action = (
            "52주 최고점에 바짝 붙어 있는 머리 구간입니다. 절대 추격 매수하지 마세요. "
            "보유 중이라면 +20% 구간마다 수익금을 분할 매도해 원금을 회수(하락장 총알 확보)하는 전략을 권장합니다."
        )

    # 멘토리 원금 회수 분할 매도 참고표 (+20%씩 5회 회수 시 원금 0원화)
    harvest_steps = [
        {"단계": f"{k}차 회수 (+{k * 20}%)", "목표가": close * (1.0 + 0.20 * k), "누적 원금 회수율": f"{k * 20}%"}
        for k in range(1, 6)
    ]

    # 무릎 상단 기준 목표 매수가 (분할 매수 관심 가격대: 저점 ~ 저점 + 28% 구간)
    knee_upper = low_52w + span * 0.28 if span > 0 else low_52w

    return {
        "close": close,
        "high_52w": high_52w,
        "low_52w": low_52w,
        "high_date": high_date,
        "low_date": low_date,
        "pos_52w_pct": round(pos_52w_pct, 1),
        "from_low_pct": round(from_low_pct, 1),
        "from_high_pct": round(from_high_pct, 1),
        "avg_cost_1y": avg_cost_1y,
        "avg_cost_gap_pct": round(avg_cost_gap_pct, 1),
        "profit_holder_pct": round(profit_holder_pct, 1),
        "loss_holder_pct": round(loss_holder_pct, 1),
        "poc_price": poc_price,
        "poc_pct": round(poc_pct, 1),
        "zone_key": zone_key,
        "zone_label": zone_label,
        "zone_color": zone_color,
        "zone_desc": zone_desc,
        "mentory_tier": mentory_tier,
        "mentory_badge": mentory_badge,
        "mentory_action": mentory_action,
        "knee_upper": knee_upper,
        "profile": profile_rows,
        "harvest_steps": harvest_steps,
    }


def build_mentory_watchlist(
    base_map: dict[str, tuple[str, str, pd.DataFrame]],
    live_prices: dict[str, float] | None = None,
) -> list[dict]:
    """스캔 대상 전체 종목에 대해 52주 저점 · 투자자 분포를 일괄 계산해 저점 순 정렬."""
    rows: list[dict] = []
    for tk, (nm, th, df) in base_map.items():
        if df is None or len(df) < 60:
            continue
        # 실시간 가격이 있으면 마지막 종가 반영
        d_use = df
        if live_prices and tk in live_prices and live_prices[tk] > 0:
            d_use = df.copy()
            lp = float(live_prices[tk])
            d_use.iloc[-1, d_use.columns.get_loc("Close")] = lp
            d_use.iloc[-1, d_use.columns.get_loc("High")] = max(float(d_use["High"].iloc[-1]), lp)
            d_use.iloc[-1, d_use.columns.get_loc("Low")] = min(float(d_use["Low"].iloc[-1]), lp)
        info = analyze_52w_and_distribution(d_use)
        if not info:
            continue
        is_kr = tk.endswith(".KS") or tk.endswith(".KQ")
        prev_c = float(d_use["Close"].iloc[-2]) if len(d_use) >= 2 else info["close"]
        chg = ((info["close"] / prev_c - 1.0) * 100.0) if prev_c > 0 else 0.0
        rows.append(
            {
                "ticker": tk,
                "name": nm,
                "theme": th,
                "is_kr": is_kr,
                "market": "🇰🇷 국내" if is_kr else "🇺🇸 해외",
                "is_us_top10": tk in US_TOP10_TICKERS,
                "is_kr_large": tk in KR_LARGE_TICKERS,
                "chg": round(chg, 2),
                **info,
            }
        )
    # 52주 위치 낮은 순(저점에 가장 가까운 순) 정렬
    rows.sort(key=lambda x: (x["pos_52w_pct"], x["profit_holder_pct"]))
    return rows
