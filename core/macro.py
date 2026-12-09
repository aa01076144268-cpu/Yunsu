"""거시·시장 상황 종합 분석 및 경제 지표·뉴스 요약 모듈."""
from __future__ import annotations

import datetime as dt

import numpy as np
import pandas as pd

from .data import (_ticker, apply_live_bar, fetch_naver_realtime_indices,
                   fetch_ohlcv_batch)

MACRO_ITEMS = [
    ("코스피", "^KS11", "index", "pt"),
    ("코스닥", "^KQ11", "index", "pt"),
    ("S&P 500", "^GSPC", "index", "pt"),
    ("나스닥", "^IXIC", "index", "pt"),
    ("VIX (공포지수)", "^VIX", "vol", ""),
    ("미 10년물 금리", "^TNX", "rate", "%"),
    ("원/달러 환율", "KRW=X", "fx", "원"),
    ("달러 인덱스", "DX-Y.NYB", "fx", ""),
    ("국제 금", "GC=F", "commodity", "$"),
    ("WTI 유가", "CL=F", "commodity", "$"),
]

# 주요 정기 경제 지표 (발표 시 시장 반응 가이드)
ECON_EVENTS = [
    {
        "지표": "🇺🇸 FOMC 금리 결정 (연준)",
        "발표 주기": "연 8회 (약 6주 간격, 목요일 새벽)",
        "예상보다 높으면(매파)": "🔴 금리 부담 → 성장주·나스닥 하락 압력",
        "예상보다 낮으면(비둘기)": "🟢 유동성 기대 → 증시 전반 강한 반등",
    },
    {
        "지표": "🇺🇸 미국 CPI (소비자물가지수)",
        "발표 주기": "매월 중순 (10~15일경, 밤 9:30/10:30)",
        "예상보다 높으면(매파)": "🔴 인플레 우려·금리 상승 → 주식 단기 급락 주의",
        "예상보다 낮으면(비둘기)": "🟢 금리 인하 기대 → 기술주·성장주 강세",
    },
    {
        "지표": "🇺🇸 미국 고용보고서 (비농업 고용 · 실업률)",
        "발표 주기": "매월 첫째 주 금요일 (밤 9:30/10:30)",
        "예상보다 높으면(매파)": "🟡 경기 호조이나 임금·금리 압박 시 혼조",
        "예상보다 낮으면(비둘기)": "🔴 급랭 시 경기침체 공포 / 완만 둔화 시 호재",
    },
    {
        "지표": "🇺🇸 미국 PCE 물가지수",
        "발표 주기": "매월 말 금요일 (연준 최우선 물가 지표)",
        "예상보다 높으면(매파)": "🔴 연준 긴축 경계 → 채권금리 상승·증시 압박",
        "예상보다 낮으면(비둘기)": "🟢 물가 안정 확인 → 증시 우호적",
    },
    {
        "지표": "🇰🇷 한국은행 금통위 · 수출입 동향",
        "발표 주기": "금통위 연 8회 / 수출입 매월 1일",
        "예상보다 높으면(매파)": "🟢 수출 호조 시 반도체·조선·자동차 강세",
        "예상보다 낮으면(비둘기)": "🔴 수출 둔화·환율 급등 시 외국인 수급 부담",
    },
]


def _summarize_df(name: str, tk: str, cat: str, unit: str, df: pd.DataFrame) -> dict | None:
    if df is None or df.empty or len(df) < 25:
        return None
    c = df["Close"]
    last = float(c.iloc[-1])
    prev = float(c.iloc[-2])
    r1 = (last / prev - 1) * 100
    r5 = (last / float(c.iloc[-6]) - 1) * 100 if len(c) > 6 else 0.0
    r20 = (last / float(c.iloc[-21]) - 1) * 100 if len(c) > 21 else 0.0
    ma20 = float(c.tail(20).mean())
    ma60 = float(c.tail(60).mean()) if len(c) >= 60 else ma20
    return {
        "name": name,
        "ticker": tk,
        "cat": cat,
        "unit": unit,
        "last": last,
        "r1": r1,
        "r5": r5,
        "r20": r20,
        "above_ma20": last > ma20,
        "above_ma60": last > ma60,
        "date": df.index[-1].strftime("%Y-%m-%d"),
    }


def fetch_market_news(limit: int = 6) -> list[dict]:
    """Yahoo Finance 대표 지수에서 최신 글로벌·경제 뉴스 수집."""
    out, seen = [], set()
    for tk in ("^GSPC", "^IXIC"):
        try:
            items = _ticker(tk).news or []
        except Exception:
            continue
        for raw in items:
            c = raw.get("content", raw) if isinstance(raw, dict) else {}
            title = (c.get("title") or "").strip()
            if not title or title in seen:
                continue
            seen.add(title)
            url = (
                (c.get("canonicalUrl") or {}).get("url")
                or (c.get("clickThroughUrl") or {}).get("url")
                or c.get("link")
                or ""
            )
            pub = (c.get("pubDate") or "")[:10]
            low = title.lower()
            if any(w in low for w in ("fed", "rate", "fomc", "powell", "treasury", "yield")):
                tag = "🏦 금리·연준"
            elif any(w in low for w in ("cpi", "inflation", "jobs", "payroll", "pce", "gdp", "economy")):
                tag = "📊 경제지표"
            elif any(w in low for w in ("ai", "nvidia", "chip", "semiconductor", "tech")):
                tag = "💻 AI·기술"
            else:
                tag = "🌐 글로벌 시장"
            out.append({"tag": tag, "title": title, "date": pub, "url": url})
            if len(out) >= limit:
                return out
    return out


def upcoming_checkpoints(today: dt.date | None = None) -> list[str]:
    """현재 월 기준 다가오는 주요 거시 체크포인트 간단 안내."""
    d = today or dt.date.today()
    day = d.day
    notes = []
    if day <= 7:
        notes.append("📅 **이번 주 체크**: 월초 **미국 고용보고서(첫째 주 금요일)** 및 **한국 월간 수출입 지표(1일)** 발표 구간 — 변동성 유의")
    elif day <= 16:
        notes.append("📅 **이번 주 체크**: 월 중순 **미국 CPI(소비자물가)** 및 **FOMC(개최 월)** 집중 구간 — 발표 직후 금리·나스닥 방향 확인 필요")
    elif day <= 24:
        notes.append("📅 **이번 주 체크**: 중순 지표 소화 이후 **기업 실적·테마 순환매** 중심 장세, 월말 **PCE 물가** 대기")
    else:
        notes.append("📅 **이번 주 체크**: 월말 **미국 PCE 물가지수** 및 다음 달 초 **고용보고서** 경계 구간")
    return notes


def analyze_macro(include_news: bool = True) -> dict:
    """배치 조회 + 네이버 실시간 지수 반영으로 거시 지표·시장 날씨·향후 전망 초고속 생성."""
    tks = [tk for _, tk, _, _ in MACRO_ITEMS]
    batch = fetch_ohlcv_batch(tks, period="6mo", interval="1d")
    naver_idx = fetch_naver_realtime_indices()

    fetched = []
    for name, tk, cat, unit in MACRO_ITEMS:
        df = batch.get(tk)
        if df is not None and tk in naver_idx:
            df = apply_live_bar(df, naver_idx[tk], tz_hours=9)
        item = _summarize_df(name, tk, cat, unit, df)
        if item is not None:
            fetched.append(item)

    by_name = {x["name"]: x for x in fetched}
    news = fetch_market_news(limit=6) if include_news else []

    score = 0
    bullets: list[str] = []

    # 1) 미국·한국 지수 추세
    idx_names = ["코스피", "코스닥", "S&P 500", "나스닥"]
    above20 = sum(1 for k in idx_names if k in by_name and by_name[k]["above_ma20"])
    above60 = sum(1 for k in idx_names if k in by_name and by_name[k]["above_ma60"])
    score += (above20 - 2) * 12 + (above60 - 2) * 10

    kr_ok = sum(1 for k in ("코스피", "코스닥") if k in by_name and by_name[k]["above_ma20"])
    us_ok = sum(1 for k in ("S&P 500", "나스닥") if k in by_name and by_name[k]["above_ma20"])
    if kr_ok == 2 and us_ok == 2:
        bullets.append("📈 **증시 추세**: 한국·미국 주요 지수가 모두 20일선 위에서 양호한 상승 흐름을 유지 중입니다.")
    elif kr_ok == 0 and us_ok == 0:
        bullets.append("📉 **증시 추세**: 한국·미국 지수가 모두 단기 추세선(20일선) 아래에 있어 전반적 조정 구간입니다.")
    else:
        strong = "한국장" if kr_ok > us_ok else "미국장"
        weak = "미국장" if kr_ok > us_ok else "한국장"
        bullets.append(f"⚖️ **증시 차별화**: {strong}이 상대적으로 견조한 반면, {weak}은 단기 숨고르기(20일선 아래) 상태입니다.")

    # 2) VIX 공포지수
    vix = by_name.get("VIX (공포지수)")
    if vix:
        v = vix["last"]
        if v >= 25:
            score -= 28
            bullets.append(f"🚨 **변동성(VIX {v:.1f})**: 공포·고변동성 구간입니다. 일간 급등락이 크므로 포지션을 줄이고 손절을 엄격히 지키세요.")
        elif v >= 20:
            score -= 14
            bullets.append(f"⚠️ **변동성(VIX {v:.1f})**: 경계 구간(20 이상)입니다. 경제 지표·뉴스에 시장이 민감하게 흔들릴 수 있습니다.")
        elif v <= 15:
            score += 12
            bullets.append(f"😌 **변동성(VIX {v:.1f})**: 매우 안정적인 시장입니다. 추세 매매와 스윙 보유에 우호적인 환경입니다.")
        else:
            bullets.append(f"🙂 **변동성(VIX {v:.1f})**: 평소 수준의 변동성입니다.")

    # 3) 미국 10년물 금리
    tnx = by_name.get("미 10년물 금리")
    if tnx:
        y = tnx["last"]
        if y >= 4.75:
            score -= 20
            bullets.append(f"🏦 **고금리 부담(미 10년물 {y:.2f}%)**: 금리가 매우 높은 구간이라 기술주·성장주 밸류에이션에 지속적인 압박이 걸립니다.")
        elif y >= 4.3 and tnx["r20"] > 3:
            score -= 10
            bullets.append(f"🏦 **금리 상승세(미 10년물 {y:.2f}%)**: 최근 금리가 빠르게 올라 성장주·코스닥에 단기 부담입니다.")
        elif tnx["r20"] < -3:
            score += 12
            bullets.append(f"🏦 **금리 안정(미 10년물 {y:.2f}%)**: 금리가 내려오는 흐름으로 주식 시장, 특히 성장주·반도체에 우호적입니다.")
        else:
            bullets.append(f"🏦 **금리(미 10년물 {y:.2f}%)**: 큰 급변 없이 보합권입니다.")

    # 4) 원/달러 & 원자재 (인플레·안전자산)
    fx = by_name.get("원/달러 환율")
    if fx:
        if fx["last"] >= 1400 and fx["r20"] > 1:
            score -= 10
            bullets.append(f"💱 **환율 부담(원/달러 {fx['last']:,.0f}원)**: 원화 약세가 심해 국내 외국인 수급에 부담 요인입니다.")
        elif fx["r5"] < -1.0:
            score += 5
            bullets.append(f"💱 **환율 안정(원/달러 {fx['last']:,.0f}원)**: 원화가 강세로 돌아서며 국내 외국인 수급에 긍정적입니다.")

    gold = by_name.get("국제 금")
    oil = by_name.get("WTI 유가")
    if oil and oil["last"] >= 82 and oil["r20"] > 4:
        score -= 8
        bullets.append(f"🛢️ **유가 상승(WTI ${oil['last']:.1f})**: 유가 강세로 물가(인플레) 재자극 우려가 커질 수 있습니다.")
    if gold and gold["r20"] > 4:
        bullets.append(f"🥇 **안전자산 선호(금 ${gold['last']:,.0f}, 20일 {gold['r20']:+.1f}%)**: 시장 불확실성 헤지 수요로 금이 강세입니다.")

    # 5) 종합 날씨 & 향후 대응 가이드
    score = int(np.clip(score, -100, 100))
    if score >= 25:
        weather = ("☀️ 강세장 (우호적)", "success",
                   "전반적인 시장 분위기와 추세가 좋습니다. 2단계 상승 주도주 중심으로 중장기·스윙 비중을 적극 가져가기 좋은 구간입니다.",
                   "현금 10~20% · 주식 80~90% (주도주 중심)")
    elif score >= -10:
        weather = ("⛅ 혼조 · 선별 장세", "info",
                   "지수 전체가 크게 밀리지는 않지만 금리·지표 경계감으로 종목별 차별화가 심합니다. 지수 추격보다 확실한 매수 신호 종목과 유망 테마만 선별하세요.",
                   "현금 30~40% · 주식 60~70% (분할 매수)")
    elif score >= -35:
        weather = ("🌧️ 경계 · 조정 장세", "warning",
                   "고금리·변동성 확대 또는 지수 약세로 한동안 흔들림이 클 수 있습니다. 신규 매수는 보수적으로 줄이고, 진입하더라도 짧게(단기·스윙) 대응하며 손절선을 꼭 지키세요.",
                   "현금 50~60% · 주식 40~50% (짧은 대응)")
    else:
        weather = ("⛈️ 약세 · 공포 장세", "error",
                   "지수와 거시 지표가 모두 부담스러운 구간입니다. 바닥을 섣불리 예측하기보다 현금을 지키며 시장이 진정될 때까지 기다리는 것이 최선입니다.",
                   "현금 70% 이상 · 관망 우선")

    return {
        "items": fetched,
        "by_name": by_name,
        "score": score,
        "weather": weather,  # (title, level, outlook, cash_guide)
        "bullets": bullets,
        "checkpoints": upcoming_checkpoints(),
        "news": news,
        "events": ECON_EVENTS,
        "updated_at": dt.datetime.now(dt.timezone(dt.timedelta(hours=9))).strftime("%H:%M:%S KST"),
    }
