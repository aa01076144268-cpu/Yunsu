"""거시·시장 상황 종합 분석 및 경제 지표·뉴스 요약 모듈."""
from __future__ import annotations

import datetime as dt
import io
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

from .data import (_get_session, _ticker, apply_live_bar,
                   fetch_naver_realtime_indices, fetch_ohlcv_batch)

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

# 발표 이후 시장 반응(자금 이동·금리 구조·신용 위험) 추적용 보조 티커
REACTION_TICKERS = ["^IRX", "QQQ", "XLP", "HYG"]

FRED_SERIES = [
    ("FEDFUNDS", "미국 기준금리 (연준)", "level"),
    ("CPIAUCSL", "미국 소비자물가 (CPI, 전년비)", "yoy"),
    ("PCEPI", "미국 PCE 물가 (전년비)", "yoy"),
    ("UNRATE", "미국 실업률", "level"),
    ("PAYEMS", "미국 비농업 신규 고용", "diff_k"),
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


def fetch_fred_releases() -> list[dict]:
    """미국 연준(FRED) 공식 공개 데이터에서 실제 발표된 최신 경제 지표 수집 (무료·키 불필요)."""
    start_date = (dt.date.today() - dt.timedelta(days=560)).strftime("%Y-%m-%d")

    def _one(item: tuple[str, str, str]) -> dict | None:
        sid, name, mode = item
        url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={sid}&cosd={start_date}"
        try:
            sess = _get_session()
            if sess is not None:
                resp = sess.get(url, timeout=6)
                if resp.status_code != 200:
                    return None
                text = resp.text
            else:
                import urllib.request

                req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
                with urllib.request.urlopen(req, timeout=6) as r:
                    text = r.read().decode("utf-8", errors="ignore")
            df = pd.read_csv(io.StringIO(text))
            df.columns = ["date", "val"]
            df["val"] = pd.to_numeric(df["val"], errors="coerce")
            df = df.dropna()
            if len(df) < 3:
                return None
            last_d = str(df["date"].iloc[-1])[:7]  # YYYY-MM
            v_now = float(df["val"].iloc[-1])
            v_prev = float(df["val"].iloc[-2])

            if mode == "yoy":
                if len(df) < 14:
                    return None
                cur = (v_now / float(df["val"].iloc[-13]) - 1) * 100
                prv = (v_prev / float(df["val"].iloc[-14]) - 1) * 100
                diff = cur - prv
                val_str = f"{cur:.2f}%"
                delta_str = f"{diff:+.2f}%p (이전 {prv:.2f}%)"
                if cur >= 3.0:
                    status = "🔴 물가 높음 (금리 인하 제약)"
                elif diff > 0.1:
                    status = "🟡 소폭 반등 (추이 경계)"
                elif cur <= 2.3:
                    status = "🟢 목표치(2%) 근접 · 안정"
                else:
                    status = "🟡 완만 둔화 (지켜볼 구간)"
            elif mode == "diff_k":
                cur = v_now - v_prev  # 천 명 단위
                prv = v_prev - float(df["val"].iloc[-3])
                diff = cur - prv
                val_str = f"{cur / 10:+.1f}만 명"
                delta_str = f"이전 {prv / 10:+.1f}만 명"
                if cur < 50:
                    status = "🔴 고용 급랭 (경기 둔화 우려)"
                elif cur > 250:
                    status = "🟡 고용 과열 (금리 압박 가능)"
                else:
                    status = "🟢 적정 고용 (경기 양호)"
            else:  # level (기준금리, 실업률)
                cur, prv = v_now, v_prev
                diff = cur - prv
                val_str = f"{cur:.2f}%"
                delta_str = f"{diff:+.2f}%p (이전 {prv:.2f}%)"
                if sid == "FEDFUNDS":
                    if diff < -0.05:
                        status = "🟢 금리 인하 흐름"
                    elif diff > 0.05:
                        status = "🔴 금리 인상 압박"
                    elif cur >= 4.0:
                        status = "🟡 고금리 동결 유지"
                    else:
                        status = "🟢 적정 금리 유지"
                else:  # UNRATE
                    if cur >= 4.6:
                        status = "🔴 실업률 상승 (경기 주의)"
                    elif diff >= 0.2:
                        status = "🟡 소폭 상승 (고용 둔화 주시)"
                    else:
                        status = "🟢 고용 안정 구간"

            return {
                "id": sid,
                "name": name,
                "date": last_d,
                "value": cur,
                "prev": prv,
                "diff": diff,
                "val_str": val_str,
                "delta_str": delta_str,
                "status": status,
            }
        except Exception:
            return None

    with ThreadPoolExecutor(max_workers=5) as ex:
        return [r for r in ex.map(_one, FRED_SERIES) if r is not None]


def build_post_release_brief(
    by_name: dict[str, dict],
    reaction: dict[str, pd.DataFrame],
    releases: list[dict],
    score: int,
) -> dict:
    """실제 발표된 경제 지표 + 발표 이후 시장 가격 반응을 결합해 현황 분석·이후 전망·대응 전략 생성."""
    rel = {r["id"]: r for r in releases}
    tnx = by_name.get("미 10년물 금리")
    vix = by_name.get("VIX (공포지수)")
    fx = by_name.get("원/달러 환율")
    gold = by_name.get("국제 금")
    oil = by_name.get("WTI 유가")
    sp = by_name.get("S&P 500")
    nq = by_name.get("나스닥")
    ks = by_name.get("코스피")
    kq = by_name.get("코스닥")

    def _ret(df: pd.DataFrame | None, bars: int) -> float | None:
        if df is None or len(df) <= bars:
            return None
        c = df["Close"]
        return float((c.iloc[-1] / c.iloc[-(bars + 1)] - 1) * 100)

    qqq_r20 = _ret(reaction.get("QQQ"), 20)
    xlp_r20 = _ret(reaction.get("XLP"), 20)
    hyg_r20 = _ret(reaction.get("HYG"), 20)
    irx_df = reaction.get("^IRX")
    irx_last = float(irx_df["Close"].iloc[-1]) if (irx_df is not None and not irx_df.empty) else None

    # ---------- 1. 지표 발표 이후 현재 시장 상황 분석 ----------
    post_analysis: list[str] = []

    cpi = rel.get("CPIAUCSL")
    pce = rel.get("PCEPI")
    fed = rel.get("FEDFUNDS")
    unr = rel.get("UNRATE")

    if cpi and tnx:
        if cpi["value"] >= 2.8 or tnx["last"] >= 4.7:
            post_analysis.append(
                f"🏦 **물가·금리 반응**: 최근 발표된 미국 물가(CPI **{cpi['val_str']}**"
                + (f", PCE **{pce['val_str']}**" if pce else "")
                + f") 이후 미국 10년물 국채금리가 **{tnx['last']:.2f}%** 수준에 머물고 있습니다. "
                + ("최근 5일간 금리가 소폭 진정되는 모습이나, 여전히 높은 금리가 기술주·성장주에 부담을 주고 있습니다."
                   if tnx["r5"] < -0.5 else "시장이 '금리 인하 지연(고금리 장기화)'을 반영하며 주가 상단을 누르는 흐름입니다.")
            )
        else:
            post_analysis.append(
                f"🏦 **물가·금리 반응**: 미국 CPI(**{cpi['val_str']}**)가 안정 흐름을 보이면서 미국 10년물 금리(**{tnx['last']:.2f}%**)도 주식 시장에 우호적인 구간을 유지하고 있습니다."
            )
    elif tnx:
        post_analysis.append(
            f"🏦 **채권 시장 반응**: 미국 10년물 금리가 **{tnx['last']:.2f}%**(최근 5일 {tnx['r5']:+.1f}%)로 움직이며 증시 밸류에이션 방향을 좌우하고 있습니다."
        )

    if qqq_r20 is not None and xlp_r20 is not None:
        spread = qqq_r20 - xlp_r20
        if spread <= -2.0:
            post_analysis.append(
                f"🧭 **자금 이동 (방어 심리 우세)**: 최근 20일간 미국 기술주(QQQ **{qqq_r20:+.1f}%**)가 필수소비재 방어주(XLP **{xlp_r20:+.1f}%**)보다 약합니다. "
                "경제 지표 불확실성 속에 투자자들이 공격적인 성장주에서 방어주·현금으로 이동하는 모습입니다."
            )
        elif spread >= 2.0:
            post_analysis.append(
                f"🧭 **자금 이동 (위험 선호 우세)**: 최근 20일간 미국 기술주(QQQ **{qqq_r20:+.1f}%**)가 방어주(XLP **{xlp_r20:+.1f}%**)를 앞서고 있습니다. "
                "지표 발표를 소화한 뒤 성장주·주도주로 자금이 다시 들어오는 흐름입니다."
            )
        else:
            post_analysis.append(
                f"🧭 **자금 이동 (종목별 장세)**: 기술주(QQQ {qqq_r20:+.1f}%)와 방어주(XLP {xlp_r20:+.1f}%)가 엇비슷해 지수 전체보다 실적·테마별 개별 장세가 나타나고 있습니다."
            )

    pay = rel.get("PAYEMS")
    if unr and hyg_r20 is not None:
        pay_weak = bool(pay and pay["value"] < 50)
        if unr["value"] >= 4.5 or hyg_r20 <= -2.0 or pay_weak:
            pay_txt = f", 신규 고용 **{pay['val_str']}**" if pay else ""
            post_analysis.append(
                f"📉 **경기·고용 신호**: 미국 실업률 **{unr['val_str']}**{pay_txt}, 신용 채권(HYG) 20일 **{hyg_r20:+.1f}%**로 경기·고용 둔화 조짐이 감지됩니다. 부채가 많거나 적자인 중소형주는 피하고 실적 확실한 우량주 위주로 접근하세요."
            )
        else:
            yield_gap = f", 장단기 금리차(10년-3개월) **{tnx['last'] - irx_last:+.2f}%p**" if (tnx and irx_last is not None) else ""
            post_analysis.append(
                f"💪 **경기·고용 신호**: 미국 실업률 **{unr['val_str']}**, 신용 채권(HYG 20일 {hyg_r20:+.1f}%){yield_gap}로 급격한 경기 침체 징후는 크지 않습니다."
            )

    if ks and kq and fx:
        kr_tone = "코스피가 코스닥보다 상대적으로 견조" if ks["r20"] > kq["r20"] + 1.5 else ("코스닥 중소형주 반등세가 두드러짐" if kq["r20"] > ks["r20"] + 1.5 else "코스피·코스닥이 비슷한 흐름")
        post_analysis.append(
            f"🇰🇷 **국내 시장 파급**: 원/달러 환율 **{fx['last']:,.0f}원**(5일 {fx['r5']:+.1f}%) 속에서 {kr_tone}(20일 코스피 {ks['r20']:+.1f}% · 코스닥 {kq['r20']:+.1f}%)을 보이고 있습니다."
        )

    # ---------- 2. 이후 전망 (단기 1~2주 / 중기 1~3개월 + 반전 체크포인트) ----------
    if score >= 25:
        short_outlook = "지수 추세와 변동성 모두 안정적입니다. 향후 1~2주간 경제 지표에서 큰 악재만 없다면 상승 추세(주도주·테마 순환매)가 이어질 가능성이 높습니다."
        mid_outlook = "1~3개월 중기 관점에서도 우호적입니다. 다만 지수가 단기 과열될 때마다 눌림목 조정이 나올 수 있어 추격 매수보다 분할 접근이 유리합니다."
    elif score >= -10:
        short_outlook = "향후 1~2주간 지수는 좁은 박스권에서 등락하며, 물가·고용·금리 뉴스에 따라 하루 단위로 출렁이는 혼조 장세가 예상됩니다."
        mid_outlook = "1~3개월 중기로는 금리와 물가가 확실히 꺾이는지 여부가 방향을 결정합니다. 확인 전까지는 지수 전체보다 강한 테마·실적주 위주의 선별 장세가 이어집니다."
    else:
        short_outlook = "향후 1~2주간 고금리·변동성(VIX) 부담이 남아 있어 반등하더라도 매물이 나오기 쉬운 흔들림 장세가 예상됩니다. 섣부른 바닥 매수는 주의하세요."
        mid_outlook = "1~3개월 중기적으로는 물가 둔화나 국채금리 진정이 확인될 때 본격적인 반등 추세로 돌아설 수 있습니다. 그 전까지는 보수적인 방어 국면으로 봅니다."

    # 시장이 좋아지려면 확인해야 할 구체적 반전 체크포인트
    checkpoints_turn: list[str] = []
    if tnx and tnx["last"] >= 4.5:
        checkpoints_turn.append(f"미 10년물 국채금리가 현재 {tnx['last']:.2f}% → **4.5% 이하**로 내려와 안착할 때")
    if vix and vix["last"] >= 20:
        checkpoints_turn.append(f"공포지수(VIX)가 현재 {vix['last']:.1f} → **20 이하**로 진정될 때")
    if nq and not nq["above_ma20"]:
        checkpoints_turn.append("미국 나스닥 지수가 **20일 평균선 위로 회복**할 때")
    if ks and not ks["above_ma20"]:
        checkpoints_turn.append("국내 코스피 지수가 **20일 평균선 위로 회복**할 때")
    if oil and oil["last"] >= 82:
        checkpoints_turn.append(f"국제 유가(WTI ${oil['last']:.1f})가 **$80 이하**로 진정되어 물가 우려가 줄 때")
    if not checkpoints_turn:
        checkpoints_turn.append("현재 주요 지표가 대체로 양호합니다 — 지수 20일선 유지 여부와 VIX 급등(20 돌파) 여부만 체크하세요.")

    # ---------- 3. 현재 시장 맞춤 실전 대응 전략 (4카드) ----------
    high_rate = bool(tnx and tnx["last"] >= 4.7)
    high_vix = bool(vix and vix["last"] >= 20)
    if score >= 25:
        playbook = [
            ("💼 현금 · 주식 비중", "주식 80~90% · 현금 10~20%", "상승 추세에 올라타는 구간입니다. 다만 돌발 악재 대비 최소 현금 10%는 남겨 두세요."),
            ("🏆 지금 유리한 업종", "주도 성장주 · AI · 반도체 · 강세 테마", "유동성과 추세가 받쳐 주므로 2단계 상승 주도주와 신고가 돌파 종목이 가장 유리합니다."),
            ("🛒 매수 방법", "2단계 상승 종목 · 눌림목/돌파 분할 매수", "추천 종목 중 '중장기'·'스윙' 관점 종목을 2회 분할로 진입해 추세를 길게 가져가세요."),
            ("🛡️ 손절 · 수익 관리", "2ATR 손절 · 50일선 유지 시 보유", "작은 흔들림에 털리지 않도록 여유 있는 손절 기준을 쓰고, 추세가 꺾일 때까지 수익을 키우세요."),
        ]
    elif score >= -10:
        playbook = [
            ("💼 현금 · 주식 비중", "주식 60~70% · 현금 30~40%", "종목별 차별화가 큰 장세입니다. 현금을 30% 이상 쥐고 확실한 기회에서만 쓰세요."),
            ("🏆 지금 유리한 업종", "실적 확실한 대형주 · 20일 강세 테마 대장주" + (" (고금리 시 방산·조선·금융 유리)" if high_rate else ""), "지수가 쉬어도 자금이 몰리는 '유망 테마' 1~2등 대장주에만 집중하는 것이 좋습니다."),
            ("🛒 매수 방법", "추격 매수 금지 · 지지선/눌림목 3회 분할", "급등한 날 따라 사지 말고, 종목 분석의 '매수 추천가' 부근에서 나누어 진입하세요."),
            ("🛡️ 손절 · 수익 관리", "저항선 부근 일부 익절 · 손절가 엄수", "목표 매도가에 도달하면 절반은 먼저 수익을 챙기고 나머지만 추세를 지켜보세요."),
        ]
    else:
        fav_sector = "방산 · 조선 · 필수소비재 · 금융 · 현금창출 우량주" if high_rate else "필수소비재 · 헬스케어 · 배당주 · 단기 반등주"
        playbook = [
            ("💼 현금 · 주식 비중", "현금 60~70% · 주식 30~40% 이하", "지금은 돈을 크게 버는 때가 아니라 **원금을 지키는 구간**입니다. 현금도 가장 강력한 투자입니다."),
            ("🏆 지금 유리한 업종", f"선호: {fav_sector}", "고금리·고변동성에 취약한 적자 테마주·레버리지 ETF는 피하고, 실적이 탄탄한 방어·주도주만 소액으로 보세요."),
            ("🛒 매수 방법", "신규 매수 최소화 · '2개 이상 전략 동시 신호'만 소액", "무리해서 사지 말고, 정말 강한 2단계 상승 종목이거나 단기 과매도 반등만 평소 절반 이하 금액으로 접근하세요."),
            ("🛡️ 손절 · 수익 관리", f"{'1.5ATR 타이트 손절' if high_vix else '손절선 엄수'} · +4~7% 단기 수익 실현", "반등이 나와도 욕심내지 말고 짧게 끊어 치며, 손절가를 깨면 미련 없이 정리하는 것이 핵심입니다."),
        ]

    return {
        "releases": releases,
        "post_analysis": post_analysis,
        "short_outlook": short_outlook,
        "mid_outlook": mid_outlook,
        "checkpoints_turn": checkpoints_turn,
        "playbook": playbook,
    }


def analyze_macro(include_news: bool = True, include_releases: bool = False) -> dict:
    """배치 조회 + 네이버 실시간 지수 반영으로 거시 지표·시장 날씨·향후 전망 초고속 생성."""
    tks = [tk for _, tk, _, _ in MACRO_ITEMS] + (REACTION_TICKERS if include_releases else [])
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

    reaction = {tk: batch.get(tk) for tk in REACTION_TICKERS} if include_releases else {}
    return {
        "items": fetched,
        "by_name": by_name,
        "reaction": reaction,
        "score": score,
        "weather": weather,  # (title, level, outlook, cash_guide)
        "bullets": bullets,
        "checkpoints": upcoming_checkpoints(),
        "news": news,
        "events": ECON_EVENTS,
        "updated_at": dt.datetime.now(dt.timezone(dt.timedelta(hours=9))).strftime("%H:%M:%S KST"),
    }
