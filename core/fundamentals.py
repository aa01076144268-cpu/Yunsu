"""기업 재무 요약 및 재무제표 기반 체력·전망 해석 모듈 (yfinance .info 기반)."""
from __future__ import annotations

from .data import _ticker, is_korean


def _fmt_mcap(v: float | None, kr: bool) -> str:
    if not v or v <= 0:
        return "-"
    if kr:
        jo = v / 1e12
        if jo >= 1:
            return f"{jo:,.1f}조 원"
        return f"{v / 1e8:,.0f}억 원"
    if v >= 1e12:
        return f"${v / 1e12:,.2f}T"
    if v >= 1e9:
        return f"${v / 1e9:,.1f}B"
    return f"${v / 1e6:,.0f}M"


def _fmt_fcf(v: float | None, kr: bool) -> str:
    if v is None:
        return "-"
    sign = "+" if v > 0 else ""
    if kr:
        if abs(v) >= 1e12:
            return f"{sign}{v / 1e12:,.1f}조 원"
        return f"{sign}{v / 1e8:,.0f}억 원"
    if abs(v) >= 1e9:
        return f"{sign}${v / 1e9:,.1f}B"
    return f"{sign}${v / 1e6:,.0f}M"


def analyze_fundamentals(ticker: str, macro: dict | None = None) -> dict:
    """종목의 주요 재무 지표 추출 + 초보자용 현재 체력 해석 및 예상 시나리오 생성."""
    try:
        info = _ticker(ticker).info or {}
    except Exception:
        info = {}

    if not info:
        return {"ok": False}

    kr = is_korean(ticker)
    mcap = info.get("marketCap")
    pe = info.get("trailingPE")
    fpe = info.get("forwardPE")
    pbr = info.get("priceToBook")
    rev_g = info.get("revenueGrowth")       # decimal (0.15 = +15%)
    earn_g = info.get("earningsGrowth")     # decimal
    op_m = info.get("operatingMargins")     # decimal
    prof_m = info.get("profitMargins")      # decimal
    roe = info.get("returnOnEquity")        # decimal
    dte = info.get("debtToEquity")          # already % (84.3 = 84.3%)
    curr_r = info.get("currentRatio")
    div_y = info.get("dividendYield")       # already % in recent yfinance (0.76 = 0.76%)
    fcf = info.get("freeCashflow")

    # 재무 지표가 아예 없는 ETF 등 판별
    core_vals = [pe, fpe, pbr, rev_g, op_m, roe, dte]
    if all(v is None for v in core_vals):
        return {"ok": False, "note": "ETF 또는 재무제표가 제공되지 않는 종목입니다."}

    # 배당수익률 이상치 방어 (간혹 소수/퍼센트 혼재 가능성 체크)
    if div_y is not None and div_y > 25:
        div_y = None

    metrics = [
        ("시가총액", _fmt_mcap(mcap, kr)),
        ("PER (현재 / 예상)", f"{pe:.1f}배" if pe else "-" + (f" / {fpe:.1f}배" if fpe else "")),
        ("매출 성장률", f"{rev_g * 100:+.1f}%" if rev_g is not None else "-"),
        ("영업이익률", f"{op_m * 100:.1f}%" if op_m is not None else "-"),
        ("ROE (자본효율)", f"{roe * 100:.1f}%" if roe is not None else "-"),
        ("부채비율", f"{dte:.0f}%" if dte is not None else "-"),
        ("잉여현금(FCF)", _fmt_fcf(fcf, kr)),
        ("배당수익률", f"{div_y:.2f}%" if div_y is not None else "-"),
    ]
    # PER 포맷 정리 (pe가 None이고 fpe만 있을 때)
    if pe and fpe:
        pe_str = f"{pe:.1f}배 / {fpe:.1f}배"
    elif pe:
        pe_str = f"{pe:.1f}배"
    elif fpe:
        pe_str = f"예상 {fpe:.1f}배"
    else:
        pe_str = "-"
    metrics[1] = ("PER (현재 / 예상)", pe_str)

    # ---------------- 1. 재무제표로 알 수 있는 현재 체력 ----------------
    insights: list[str] = []
    score = 0

    # 성장성
    if rev_g is not None:
        rg = rev_g * 100
        if rg >= 20:
            score += 2
            eg_txt = f", 순이익 {earn_g * 100:+.1f}%" if earn_g is not None else ""
            insights.append(f"🚀 **빠른 성장세**: 매출이 전년 대비 **{rg:+.1f}%**{eg_txt} 늘며 외형이 빠르게 커지는 고성장 기업입니다.")
        elif rg >= 5:
            score += 1
            insights.append(f"📈 **꾸준한 성장**: 매출이 전년 대비 **{rg:+.1f}%** 증가하며 안정적으로 사업을 키워가고 있습니다.")
        elif rg >= -3:
            insights.append(f"➖ **성장 정체**: 매출 성장률이 **{rg:+.1f}%**로 제자리걸음 중입니다. 새로운 성장 동력이 필요합니다.")
        else:
            score -= 2
            insights.append(f"📉 **매출 역성장 주의**: 매출이 전년 대비 **{rg:+.1f}%** 줄어들고 있어 업황 회복 확인이 필요합니다.")

    # 수익성
    if op_m is not None:
        om = op_m * 100
        roe_txt = f" · ROE **{roe * 100:.1f}%**" if roe is not None else ""
        if om >= 20:
            score += 2
            insights.append(f"💎 **높은 수익성**: 영업이익률 **{om:.1f}%**{roe_txt}로 본업에서 돈을 매우 잘 버는 우량 체질입니다.")
        elif om >= 8:
            score += 1
            insights.append(f"✅ **양호한 수익성**: 영업이익률 **{om:.1f}%**{roe_txt}로 안정적인 흑자 구조를 유지하고 있습니다.")
        elif om > 0:
            insights.append(f"⚠️ **낮은 마진**: 영업이익률이 **{om:.1f}%**로 얇은 편이라 원가 상승이나 경기 둔화에 이익이 흔들릴 수 있습니다.")
        else:
            score -= 2
            insights.append(f"🚨 **영업 적자**: 영업이익률 **{om:.1f}%**로 아직 적자 상태입니다. 실적 흑자 전환 전까지는 변동성이 매우 큽니다.")

    # 재무 안전성 (부채·현금흐름)
    if dte is not None or fcf is not None:
        if dte is not None and dte <= 60 and (fcf is None or fcf > 0):
            score += 1
            fcf_txt = f" · 잉여현금 {_fmt_fcf(fcf, kr)}" if fcf is not None else ""
            insights.append(f"🛡️ **탄탄한 재무 안전성**: 부채비율 **{dte:.0f}%**{fcf_txt}로 빚 부담이 적어 불황이나 고금리에도 버티는 힘이 좋습니다.")
        elif (dte is not None and dte >= 150) or (fcf is not None and fcf < 0):
            score -= 1
            parts = []
            if dte is not None and dte >= 150:
                parts.append(f"부채비율 **{dte:.0f}%**로 빚 부담이 높음")
            if fcf is not None and fcf < 0:
                parts.append(f"잉여현금흐름 **{_fmt_fcf(fcf, kr)}** 유출")
            insights.append(f"⚠️ **재무 부담 체크**: {' · '.join(parts)} 상태라 고금리 환경에서는 이자·자금 조달 부담에 유의해야 합니다.")
        elif dte is not None:
            insights.append(f"🙂 **무난한 재무 구조**: 부채비율 **{dte:.0f}%**로 일반적인 수준입니다.")

    # ---------------- 2. 재무 흐름으로 예상해볼 수 있는 점 ----------------
    expectations: list[str] = []
    ref_pe = fpe or pe
    tnx = (macro or {}).get("by_name", {}).get("미 10년물 금리")
    high_rate = bool(tnx and tnx["last"] >= 4.7)

    if pe and fpe and pe > 0 and fpe > 0:
        if fpe < pe * 0.85:
            expectations.append(
                f"📊 **실적 개선 기대**: 현재 PER({pe:.1f}배)보다 향후 예상 PER({fpe:.1f}배)이 낮아, 시장에서는 **앞으로 이익이 더 늘어날 것**으로 보고 있습니다."
            )
        elif fpe > pe * 1.15:
            expectations.append(
                f"📉 **이익 둔화 우려**: 현재 PER({pe:.1f}배)보다 향후 예상 PER({fpe:.1f}배)이 높아, 단기적으로 이익 증가 속도가 둔화될 가능성이 반영되어 있습니다."
            )

    if ref_pe is not None and ref_pe > 0:
        if ref_pe >= 40:
            rate_warn = " 특히 지금처럼 금리가 높은 시기에는" if high_rate else ""
            expectations.append(
                f"⚡ **높은 기대감 · 변동성 예상**: 예상/현재 PER이 **{ref_pe:.1f}배**로 미래 성장 기대가 주가에 크게 반영되어 있습니다.{rate_warn} 실적 발표가 기대에 조금만 못 미쳐도 주가가 크게 출렁일 수 있습니다."
            )
        elif ref_pe <= 12 and (op_m is not None and op_m > 0.08):
            expectations.append(
                f"🛡️ **저평가 · 하방 방어 기대**: 이익 대비 주가(PER **{ref_pe:.1f}배**)가 부담 없는 수준이라, 시장이 흔들려도 실적과 자산가치가 주가 하단을 받쳐줄 가능성이 높습니다."
            )
        else:
            expectations.append(
                f"⚖️ **적정 가격대**: PER **{ref_pe:.1f}배** 수준으로 실적 성장과 주가 흐름이 나란히 움직일 가능성이 높습니다."
            )

    if fcf is not None and fcf > 0 and div_y is not None and div_y >= 3.0:
        expectations.append(
            f"💵 **배당·현금 방어력**: 잉여현금({_fmt_fcf(fcf, kr)})이 넉넉하고 배당수익률(**{div_y:.1f}%**)이 높아, 중장기 보유 시 배당 매력이 주가 하락을 완충해 줄 수 있습니다."
        )
    elif fcf is not None and fcf < 0 and (curr_r is not None and curr_r < 1.0):
        expectations.append(
            "🚨 **자금 조달 리스크 유의**: 현금이 빠져나가고 단기 유동비율(1 미만)이 낮아, 향후 차입이나 유상증자 등 자금 조달 이슈가 나올 수 있는지 지켜봐야 합니다."
        )

    if not expectations:
        expectations.append("재무 지표상 특이 리스크는 크지 않으며, 차트 추세와 분기 실적 발표 방향에 따라 주가가 움직일 가능성이 높습니다.")

    if score >= 4:
        grade = "🟢 재무 우량 · 고성장 체질"
    elif score >= 2:
        grade = "🟢 탄탄한 우량 재무"
    elif score >= 0:
        grade = "🟡 무난 · 실적 추이 관찰"
    else:
        grade = "🔴 수익성·재무 부담 주의"

    return {
        "ok": True,
        "grade": grade,
        "metrics": metrics,
        "insights": insights,
        "expectations": expectations,
    }
