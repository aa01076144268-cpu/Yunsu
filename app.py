"""📈 쉬운 주식 일봉 사이클 · 10대 트레이더 매수/매도 타이밍 · 유망 테마 분석기 (Streamlit)."""
from __future__ import annotations

import datetime as dt

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from core.cycles import STAGE_INFO
from core.data import (KR_STOCKS, KR_THEMES, US_STOCKS, US_THEMES,
                       display_name, fetch_ohlcv, is_korean,
                       market_session_status, market_snapshot, resolve_ticker,
                       theme_of)
from core.indicators import add_indicators
from core.macro import analyze_macro, fetch_market_news
from core.scanner import fetch_base_histories, scan_with_realtime
from core.signals import evaluate_daily_signals

st.set_page_config(
    page_title="주식 10대 트레이더 · 유망 테마 분석기",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
    <style>
    .block-container { padding-top: 3.8rem !important; padding-bottom: 2.5rem; }
    @media (max-width: 768px) {
        .block-container { padding-left: 0.75rem; padding-right: 0.75rem; padding-top: 4.2rem !important; }
        div[data-testid="stMetricValue"] { font-size: 1.2rem; }
    }
    </style>
    """,
    unsafe_allow_html=True,
)

UP, DOWN = "#f04452", "#3182f6"  # 토스증권 스타일: 상승 레드, 하락 블루

CHART_RANGES = {
    "1개월": 22,
    "3개월": 65,
    "6개월": 130,
    "1년": 252,
    "2년": 520,
}

STATUS_BADGE = {
    "BUY_NOW": "🟢 매수 신호",
    "HOLD": "📈 보유 중",
    "SELL_NOW": "🔴 매도 신호",
    "WAIT": "⏸ 관망 (대기)",
}

PERIOD_OPTIONS = {
    "1년": "1y",
    "2년 (추천)": "2y",
    "5년": "5y",
}


def now_kst_str() -> str:
    return dt.datetime.now(dt.timezone(dt.timedelta(hours=9))).strftime("%H:%M:%S")


# ============================ 데이터 캐시 ============================
@st.cache_data(ttl=3600, show_spinner=False)
def c_resolve(q: str):
    return resolve_ticker(q)


@st.cache_data(ttl=86400, show_spinner=False)
def c_name(tk: str):
    return display_name(tk)


@st.cache_data(ttl=20, show_spinner=False)
def c_load(tk: str, period: str):
    fetch_p = "2y" if period == "1y" else period
    return fetch_ohlcv(tk, interval="1d", period=fetch_p, live_kr=True, live_us=True)


@st.cache_data(ttl=60, show_spinner=False)
def c_market():
    return market_snapshot()


@st.cache_data(ttl=30, show_spinner=False)
def c_macro():
    return analyze_macro(include_news=False)


@st.cache_data(ttl=600, show_spinner=False)
def c_macro_news():
    return fetch_market_news(limit=6)


@st.cache_data(ttl=3600, show_spinner=False)
def c_base_histories(scope: str, extra_tuple: tuple[str, ...]):
    return fetch_base_histories(scope=scope, extra_queries=list(extra_tuple))


@st.cache_data(ttl=30, show_spinner=False)
def c_scan(scope: str, extra_tuple: tuple[str, ...], macro_score_key: int):
    macro = c_macro()
    base = c_base_histories(scope, extra_tuple)
    res, themes = scan_with_realtime(base, macro=macro)
    return res, themes, now_kst_str()


# ============================ 포맷 / 차트 ============================
def fmt_price(v: float | None, tk: str) -> str:
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "-"
    return f"{v:,.0f}원" if is_korean(tk) else f"${v:,.2f}"


def stage_runs(stage: pd.Series):
    v = stage.to_numpy()
    runs, s = [], 0
    for i in range(1, len(v) + 1):
        if i == len(v) or v[i] != v[s]:
            runs.append((s, i - 1, int(v[s])))
            s = i
    return runs


def build_simple_chart(
    view: pd.DataFrame,
    stage_slice: pd.Series,
    trades: list,
    offset: int,
    tk: str,
    sup: dict | None,
    res: dict | None,
    show_bg: bool = True,
    plan_overlay: dict | None = None,
    chart_style: str = "line",
    allow_zoom: bool = False,
):
    """토스증권 스타일 모바일 친화적 차트 (기본 줌 잠금, 우측 Y축, 최고/최저가 표시)."""
    n = len(view)
    x = np.arange(n)
    labels = [t.strftime("%Y.%m.%d") for t in view.index]
    kr = is_korean(tk)
    p_fmt = ",.0f" if kr else ",.2f"
    prefix = "" if kr else "$"
    suffix = "원" if kr else ""

    is_up_period = float(view["Close"].iloc[-1]) >= float(view["Close"].iloc[0])
    main_color = UP if is_up_period else DOWN
    fill_color = "rgba(240,68,82,0.10)" if is_up_period else "rgba(49,130,246,0.10)"

    fig = make_subplots(
        rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.04, row_heights=[0.80, 0.20]
    )

    if show_bg:
        for s, e, sg in stage_runs(stage_slice):
            if sg == 0:
                continue
            fig.add_vrect(
                x0=s - 0.5, x1=e + 0.5, fillcolor=STAGE_INFO[sg][2],
                line_width=0, layer="below", row=1, col=1,
            )

    if chart_style == "line":
        # 토스 스타일 깔끔한 영역 채움 라인차트
        fig.add_trace(
            go.Scatter(
                x=x,
                y=view["Close"],
                mode="lines",
                name="종가",
                line=dict(color=main_color, width=2.4),
                fill="tozeroy",
                fillcolor=fill_color,
                hovertemplate=f"종가: {prefix}%{{y:{p_fmt}}}{suffix}<extra></extra>",
            ),
            row=1, col=1,
        )
        # 기간 최고가 / 최저가 포인트 & 라벨 (토스 스타일)
        hi_i = int(np.argmax(view["High"].to_numpy()))
        lo_i = int(np.argmin(view["Low"].to_numpy()))
        hi_v = float(view["Close"].iloc[hi_i])
        lo_v = float(view["Close"].iloc[lo_i])
        fig.add_trace(
            go.Scatter(
                x=[hi_i, lo_i],
                y=[hi_v, lo_v],
                mode="markers+text",
                showlegend=False,
                marker=dict(size=7, color=[UP, DOWN], line=dict(width=1.5, color="white")),
                text=[f"최고 {fmt_price(hi_v, tk)}", f"최저 {fmt_price(lo_v, tk)}"],
                textposition=["top center", "bottom center"],
                textfont=dict(size=11, color="#4e5968"),
                hoverinfo="skip",
            ),
            row=1, col=1,
        )
        # 60일·150일 핵심 추세선만 은은하게
        for col, name, color in (("SMA20", "20일선", "#ff9800"), ("SMA150", "150일선", "#8b95a1")):
            if col in view and view[col].notna().any():
                fig.add_trace(
                    go.Scatter(
                        x=x, y=view[col], name=name, line=dict(color=color, width=1.1, dash="dot"),
                        hovertemplate=f"{name}: {prefix}%{{y:{p_fmt}}}{suffix}<extra></extra>",
                    ),
                    row=1, col=1,
                )
    else:
        fig.add_trace(
            go.Candlestick(
                x=x, open=view["Open"], high=view["High"], low=view["Low"], close=view["Close"],
                name="일봉", increasing_line_color=UP, decreasing_line_color=DOWN,
                increasing_fillcolor=UP, decreasing_fillcolor=DOWN,
            ),
            row=1, col=1,
        )
        for col, name, color, width in (
            ("SMA20", "20일선", "#ffb300", 1.3),
            ("SMA60", "60일선", "#00b894", 1.3),
            ("SMA150", "150일선", "#6d4c41", 1.7),
        ):
            if col in view and view[col].notna().any():
                fig.add_trace(
                    go.Scatter(
                        x=x, y=view[col], name=name, line=dict(color=color, width=width),
                        hovertemplate=f"{name}: {prefix}%{{y:{p_fmt}}}{suffix}<extra></extra>",
                    ),
                    row=1, col=1,
                )

    # 현재가 수평 기준선 (토스 스타일)
    last_close = float(view["Close"].iloc[-1])
    fig.add_hline(
        y=last_close, line_dash="dot", line_color="rgba(139,149,161,0.55)", line_width=1, row=1, col=1
    )

    if plan_overlay:
        fig.add_hline(
            y=plan_overlay["buy_price"], line_dash="solid", line_color="rgba(49,130,246,0.9)", line_width=1.4,
            row=1, col=1, annotation_text=f"🟢 매수 {fmt_price(plan_overlay['buy_price'], tk)}",
            annotation_position="bottom left", annotation_font_size=11,
        )
        fig.add_hline(
            y=plan_overlay["target_price"], line_dash="dash", line_color="rgba(0,180,90,0.95)", line_width=1.5,
            row=1, col=1, annotation_text=f"💰 목표 {fmt_price(plan_overlay['target_price'], tk)} ({plan_overlay['target_pct']:+.1f}%)",
            annotation_position="top left", annotation_font_size=11,
        )
        fig.add_hline(
            y=plan_overlay["stop_price"], line_dash="dot", line_color="rgba(240,68,82,0.95)", line_width=1.5,
            row=1, col=1, annotation_text=f"🛡️ 손절 {fmt_price(plan_overlay['stop_price'], tk)} ({plan_overlay['stop_pct']:.1f}%)",
            annotation_position="bottom right", annotation_font_size=11,
        )
    else:
        if sup:
            fig.add_hline(
                y=sup["price"], line_dash="dash", line_color="rgba(0,160,80,0.8)", line_width=1.1,
                row=1, col=1, annotation_text=f"지지 {fmt_price(sup['price'], tk)}",
                annotation_position="bottom left", annotation_font_size=11,
            )
        if res:
            fig.add_hline(
                y=res["price"], line_dash="dash", line_color="rgba(240,68,82,0.8)", line_width=1.1,
                row=1, col=1, annotation_text=f"저항 {fmt_price(res['price'], tk)}",
                annotation_position="top left", annotation_font_size=11,
            )

    buys_x, buys_y, buys_txt = [], [], []
    sells_x, sells_y, sells_txt = [], [], []
    for t in trades:
        if t.entry_idx >= offset:
            xi = t.entry_idx - offset
            buys_x.append(xi)
            y_ref = float(view["Close"].iloc[xi]) if chart_style == "line" else float(view["Low"].iloc[xi]) * 0.978
            buys_y.append(y_ref)
            buys_txt.append(f"매수 {fmt_price(t.entry_price, tk)} ({labels[xi]})")
        if t.exit_idx >= offset and t.reason != "보유중(평가)":
            xi = t.exit_idx - offset
            sells_x.append(xi)
            y_ref = float(view["Close"].iloc[xi]) if chart_style == "line" else float(view["High"].iloc[xi]) * 1.022
            sells_y.append(y_ref)
            sells_txt.append(f"매도 {fmt_price(t.exit_price, tk)} ({t.ret * 100:+.1f}%, {t.reason})")

    if buys_x:
        fig.add_trace(
            go.Scatter(
                x=buys_x, y=buys_y, mode="markers", name="매수",
                marker=dict(symbol="triangle-up", size=12, color="#00c853", line=dict(width=1.2, color="white")),
                text=buys_txt, hovertemplate="%{text}<extra></extra>",
            ),
            row=1, col=1,
        )
    if sells_x:
        fig.add_trace(
            go.Scatter(
                x=sells_x, y=sells_y, mode="markers", name="매도",
                marker=dict(symbol="triangle-down", size=12, color="#191f28", line=dict(width=1.2, color="white")),
                text=sells_txt, hovertemplate="%{text}<extra></extra>",
            ),
            row=1, col=1,
        )

    # 거래량 (은은하고 깔끔하게)
    vcols = np.where(view["Close"] >= view["Open"], "rgba(240,68,82,0.38)", "rgba(49,130,246,0.38)")
    fig.add_trace(
        go.Bar(x=x, y=view["Volume"], marker_color=vcols, name="거래량", showlegend=False,
               hovertemplate="거래량: %{y:,.0f}<extra></extra>"),
        row=2, col=1,
    )

    # 날짜 호버 표시용
    fig.add_trace(
        go.Scatter(
            x=x, y=view["Close"], mode="lines", line=dict(width=0), showlegend=False,
            text=labels, hovertemplate="📅 %{text}<extra></extra>",
        ),
        row=1, col=1,
    )

    # Y축 범위 자동 여백 (라인 차트가 0부터 눌리지 않도록!)
    y_min = float(view["Low"].min())
    y_max = float(view["High"].max())
    if plan_overlay:
        y_min = min(y_min, plan_overlay["stop_price"])
        y_max = max(y_max, plan_overlay["target_price"])
    pad = (y_max - y_min) * 0.10 or y_max * 0.05

    k = min(6, n)
    tickvals = np.linspace(0, n - 1, k).astype(int) if n > 1 else [0]
    fixed = not allow_zoom
    fig.update_xaxes(
        tickvals=tickvals, ticktext=[labels[i] for i in tickvals],
        showgrid=False, fixedrange=fixed, tickfont=dict(size=11, color="#8b95a1"),
    )
    fig.update_yaxes(
        side="right", range=[y_min - pad, y_max + pad], fixedrange=fixed,
        gridcolor="rgba(0,0,0,0.05)", tickfont=dict(size=11, color="#6b7684"), row=1, col=1,
    )
    fig.update_yaxes(side="right", showticklabels=False, showgrid=False, fixedrange=fixed, row=2, col=1)
    fig.update_layout(
        height=440,
        plot_bgcolor="white",
        paper_bgcolor="white",
        dragmode="pan" if allow_zoom else False,
        xaxis_rangeslider_visible=False,
        hovermode="x unified",
        hoverlabel=dict(bgcolor="rgba(255,255,255,0.96)", bordercolor="#e5e8eb", font=dict(size=12, color="#191f28")),
        margin=dict(l=6, r=6, t=24, b=8),
        legend=dict(orientation="h", y=1.08, x=0, font_size=11),
        bargap=0.2,
    )
    return fig


# ============================ 상태 초기화 ============================
QUICK_OPTS = ["직접 입력"] + [f"🇰🇷 {k}" for k in KR_STOCKS] + [f"🇺🇸 {k}" for k in US_STOCKS]
NAME_TO_OPT = {k: f"🇰🇷 {k}" for k in KR_STOCKS} | {k: f"🇺🇸 {k}" for k in US_STOCKS}

if "page" not in st.session_state:
    st.session_state["page"] = "⭐ 오늘의 매수 추천"
if "pick" not in st.session_state:
    st.session_state["pick"] = "🇰🇷 삼성전자"
if "custom_query" not in st.session_state:
    st.session_state["custom_query"] = "005930"
if "scan_scope" not in st.session_state:
    st.session_state["scan_scope"] = "전체"
if "extra_txt" not in st.session_state:
    st.session_state["extra_txt"] = ""


def jump_to_stock(name: str, ticker: str):
    if name in NAME_TO_OPT:
        st.session_state["pick"] = NAME_TO_OPT[name]
    else:
        st.session_state["pick"] = "직접 입력"
        st.session_state["custom_query"] = ticker
    st.session_state["page"] = "🔍 개별 종목 분석"


def jump_to_macro():
    st.session_state["page"] = "🌐 시장 상황 · 거시 전망"


def set_page(target: str):
    st.session_state["page"] = target


PAGES = ["⭐ 오늘의 매수 추천", "🌐 시장 상황 · 거시 전망", "🔥 유망 테마 · 사이클", "🔍 개별 종목 분석"]
PAGE_SHORT = {
    "⭐ 오늘의 매수 추천": "⭐ 매수 추천",
    "🌐 시장 상황 · 거시 전망": "🌐 시장 전망",
    "🔥 유망 테마 · 사이클": "🔥 유망 테마",
    "🔍 개별 종목 분석": "🔍 종목 분석",
}

# ============================ 사이드바 ============================
with st.sidebar:
    st.title("📈 주식 타이밍 분석기")
    page = st.radio("메뉴", PAGES, key="page")
    st.divider()

    if page == "🔍 개별 종목 분석":
        pick = st.selectbox("종목 선택", QUICK_OPTS, key="pick")
        if pick == "직접 입력":
            query = st.text_input("종목명 / 코드 / 티커", key="custom_query", help="예: 삼성전자, 005930, AAPL, NVDA")
        else:
            query = pick.split(" ", 1)[1]
        period_label = st.radio("차트 기간", list(PERIOD_OPTIONS.keys()), index=1, horizontal=True)
        period = PERIOD_OPTIONS[period_label]
        show_bg = st.toggle("차트에 사이클 배경 표시", value=True)
    elif page == "🌐 시장 상황 · 거시 전망":
        st.caption("국내·미국 주요 지수(코스피·코스닥 네이버 실시간), VIX, 금리, 환율, 원자재와 주요 경제 지표 일정을 종합해 시장 전반의 흐름을 짧고 쉽게 정리합니다.")
    else:
        scope = st.radio("분석 시장", ["전체", "국내", "해외"], horizontal=True, key="scan_scope")
        if page == "⭐ 오늘의 매수 추천":
            strict_stage2 = st.toggle(
                "상승 추세(2단계) 종목만 추천",
                value=False,
                help="켜면 1단계(바닥)·3단계(천장)를 제외하고 확실한 2단계 상승 종목만 추천합니다.",
            )
            min_signals = st.slider("최소 매수 신호 트레이더 수", 1, 5, 1, help="2 이상으로 올리면 여러 트레이더가 동시에 동의한 강한 종목만 보여줍니다.")
            horizon_filter = st.radio("매수 관점 필터", ["전체", "중장기", "스윙", "단기"], horizontal=True)
        extra_txt = st.text_input(
            "내 관심 종목 추가 (선택)",
            key="extra_txt",
            placeholder="예: SOXL, 005380, TQQQ",
            help="쉼표로 구분하면 자동 스캔 대상에 함께 포함됩니다.",
        )

    st.divider()
    st.caption(
        f"• 스캔 풀: 국내 {len(KR_STOCKS)}개({len(KR_THEMES)}테마) + 해외 {len(US_STOCKS)}개({len(US_THEMES)}테마)\n"
        "• 국내 시세: 네이버 금융 실시간\n"
        "• 미국 시세: 1분봉 실시간 (프리·정규·애프터 포함)\n\n"
        "⚠️ 본 도구는 참고용이며 투자 판단과 책임은 본인에게 있습니다."
    )

# 모바일에서도 사이드바 열지 않고 바로 이동할 수 있는 상단 네비게이션
nav_cols = st.columns(4)
for col, p in zip(nav_cols, PAGES):
    col.button(
        PAGE_SHORT[p],
        key=f"nav_{p}",
        type="primary" if page == p else "secondary",
        on_click=set_page,
        args=(p,),
        width="stretch",
    )

# 실시간 시황 상태 바 + 30초 자동 갱신 토글 (모든 페이지 공통)
bar_l, bar_m, bar_r = st.columns([2.6, 1.4, 1.0])
bar_l.caption(f"{market_session_status()} · 기준시각 {now_kst_str()} KST")
live_auto = bar_m.toggle("⚡ 실시간 자동 갱신 (30초)", value=False, key="live_auto")
if bar_r.button("🔄 즉시 갱신", key="global_refresh", width="stretch"):
    c_macro.clear()
    c_scan.clear()
    c_load.clear()
    st.rerun()


def _run_cached_scan(macro: dict):
    extra_list = tuple(x.strip() for x in st.session_state.get("extra_txt", "").split(",") if x.strip())
    sc = st.session_state.get("scan_scope", "전체")
    with st.spinner("실시간 시세 반영 중... (약 2~3초)"):
        return c_scan(sc, extra_list, int(macro["score"]))


def _render_stock_cards(items: list[dict], prefix: str):
    for i in range(0, len(items), 3):
        cols = st.columns(3)
        for col, r in zip(cols, items[i: i + 3]):
            with col.container(border=True):
                top_l, top_r = st.columns([2, 1.3])
                sess_badge = f" · `{r['session_tag']}`" if r.get("session_tag") else ""
                top_l.markdown(f"**{r['market']} {r['name']}**  \n`{r['ticker']}` · {r['theme']}{sess_badge}")
                top_r.metric("현재가", fmt_price(r["price"], r["ticker"]), f"{r['chg']:+.1f}%", label_visibility="collapsed")

                stg_icon = "🟩" if r["stage"] == 2 else ("⬜" if r["stage"] == 1 else "🟧")
                if r["tier"] == "BUY":
                    st.markdown(f"{stg_icon} **{r['stage_label']}**  |  매수 신호 **{r['n_buy']}명**")
                    st.markdown(f"⏱ **{r['horizon_tag']}**")
                    st.caption(f"🎯 {r['reason']}")
                else:
                    st.markdown(f"{stg_icon} **{r['stage_label']}**  |  20일 **{r['ret20']:+.1f}%**")
                    st.markdown(f"⏱ **{r['horizon_tag']}**")
                    st.caption(f"👀 {r['reason']}")
                rp = r.get("rec_plan")
                if rp:
                    st.markdown(
                        f"🟢 매수 **{fmt_price(rp['buy_price'], r['ticker'])}** · "
                        f"💰 목표 **{fmt_price(rp['target_price'], r['ticker'])}** ({rp['target_pct']:+.1f}%) · "
                        f"🛡️ 손절 **{fmt_price(rp['stop_price'], r['ticker'])}** ({rp['stop_pct']:.1f}%)"
                    )
                else:
                    st.caption(f"🧭 {r['outlook']}")
                st.button(
                    f"📊 {r['name']} 상세 차트 보기",
                    key=f"{prefix}_{r['ticker']}",
                    on_click=jump_to_stock,
                    args=(r["name"], r["ticker"]),
                    width="stretch",
                )


# ============================ 화면 1: 오늘의 매수 추천 ============================
def render_recommender():
    h1, h2 = st.columns([3.5, 1])
    h1.subheader("⭐ 국내 · 해외 자동 매수 종목 추천 (10대 트레이더 기준)")
    h1.caption("우량주부터 중소형 테마주까지 114개 종목을 자동 분석해, 10대 트레이더 매수 기준에 맞는 종목을 추천합니다.")
    if h2.button("🔄 지금 다시 스캔", type="primary", width="stretch"):
        c_macro.clear()
        c_scan.clear()

    # 상단 한 줄 시장 날씨 요약 바 (모바일에서도 바로 확인)
    macro = c_macro()
    mw_title, mw_lvl, mw_outlook, mw_cash = macro["weather"]
    mc_l, mc_r = st.columns([4.2, 1])
    w_fn = {"success": mc_l.success, "warning": mc_l.warning, "error": mc_l.error, "info": mc_l.info}[mw_lvl]
    w_fn(f"**🌐 거시 경제 반영 중 · {mw_title} ({macro['score']:+d}점)** · 권장 비중: {mw_cash}  \n{mw_outlook}")
    mc_r.button("🌐 시장 전망 보기", on_click=jump_to_macro, width="stretch")

    results, themes, scanned_at = _run_cached_scan(macro)
    if not results:
        st.error("종목 데이터를 불러오지 못했습니다. 잠시 후 다시 시도해 주세요.")
        return

    def _match_horizon(r: dict) -> bool:
        if horizon_filter == "전체":
            return True
        if horizon_filter == "단기":
            return "단기" in r["horizon_short"]
        if horizon_filter == "스윙":
            return "스윙" in r["horizon_short"]
        return r["horizon_short"] == horizon_filter

    buys = [
        r for r in results
        if r["tier"] == "BUY"
        and r["n_buy"] >= min_signals
        and (not strict_stage2 or r["stage"] == 2)
        and _match_horizon(r)
    ]
    watches = [r for r in results if r["tier"] == "WATCH" and _match_horizon(r)]
    hot_themes = [t for t in themes if t["cycle_tier"] in ("LEADING", "TURNING")]

    s1, s2, s3, s4 = st.columns(4)
    s1.metric("분석 완료 종목", f"{len(results)}개", f"갱신 {scanned_at}", delta_color="off")
    s2.metric("🔥 오늘 매수 추천", f"{len(buys)}개", f"국내 {sum(r['is_kr'] for r in buys)} · 해외 {sum(not r['is_kr'] for r in buys)}", delta_color="off")
    s3.metric("👀 매수 임박 종목", f"{len(watches)}개")
    s4.metric("🔥 유망 · 반등 테마", f"{len(hot_themes)}개", f"전체 {len(themes)}개 중", delta_color="off")

    # 유망 테마 한 줄 미리보기
    if hot_themes:
        preview = "  ·  ".join(f"**{t['market']} {t['theme']}** ({t['avg_r20']:+.1f}%)" for t in hot_themes[:4])
        st.info(f"🔥 **지금 힘 좋은 테마**: {preview}  *(왼쪽 '🔥 유망 테마 · 사이클' 메뉴에서 자세히 보기)*")

    st.markdown("### 🔥 오늘 매수 신호 종목")
    if not buys:
        st.info(
            "현재 필터 조건에 맞는 매수 추천 종목이 없습니다. "
            "왼쪽 필터를 완화하거나 아래 '매수 임박' 종목을 지켜보며 현금을 보유하는 것이 안전합니다."
        )
    else:
        _render_stock_cards(buys, "go_buy")

    st.markdown("### 👀 매수 임박 · 상승 추세 / 바닥 탈출 종목")
    st.caption("2단계 상승 추세에서 신고가 돌파가 4% 이내로 가깝거나, 바닥(1단계)에서 150일선 돌파를 앞둔 종목입니다.")
    if not watches:
        st.caption("현재 해당하는 매수 임박 종목이 없습니다.")
    else:
        _render_stock_cards(watches, "go_watch")

    col_x, col_y = st.columns(2)
    with col_x:
        with st.expander(f"📋 전체 분석 결과 보기 ({len(results)}종목)"):
            tbl = pd.DataFrame(
                [
                    {
                        "시장": r["market"],
                        "테마": r["theme"],
                        "종목": r["name"],
                        "현재가": fmt_price(r["price"], r["ticker"]),
                        "등락률": f"{r['chg']:+.1f}%",
                        "20일 수익": f"{r['ret20']:+.1f}%",
                        "일봉 사이클": r["stage_label"],
                        "추천 구분": {"BUY": f"🔥 매수({r['n_buy']}명)", "WATCH": "👀 임박", "NONE": "⏸ 관망"}[r["tier"]],
                        "매수 관점": r["horizon_short"],
                        "매수 신호 트레이더": r["buy_strats"],
                    }
                    for r in results
                ]
            )
            st.dataframe(tbl, hide_index=True, width="stretch")

    with col_y:
        with st.expander("📖 10대 트레이더 + 거시 경제 자동 추천 판단 기준"):
            st.markdown(
                """
- **🌐 거시 경제 자동 반영**
  - 미 10년물 국채금리, VIX 공포지수, 코스피·코스닥·나스닥·S&P500 추세, 원/달러, 금·유가를 점수화해 매수 기준과 보유 관점에 자동 반영합니다.
  - **거시 약세(-35점 미만)** 시: 3단계(천장권) 단독 신호는 추천에서 자동 제외하고, 중장기 풀매수 대신 **소액 분할·짧은 대응**과 **타이트한 손절(1.5ATR)** 로 기준을 보수화합니다.
- **🔥 오늘 매수 추천**
  1. 일봉이 **4단계(하락 추세)가 아닐 것** (하락장 역추세 진입 방지)
  2. **10대 유명 트레이더 일봉 전략** 중 최소 1명 이상 오늘 매수 신호 발생
  3. 당일 급락(-3.5% 이하)으로 무너진 종목 제외
  4. **2단계(상승 추세)** & **여러 트레이더가 동시에 매수 신호를 보낸 종목**을 최상단에 배치
- **👀 매수 임박**
  - 2단계 상승 추세 + 매도 신호 없음 + (20일 고점 돌파 4% 이내 / 정배열 7/7 / 2명 이상 보유 중 / 20일 +5% 이상 강세)
  - 또는 1단계 바닥에서 150일선 돌파 4% 이내 + 최근 20일 +3% 이상 반등
"""
            )


# ============================ 화면 2: 시장 상황 · 거시 전망 ============================
def render_macro():
    h1, h2 = st.columns([3.5, 1])
    h1.subheader("🌐 전체 시장 상황 & 거시 · 경제 지표 전망")
    h1.caption("주요 증시 지수, 금리, VIX 공포지수, 환율, 원자재와 주요 경제 지표 발표 일정을 한눈에 보고 시장 전체의 방향을 점검합니다.")
    if h2.button("🔄 시장 지표 새로고침", type="primary", width="stretch"):
        c_macro.clear()

    with st.spinner("글로벌 시장·거시 지표를 분석하는 중..."):
        m = c_macro()

    w_title, w_level, w_outlook, w_cash = m["weather"]
    banner_fn = {"success": st.success, "warning": st.warning, "error": st.error, "info": st.info}[w_level]
    banner_fn(
        f"### {w_title}  (거시 점수: {m['score']:+d}점)\n"
        f"{w_outlook}\n\n"
        f"**💼 권장 포지션 가이드**: {w_cash}"
    )

    # 1. 한동안 시장 전반 전망 (짧고 쉬운 핵심 요약)
    st.markdown("### 🧭 한동안 시장 전반 전망 요약")
    with st.container(border=True):
        for b in m["bullets"]:
            st.markdown(f"- {b}")
        for cp in m["checkpoints"]:
            st.markdown(f"- {cp}")
        st.caption(f"기준 시각: {m['updated_at']} · 지수/금리/환율/원자재의 20·60일 추세와 변동성 기준 자동 분석")

    # 2. 핵심 거시 지표 현황판
    st.markdown("### 📊 핵심 시장 · 거시 지표")
    items = m["items"]
    for i in range(0, len(items), 5):
        cols = st.columns(5)
        for col, it in zip(cols, items[i: i + 5]):
            val = f"{it['last']:,.2f}{it['unit']}" if it["unit"] != "$" else f"${it['last']:,.2f}"
            inv = it["name"].startswith(("VIX", "미 10년물", "원/달러", "WTI"))
            col.metric(
                it["name"],
                val,
                f"1일 {it['r1']:+.1f}% (20일 {it['r20']:+.1f}%)",
                delta_color="inverse" if inv else "normal",
                help="20일선 위" if it["above_ma20"] else "20일선 아래",
            )

    # 3. 주요 경제 지표 발표 & 시장 영향 가이드 + 최신 뉴스
    col_l, col_r = st.columns([1.3, 1])
    with col_l:
        st.markdown("### 📅 주요 경제 지표 발표 시 시장 반응 가이드")
        st.caption("중요 경제 지표 발표 전후(특히 미국 밤 9:30~10:30, 새벽 3~4시)에는 시장 전체가 크게 출렁이므로 신규 매수를 보수적으로 접근하세요.")
        st.dataframe(pd.DataFrame(m["events"]), hide_index=True, width="stretch")

    with col_r:
        st.markdown("### 📰 실시간 글로벌 시장 · 거시 헤드라인")
        news_items = c_macro_news()
        if news_items:
            for n in news_items:
                with st.container(border=True):
                    if n["url"]:
                        st.markdown(f"**{n['tag']}** · [{n['title']}]({n['url']})")
                    else:
                        st.markdown(f"**{n['tag']}** · {n['title']}")
                    if n["date"]:
                        st.caption(f"발행일: {n['date']}")
        else:
            st.caption("최신 시장 뉴스를 불러오지 못했습니다.")


# ============================ 화면 3: 유망 테마 · 사이클 ============================
def render_themes():
    h1, h2 = st.columns([3.5, 1])
    h1.subheader("🔥 국내 · 해외 테마별 사이클 & 유망 테마 분석")
    h1.caption("각 테마 소속 종목들의 일봉 사이클(1~4단계)과 20일·60일 수익률을 집계해, 지금 자금이 몰리는 유망 테마와 대장주를 찾습니다.")
    if h2.button("🔄 테마 다시 스캔", type="primary", width="stretch"):
        c_macro.clear()
        c_scan.clear()

    macro = c_macro()
    results, themes, scanned_at = _run_cached_scan(macro)
    if not themes:
        st.error("테마 데이터를 불러오지 못했습니다.")
        return

    # 1. 유망 테마 TOP 6 카드
    st.markdown("### 🏆 지금 주목할 유망 테마 TOP 6")
    top_themes = themes[:6]
    for i in range(0, len(top_themes), 3):
        cols = st.columns(3)
        for col, th in zip(cols, top_themes[i: i + 3]):
            with col.container(border=True):
                st.markdown(f"#### {th['market']} {th['theme']}")
                st.markdown(f"**{th['cycle_label']}**")
                m1, m2, m3 = st.columns(3)
                m1.metric("20일 평균", f"{th['avg_r20']:+.1f}%")
                m2.metric("상승(2단계)", f"{th['s2']}/{th['count']}종목")
                m3.metric("매수 신호", f"{th['n_buy']}종목")
                st.caption(th["cycle_guide"])
                st.markdown("**📌 테마 추천 · 대장 종목**")
                for st_item in th["leaders"]:
                    badge = "🔥" if st_item["tier"] == "BUY" else ("👀" if st_item["tier"] == "WATCH" else "•")
                    st.button(
                        f"{badge} {st_item['name']} ({st_item['ret20']:+.1f}% · {st_item['stage_label'].split(':')[0]})",
                        key=f"th_{th['market']}_{th['theme']}_{st_item['ticker']}",
                        on_click=jump_to_stock,
                        args=(st_item["name"], st_item["ticker"]),
                        width="stretch",
                    )

    # 2. 전체 테마 20일 수익률 비교 차트 + 요약표
    st.markdown("### 📊 전체 테마 사이클 한눈에 비교")
    chart_df = pd.DataFrame(themes).sort_values("avg_r20", ascending=True)
    bar_colors = [UP if v >= 0 else DOWN for v in chart_df["avg_r20"]]
    fig = go.Figure(
        go.Bar(
            x=chart_df["avg_r20"],
            y=[f"{r['market']} {r['theme']}" for _, r in chart_df.iterrows()],
            orientation="h",
            marker_color=bar_colors,
            text=[f"{v:+.1f}%" for v in chart_df["avg_r20"]],
            textposition="outside",
        )
    )
    fig.update_xaxes(fixedrange=True)
    fig.update_yaxes(fixedrange=True)
    fig.update_layout(
        height=max(360, len(themes) * 28),
        title="테마별 최근 20일 평균 수익률 (%)",
        xaxis_title="20일 평균 수익률 (%)",
        dragmode=False,
        margin=dict(l=10, r=40, t=40, b=10),
    )
    st.plotly_chart(fig, key="theme_bar", config={"displayModeBar": False, "scrollZoom": False})

    tbl = pd.DataFrame(
        [
            {
                "시장": t["market"],
                "테마": t["theme"],
                "테마 사이클": t["cycle_label"],
                "20일 평균": f"{t['avg_r20']:+.1f}%",
                "60일 평균": f"{t['avg_r60']:+.1f}%",
                "사이클 분포(1/2/3/4단계)": f"{t['s1']} / {t['s2']} / {t['s3']} / {t['s4']}",
                "매수 추천": f"{t['n_buy']}종목",
                "추천 · 대장 종목": ", ".join(x["name"] for x in t["leaders"]),
            }
            for t in themes
        ]
    )
    st.dataframe(tbl, hide_index=True, width="stretch")

    # 3. 선택한 테마 소속 종목 전체 보기
    st.markdown("### 🔎 테마별 소속 종목 자세히 보기")
    th_labels = [f"{t['market']} {t['theme']} — {t['cycle_label']}" for t in themes]
    sel_i = st.selectbox("테마 선택", range(len(themes)), format_func=lambda idx: th_labels[idx])
    sel_th = themes[sel_i]
    st.caption(f"💡 {sel_th['cycle_guide']}  (갱신: {scanned_at})")

    st_rows = [
        {
            "종목": x["name"],
            "티커": x["ticker"],
            "현재가": fmt_price(x["price"], x["ticker"]),
            "등락률": f"{x['chg']:+.1f}%",
            "20일 수익": f"{x['ret20']:+.1f}%",
            "일봉 사이클": x["stage_label"],
            "추천 상태": {"BUY": f"🔥 매수({x['n_buy']}명)", "WATCH": "👀 임박", "NONE": "⏸ 관망"}[x["tier"]],
            "매수 신호 트레이더": x["buy_strats"],
            "참고 손절가": fmt_price(x["stop_ref"], x["ticker"]),
        }
        for x in sel_th["stocks"]
    ]
    st.dataframe(pd.DataFrame(st_rows), hide_index=True, width="stretch")

    # 해당 테마 소속 종목 빠른 이동 버튼
    btn_cols = st.columns(min(len(sel_th["stocks"]), 4))
    for idx, x in enumerate(sel_th["stocks"]):
        btn_cols[idx % len(btn_cols)].button(
            f"📊 {x['name']}",
            key=f"th_detail_{sel_th['theme']}_{x['ticker']}",
            on_click=jump_to_stock,
            args=(x["name"], x["ticker"]),
            width="stretch",
        )


# ============================ 화면 3: 개별 종목 분석 ============================
def render_stock_detail():
    ticker = c_resolve(query)
    if not ticker:
        st.info("왼쪽에서 종목을 선택하거나 입력해 주세요.")
        return

    with st.spinner("일봉 데이터를 불러오는 중..."):
        raw = c_load(ticker, period)
    if raw.empty or len(raw) < 60:
        st.error(f"'{query}' ({ticker}) 데이터를 불러오지 못했습니다. 종목명이나 코드를 확인해 주세요.")
        return

    kr = is_korean(ticker)
    d = add_indicators(raw, intraday=False)
    name = c_name(ticker)
    th_name = theme_of(ticker)
    fee = 0.0025 if kr else 0.0010
    macro = c_macro()

    sig = evaluate_daily_signals(d, kr=kr, fee=fee, macro=macro, theme=th_name)
    last, prev = d.iloc[-1], d.iloc[-2]
    chg = (last["Close"] / prev["Close"] - 1) * 100

    # 모바일에서도 사이드바 열지 않고 바로 종목 변경 가능
    def _sync_mobile_pick():
        st.session_state["pick"] = st.session_state["mobile_pick"]

    def _sync_mobile_q():
        val = st.session_state.get("mobile_q", "").strip()
        if val:
            st.session_state["custom_query"] = val

    with st.expander("🔎 다른 종목 빠르게 검색 · 변경"):
        q_c1, q_c2 = st.columns([2, 1])
        q_c1.selectbox(
            "종목 목록에서 고르기",
            QUICK_OPTS,
            index=QUICK_OPTS.index(st.session_state["pick"]),
            key="mobile_pick",
            on_change=_sync_mobile_pick,
        )
        if st.session_state["pick"] == "직접 입력":
            q_c2.text_input(
                "코드/티커 입력",
                value=st.session_state["custom_query"],
                key="mobile_q",
                on_change=_sync_mobile_q,
            )

    h1, h2 = st.columns([3, 1.2])
    h1.subheader(f"{name}  ({ticker})  ·  🏷️ {th_name}")
    src_lbl = "네이버 실시간 반영" if kr else "미국 1분봉 실시간(프리·정규·애프터)"
    h1.caption(f"일봉 기준 ({src_lbl}) · 마지막 봉: {d.index[-1].strftime('%Y-%m-%d')} · 갱신: {now_kst_str()} KST")
    h2.metric("현재가", fmt_price(last["Close"], ticker), f"{chg:+.2f}%")

    v_title, v_level, v_desc = sig["verdict"]
    banner_fn = {"success": st.success, "warning": st.warning, "error": st.error, "info": st.info}[v_level]
    banner_fn(f"### {v_title}\n{v_desc}")

    # 매수 관점 (단기 vs 스윙 vs 중장기) & 거시 반영 전망 박스
    hz = sig["horizon"]
    with st.container(border=True):
        st.markdown(f"#### ⏱ 추천 매수 · 보유 관점: {hz['tag']}")
        st.markdown(hz["reason"])
        st.caption(f"🌐 **거시 경제 반영**: {sig['macro_summary']}")

    # 각 매수 관점별 매수 · 매도 타점 3카드 (단기 / 스윙 / 중장기)
    st.markdown("### 🎯 매수 관점별 매수 · 매도 타점 가이드")
    p_cols = st.columns(3)
    for col, pl in zip(p_cols, sig["plans"]):
        with col.container(border=True):
            st.markdown(f"#### {pl['title']}  `{pl['period']}`")
            st.markdown(f"**{pl['fit']}**")
            st.markdown(
                f"- 🟢 **매수 타점**: **{fmt_price(pl['buy_price'], ticker)}** ({pl['buy_dist_pct']:+.1f}%)  \n"
                f"  *{pl['buy_note']}*\n"
                f"- 💰 **목표 매도가**: **{fmt_price(pl['target_price'], ticker)}** (**{pl['target_pct']:+.1f}%**)  \n"
                f"  *{pl['target_note']}*\n"
                f"- 🛡️ **손절가**: **{fmt_price(pl['stop_price'], ticker)}** (**{pl['stop_pct']:.1f}%**)  \n"
                f"  *{pl['stop_note']}*"
            )
            st.caption(f"⚖️ 예상 손익비: **{pl['rr']:.1f} : 1**")

    c1, c2, c3, c4 = st.columns(4)
    stg = sig["stage"]
    stg_title, stg_guide, _ = STAGE_INFO[stg]
    c1.metric("일봉 추세 사이클", stg_title.split(" (")[0])
    c1.caption(stg_guide)

    sup, res = sig["nearest_sup"], sig["nearest_res"]
    if sup:
        c2.metric("가까운 지지선 (받쳐줄 자리)", fmt_price(sup["price"], ticker), f"{sup['dist_pct']:+.1f}%", delta_color="off")
    else:
        c2.metric("가까운 지지선", "-")
    if res:
        c3.metric("가까운 저항선 (막힐 자리)", fmt_price(res["price"], ticker), f"{res['dist_pct']:+.1f}%", delta_color="off")
    else:
        c3.metric("가까운 저항선", "-")

    stop_pct = (sig["stop_ref"] / last["Close"] - 1) * 100
    c4.metric(f"참고 손절가 ({sig['stop_label']})", fmt_price(sig["stop_ref"], ticker), f"{stop_pct:.1f}%", delta_color="off")
    c4.caption("매수 시 손실을 제한하는 참고 가격")

    # 10대 트레이더 신호판
    n_buy = sum(1 for c in sig["cards"] if c["status"] == "BUY_NOW")
    n_hold = sum(1 for c in sig["cards"] if c["status"] == "HOLD")
    n_sell = sum(1 for c in sig["cards"] if c["status"] == "SELL_NOW")
    st.markdown(f"### 🎯 10대 유명 트레이더 매수 · 매도 타이밍  *(매수 {n_buy} · 보유 {n_hold} · 매도 {n_sell})*")
    rows = []
    for card in sig["cards"]:
        m = card["metrics"]
        rows.append(
            {
                "트레이더 / 전략": f"{card['trader']} · {card['title']}",
                "유형": card["style"],
                "현재 신호": STATUS_BADGE[card["status"]],
                "🟢 매수 타점": card["buy_target"],
                "🔴 매도·손절 타점": card["sell_target"],
                "언제 사고 팔까? (기준 가격)": card["action_guide"],
                "과거 승률": f"{m['승률(%)']:.0f}% ({m['거래수']}회)" if m["거래수"] else "-",
                "평균 수익/회": f"{m['기대값(%)']:+.2f}%" if m["거래수"] else "-",
                "기간 수익률": f"{m['총수익률(%)']:+.1f}%" if m["거래수"] else "-",
            }
        )
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")

    # ---------------- 토스 스타일 모바일 친화 차트 ----------------
    st.markdown("### 📊 차트 & 매매 타점 (토스 스타일)")

    def _default_idx():
        for i, c in enumerate(sig["cards"]):
            if c["status"] == "BUY_NOW":
                return i
        return max(range(len(sig["cards"])), key=lambda i: sig["cards"][i]["metrics"]["총수익률(%)"])

    # 1줄: 토스 스타일 기간 선택 + 차트 스타일(라인/캔들) + 줌 잠금 해제
    r_c1, r_c2, r_c3 = st.columns([2.2, 1.3, 1.0])
    range_lbl = r_c1.radio("차트 기간", list(CHART_RANGES.keys()), index=2, horizontal=True, label_visibility="collapsed", key="toss_range")
    style_lbl = r_c2.radio("차트 스타일", ["📈 라인 (토스)", "🕯️ 캔들"], index=0, horizontal=True, label_visibility="collapsed", key="toss_style")
    allow_zoom = r_c3.toggle("🔍 확대/이동", value=False, key="toss_zoom", help="모바일 스크롤 중 실수 줌을 막기 위해 기본 잠금 상태입니다.")

    keys = [c["key"] for c in sig["cards"]]
    label_map = {c["key"]: f"{c['trader']} — {c['title']} ({STATUS_BADGE[c['status']]})" for c in sig["cards"]}
    ch_l, ch_r = st.columns([1.4, 1.4])
    sel_key = ch_l.selectbox(
        "차트에 매수(▲)·매도(▼) 화살표 표시할 트레이더",
        keys,
        index=_default_idx(),
        format_func=lambda k: label_map[k],
    )
    plan_opts = ["지지/저항선만", "⚡ 단기 타점선", "🌊 스윙 타점선", "🌳 중장기 타점선"]
    rec_key_idx = {"short": 1, "swing": 2, "long": 3}.get(sig["rec_plan"]["key"], 2)
    plan_pick = ch_r.radio("차트 타점선 표시", plan_opts, index=rec_key_idx, horizontal=True)
    plan_overlay = None if plan_pick == "지지/저항선만" else sig["plans"][plan_opts.index(plan_pick) - 1]

    sel_card = next(c for c in sig["cards"] if c["key"] == sel_key)

    want_bars = CHART_RANGES[range_lbl]
    max_bars = min(want_bars, len(d))
    view = d.tail(max_bars)
    offset = len(d) - len(view)
    stage_slice = sig["stage_df"]["stage"].iloc[offset:]

    # 토스 스타일 기간 등락 한 줄 요약
    p_start = float(view["Close"].iloc[0])
    p_end = float(view["Close"].iloc[-1])
    p_diff = p_end - p_start
    p_ret = (p_end / p_start - 1) * 100
    diff_str = f"{p_diff:+,.0f}원" if kr else f"{p_diff:+,.2f}$"
    ret_color = UP if p_ret >= 0 else DOWN
    st.markdown(
        f"<div style='font-size:0.95rem; margin-bottom:0.2rem;'>"
        f"<b>{range_lbl} 수익률</b> "
        f"<span style='color:{ret_color}; font-weight:700;'>{p_ret:+.1f}% ({diff_str})</span>"
        f" · <span style='color:#6b7684; font-size:0.85rem;'>손가락으로 눌러 날짜별 가격 확인 (실수 줌 방지 잠금 {'해제' if allow_zoom else '적용 중'})</span>"
        f"</div>",
        unsafe_allow_html=True,
    )

    fig = build_simple_chart(
        view=view,
        stage_slice=stage_slice,
        trades=sel_card["trades"],
        offset=offset,
        tk=ticker,
        sup=sup,
        res=res,
        show_bg=show_bg,
        plan_overlay=plan_overlay,
        chart_style="line" if "라인" in style_lbl else "candle",
        allow_zoom=allow_zoom,
    )
    chart_cfg = (
        {"displayModeBar": True, "scrollZoom": True, "responsive": True}
        if allow_zoom
        else {"displayModeBar": False, "scrollZoom": False, "doubleClick": False, "responsive": True}
    )
    st.plotly_chart(fig, key="simple_chart", config=chart_cfg)
    st.caption(f"💡 **{sel_card['summary']}**  |  배경색: ⬜ 1단계 바닥 · 🟩 2단계 상승 · 🟧 3단계 천장 · 🟥 4단계 하락")

    col_a, col_b = st.columns(2)
    with col_a:
        with st.expander(f"📄 '{sel_card['trader']}' 최근 매매 기록 ({len(sel_card['trades'])}건)"):
            if sel_card["trades"]:
                rec = [
                    {
                        "매수일": d.index[t.entry_idx].strftime("%Y-%m-%d"),
                        "매수가": fmt_price(t.entry_price, ticker),
                        "매도일": "-" if t.reason == "보유중(평가)" else d.index[t.exit_idx].strftime("%Y-%m-%d"),
                        "매도가": fmt_price(t.exit_price, ticker),
                        "수익률": f"{t.ret * 100:+.1f}%",
                        "상태": t.reason,
                    }
                    for t in reversed(sel_card["trades"][-20:])
                ]
                st.dataframe(pd.DataFrame(rec), hide_index=True, width="stretch")
            else:
                st.caption("선택한 기간에 발생한 매매가 없습니다.")

    with col_b:
        with st.expander("🌐 전체 시장 분위기 (코스피 · 코스닥 · 나스닥 · VIX)"):
            mk = c_market()
            if mk:
                mcols = st.columns(3)
                for idx, m in enumerate(mk):
                    trend_txt = "20일선 위(양호)" if m["above_ma20"] else "20일선 아래(약세)"
                    mcols[idx % 3].metric(
                        m["name"],
                        f"{m['last']:,.1f}",
                        f"{m['chg']:+.2f}%",
                        delta_color="inverse" if m["name"].startswith("VIX") else "normal",
                        help=trend_txt,
                    )

    with st.expander("📖 일봉 4단계 사이클 & 10대 트레이더 전략 쉽게 이해하기"):
        st.markdown(
            """
**1. 일봉 4단계 사이클 (스탠 와인스타인)**
- ⬜ **1단계 (바닥 다지기)**: 하락을 멈추고 옆으로 기는 구간 → 아직 성급히 사지 않고 기다립니다.
- 🟩 **2단계 (상승 추세)**: 150일선 위로 올라타며 우상향하는 구간 → **매수와 보유에 가장 유리합니다.**
- 🟧 **3단계 (천장권)**: 상승 탄력이 떨어지고 흔들리는 구간 → 신규 매수를 줄이고 수익을 챙길 준비를 합니다.
- 🟥 **4단계 (하락 추세)**: 150일선 아래로 꺾여 내려가는 구간 → **쉬는 구간(현금 보유)** 입니다.

**2. 10대 트레이더 전략 유형**
- **추세·돌파형** (와인스타인 · 제시 리버모어 · 터틀 · 니콜라스 다바스): 저항선·신고가 돌파 시 진입, 추세가 깨지면 매도
- **강한 주도주형** (윌리엄 오닐 · 마크 미너비니 · 쿨라매기): 이미 강한 상승 추세의 주도주가 거래량과 함께 뻗어 나갈 때 진입
- **눌림목·반등형** (래리 코너스 · 존 볼린저 · 래리 윌리엄스): 단기 과매도 눌림이나 당일 변동성 돌파를 노리는 짧은 스윙
"""
        )


def _render_active_page():
    if st.session_state["page"] != page:
        st.rerun(scope="app")
    if page == "⭐ 오늘의 매수 추천":
        render_recommender()
    elif page == "🌐 시장 상황 · 거시 전망":
        render_macro()
    elif page == "🔥 유망 테마 · 사이클":
        render_themes()
    else:
        render_stock_detail()


if live_auto:
    st.fragment(_render_active_page, run_every=30)()
else:
    _render_active_page()
