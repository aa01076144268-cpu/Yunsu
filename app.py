"""SignalDesk — 글로벌 주식 퀀트 시그널 · 섹터 로테이션 · 거시 애널리틱스 (Streamlit)."""
from __future__ import annotations

import datetime as dt

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from core.cycles import STAGE_INFO
from core.data import (INVERSE_TICKERS, KR_STOCKS, KR_THEMES, US_STOCKS,
                       US_THEMES, display_name, fetch_ohlcv, is_korean,
                       market_session_status, market_snapshot, resolve_ticker,
                       theme_of)
from core.detail_analysis import analyze_wide_cycle_and_chart
from core.fundamentals import analyze_fundamentals
from core.indicators import add_indicators
from core.macro import (analyze_macro, build_post_release_brief,
                        fetch_fred_releases, fetch_market_news)
from core.mentory import (US_TOP10_TICKERS, analyze_52w_and_distribution,
                          build_mentory_watchlist)
from core.scanner import fetch_base_histories, scan_with_realtime
from core.signals import evaluate_daily_signals
from core.testa import (calc_position_size, format_testa_alert_text,
                        get_testa_session_info, scan_testa_from_histories,
                        scan_testa_kr, send_push_notification)

st.set_page_config(
    page_title="SignalDesk · 주식 추세 · 매매 타이밍 분석",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="collapsed",
)

UP, DOWN = "#f04452", "#3182f6"  # 상승 레드 / 하락 블루

STATUS_BADGE = {
    "BUY_NOW": "🟢 매수 신호",
    "HOLD": "🔵 보유 유지",
    "SELL_NOW": "🔴 매도 신호",
    "WAIT": "⚪ 관망 (대기)",
}

PERIOD_OPTIONS = {
    "1년": "1y",
    "2년": "2y",
    "5년": "5y",
}

DAILY_RANGES = {"1개월": 22, "3개월": 65, "6개월": 130, "1년": 252, "2년": 520}
WEEKLY_RANGES = {"1년": 52, "2년": 104, "5년": 260}
INTRADAY_OPTS = {
    "1분": ("1m", "5d"),
    "5분": ("5m", "1mo"),
    "15분": ("15m", "1mo"),
    "30분": ("30m", "1mo"),
    "60분": ("60m", "3mo"),
}
CHART_VIEWS = ["영역", "라인", "캔들", "바 차트", "추세 캔들(하이킨아시)"]


def now_kst_str() -> str:
    return dt.datetime.now(dt.timezone(dt.timedelta(hours=9))).strftime("%H:%M:%S")


def inject_theme_css(dark: bool):
    if dark:
        st.markdown(
            """
            <style>
            .stApp, [data-testid="stAppViewContainer"] {
                background-color: #0d1117 !important;
                color: #e6edf3 !important;
            }
            [data-testid="stHeader"] {
                background-color: rgba(13, 17, 23, 0.92) !important;
            }
            [data-testid="stSidebar"], [data-testid="stSidebarContent"] {
                background-color: #161b22 !important;
                color: #e6edf3 !important;
            }
            .stMarkdown, .stMarkdown p, .stMarkdown li, .stMarkdown h1, .stMarkdown h2, .stMarkdown h3, .stMarkdown h4,
            label, [data-testid="stWidgetLabel"] p, [data-testid="stMetricLabel"] p, [data-testid="stMetricValue"] {
                color: #e6edf3 !important;
            }
            [data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] p {
                color: #8b949e !important;
            }
            div[data-testid="stVerticalBlockBorderWrapper"] {
                background-color: #161b22 !important;
                border-color: #30363d !important;
            }
            [data-testid="stExpander"] {
                background-color: #161b22 !important;
                border-color: #30363d !important;
            }
            [data-testid="stExpander"] summary, [data-testid="stExpander"] summary p {
                color: #e6edf3 !important;
            }
            button[kind="secondary"] {
                background-color: #21262d !important;
                color: #e6edf3 !important;
                border: 1px solid #30363d !important;
            }
            button[kind="secondary"]:hover {
                background-color: #30363d !important;
                border-color: #58a6ff !important;
            }
            input, textarea, [data-baseweb="select"] > div {
                background-color: #0d1117 !important;
                color: #e6edf3 !important;
                border-color: #30363d !important;
            }
            .block-container { padding-top: 3.8rem !important; padding-bottom: 2.5rem; }
            @media (max-width: 768px) {
                .block-container { padding-left: 0.75rem; padding-right: 0.75rem; padding-top: 4.2rem !important; }
                div[data-testid="stMetricValue"] { font-size: 1.2rem; }
            }
            </style>
            """,
            unsafe_allow_html=True,
        )
    else:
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


@st.cache_data(ttl=25, show_spinner=False)
def c_load_tf(tk: str, interval: str, period: str):
    return fetch_ohlcv(tk, interval=interval, period=period, live_kr=True, live_us=True)


@st.cache_data(ttl=60, show_spinner=False)
def c_market():
    return market_snapshot()


@st.cache_data(ttl=30, show_spinner=False)
def c_macro():
    return analyze_macro(include_news=False, include_releases=False)


@st.cache_data(ttl=30, show_spinner=False)
def c_macro_detail():
    return analyze_macro(include_news=False, include_releases=True)


@st.cache_data(ttl=3600, show_spinner=False)
def c_fred_releases():
    return fetch_fred_releases()


@st.cache_data(ttl=43200, show_spinner=False)
def c_fundamentals(tk: str, macro_score_key: int):
    return analyze_fundamentals(tk, macro=c_macro())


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


@st.cache_data(ttl=25, show_spinner=False)
def c_testa_kr(min_eok: int, pool_limit: int):
    return scan_testa_kr(min_value_eok=min_eok, pool_limit=pool_limit)


@st.cache_data(ttl=45, show_spinner=False)
def c_testa_us(extra_tuple: tuple[str, ...]):
    base = c_base_histories("해외", extra_tuple)
    return scan_testa_from_histories(base, only_us=True)


@st.cache_data(ttl=45, show_spinner=False)
def c_mentory_watch(extra_tuple: tuple[str, ...], live_items: tuple[tuple[str, float], ...]):
    base = c_base_histories("전체", extra_tuple)
    live_map = dict(live_items)
    return build_mentory_watchlist(base, live_prices=live_map), now_kst_str()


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


def _heikin_ashi(df: pd.DataFrame) -> pd.DataFrame:
    ha_c = (df["Open"] + df["High"] + df["Low"] + df["Close"]) / 4.0
    o_vals = df["Open"].to_numpy(float)
    c_vals = df["Close"].to_numpy(float)
    hac = ha_c.to_numpy(float)
    hao = np.empty(len(df), dtype=float)
    hao[0] = (o_vals[0] + c_vals[0]) / 2.0
    for i in range(1, len(df)):
        hao[i] = (hao[i - 1] + hac[i - 1]) / 2.0
    ha_o = pd.Series(hao, index=df.index)
    ha_h = pd.concat([df["High"], ha_o, ha_c], axis=1).max(axis=1)
    ha_l = pd.concat([df["Low"], ha_o, ha_c], axis=1).min(axis=1)
    return pd.DataFrame({"Open": ha_o, "High": ha_h, "Low": ha_l, "Close": ha_c}, index=df.index)


def build_chart(
    view: pd.DataFrame,
    tk: str,
    chart_view: str = "영역",
    intraday: bool = False,
    dark: bool = False,
    stage_slice: pd.Series | None = None,
    trades: list | None = None,
    offset: int = 0,
    sup: dict | None = None,
    res: dict | None = None,
    show_bg: bool = True,
    plan_overlay: dict | None = None,
    allow_zoom: bool = False,
):
    """멀티 뷰(영역·라인·캔들·OHLC·하이킨아시) & 멀티 타임프레임(분봉·일봉·주봉) 차트."""
    n = len(view)
    x = np.arange(n)
    labels = [t.strftime("%m.%d %H:%M") if intraday else t.strftime("%Y.%m.%d") for t in view.index]
    kr = is_korean(tk)
    p_fmt = ",.0f" if kr else ",.2f"
    prefix = "" if kr else "$"
    suffix = "원" if kr else ""

    bg = "#0d1117" if dark else "#ffffff"
    grid_c = "rgba(255,255,255,0.07)" if dark else "rgba(0,0,0,0.05)"
    tick_c = "#8b949e" if dark else "#6b7684"
    text_c = "#e6edf3" if dark else "#191f28"
    hover_bg = "rgba(22,27,34,0.96)" if dark else "rgba(255,255,255,0.96)"
    hover_bd = "#30363d" if dark else "#e5e8eb"

    is_up_period = float(view["Close"].iloc[-1]) >= float(view["Close"].iloc[0])
    main_color = UP if is_up_period else DOWN
    fill_color = "rgba(240,68,82,0.12)" if is_up_period else "rgba(49,130,246,0.12)"

    fig = make_subplots(
        rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.04, row_heights=[0.80, 0.20]
    )

    if show_bg and stage_slice is not None and not intraday:
        for s, e, sg in stage_runs(stage_slice):
            if sg == 0:
                continue
            fig.add_vrect(
                x0=s - 0.5, x1=e + 0.5, fillcolor=STAGE_INFO[sg][2],
                line_width=0, layer="below", row=1, col=1,
            )

    if chart_view in ("영역", "라인"):
        fig.add_trace(
            go.Scatter(
                x=x,
                y=view["Close"],
                mode="lines",
                name="종가",
                line=dict(color=main_color, width=2.2),
                fill="tozeroy" if chart_view == "영역" else None,
                fillcolor=fill_color if chart_view == "영역" else None,
                hovertemplate=f"종가: {prefix}%{{y:{p_fmt}}}{suffix}<extra></extra>",
            ),
            row=1, col=1,
        )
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
                marker=dict(size=7, color=[UP, DOWN], line=dict(width=1.5, color=bg)),
                text=[f"최고 {fmt_price(hi_v, tk)}", f"최저 {fmt_price(lo_v, tk)}"],
                textposition=["top center", "bottom center"],
                textfont=dict(size=11, color=tick_c),
                hoverinfo="skip",
            ),
            row=1, col=1,
        )
    elif chart_view == "캔들":
        fig.add_trace(
            go.Candlestick(
                x=x, open=view["Open"], high=view["High"], low=view["Low"], close=view["Close"],
                name="캔들", increasing_line_color=UP, decreasing_line_color=DOWN,
                increasing_fillcolor=UP, decreasing_fillcolor=DOWN,
            ),
            row=1, col=1,
        )
    elif chart_view == "바 차트":
        fig.add_trace(
            go.Ohlc(
                x=x, open=view["Open"], high=view["High"], low=view["Low"], close=view["Close"],
                name="바 차트", increasing_line_color=UP, decreasing_line_color=DOWN,
            ),
            row=1, col=1,
        )
    else:  # 추세 캔들(하이킨아시)
        ha = _heikin_ashi(view)
        fig.add_trace(
            go.Candlestick(
                x=x, open=ha["Open"], high=ha["High"], low=ha["Low"], close=ha["Close"],
                name="추세 캔들", increasing_line_color=UP, decreasing_line_color=DOWN,
                increasing_fillcolor=UP, decreasing_fillcolor=DOWN,
            ),
            row=1, col=1,
        )

    # 이동평균 / 분봉 VWAP 오버레이
    if intraday:
        ma_specs = [("VWAP", "VWAP", "#00bcd4", 1.8), ("EMA9", "EMA9", "#ffb300", 1.2), ("EMA20", "EMA20", "#a855f7", 1.2)]
    else:
        ma_specs = [("SMA20", "20선", "#ffb300", 1.2), ("SMA60", "60선", "#10b981", 1.2), ("SMA150", "150선", "#94a3b8", 1.6)]
    for col, nm, clr, wd in ma_specs:
        if col in view and view[col].notna().any():
            fig.add_trace(
                go.Scatter(
                    x=x, y=view[col], name=nm,
                    line=dict(color=clr, width=wd, dash="dot" if chart_view in ("영역", "라인") and col != "VWAP" else None),
                    hovertemplate=f"{nm}: {prefix}%{{y:{p_fmt}}}{suffix}<extra></extra>",
                ),
                row=1, col=1,
            )

    last_close = float(view["Close"].iloc[-1])
    fig.add_hline(y=last_close, line_dash="dot", line_color="rgba(139,149,161,0.5)", line_width=1, row=1, col=1)

    if plan_overlay and not intraday:
        fig.add_hline(
            y=plan_overlay["buy_price"], line_dash="solid", line_color="rgba(49,130,246,0.9)", line_width=1.4,
            row=1, col=1, annotation_text=f"진입 {fmt_price(plan_overlay['buy_price'], tk)}",
            annotation_position="bottom left", annotation_font=dict(size=11, color=text_c),
        )
        fig.add_hline(
            y=plan_overlay["target_price"], line_dash="dash", line_color="rgba(16,185,129,0.95)", line_width=1.5,
            row=1, col=1, annotation_text=f"목표 {fmt_price(plan_overlay['target_price'], tk)} ({plan_overlay['target_pct']:+.1f}%)",
            annotation_position="top left", annotation_font=dict(size=11, color=text_c),
        )
        fig.add_hline(
            y=plan_overlay["stop_price"], line_dash="dot", line_color="rgba(240,68,82,0.95)", line_width=1.5,
            row=1, col=1, annotation_text=f"손절 {fmt_price(plan_overlay['stop_price'], tk)} ({plan_overlay['stop_pct']:.1f}%)",
            annotation_position="bottom right", annotation_font=dict(size=11, color=text_c),
        )
    elif not intraday:
        if sup:
            fig.add_hline(
                y=sup["price"], line_dash="dash", line_color="rgba(16,185,129,0.8)", line_width=1.1,
                row=1, col=1, annotation_text=f"지지 {fmt_price(sup['price'], tk)}",
                annotation_position="bottom left", annotation_font=dict(size=11, color=text_c),
            )
        if res:
            fig.add_hline(
                y=res["price"], line_dash="dash", line_color="rgba(240,68,82,0.8)", line_width=1.1,
                row=1, col=1, annotation_text=f"저항 {fmt_price(res['price'], tk)}",
                annotation_position="top left", annotation_font=dict(size=11, color=text_c),
            )

    if trades and not intraday:
        buys_x, buys_y, buys_txt = [], [], []
        sells_x, sells_y, sells_txt = [], [], []
        for t in trades:
            if t.entry_idx >= offset:
                xi = t.entry_idx - offset
                buys_x.append(xi)
                y_ref = float(view["Close"].iloc[xi]) if chart_view in ("영역", "라인") else float(view["Low"].iloc[xi]) * 0.978
                buys_y.append(y_ref)
                buys_txt.append(f"진입 {fmt_price(t.entry_price, tk)} ({labels[xi]})")
            if t.exit_idx >= offset and t.reason != "보유중(평가)":
                xi = t.exit_idx - offset
                sells_x.append(xi)
                y_ref = float(view["Close"].iloc[xi]) if chart_view in ("영역", "라인") else float(view["High"].iloc[xi]) * 1.022
                sells_y.append(y_ref)
                sells_txt.append(f"청산 {fmt_price(t.exit_price, tk)} ({t.ret * 100:+.1f}%, {t.reason})")
        if buys_x:
            fig.add_trace(
                go.Scatter(
                    x=buys_x, y=buys_y, mode="markers", name="진입",
                    marker=dict(symbol="triangle-up", size=11, color="#10b981", line=dict(width=1.2, color=bg)),
                    text=buys_txt, hovertemplate="%{text}<extra></extra>",
                ),
                row=1, col=1,
            )
        if sells_x:
            fig.add_trace(
                go.Scatter(
                    x=sells_x, y=sells_y, mode="markers", name="청산",
                    marker=dict(symbol="triangle-down", size=11, color="#f59e0b" if dark else "#191f28", line=dict(width=1.2, color=bg)),
                    text=sells_txt, hovertemplate="%{text}<extra></extra>",
                ),
                row=1, col=1,
            )

    vcols = np.where(view["Close"] >= view["Open"], "rgba(240,68,82,0.42)", "rgba(49,130,246,0.42)")
    fig.add_trace(
        go.Bar(x=x, y=view["Volume"], marker_color=vcols, name="거래량", showlegend=False,
               hovertemplate="거래량: %{y:,.0f}<extra></extra>"),
        row=2, col=1,
    )

    fig.add_trace(
        go.Scatter(
            x=x, y=view["Close"], mode="lines", line=dict(width=0), showlegend=False,
            text=labels, hovertemplate="%{text}<extra></extra>",
        ),
        row=1, col=1,
    )

    y_min = float(view["Low"].min())
    y_max = float(view["High"].max())
    if plan_overlay and not intraday:
        y_min = min(y_min, plan_overlay["stop_price"])
        y_max = max(y_max, plan_overlay["target_price"])
    pad = (y_max - y_min) * 0.10 or y_max * 0.05

    k = min(6, n)
    tickvals = np.linspace(0, n - 1, k).astype(int) if n > 1 else [0]
    fixed = not allow_zoom
    fig.update_xaxes(
        tickvals=tickvals, ticktext=[labels[i] for i in tickvals],
        showgrid=False, fixedrange=fixed, tickfont=dict(size=11, color=tick_c),
    )
    fig.update_yaxes(
        side="right", range=[y_min - pad, y_max + pad], fixedrange=fixed,
        gridcolor=grid_c, tickfont=dict(size=11, color=tick_c), row=1, col=1,
    )
    fig.update_yaxes(side="right", showticklabels=False, showgrid=False, fixedrange=fixed, row=2, col=1)
    fig.update_layout(
        height=450,
        plot_bgcolor=bg,
        paper_bgcolor=bg,
        font=dict(color=text_c),
        dragmode="pan" if allow_zoom else False,
        xaxis_rangeslider_visible=False,
        hovermode="x unified",
        hoverlabel=dict(bgcolor=hover_bg, bordercolor=hover_bd, font=dict(size=12, color=text_c)),
        margin=dict(l=6, r=6, t=24, b=8),
        legend=dict(orientation="h", y=1.08, x=0, font=dict(size=11, color=tick_c)),
        bargap=0.2,
    )
    return fig


def build_investor_dist_chart(m52: dict, tk: str, dark: bool = False):
    """52주 가격대별 추정 투자자 매수 분포 (발바닥 · 무릎 · 허리 · 어깨 · 머리) 수평 차트."""
    bg = "#0d1117" if dark else "#ffffff"
    text_c = "#e6edf3" if dark else "#191f28"
    tick_c = "#8b949e" if dark else "#6b7684"
    grid_c = "rgba(255,255,255,0.07)" if dark else "rgba(0,0,0,0.06)"

    zone_colors = {
        "발바닥": "#10b981",
        "무릎": "#22c55e",
        "허리": "#f59e0b",
        "어깨": "#f97316",
        "머리": "#ef4444",
    }
    prof = m52["profile"]
    y_mids = [p["mid"] for p in prof]
    x_pcts = [p["vol_pct"] for p in prof]
    colors = [zone_colors.get(p["zone"], "#94a3b8") for p in prof]
    hover_txt = [
        f"구간: {fmt_price(p['low'], tk)} ~ {fmt_price(p['high'], tk)} ({p['zone']})<br>1년 거래 비중: {p['vol_pct']:.1f}%"
        for p in prof
    ]

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=x_pcts,
            y=y_mids,
            orientation="h",
            marker=dict(color=colors, line=dict(width=0.5, color=bg)),
            hovertext=hover_txt,
            hovertemplate="%{hovertext}<extra></extra>",
            showlegend=False,
        )
    )

    # 현재가 수평선
    fig.add_hline(
        y=m52["close"],
        line_color="#3182f6" if not dark else "#58a6ff",
        line_width=2.2,
        annotation_text=f"◀ 현재가 {fmt_price(m52['close'], tk)} ({m52['zone_key']})",
        annotation_position="top right",
        annotation_font=dict(size=11, color="#3182f6" if not dark else "#58a6ff"),
    )
    # 1년 추정 투자자 평균단가(VWAP) 수평선
    fig.add_hline(
        y=m52["avg_cost_1y"],
        line_dash="dot",
        line_color="#a855f7",
        line_width=1.6,
        annotation_text=f"1년 추정 평균단가 {fmt_price(m52['avg_cost_1y'], tk)}",
        annotation_position="bottom right",
        annotation_font=dict(size=10, color="#a855f7"),
    )

    kr = is_korean(tk)
    fig.update_xaxes(
        title="1년 거래량 비중 (%)",
        fixedrange=True,
        showgrid=True,
        gridcolor=grid_c,
        tickfont=dict(size=10, color=tick_c),
        title_font=dict(size=11, color=tick_c),
    )
    fig.update_yaxes(
        fixedrange=True,
        tickformat=",.0f" if kr else ",.2f",
        tickprefix="" if kr else "$",
        ticksuffix="원" if kr else "",
        gridcolor=grid_c,
        tickfont=dict(size=10, color=tick_c),
    )
    fig.update_layout(
        height=340,
        plot_bgcolor=bg,
        paper_bgcolor=bg,
        font=dict(color=text_c),
        dragmode=False,
        margin=dict(l=10, r=12, t=22, b=10),
        bargap=0.14,
    )
    return fig


def build_testa_mini_chart(item: dict, dark: bool = False):
    """테스타 트리플 이평선(5·25·75) + 직전저점 손절 + 절반저항 + 3:1 목표 캔들 차트."""
    df = item["mini_df"]
    tk = item["ticker"]
    kr = item["is_kr"]
    n = len(df)
    x = np.arange(n)
    labels = [t.strftime("%m.%d") for t in df.index]

    bg = "#0d1117" if dark else "#ffffff"
    text_c = "#e6edf3" if dark else "#191f28"
    tick_c = "#8b949e" if dark else "#6b7684"
    grid_c = "rgba(255,255,255,0.07)" if dark else "rgba(0,0,0,0.05)"

    fig = go.Figure()
    fig.add_trace(
        go.Candlestick(
            x=x,
            open=df["Open"],
            high=df["High"],
            low=df["Low"],
            close=df["Close"],
            name="일봉",
            increasing_line_color=UP,
            decreasing_line_color=DOWN,
            increasing_fillcolor=UP,
            decreasing_fillcolor=DOWN,
        )
    )
    for col, nm, clr, wd in (
        ("SMA5", "5일선", "#ef4444", 1.8),
        ("SMA25", "25일선", "#f59e0b", 1.8),
        ("SMA75", "75일선", "#3b82f6", 2.0),
    ):
        fig.add_trace(
            go.Scatter(x=x, y=df[col], mode="lines", name=nm, line=dict(color=clr, width=wd))
        )

    fig.add_hline(
        y=item["stop_price"],
        line_dash="dot",
        line_color="#ef4444",
        line_width=1.4,
        annotation_text=f"손절(직전저점) {fmt_price(item['stop_price'], tk)} (-{item['risk_pct']:.1f}%)",
        annotation_position="bottom left",
        annotation_font=dict(size=10, color="#ef4444"),
    )
    fig.add_hline(
        y=item["target_3r"],
        line_dash="dash",
        line_color="#10b981",
        line_width=1.4,
        annotation_text=f"3:1 목표 {fmt_price(item['target_3r'], tk)} (+{item['target_3r_pct']:.1f}%)",
        annotation_position="top left",
        annotation_font=dict(size=10, color="#10b981"),
    )
    if item.get("half_target"):
        fig.add_hline(
            y=item["half_target"],
            line_dash="dashdot",
            line_color="#a855f7",
            line_width=1.2,
            annotation_text=f"절반 정리 저항 {fmt_price(item['half_target'], tk)}",
            annotation_position="top right",
            annotation_font=dict(size=10, color="#a855f7"),
        )

    k = min(6, n)
    tickvals = np.linspace(0, n - 1, k).astype(int) if n > 1 else [0]
    fig.update_xaxes(
        tickvals=tickvals,
        ticktext=[labels[i] for i in tickvals],
        showgrid=False,
        fixedrange=True,
        tickfont=dict(size=10, color=tick_c),
    )
    fig.update_yaxes(
        side="right",
        fixedrange=True,
        gridcolor=grid_c,
        tickformat=",.0f" if kr else ",.2f",
        tickprefix="" if kr else "$",
        ticksuffix="원" if kr else "",
        tickfont=dict(size=10, color=tick_c),
    )
    fig.update_layout(
        height=320,
        plot_bgcolor=bg,
        paper_bgcolor=bg,
        font=dict(color=text_c),
        dragmode=False,
        xaxis_rangeslider_visible=False,
        margin=dict(l=6, r=8, t=24, b=8),
        legend=dict(orientation="h", y=1.10, x=0, font=dict(size=10, color=tick_c)),
    )
    return fig


# ============================ 상태 초기화 ============================
QUICK_OPTS = ["선택하세요"] + [f"KR · {k}" for k in KR_STOCKS] + [f"US · {k}" for k in US_STOCKS]

PAGES = ["오늘의 추천 종목", "테스타 이평선 매매", "유망 테마", "시장 분위기", "종목 상세 분석"]
PAGE_SHORT = {
    "오늘의 추천 종목": "추천 종목",
    "테스타 이평선 매매": "이평선 매매",
    "유망 테마": "유망 테마",
    "시장 분위기": "시장 분위기",
    "종목 상세 분석": "종목 분석",
}

if "page" not in st.session_state or st.session_state["page"] not in PAGES:
    st.session_state["page"] = "오늘의 추천 종목"
if "active_query" not in st.session_state:
    st.session_state["active_query"] = ""
if "scan_scope" not in st.session_state:
    st.session_state["scan_scope"] = "전체"
if "extra_txt" not in st.session_state:
    st.session_state["extra_txt"] = ""
if "dark_mode" not in st.session_state:
    st.session_state["dark_mode"] = False


def jump_to_stock(name: str, ticker: str):
    st.session_state["active_query"] = ticker
    st.session_state["page"] = "종목 상세 분석"


def jump_to_macro():
    st.session_state["page"] = "시장 분위기"


def set_page(target: str):
    if target == "종목 상세 분석" and st.session_state.get("page") != "종목 상세 분석":
        # 종목 분석 탭을 직접 눌렀을 때는 빈 검색창 화면으로 시작
        st.session_state["active_query"] = ""
    st.session_state["page"] = target


# ============================ 사이드바 ============================
with st.sidebar:
    st.markdown("### SignalDesk")
    st.caption("주식 추세 · 매매 타이밍 분석")
    page = st.radio("메뉴", PAGES, key="page")
    st.divider()

    if page == "종목 상세 분석":
        period_label = st.radio("일봉 분석 기간", list(PERIOD_OPTIONS.keys()), index=1, horizontal=True)
        period = PERIOD_OPTIONS[period_label]
        show_bg = st.toggle("차트에 상승·하락 구간 색 표시", value=True)
        st.caption("종목 검색은 메인 화면 상단 검색창과 주요 종목 목록에서 바로 이용할 수 있습니다.")
    elif page == "테스타 이평선 매매":
        st.caption("테스타 트리플 이평선(5·25·75): 거래대금이 몰린 정배열 우상향 종목 중 5일선 아래 눌림 후 '양봉' 재돌파 타점만 자동 포착합니다.")
        st.caption("장 마감 전(14:50~15:30)이나 장중에 상단 '⚡ 30초 자동갱신'을 켜두면 실시간 타점을 추적할 수 있습니다.")
    elif page == "시장 분위기":
        st.caption("코스피·코스닥·나스닥, 금리, 공포지수(VIX), 환율, 금·유가 흐름을 쉽게 정리해 드립니다.")
    else:
        scope = st.radio("분석 시장", ["전체", "국내", "해외"], horizontal=True, key="scan_scope")
        if page == "오늘의 추천 종목":
            strict_stage2 = st.toggle(
                "상승 추세(2단계) 종목만 보기",
                value=False,
                help="바닥·고점 종목을 제외하고 확실히 오르고 있는 2단계 상승 종목만 골라 봅니다.",
            )
            min_signals = st.slider("최소 매수 신호 전략 수", 1, 5, 1, help="2 이상으로 올리면 여러 투자 전략이 동시에 매수 신호를 보낸 종목만 추려 줍니다.")
            horizon_filter = st.radio("투자 기간 필터", ["전체", "중장기", "스윙", "단기"], horizontal=True)
        extra_txt = st.text_input(
            "내 관심 종목 추가 (선택)",
            key="extra_txt",
            placeholder="예: SOXL, 005380, TQQQ",
            help="쉼표로 구분해 적으면 함께 분석해 드립니다.",
        )

    st.divider()
    st.caption(
        f"• 분석 대상: 국내 {len(KR_STOCKS)}개 · 해외 {len(US_STOCKS)}개 (ETF 포함)\n"
        "• 이평선 매매: 코스피+코스닥 실시간 거래대금 상위 80종목 스캔\n"
        "• 미국 시세: 1분봉 실시간 (프리·정규·애프터)\n\n"
        "본 서비스는 투자 참고용 분석 도구이며, 모든 투자 판단과 책임은 본인에게 있습니다."
    )

# 다크/라이트 CSS 주입 (현재 상태 기준)
dark_mode = st.session_state["dark_mode"]
inject_theme_css(dark_mode)

# 상단 네비게이션 (모바일·데스크톱 공통)
nav_cols = st.columns(len(PAGES))
for col, p in zip(nav_cols, PAGES):
    col.button(
        PAGE_SHORT[p],
        key=f"nav_{p}",
        type="primary" if page == p else "secondary",
        on_click=set_page,
        args=(p,),
        width="stretch",
    )

# 실시간 시황 상태 바 + 다크모드 + 30초 자동 갱신 + 즉시 갱신
bar_l, bar_d, bar_m, bar_r = st.columns([2.2, 0.9, 1.2, 0.9])
bar_l.caption(f"{market_session_status()} · {now_kst_str()} KST")
bar_d.toggle("🌙 야간모드", key="dark_mode")
live_auto = bar_m.toggle("⚡ 30초 자동갱신", value=False, key="live_auto")
if bar_r.button("🔄 갱신", key="global_refresh", width="stretch"):
    c_macro.clear()
    c_macro_detail.clear()
    c_scan.clear()
    c_load.clear()
    c_load_tf.clear()
    c_testa_kr.clear()
    c_testa_us.clear()
    c_mentory_watch.clear()
    st.rerun()


def _run_cached_scan(macro: dict):
    extra_list = tuple(x.strip() for x in st.session_state.get("extra_txt", "").split(",") if x.strip())
    sc = st.session_state.get("scan_scope", "전체")
    with st.spinner("실시간 시세와 매수 신호를 불러오는 중..."):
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

                if r["tier"] == "BUY":
                    st.markdown(f"**{r['stage_label']}**  |  매수 신호 **{r['n_buy']}개 전략**")
                    st.caption(f"추천 기간: **{r['horizon_tag']}** · {r['reason']}")
                else:
                    st.markdown(f"**{r['stage_label']}**  |  20일 **{r['ret20']:+.1f}%**")
                    st.caption(f"추천 기간: **{r['horizon_tag']}** · {r['reason']}")
                rp = r.get("rec_plan")
                if rp:
                    st.markdown(
                        f"매수 **{fmt_price(rp['buy_price'], r['ticker'])}** · "
                        f"목표 **{fmt_price(rp['target_price'], r['ticker'])}** ({rp['target_pct']:+.1f}%) · "
                        f"손절 **{fmt_price(rp['stop_price'], r['ticker'])}** ({rp['stop_pct']:.1f}%)"
                    )
                st.button(
                    f"{r['name']} 차트 · 상세 분석",
                    key=f"{prefix}_{r['ticker']}",
                    on_click=jump_to_stock,
                    args=(r["name"], r["ticker"]),
                    width="stretch",
                )


# ============================ 화면 1: 오늘의 추천 종목 ============================
def _render_mentory_52w_category(results: list[dict]):
    """추천 종목 내 새 카테고리: 멘토리 전략 기반 52주 저점 & 무릎/허리/어깨 공략."""
    st.markdown("### 🎯 52주 저점 공략 · 우량주 분할 매수 (멘토리 전략)")
    st.caption(
        "미국 시가총액 TOP 10 등 우량 대형주 중 52주 저점과 '무릎 이하'까지 충분히 싸진 종목만 골라 "
        "분할 매수하고, 수익 구간(+20% 단위)에서 분할 매도해 원금을 회수하는 역추세 전략입니다."
    )

    extra_list = tuple(x.strip() for x in st.session_state.get("extra_txt", "").split(",") if x.strip())
    live_items = tuple(sorted((r["ticker"], round(float(r["price"]), 4)) for r in results))
    with st.spinner("전체 종목의 52주 위치와 투자자 매수 분포(발바닥~머리)를 계산하는 중..."):
        m_all, m_time = c_mentory_watch(extra_list, live_items)

    if not m_all:
        st.warning("52주 저점 분석 데이터를 불러오지 못했습니다.")
        return

    uni_choice = st.radio(
        "분석 대상 그룹",
        [
            "🇺🇸 미국 시총 TOP 10 (멘토리 핵심)",
            "🇺🇸 해외 주요 종목 전체",
            "🇰🇷 국내 대표 대형주",
            "🌐 전체 종목 52주 저점 TOP",
        ],
        index=0,
        horizontal=True,
        key="mentory_uni",
    )

    if uni_choice.startswith("🇺🇸 미국 시총"):
        filtered = [x for x in m_all if x["is_us_top10"]]
    elif uni_choice.startswith("🇺🇸 해외"):
        filtered = [x for x in m_all if not x["is_kr"] and x["theme"] != "미국 지수 · 숏/인버스 ETF"]
    elif uni_choice.startswith("🇰🇷 국내"):
        filtered = [x for x in m_all if x["is_kr_large"]]
    else:
        filtered = [
            x for x in m_all
            if x["theme"] not in ("국내 지수 · 인버스 ETF", "미국 지수 · 숏/인버스 ETF")
        ]

    buy_zone = [x for x in filtered if x["zone_key"] in ("발바닥", "무릎")]
    wait_zone = [x for x in filtered if x["zone_key"] == "허리"]
    high_zone = [x for x in filtered if x["zone_key"] in ("어깨", "머리")]

    ms1, ms2, ms3, ms4 = st.columns(4)
    ms1.metric("대상 종목", f"{len(filtered)}종목", f"갱신 {m_time}", delta_color="off")
    ms2.metric("🟢 분할 매수 구간 (발바닥·무릎)", f"{len(buy_zone)}종목")
    ms3.metric("⚪ 매수 보류 (허리·중간)", f"{len(wait_zone)}종목")
    ms4.metric("🔴 추격 금지 · 분할매도 점검 (어깨·머리)", f"{len(high_zone)}종목")

    st.markdown("#### 🟢 지금 52주 저점 · 무릎 이하 구간 (분할 매수 관심)")
    if not buy_zone:
        st.info(
            "현재 선택한 그룹에서 **52주 저점(발바닥·무릎)** 구간까지 내려온 종목이 없습니다. "
            "멘토리 원칙상 중간 가격(허리)이나 고점에서는 성급히 추격하지 않고 저점이 올 때까지 기다립니다."
        )
    else:
        show_cards = buy_zone[:9]
        for i in range(0, len(show_cards), 3):
            cols = st.columns(3)
            for col, x in zip(cols, show_cards[i: i + 3]):
                with col.container(border=True):
                    tl, tr = st.columns([2, 1.3])
                    tl.markdown(f"**{x['market']} {x['name']}**  \n`{x['ticker']}` · {x['theme']}")
                    tr.metric("현재가", fmt_price(x["close"], x["ticker"]), f"{x['chg']:+.1f}%", label_visibility="collapsed")
                    st.markdown(f"**{x['zone_label']}**  |  52주 위치 **{x['pos_52w_pct']:.1f}%**")
                    st.progress(int(min(max(round(x["pos_52w_pct"]), 0), 100)))
                    st.caption(
                        f"52주 최저 **{fmt_price(x['low_52w'], x['ticker'])}** ({x['from_low_pct']:+.1f}%) ~ "
                        f"최고 **{fmt_price(x['high_52w'], x['ticker'])}** ({x['from_high_pct']:+.1f}%)"
                    )
                    st.caption(
                        f"1년 추정 평균단가 **{fmt_price(x['avg_cost_1y'], x['ticker'])}** · "
                        f"수익 투자자 **{x['profit_holder_pct']:.0f}%** / 손실 **{x['loss_holder_pct']:.0f}%**"
                    )
                    st.markdown(f"{x['mentory_badge']}")
                    st.button(
                        f"{x['name']} 52주 분포 · 상세 분석",
                        key=f"go_m52_{x['ticker']}",
                        on_click=jump_to_stock,
                        args=(x["name"], x["ticker"]),
                        width="stretch",
                    )

    st.markdown("#### 📊 그룹 전체 52주 가격 위치 & 투자자 구간 비교 (저점 가까운 순)")
    tbl_m = pd.DataFrame(
        [
            {
                "종목": f"{x['market']} {x['name']}",
                "티커": x["ticker"],
                "현재가": fmt_price(x["close"], x["ticker"]),
                "등락률": f"{x['chg']:+.1f}%",
                "52주 위치(%)": x["pos_52w_pct"],
                "구간 (발바닥~머리)": x["zone_label"],
                "저점 대비": f"{x['from_low_pct']:+.1f}%",
                "고점 대비": f"{x['from_high_pct']:+.1f}%",
                "추정 수익자(%)": x["profit_holder_pct"],
                "멘토리 판정": x["mentory_badge"],
            }
            for x in filtered
        ]
    )
    st.dataframe(
        tbl_m,
        hide_index=True,
        width="stretch",
        column_config={
            "52주 위치(%)": st.column_config.ProgressColumn(
                "52주 위치(%)", min_value=0, max_value=100, format="%.1f%%"
            ),
            "추정 수익자(%)": st.column_config.ProgressColumn(
                "추정 수익자(%)", min_value=0, max_value=100, format="%.0f%%"
            ),
        },
    )

    with st.expander("📘 멘토리 52주 저점 공략 · 분할 매수/매도 핵심 원칙 보기"):
        st.markdown(
            """
- **1. 52주 저점 + 무릎 이하에서만 분할 매수**: 고점이나 중간(허리) 구간은 물리면 수년간 묶일 수 있으므로 피하고, 저점 근처에 왔을 때 소량부터 분할 진입합니다.
- **2. 장기주도 수익 구간마다 분할 매도 (+20% 원금 회수법)**: 예) 1,000만 원 매수 → +20% 오를 때마다 200만 원씩 매도해 5회 반복하면 **내 원금은 0원**이 되고 수익금으로만 부담 없이 장기 보유할 수 있습니다. 확보한 현금은 다음 하락장 총알로 활용합니다.
- **3. 미국 주식은 밤(본장) 대신 낮(데이장 10:00~17:30)에 매매**: 간밤 연준 발표·기업 뉴스를 아침에 차분히 확인한 뒤, 맑은 정신으로 감정에 휘둘리지 않고 이성적으로 주문합니다.
- **※ 데이터 안내**: '추정 수익자 비율 및 발바닥~머리 분포'는 최근 1년 시장 전체의 가격대별 거래량(Volume Profile)을 가중해 산출한 객관적 추정치입니다.
"""
        )


def render_recommender():
    h1, h2 = st.columns([3.5, 1])
    h1.subheader("오늘의 추천 종목")
    h1.caption("10대 트레이더 추세·매수/숏 추천과 멘토리 52주 저점 공략 전략을 카테고리별로 확인하세요.")
    if h2.button("전체 다시 분석", type="primary", width="stretch"):
        c_macro.clear()
        c_scan.clear()
        c_mentory_watch.clear()

    macro = c_macro()
    mw_title, mw_lvl, mw_outlook, mw_cash = macro["weather"]
    mc_l, mc_r = st.columns([4.2, 1])
    w_fn = {"success": mc_l.success, "warning": mc_l.warning, "error": mc_l.error, "info": mc_l.info}[mw_lvl]
    w_fn(f"**현재 시장 분위기 반영 중 · {mw_title} ({macro['score']:+d}점)** · 추천 비중: {mw_cash}  \n{mw_outlook}")
    mc_r.button("시장 분위기 보기", on_click=jump_to_macro, width="stretch")

    results, themes, scanned_at = _run_cached_scan(macro)
    if not results:
        st.error("시세 데이터를 불러오지 못했습니다. 잠시 후 다시 시도해 주세요.")
        return

    rec_tab1, rec_tab2 = st.tabs(["🔥 10대 트레이더 매수 · 숏 추천", "🎯 52주 저점 공략 (멘토리 전략)"])

    with rec_tab2:
        _render_mentory_52w_category(results)

    with rec_tab1:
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
        shorts = [r for r in results if r["tier"] == "SHORT"]
        inv_rising = [
            r for r in results
            if r.get("is_inverse") and (r["stage"] == 2 or r["ret20"] >= 2.0 or r["n_buy"] >= 1)
        ]
        hot_themes = [t for t in themes if t["cycle_tier"] in ("LEADING", "TURNING")]

        s1, s2, s3, s4 = st.columns(4)
        s1.metric("분석한 종목 수", f"{len(results)}종목", f"갱신 {scanned_at}", delta_color="off")
        s2.metric("오늘 매수 신호", f"{len(buys)}종목", f"국내 {sum(r['is_kr'] for r in buys)} · 해외 {sum(not r['is_kr'] for r in buys)}", delta_color="off")
        s3.metric("곧 매수 기회 (관심)", f"{len(watches)}종목")
        s4.metric("📉 숏 · 인버스 후보", f"{len(shorts)}종목", f"상승 인버스 ETF {len(inv_rising)}개", delta_color="off")

        if hot_themes:
            preview = "  ·  ".join(f"**{t['market']} {t['theme']}** ({t['avg_r20']:+.1f}%)" for t in hot_themes[:4])
            st.info(f"**지금 주목할 테마**: {preview}")

        st.markdown("### 오늘 매수 신호가 뜬 종목")
        if not buys:
            st.info("현재 조건과 시장 분위기를 통과한 매수 추천 종목이 없습니다. 무리하게 사지 않고 아래 관심 종목이나 숏/인버스 참고 종목을 지켜보는 것이 좋습니다.")
        else:
            _render_stock_cards(buys, "go_buy")

        st.markdown("### 곧 매수 기회 · 관심 종목")
        st.caption("상승 추세(2단계)에서 고점 돌파가 코앞이거나, 바닥(1단계)에서 상승 전환을 앞둔 종목입니다.")
        if not watches:
            st.caption("현재 해당하는 관심 종목이 없습니다.")
        else:
            _render_stock_cards(watches, "go_watch")

        # ---------- 📉 분명한 하락 추세 · 숏 포지션 / 인버스 ETF 참고 ----------
        st.markdown("### 📉 하락 추세 지속 예상 · 숏 포지션 / 인버스 ETF 참고")
        st.caption("4단계 하락 추세와 이동평균 역배열이 뚜렷하며 반등 신호가 없는 하락 종목과, 하락장에 수익이 나는 인버스 ETF를 함께 보여줍니다.")
        if inv_rising:
            st.markdown("**🔄 하락장 대응 · 강세 인버스 ETF (매수 진입으로 하락에 베팅)**")
            _render_stock_cards(inv_rising[:6], "go_inv")
        if shorts:
            st.markdown("**📉 분명한 하락 추세 종목 (숏 포지션 참고 · 상위 6종목)**")
            top_shorts = shorts[:6]
            for i in range(0, len(top_shorts), 3):
                cols = st.columns(3)
                for col, r in zip(cols, top_shorts[i: i + 3]):
                    with col.container(border=True):
                        top_l, top_r = st.columns([2, 1.3])
                        sess_badge = f" · `{r['session_tag']}`" if r.get("session_tag") else ""
                        top_l.markdown(f"**{r['market']} {r['name']}**  \n`{r['ticker']}` · {r['theme']}{sess_badge}")
                        top_r.metric("현재가", fmt_price(r["price"], r["ticker"]), f"{r['chg']:+.1f}%", label_visibility="collapsed")
                        st.markdown(f"🔴 **{r['stage_label']}**  |  20일 **{r['ret20']:+.1f}%**")
                        st.caption(f"📉 {r['reason']}")
                        sp = r.get("short_plan")
                        if sp:
                            st.markdown(
                                f"숏 진입 **{fmt_price(sp['entry_price'], r['ticker'])}** · "
                                f"목표 하락 **{fmt_price(sp['target_price'], r['ticker'])}** (+{sp['target_pct']:.1f}%) · "
                                f"상방 손절 **{fmt_price(sp['stop_price'], r['ticker'])}** ({sp['stop_pct']:+.1f}%)"
                            )
                        st.button(
                            f"{r['name']} 차트 · 상세 분석",
                            key=f"go_short_{r['ticker']}",
                            on_click=jump_to_stock,
                            args=(r["name"], r["ticker"]),
                            width="stretch",
                        )
            st.warning("⚠️ 숏(공매도) 및 레버리지·인버스 ETF는 급반등 시 손실 폭이 커질 수 있습니다. 반드시 상방 손절가를 정하고 짧게·소액으로만 활용하세요.")
        elif not inv_rising:
            st.caption("현재 뚜렷한 숏 포지션 또는 강세 인버스 ETF 후보가 없습니다.")

        col_x, col_y = st.columns(2)
        with col_x:
            with st.expander(f"전체 종목 분석 결과 한눈에 보기 ({len(results)}종목)"):
                tbl = pd.DataFrame(
                    [
                        {
                            "시장": r["market"],
                            "테마": r["theme"],
                            "종목": r["name"],
                            "현재가": fmt_price(r["price"], r["ticker"]),
                            "등락률": f"{r['chg']:+.1f}%",
                            "20일 수익": f"{r['ret20']:+.1f}%",
                            "주가 추세": r["stage_label"],
                            "추천 구분": {"BUY": f"매수({r['n_buy']})", "WATCH": "관심", "SHORT": "📉 숏(하락)", "NONE": "관망"}[r["tier"]],
                            "추천 기간": r["horizon_short"],
                            "매수 신호 트레이더": r["buy_strats"],
                        }
                        for r in results
                    ]
                )
                st.dataframe(tbl, hide_index=True, width="stretch")

        with col_y:
            with st.expander("종목 추천 기준 쉽게 보기"):
                st.markdown(
                    """
- **시장 분위기 자동 반영**: 미국 금리, 공포지수(VIX), 코스피·나스닥 추세, 환율을 점수화해 시장이 불안할 때는 추천 기준을 더 까다롭게, 손절선을 더 짧게 조정합니다.
- **매수 추천 기준**: 하락 추세(4단계) 종목과 당일 급락(-3.5% 이하) 종목은 제외하고, 유명 트레이더 10인의 전략 중 매수 신호가 뜬 종목을 상승 추세(2단계)·복수 신호 순으로 보여줍니다.
- **안내**: 본 서비스는 공개 시세 기반의 분석 참고 도구이며, 최종 투자 판단과 책임은 본인에게 있습니다.
"""
                )


# ============================ 화면 1-B: 테스타 이평선 매매 (5·25·75 정배열 거래대금 스캐너) ============================
def _render_testa_cards(items: list[dict], account_krw: float, risk_pct_budget: float, prefix: str):
    for idx_i, x in enumerate(items):
        ps = calc_position_size(account_krw, risk_pct_budget, x["entry_price"], x["risk_pct"])
        with st.container(border=True):
            top_l, top_m, top_r = st.columns([2.2, 1.5, 1.3])
            top_l.markdown(f"#### {x['market']} {x['name']}  `{x['code']}`")
            top_l.markdown(f"**{x['status_label']}**")
            top_m.metric("거래대금 / 거래량", x["val_str"], f"20일 평균 대비 {x['vol_ratio']:.1f}배", delta_color="off")
            top_r.metric("현재가", fmt_price(x["price"], x["ticker"]), f"{x['chg']:+.1f}%")

            st.caption(x["signal_note"])

            g1, g2, g3, g4 = st.columns(4)
            g1.metric("기준 진입가 (양봉 종가)", fmt_price(x["entry_price"], x["ticker"]), f"5일선 {fmt_price(x['sma5'], x['ticker'])}", delta_color="off")
            g2.metric("손절가 (직전 저점)", fmt_price(x["stop_price"], x["ticker"]), f"-{x['risk_pct']:.1f}% (1R)", delta_color="off")
            g3.metric("고정 목표가 (손익비 3:1)", fmt_price(x["target_3r"], x["ticker"]), f"+{x['target_3r_pct']:.1f}% (+3R)", delta_color="off")
            if x["is_kr"]:
                g4.metric(
                    f"권장 매수금 ({risk_pct_budget:.1f}%룰)",
                    f"{ps['buy_amount']/10000:,.0f}만 원",
                    f"약 {ps['shares']:,}주 · 비중 {ps['weight_pct']:.0f}%",
                    delta_color="off",
                )
            else:
                g4.metric("본전 이동가 (추적손절)", fmt_price(x["breakeven_1r"], x["ticker"]), f"+{x['breakeven_1r_pct']:.1f}% (+1R)", delta_color="off")

            extra_parts = [f"📌 **추적 손절 본전 이동(+1R)**: {fmt_price(x['breakeven_1r'], x['ticker'])} (+{x['breakeven_1r_pct']:.1f}%)"]
            if x.get("half_target"):
                extra_parts.append(
                    f"⚖️ **앞선 저항대 절반 정리**: {fmt_price(x['half_target'], x['ticker'])} (+{x['half_target_pct']:.1f}%)"
                )
            extra_parts.append(f"이평선 배열: 5일 {fmt_price(x['sma5'], x['ticker'])} > 25일 {fmt_price(x['sma25'], x['ticker'])} > 75일 {fmt_price(x['sma75'], x['ticker'])}")
            st.caption("  ·  ".join(extra_parts))

            b1, b2 = st.columns([1.4, 1.0])
            with b1.expander(f"📊 {x['name']} 5·25·75 이평선 타점 차트 보기"):
                mfig = build_testa_mini_chart(x, dark=dark_mode)
                st.plotly_chart(mfig, key=f"tmini_{prefix}_{x['ticker']}_{idx_i}", config={"displayModeBar": False, "scrollZoom": False})
            b2.button(
                f"{x['name']} 전체 차트 · 상세 분석",
                key=f"go_testa_{prefix}_{x['ticker']}_{idx_i}",
                on_click=jump_to_stock,
                args=(x["name"], x["ticker"]),
                width="stretch",
            )


def render_testa_ma():
    h1, h2 = st.columns([3.5, 1])
    h1.subheader("📈 테스타 이평선 매매 (5 · 25 · 75 정배열 거래대금 스캐너)")
    h1.caption(
        "돈(거래대금)이 몰리는 정배열(5 > 25 > 75 · 세 선 우상향) 종목 중, 5일선 아래로 쉬었다가 다시 '양봉'으로 재돌파하는 정확한 테스타 매수 타점을 자동 포착합니다."
    )
    if h2.button("실시간 다시 스캔", type="primary", width="stretch"):
        c_testa_kr.clear()
        c_testa_us.clear()

    sess = get_testa_session_info()
    if sess["phase"] == "CLOSE_GOLDEN":
        st.error(f"### {sess['badge']}  ({sess['time_str']})\n{sess['guide']}  \n💡 상단 **⚡ 30초 자동갱신**을 켜두면 마감 전 양봉 유지 여부를 실시간으로 확인할 수 있습니다.")
    elif sess["phase"] == "MORNING":
        st.warning(f"### {sess['badge']}  ({sess['time_str']})\n{sess['guide']}")
    else:
        st.info(f"### {sess['badge']}  ({sess['time_str']})\n{sess['guide']}")

    # 스캔 조건 + 테스타 2% 자금관리 계산기 바
    with st.container(border=True):
        c1, c2, c3, c4 = st.columns([1.4, 1.1, 1.3, 1.1])
        mkt_pick = c1.radio(
            "스캔 시장",
            ["🇰🇷 국내 거래대금 상위", "🇺🇸 미국 주요 종목"],
            index=0,
            horizontal=True,
            key="testa_mkt",
        )
        min_eok = c2.number_input(
            "최소 거래대금 (억)",
            min_value=30,
            max_value=5000,
            value=int(sess["recommended_min_eok"]),
            step=50,
            disabled=(not mkt_pick.startswith("🇰🇷")),
            help="국내 코스피+코스닥 통합 거래대금 상위 80종목 중 이 기준 이상만 분석",
        )
        acct_man = c3.number_input(
            "내 투자 계좌 금액 (만 원)",
            min_value=100,
            max_value=500000,
            value=1000,
            step=100,
            help="테스타 2% 자금관리 공식에 따라 종목별 손절 거리에 맞는 적정 매수 금액을 자동 계산합니다.",
        )
        risk_budget = c4.number_input(
            "1회 허용 손실 (%)",
            min_value=0.5,
            max_value=5.0,
            value=2.0,
            step=0.5,
            help="테스타 예시: 1,000만 원 계좌에서 2%(20만 원)로 손실을 고정",
        )

    account_krw = float(acct_man) * 10000.0
    max_loss_man = account_krw * (risk_budget / 100.0) / 10000.0
    st.caption(
        f"💰 **자금관리 기준 적용 중**: 계좌 {acct_man:,}만 원 · 1회 최대 손실 **{max_loss_man:,.1f}만 원 ({risk_budget:.1f}%)**  |  "
        f"자동 차단 중: **5일선 위 음봉(함정 ①) · 최근 75일선 종가 이탈(함정 ②) · 75일선 하락 · ETF/스팩/우선주/관리종목**"
    )

    if mkt_pick.startswith("🇰🇷"):
        with st.spinner("국내 코스피·코스닥 실시간 거래대금 상위 80종목의 5·25·75 이평선을 분석하는 중..."):
            sc = c_testa_kr(int(min_eok), 80)
        if not sc.get("ok"):
            st.warning(sc.get("note") or "거래대금 상위 종목을 불러오지 못했습니다.")
            return
        buys = sc["buy_now"]
        waits = sc["pullback_wait"]
        trends = sc["trending"]
        scanned_n = sc["scanned_count"]
    else:
        extra_list = tuple(x.strip() for x in st.session_state.get("extra_txt", "").split(",") if x.strip())
        with st.spinner("미국 주요 종목의 5·25·75 이평선을 분석하는 중..."):
            sc_us = c_testa_us(extra_list)
        buys = sc_us["buy_now"]
        waits = sc_us["pullback_wait"]
        trends = sc_us["trending"]
        scanned_n = sc_us["scanned_count"]
        sc = None

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("스캔한 활성 종목", f"{scanned_n}종목", f"갱신 {now_kst_str()}", delta_color="off")
    k2.metric("🟢 즉시 매수 타점", f"{len(buys)}종목", "5일선 이탈→양봉 재돌파", delta_color="off")
    k3.metric("🟡 눌림 · 양봉 대기", f"{len(waits)}종목", "내일 양봉 돌파 시 진입", delta_color="off")
    k4.metric("🔵 정배열 상승 중", f"{len(trends)}종목", "추격 금지 · 눌림 대기", delta_color="off")

    # ---------------- 1. 즉시 매수 타점 (BUY_NOW) ----------------
    st.markdown("### 🟢 지금 매수 타점 (정배열 + 5일선 이탈 후 양봉 재돌파)")
    if not buys:
        st.info(
            "현재 **5·25·75 정배열 우상향 + 5일선 아래 마감 후 양봉 재돌파** 조건을 모두 충족한 종목이 없습니다.  \n"
            "아래 **🟡 눌림 대기 종목**을 관심목록에 두고 5일선 위로 양봉 마감할 때를 기다리세요."
        )
    else:
        _render_testa_cards(buys[:8], account_krw, float(risk_budget), "buy")

    # ---------------- 2. 눌림 대기 · 양봉 돌파 임박 (PULLBACK_WAIT) ----------------
    st.markdown("### 🟡 눌림 · 양봉 돌파 대기 종목 (곧 매수 타점 임박)")
    st.caption("5·25·75 정배열과 75일선 지지를 유지한 채 5일선 아래에서 쉬거나(또는 5일선 위 음봉 마감 상태), 다음 양봉 돌파를 앞둔 종목입니다.")
    if not waits:
        st.caption("현재 눌림 대기 중인 정배열 거래대금 상위 종목이 없습니다.")
    else:
        w_rows = []
        for x in waits:
            ps = calc_position_size(account_krw, float(risk_budget), x["entry_price"], x["risk_pct"])
            w_rows.append(
                {
                    "종목명": f"{x['market']} {x['name']}",
                    "상태": "음봉→다음양봉대기" if (x["price"] >= x["sma5"] and not x["is_bull_candle"]) else "5일선 아래 눌림",
                    "현재가": fmt_price(x["price"], x["ticker"]),
                    "등락률": f"{x['chg']:+.1f}%",
                    "거래대금": x["val_str"],
                    "돌파 기준(5일선)": fmt_price(x["sma5"], x["ticker"]),
                    "예상 손절(직전저점)": f"{fmt_price(x['stop_price'], x['ticker'])} (-{x['risk_pct']:.1f}%)",
                    "3:1 목표가": f"{fmt_price(x['target_3r'], x['ticker'])} (+{x['target_3r_pct']:.1f}%)",
                    "권장 매수금": f"{ps['buy_amount']/10000:,.0f}만 원" if x["is_kr"] else "-",
                }
            )
        st.dataframe(pd.DataFrame(w_rows), hide_index=True, width="stretch")

        # 빠른 차트 이동 버튼 (상위 8개)
        w_cols = st.columns(min(len(waits), 4))
        for idx_w, x in enumerate(waits[:8]):
            w_cols[idx_w % len(w_cols)].button(
                f"🟡 {x['name']} 차트 보기",
                key=f"go_tw_{x['ticker']}_{idx_w}",
                on_click=jump_to_stock,
                args=(x["name"], x["ticker"]),
                width="stretch",
            )

    # ---------------- 3. 정배열 상승 중 (TRENDING) & 전략 규칙 ----------------
    c_l, c_r = st.columns(2)
    with c_l:
        with st.expander(f"🔵 거래대금 정배열 상승 진행 중 ({len(trends)}종목 · 추격 금지, 눌림 대기)"):
            if trends:
                t_rows = [
                    {
                        "종목명": f"{x['market']} {x['name']}",
                        "현재가": fmt_price(x["price"], x["ticker"]),
                        "등락률": f"{x['chg']:+.1f}%",
                        "거래대금": x["val_str"],
                        "거래량 배수": f"{x['vol_ratio']:.1f}배",
                        "5일선": fmt_price(x["sma5"], x["ticker"]),
                        "25일선 이격": f"{x['dist_ma25']:+.1f}%",
                    }
                    for x in trends
                ]
                st.dataframe(pd.DataFrame(t_rows), hide_index=True, width="stretch")
            else:
                st.caption("해당 종목이 없습니다.")

    with c_r:
        with st.expander("📘 테스타 트리플 이평선(5·25·75) 핵심 규칙 3줄 메모"):
            st.markdown(
                """
1. **왜 사는가?** — 거래대금이 몰린 **5 > 25 > 75 정배열 우상향** 종목이 5일선 아래로 눌렸다가 **양봉 종가**로 5일선을 되찾았기 때문 *(음봉·75일선 이탈은 자동 제외)*.
2. **어디서 파는가?** — 손절은 **눌림 직전 저점** 고정. 익절은 **손익비 3:1** *(앞선 저항대가 아래에 있으면 절반 먼저 정리)* 또는 **추적 손절**(+1R 오르면 손절선을 본전으로 이동 후 신고점마다 상승).
3. **얼마나 사는가?** — `1회 최대 손실금 ÷ 손절폭(%)`으로 매수 금액을 맞춰 어느 종목에서 틀려도 손실 크기를 항상 동일하게 유지.
"""
            )

    # ---------------- 🔔 스마트폰 자동 푸시 알림 설정 & 즉시 테스트 발송 ----------------
    with st.expander("🔔 테스타 매수 타점 스마트폰 자동 알림 (국장 09:30 · 미장 00:00 KST)"):
        st.markdown(
            """
GitHub Actions 클라우드 스케줄러가 **컴퓨터가 꺼져 있어도 평일 매일 2회 자동으로** 거래대금이 몰린 정배열 매수 타점을 스캔해 스마트폰(`NTFY_TOPIC`)으로 푸시 알림을 보냅니다!
- **🇰🇷 국장 알림 — 평일 오전 09:30 KST**: 국내 정규장 개장(09:00) 후 초반 추세·거래대금이 잡힌 시점에 국내 상위 80종목 스캔 발송
- **🇺🇸 미장 알림 — 평일 밤 24:00 (화–토 00:00 KST)**: 미국 정규장 개장 후 추세가 확인된 시점에 미국 주요 종목 실시간 스캔 발송 *(겨울철 개장 30분 후 · 서머타임 개장 1시간 30분 후)*
"""
        )
        if sc is not None:
            alert_title, alert_body = format_testa_alert_text(
                sc, account_krw=account_krw, risk_budget_pct=float(risk_budget), is_us=False
            )
        else:
            alert_title, alert_body = format_testa_alert_text(
                sc_us, account_krw=account_krw, risk_budget_pct=float(risk_budget), is_us=True
            )

        ch_pick = st.radio(
            "테스트 알림 채널",
            ["📱 ntfy.sh 푸시", "💬 Discord 웹훅", "✈️ Telegram 봇"],
            horizontal=True,
            key="testa_alert_ch",
        )
        if ch_pick.startswith("📱"):
            ntfy_topic = st.text_input(
                "ntfy 토픽 이름 (GitHub Secret에 이미 자동 등록되어 있습니다)",
                placeholder="테스트 발송 시 본인 ntfy 토픽 이름 입력",
                key="testa_ntfy_topic",
            )
            if st.button("📨 지금 내 폰으로 테스타 타점 테스트 알림 보내기", type="primary", key="btn_testa_ntfy"):
                ok, msg = send_push_notification("ntfy", alert_title, alert_body, ntfy_topic=ntfy_topic)
                (st.success if ok else st.error)(msg)
        elif ch_pick.startswith("💬"):
            dc_wh = st.text_input("Discord Webhook URL", type="password", key="testa_dc_wh")
            if st.button("📨 지금 Discord로 테스트 알림 보내기", type="primary", key="btn_testa_dc"):
                ok, msg = send_push_notification("discord", alert_title, alert_body, discord_webhook=dc_wh)
                (st.success if ok else st.error)(msg)
        else:
            tc1, tc2 = st.columns(2)
            tg_tok = tc1.text_input("Telegram Bot Token", type="password", key="testa_tg_tok")
            tg_cid = tc2.text_input("Telegram Chat ID", key="testa_tg_cid")
            if st.button("📨 지금 Telegram으로 테스트 알림 보내기", type="primary", key="btn_testa_tg"):
                ok, msg = send_push_notification(
                    "telegram", alert_title, alert_body, telegram_token=tg_tok, telegram_chat_id=tg_cid
                )
                (st.success if ok else st.error)(msg)

        st.code(f"{alert_title}\n\n{alert_body}", language="text")


# ============================ 화면 2: 시장 분위기 ============================
def render_macro():
    h1, h2 = st.columns([3.5, 1])
    h1.subheader("전체 시장 분위기 & 경제 지표 전망")
    h1.caption("실제 발표된 미국 주요 경제 지표(연준 공식 데이터)와 발표 이후 금융시장의 실제 반응, 향후 전망 및 실전 대응 전략을 정리합니다.")
    if h2.button("시장 지표 새로고침", type="primary", width="stretch"):
        c_macro.clear()
        c_macro_detail.clear()
        c_fred_releases.clear()
        c_macro_news.clear()

    with st.spinner("경제 지표와 최신 시장 반응을 분석하는 중..."):
        m = c_macro_detail()
        releases = c_fred_releases()
        brief = build_post_release_brief(m["by_name"], m.get("reaction", {}), releases, m["score"])

    w_title, w_level, w_outlook, w_cash = m["weather"]
    banner_fn = {"success": st.success, "warning": st.warning, "error": st.error, "info": st.info}[w_level]
    banner_fn(
        f"### {w_title}  (시장 건강 점수: {m['score']:+d}점)\n"
        f"{w_outlook}\n\n"
        f"**추천 현금 · 주식 비중**: {w_cash}"
    )

    # 1. 실제 발표된 최근 주요 경제 지표 (미국 연준 FRED 공식 수치)
    st.markdown("### 📊 최근 실제 발표된 주요 경제 지표")
    if releases:
        r_cols = st.columns(len(releases))
        for col, r in zip(r_cols, releases):
            with col.container(border=True):
                st.caption(f"{r['name']} ({r['date']} 기준)")
                st.markdown(f"### {r['val_str']}")
                st.caption(r["delta_str"])
                st.markdown(f"**{r['status']}**")
    else:
        st.caption("공식 경제 지표 데이터를 일시적으로 불러오지 못했습니다. 아래 실시간 채권·증시 지표로 분석합니다.")

    # 2. 지표 발표 이후 현재 시장 상황 분석
    st.markdown("### 🔍 지표 발표 이후 현재 시장 상황 분석")
    with st.container(border=True):
        for line in brief["post_analysis"]:
            st.markdown(f"- {line}")
        for cp in m["checkpoints"]:
            st.markdown(f"- {cp}")
        st.caption(f"기준 시각: {m['updated_at']} · 발표된 경제 지표와 이후 채권금리·증시·자금 이동·환율의 실제 움직임을 결합해 분석")

    # 3. 이후 전망 (단기 / 중기 + 반전 체크포인트)
    st.markdown("### 🔭 이후 시장 전망 & 분위기 반전 체크포인트")
    o1, o2 = st.columns(2)
    with o1.container(border=True):
        st.markdown("#### 단기 전망 (향후 1 ~ 2주)")
        st.markdown(brief["short_outlook"])
        st.markdown("#### 중기 전망 (향후 1 ~ 3개월)")
        st.markdown(brief["mid_outlook"])
    with o2.container(border=True):
        st.markdown("#### ✅ 시장 분위기가 좋아지려면 확인할 신호")
        st.caption("아래 조건들이 하나씩 충족될수록 주식 비중을 다시 늘리기 좋은 환경으로 바뀝니다.")
        for ck in brief["checkpoints_turn"]:
            st.markdown(f"- {ck}")

    # 4. 현재 시장 맞춤 실전 대응 전략 (4카드)
    st.markdown("### 🛡️ 현재 시장 맞춤 실전 대응 전략")
    pb_cols = st.columns(4)
    for col, (title, headline, desc) in zip(pb_cols, brief["playbook"]):
        with col.container(border=True):
            st.markdown(f"**{title}**")
            st.markdown(f"##### {headline}")
            st.caption(desc)

    # 5. 한눈에 보는 핵심 시장 지표 10선
    st.markdown("### 📈 한눈에 보는 핵심 시장 지표")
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
                help="20일 평균선 위(양호)" if it["above_ma20"] else "20일 평균선 아래(약세)",
            )

    # 6. 주요 경제 지표 발표 시 주가 영향 가이드 + 글로벌 뉴스
    col_l, col_r = st.columns([1.3, 1])
    with col_l:
        st.markdown("### 📅 주요 경제 지표 발표 시 주가 영향 가이드")
        st.caption("미국 물가·금리·고용 발표 전후에는 주가가 크게 흔들릴 수 있으니 무리한 진입을 피하세요.")
        st.dataframe(pd.DataFrame(m["events"]), hide_index=True, width="stretch")

    with col_r:
        st.markdown("### 📰 글로벌 시장 주요 뉴스")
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


# ============================ 화면 3: 유망 테마 ============================
def render_themes():
    h1, h2 = st.columns([3.5, 1])
    h1.subheader("국내 · 해외 유망 테마 & 사이클")
    h1.caption("국내 8개 · 해외 7개 핵심 테마의 상승 흐름과 최근 수익률을 비교해, 지금 돈이 몰리는 테마와 대장주를 찾아줍니다.")
    if h2.button("테마 다시 분석", type="primary", width="stretch"):
        c_macro.clear()
        c_scan.clear()

    macro = c_macro()
    results, themes, scanned_at = _run_cached_scan(macro)
    if not themes:
        st.error("테마 데이터를 불러오지 못했습니다.")
        return

    st.markdown("### 지금 자금이 몰리는 유망 테마 TOP 6")
    top_themes = themes[:6]
    for i in range(0, len(top_themes), 3):
        cols = st.columns(3)
        for col, th in zip(cols, top_themes[i: i + 3]):
            with col.container(border=True):
                st.markdown(f"#### {th['market']} {th['theme']}")
                st.markdown(f"**{th['cycle_label']}**")
                m1, m2, m3 = st.columns(3)
                m1.metric("20일 평균", f"{th['avg_r20']:+.1f}%")
                m2.metric("상승 종목", f"{th['s2']}/{th['count']}개")
                m3.metric("매수 신호", f"{th['n_buy']}종목")
                st.caption(th["cycle_guide"])
                st.markdown("**테마 대표 · 추천 종목**")
                for st_item in th["leaders"]:
                    badge = "🟢" if st_item["tier"] == "BUY" else ("🔵" if st_item["tier"] == "WATCH" else "•")
                    st.button(
                        f"{badge} {st_item['name']} ({st_item['ret20']:+.1f}% · {st_item['stage_label'].split(':')[0]})",
                        key=f"th_{th['market']}_{th['theme']}_{st_item['ticker']}",
                        on_click=jump_to_stock,
                        args=(st_item["name"], st_item["ticker"]),
                        width="stretch",
                    )

    st.markdown("### 전체 테마 최근 20일 수익률 비교")
    bg = "#0d1117" if dark_mode else "#ffffff"
    text_c = "#e6edf3" if dark_mode else "#191f28"
    tick_c = "#8b949e" if dark_mode else "#6b7684"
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
            textfont=dict(color=text_c),
        )
    )
    fig.update_xaxes(fixedrange=True, tickfont=dict(color=tick_c), gridcolor="rgba(255,255,255,0.06)" if dark_mode else "rgba(0,0,0,0.06)")
    fig.update_yaxes(fixedrange=True, tickfont=dict(color=text_c))
    fig.update_layout(
        height=max(360, len(themes) * 28),
        plot_bgcolor=bg,
        paper_bgcolor=bg,
        font=dict(color=text_c),
        title="테마별 최근 20일 평균 수익률 (%)",
        xaxis_title="20일 평균 수익률 (%)",
        dragmode=False,
        margin=dict(l=10, r=45, t=40, b=10),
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
                "추세 분포(바닥/상승/고점/하락)": f"{t['s1']} / {t['s2']} / {t['s3']} / {t['s4']}",
                "매수 신호": f"{t['n_buy']}종목",
                "대표 종목": ", ".join(x["name"] for x in t["leaders"]),
            }
            for t in themes
        ]
    )
    st.dataframe(tbl, hide_index=True, width="stretch")

    st.markdown("### 테마별 소속 종목 자세히 보기")
    th_labels = [f"{t['market']} {t['theme']} — {t['cycle_label']}" for t in themes]
    sel_i = st.selectbox("테마 선택", range(len(themes)), format_func=lambda idx: th_labels[idx])
    sel_th = themes[sel_i]
    st.caption(f"{sel_th['cycle_guide']}  (갱신: {scanned_at})")

    st_rows = [
        {
            "종목": x["name"],
            "티커": x["ticker"],
            "현재가": fmt_price(x["price"], x["ticker"]),
            "등락률": f"{x['chg']:+.1f}%",
            "20일 수익": f"{x['ret20']:+.1f}%",
            "주가 추세": x["stage_label"],
            "추천 구분": {"BUY": f"매수({x['n_buy']})", "WATCH": "관심", "SHORT": "📉 숏(하락)", "NONE": "관망"}[x["tier"]],
            "매수 신호 트레이더": x["buy_strats"],
            "참고 손절가": fmt_price(x["stop_ref"], x["ticker"]),
        }
        for x in sel_th["stocks"]
    ]
    st.dataframe(pd.DataFrame(st_rows), hide_index=True, width="stretch")

    btn_cols = st.columns(min(len(sel_th["stocks"]), 4))
    for idx, x in enumerate(sel_th["stocks"]):
        btn_cols[idx % len(btn_cols)].button(
            f"{x['name']} 분석",
            key=f"th_detail_{sel_th['theme']}_{x['ticker']}",
            on_click=jump_to_stock,
            args=(x["name"], x["ticker"]),
            width="stretch",
        )


# ============================ 화면 4: 종목 상세 분석 ============================
def render_stock_detail():
    # ---------------- 상단 검색창 (기본 비어 있음 + 검색 버튼 + 아래 주요 종목 선택) ----------------
    st.markdown("### 🔍 종목 검색")
    with st.form("stock_search_form", clear_on_submit=False, border=False):
        sc1, sc2 = st.columns([4.2, 1.0])
        typed = sc1.text_input(
            "종목명 / 코드 / 티커 직접 입력",
            placeholder="종목명, 6자리 코드 또는 미국 티커 입력 (예: 삼성전자, 005380, TSLA, SOXL, SQQQ)",
            label_visibility="collapsed",
            key="search_box_input",
        )
        submitted = sc2.form_submit_button("🔍 검색", type="primary", width="stretch")
    if submitted and typed.strip():
        st.session_state["active_query"] = typed.strip()
        c_load.clear()
        c_load_tf.clear()

    active_q = st.session_state.get("active_query", "").strip()

    # 검색창 아래: 주요 종목 목록 (종목 미선택 시 기본 펼침, 선택 후에는 클릭해 펼치기)
    def _pick_from_dropdown():
        val = st.session_state.get("quick_drop", "선택하세요")
        if val != "선택하세요":
            nm = val.split(" · ", 1)[1]
            tk_found = KR_STOCKS.get(nm) or US_STOCKS.get(nm) or nm
            st.session_state["active_query"] = tk_found
            c_load.clear()
            c_load_tf.clear()

    with st.expander("📋 주요 종목 · ETF 목록 보기 (클릭해서 바로 선택)", expanded=(not active_q)):
        st.selectbox(
            "전체 주요 종목에서 선택",
            QUICK_OPTS,
            index=0,
            key="quick_drop",
            on_change=_pick_from_dropdown,
        )
        t_kr, t_us, t_etf = st.tabs(["🇰🇷 국내 주요 종목", "🇺🇸 미국 주요 종목", "📊 지수 · 인버스 ETF"])
        with t_kr:
            kr_popular = [k for k in KR_STOCKS if theme_of(KR_STOCKS[k]) != "국내 지수 · 인버스 ETF"][:16]
            cols = st.columns(4)
            for idx, nm in enumerate(kr_popular):
                cols[idx % 4].button(
                    nm,
                    key=f"qp_kr_{KR_STOCKS[nm]}",
                    on_click=jump_to_stock,
                    args=(nm, KR_STOCKS[nm]),
                    width="stretch",
                )
        with t_us:
            us_popular = [k for k in US_STOCKS if theme_of(US_STOCKS[k]) != "미국 지수 · 숏/인버스 ETF"][:16]
            cols = st.columns(4)
            for idx, nm in enumerate(us_popular):
                cols[idx % 4].button(
                    nm,
                    key=f"qp_us_{US_STOCKS[nm]}",
                    on_click=jump_to_stock,
                    args=(nm, US_STOCKS[nm]),
                    width="stretch",
                )
        with t_etf:
            etf_items = list(KR_THEMES["국내 지수 · 인버스 ETF"].items()) + list(US_THEMES["미국 지수 · 숏/인버스 ETF"].items())
            cols = st.columns(4)
            for idx, (nm, tk_e) in enumerate(etf_items):
                cols[idx % 4].button(
                    nm,
                    key=f"qp_etf_{tk_e}",
                    on_click=jump_to_stock,
                    args=(nm, tk_e),
                    width="stretch",
                )

    if not active_q:
        st.info("위 검색창에 종목명·티커를 입력하고 엔터 또는 **🔍 검색** 버튼을 누르거나, 위 **주요 종목 · ETF 목록**에서 종목을 선택해 주세요.")
        return

    ticker = c_resolve(active_q)
    if not ticker:
        st.error(f"'{active_q}' 종목을 찾지 못했습니다. 정확한 종목명·6자리 코드 또는 미국 티커를 입력해 주세요.")
        return

    with st.spinner(f"'{active_q}' 실시간 시세와 전략 신호를 불러오는 중..."):
        raw = c_load(ticker, period)
    if raw.empty or len(raw) < 60:
        st.error(f"'{active_q}' ({ticker}) 시세 데이터를 불러오지 못했습니다. 종목코드 또는 티커를 확인해 주세요.")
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

    h1, h2 = st.columns([3, 1.2])
    h1.subheader(f"{name}  ({ticker})  ·  {th_name}")
    src_lbl = "국내 실시간 반영" if kr else "미국 실시간 (프리·정규·애프터)"
    h1.caption(f"{src_lbl} · 마지막 일봉: {d.index[-1].strftime('%Y-%m-%d')} · 갱신 {now_kst_str()} KST")
    h2.metric("현재가", fmt_price(last["Close"], ticker), f"{chg:+.2f}%")

    v_title, v_level, v_desc = sig["verdict"]
    banner_fn = {"success": st.success, "warning": st.warning, "error": st.error, "info": st.info}[v_level]
    banner_fn(f"### {v_title}\n{v_desc}")

    hz = sig["horizon"]
    with st.container(border=True):
        st.markdown(f"#### 추천 투자 기간 · {hz['tag']}")
        st.markdown(hz["reason"])
        st.caption(f"현재 시장 분위기 반영: {sig['macro_summary']}")

    # ---------------- 차트 (분봉 1/5/15/30/60분 + 일봉 + 주봉 & 5가지 차트 뷰) ----------------
    st.markdown("### 주가 차트")

    tf_c1, tf_c2, tf_c3, tf_c4 = st.columns([1.2, 1.8, 1.5, 0.9])
    tf_group = tf_c1.radio("주기", ["분봉", "일봉", "주봉"], index=1, horizontal=True, label_visibility="collapsed", key="tf_group")

    if tf_group == "분봉":
        min_lbl = tf_c2.radio("분봉 단위", list(INTRADAY_OPTS.keys()), index=1, horizontal=True, label_visibility="collapsed", key="min_unit")
    elif tf_group == "일봉":
        range_lbl = tf_c2.radio("일봉 기간", list(DAILY_RANGES.keys()), index=2, horizontal=True, label_visibility="collapsed", key="daily_range")
    else:
        wk_lbl = tf_c2.radio("주봉 기간", list(WEEKLY_RANGES.keys()), index=1, horizontal=True, label_visibility="collapsed", key="wk_range")

    chart_view = tf_c3.selectbox("차트 뷰", CHART_VIEWS, index=0, label_visibility="collapsed", key="chart_view")
    allow_zoom = tf_c4.toggle("확대/이동", value=False, key="chart_zoom", help="모바일에서 스크롤할 때 실수로 확대되지 않도록 기본 잠금 상태입니다.")

    def _default_idx():
        for i, c in enumerate(sig["cards"]):
            if c["status"] == "BUY_NOW":
                return i
        return max(range(len(sig["cards"])), key=lambda i: sig["cards"][i]["metrics"]["총수익률(%)"])

    keys = [c["key"] for c in sig["cards"]]
    label_map = {c["key"]: f"{c['title']} · {c['trader']} ({STATUS_BADGE[c['status']]})" for c in sig["cards"]}
    sup, res = sig["nearest_sup"], sig["nearest_res"]

    if tf_group == "일봉":
        ch_l, ch_r = st.columns([1.3, 1.5])
        sel_key = ch_l.selectbox("차트에 매수(▲)·매도(▼) 표시할 전략", keys, index=_default_idx(), format_func=lambda k: label_map[k])
        plan_opts = ["지지/저항선", "단기 타점선", "스윙 타점선", "중장기 타점선"]
        rec_key_idx = {"short": 1, "swing": 2, "long": 3}.get(sig["rec_plan"]["key"], 2)
        plan_pick = ch_r.radio("차트 가격 안내선", plan_opts, index=rec_key_idx, horizontal=True)
        plan_overlay = None if plan_pick == "지지/저항선" else sig["plans"][plan_opts.index(plan_pick) - 1]
        sel_card = next(c for c in sig["cards"] if c["key"] == sel_key)

        max_bars = min(DAILY_RANGES[range_lbl], len(d))
        view = d.tail(max_bars)
        offset = len(d) - len(view)
        stage_slice = sig["stage_df"]["stage"].iloc[offset:]
        period_tag = f"일봉 · {range_lbl}"
        fig = build_chart(
            view=view, tk=ticker, chart_view=chart_view, intraday=False, dark=dark_mode,
            stage_slice=stage_slice, trades=sel_card["trades"], offset=offset,
            sup=sup, res=res, show_bg=show_bg, plan_overlay=plan_overlay, allow_zoom=allow_zoom,
        )
    elif tf_group == "주봉":
        sel_card = sig["cards"][_default_idx()]
        with st.spinner("주봉 데이터 불러오는 중..."):
            raw_wk = c_load_tf(ticker, "1wk", "5y")
        if raw_wk.empty or len(raw_wk) < 10:
            st.warning("주봉 데이터를 불러올 수 없습니다.")
            view = d.tail(130)
            fig = build_chart(view=view, tk=ticker, chart_view=chart_view, intraday=False, dark=dark_mode, allow_zoom=allow_zoom)
        else:
            d_wk = add_indicators(raw_wk, intraday=False)
            view = d_wk.tail(min(WEEKLY_RANGES[wk_lbl], len(d_wk)))
            fig = build_chart(view=view, tk=ticker, chart_view=chart_view, intraday=False, dark=dark_mode, show_bg=False, allow_zoom=allow_zoom)
        period_tag = f"주봉 · {wk_lbl}"
    else:
        sel_card = sig["cards"][_default_idx()]
        iv_code, iv_per = INTRADAY_OPTS[min_lbl]
        span_opts = {"당일": 1, "최근 2일": 2, "최근 5일": 5, "전체": 99}
        span_lbl = st.radio("분봉 표시 범위", list(span_opts.keys()), index=1, horizontal=True, key="min_span")
        with st.spinner(f"{min_lbl}봉 데이터 불러오는 중..."):
            raw_m = c_load_tf(ticker, iv_code, iv_per)
        if raw_m.empty or len(raw_m) < 5:
            st.warning(f"{min_lbl}봉 데이터를 불러올 수 없습니다. 일봉으로 확인해 주세요.")
            view = d.tail(65)
            fig = build_chart(view=view, tk=ticker, chart_view=chart_view, intraday=False, dark=dark_mode, allow_zoom=allow_zoom)
        else:
            d_m = add_indicators(raw_m, intraday=True)
            days_want = span_opts[span_lbl]
            uniq_days = sorted(set(d_m.index.date))
            keep_days = set(uniq_days[-days_want:]) if days_want < 99 else set(uniq_days)
            view = d_m[[ts.date() in keep_days for ts in d_m.index]]
            if len(view) < 5:
                view = d_m.tail(min(120, len(d_m)))
            fig = build_chart(view=view, tk=ticker, chart_view=chart_view, intraday=True, dark=dark_mode, show_bg=False, allow_zoom=allow_zoom)
        period_tag = f"{min_lbl}봉 · {span_lbl} (평균 매입가 VWAP · 단기선)"

    p_start = float(view["Close"].iloc[0])
    p_end = float(view["Close"].iloc[-1])
    p_diff = p_end - p_start
    p_ret = (p_end / p_start - 1) * 100
    diff_str = f"{p_diff:+,.0f}원" if kr else f"{p_diff:+,.2f}$"
    ret_color = UP if p_ret >= 0 else DOWN
    sub_c = "#8b949e" if dark_mode else "#6b7684"
    st.markdown(
        f"<div style='font-size:0.92rem; margin-bottom:0.2rem;'>"
        f"<b>{period_tag}</b> · "
        f"<span style='color:{ret_color}; font-weight:700;'>{p_ret:+.2f}% ({diff_str})</span>"
        f" · <span style='color:{sub_c}; font-size:0.84rem;'>{chart_view} · 확대 잠금 {'해제' if allow_zoom else '켜짐'}</span>"
        f"</div>",
        unsafe_allow_html=True,
    )

    chart_cfg = (
        {"displayModeBar": True, "scrollZoom": True, "responsive": True}
        if allow_zoom
        else {"displayModeBar": False, "scrollZoom": False, "doubleClick": False, "responsive": True}
    )
    st.plotly_chart(fig, key="main_chart", config=chart_cfg)

    # ---------------- 핵심 4지표 + 투자 기간별 매수/매도 가격 가이드 ----------------
    c1, c2, c3, c4 = st.columns(4)
    stg = sig["stage"]
    stg_title, stg_guide, _ = STAGE_INFO[stg]
    c1.metric("일봉 주가 추세", stg_title.split(" (")[0])
    c1.caption(stg_guide)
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

    # ---------------- 52주 저점 위치 & 투자자 매수 분포 (발바닥 · 무릎 · 허리 · 어깨 · 머리) ----------------
    m52 = analyze_52w_and_distribution(d)
    if m52:
        st.markdown("### 🎯 52주 가격 위치 & 투자자 매수 분포 (발바닥 ~ 머리)")
        st.caption(
            "최근 1년(52주) 최저·최고가 대비 현재 위치와 가격대별 거래량(Volume Profile) 기반 투자자 매수 분포를 보여줍니다. (멘토리 전략 기준)"
        )
        m52_l, m52_r = st.columns([1.15, 1.0])
        with m52_l.container(border=True):
            st.markdown(f"##### 📊 1년 가격대별 추정 투자자 매수 분포 · **{m52['zone_label']}**")
            dist_fig = build_investor_dist_chart(m52, ticker, dark=dark_mode)
            st.plotly_chart(dist_fig, key="investor_dist_chart", config={"displayModeBar": False, "scrollZoom": False})
            st.caption(
                "🟩 발바닥·무릎(저점권) · 🟨 허리(중간) · 🟧🟥 어깨·머리(고점권)  \n"
                "※ 최근 1년 시장 전체의 가격대별 거래량을 가중해 산출한 객관적 추정 매수 분포입니다."
            )

        with m52_r.container(border=True):
            st.markdown(f"#### {m52['mentory_badge']}")
            st.markdown(f"**{m52['zone_label']}** — {m52['zone_desc']}")
            st.progress(int(min(max(round(m52["pos_52w_pct"]), 0), 100)))
            st.caption(f"52주 범위 내 현재 위치: **{m52['pos_52w_pct']:.1f}%** (0% = 52주 최저 · 100% = 52주 최고)")

            mm1, mm2 = st.columns(2)
            mm1.metric("52주 최저가", fmt_price(m52["low_52w"], ticker), f"저점 대비 {m52['from_low_pct']:+.1f}% ({m52['low_date']})", delta_color="off")
            mm2.metric("52주 최고가", fmt_price(m52["high_52w"], ticker), f"고점 대비 {m52['from_high_pct']:+.1f}% ({m52['high_date']})", delta_color="off")
            mm3, mm4 = st.columns(2)
            mm3.metric("추정 수익 / 손실 투자자", f"수익 {m52['profit_holder_pct']:.0f}%", f"손실(대기 매물) {m52['loss_holder_pct']:.0f}%", delta_color="off")
            mm4.metric("1년 추정 평균단가", fmt_price(m52["avg_cost_1y"], ticker), f"현재가 대비 {m52['avg_cost_gap_pct']:+.1f}%", delta_color="off")

            st.info(m52["mentory_action"])
            st.caption(
                f"• 무릎 상단 기준 분할매수 참고선: **{fmt_price(m52['knee_upper'], ticker)} 이하**  \n"
                f"• 최대 거래 매물대(가장 많이 거래된 가격): **{fmt_price(m52['poc_price'], ticker)}** (1년 거래의 {m52['poc_pct']:.1f}%)"
            )
            with st.expander("💰 멘토리 원금 회수 분할 매도 5단계 참고표 (+20%씩 회수 → 원금 0원화)"):
                hs_df = pd.DataFrame(
                    [
                        {
                            "단계": s["단계"],
                            "참고 매도가 (현재가 기준)": fmt_price(s["목표가"], ticker),
                            "누적 원금 회수율": s["누적 원금 회수율"],
                        }
                        for s in m52["harvest_steps"]
                    ]
                )
                st.dataframe(hs_df, hide_index=True, width="stretch")

    st.markdown("### 투자 기간별 매수 · 매도 가격 가이드")
    p_cols = st.columns(3)
    for col, pl in zip(p_cols, sig["plans"]):
        with col.container(border=True):
            st.markdown(f"#### {pl['title']}  `{pl['period']}`")
            st.markdown(f"**{pl['fit']}**")
            st.markdown(
                f"- **매수 추천가**: **{fmt_price(pl['buy_price'], ticker)}** ({pl['buy_dist_pct']:+.1f}%)  \n"
                f"  *{pl['buy_note']}*\n"
                f"- **목표 매도가**: **{fmt_price(pl['target_price'], ticker)}** (**{pl['target_pct']:+.1f}%**)  \n"
                f"  *{pl['target_note']}*\n"
                f"- **손절 기준가**: **{fmt_price(pl['stop_price'], ticker)}** (**{pl['stop_pct']:.1f}%**)  \n"
                f"  *{pl['stop_note']}*"
            )
            st.caption(f"손실 대비 수익 비율(손익비): **{pl['rr']:.1f} : 1**")

    # ---------------- 대표 투자 전략 10선 (트레이더별 매수/매도 신호) ----------------
    n_buy = sum(1 for c in sig["cards"] if c["status"] == "BUY_NOW")
    n_hold = sum(1 for c in sig["cards"] if c["status"] == "HOLD")
    n_sell = sum(1 for c in sig["cards"] if c["status"] == "SELL_NOW")
    st.markdown(f"### 대표 투자 전략 10선 · 매수/매도 신호 *(매수 {n_buy} · 보유 {n_hold} · 매도 {n_sell})*")
    rows = []
    for card in sig["cards"]:
        m = card["metrics"]
        rows.append(
            {
                "전략명": card["title"],
                "트레이더": card["trader"],
                "투자 스타일": card["style"],
                "현재 신호": STATUS_BADGE[card["status"]],
                "매수 기준가": card["buy_target"],
                "매도·손절가": card["sell_target"],
                "매매 조건 설명": card["action_guide"],
                "과거 승률": f"{m['승률(%)']:.0f}% ({m['거래수']}회)" if m["거래수"] else "-",
                "평균 수익/회": f"{m['기대값(%)']:+.2f}%" if m["거래수"] else "-",
                "기간 수익률": f"{m['총수익률(%)']:+.1f}%" if m["거래수"] else "-",
            }
        )
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")

    # ---------------- 넓은 범위 멀티 사이클 & 디테일 차트 분석 ----------------
    st.markdown("### 🔄 넓은 범위 멀티 사이클 & 디테일 차트 분석")
    raw_wk_bg = c_load_tf(ticker, "1wk", "5y")
    d_wk_bg = add_indicators(raw_wk_bg, intraday=False) if (raw_wk_bg is not None and len(raw_wk_bg) >= 40) else None
    det = analyze_wide_cycle_and_chart(d, d_wk_bg, kr=kr)

    mc1, mc2, mc3 = st.columns(3)
    with mc1.container(border=True):
        st.caption("📅 큰 흐름 (주봉 · 3~5년 장기)")
        st.markdown(f"**{det['wk_summary']}**")
    with mc2.container(border=True):
        st.caption("📊 중기 흐름 (일봉 · 1~2년)")
        st.markdown(f"**{det['d_summary']}**")
    with mc3.container(border=True):
        st.caption("⚡ 단기 흐름 (최근 1개월)")
        st.markdown(f"**{det['st_summary']}**")
    st.info(det["multi_verdict"])

    dt_l, dt_r = st.columns([1.15, 1.0])
    with dt_l.container(border=True):
        st.markdown("##### 📐 이동평균선 위치 & 이격도")
        if det["ma_rows"]:
            ma_df = pd.DataFrame(
                [
                    {
                        "이동평균선": r["이동평균선"],
                        "기준 가격": fmt_price(r["가격"], ticker),
                        "현재가 거리": f"{r['현재가 거리(%)']:+.1f}%",
                        "상태": r["위치"],
                    }
                    for r in det["ma_rows"]
                ]
            )
            st.dataframe(ma_df, hide_index=True, width="stretch")
        st.caption(det["ma_note"])

    with dt_r.container(border=True):
        st.markdown("##### 🔬 거래량 에너지 · 차트 패턴 진단")
        st.markdown(f"- **거래량 에너지**: {det['vol_energy']}")
        st.markdown(f"- **변동성 수축(VCP)**: {det['vcp_text']}")
        tt = det["tt"]
        if tt.get("checks"):
            st.markdown(f"- **강세 정배열 조건**: **{tt['passed']}/7 충족** {'(주도주 형태)' if tt['ok'] else ''}")
        wy_info = det["wy"]
        if wy_info.get("explain"):
            st.markdown(f"- **매집·분산 해석**: {wy_info['explain']}")
        if det["setups"] or det["wy_events"]:
            tags = det["setups"] + [f"📌 {e}" for e in det["wy_events"]]
            st.markdown("- **최근 감지 신호**: " + " · ".join(tags))
        else:
            st.caption("최근 봉에서 특이한 단기 캔들·돌파 패턴은 없습니다.")

    col_a, col_b = st.columns(2)
    with col_a:
        with st.expander(f"선택 전략('{sel_card['title']} · {sel_card['trader']}') 과거 매매 기록 ({len(sel_card['trades'])}건)"):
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
                st.caption("선택한 기간에 발생한 매매 기록이 없습니다.")

    with col_b:
        with st.expander("주요 증시 지수 한눈에 보기"):
            mk = c_market()
            if mk:
                mcols = st.columns(3)
                for idx, m in enumerate(mk):
                    trend_txt = "20일 평균선 위(양호)" if m["above_ma20"] else "20일 평균선 아래(약세)"
                    mcols[idx % 3].metric(
                        m["name"],
                        f"{m['last']:,.1f}",
                        f"{m['chg']:+.2f}%",
                        delta_color="inverse" if m["name"].startswith("VIX") else "normal",
                        help=trend_txt,
                    )

    # ---------------- 제일 하단: 컴팩트 기업 재무 요약 & 전망 ----------------
    fund = c_fundamentals(ticker, int(macro["score"]))
    if fund.get("ok"):
        st.markdown(f"#### 💰 기업 재무 요약 · {fund['grade']}")
        with st.container(border=True):
            fm_cols = st.columns(4)
            for idx, (lbl, val) in enumerate(fund["metrics"]):
                fm_cols[idx % 4].metric(lbl, val)
            fi_l, fi_r = st.columns(2)
            with fi_l:
                st.markdown("**🔎 재무제표로 알 수 있는 현재 체력**")
                for ln in fund["insights"]:
                    st.markdown(f"- {ln}")
            with fi_r:
                st.markdown("**🔭 재무 흐름으로 예상해볼 수 있는 점**")
                for ln in fund["expectations"]:
                    st.markdown(f"- {ln}")
            st.caption("출처: Yahoo Finance 최신 공시 재무 요약 (참고용 · 분기 실적 발표에 따라 변동될 수 있음)")
    elif fund.get("note"):
        st.caption(f"💰 재무 요약: {fund['note']}")

    with st.expander("초보자를 위한 주가 4단계 추세 쉽게 보기"):
        st.markdown(
            """
- **1단계 (바닥 다지기)**: 하락을 멈추고 옆으로 쉬는 구간 — 150일 평균선을 위로 뚫기 전까지는 기다립니다.
- **2단계 (상승 추세)**: 150일 평균선 위로 올라타며 오르는 구간 — **매수·보유에 가장 유리한 시기**입니다.
- **3단계 (고점권 주의)**: 오르는 힘이 약해져 흔들리는 구간 — 새로 사기보다 수익을 지키는 데 집중합니다.
- **4단계 (하락 추세)**: 150일 평균선 아래로 내려가는 구간 — **쉬는 구간(현금 보유)** 입니다.
"""
        )


def _render_active_page():
    if st.session_state["page"] != page:
        st.rerun(scope="app")
    if page == "오늘의 추천 종목":
        render_recommender()
    elif page == "테스타 이평선 매매":
        render_testa_ma()
    elif page == "시장 분위기":
        render_macro()
    elif page == "유망 테마":
        render_themes()
    else:
        render_stock_detail()


if live_auto:
    st.fragment(_render_active_page, run_every=30)()
else:
    _render_active_page()
