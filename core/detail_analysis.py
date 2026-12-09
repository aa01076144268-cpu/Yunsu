"""넓은 범위(주봉·일봉·단기) 멀티 사이클 분석 및 디테일 차트 패턴·에너지 진단 모듈."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .cycles import STAGE_INFO, market_regime, weinstein_stage, wyckoff_analysis
from .patterns import (CANDLE_LABELS, breakout_signals, candle_patterns,
                       current_setups, detect_vcp, trend_template)


def _stage_duration(stage_series: pd.Series) -> int:
    v = stage_series.to_numpy()
    if len(v) == 0:
        return 0
    cur = v[-1]
    cnt = 0
    for x in v[::-1]:
        if x == cur:
            cnt += 1
        else:
            break
    return cnt


def analyze_wide_cycle_and_chart(
    df_daily: pd.DataFrame,
    df_weekly: pd.DataFrame | None,
    kr: bool,
) -> dict:
    """주봉(장기 3~5년) + 일봉(중기 1~2년) + 단기(1개월) 멀티 사이클과 디테일 차트 진단."""
    last = df_daily.iloc[-1]
    close = float(last["Close"])

    # ---------------- 1. 큰 흐름: 주봉 (3~5년 장기 사이클) ----------------
    wk_stage = 0
    wk_dur = 0
    wk_pos_pct = np.nan
    wk_ma30 = np.nan
    wk_summary = "주봉 데이터 부족"
    if df_weekly is not None and len(df_weekly) >= 40:
        wk_st_df = weinstein_stage(df_weekly, ma_len=30, slope_bars=4)
        wk_stage = int(wk_st_df["stage"].iloc[-1])
        wk_dur = _stage_duration(wk_st_df["stage"])
        wk_ma30 = float(wk_st_df["ma"].iloc[-1]) if pd.notna(wk_st_df["ma"].iloc[-1]) else np.nan
        tail_3y = df_weekly.tail(156)  # 약 3년
        hi3 = float(tail_3y["High"].max())
        lo3 = float(tail_3y["Low"].min())
        if hi3 > lo3:
            wk_pos_pct = (close - lo3) / (hi3 - lo3) * 100
        pos_txt = (
            "장기 바닥권" if wk_pos_pct <= 30 else ("장기 고점권" if wk_pos_pct >= 75 else "장기 중간 구간")
        ) if pd.notna(wk_pos_pct) else ""
        wk_summary = f"{STAGE_INFO[wk_stage][0].split(' (')[0]} ({wk_dur}주째 · 3년 가격대 중 {wk_pos_pct:.0f}% {pos_txt})"

    # ---------------- 2. 중기 흐름: 일봉 (1~2년 사이클 + 세력 매집/분산) ----------------
    d_st_df = weinstein_stage(df_daily, ma_len=150, slope_bars=20)
    d_stage = int(d_st_df["stage"].iloc[-1])
    d_dur = _stage_duration(d_st_df["stage"])
    wy = wyckoff_analysis(df_daily, window=60)
    d_summary = f"{STAGE_INFO[d_stage][0].split(' (')[0]} ({d_dur}거래일째) · {wy['phase']}"

    # ---------------- 3. 단기 흐름: 최근 1개월 추세 힘 & 변동성 ----------------
    reg = market_regime(df_daily, intraday=False)
    adx_v = reg["adx"]
    if pd.notna(adx_v) and adx_v >= 25:
        power_txt = f"추세 힘 강함(ADX {adx_v:.0f})"
    elif pd.notna(adx_v):
        power_txt = f"추세 약함·횡보(ADX {adx_v:.0f})"
    else:
        power_txt = "판단 보류"
    st_summary = f"{reg['trend']} · {power_txt} · 변동성 {reg['vol_regime'].split(' (')[0]}"

    # ---------------- 4. 멀티 사이클 종합 해석 (주봉 + 일봉 정렬 여부) ----------------
    if wk_stage == 2 and d_stage == 2:
        multi_verdict = (
            "🟢 **장기(주봉)·중기(일봉) 동반 상승 정렬**: 큰 흐름과 중간 흐름이 모두 2단계 상승장입니다. "
            "눌림목이나 돌파 시 중장기 추세 보유로 가장 유리한 구조입니다."
        )
    elif wk_stage == 2 and d_stage in (1, 3):
        multi_verdict = (
            "🔵 **큰 상승장 속 숨 고르기**: 주봉(장기)은 여전히 2단계 상승이지만 일봉(중기)이 잠시 쉬어가는 구간입니다. "
            "주요 지지선에서 반등이 확인되면 분할 매수 기회가 될 수 있습니다."
        )
    elif wk_stage == 2 and d_stage == 4:
        multi_verdict = (
            "🟡 **장기 상승 속 중기 깊은 조정**: 주봉은 아직 상승권이지만 일봉이 4단계로 꺾였습니다. "
            "성급히 받기보다 일봉이 바닥(1단계)을 다지고 돌아서는지 확인하세요."
        )
    elif wk_stage == 1 and d_stage == 2:
        multi_verdict = (
            "🌱 **장기 바닥 탈출 초입**: 주봉은 아직 바닥권(1단계)이지만 일봉이 먼저 2단계 상승으로 치고 올라왔습니다. "
            "추세 전환의 초기 신호로, 30주선 돌파까지 이어지면 큰 시세로 발전할 수 있습니다."
        )
    elif wk_stage == 4 and d_stage == 4:
        multi_verdict = (
            "🔴 **장기·중기 동반 하락 추세**: 주봉과 일봉이 모두 4단계 하락 국면입니다. "
            "반등이 나와도 매물이 쏟아지기 쉬우므로 현금을 지키며 추세 전환을 기다리는 구간입니다."
        )
    elif wk_stage == 3:
        multi_verdict = (
            "🟠 **장기 고점권(천장) 주의**: 주봉이 3단계 천장권에 들어섰습니다. "
            "길게 들고 가기보다 수익을 지키며 짧게 대응하는 것이 안전합니다."
        )
    else:
        multi_verdict = (
            "⚪ **방향 탐색 구간**: 장기(주봉)와 중기(일봉)가 뚜렷한 한 방향으로 정렬되지 않았습니다. "
            "박스권 상단 돌파나 150일·30주선 안착 여부를 확인한 뒤 움직이세요."
        )

    # ---------------- 5. 디테일 차트 분석 (이격도 · 거래량 에너지 · VCP · 캔들 패턴) ----------------
    # A. 이동평균선 배열 및 현재가 이격도
    ma_rows = []
    for n, lbl in ((5, "5일선 (초단기)"), (20, "20일선 (단기 추세)"), (60, "60일선 (중기 수급)"), (120, "120일선 (반기 추세)"), (200, "200일선 (장기 추세)")):
        v = last.get(f"SMA{n}")
        if pd.notna(v) and v > 0:
            gap = (close / float(v) - 1) * 100
            pos = "위 (지지 기대)" if gap >= 0 else "아래 (저항 주의)"
            ma_rows.append({"이동평균선": lbl, "가격": float(v), "현재가 거리(%)": gap, "위치": pos})

    gap20 = (close / float(last["SMA20"]) - 1) * 100 if pd.notna(last.get("SMA20")) else 0.0
    if gap20 >= 12:
        ma_note = f"20일선보다 **+{gap20:.1f}%** 크게 벌어져 단기 과열 상태입니다. 추격 매수보다 눌림목을 기다리세요."
    elif gap20 <= -12:
        ma_note = f"20일선보다 **{gap20:.1f}%** 크게 빠져 단기 과매도 구간입니다. 기술적 반등은 나올 수 있으나 추세 회복은 별개입니다."
    elif -2 <= gap20 <= 3:
        ma_note = f"20일선 바로 근처({gap20:+.1f}%)에서 방향을 결정하는 중요한 분기점 자리입니다."
    else:
        ma_note = f"20일선 대비 **{gap20:+.1f}%**로 무리 없는 정상 범위에서 움직이고 있습니다."

    # B. 거래량 에너지 (OBV 20일 기울기 + 최근 5일 거래량 강도)
    obv = df_daily["OBV"].tail(20)
    vol_ma20 = float(last["VOL_MA20"]) if pd.notna(last.get("VOL_MA20")) and last["VOL_MA20"] > 0 else np.nan
    vol_5d = float(df_daily["Volume"].tail(5).mean())
    vol_ratio_5d = (vol_5d / vol_ma20) if pd.notna(vol_ma20) else np.nan
    ret20 = (close / float(df_daily["Close"].iloc[-21]) - 1) * 100 if len(df_daily) > 21 else 0.0

    obv_up = False
    if len(obv) == 20:
        obv_up = float(np.polyfit(np.arange(20), obv.values, 1)[0]) > 0
    if obv_up and ret20 > 0:
        vol_energy = f"🟢 **건강한 매수세 유입**: 최근 20일간 거래량(OBV)이 주가와 함께 올라가고 있습니다. (최근 5일 거래량 평균 대비 {vol_ratio_5d:.1f}배)" if pd.notna(vol_ratio_5d) else "🟢 **건강한 매수세 유입**"
    elif obv_up and ret20 <= 0:
        vol_energy = "🔵 **바닥 매집 조짐**: 주가는 횡보·하락했지만 상승일 거래량이 더 많이 쌓이고 있습니다(OBV 상승). 추세 반전 여부를 지켜볼 자리입니다."
    elif not obv_up and ret20 > 0:
        vol_energy = "🟡 **거래량 힘 부족 (주의)**: 주가는 올랐으나 거래량 에너지(OBV)가 따라오지 못하고 있습니다. 돌파 시 거래량이 실리는지 꼭 확인하세요."
    else:
        vol_energy = "🔴 **매도세 우위**: 하락일에 거래량이 더 많이 터지며 매도 압력이 이어지고 있습니다."

    # C. VCP (변동성 수축 패턴) & 정배열 7조건
    vcp = detect_vcp(df_daily)
    tt = trend_template(df_daily)
    if vcp["depths"]:
        depth_str = " → ".join(f"{x}%" for x in vcp["depths"])
        vcp_text = (
            f"{'✅ **에너지 응축(VCP) 감지**' if vcp['detected'] else '관찰 중'} "
            f"(최근 조정폭 변화: {depth_str} · 거래량 감소 {'충족' if vcp['vol_dry'] else '미충족'})"
        )
    else:
        vcp_text = "뚜렷한 변동성 수축 패턴 없음"

    # D. 최근 5일 내 감지된 차트 · 캔들 신호
    setups = current_setups(df_daily)
    wy_events = [f"{ts.strftime('%m/%d')} {lbl}" for ts, lbl, _, _ in wy.get("events", [])[-3:]]

    return {
        "wk_stage": wk_stage,
        "wk_summary": wk_summary,
        "wk_pos_pct": wk_pos_pct,
        "d_stage": d_stage,
        "d_summary": d_summary,
        "wy": wy,
        "st_summary": st_summary,
        "multi_verdict": multi_verdict,
        "ma_rows": ma_rows,
        "ma_note": ma_note,
        "vol_energy": vol_energy,
        "vcp_text": vcp_text,
        "tt": tt,
        "setups": setups,
        "wy_events": wy_events,
    }
