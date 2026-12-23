"""테스타 트리플 이평선 매매법(5·25·75일선 정배열 · 5일선 이탈 후 양봉 재돌파 · 직전 저점 손절 · 3:1 & 추적 손절 · 2% 자금관리) 스캐너 및 알림 모듈."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import datetime as dt
import json
import re
import urllib.parse
import urllib.request

import numpy as np
import pandas as pd

KST = dt.timezone(dt.timedelta(hours=9))


def _get_json(url: str, timeout: float = 5.0):
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
            "Accept": "application/json",
        },
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8", errors="ignore"))


def _parse_int(val) -> int:
    if val is None:
        return 0
    if isinstance(val, (int, float)):
        return int(val)
    s = re.sub(r"[^0-9\-]", "", str(val))
    return int(s) if s and s != "-" else 0


def _parse_float(val) -> float:
    if val is None:
        return 0.0
    if isinstance(val, (int, float)):
        return float(val)
    s = re.sub(r"[^0-9.\-]", "", str(val))
    try:
        return float(s)
    except ValueError:
        return 0.0


def fmt_krw_eok(won: float) -> str:
    eok = won / 1e8
    if eok >= 10000:
        jo = int(eok // 10000)
        rem = int(round(eok % 10000))
        return f"{jo}조 {rem:,}억"
    return f"{eok:,.0f}억"


def get_testa_session_info(now_kst: dt.datetime | None = None) -> dict:
    """현재 한국 시각(KST)에 맞는 테스타 이평선 매매 체크 가이드 & 거래대금 기본값."""
    now = now_kst or dt.datetime.now(KST)
    wd = now.weekday()
    hm = now.hour * 60 + now.minute
    time_str = now.strftime("%Y-%m-%d %H:%M KST")

    if wd >= 5:
        return {
            "phase": "WEEKEND",
            "badge": "🌙 주말 · 정배열 눌림목 사전 분석 모드",
            "guide": "직전 거래일 확정 일봉 기준으로 5·25·75일선 정배열 매수 타점과 다음 주 눌림 대기 종목을 점검하세요.",
            "recommended_min_eok": 300,
            "time_str": time_str,
        }
    if 9 * 60 <= hm < 9 * 60 + 40:
        elapsed = max(hm - 9 * 60, 5)
        rec_eok = max(40, min(200, int(elapsed * 5)))
        return {
            "phase": "MORNING",
            "badge": "🌅 장 초반 · 거래대금 유입 & 5일선 양봉 돌파 점검",
            "guide": "전날 눌림 대기였던 정배열 종목 중 오늘 거래대금이 붙으며 5일선 위로 올라오는 종목을 추적하세요. (최종 확정은 양봉 종가!)",
            "recommended_min_eok": rec_eok,
            "time_str": time_str,
        }
    if 14 * 60 + 50 <= hm <= 15 * 60 + 30:
        return {
            "phase": "CLOSE_GOLDEN",
            "badge": "🔔 장 마감 전 골든타임 (14:50~15:30) · 양봉 종가 매수 확정!",
            "guide": "테스타 매매법은 5일선 위로 올라서는 '양봉의 종가'에 진입합니다. 지금 포착된 🟢 즉시 매수 타점의 양봉 유지 여부를 확인하세요!",
            "recommended_min_eok": 300,
            "time_str": time_str,
        }
    if 9 * 60 + 40 <= hm < 14 * 60 + 50:
        return {
            "phase": "INTRADAY",
            "badge": "📊 정규장 진행 중 · 실시간 거래대금 정배열 스캔",
            "guide": "실시간 거래대금이 몰리는 정배열 종목 중 5일선 아래 눌림 후 양봉 전환하는 종목을 관찰하고, 종가 무렵 진입을 결정하세요.",
            "recommended_min_eok": 200,
            "time_str": time_str,
        }
    return {
        "phase": "AFTER_CLOSE",
        "badge": "🌙 장 마감 후 · 확정 종가 매수 타점 & 내일 눌림 대기 종목 정리",
        "guide": "오늘 확정된 일봉으로 🟢 매수 타점과 🟡 5일선 아래 눌림 대기(내일 양봉 돌파 시 진입) 종목을 미리 관심목록에 정리해 두세요.",
        "recommended_min_eok": 300,
        "time_str": time_str,
    }


def _is_excluded_kr(stock: dict) -> bool:
    if stock.get("stockEndType") != "stock":
        return True
    nm = str(stock.get("stockName") or "")
    if "스팩" in nm or "SPAC" in nm.upper():
        return True
    if re.search(r"우[B0-9]?(\(전환\))?$", nm):
        return True
    return False


def _fetch_kr_120d(code: str, live_item: dict | None = None) -> pd.DataFrame | None:
    """네이버 주식 API로 최근 120거래일 일봉(OHLCV) 초고속 수집 + 실시간 당일 봉 보정."""
    rows_raw = []
    for pg in (1, 2):
        try:
            chunk = _get_json(f"https://m.stock.naver.com/api/stock/{code}/price?pageSize=60&page={pg}", timeout=4.5)
            if isinstance(chunk, list):
                rows_raw.extend(chunk)
        except Exception:
            break
    if len(rows_raw) < 82:
        return None

    # 날짜 오름차순 정렬 및 중복 제거
    by_dt: dict[str, dict] = {}
    for r in rows_raw:
        dstr = str(r.get("localTradedAt") or "")[:10]
        if not dstr:
            continue
        cl = _parse_int(r.get("closePrice"))
        op = _parse_int(r.get("openPrice")) or cl
        hi = _parse_int(r.get("highPrice")) or max(op, cl)
        lo = _parse_int(r.get("lowPrice")) or min(op, cl)
        vol = _parse_int(r.get("accumulatedTradingVolume"))
        if cl <= 0:
            continue
        by_dt[dstr] = {"Open": float(op), "High": float(hi), "Low": float(lo), "Close": float(cl), "Volume": float(vol)}

    # 장중 실시간 priceTop 시세 보정 (날짜 일치 시 최신 종가/거래량 반영)
    if live_item and live_item.get("price", 0) > 0:
        l_dt = str(live_item.get("local_traded_at") or "")[:10]
        lp = float(live_item["price"])
        lv = float(live_item.get("vol", 0))
        if l_dt:
            if l_dt in by_dt:
                bar = by_dt[l_dt]
                bar["Close"] = lp
                bar["High"] = max(bar["High"], lp)
                bar["Low"] = min(bar["Low"], lp) if bar["Low"] > 0 else lp
                if lv > bar["Volume"]:
                    bar["Volume"] = lv
            elif not by_dt or l_dt > max(by_dt.keys()):
                # 아직 /price에 오늘 봉이 추가되지 않은 경우 실시간 봉 추가
                prev_cl = by_dt[max(by_dt.keys())]["Close"] if by_dt else lp
                by_dt[l_dt] = {
                    "Open": prev_cl,
                    "High": max(prev_cl, lp),
                    "Low": min(prev_cl, lp),
                    "Close": lp,
                    "Volume": lv,
                }

    if len(by_dt) < 82:
        return None

    dates = sorted(by_dt.keys())
    df = pd.DataFrame([by_dt[d] for d in dates], index=pd.to_datetime(dates))
    return df


def evaluate_testa_df(df: pd.DataFrame) -> dict | None:
    """영상(월가의 매매노트 — 테스타 트리플 이평선 5·25·75) 정확한 규칙 판정.

    규칙 요약:
      1. 정배열 (5일 > 25일 > 75일) + 세 선 모두 우상향 (75일선 하락 중이면 매수 금지) + 엉킨 횡보 제외
      2. BUY_NOW: 최근 1~8거래일 내 5일선 아래로 종가 마감(눌림) 후, 오늘 '양봉'으로 5일선 위로 종가 재돌파
         - 함정 차단 ①: 5일선 위라도 '음봉'(종가 <= 시가)이면 BUY_NOW 불가 → PULLBACK_WAIT 처리
         - 함정 차단 ②: 눌림 기간 중 단 한 번이라도 75일선 아래 종가 마감 시 즉시 제외
      3. 손절가: 눌림 구간 중 가장 낮은 저점(직전 저점)
      4. 목표가: 손익비 3:1 (+3R) / 앞선 저항대가 3:1 아래에 있으면 절반 먼저 정리 / 추적 손절(+1R 본전 이동)
    """
    if df is None or len(df) < 82:
        return None

    d = df.tail(120).copy()
    d["SMA5"] = d["Close"].rolling(5).mean()
    d["SMA25"] = d["Close"].rolling(25).mean()
    d["SMA75"] = d["Close"].rolling(75).mean()
    d["VOL_MA20"] = d["Volume"].rolling(20).mean()

    if pd.isna(d["SMA75"].iloc[-1]) or pd.isna(d["SMA75"].iloc[-6]):
        return None

    c = d["Close"].to_numpy(float)
    o = d["Open"].to_numpy(float)
    h = d["High"].to_numpy(float)
    l = d["Low"].to_numpy(float)
    v = d["Volume"].to_numpy(float)
    ma5 = d["SMA5"].to_numpy(float)
    ma25 = d["SMA25"].to_numpy(float)
    ma75 = d["SMA75"].to_numpy(float)
    vma20 = d["VOL_MA20"].to_numpy(float)

    n = len(d)
    last_c, last_o = c[-1], o[-1]
    prev_c = c[-2]
    chg = ((last_c / prev_c - 1.0) * 100.0) if prev_c > 0 else 0.0

    # 1. 정배열 & 우상향 & 엉킴 여부
    aligned = bool(ma5[-1] > ma25[-1] > ma75[-1])
    slope75_up = bool(ma75[-1] > ma75[-6])
    slope25_up = bool(ma25[-1] > ma25[-4])
    slope5_up = bool(ma5[-1] >= ma5[-2])
    spread_5_75 = ((ma5[-1] / ma75[-1] - 1.0) * 100.0) if ma75[-1] > 0 else 0.0
    not_tangled = spread_5_75 >= 1.5

    vol_ratio = (v[-1] / vma20[-1]) if (pd.notna(vma20[-1]) and vma20[-1] > 0) else 1.0
    vol_5d_max_ratio = (float(np.max(v[-5:])) / vma20[-1]) if (pd.notna(vma20[-1]) and vma20[-1] > 0) else 1.0

    # 75일선 이탈 이력 체크 (최근 10봉 내 75일선 아래 종가 마감 여부 — 함정 ②)
    broken_75_recent = bool(np.any(c[-10:] < ma75[-10:]))

    if not (aligned and slope75_up and not_tangled):
        return None
    if broken_75_recent:
        return None

    is_bull_candle = bool(last_c > last_o)
    above_ma5 = bool(last_c > ma5[-1])

    # 최근 1~9봉 내 5일선 아래 종가 마감(눌림) 탐색
    pullback_indices = [i for i in range(max(n - 10, 0), n - 1) if c[i] < ma5[i]]
    # 직전 봉이 5일선 아래이거나, 최근 3일 내 5일선 아래 마감 후 어제는 음봉(함정①)이었다가 오늘 양봉 전환한 경우
    recent_below_3d = any(i >= n - 4 for i in pullback_indices)
    prev_was_below_or_bear = bool((c[-2] < ma5[-2]) or (c[-2] <= o[-2]))

    status = "TRENDING"
    status_label = "🔵 정배열 상승 중 (눌림 대기)"
    signal_note = "5·25·75 정배열 우상향 유지 중 — 추격하지 말고 5일선 아래 눌림이 나올 때까지 대기하세요."

    # 눌림 저점 탐색 구간
    pb_start = pullback_indices[-1] if pullback_indices else max(n - 5, 0)
    # 연속 눌림 시작점까지 역추적
    while pb_start > max(n - 12, 0) and c[pb_start - 1] < ma5[pb_start - 1]:
        pb_start -= 1

    if above_ma5 and is_bull_candle and recent_below_3d and prev_was_below_or_bear:
        # 🟢 테스타 즉시 매수 타점!
        status = "BUY_NOW"
        status_label = "🟢 테스타 매수 타점 (5일선 이탈 후 양봉 재돌파)"
        pb_days = (n - 1) - pb_start
        signal_note = (
            f"정배열(5>25>75) 유지 상태에서 {pb_days}거래일간 5일선 아래로 쉬며 75일선을 지킨 뒤, "
            f"오늘 양봉으로 5일선을 재돌파한 정확한 테스타 매수 자리입니다."
        )
        stop_price = float(np.min(l[pb_start:n]))
    elif (not above_ma5 and last_c >= ma75[-1]) or (above_ma5 and not is_bull_candle and recent_below_3d):
        # 🟡 눌림 대기 / 음봉 함정 대기 (내일 양봉 마감 시 바로 매수!)
        status = "PULLBACK_WAIT"
        if above_ma5 and not is_bull_candle:
            status_label = "🟡 5일선 위 음봉 주의 (다음 양봉 대기)"
            signal_note = "종가는 5일선 위지만 시가보다 밀린 음봉입니다(영상 함정 ①). 다음 날 5일선 위 '양봉' 마감 시 진입하세요."
        else:
            status_label = "🟡 5일선 눌림 대기 (양봉 돌파 임박)"
            gap_to_5 = (ma5[-1] / last_c - 1.0) * 100.0
            signal_note = (
                f"정배열 상승 종목이 5일선 아래(-{gap_to_5:.1f}%)에서 75일선을 지키며 쉬는 중입니다. "
                f"5일선({ma5[-1]:,.0f} 부근) 위로 양봉 마감하면 즉시 매수 타점입니다."
            )
        stop_price = float(np.min(l[pb_start:n]))
    else:
        # 🔵 정배열 상승 진행 중
        if not slope25_up:
            return None
        stop_price = float(np.min(l[-5:]))

    entry_ref = last_c if status == "BUY_NOW" else max(last_c, float(ma5[-1]))
    # 손절가 안전 보정 (진입가보다 높거나 너무 붙어 있으면 2% 최소 폭 또는 캔들 저점)
    if stop_price >= entry_ref * 0.992:
        stop_price = min(float(l[-1]), entry_ref * 0.97)
    risk_amt = max(entry_ref - stop_price, entry_ref * 0.01)
    risk_pct = (risk_amt / entry_ref) * 100.0

    # 손익비 3:1 목표가 & 추적 손절 본전 이동가(+1R)
    target_3r = entry_ref + 3.0 * risk_amt
    target_3r_pct = (target_3r / entry_ref - 1.0) * 100.0
    breakeven_1r = entry_ref + 1.0 * risk_amt
    breakeven_1r_pct = (breakeven_1r / entry_ref - 1.0) * 100.0

    # 절반 정리 저항대 탐색 (3:1 목표 아래에 앞선 직전 고점/윗꼬리 저항이 남아 있는지)
    prior_hi_window = h[max(n - 35, 0): max(n - 2, 1)]
    prior_high = float(np.max(prior_hi_window)) if len(prior_hi_window) > 0 else 0.0
    half_target = None
    half_target_pct = None
    if entry_ref * 1.03 < prior_high < target_3r * 0.96:
        half_target = prior_high
        half_target_pct = (half_target / entry_ref - 1.0) * 100.0

    # 25일선 지지 거리
    dist_ma25 = (last_c / ma25[-1] - 1.0) * 100.0 if ma25[-1] > 0 else 0.0
    dist_ma75 = (last_c / ma75[-1] - 1.0) * 100.0 if ma75[-1] > 0 else 0.0

    # 종합 우선순위 점수 (신호 신선도 + 거래량 활력 + 적정 손절폭 2~10%)
    score = 0.0
    if status == "BUY_NOW":
        score += 100.0
    elif status == "PULLBACK_WAIT":
        score += 60.0
    else:
        score += 20.0
    score += min(vol_ratio * 10.0, 25.0)
    score += min(vol_5d_max_ratio * 4.0, 15.0)
    if 2.0 <= risk_pct <= 10.0:
        score += 12.0  # 깔끔한 손절폭 가산점
    elif risk_pct > 14.0:
        score -= 10.0
    if slope5_up and slope25_up:
        score += 8.0

    # 차트 미니 프리뷰용 최근 45봉 저장
    mini_df = d.tail(45)[["Open", "High", "Low", "Close", "Volume", "SMA5", "SMA25", "SMA75"]].copy()

    return {
        "status": status,
        "status_label": status_label,
        "signal_note": signal_note,
        "price": last_c,
        "open": last_o,
        "chg": round(chg, 2),
        "is_bull_candle": is_bull_candle,
        "sma5": float(ma5[-1]),
        "sma25": float(ma25[-1]),
        "sma75": float(ma75[-1]),
        "dist_ma25": round(dist_ma25, 1),
        "dist_ma75": round(dist_ma75, 1),
        "vol_ratio": round(vol_ratio, 2),
        "vol_5d_max_ratio": round(vol_5d_max_ratio, 2),
        "entry_price": float(entry_ref),
        "stop_price": float(stop_price),
        "risk_pct": round(risk_pct, 1),
        "target_3r": float(target_3r),
        "target_3r_pct": round(target_3r_pct, 1),
        "breakeven_1r": float(breakeven_1r),
        "breakeven_1r_pct": round(breakeven_1r_pct, 1),
        "half_target": float(half_target) if half_target else None,
        "half_target_pct": round(half_target_pct, 1) if half_target_pct else None,
        "score": round(score, 1),
        "date": d.index[-1].strftime("%Y-%m-%d"),
        "mini_df": mini_df,
    }


def calc_position_size(account_krw: float, risk_budget_pct: float, entry_price: float, risk_pct: float) -> dict:
    """테스타 2% 자금관리 공식: (계좌 × 허용손실%) ÷ 손절폭% = 적정 매수 금액."""
    max_loss = account_krw * (risk_budget_pct / 100.0)
    if risk_pct <= 0:
        return {"max_loss": max_loss, "buy_amount": 0.0, "shares": 0, "weight_pct": 0.0}
    raw_buy = max_loss / (risk_pct / 100.0)
    capped_buy = min(raw_buy, account_krw)
    shares = int(capped_buy // entry_price) if entry_price > 0 else 0
    weight_pct = (capped_buy / account_krw * 100.0) if account_krw > 0 else 0.0
    return {
        "max_loss": max_loss,
        "buy_amount": capped_buy,
        "shares": shares,
        "weight_pct": round(weight_pct, 1),
    }


def scan_testa_kr(
    min_value_eok: int | None = None,
    pool_limit: int = 80,
) -> dict:
    """국내 코스피+코스닥 실시간 거래대금 상위 종목 대상 테스타 5·25·75 정배열 매매 스캔."""
    sess_info = get_testa_session_info()
    eff_min_eok = int(min_value_eok) if min_value_eok is not None else int(sess_info["recommended_min_eok"])
    min_won = eff_min_eok * 100_000_000

    with ThreadPoolExecutor(max_workers=4) as ex:
        f_kp = ex.submit(_get_json, "https://m.stock.naver.com/api/stocks/priceTop/KOSPI?page=1&pageSize=80")
        f_kq = ex.submit(_get_json, "https://m.stock.naver.com/api/stocks/priceTop/KOSDAQ?page=1&pageSize=80")
        f_mg_kp = ex.submit(_get_json, "https://m.stock.naver.com/api/stocks/management/KOSPI?page=1&pageSize=100")
        f_mg_kq = ex.submit(_get_json, "https://m.stock.naver.com/api/stocks/management/KOSDAQ?page=1&pageSize=100")

        kp_data = f_kp.result()
        kq_data = f_kq.result()
        mgmt_codes: set[str] = set()
        for f_mg in (f_mg_kp, f_mg_kq):
            try:
                for s in f_mg.result().get("stocks", []):
                    mgmt_codes.add(str(s.get("itemCode") or ""))
            except Exception:
                pass

    pool = []
    for mkt_lbl, payload in (("코스피", kp_data), ("코스닥", kq_data)):
        suffix = ".KS" if mkt_lbl == "코스피" else ".KQ"
        for s in payload.get("stocks", []):
            if _is_excluded_kr(s):
                continue
            code = str(s.get("itemCode") or "")
            if code in mgmt_codes:
                continue
            if (s.get("tradeStopType") or {}).get("name", "TRADING") not in ("TRADING", ""):
                continue
            if str(s.get("tradableStatus") or "tradable") != "tradable":
                continue
            val_won = _parse_int(s.get("accumulatedTradingValueRaw"))
            if val_won < min_won:
                continue
            pool.append(
                {
                    "code": code,
                    "ticker": f"{code}{suffix}",
                    "market": mkt_lbl,
                    "name": str(s.get("stockName") or ""),
                    "price": _parse_int(s.get("closePriceRaw") or s.get("closePrice")),
                    "vol": _parse_int(s.get("accumulatedTradingVolumeRaw") or s.get("accumulatedTradingVolume")),
                    "val_won": val_won,
                    "val_eok": round(val_won / 1e8, 1),
                    "val_str": str(s.get("accumulatedTradingValueKrwHangeul") or fmt_krw_eok(val_won)),
                    "local_traded_at": str(s.get("localTradedAt") or ""),
                }
            )

    pool.sort(key=lambda x: -x["val_won"])
    pool = pool[:pool_limit]
    if not pool:
        return {
            "ok": False,
            "session": sess_info,
            "min_eok": eff_min_eok,
            "scanned_count": 0,
            "buy_now": [],
            "pullback_wait": [],
            "trending": [],
            "note": f"현재 거래대금 {eff_min_eok:,}억 원 이상 개별 종목이 없습니다. 기준 금액을 낮춰 확인해 보세요.",
        }

    # 병렬 120일 일봉 수집 및 테스타 규칙 판정
    def _eval_one(item: dict) -> dict | None:
        df = _fetch_kr_120d(item["code"], live_item=item)
        res = evaluate_testa_df(df)
        if not res:
            return None
        return {
            "market": f"🇰🇷 {item['market']}",
            "is_kr": True,
            "code": item["code"],
            "ticker": item["ticker"],
            "name": item["name"],
            "val_won": item["val_won"],
            "val_eok": item["val_eok"],
            "val_str": item["val_str"],
            **res,
        }

    matched = []
    with ThreadPoolExecutor(max_workers=16) as ex:
        for r in ex.map(_eval_one, pool):
            if r is not None:
                matched.append(r)

    buy_now = sorted([x for x in matched if x["status"] == "BUY_NOW"], key=lambda x: (-x["score"], -x["val_won"]))
    pullback_wait = sorted([x for x in matched if x["status"] == "PULLBACK_WAIT"], key=lambda x: (-x["score"], -x["val_won"]))
    trending = sorted([x for x in matched if x["status"] == "TRENDING"], key=lambda x: (-x["val_won"], -x["vol_ratio"]))

    return {
        "ok": True,
        "session": sess_info,
        "min_eok": eff_min_eok,
        "scanned_count": len(pool),
        "buy_now": buy_now,
        "pullback_wait": pullback_wait,
        "trending": trending,
        "note": "",
    }


def scan_testa_from_histories(
    base_map: dict[str, tuple[str, str, pd.DataFrame]],
    live_prices: dict[str, float] | None = None,
    only_us: bool = True,
) -> dict:
    """미국 주요 종목(또는 전체 캐시 종목)에 동일한 테스타 5·25·75 규칙 적용."""
    matched = []
    scanned = 0
    for tk, (nm, th, df) in base_map.items():
        is_kr = tk.endswith(".KS") or tk.endswith(".KQ")
        if only_us and is_kr:
            continue
        if th in ("국내 지수 · 인버스 ETF", "미국 지수 · 숏/인버스 ETF"):
            continue
        if df is None or len(df) < 82:
            continue
        scanned += 1
        d_use = df
        if live_prices and tk in live_prices and live_prices[tk] > 0:
            d_use = df.copy()
            lp = float(live_prices[tk])
            d_use.iloc[-1, d_use.columns.get_loc("Close")] = lp
            d_use.iloc[-1, d_use.columns.get_loc("High")] = max(float(d_use["High"].iloc[-1]), lp)
            d_use.iloc[-1, d_use.columns.get_loc("Low")] = min(float(d_use["Low"].iloc[-1]), lp)
        res = evaluate_testa_df(d_use)
        if not res:
            continue
        val_usd = float(d_use["Close"].iloc[-1] * d_use["Volume"].iloc[-1])
        val_str = f"${val_usd / 1e8:.1f}억" if val_usd >= 1e8 else f"${val_usd / 1e6:,.0f}M"
        matched.append(
            {
                "market": "🇰🇷 국내" if is_kr else "🇺🇸 미국",
                "is_kr": is_kr,
                "code": tk,
                "ticker": tk,
                "name": nm,
                "val_won": val_usd,
                "val_eok": round(val_usd / 1e8, 1),
                "val_str": val_str,
                **res,
            }
        )

    buy_now = sorted([x for x in matched if x["status"] == "BUY_NOW"], key=lambda x: (-x["score"], -x["val_won"]))
    pullback_wait = sorted([x for x in matched if x["status"] == "PULLBACK_WAIT"], key=lambda x: (-x["score"], -x["val_won"]))
    trending = sorted([x for x in matched if x["status"] == "TRENDING"], key=lambda x: (-x["val_won"], -x["vol_ratio"]))
    return {
        "ok": True,
        "market_scope": "US" if only_us else "ALL",
        "session": {
            "phase": "US_LIVE",
            "badge": "🇺🇸 미국 정규장 추세 확인 · 테스타 5·25·75 정배열 스캔",
            "guide": "미국 주요 종목 중 거래대금이 몰린 5·25·75 정배열 우상향 종목의 5일선 양봉 돌파 타점입니다.",
            "time_str": dt.datetime.now(KST).strftime("%Y-%m-%d %H:%M KST"),
        },
        "min_eok": 0,
        "scanned_count": scanned,
        "buy_now": buy_now,
        "pullback_wait": pullback_wait,
        "trending": trending,
    }


def scan_testa_us_live() -> dict:
    """GitHub Actions / 실시간 알림용: 미국 주요 종목 6개월 일봉 + 실시간 1분봉 결합 테스타 스캔."""
    from .data import (US_STOCKS, apply_live_bar, fetch_ohlcv_batch,
                       fetch_us_realtime_batch, theme_of)

    targets = [
        (nm, tk, theme_of(tk))
        for nm, tk in US_STOCKS.items()
        if theme_of(tk) != "미국 지수 · 숏/인버스 ETF"
    ]
    tks = [tk for _, tk, _ in targets]
    batch = fetch_ohlcv_batch(tks, period="6mo", interval="1d")
    live_map = fetch_us_realtime_batch(tks)

    base_map: dict[str, tuple[str, str, pd.DataFrame]] = {}
    for nm, tk, th in targets:
        df = batch.get(tk)
        if df is None or len(df) < 82:
            continue
        q = live_map.get(tk)
        if q:
            df = apply_live_bar(df, q, tz_hours=-5)
        base_map[tk] = (nm, th, df)

    return scan_testa_from_histories(base_map, only_us=True)


def format_testa_alert_text(
    scan: dict,
    account_krw: float = 10_000_000,
    risk_budget_pct: float = 2.0,
    is_us: bool | None = None,
) -> tuple[str, str]:
    """스마트폰 푸시 알림(ntfy / Discord / Telegram)용 국장·미장 테스타 이평선 매수 타점 브리핑 생성."""
    if is_us is None:
        is_us = scan.get("market_scope") == "US"
    sess = scan.get("session") or get_testa_session_info()
    buys = scan.get("buy_now", [])
    waits = scan.get("pullback_wait", [])

    mkt_tag = "🇺🇸 미장" if is_us else "🇰🇷 국장"
    if buys:
        title = f"[SignalDesk {mkt_tag} 테스타 타점 {len(buys)}종목] {sess['time_str']}"
    else:
        title = f"[SignalDesk {mkt_tag} 테스타 이평선 점검] {sess['time_str']}"

    def _fp(v: float) -> str:
        return f"${v:,.2f}" if is_us else f"{v:,.0f}원"

    if is_us:
        scan_desc = f"• 스캔: 미국 주요 종목 {scan['scanned_count']}개 (5>25>75 정배열 우상향)"
    else:
        scan_desc = f"• 스캔: 국내 거래대금 상위 {scan['scanned_count']}종목 (기준 {scan.get('min_eok', 300):,}억+ · 5>25>75 정배열 우상향)"

    lines = [
        f"📌 {sess['badge']}",
        scan_desc,
        "",
    ]

    if buys:
        lines.append(f"🟢 지금 매수 타점 ({len(buys)}종목 · 5일선 이탈 후 양봉 재돌파):")
        for x in buys[:5]:
            half_txt = f" | 절반정리 {_fp(x['half_target'])}" if x.get("half_target") else ""
            lines.append(
                f"  • {x['name']} ({x['code']}) {_fp(x['price'])} ({x['chg']:+.1f}% · 대금 {x['val_str']} · 거래량 {x['vol_ratio']:.1f}배)"
            )
            lines.append(
                f"    손절 {_fp(x['stop_price'])} (-{x['risk_pct']:.1f}%) | 3:1목표 {_fp(x['target_3r'])} (+{x['target_3r_pct']:.1f}%){half_txt}"
            )
            if is_us:
                lines.append(
                    f"    본전이동(+1R) {_fp(x['breakeven_1r'])} | 2%룰 권장비중 약 {min(risk_budget_pct / max(x['risk_pct'], 0.5) * 100, 100):.0f}%"
                )
            else:
                ps = calc_position_size(account_krw, risk_budget_pct, x["entry_price"], x["risk_pct"])
                lines.append(
                    f"    본전이동(+1R) {_fp(x['breakeven_1r'])} | 1천만(2%룰) 권장매수 약 {ps['buy_amount']/10000:,.0f}만원"
                )
    else:
        lines.append("⚪ 현재 조건을 정확히 충족한 즉시 매수 타점(5일선 이탈 후 양봉 재돌파)은 없습니다.")

    if waits:
        lines.append("")
        lines.append(f"🟡 눌림 · 양봉 돌파 대기 ({len(waits)}종목):")
        for x in waits[:5]:
            tag = "음봉→다음양봉대기" if (x["price"] >= x["sma5"] and not x["is_bull_candle"]) else f"돌파기준(5일선) {_fp(x['sma5'])}"
            lines.append(
                f"  • {x['name']} ({x['code']}) {_fp(x['price'])} ({x['chg']:+.1f}% · 대금 {x['val_str']}) | {tag}"
            )

    lines.append("")
    lines.append("💡 5일선 위 음봉 · 75일선 이탈 종목은 자동 제외되었습니다. 차트로 진입 시 손절도 직전 저점 기준을 지키세요!")
    return title, "\n".join(lines)


def send_push_notification(
    channel: str,
    title: str,
    body: str,
    *,
    ntfy_topic: str = "",
    discord_webhook: str = "",
    telegram_token: str = "",
    telegram_chat_id: str = "",
) -> tuple[bool, str]:
    """ntfy.sh / Discord Webhook / Telegram Bot 실시간 푸시 알림 발송."""
    try:
        if channel == "ntfy":
            topic = re.sub(r"[^a-zA-Z0-9_\-]", "", ntfy_topic.strip())
            if not topic:
                return False, "ntfy 토픽 이름을 입력해 주세요 (영문·숫자·하이픈)."
            url = f"https://ntfy.sh/{topic}"
            full_payload = f"{title}\n\n{body}".encode("utf-8")
            req = urllib.request.Request(
                url,
                data=full_payload,
                headers={"Title": "SignalDesk Testa MA Alert", "Tags": "chart_with_upwards_trend,bell"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=8) as r:
                return True, f"ntfy.sh/{topic} 알림 발송 완료! (HTTP {r.status})"

        if channel == "discord":
            wh = discord_webhook.strip()
            if not wh.startswith("https://discord.com/api/webhooks/"):
                return False, "올바른 Discord Webhook URL을 입력해 주세요."
            payload = json.dumps({"content": f"**{title}**\n```\n{body}\n```"}).encode("utf-8")
            req = urllib.request.Request(
                wh,
                data=payload,
                headers={"Content-Type": "application/json", "User-Agent": "SignalDesk/1.0"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=8) as r:
                return True, f"Discord 알림 발송 완료! (HTTP {r.status})"

        if channel == "telegram":
            tok = telegram_token.strip()
            cid = telegram_chat_id.strip()
            if not tok or not cid:
                return False, "Telegram Bot Token과 Chat ID를 모두 입력해 주세요."
            url = f"https://api.telegram.org/bot{tok}/sendMessage"
            data = urllib.parse.urlencode({"chat_id": cid, "text": f"{title}\n\n{body}"}).encode("utf-8")
            req = urllib.request.Request(url, data=data, method="POST")
            with urllib.request.urlopen(req, timeout=8) as r:
                return True, f"Telegram 알림 발송 완료! (HTTP {r.status})"

        return False, f"지원하지 않는 알림 채널입니다: {channel}"
    except Exception as exc:
        return False, f"알림 발송 실패: {exc}"
