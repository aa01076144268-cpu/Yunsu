"""데이터 수집 모듈 (yfinance 기반, 한국/미국 주식 지원)."""
from __future__ import annotations

import datetime as dt
import json
import re
import threading
import urllib.request

import pandas as pd
import yfinance as yf

# 테마별 국내·해외 주요 종목 (우량주 + 중소형 주도·테마주 포함)
KR_THEMES: dict[str, dict[str, str]] = {
    "반도체 · AI칩": {
        "삼성전자": "005930.KS",
        "SK하이닉스": "000660.KS",
        "한미반도체": "042700.KS",
        "리노공업": "058470.KQ",
        "HPSP": "403870.KQ",
        "이오테크닉스": "039030.KQ",
        "주성엔지니어링": "036930.KQ",
    },
    "방산 · 우주항공": {
        "한화에어로스페이스": "012450.KS",
        "현대로템": "064350.KS",
        "LIG넥스원": "079550.KS",
        "한국항공우주": "047810.KS",
        "한화시스템": "272210.KS",
        "쎄트렉아이": "099320.KQ",
    },
    "조선 · 해운": {
        "HD현대중공업": "329180.KS",
        "한화오션": "042660.KS",
        "삼성중공업": "010140.KS",
        "HD한국조선해양": "009540.KS",
        "HD현대마린솔루션": "443060.KS",
        "팬오션": "028670.KS",
        "HMM": "011200.KS",
    },
    "원전 · 전력인프라": {
        "두산에너빌리티": "034020.KS",
        "HD현대일렉트릭": "267260.KS",
        "효성중공업": "298040.KS",
        "LS ELECTRIC": "010120.KS",
        "한전기술": "052690.KS",
        "우리기술": "032820.KQ",
    },
    "바이오 · 제약": {
        "삼성바이오로직스": "207940.KS",
        "셀트리온": "068270.KS",
        "알테오젠": "196170.KQ",
        "HLB": "028300.KQ",
        "유한양행": "000100.KS",
        "리가켐바이오": "141080.KQ",
        "펩트론": "087010.KQ",
        "삼천당제약": "000250.KQ",
    },
    "로봇 · 자동차": {
        "현대차": "005380.KS",
        "기아": "000270.KS",
        "현대모비스": "012330.KS",
        "레인보우로보틱스": "277810.KQ",
        "두산로보틱스": "454910.KS",
        "로보티즈": "108490.KQ",
        "에스피지": "058610.KQ",
    },
    "2차전지 · 소재": {
        "LG에너지솔루션": "373220.KS",
        "삼성SDI": "006400.KS",
        "POSCO홀딩스": "005490.KS",
        "에코프로비엠": "247540.KQ",
        "에코프로": "086520.KQ",
        "엘앤에프": "066970.KS",
        "엔켐": "348370.KQ",
    },
    "K-소비재 · 엔터 · 플랫폼": {
        "NAVER": "035420.KS",
        "카카오": "035720.KS",
        "크래프톤": "259960.KS",
        "하이브": "352820.KS",
        "에이피알": "278470.KS",
        "실리콘투": "257720.KQ",
        "삼양식품": "003230.KS",
        "KB금융": "105560.KS",
        "신한지주": "055550.KS",
        "메리츠금융지주": "138040.KS",
    },
    "국내 지수 · 인버스 ETF": {
        "KODEX 200": "069500.KS",
        "KODEX 레버리지": "122630.KS",
        "KODEX 200선물인버스2X": "252670.KS",
        "KODEX 코스닥150선물인버스": "251340.KS",
        "TIGER 미국나스닥100": "133690.KS",
        "TIGER 미국S&P500": "360750.KS",
    },
}

US_THEMES: dict[str, dict[str, str]] = {
    "AI · 반도체": {
        "엔비디아": "NVDA",
        "브로드컴": "AVGO",
        "TSMC": "TSM",
        "AMD": "AMD",
        "마벨테크놀로지": "MRVL",
        "마이크론": "MU",
        "ARM": "ARM",
        "아스테라랩스": "ALAB",
        "슈퍼마이크로": "SMCI",
        "ASML": "ASML",
    },
    "AI 소프트웨어 · 빅테크": {
        "마이크로소프트": "MSFT",
        "애플": "AAPL",
        "알파벳(구글)": "GOOGL",
        "메타": "META",
        "아마존": "AMZN",
        "팔란티어": "PLTR",
        "오라클": "ORCL",
        "앱러빈": "APP",
        "크라우드스트라이크": "CRWD",
        "스노우플레이크": "SNOW",
        "세일즈포스": "CRM",
    },
    "원자력 · 전력 · 데이터센터": {
        "비스트라": "VST",
        "컨스텔레이션에너지": "CEG",
        "버티브": "VRT",
        "GE버노바": "GEV",
        "오클로": "OKLO",
        "뉴스케일파워": "SMR",
        "이튼": "ETN",
    },
    "우주 · 방산 · 드론": {
        "로켓랩": "RKLB",
        "AST스페이스모바일": "ASTS",
        "록히드마틴": "LMT",
        "RTX": "RTX",
        "에어로바이런먼트": "AVAV",
        "조비에비에이션": "JOBY",
    },
    "양자 · 로봇 · 자율주행": {
        "테슬라": "TSLA",
        "아이온큐": "IONQ",
        "리게티컴퓨팅": "RGTI",
        "디웨이브퀀텀": "QBTS",
        "심보틱": "SYM",
        "인튜이티브서지컬": "ISRG",
        "우버": "UBER",
    },
    "바이오 · 헬스케어": {
        "일라이릴리": "LLY",
        "노보노디스크": "NVO",
        "버텍스파마": "VRTX",
        "힘스앤허스": "HIMS",
        "템퍼스AI": "TEM",
    },
    "핀테크 · 크립토 · 소비재": {
        "코인베이스": "COIN",
        "로빈후드": "HOOD",
        "소파이": "SOFI",
        "스트래티지(MSTR)": "MSTR",
        "넷플릭스": "NFLX",
        "월마트": "WMT",
        "코스트코": "COST",
        "비자": "V",
        "JP모건": "JPM",
        "버크셔해서웨이": "BRK-B",
    },
    "미국 지수 · 숏/인버스 ETF": {
        "QQQ (나스닥100)": "QQQ",
        "SPY (S&P500)": "SPY",
        "SQQQ (나스닥 3배 숏)": "SQQQ",
        "SH (S&P500 1배 숏)": "SH",
        "SOXL (반도체 3배 롱)": "SOXL",
        "SOXS (반도체 3배 숏)": "SOXS",
        "TLT (미 장기채)": "TLT",
        "GLD (금 ETF)": "GLD",
    },
}

INVERSE_TICKERS: set[str] = {"252670.KS", "251340.KS", "SQQQ", "SH", "SOXS"}

KR_STOCKS: dict[str, str] = {n: t for group in KR_THEMES.values() for n, t in group.items()}
US_STOCKS: dict[str, str] = {n: t for group in US_THEMES.values() for n, t in group.items()}
THEME_BY_TICKER: dict[str, str] = {
    t: theme
    for themes in (KR_THEMES, US_THEMES)
    for theme, group in themes.items()
    for t in group.values()
}


def theme_of(ticker: str) -> str:
    return THEME_BY_TICKER.get(ticker, "기타")

MARKET_INDICES = {
    "코스피": "^KS11",
    "코스닥": "^KQ11",
    "S&P 500": "^GSPC",
    "나스닥": "^IXIC",
    "VIX(공포지수)": "^VIX",
    "원/달러": "KRW=X",
}

# 표시명: (야후 interval, 허용 기간 목록, 기본 기간)
INTERVALS = {
    "1분봉 (단타)": ("1m", ["1d", "5d"], "5d"),
    "5분봉 (단타)": ("5m", ["5d", "1mo"], "1mo"),
    "15분봉 (단타)": ("15m", ["5d", "1mo"], "1mo"),
    "60분봉 (단타/스윙)": ("60m", ["1mo", "3mo", "6mo", "1y", "2y"], "6mo"),
    "일봉 (스윙)": ("1d", ["6mo", "1y", "2y", "5y", "10y", "max"], "2y"),
    "주봉 (중장기)": ("1wk", ["2y", "5y", "10y", "max"], "10y"),
}

_NAME_BY_TICKER = {v: k for k, v in {**KR_STOCKS, **US_STOCKS}.items()}


_CA_LOCK = threading.Lock()
_TLS = threading.local()
_CA_PATH: str | None = None
_CA_CHECKED = False


def _ensure_ca_path() -> str | None:
    """윈도우 사용자 경로에 한글이 있으면 curl이 인증서 파일을 못 읽는 문제 보정.
    동일한 certifi 인증서 묶음을 ASCII 경로로 복사해 SSL 검증은 그대로 유지한다."""
    global _CA_PATH, _CA_CHECKED
    if _CA_CHECKED:
        return _CA_PATH
    with _CA_LOCK:
        if _CA_CHECKED:
            return _CA_PATH
        try:
            import os
            import shutil

            import certifi

            src = certifi.where()
            if not src.isascii():
                for base in (os.environ.get("PUBLIC", r"C:\Users\Public"), os.environ.get("PROGRAMDATA", r"C:\ProgramData")):
                    try:
                        dst_dir = os.path.join(base, "stock_analyzer")
                        if not dst_dir.isascii():
                            continue
                        os.makedirs(dst_dir, exist_ok=True)
                        dst = os.path.join(dst_dir, "cacert.pem")
                        if not os.path.exists(dst) or os.path.getsize(dst) != os.path.getsize(src):
                            shutil.copyfile(src, dst)
                        _CA_PATH = dst
                        break
                    except Exception:
                        continue
        except Exception:
            pass
        _CA_CHECKED = True
        return _CA_PATH


def _get_session():
    ca = _ensure_ca_path()
    if ca is None:
        return None
    sess = getattr(_TLS, "session", None)
    if sess is None:
        from curl_cffi import requests as creq

        sess = creq.Session(impersonate="chrome", verify=ca)
        _TLS.session = sess
    return sess


def _ticker(tk: str) -> yf.Ticker:
    sess = _get_session()
    return yf.Ticker(tk, session=sess) if sess is not None else yf.Ticker(tk)


def is_intraday(interval: str) -> bool:
    return interval.endswith("m") or interval.endswith("h")


def is_korean(ticker: str) -> bool:
    return ticker.endswith(".KS") or ticker.endswith(".KQ")


def currency_unit(ticker: str) -> str:
    return "원" if is_korean(ticker) else "$"


def resolve_ticker(query: str) -> str | None:
    """'삼성전자', '005930', 'aapl' 등 입력을 야후 티커로 변환."""
    q = (query or "").strip()
    if not q:
        return None
    for table in (KR_STOCKS, US_STOCKS):
        for name, tk in table.items():
            if q.replace(" ", "").lower() == name.replace(" ", "").lower():
                return tk
    if re.fullmatch(r"\d{6}", q):
        for suffix in (".KS", ".KQ"):
            try:
                h = _ticker(q + suffix).history(period="5d")
                if h is not None and not h.empty:
                    return q + suffix
            except Exception:
                pass
        return q + ".KS"
    return q.upper()


def display_name(ticker: str) -> str:
    if ticker in _NAME_BY_TICKER:
        return _NAME_BY_TICKER[ticker]
    try:
        info = _ticker(ticker).info
        return info.get("shortName") or info.get("longName") or ticker
    except Exception:
        return ticker


def fetch_naver_realtime_kr(tickers: list[str], timeout: float = 4.0) -> dict[str, dict]:
    """네이버 금융 실시간 API로 한국 코스피/코스닥 종목의 지연 없는 실시간 시세 일괄 조회."""
    code_to_tk = {tk.split(".")[0]: tk for tk in tickers if is_korean(tk) and re.fullmatch(r"\d{6}", tk.split(".")[0])}
    if not code_to_tk:
        return {}
    codes = list(code_to_tk.keys())
    out: dict[str, dict] = {}
    for i in range(0, len(codes), 40):
        chunk = ",".join(codes[i: i + 40])
        url = f"https://polling.finance.naver.com/api/realtime?query=SERVICE_ITEM:{chunk}"
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                data = json.loads(resp.read().decode("euc-kr", errors="ignore"))
            for area in data.get("result", {}).get("areas", []):
                if area.get("name") != "SERVICE_ITEM":
                    continue
                for d in area.get("datas", []):
                    cd = str(d.get("cd") or "")
                    tk = code_to_tk.get(cd)
                    nv = d.get("nv") or 0
                    if not tk or nv <= 0:
                        continue
                    ov = d.get("ov") or nv
                    hv = d.get("hv") or max(ov, nv)
                    lv = d.get("lv") or min(ov, nv)
                    aq = d.get("aq") or 0
                    pcv = d.get("pcv") or 0
                    out[tk] = {
                        "open": float(ov),
                        "high": float(max(hv, ov, nv)),
                        "low": float(min(lv, ov, nv)),
                        "close": float(nv),
                        "volume": float(aq),
                        "prev_close": float(pcv) if pcv else None,
                        "state": str(d.get("ms") or ""),
                    }
        except Exception:
            continue
    return out


def fetch_naver_realtime_indices(timeout: float = 4.0) -> dict[str, dict]:
    """네이버 금융 실시간 API로 코스피(^KS11)·코스닥(^KQ11) 실시간 지수 조회."""
    url = "https://polling.finance.naver.com/api/realtime?query=SERVICE_INDEX:KOSPI,KOSDAQ"
    out: dict[str, dict] = {}
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("euc-kr", errors="ignore"))
        m = {"KOSPI": "^KS11", "KOSDAQ": "^KQ11"}
        for area in data.get("result", {}).get("areas", []):
            for d in area.get("datas", []):
                tk = m.get(str(d.get("cd") or ""))
                nv = d.get("nv") or 0
                if not tk or nv <= 0:
                    continue
                close = float(nv) / 100.0
                ov = float(d.get("ov") or nv) / 100.0
                hv = float(d.get("hv") or nv) / 100.0
                lv = float(d.get("lv") or nv) / 100.0
                cr = d.get("cr")
                prev_close = None
                if cr is not None:
                    try:
                        # 지수 cr은 부호 포함
                        prev_close = close / (1.0 + float(cr) / 100.0)
                    except Exception:
                        pass
                out[tk] = {
                    "open": ov,
                    "high": max(hv, ov, close),
                    "low": min(lv, ov, close),
                    "close": close,
                    "volume": float(d.get("aq") or 0),
                    "prev_close": prev_close,
                    "state": str(d.get("ms") or ""),
                }
    except Exception:
        pass
    return out


def fetch_us_realtime_batch(tickers: list[str]) -> dict[str, dict]:
    """미국 주식 실시간 시세 일괄 조회 (프리마켓 · 정규장 · 애프터마켓 1분봉 최신 체결가 반영)."""
    uniq = list(dict.fromkeys(tk for tk in tickers if not is_korean(tk)))
    if not uniq:
        return {}
    sess = _get_session()
    try:
        raw = yf.download(
            uniq,
            period="1d",
            interval="1m",
            prepost=True,
            group_by="ticker",
            auto_adjust=True,
            progress=False,
            threads=True,
            session=sess,
        )
    except Exception:
        return {}
    if raw is None or raw.empty:
        return {}

    def _extract(sub: pd.DataFrame) -> dict | None:
        if sub is None or sub.empty or "Close" not in sub.columns:
            return None
        sub = sub.dropna(subset=["Close"])
        sub = sub[sub["Close"] > 0]
        if sub.empty:
            return None
        last_ts = sub.index[-1]
        # 뉴욕 시간 기준 세션 판별
        try:
            et = last_ts.tz_convert("America/New_York") if last_ts.tzinfo else last_ts
        except Exception:
            et = last_ts
        day = et.date()
        today_sub = sub[sub.index.date == last_ts.date()]
        hm = et.hour * 60 + et.minute
        if hm < 9 * 60 + 30:
            sess_lbl = "프리마켓"
        elif hm < 16 * 60:
            sess_lbl = "정규장"
        else:
            sess_lbl = "애프터마켓"
        o = float(today_sub["Open"].iloc[0]) if pd.notna(today_sub["Open"].iloc[0]) else float(today_sub["Close"].iloc[0])
        h = float(today_sub["High"].max())
        l = float(today_sub["Low"].min())
        c = float(today_sub["Close"].iloc[-1])
        v = float(today_sub["Volume"].fillna(0).sum())
        return {
            "open": o,
            "high": max(h, o, c),
            "low": min(l, o, c),
            "close": c,
            "volume": v,
            "prev_close": None,
            "date": day,
            "state": sess_lbl,
            "time_et": et.strftime("%H:%M ET"),
        }

    out: dict[str, dict] = {}
    if len(uniq) == 1:
        sub = raw[uniq[0]] if isinstance(raw.columns, pd.MultiIndex) and uniq[0] in raw.columns.get_level_values(0) else raw
        q = _extract(sub)
        if q:
            out[uniq[0]] = q
        return out
    if isinstance(raw.columns, pd.MultiIndex):
        lv0 = set(raw.columns.get_level_values(0))
        for tk in uniq:
            if tk in lv0:
                q = _extract(raw[tk])
                if q:
                    out[tk] = q
    return out


def apply_live_bar(df: pd.DataFrame, quote: dict | None, tz_hours: int = 9) -> pd.DataFrame:
    """과거 일봉 DataFrame에 최신 실시간 캔들(오늘 봉)을 정확히 덮어쓰거나 추가."""
    if df is None or df.empty or not quote or quote.get("close", 0) <= 0:
        return df
    out = df.copy()
    last_close = float(out["Close"].iloc[-1])
    prev_close = float(out["Close"].iloc[-2]) if len(out) >= 2 else None
    pcv = quote.get("prev_close")

    now_local = dt.datetime.now(dt.timezone(dt.timedelta(hours=tz_hours)))
    today_date = quote.get("date") or now_local.date()
    last_date = out.index[-1].date()

    # 새 거래일 여부 판단
    is_new_day = False
    if last_date < today_date:
        if quote.get("date") is not None:
            is_new_day = True
        elif pcv and last_close > 0 and abs(pcv - last_close) / last_close < 0.015:
            is_new_day = True
        elif quote.get("state") == "OPEN" and (not prev_close or not pcv or abs(pcv - prev_close) / prev_close > 0.015):
            is_new_day = True

    vals = [quote["open"], quote["high"], quote["low"], quote["close"], quote["volume"]]
    if is_new_day:
        ts = pd.Timestamp(today_date)
        if out.index.tz is not None:
            ts = ts.tz_localize(out.index.tz)
        out.loc[ts, ["Open", "High", "Low", "Close", "Volume"]] = vals
    else:
        # 같은 거래일이면 마지막 행 갱신 (기존 정규장 고가/저가/거래량 보존)
        old_o = float(out["Open"].iloc[-1])
        old_h = float(out["High"].iloc[-1])
        old_l = float(out["Low"].iloc[-1])
        old_v = float(out["Volume"].iloc[-1])
        if quote.get("state") in ("프리마켓", "애프터마켓"):
            vals = [old_o, max(old_h, vals[1]), min(old_l, vals[2]), vals[3], max(old_v, vals[4])]
        elif vals[4] <= 0:
            vals[4] = old_v
        out.iloc[-1, out.columns.get_indexer(["Open", "High", "Low", "Close", "Volume"])] = vals
    return out


def _clean_ohlcv(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame()
    cols = [c for c in ("Open", "High", "Low", "Close", "Volume") if c in df.columns]
    if len(cols) < 4:
        return pd.DataFrame()
    d = df[cols].copy()
    if "Volume" not in d:
        d["Volume"] = 0.0
    d = d.dropna(subset=["Open", "High", "Low", "Close"])
    d = d[(d["High"] > 0) & (d["Close"] > 0)]
    d["Volume"] = d["Volume"].fillna(0)
    return d[~d.index.duplicated(keep="last")].sort_index()


def fetch_ohlcv_batch(tickers: list[str], period: str = "2y", interval: str = "1d") -> dict[str, pd.DataFrame]:
    """여러 종목 OHLCV를 yfinance 배치 호출로 한 번에 빠르게 조회."""
    uniq = list(dict.fromkeys(tickers))
    if not uniq:
        return {}
    sess = _get_session()
    try:
        raw = yf.download(
            uniq,
            period=period,
            interval=interval,
            group_by="ticker",
            auto_adjust=True,
            prepost=False,
            progress=False,
            threads=True,
            session=sess,
        )
    except Exception:
        return {}
    if raw is None or raw.empty:
        return {}
    out: dict[str, pd.DataFrame] = {}
    if len(uniq) == 1:
        sub = raw[uniq[0]] if isinstance(raw.columns, pd.MultiIndex) and uniq[0] in raw.columns.get_level_values(0) else raw
        cleaned = _clean_ohlcv(sub)
        if not cleaned.empty:
            out[uniq[0]] = cleaned
        return out
    if isinstance(raw.columns, pd.MultiIndex):
        lv0 = set(raw.columns.get_level_values(0))
        for tk in uniq:
            if tk in lv0:
                cleaned = _clean_ohlcv(raw[tk])
                if not cleaned.empty:
                    out[tk] = cleaned
    return out


def market_session_status() -> str:
    """현재 한국/미국 장 개장 여부(프리·정규·애프터 포함) 안내 배지."""
    now_kst = dt.datetime.now(dt.timezone(dt.timedelta(hours=9)))
    wd_kr = now_kst.weekday()
    hm_kr = now_kst.hour * 60 + now_kst.minute
    tags = []
    if wd_kr < 5 and 9 * 60 <= hm_kr <= 15 * 60 + 30:
        tags.append("🟢 국내장 장중(네이버 실시간)")

    try:
        from zoneinfo import ZoneInfo

        now_et = dt.datetime.now(ZoneInfo("America/New_York"))
    except Exception:
        now_et = dt.datetime.now(dt.timezone(dt.timedelta(hours=-5)))
    wd_us = now_et.weekday()
    hm_us = now_et.hour * 60 + now_et.minute
    if wd_us < 5:
        if 4 * 60 <= hm_us < 9 * 60 + 30:
            tags.append("🟡 미국장 프리마켓(실시간 반영)")
        elif 9 * 60 + 30 <= hm_us < 16 * 60:
            tags.append("🟢 미국장 정규장(실시간 반영)")
        elif 16 * 60 <= hm_us < 20 * 60:
            tags.append("🟡 미국장 애프터마켓(실시간 반영)")

    if not tags:
        return "🌙 국내·미국장 마감 (최신 확정 시세)"
    return " · ".join(tags)


def fetch_us_single_live(ticker: str) -> dict | None:
    """개별 검색 미국 종목/ETF의 최신 실시간 체결가 조회 (2일 1분봉 prepost=True + fast_info 폴백)."""
    t = _ticker(ticker)
    try:
        sub = t.history(period="2d", interval="1m", prepost=True, auto_adjust=True)
        if sub is not None and not sub.empty and "Close" in sub.columns:
            sub = sub.dropna(subset=["Close"])
            sub = sub[sub["Close"] > 0]
            if not sub.empty:
                last_ts = sub.index[-1]
                try:
                    et = last_ts.tz_convert("America/New_York") if last_ts.tzinfo else last_ts
                except Exception:
                    et = last_ts
                day = et.date()
                today_sub = sub[sub.index.date == last_ts.date()]
                hm = et.hour * 60 + et.minute
                sess_lbl = "프리마켓" if hm < 9 * 60 + 30 else ("정규장" if hm < 16 * 60 else "애프터마켓")
                o = float(today_sub["Open"].iloc[0]) if pd.notna(today_sub["Open"].iloc[0]) else float(today_sub["Close"].iloc[0])
                h = float(today_sub["High"].max())
                l = float(today_sub["Low"].min())
                c = float(today_sub["Close"].iloc[-1])
                v = float(today_sub["Volume"].fillna(0).sum())
                return {
                    "open": o,
                    "high": max(h, o, c),
                    "low": min(l, o, c),
                    "close": c,
                    "volume": v,
                    "prev_close": None,
                    "date": day,
                    "state": sess_lbl,
                    "time_et": et.strftime("%H:%M ET"),
                }
    except Exception:
        pass
    # 폴백: fast_info 최신가
    try:
        fi = t.fast_info
        lp = fi.get("lastPrice") or fi.get("regularMarketPrice")
        if lp and float(lp) > 0:
            c = float(lp)
            o = float(fi.get("open") or c)
            h = float(fi.get("dayHigh") or max(o, c))
            l = float(fi.get("dayLow") or min(o, c))
            v = float(fi.get("lastVolume") or 0)
            try:
                from zoneinfo import ZoneInfo

                day = dt.datetime.now(ZoneInfo("America/New_York")).date()
            except Exception:
                day = dt.datetime.now(dt.timezone(dt.timedelta(hours=-5))).date()
            return {
                "open": o,
                "high": max(h, o, c),
                "low": min(l, o, c),
                "close": c,
                "volume": v,
                "prev_close": float(fi.get("previousClose")) if fi.get("previousClose") else None,
                "date": day,
                "state": "실시간",
            }
    except Exception:
        pass
    return None


def fetch_ohlcv(ticker: str, interval: str = "1d", period: str = "2y", live_kr: bool = True, live_us: bool = True) -> pd.DataFrame:
    """OHLCV 데이터 조회.
    - 일봉: 한국은 네이버 실시간, 미국은 2일 1분봉(prepost=True)+fast_info 실시간 반영
    - 미국 분봉: prepost=True로 프리·정규·애프터 최신 체결가까지 포함
    """
    use_prepost = bool(is_intraday(interval) and not is_korean(ticker))
    try:
        df = _ticker(ticker).history(
            period=period, interval=interval, auto_adjust=True, prepost=use_prepost
        )
    except Exception:
        return pd.DataFrame()
    df = _clean_ohlcv(df)
    if df.empty:
        return df
    if interval == "1d":
        if live_kr and is_korean(ticker):
            q = fetch_naver_realtime_kr([ticker]).get(ticker)
            if q:
                df = apply_live_bar(df, q, tz_hours=9)
        elif live_us and not is_korean(ticker) and not ticker.startswith("^") and "=" not in ticker:
            q = fetch_us_single_live(ticker)
            if q:
                df = apply_live_bar(df, q, tz_hours=-5)
    return df


def market_snapshot() -> list[dict]:
    """주요 지수/환율 현황."""
    rows = []
    for name, tk in MARKET_INDICES.items():
        try:
            h = _ticker(tk).history(period="1mo", interval="1d")
            h = h.dropna(subset=["Close"])
            if len(h) < 2:
                continue
            last, prev = float(h["Close"].iloc[-1]), float(h["Close"].iloc[-2])
            ma20 = float(h["Close"].tail(20).mean())
            rows.append(
                {
                    "name": name,
                    "ticker": tk,
                    "last": last,
                    "chg": (last / prev - 1) * 100,
                    "above_ma20": last > ma20,
                }
            )
        except Exception:
            continue
    return rows

