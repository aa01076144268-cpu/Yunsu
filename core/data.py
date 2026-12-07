"""데이터 수집 모듈 (yfinance 기반, 한국/미국 주식 지원)."""
from __future__ import annotations

import re
import threading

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
}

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


def fetch_ohlcv(ticker: str, interval: str = "1d", period: str = "2y") -> pd.DataFrame:
    """OHLCV 데이터 조회. 실패 시 빈 DataFrame."""
    try:
        df = _ticker(ticker).history(
            period=period, interval=interval, auto_adjust=True, prepost=False
        )
    except Exception:
        return pd.DataFrame()
    if df is None or df.empty:
        return pd.DataFrame()
    df = df[["Open", "High", "Low", "Close", "Volume"]].copy()
    df = df.dropna(subset=["Open", "High", "Low", "Close"])
    df = df[(df["High"] > 0) & (df["Close"] > 0)]
    df["Volume"] = df["Volume"].fillna(0)
    df = df[~df.index.duplicated(keep="last")].sort_index()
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

