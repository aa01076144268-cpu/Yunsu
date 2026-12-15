"""송차드 5단계 종목 선별 전략(거래대금 상위 30 → 테마 3개+ 묶기 → 뉴스 재료 → 대장주 → 경고 제외) & 아침 브리핑 알림 모듈."""
from __future__ import annotations

from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import datetime as dt
import json
import re
import urllib.parse
import urllib.request

import yfinance as yf

from .data import _get_session

KST = dt.timezone(dt.timedelta(hours=9))

# 네이버 공식 업종명 → 초보자도 한눈에 보는 핵심 테마(한 단어 그룹) 매핑
INDUSTRY_GROUP_MAP: dict[str, str] = {
    "반도체와반도체장비": "반도체",
    "전자장비와기기": "전자·IT부품",
    "디스플레이장비및부품": "디스플레이",
    "핸드셋": "스마트폰·부품",
    "전기제품": "2차전지·전기",
    "화학": "화학·소재",
    "비철금속": "소재·금속",
    "철강": "철강",
    "기계": "로봇·기계",
    "전기장비": "전력·변압기",
    "우주항공과국방": "방산·우주",
    "조선": "조선",
    "해운사": "해운",
    "항공사": "항공",
    "자동차": "자동차",
    "자동차부품": "자동차·로봇부품",
    "제약": "바이오·제약",
    "생물공학": "바이오·제약",
    "건강관리기술": "의료AI·헬스케어",
    "건강관리장비와용품": "의료기기",
    "IT서비스": "IT서비스·보안",
    "소프트웨어": "소프트웨어·AI",
    "양방향미디어와서비스": "플랫폼·인터넷",
    "게임엔터테인먼트": "게임",
    "방송과엔터테인먼트": "엔터·미디어",
    "은행": "금융·은행",
    "증권": "증권",
    "손해보험": "보험",
    "생명보험": "보험",
    "화장품": "화장품·뷰티",
    "식품": "식품·K푸드",
    "건설": "건설·원전",
    "석유와가스": "에너지·정유",
    "에너지장비및서비스": "신재생·에너지",
    "통신장비": "통신장비",
    "무선통신서비스": "통신",
    "복합기업": "지주·복합",
}

# 종목명에 특정 키워드가 뚜렷하면 보다 직관적인 테마로 보정
KEYWORD_THEME_OVERRIDES: list[tuple[tuple[str, ...], str]] = [
    (("로보틱스", "로봇", "로보티즈", "에스피지", "삼현", "레인보우", "휴림로봇", "뉴로메카", "티로보틱스"), "로봇"),
    (("에코프로", "엘앤에프", "엔켐", "LG에너지", "삼성SDI", "포스코퓨처엠", "금양"), "2차전지"),
    (("한화에어로", "현대로템", "LIG넥스원", "한국항공우주", "한화시스템", "풍산", "쎄트렉아이"), "방산·우주"),
    (("HD현대중공업", "한화오션", "삼성중공업", "HD한국조선", "현대미포", "HJ중공업"), "조선"),
    (("두산에너빌", "한전기술", "우리기술", "비에이치아이", "HD현대일렉", "효성중공업", "LS ELECTRIC", "일진전기"), "원전·전력"),
    (("SK하이닉스", "삼성전자", "한미반도체", "원익", "주성엔지니어", "리노공업", "HPSP", "이오테크닉스", "테크윙", "피에스케이"), "반도체"),
    (("안랩", "엔키화이트", "샌즈랩", "지니언스", "이글루", "드림시큐리티", "코나아이", "삼성에스디에스", "LG씨엔에스"), "IT서비스·보안"),
]

# 밤사이 미국 시장 동일 업종 확인용 섹터 ETF
US_OVERNIGHT_SECTORS: list[tuple[str, str, str]] = [
    ("반도체", "SOXX", "미국 반도체 ETF"),
    ("빅테크·AI", "QQQ", "나스닥100 ETF"),
    ("로봇·AI", "BOTZ", "글로벌 로봇·AI ETF"),
    ("방산·우주", "ITA", "미국 방산·항공 ETF"),
    ("바이오·제약", "XBI", "미국 바이오 ETF"),
    ("금융·은행", "XLF", "미국 금융 ETF"),
    ("에너지·정유", "XLE", "미국 에너지 ETF"),
    ("2차전지", "LIT", "글로벌 리튬·배터리 ETF"),
]

# 3단계 뉴스 재료 분류 키워드
SCHEDULE_KEYWORDS = (
    "예정", "앞두고", "기대", "개최", "박람회", "전시회", "컨퍼런스", "발표 앞",
    "정책", "지원책", "법안", "추진", "승인 기대", "임상 발표", "수출", "이슈",
    "일정", "모멘텀", "개막", "로드맵", "신제품 공개", "출시 예정", "상용화",
)
NUMERIC_KEYWORDS = (
    "실적", "어닝", "영업이익", "매출", "흑자", "사상 최대", "최대 실적",
    "호실적", "수출 증가", "점유율", "가이던스", "목표가 상향", "업황 개선",
    "성장세", "서프라이즈", "수주 잔고", "분기 최대",
)
DONE_KEYWORDS = (
    "공급계약 체결", "계약 체결", "단일판매", "풍문", "루머", "조회공시",
    "유상증자", "전환사채", "CB", "BW", "블록딜", "지분 매각", "현저한 시황변동",
)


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
    """원 단위 금액을 '1조 2,345억' 또는 '1,234억' 형식으로 변환."""
    eok = won / 1e8
    if eok >= 10000:
        jo = int(eok // 10000)
        rem = int(round(eok % 10000))
        return f"{jo}조 {rem:,}억"
    return f"{eok:,.0f}억"


def get_morning_phase_info(now_kst: dt.datetime | None = None) -> dict:
    """현재 한국 시각(KST)에 따른 송차드 하루 플랜 단계 및 자동 거래대금 기준 안내."""
    now = now_kst or dt.datetime.now(KST)
    wd = now.weekday()
    hm = now.hour * 60 + now.minute
    time_str = now.strftime("%Y-%m-%d %H:%M KST")

    if wd >= 5:
        return {
            "phase": "WEEKEND",
            "badge": "🌙 주말 · 전 거래일 복기 모드",
            "guide": "주말에는 직전 거래일의 확정 거래대금 상위 30을 바탕으로 월요일 아침 후보 3~4개를 미리 정리해 두세요.",
            "recommended_min_eok": 1000,
            "elapsed_ratio": 1.0,
            "time_str": time_str,
        }
    if 8 * 60 + 40 <= hm < 9 * 60:
        return {
            "phase": "PREOPEN",
            "badge": "🌅 오전 08:40~09:00 · 장전 확인 타임",
            "guide": "예상체결가에서 어제 골라둔 테마 종목들이 함께 (+)로 시작하는지, 밤사이 미국 동일 업종이 강했는지 확인하세요.",
            "recommended_min_eok": 1000,  # 아직 전일 거래대금 기준 표시
            "elapsed_ratio": 1.0,
            "time_str": time_str,
        }
    if 9 * 60 <= hm < 9 * 60 + 30:
        elapsed_min = max(hm - 9 * 60, 2)
        # 장 초반 30분은 하루 거래대금의 약 15~25%가 집중됨 → 현실적 필터 보정
        rec_eok = max(80, min(500, int(elapsed_min * 15)))
        return {
            "phase": "OPEN_GOLDEN",
            "badge": "⚡ 오전 09:00~09:30 · 장 초반 수급 확인 골든타임",
            "guide": "전날 고른 후보 종목이 오늘도 거래대금 상위에 올라오는지 확인하세요. 확인 안 되면 과감히 패스(매수 금지)!",
            "recommended_min_eok": rec_eok,
            "elapsed_ratio": min(elapsed_min / 390.0, 1.0),
            "time_str": time_str,
        }
    if 9 * 60 + 30 <= hm < 15 * 60 + 30:
        elapsed_min = hm - 9 * 60
        rec_eok = 1000 if elapsed_min >= 180 else max(300, int(1000 * (elapsed_min / 180.0)))
        return {
            "phase": "INTRADAY",
            "badge": "📊 정규장 진행 중 · 실시간 대장주 추적",
            "guide": "거래대금이 계속 유입되는 테마와 장중 흔들릴 때 덜 빠지는 대장주를 추적하세요.",
            "recommended_min_eok": rec_eok,
            "elapsed_ratio": min(elapsed_min / 390.0, 1.0),
            "time_str": time_str,
        }
    return {
        "phase": "EVENING",
        "badge": "🌙 장 마감 후 · 내일 후보 10분 사전 선별 모드",
        "guide": "오늘 확정된 거래대금 상위 30으로 1~5단계를 차분하게 걸러 내일 아침 관심종목 3~4개를 준비하는 최적의 시간입니다.",
        "recommended_min_eok": 1000,
        "elapsed_ratio": 1.0,
        "time_str": time_str,
    }


def _is_excluded_instrument(stock: dict) -> tuple[bool, str]:
    """1단계 제외 대상: ETF, ETN, 스팩(SPAC), 우선주."""
    if stock.get("stockEndType") != "stock":
        return True, str(stock.get("stockEndType") or "ETF/ETN").upper()
    nm = str(stock.get("stockName") or "")
    if "스팩" in nm or "SPAC" in nm.upper():
        return True, "스팩(SPAC)"
    if re.search(r"우[B0-9]?(\(전환\))?$", nm):
        return True, "우선주"
    return False, ""


def _resolve_theme_name(stock_name: str, industry_name: str) -> str:
    for keywords, theme_lbl in KEYWORD_THEME_OVERRIDES:
        if any(kw in stock_name for kw in keywords):
            return theme_lbl
    if industry_name in INDUSTRY_GROUP_MAP:
        return INDUSTRY_GROUP_MAP[industry_name]
    return industry_name or "기타"


def _classify_news_list(news_items: list[dict]) -> dict:
    """3단계 뉴스 재료 성격 분류 (일정 예정 / 실적·숫자 / 단일 공시·끝난 재료 / 확인 필요)."""
    if not news_items:
        return {
            "category": "NO_NEWS",
            "badge": "⚪ 기사 확인 필요",
            "note": "최신 뉴스가 잡히지 않았습니다. 이유 없이 오른 테마는 끝도 알 수 없으니 진입 전 원인을 꼭 확인하세요.",
            "headlines": [],
        }

    sched_hits = 0
    num_hits = 0
    done_hits = 0
    headlines = []

    for it in news_items[:4]:
        title = str(it.get("title") or "").strip()
        if not title:
            continue
        office = str(it.get("officeName") or "")
        oid = str(it.get("officeId") or "")
        aid = str(it.get("articleId") or "")
        dt_raw = str(it.get("datetime") or "")
        dt_fmt = f"{dt_raw[4:6]}.{dt_raw[6:8]} {dt_raw[8:10]}:{dt_raw[10:12]}" if len(dt_raw) >= 12 else ""
        url = f"https://n.news.naver.com/mnews/article/{oid}/{aid}" if (oid and aid) else ""

        tag = "일반"
        if any(k in title for k in DONE_KEYWORDS):
            done_hits += 1
            tag = "단일공시/주의"
        elif any(k in title for k in SCHEDULE_KEYWORDS):
            sched_hits += 1
            tag = "일정/기대감"
        elif any(k in title for k in NUMERIC_KEYWORDS):
            num_hits += 1
            tag = "실적/숫자"

        headlines.append({"title": title, "office": office, "date": dt_fmt, "url": url, "tag": tag})

    if sched_hits >= max(num_hits, done_hits) and sched_hits > 0:
        return {
            "category": "SCHEDULE",
            "badge": "🟢 일정 · 정책 기대감 (지속성 유망)",
            "note": "일정이 남은 재료 성격의 기사가 감지됩니다. 발표 당일은 '목표'가 아니라 '마감일'임을 기억하세요.",
            "headlines": headlines,
        }
    if num_hits > 0 and num_hits >= done_hits:
        return {
            "category": "NUMERIC",
            "badge": "🔵 실적 · 숫자 확인 재료",
            "note": "실적·수출·업황 수치 개선 관련 기사가 확인됩니다. 며칠간 수급이 이어질 가능성이 있습니다.",
            "headlines": headlines,
        }
    if done_hits > 0:
        return {
            "category": "DONE",
            "badge": "🟡 단일 공시 · 풍문 주의 (재료 소멸 체크)",
            "note": "단일 계약 공시·풍문·유증 등 일회성/주의 성격의 기사가 있습니다. 이미 끝난 재료인지 꼭 확인하세요.",
            "headlines": headlines,
        }
    return {
        "category": "GENERAL",
        "badge": "⚪ 일반 테마 뉴스 (지속성 직접 확인)",
        "note": "기사 제목을 눌러 '앞으로 남은 일정/실적'인지 '이미 끝난 뉴스'인지 확인하세요.",
        "headlines": headlines,
    }


def _fetch_stock_detail_bundle(code: str, fetch_news: bool = False) -> dict:
    """개별 종목의 업종코드 + 최근 6일 일봉(연속성/급등 감지용) + (선택) 뉴스 조회."""
    industry_code = ""
    prices = []
    news = []
    try:
        integ = _get_json(f"https://m.stock.naver.com/api/stock/{code}/integration", timeout=4.5)
        industry_code = str(integ.get("industryCode") or "")
    except Exception:
        pass
    try:
        pr = _get_json(f"https://m.stock.naver.com/api/stock/{code}/price?pageSize=6&page=1", timeout=4.5)
        if isinstance(pr, list):
            prices = pr
    except Exception:
        pass
    if fetch_news:
        try:
            nw = _get_json(f"https://m.stock.naver.com/api/news/stock/{code}?pageSize=4&page=1", timeout=4.5)
            if isinstance(nw, list):
                for grp in nw:
                    news.extend(grp.get("items") or [])
        except Exception:
            pass
    return {"industry_code": industry_code, "prices": prices, "news": news}


def fetch_overnight_us_sectors() -> list[dict]:
    """밤사이 미국 동일 업종 ETF 마감 등락률 (오전 08:40 장전 확인용)."""
    tks = [t for _, t, _ in US_OVERNIGHT_SECTORS]
    sess = _get_session()
    out = []
    try:
        raw = yf.download(
            tks,
            period="5d",
            interval="1d",
            group_by="ticker",
            auto_adjust=True,
            progress=False,
            threads=True,
            session=sess,
        )
        for kr_theme, tk, desc in US_OVERNIGHT_SECTORS:
            try:
                sub = raw[tk] if isinstance(raw.columns, type(raw.columns)) and tk in raw.columns.get_level_values(0) else raw
                sub = sub.dropna(subset=["Close"])
                if len(sub) >= 2:
                    c0 = float(sub["Close"].iloc[-1])
                    c1 = float(sub["Close"].iloc[-2])
                    r1 = (c0 / c1 - 1.0) * 100.0
                    dt_lbl = sub.index[-1].strftime("%m/%d")
                    out.append({"theme": kr_theme, "ticker": tk, "desc": desc, "chg": round(r1, 2), "date": dt_lbl})
            except Exception:
                continue
    except Exception:
        pass
    return out


def run_songchard_scan(
    min_value_eok: int | None = None,
    min_theme_count: int = 3,
    top_n: int = 30,
) -> dict:
    """송차드 5단계 전략 전체 실시간 실행."""
    phase_info = get_morning_phase_info()
    eff_min_eok = int(min_value_eok) if min_value_eok is not None else int(phase_info["recommended_min_eok"])
    min_won = eff_min_eok * 100_000_000

    # 병렬 1차 수집: 코스피/코스닥 거래대금 상위 + 업종 목록 + 관리종목 목록
    with ThreadPoolExecutor(max_workers=5) as ex:
        f_kp = ex.submit(_get_json, "https://m.stock.naver.com/api/stocks/priceTop/KOSPI?page=1&pageSize=60")
        f_kq = ex.submit(_get_json, "https://m.stock.naver.com/api/stocks/priceTop/KOSDAQ?page=1&pageSize=60")
        f_ind = ex.submit(_get_json, "https://m.stock.naver.com/api/stocks/industry?page=1&pageSize=100")
        f_mg_kp = ex.submit(_get_json, "https://m.stock.naver.com/api/stocks/management/KOSPI?page=1&pageSize=100")
        f_mg_kq = ex.submit(_get_json, "https://m.stock.naver.com/api/stocks/management/KOSDAQ?page=1&pageSize=100")

        kp_data = f_kp.result() if f_kp else {}
        kq_data = f_kq.result() if f_kq else {}
        try:
            ind_data = f_ind.result()
        except Exception:
            ind_data = {}
        mgmt_codes: set[str] = set()
        for f_mg in (f_mg_kp, f_mg_kq):
            try:
                for s in f_mg.result().get("stocks", []):
                    mgmt_codes.add(str(s.get("itemCode") or ""))
            except Exception:
                pass

    ind_map = {str(g["no"]): str(g["name"]) for g in ind_data.get("groups", [])}

    # 1단계: 코스피 + 코스닥 통합 & ETF/ETN/스팩/우선주 제거 & 최소 거래대금 필터
    raw_combined = []
    excluded_step1 = 0
    for mkt_lbl, payload in (("코스피", kp_data), ("코스닥", kq_data)):
        suffix = ".KS" if mkt_lbl == "코스피" else ".KQ"
        for s in payload.get("stocks", []):
            is_ex, _ = _is_excluded_instrument(s)
            if is_ex:
                excluded_step1 += 1
                continue
            val_won = _parse_int(s.get("accumulatedTradingValueRaw"))
            if val_won < min_won:
                continue
            code = str(s.get("itemCode") or "")
            raw_combined.append(
                {
                    "code": code,
                    "ticker": f"{code}{suffix}",
                    "market": mkt_lbl,
                    "name": str(s.get("stockName") or ""),
                    "price": _parse_int(s.get("closePriceRaw") or s.get("closePrice")),
                    "chg": _parse_float(s.get("fluctuationsRatio")),
                    "val_won": val_won,
                    "val_eok": round(val_won / 1e8, 1),
                    "val_str": str(s.get("accumulatedTradingValueKrwHangeul") or fmt_krw_eok(val_won)),
                    "mcap_won": _parse_int(s.get("marketValueRaw")),
                    "mcap_str": str(s.get("marketValueHangeul") or "-"),
                    "trade_stop": (s.get("tradeStopType") or {}).get("name", "TRADING"),
                    "tradable": str(s.get("tradableStatus") or "tradable"),
                    "local_traded_at": str(s.get("localTradedAt") or ""),
                    "market_status": str(s.get("marketStatus") or ""),
                }
            )

    raw_combined.sort(key=lambda x: -x["val_won"])
    top_stocks = raw_combined[:top_n]
    for rank_i, st_item in enumerate(top_stocks, start=1):
        st_item["rank"] = rank_i

    if not top_stocks:
        return {
            "ok": False,
            "phase": phase_info,
            "min_eok": eff_min_eok,
            "top_stocks": [],
            "themes": [],
            "final_candidates": [],
            "excluded_danger": [],
            "note": f"현재 거래대금 {eff_min_eok:,}억 원 이상 개별 종목이 없습니다. (장 초반이라면 기준 금액을 낮춰 확인해 보세요.)",
        }

    # 2단계 & 5단계용 개별 종목 상세 병렬 조회 (업종 + 최근 6일 가격/거래량)
    with ThreadPoolExecutor(max_workers=12) as ex:
        futs = {s["code"]: ex.submit(_fetch_stock_detail_bundle, s["code"], False) for s in top_stocks}
        bundles = {cd: f.result() for cd, f in futs.items()}

    for s in top_stocks:
        b = bundles.get(s["code"], {})
        ind_name = ind_map.get(b.get("industry_code", ""), "기타")
        s["industry"] = ind_name
        s["theme"] = _resolve_theme_name(s["name"], ind_name)

        prices = b.get("prices") or []
        # 전일 거래대금 추정 & 연속 급등 체크 & 장중 방어력(고가 대비 현재가 유지력)
        prev_val_eok = 0.0
        cum_4d_pct = 0.0
        consec_surge_days = 0
        defense_score = 0.0  # 0~100 (고가 대비 유지력 + 시가 대비 강도)

        if prices:
            p0 = prices[0]
            hi0 = _parse_int(p0.get("highPrice"))
            lo0 = _parse_int(p0.get("lowPrice"))
            op0 = _parse_int(p0.get("openPrice"))
            cl0 = _parse_int(p0.get("closePrice")) or s["price"]
            if hi0 > lo0 > 0:
                # 당일 캔들 내 종가 위치 (1.0이면 고가 마감, 0.0이면 저가 마감)
                defense_score = ((cl0 - lo0) / (hi0 - lo0)) * 70.0 + (30.0 if cl0 >= op0 else 0.0)
            else:
                defense_score = 50.0 + max(min(s["chg"] * 2.0, 30.0), -30.0)

            if len(prices) >= 2:
                p1 = prices[1]
                prev_c = _parse_int(p1.get("closePrice"))
                prev_v = _parse_int(p1.get("accumulatedTradingVolume"))
                prev_val_eok = round((prev_c * prev_v) / 1e8, 1)

            # 최근 4거래일 누적 상승률 & 연속 급등일 계산
            if len(prices) >= 5:
                c_now = _parse_int(prices[0].get("closePrice")) or s["price"]
                c_4ago = _parse_int(prices[4].get("closePrice"))
                if c_4ago > 0:
                    cum_4d_pct = round((c_now / c_4ago - 1.0) * 100.0, 1)
            for px in prices[:4]:
                if _parse_float(px.get("fluctuationsRatio")) >= 10.0:
                    consec_surge_days += 1
                else:
                    break

        s["prev_val_eok"] = prev_val_eok
        s["was_active_yesterday"] = prev_val_eok >= 800.0  # 전일 800억+ 활발한 수급 여부
        s["cum_4d_pct"] = cum_4d_pct
        s["consec_surge_days"] = consec_surge_days
        s["defense_score"] = round(defense_score, 1)

        # 5단계 자동 제외 플래그 판정
        danger_reasons = []
        if s["code"] in mgmt_codes:
            danger_reasons.append("관리종목")
        if s["trade_stop"] not in ("TRADING", "") or s["tradable"] != "tradable":
            danger_reasons.append("거래정지/매매제한")
        if consec_surge_days >= 3 or cum_4d_pct >= 50.0:
            danger_reasons.append(f"단기 연속 급등(4일 {cum_4d_pct:+.1f}%)")
        s["danger_reasons"] = danger_reasons
        s["is_danger"] = len(danger_reasons) > 0

    # 2단계: 같은 테마(업종) 3개 이상 덩어리 묶기
    theme_groups: dict[str, list[dict]] = defaultdict(list)
    for s in top_stocks:
        theme_groups[s["theme"]].append(s)

    themes_out = []
    solo_stocks = []
    for th_name, items in theme_groups.items():
        if len(items) < min_theme_count:
            solo_stocks.extend(items)
            continue

        total_val_eok = sum(x["val_eok"] for x in items)
        avg_chg = sum(x["chg"] for x in items) / len(items)
        pos_cnt = sum(1 for x in items if x["chg"] > 0)
        yest_cnt = sum(1 for x in items if x["was_active_yesterday"])

        # 상승 주도 테마 vs 하락 쏠림(투매) 테마 구분
        is_bull_theme = (avg_chg > 0.3) or (pos_cnt >= max(2, len(items) * 0.6))

        if not is_bull_theme:
            cont_badge = "📉 하락 거래대금 쏠림 (매수 주의)"
            cont_rank = 0
        elif yest_cnt >= 2:
            cont_badge = f"🔥 이틀 연속 수급 유지 · 1순위 후보 (전일 활발 {yest_cnt}종목)"
            cont_rank = 3
        elif yest_cnt == 1:
            cont_badge = "✨ 수급 확산 중 · 유망 후보 (전일 1종목→오늘 확대)"
            cont_rank = 2
        else:
            cont_badge = "🌱 오늘 첫 등장 테마 (관심 등록 후 내일 지속성 확인)"
            cont_rank = 1

        # 4단계: 테마 내 대장주 점수 산출 (상승률 + 거래대금 + 방어력 + 시총/주도력)
        max_val = max(x["val_won"] for x in items) or 1
        max_chg = max(x["chg"] for x in items)
        min_chg = min(x["chg"] for x in items)
        chg_span = (max_chg - min_chg) or 1.0

        for x in items:
            s_chg = ((x["chg"] - min_chg) / chg_span) * 40.0
            s_val = (x["val_won"] / max_val) * 30.0
            s_def = (x["defense_score"] / 100.0) * 30.0
            x["leader_score"] = round(s_chg + s_val + s_def, 1)

        items.sort(key=lambda x: (-x["leader_score"], -x["chg"], -x["val_won"]))

        # 대장주/2등주 라벨 부여 (위험 제외 종목은 건너뛰고 정상 종목 중 선별)
        clean_items = [x for x in items if not x["is_danger"]]
        leader = clean_items[0] if clean_items else items[0]
        runner_up = clean_items[1] if len(clean_items) >= 2 else (items[1] if len(items) >= 2 else None)

        for idx_i, x in enumerate(items):
            if x["is_danger"]:
                x["role"] = f"⛔ 제외 ({', '.join(x['danger_reasons'])})"
            elif x["code"] == leader["code"]:
                x["role"] = "👑 대장주"
            elif runner_up and x["code"] == runner_up["code"]:
                x["role"] = "🥈 2등주 (대장 상한가 시 대안)"
            else:
                x["role"] = f"⚪ {idx_i + 1}등 (진입 비권장)"

        themes_out.append(
            {
                "theme": th_name,
                "count": len(items),
                "total_val_eok": round(total_val_eok, 1),
                "total_val_str": fmt_krw_eok(total_val_eok * 1e8),
                "avg_chg": round(avg_chg, 2),
                "pos_cnt": pos_cnt,
                "yest_cnt": yest_cnt,
                "is_bull": is_bull_theme,
                "cont_badge": cont_badge,
                "cont_rank": cont_rank,
                "leader": leader,
                "runner_up": runner_up,
                "stocks": items,
            }
        )

    themes_out.sort(key=lambda t: (-t["cont_rank"], -t["avg_chg"], -t["total_val_eok"]))

    # 3단계: 유망 테마 대장주·2등주 최신 뉴스 병렬 조회 및 재료 지속성 분류
    news_targets = []
    for th in themes_out[:5]:
        news_targets.append(th["leader"]["code"])
        if th["runner_up"]:
            news_targets.append(th["runner_up"]["code"])
    news_targets = list(dict.fromkeys(news_targets))

    news_by_code: dict[str, list[dict]] = {}
    if news_targets:
        def _fetch_news_only(cd: str) -> list[dict]:
            try:
                nw = _get_json(f"https://m.stock.naver.com/api/news/stock/{cd}?pageSize=4&page=1", timeout=4.5)
                items_n = []
                if isinstance(nw, list):
                    for grp in nw:
                        items_n.extend(grp.get("items") or [])
                return items_n
            except Exception:
                return []

        with ThreadPoolExecutor(max_workers=8) as ex:
            nfuts = {cd: ex.submit(_fetch_news_only, cd) for cd in news_targets}
            news_by_code = {cd: f.result() for cd, f in nfuts.items()}

    for th in themes_out:
        combined_news = news_by_code.get(th["leader"]["code"], [])
        if th["runner_up"]:
            combined_news = combined_news + news_by_code.get(th["runner_up"]["code"], [])[:2]
        th["news_analysis"] = _classify_news_list(combined_news)

    # 최종 후보 3~4종목 압축 (상승 주도 테마의 대장주 우선, 대장주 상한가(>=27%)면 2등주 포함)
    final_candidates = []
    for th in themes_out:
        if not th["is_bull"]:
            continue
        ld = th["leader"]
        if not ld["is_danger"]:
            final_candidates.append({**ld, "theme_badge": th["cont_badge"], "news_badge": th["news_analysis"]["badge"]})
        if th["runner_up"] and not th["runner_up"]["is_danger"]:
            if ld["chg"] >= 26.0 or len(final_candidates) < 4:
                final_candidates.append(
                    {**th["runner_up"], "theme_badge": th["cont_badge"], "news_badge": th["news_analysis"]["badge"]}
                )
        if len(final_candidates) >= 4:
            break

    excluded_danger = [s for s in top_stocks if s["is_danger"]]

    return {
        "ok": True,
        "phase": phase_info,
        "min_eok": eff_min_eok,
        "excluded_step1_count": excluded_step1,
        "top_stocks": top_stocks,
        "themes": themes_out,
        "solo_stocks": solo_stocks,
        "final_candidates": final_candidates[:4],
        "excluded_danger": excluded_danger,
        "note": "",
    }


def format_morning_alert_text(scan: dict, us_sectors: list[dict] | None = None) -> tuple[str, str]:
    """스마트폰 푸시 알림(ntfy / 텔레그램 / 디스코드)용 핵심 요약 텍스트 생성."""
    ph = scan["phase"]
    title = f"[SignalDesk 장초반 수급 브리핑] {ph['time_str']}"
    lines = [
        f"📌 {ph['badge']}",
        f"• 필터: 코스피+코스닥 통합 거래대금 상위 30 (기준 {scan['min_eok']:,}억+)",
        "",
    ]
    bull_themes = [t for t in scan.get("themes", []) if t["is_bull"]]
    if bull_themes:
        lines.append("🔥 돈이 몰린 상승 테마 (3종목 이상):")
        for th in bull_themes[:3]:
            ld = th["leader"]
            lines.append(
                f"  - [{th['theme']}] {th['count']}종목 · 평균 {th['avg_chg']:+.1f}% · 합계 {th['total_val_str']}"
            )
            lines.append(
                f"    👑 대장: {ld['name']} ({ld['chg']:+.1f}%, {ld['val_str']}) | {th['news_analysis']['badge']}"
            )
    else:
        lines.append("⚪ 오늘 상승 주도 테마(3종목 이상)가 뚜렷하지 않습니다. (확인 안 되면 매매 휴식!)")

    cands = scan.get("final_candidates", [])
    if cands:
        lines.append("")
        lines.append("🎯 최종 압축 후보:")
        for c in cands[:4]:
            lines.append(f"  • {c['role']} {c['name']} ({c['code']}) {c['price']:,}원 ({c['chg']:+.1f}% · {c['val_str']})")

    if us_sectors:
        lines.append("")
        us_txt = " / ".join(f"{u['theme']} {u['chg']:+.1f}%" for u in us_sectors[:5])
        lines.append(f"🇺🇸 간밤 미국 섹터: {us_txt}")

    lines.append("")
    lines.append("⚠️ KRX 투자경고·위험·단기과열 표시 여부를 HTS/MTS에서 최종 확인 후 대응하세요.")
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
    """ntfy.sh / Discord Webhook / Telegram Bot으로 실시간 푸시 알림 발송."""
    try:
        if channel == "ntfy":
            topic = re.sub(r"[^a-zA-Z0-9_\-]", "", ntfy_topic.strip())
            if not topic:
                return False, "ntfy 토픽 이름을 입력해 주세요 (영문·숫자·하이픈)."
            url = f"https://ntfy.sh/{topic}"
            req = urllib.request.Request(
                url,
                data=body.encode("utf-8"),
                headers={
                    "Title": title.encode("utf-8").decode("latin-1", errors="ignore") or "SignalDesk Morning Alert",
                    "Priority": "high",
                    "Tags": "chart_with_upwards_trend,bell",
                },
                method="POST",
            )
            # UTF-8 제목 안전하게 본문 첫 줄에 포함
            full_payload = f"{title}\n\n{body}".encode("utf-8")
            req = urllib.request.Request(
                url,
                data=full_payload,
                headers={"Title": "SignalDesk Morning Briefing", "Tags": "chart_with_upwards_trend"},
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
