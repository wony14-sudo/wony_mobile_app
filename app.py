import argparse
import json
import os
import time
import warnings
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta

import FinanceDataReader as fdr
import numpy as np
import pandas as pd
import requests
from bs4 import BeautifulSoup
from tqdm import tqdm

warnings.filterwarnings("ignore")

# ==============================================================================
# 1. 실전 알림봇 기본 설정 및 고수익 복합 검색기 파라미터
# ==============================================================================
WARMUP_DAYS = 450                      # 52주 신고가 및 지표 안정화용 사전 기간
MAX_WORKERS = 16                       # 병렬 데이터 수집 스레드 수
TOP_N_PER_ACCOUNT = 5                  # 계좌별 최대 매수 추천 종목 수 (12주 모멘텀 순)

# 계좌별 유니버스 필터 기준
MIN_MARCAP_STOCK = 300_000_000_000     # 일반계좌(KOSPI/KOSDAQ): 시가총액 3,000억 원 이상
MIN_MARCAP_ETF = 100_000_000_000       # 연금계좌(국내 ETF): 순자산총액 1,000억 원 이상
EXCLUDE_LEVERAGED_INVERSE_ETF = True   # 연금계좌 매수 불가 상품(레버리지·인버스) 자동 제외

# [업그레이드 1] 시장별 주봉 10주선 마켓 타이밍 필터
USE_MARKET_FILTER = True
INDEX_MA_WEEKS = 10

# [업그레이드 2] 고탄력 Parabolic SAR 파라미터
PSAR_AF_START = 0.025
PSAR_AF_STEP = 0.025
PSAR_AF_MAX = 0.25

# [업그레이드 3] 주도주 복합 검색식 필터 (52주 신고가 + 20주선 + 수급 + RSI)
STOCK_MA_WEEKS = 20                    # 20주 이평선 정배열 및 우상향
HIGH_52W_MIN_RATIO = 0.85              # 52주 신고가의 85% 이상 구간만 진입

MIN_WEEKLY_TRADING_VAL_STOCK = 20_000_000_000   # 일반계좌(주식): 주간 거래대금 200억 원 이상
MIN_WEEKLY_TRADING_VAL_ETF = 5_000_000_000      # 연금계좌(국내 ETF): 주간 거래대금 50억 원 이상
MIN_WEEKLY_TRADING_VAL_CRYPTO = 20_000_000_000  # 업비트계좌(코인): 주간 거래대금 200억 원 이상

VOL_SURGE_RATIO = 1.30                 # 직전 10주 평균 거래량 대비 1.3배 이상 돌파
MIN_CANDLE_STRENGTH = 0.60             # 주봉 양봉 종가 위치 강도 60% 이상
RSI_PERIOD = 14
RSI_MIN = 55.0                         # 강한 추세 구간 하한
RSI_MAX = 78.0                         # 단기 극단 과열 상한
MOMENTUM_WEEKS = 12                    # 12주 상대강도 수익률 우선순위 정렬

# [업그레이드 4] 비대칭 손익비 청산 규칙 (트레일링 익절 + 칼손절 + PSAR 이탈)
TRAILING_TRIGGER_PCT = 0.25            # 진입 평단가 대비 +25% 도달 시 트레일링 가동
TRAILING_LOW_WEEKS = 2                 # 트레일링 가동 후 직전 2주 최저가 이탈 시 익절
HARD_STOP_LOSS_PCT = -0.08             # 진입 평단가 대비 -8% 이탈 시 즉시 손절

# 체결 예상 단가 보정 파라미터
SLIPPAGE_RATE = 0.001                  # 편도 슬리피지 (0.1%)
MAX_CHASE_GAP_PCT = 0.025              # 시가 갭상승 허용 상한 (+2.5% 이내 진입 권장)

# 업비트 KRW 마켓 모니터링 대상 (시총 상위 주요 가상화폐)
UPBIT_CRYPTO_LIST = [
    "KRW-BTC", "KRW-ETH", "KRW-XRP", "KRW-SOL", "KRW-DOGE",
    "KRW-ADA", "KRW-TRX", "KRW-AVAX", "KRW-LINK", "KRW-SUI",
    "KRW-XLM", "KRW-HBAR", "KRW-SHIB", "KRW-BCH", "KRW-DOT",
]

# 보유 종목 관리 파일 및 알림 CSV 저장 경로
HOLDINGS_FILE = "holdings.json"
ALERT_CSV_PATH = "latest_screener_alerts.csv"

# 선택 사항: 메신저 알림 연동 (환경변수 또는 직접 값 입력)
TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "")
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID", "")
DISCORD_WEBHOOK_URL = os.getenv("DISCORD_WEBHOOK_URL", "")


# ==============================================================================
# 2. 기술적 지표 계산 함수 (Wilder PSAR & RSI)
# ==============================================================================
def calculate_psar(df: pd.DataFrame, af_start=0.025, af_step=0.025, af_max=0.25) -> pd.Series:
    """Wilder Parabolic SAR (PSAR) 계산 함수"""
    high = df["High"].values
    low = df["Low"].values
    close = df["Close"].values
    n = len(df)
    psar = np.full(n, np.nan)

    if n < 3:
        return pd.Series(psar, index=df.index)

    bull = close[1] >= close[0]
    psar[1] = low[0] if bull else high[0]
    ep = high[1] if bull else low[1]
    af = af_start

    for i in range(2, n):
        prev_psar = psar[i - 1]
        curr_psar = prev_psar + af * (ep - prev_psar)

        if bull:
            curr_psar = min(curr_psar, low[i - 1], low[i - 2])
            if low[i] < curr_psar:
                bull = False
                curr_psar = ep
                ep = low[i]
                af = af_start
            else:
                if high[i] > ep:
                    ep = high[i]
                    af = min(af + af_step, af_max)
        else:
            curr_psar = max(curr_psar, high[i - 1], high[i - 2])
            if high[i] > curr_psar:
                bull = True
                curr_psar = ep
                ep = high[i]
                af = af_start
            else:
                if low[i] < ep:
                    ep = low[i]
                    af = min(af + af_step, af_max)

        psar[i] = curr_psar

    return pd.Series(psar, index=df.index)


def calculate_rsi(close: pd.Series, period: int = 14) -> pd.Series:
    """Wilder 방식(ewm(alpha=1/14)) RSI 계산 함수"""
    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))


# ==============================================================================
# 3. 계좌별 유니버스 조회 (일반계좌: 주식 / 연금계좌: 국내 ETF / 업비트: 가상화폐)
# ==============================================================================
def fetch_naver_marcap(min_marcap_won: int) -> pd.DataFrame:
    """KRX 조회 실패 시 네이버 금융 시가총액 크롤링 Fallback"""
    headers = {"User-Agent": "Mozilla/5.0"}
    min_marcap_eok = min_marcap_won / 1e8
    rows = []

    for sosok, mkt_name in [(0, "KOSPI"), (1, "KOSDAQ")]:
        for page in range(1, 45):
            url = f"https://finance.naver.com/sise/sise_market_sum.naver?sosok={sosok}&page={page}"
            try:
                res = requests.get(url, headers=headers, timeout=10)
                soup = BeautifulSoup(res.text, "lxml")
                trs = soup.select("table.type_2 tbody tr")

                stop_market = False
                for tr in trs:
                    tds = tr.select("td")
                    if len(tds) < 7:
                        continue
                    a_tag = tds[1].select_one("a")
                    if not a_tag or "code=" not in a_tag.get("href", ""):
                        continue

                    code = a_tag["href"].split("code=")[-1].strip()
                    name = a_tag.text.strip()
                    marcap_txt = tds[6].text.strip().replace(",", "")
                    if not marcap_txt.isdigit():
                        continue

                    marcap_eok = int(marcap_txt)
                    if marcap_eok < min_marcap_eok:
                        stop_market = True
                        break

                    rows.append({
                        "Code": code,
                        "Name": name,
                        "Market": mkt_name,
                        "Account": "일반계좌",
                        "Marcap": marcap_eok * 1e8,
                    })

                if stop_market:
                    break
            except Exception:
                break

    return pd.DataFrame(rows)


def load_general_account_stocks(min_marcap: int) -> pd.DataFrame:
    """[일반계좌] KOSPI 및 KOSDAQ 시총 3,000억 원 이상 종목 조회"""
    try:
        krx = fdr.StockListing("KRX")
        code_col = "Code" if "Code" in krx.columns else "Symbol"
        if "Market" in krx.columns:
            krx = krx[krx["Market"].isin(["KOSPI", "KOSDAQ", "KOSDAQ GLOBAL"])].copy()
            krx["Market"] = krx["Market"].replace({"KOSDAQ GLOBAL": "KOSDAQ"})
        else:
            krx["Market"] = "KOSPI"
        krx["Marcap"] = pd.to_numeric(krx["Marcap"], errors="coerce")
        cand = krx[krx["Marcap"] >= min_marcap][[code_col, "Name", "Market", "Marcap"]].copy()
        cand.columns = ["Code", "Name", "Market", "Marcap"]
        cand["Code"] = cand["Code"].astype(str).str.zfill(6)
        cand = cand[cand["Code"].str.match(r"^\d{6}$")].copy()
        cand["Account"] = "일반계좌"
        return cand.drop_duplicates(subset=["Code"]).reset_index(drop=True)
    except Exception:
        df_fb = fetch_naver_marcap(min_marcap)
        return df_fb.drop_duplicates(subset=["Code"]).reset_index(drop=True)


def load_pension_account_etfs(min_marcap: int) -> pd.DataFrame:
    """[연금계좌] 국내 상장 ETF 조회 (연금저축/IRP 매수 불가 레버리지·인버스 제외)"""
    records = []
    try:
        url = "https://finance.naver.com/api/sise/etfItemList.nhn"
        resp = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=8)
        if resp.status_code == 200:
            items = resp.json().get("result", {}).get("etfItemList", [])
            for item in items:
                code = str(item.get("itemcode", "")).strip().zfill(6)
                name = str(item.get("itemname", "")).strip()
                marcap_eok = float(item.get("marketSum", 0) or 0)
                marcap = marcap_eok * 1e8
                if code.isdigit() and marcap >= min_marcap:
                    records.append({
                        "Code": code,
                        "Name": name,
                        "Market": "ETF",
                        "Account": "연금계좌",
                        "Marcap": marcap,
                    })
    except Exception:
        pass

    if not records:
        try:
            df_etf = fdr.StockListing("ETF/KR")
            if df_etf is not None and not df_etf.empty:
                code_col = "Symbol" if "Symbol" in df_etf.columns else "Code"
                for row in df_etf.itertuples(index=False):
                    code = str(getattr(row, code_col)).strip().zfill(6)
                    name = str(getattr(row, "Name")).strip()
                    marcap = float(getattr(row, "Marcap", min_marcap) or min_marcap)
                    if code.isdigit() and marcap >= min_marcap:
                        records.append({
                            "Code": code,
                            "Name": name,
                            "Market": "ETF",
                            "Account": "연금계좌",
                            "Marcap": marcap,
                        })
        except Exception:
            pass

    df = pd.DataFrame(records)
    if df.empty:
        return df

    if EXCLUDE_LEVERAGED_INVERSE_ETF:
        banned_keywords = ("레버리지", "인버스", "2X", "곱버스", "선물인버스")
        df = df[~df["Name"].apply(lambda x: any(kw in x.upper() for kw in banned_keywords))].copy()

    return df.drop_duplicates(subset=["Code"]).reset_index(drop=True)


def load_upbit_account_cryptos() -> pd.DataFrame:
    """[업비트계좌] 업비트 KRW 마켓 모니터링 가상화폐 리스트"""
    rows = []
    for market_code in UPBIT_CRYPTO_LIST:
        sym = market_code.replace("KRW-", "")
        rows.append({
            "Code": market_code,
            "Name": f"{sym}/KRW",
            "Market": "CRYPTO",
            "Account": "업비트계좌",
            "Marcap": np.inf,
        })
    return pd.DataFrame(rows)


# ==============================================================================
# 4. 데이터 수집 및 계좌별 시장 타이밍(10주선) 필터
# ==============================================================================
def fetch_upbit_daily(market_code: str, start_date: str, end_date: str) -> pd.DataFrame:
    """업비트 공개 일봉 API 수집 (KRW 마켓 전용)"""
    start_dt = pd.to_datetime(start_date)
    cursor_dt = pd.to_datetime(end_date) + timedelta(days=1)

    rows = []
    headers = {"Accept": "application/json"}
    for _ in range(5):
        to_str = cursor_dt.strftime("%Y-%m-%dT%H:%M:%S")
        url = f"https://api.upbit.com/v1/candles/days?market={market_code}&to={to_str}&count=200"
        try:
            resp = requests.get(url, headers=headers, timeout=6)
            if resp.status_code != 200:
                break
            batch = resp.json()
            if not batch:
                break
            for item in batch:
                dt = pd.to_datetime(item["candle_date_time_kst"]).normalize()
                rows.append({
                    "Date": dt,
                    "Open": float(item["opening_price"]),
                    "High": float(item["high_price"]),
                    "Low": float(item["low_price"]),
                    "Close": float(item["trade_price"]),
                    "Volume": float(item["candle_acc_trade_volume"]),
                })
            oldest_dt = pd.to_datetime(batch[-1]["candle_date_time_kst"]).normalize()
            if oldest_dt <= start_dt:
                break
            cursor_dt = oldest_dt
            time.sleep(0.06)
        except Exception:
            break

    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows).drop_duplicates(subset=["Date"]).set_index("Date").sort_index()
    return df.loc[start_date:end_date]


def fetch_market_bull_status(end_date: str, ma_weeks: int = 10) -> dict:
    """시장별 주봉 10주선 마켓 타이밍 필터 점검"""
    if not USE_MARKET_FILTER:
        return {"KOSPI": True, "KOSDAQ": True, "ETF": True, "CRYPTO": True}

    fetch_start = (pd.Timestamp(end_date) - timedelta(days=200)).strftime("%Y-%m-%d")
    status = {"KOSPI": False, "KOSDAQ": False, "ETF": False, "CRYPTO": False}

    for mkt, syms in [("KOSPI", ["KS11", "^KS11"]), ("KOSDAQ", ["KQ11", "^KQ11"])]:
        for sym in syms:
            try:
                daily = fdr.DataReader(sym, fetch_start, end_date)
                if daily is not None and not daily.empty:
                    weekly = daily.resample("W-FRI").agg({"Close": "last"}).dropna()
                    weekly["MA"] = weekly["Close"].rolling(window=ma_weeks).mean()
                    status[mkt] = bool(weekly["Close"].iloc[-1] > weekly["MA"].iloc[-1])
                    break
            except Exception:
                continue

    # 연금계좌(국내 ETF)는 KOSPI 주봉 10주선 필터 연동
    status["ETF"] = status["KOSPI"]

    # 업비트계좌(가상화폐)는 KRW-BTC 주봉 10주선 필터 연동
    btc_daily = fetch_upbit_daily("KRW-BTC", fetch_start, end_date)
    if not btc_daily.empty:
        btc_weekly = btc_daily.resample("W-FRI").agg({"Close": "last"}).dropna()
        btc_weekly["MA"] = btc_weekly["Close"].rolling(window=ma_weeks).mean()
        status["CRYPTO"] = bool(btc_weekly["Close"].iloc[-1] > btc_weekly["MA"].iloc[-1])

    return status


# ==============================================================================
# 5. 주봉 복합 검색식 계산 및 매수·매도 선정 사유 생성
# ==============================================================================
def evaluate_weekly_screener(df_w: pd.DataFrame, market: str) -> dict | None:
    """주봉(W-FRI) 기준 복합 검색식 지표 및 매수·매도 선정 사유 계산"""
    if len(df_w) < 55:
        return None

    weekly = df_w.copy()

    # 1) Parabolic SAR (0.025 / 0.25)
    weekly["PSAR"] = calculate_psar(weekly, PSAR_AF_START, PSAR_AF_STEP, PSAR_AF_MAX)
    psar_cross_up = (weekly["Close"].shift(1) <= weekly["PSAR"].shift(1)) & (weekly["Close"] > weekly["PSAR"])
    psar_cross_down = (weekly["Close"].shift(1) >= weekly["PSAR"].shift(1)) & (weekly["Close"] < weekly["PSAR"])

    # 2) 20주 이평선 정배열 및 우상향
    weekly["MA20_W"] = weekly["Close"].rolling(window=STOCK_MA_WEEKS).mean()
    cond_ma20 = (weekly["Close"] > weekly["MA20_W"]) & (weekly["MA20_W"] > weekly["MA20_W"].shift(1))

    # 3) 52주 신고가 대비 85% 이상 주도주 필터
    weekly["High_52W"] = weekly["High"].rolling(window=52, min_periods=26).max()
    cond_52w = weekly["Close"] >= (weekly["High_52W"] * HIGH_52W_MIN_RATIO)

    # 4) 거래대금 + 거래량 급증 + 강한 양봉 마감
    weekly["Trading_Val"] = weekly["Close"] * weekly["Volume"]
    weekly["Avg_Vol_10W"] = weekly["Volume"].rolling(window=10).mean().shift(1)
    candle_range = (weekly["High"] - weekly["Low"]).replace(0, np.nan)
    weekly["Candle_Strength"] = ((weekly["Close"] - weekly["Low"]) / candle_range).fillna(0.5)

    if market == "ETF":
        min_val_req = MIN_WEEKLY_TRADING_VAL_ETF
    elif market == "CRYPTO":
        min_val_req = MIN_WEEKLY_TRADING_VAL_CRYPTO
    else:
        min_val_req = MIN_WEEKLY_TRADING_VAL_STOCK

    cond_supply = (
        (weekly["Trading_Val"] >= min_val_req)
        & (weekly["Volume"] >= weekly["Avg_Vol_10W"] * VOL_SURGE_RATIO)
        & (weekly["Close"] > weekly["Open"])
        & (weekly["Candle_Strength"] >= MIN_CANDLE_STRENGTH)
    )

    # 5) 주봉 RSI(14) 추세 적정 구간
    weekly["RSI_14"] = calculate_rsi(weekly["Close"], RSI_PERIOD)
    cond_rsi = (weekly["RSI_14"] >= RSI_MIN) & (weekly["RSI_14"] <= RSI_MAX)

    # 6) 12주 모멘텀 순위 점수 및 트레일링용 직전 2주 최저가
    weekly["Mom_12W"] = weekly["Close"].pct_change(MOMENTUM_WEEKS)
    weekly["Prev_2W_Low"] = weekly["Low"].rolling(window=TRAILING_LOW_WEEKS).min().shift(1)

    weekly["Buy_Signal"] = (
        psar_cross_up
        & cond_ma20
        & cond_52w
        & cond_supply
        & cond_rsi
        & weekly["Mom_12W"].notna()
    )
    weekly["Sell_Signal"] = psar_cross_down

    row = weekly.iloc[-1]
    close_px = float(row["Close"])
    psar_px = float(row["PSAR"])
    ma20_px = float(row["MA20_W"])
    high_52w_px = float(row["High_52W"])
    t_val_eok = float(row["Trading_Val"]) / 1e8
    vol_mult = float(row["Volume"] / row["Avg_Vol_10W"]) if pd.notna(row["Avg_Vol_10W"]) and row["Avg_Vol_10W"] > 0 else 0.0
    c_str = float(row["Candle_Strength"])
    rsi_val = float(row["RSI_14"]) if pd.notna(row["RSI_14"]) else np.nan
    mom_12w_pct = float(row["Mom_12W"]) * 100.0 if pd.notna(row["Mom_12W"]) else 0.0
    pct_52w = (close_px / high_52w_px * 100.0) if high_52w_px > 0 else 0.0
    prev_2w_low = float(row["Prev_2W_Low"]) if pd.notna(row["Prev_2W_Low"]) else np.nan

    is_buy = bool(row["Buy_Signal"])
    is_psar_sell = bool(row["Sell_Signal"])

    # 권장 진입 평단가 (다음 주 첫 거래일 시가 체결 가정: 기준 종가 + 0.1% 슬리피지)
    rec_entry_price = close_px * (1.0 + SLIPPAGE_RATE)
    max_limit_price = close_px * (1.0 + MAX_CHASE_GAP_PCT)
    stop_loss_price = rec_entry_price * (1.0 + HARD_STOP_LOSS_PCT)

    buy_reason = ""
    if is_buy:
        buy_reason = (
            f"주봉 PSAR({psar_px:,.0f}) 상향 돌파 + 20주선({ma20_px:,.0f}) 우상향 | "
            f"52주고가 대비 {pct_52w:.1f}% | 거래량 {vol_mult:.2f}배(거래대금 {t_val_eok:,.0f}억) | "
            f"양봉강도 {c_str:.2f} | RSI(14) {rsi_val:.1f}"
        )

    return {
        "as_of_date": weekly.index[-1].strftime("%Y-%m-%d"),
        "close": close_px,
        "psar": psar_px,
        "ma20": ma20_px,
        "prev_2w_low": prev_2w_low,
        "rsi14": rsi_val,
        "trading_val_eok": round(t_val_eok, 1),
        "vol_mult": round(vol_mult, 2),
        "pct_52w": round(pct_52w, 1),
        "mom_12w_pct": round(mom_12w_pct, 2),
        "is_buy": is_buy,
        "is_psar_sell": is_psar_sell,
        "buy_reason": buy_reason,
        "rec_entry_price": rec_entry_price,
        "max_limit_price": max_limit_price,
        "stop_loss_price": stop_loss_price,
    }


def _worker_scan_ticker(task: tuple):
    """병렬 워커: 단일 종목 수집 -> 주봉 변환 -> 검색식 판정"""
    code, name, market, account, fetch_start, end_date = task
    try:
        if market == "CRYPTO":
            daily = fetch_upbit_daily(code, fetch_start, end_date)
        else:
            daily = fdr.DataReader(code, fetch_start, end_date)

        if daily is None or len(daily) < 100:
            return None

        weekly = daily.resample("W-FRI").agg({
            "Open": "first",
            "High": "max",
            "Low": "min",
            "Close": "last",
            "Volume": "sum",
        }).dropna()

        res = evaluate_weekly_screener(weekly, market)
        if res is None:
            return None

        res["code"] = code
        res["name"] = name
        res["market"] = market
        res["account"] = account
        return res
    except Exception:
        return None


# ==============================================================================
# 6. 보유 종목(진입 평단가 기준) 관리 및 매도(청산) 신호 판정
# ==============================================================================
def load_holdings() -> list:
    """holdings.json에서 계좌별 보유 종목 및 진입 평단가 로드"""
    if not os.path.exists(HOLDINGS_FILE):
        sample = [
            {
                "account": "일반계좌",
                "market": "KOSPI",
                "code": "005930",
                "name": "삼성전자(예시-수정후사용)",
                "entry_date": "2026-10-05",
                "entry_price": 75000.0,
                "peak_price": 79000.0,
                "quantity": 10,
            }
        ]
        with open(HOLDINGS_FILE, "w", encoding="utf-8") as f:
            json.dump(sample, f, ensure_ascii=False, indent=2)
        print(f"  [안내] '{HOLDINGS_FILE}' 파일이 없어 예시 1건을 생성했습니다. 실제 보유 종목과 진입 평단가를 등록해 주세요.")
        return sample

    with open(HOLDINGS_FILE, "r", encoding="utf-8") as f:
        return json.load(f)


def save_holdings(holdings: list):
    """holdings.json 저장"""
    with open(HOLDINGS_FILE, "w", encoding="utf-8") as f:
        json.dump(holdings, f, ensure_ascii=False, indent=2)


def add_holding_cli(account: str, code: str, entry_price: float, quantity: float, entry_date: str | None = None):
    """CLI 명령으로 신규 매수 체결 종목 및 진입 평단가 등록"""
    code = code.strip().upper()
    if account == "업비트계좌" and not code.startswith("KRW-"):
        code = f"KRW-{code}"
    elif account in ("일반계좌", "연금계좌") and code.isdigit():
        code = code.zfill(6)

    market = "CRYPTO" if account == "업비트계좌" else ("ETF" if account == "연금계좌" else "KOSPI")
    name = code

    if market != "CRYPTO":
        try:
            df_list = fdr.StockListing("KRX" if market == "KOSPI" else "ETF/KR")
            code_col = "Code" if "Code" in df_list.columns else "Symbol"
            matched = df_list[df_list[code_col].astype(str).str.zfill(6) == code]
            if not matched.empty:
                name = str(matched.iloc[0]["Name"])
                if "Market" in matched.columns and market != "ETF":
                    market = str(matched.iloc[0]["Market"])
        except Exception:
            pass
    else:
        name = f"{code.replace('KRW-', '')}/KRW"

    holdings = load_holdings()
    holdings = [h for h in holdings if not (h["code"] == code and h["account"] == account)]
    holdings.append({
        "account": account,
        "market": market,
        "code": code,
        "name": name,
        "entry_date": entry_date or datetime.now().strftime("%Y-%m-%d"),
        "entry_price": float(entry_price),
        "peak_price": float(entry_price),
        "quantity": float(quantity),
    })
    save_holdings(holdings)
    print(f"[등록 완료] {account} | {name}({code}) | 진입 평단가: {entry_price:,.2f}원 | 수량: {quantity}")


def remove_holding_cli(code: str):
    """CLI 명령으로 청산 완료 종목 삭제"""
    code = code.strip().upper()
    holdings = load_holdings()
    new_holdings = [h for h in holdings if h["code"] != code and h["code"].zfill(6) != code.zfill(6)]
    save_holdings(new_holdings)
    print(f"[삭제 완료] 종목코드 '{code}' 보유 목록에서 제거되었습니다.")


def evaluate_holdings_for_sell(holdings: list, scanned_map: dict, fetch_start: str, end_date: str) -> tuple[list, list]:
    """보유 종목의 진입 평단가 대비 수익률 및 매도(청산) 신호 판정"""
    sell_alerts = []
    keep_list = []
    updated_holdings = []

    for h in holdings:
        code = h["code"]
        account = h["account"]
        market = h.get("market", "CRYPTO" if account == "업비트계좌" else ("ETF" if account == "연금계좌" else "KOSPI"))
        entry_price = float(h["entry_price"])
        peak_price = max(float(h.get("peak_price", entry_price)), entry_price)
        qty = float(h.get("quantity", 0))

        info = scanned_map.get(code)
        if info is None:
            info = _worker_scan_ticker((code, h["name"], market, account, fetch_start, end_date))

        if info is None or entry_price <= 0:
            updated_holdings.append(h)
            continue

        close_px = info["close"]
        psar_px = info["psar"]
        prev_2w_low = info["prev_2w_low"]
        peak_price = max(peak_price, close_px)
        h["peak_price"] = peak_price

        ret_pct = (close_px / entry_price - 1.0) * 100.0
        peak_ret_pct = (peak_price / entry_price - 1.0) * 100.0
        rec_exit_price = close_px * (1.0 - SLIPPAGE_RATE)
        stop_px = entry_price * (1.0 + HARD_STOP_LOSS_PCT)

        hard_stop = (close_px / entry_price - 1.0) <= HARD_STOP_LOSS_PCT
        trailing_exit = (
            ((peak_price / entry_price - 1.0) >= TRAILING_TRIGGER_PCT)
            and (not np.isnan(prev_2w_low))
            and (close_px < prev_2w_low)
        )
        psar_exit = bool(info["is_psar_sell"]) or (close_px < psar_px)

        sell_reason = ""
        if hard_stop:
            sell_reason = (
                f"[손절(-8%) 도달] 진입 평단가({entry_price:,.0f}원) 대비 {ret_pct:+.2f}% 하락 "
                f"(손절 기준가 {stop_px:,.0f}원 이탈)"
            )
        elif trailing_exit:
            sell_reason = (
                f"[트레일링 익절] 진입 평단가({entry_price:,.0f}원) 대비 최고 {peak_ret_pct:+.2f}% 달성 후 "
                f"직전 2주 최저가({prev_2w_low:,.0f}원) 하향 이탈"
            )
        elif psar_exit:
            sell_reason = (
                f"[PSAR 하향 이탈] 주봉 종가({close_px:,.0f}원)가 Wilder PSAR({psar_px:,.0f}원) 하향 이탈 "
                f"(진입 평단가 대비 {ret_pct:+.2f}%)"
            )

        record = {
            "account": account,
            "market": market,
            "code": code,
            "name": h["name"],
            "entry_date": h.get("entry_date", "-"),
            "entry_price": entry_price,
            "current_price": close_px,
            "rec_exit_price": rec_exit_price,
            "return_pct": round(ret_pct, 2),
            "peak_return_pct": round(peak_ret_pct, 2),
            "stop_loss_price": stop_px,
            "psar": psar_px,
            "prev_2w_low": prev_2w_low,
            "quantity": qty,
            "sell_reason": sell_reason,
        }

        if sell_reason:
            sell_alerts.append(record)
        else:
            keep_list.append(record)

        updated_holdings.append(h)

    save_holdings(updated_holdings)
    return sell_alerts, keep_list


# ==============================================================================
# 7. 알림 발송 및 계좌별 리포트 출력
# ==============================================================================
def format_price(px: float, market: str) -> str:
    """자산군별 원화 가격 포맷팅"""
    if market == "CRYPTO" and px < 1000:
        return f"{px:,.2f}원"
    return f"{px:,.0f}원"


def send_messenger_alerts(text_message: str):
    """텔레그램 또는 디스코드 웹훅이 설정된 경우 알림 메시지 발송"""
    if TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID:
        url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendMessage"
        for chunk in [text_message[i:i + 3800] for i in range(0, len(text_message), 3800)]:
            try:
                requests.post(url, json={"chat_id": TELEGRAM_CHAT_ID, "text": chunk}, timeout=8)
            except Exception as e:
                print(f"  [경고] 텔레그램 발송 실패: {e}")

    if DISCORD_WEBHOOK_URL:
        for chunk in [text_message[i:i + 1900] for i in range(0, len(text_message), 1900)]:
            try:
                requests.post(DISCORD_WEBHOOK_URL, json={"content": f"```\n{chunk}\n```"}, timeout=8)
            except Exception as e:
                print(f"  [경고] 디스코드 발송 실패: {e}")


def run_alert_bot():
    t0 = time.perf_counter()
    end_date = datetime.now().strftime("%Y-%m-%d")
    fetch_start = (pd.Timestamp(end_date) - timedelta(days=WARMUP_DAYS)).strftime("%Y-%m-%d")

    print("=" * 92)
    print(f" [고수익 PSAR 복합 검색기] 계좌별(일반 · 연금 · 업비트) 실전 매매 알림봇 ({end_date})")
    print("=" * 92)

    # 1. 시장별 10주선 추세 필터 점검
    print("\n[1/4] 계좌별 시장 추세 필터(주봉 10주선 상회 여부) 점검 중...")
    bull_status = fetch_market_bull_status(end_date, INDEX_MA_WEEKS)
    print(
        f"  - 일반계좌(KOSPI): {'상승장(ON)' if bull_status['KOSPI'] else '하락장(OFF - 신규매수 보류)'} | "
        f"일반계좌(KOSDAQ): {'상승장(ON)' if bull_status['KOSDAQ'] else '하락장(OFF - 신규매수 보류)'}"
    )
    print(
        f"  - 연금계좌(국내ETF): {'상승장(ON)' if bull_status['ETF'] else '하락장(OFF - 신규매수 보류)'} | "
        f"업비트계좌(BTC기준): {'상승장(ON)' if bull_status['CRYPTO'] else '하락장(OFF - 신규매수 보류)'}"
    )

    # 2. 계좌별 유니버스 조회
    print("\n[2/4] 계좌별 유니버스 조회 중...")
    df_stocks = load_general_account_stocks(MIN_MARCAP_STOCK)
    df_etfs = load_pension_account_etfs(MIN_MARCAP_ETF)
    df_cryptos = load_upbit_account_cryptos()

    print(f"  - 일반계좌 대상 (KOSPI/KOSDAQ 시총 3,000억↑): {len(df_stocks)}종목")
    print(f"  - 연금계좌 대상 (국내 ETF 순자산 1,000억↑, 레버리지·인버스 제외): {len(df_etfs)}종목")
    print(f"  - 업비트계좌 대상 (KRW 마켓 시총 상위): {len(df_cryptos)}종목")

    universe_df = pd.concat([df_stocks, df_etfs, df_cryptos], ignore_index=True)
    tasks = [
        (row.Code, row.Name, row.Market, row.Account, fetch_start, end_date)
        for row in universe_df.itertuples(index=False)
    ]

    # 3. 병렬 주봉 복합 검색식 스캔
    print(f"\n[3/4] 주봉(W-FRI) 복합 검색식 전수 스캔 중 ({MAX_WORKERS}스레드)...")
    scanned_map = {}
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        futures = [executor.submit(_worker_scan_ticker, t) for t in tasks]
        for fut in tqdm(as_completed(futures), total=len(futures), desc="  주봉 검색식 스캔"):
            res = fut.result()
            if res is not None:
                scanned_map[res["code"]] = res

    buy_recommendations = {"일반계좌": [], "연금계좌": [], "업비트계좌": []}
    for res in scanned_map.values():
        if not res["is_buy"]:
            continue
        if not bull_status.get(res["market"], False):
            continue
        buy_recommendations[res["account"]].append(res)

    for acc in buy_recommendations:
        buy_recommendations[acc].sort(key=lambda x: x["mom_12w_pct"], reverse=True)
        buy_recommendations[acc] = buy_recommendations[acc][:TOP_N_PER_ACCOUNT]

    # 4. 보유 종목(진입 평단가 기준) 매도 신호 판정
    print("\n[4/4] 보유 종목(진입 평단가 기준) 매도 신호 점검 및 리포트 생성...")
    holdings = load_holdings()
    sell_alerts, keep_list = evaluate_holdings_for_sell(holdings, scanned_map, fetch_start, end_date)

    # 통합 리포트 작성
    lines = []
    lines.append(f"📢 [PSAR 복합 검색기] 계좌별 매수 · 매도 알림 리포트 ({end_date})")
    lines.append(
        f"시장 추세(10주선) -> 일반(KOSPI:{'ON' if bull_status['KOSPI'] else 'OFF'}/KOSDAQ:{'ON' if bull_status['KOSDAQ'] else 'OFF'}) | "
        f"연금(ETF:{'ON' if bull_status['ETF'] else 'OFF'}) | 업비트(BTC:{'ON' if bull_status['CRYPTO'] else 'OFF'})"
    )
    lines.append("-" * 88)

    # [Part A] 계좌별 신규 매수 추천
    csv_rows = []
    for account_name in ["일반계좌", "연금계좌", "업비트계좌"]:
        recs = buy_recommendations[account_name]
        lines.append(f"\n🟢 [{account_name}] 신규 매수 추천 ({len(recs)}종목)")
        if not recs:
            lines.append("  - 현재 시장 10주선 필터 및 PSAR 복합 검색식 조건을 통과한 신규 매수 종목이 없습니다.")
            continue

        for rank, r in enumerate(recs, start=1):
            c_str = format_price(r["close"], r["market"])
            e_str = format_price(r["rec_entry_price"], r["market"])
            lim_str = format_price(r["max_limit_price"], r["market"])
            sl_str = format_price(r["stop_loss_price"], r["market"])
            lines.append(
                f"  {rank}. {r['name']} ({r['code']} | {r['market']}) | 12주모멘텀: {r['mom_12w_pct']:+.2f}%"
            )
            lines.append(
                f"     · 진입 평단가: 권장 진입 평단가 {e_str} (기준종가 {c_str}, 매수상한 {lim_str}, 손절가 {sl_str})"
            )
            lines.append(f"     · 선정 사유: {r['buy_reason']}")

            csv_rows.append({
                "구분": "매수추천",
                "계좌": account_name,
                "시장": r["market"],
                "종목코드": r["code"],
                "종목명": r["name"],
                "기준종가": round(r["close"], 2),
                "진입평단가(권장/보유)": round(r["rec_entry_price"], 2),
                "상한가_또는_예상청산가": round(r["max_limit_price"], 2),
                "수익률_또는_12주모멘텀(%)": r["mom_12w_pct"],
                "선정사유": r["buy_reason"],
            })

    # [Part B] 보유 종목 매도 추천
    lines.append("\n" + "-" * 88)
    lines.append(f"🔴 [보유 종목 매도(청산) 추천] ({len(sell_alerts)}종목)")
    if not sell_alerts:
        lines.append("  - 진입 평단가 기준 손절(-8%), 트레일링 익절(+25% 후 2주저가 이탈), PSAR 이탈에 해당하는 매도 종목이 없습니다.")
    else:
        for idx_s, s in enumerate(sell_alerts, start=1):
            ep_str = format_price(s["entry_price"], s["market"])
            cp_str = format_price(s["current_price"], s["market"])
            ex_str = format_price(s["rec_exit_price"], s["market"])
            lines.append(
                f"  {idx_s}. [{s['account']}] {s['name']} ({s['code']}) | 수익률: {s['return_pct']:+.2f}%"
            )
            lines.append(
                f"     · 진입 평단가 및 청산가: 진입 평단가 {ep_str} -> 현재가 {cp_str} (예상 청산가 {ex_str})"
            )
            lines.append(f"     · 선정 사유: {s['sell_reason']}")

            csv_rows.append({
                "구분": "매도추천",
                "계좌": s["account"],
                "시장": s["market"],
                "종목코드": s["code"],
                "종목명": s["name"],
                "기준종가": round(s["current_price"], 2),
                "진입평단가(권장/보유)": round(s["entry_price"], 2),
                "상한가_또는_예상청산가": round(s["rec_exit_price"], 2),
                "수익률_또는_12주모멘텀(%)": s["return_pct"],
                "선정사유": s["sell_reason"],
            })

    # [Part C] 보유 유지(HOLD) 종목 현황
    lines.append("\n" + "-" * 88)
    lines.append(f"🔵 [보유 유지(HOLD) 모니터링 현황] ({len(keep_list)}종목)")
    if not keep_list:
        lines.append("  - 현재 보유 유지 중인 종목이 없습니다.")
    else:
        for k in keep_list:
            ep_str = format_price(k["entry_price"], k["market"])
            cp_str = format_price(k["current_price"], k["market"])
            sl_str = format_price(k["stop_loss_price"], k["market"])
            psar_str = format_price(k["psar"], k["market"])
            lines.append(
                f"  · [{k['account']}] {k['name']}({k['code']}) | "
                f"진입 평단가: {ep_str} | 현재가: {cp_str} ({k['return_pct']:+.2f}%) | "
                f"손절선: {sl_str} | PSAR 방어선: {psar_str}"
            )

    report_text = "\n".join(lines)
    print("\n" + report_text)

    if csv_rows:
        pd.DataFrame(csv_rows).to_csv(ALERT_CSV_PATH, index=False, encoding="utf-8-sig")
        print(f"\n  -> 알림 상세 내역 CSV 저장 완료: {os.path.abspath(ALERT_CSV_PATH)}")

    send_messenger_alerts(report_text)
    print(f"  -> 전체 스캔 및 알림 처리 완료 ({time.perf_counter() - t0:.2f}초 소요)")


# ==============================================================================
# 8. CLI 진입점 (스캔 실행 / 보유 종목 및 진입 평단가 등록·삭제)
# ==============================================================================
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="PSAR 복합 검색기 계좌별(일반/연금/업비트) 매매 알림봇")
    parser.add_argument(
        "--add",
        nargs=4,
        metavar=("ACCOUNT", "CODE", "ENTRY_PRICE", "QUANTITY"),
        help="보유 종목 등록 예: --add 일반계좌 005930 75000 50 / --add 연금계좌 360750 18500 100 / --add 업비트계좌 KRW-BTC 135000000 0.05",
    )
    parser.add_argument(
        "--remove",
        metavar="CODE",
        help="청산 완료된 보유 종목 삭제 예: --remove 005930",
    )
    args = parser.parse_args()

    if args.add:
        acc_arg, code_arg, price_arg, qty_arg = args.add
        if acc_arg not in ("일반계좌", "연금계좌", "업비트계좌"):
            raise ValueError("ACCOUNT는 '일반계좌', '연금계좌', '업비트계좌' 중 하나여야 합니다.")
        add_holding_cli(acc_arg, code_arg, float(price_arg), float(qty_arg))
    elif args.remove:
        remove_holding_cli(args.remove)
    else:
        run_alert_bot()
