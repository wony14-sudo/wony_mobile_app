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
import streamlit as st
from bs4 import BeautifulSoup

warnings.filterwarnings("ignore")

# ==============================================================================
# 0. 페이지 기본 설정 (모바일 화면 최적화)
# ==============================================================================
st.set_page_config(
    page_title="S2 주도주 매매 알림봇",
    page_icon="📈",
    layout="centered",
)

# ==============================================================================
# 1. 검색기 및 매매 전략 파라미터 (S2: VCP · 52주 신고가 모멘텀 돌파)
# ==============================================================================
WARMUP_DAYS = 450
MAX_WORKERS = 16
TOP_N_PER_ACCOUNT = 5

# 계좌별 유니버스 시가총액 기준
MIN_MARCAP_STOCK = 300_000_000_000     # 일반계좌(KOSPI/KOSDAQ): 3,000억 원 이상
MIN_MARCAP_ETF = 100_000_000_000       # 연금계좌(국내 ETF): 순자산 1,000억 원 이상
EXCLUDE_LEVERAGED_INVERSE_ETF = True   # 연금계좌 매수 불가(레버리지·인버스) 제외

# 시장 추세 필터 (주봉 10주 이평선)
INDEX_MA_WEEKS = 10

# Wilder PSAR 파라미터 (추세 유지 및 이탈 청산 기준)
PSAR_AF_START = 0.025
PSAR_AF_STEP = 0.025
PSAR_AF_MAX = 0.25

# S2(VCP · 52주 신고가 돌파) 핵심 조건
BB_PERIOD = 20
BB_STD = 2.0
VCP_SQUEEZE_MULT = 1.35                # 직전 12주 최저 밴드폭 대비 1.35배 이내 수축
HIGH_52W_RATIO = 0.95                  # 52주 신고가 대비 95% 이상

MIN_WEEKLY_VAL_STOCK = 30_000_000_000  # 일반계좌(주식): 주간 거래대금 300억 원 이상
MIN_WEEKLY_VAL_ETF = 5_000_000_000     # 연금계좌(ETF): 주간 거래대금 50억 원 이상
MIN_WEEKLY_VAL_CRYPTO = 30_000_000_000 # 업비트계좌(코인): 주간 거래대금 300억 원 이상

VOL_SURGE_RATIO = 1.8                  # 직전 10주 평균 거래량 대비 1.8배 이상
MIN_CANDLE_STRENGTH = 0.65             # 양봉 캔들 강도 0.65 이상
RSI_PERIOD = 14
RSI_LOWER = 58.0
RSI_UPPER = 82.0
MOMENTUM_WEEKS = 12

# 청산 및 주문 가이드 파라미터
STOP_LOSS_PCT = -0.08                  # 손절 (-8.0%)
TRAILING_TRIGGER_PCT = 0.25            # 트레일링 익절 활성화 (+25.0%)
TRAILING_LOW_WEEKS = 2                 # 직전 2주 최저가 이탈 시 익절
SLIPPAGE_RATE = 0.001                  # 예상 체결 슬리피지 (0.1%)
MAX_CHASE_GAP_PCT = 0.025              # 시가 갭상승 허용 상한 (+2.5%)

# 업비트 KRW 마켓 주요 모니터링 대상
UPBIT_CRYPTO_LIST = [
    "KRW-BTC", "KRW-ETH", "KRW-XRP", "KRW-SOL", "KRW-DOGE",
    "KRW-ADA", "KRW-TRX", "KRW-AVAX", "KRW-LINK", "KRW-SUI",
    "KRW-XLM", "KRW-HBAR", "KRW-SHIB", "KRW-BCH", "KRW-DOT",
]

HOLDINGS_FILE = "holdings.json"


# ==============================================================================
# 2. 기술적 지표 계산 함수 (Wilder PSAR & RSI)
# ==============================================================================
def calculate_psar(df: pd.DataFrame, af_start=0.025, af_step=0.025, af_max=0.25) -> pd.Series:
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
    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))


# ==============================================================================
# 3. 계좌별 유니버스 조회 (일반계좌: 주식 / 연금계좌: 국내 ETF / 업비트: 코인)
# ==============================================================================
def fetch_naver_marcap(min_marcap_won: int) -> pd.DataFrame:
    headers = {"User-Agent": "Mozilla/5.0"}
    min_marcap_eok = min_marcap_won / 1e8
    rows = []

    for sosok, mkt_name in [(0, "KOSPI"), (1, "KOSDAQ")]:
        for page in range(1, 45):
            url = f"https://finance.naver.com/sise/sise_market_sum.naver?sosok={sosok}&page={page}"
            try:
                res = requests.get(url, headers=headers, timeout=10)
                soup = BeautifulSoup(res.text, "html.parser")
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


@st.cache_data(ttl=3600, show_spinner=False)
def load_general_account_stocks(min_marcap: int) -> pd.DataFrame:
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
        if not cand.empty:
            return cand.drop_duplicates(subset=["Code"]).reset_index(drop=True)
    except Exception:
        pass

    df_fb = fetch_naver_marcap(min_marcap)
    return df_fb.drop_duplicates(subset=["Code"]).reset_index(drop=True) if not df_fb.empty else pd.DataFrame()


@st.cache_data(ttl=3600, show_spinner=False)
def load_pension_account_etfs(min_marcap: int) -> pd.DataFrame:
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

    df = pd.DataFrame(records)
    if df.empty:
        return df

    if EXCLUDE_LEVERAGED_INVERSE_ETF:
        banned_keywords = ("레버리지", "인버스", "2X", "곱버스", "선물인버스")
        df = df[~df["Name"].apply(lambda x: any(kw in x.upper() for kw in banned_keywords))].copy()

    return df.drop_duplicates(subset=["Code"]).reset_index(drop=True)


def load_upbit_account_cryptos() -> pd.DataFrame:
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
# 4. 데이터 수집 및 시장 추세 필터
# ==============================================================================
def fetch_upbit_daily(market_code: str, start_date: str, end_date: str) -> pd.DataFrame:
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

    status["ETF"] = status["KOSPI"]

    btc_daily = fetch_upbit_daily("KRW-BTC", fetch_start, end_date)
    if not btc_daily.empty:
        btc_weekly = btc_daily.resample("W-FRI").agg({"Close": "last"}).dropna()
        btc_weekly["MA"] = btc_weekly["Close"].rolling(window=ma_weeks).mean()
        status["CRYPTO"] = bool(btc_weekly["Close"].iloc[-1] > btc_weekly["MA"].iloc[-1])

    return status


# ==============================================================================
# 5. 주봉 S2(VCP · 52주 신고가 돌파) 검색식 계산 및 선정 사유 생성
# ==============================================================================
def evaluate_s2_screener(df_w: pd.DataFrame, market: str) -> dict | None:
    if len(df_w) < 35:
        return None

    weekly = df_w.copy()
    weekly["MA5_W"] = weekly["Close"].rolling(5).mean()
    weekly["MA10_W"] = weekly["Close"].rolling(10).mean()
    weekly["MA20_W"] = weekly["Close"].rolling(20).mean()
    weekly["High_52W"] = weekly["High"].rolling(52, min_periods=26).max()
    weekly["PSAR"] = calculate_psar(weekly, PSAR_AF_START, PSAR_AF_STEP, PSAR_AF_MAX)

    bb_std = weekly["Close"].rolling(BB_PERIOD).std()
    weekly["BB_Upper"] = weekly["MA20_W"] + BB_STD * bb_std
    weekly["BB_Lower"] = weekly["MA20_W"] - BB_STD * bb_std
    weekly["BB_Width"] = (weekly["BB_Upper"] - weekly["BB_Lower"]) / weekly["MA20_W"].replace(0, np.nan)
    weekly["Prev_12W_Min_Width"] = weekly["BB_Width"].shift(1).rolling(12).min()
    weekly["Prev_4W_High"] = weekly["High"].shift(1).rolling(4).max()

    weekly["Trading_Val"] = weekly["Close"] * weekly["Volume"]
    weekly["Avg_Vol_10W"] = weekly["Volume"].rolling(10).mean().shift(1)
    candle_range = (weekly["High"] - weekly["Low"]).replace(0, np.nan)
    weekly["Candle_Strength"] = ((weekly["Close"] - weekly["Low"]) / candle_range).fillna(0.5)
    weekly["RSI_14"] = calculate_rsi(weekly["Close"], RSI_PERIOD)
    weekly["Mom_12W"] = weekly["Close"].pct_change(MOMENTUM_WEEKS)
    weekly["Prev_2W_Low"] = weekly["Low"].rolling(TRAILING_LOW_WEEKS).min().shift(1)

    row = weekly.iloc[-1]
    prev_row = weekly.iloc[-2]

    close_px = float(row["Close"])
    open_px = float(row["Open"])
    psar_px = float(row["PSAR"])
    bb_up_px = float(row["BB_Upper"])
    high_52w_px = float(row["High_52W"])
    prev_4w_hi = float(row["Prev_4W_High"])
    prev_2w_low = float(row["Prev_2W_Low"]) if pd.notna(row["Prev_2W_Low"]) else np.nan

    prev_bb_w = float(prev_row["BB_Width"]) if pd.notna(prev_row["BB_Width"]) else np.nan
    min_12w_w = float(row["Prev_12W_Min_Width"]) if pd.notna(row["Prev_12W_Min_Width"]) else np.nan
    squeeze_ratio = (prev_bb_w / min_12w_w) if (min_12w_w > 0 and not np.isnan(prev_bb_w)) else np.nan

    t_val_eok = float(row["Trading_Val"]) / 1e8
    vol_mult = float(row["Volume"] / row["Avg_Vol_10W"]) if pd.notna(row["Avg_Vol_10W"]) and row["Avg_Vol_10W"] > 0 else 0.0
    c_str = float(row["Candle_Strength"])
    rsi_val = float(row["RSI_14"]) if pd.notna(row["RSI_14"]) else np.nan
    mom_12w_pct = float(row["Mom_12W"]) * 100.0 if pd.notna(row["Mom_12W"]) else 0.0
    pct_52w = (close_px / high_52w_px * 100.0) if high_52w_px > 0 else 0.0

    if market == "ETF":
        min_val_req = MIN_WEEKLY_VAL_ETF
    elif market == "CRYPTO":
        min_val_req = MIN_WEEKLY_VAL_CRYPTO
    else:
        min_val_req = MIN_WEEKLY_VAL_STOCK

    cond_vcp = (
        (not np.isnan(squeeze_ratio))
        and (squeeze_ratio <= VCP_SQUEEZE_MULT)
        and (close_px > bb_up_px)
        and (close_px > prev_4w_hi)
    )
    cond_trend = (
        pd.notna(row["MA20_W"])
        and pd.notna(prev_row["MA20_W"])
        and (float(row["MA5_W"]) > float(row["MA10_W"]) > float(row["MA20_W"]))
        and (float(row["MA20_W"]) > float(prev_row["MA20_W"]))
        and (close_px > psar_px)
    )
    cond_52w = pct_52w >= (HIGH_52W_RATIO * 100.0)
    cond_supply = (
        (float(row["Trading_Val"]) >= min_val_req)
        and (vol_mult >= VOL_SURGE_RATIO)
        and (close_px > open_px)
        and (c_str >= MIN_CANDLE_STRENGTH)
    )
    cond_rsi = (not np.isnan(rsi_val)) and (RSI_LOWER <= rsi_val <= RSI_UPPER)

    is_buy = bool(cond_vcp and cond_trend and cond_52w and cond_supply and cond_rsi)

    rec_entry_price = close_px * (1.0 + SLIPPAGE_RATE)
    max_limit_price = close_px * (1.0 + MAX_CHASE_GAP_PCT)
    stop_loss_price = rec_entry_price * (1.0 + STOP_LOSS_PCT)

    buy_reason = ""
    if is_buy:
        buy_reason = (
            f"[S2: VCP신고가 돌파] 12주 변동성 수축({squeeze_ratio:.2f}배) 후 볼린저상단·4주고가 돌파 | "
            f"52주고가 대비 {pct_52w:.1f}% | 거래량 {vol_mult:.1f}배(거래대금 {t_val_eok:,.0f}억) | "
            f"양봉강도 {c_str:.2f} | Wilder RSI {rsi_val:.1f}"
        )

    return {
        "as_of_date": weekly.index[-1].strftime("%Y-%m-%d"),
        "close": close_px,
        "psar": psar_px,
        "prev_2w_low": prev_2w_low,
        "rsi14": rsi_val,
        "trading_val_eok": round(t_val_eok, 1),
        "vol_mult": round(vol_mult, 2),
        "pct_52w": round(pct_52w, 1),
        "mom_12w_pct": round(mom_12w_pct, 2),
        "is_buy": is_buy,
        "buy_reason": buy_reason,
        "rec_entry_price": rec_entry_price,
        "max_limit_price": max_limit_price,
        "stop_loss_price": stop_loss_price,
        "is_psar_broken": bool(close_px < psar_px),
    }


def _worker_scan_ticker(task: tuple):
    code, name, market, account, fetch_start, end_date = task
    try:
        if market == "CRYPTO":
            daily = fetch_upbit_daily(code, fetch_start, end_date)
        else:
            daily = fdr.DataReader(code, fetch_start, end_date)

        if daily is None or len(daily) < 90:
            return None

        weekly = daily.resample("W-FRI").agg({
            "Open": "first",
            "High": "max",
            "Low": "min",
            "Close": "last",
            "Volume": "sum",
        }).dropna()

        res = evaluate_s2_screener(weekly, market)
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
# 6. 보유 종목 & 진입 평단가 관리 (Streamlit Session + JSON 파일 동기화)
# ==============================================================================
def init_holdings_state():
    if "holdings" not in st.session_state:
        if os.path.exists(HOLDINGS_FILE):
            try:
                with open(HOLDINGS_FILE, "r", encoding="utf-8") as f:
                    st.session_state["holdings"] = json.load(f)
            except Exception:
                st.session_state["holdings"] = []
        else:
            st.session_state["holdings"] = []


def persist_holdings():
    try:
        with open(HOLDINGS_FILE, "w", encoding="utf-8") as f:
            json.dump(st.session_state["holdings"], f, ensure_ascii=False, indent=2)
    except Exception:
        pass


def format_price(px: float, market: str) -> str:
    if market == "CRYPTO" and px < 1000:
        return f"{px:,.2f}원"
    return f"{px:,.0f}원"


def evaluate_holdings_sell_signals(holdings: list, scanned_map: dict, fetch_start: str, end_date: str):
    sell_alerts = []
    keep_list = []

    for h in holdings:
        code = h["code"]
        account = h["account"]
        market = h.get("market", "CRYPTO" if account == "업비트계좌" else ("ETF" if account == "연금계좌" else "KOSPI"))
        entry_price = float(h["entry_price"])
        peak_price = max(float(h.get("peak_price", entry_price)), entry_price)

        info = scanned_map.get(code)
        if info is None:
            info = _worker_scan_ticker((code, h["name"], market, account, fetch_start, end_date))

        if info is None or entry_price <= 0:
            continue

        close_px = info["close"]
        psar_px = info["psar"]
        prev_2w_low = info["prev_2w_low"]
        peak_price = max(peak_price, close_px)
        h["peak_price"] = peak_price

        ret_pct = (close_px / entry_price - 1.0) * 100.0
        peak_ret_pct = (peak_price / entry_price - 1.0) * 100.0
        rec_exit_price = close_px * (1.0 - SLIPPAGE_RATE)
        stop_px = entry_price * (1.0 + STOP_LOSS_PCT)

        hard_stop = (close_px / entry_price - 1.0) <= STOP_LOSS_PCT
        trailing_exit = (
            ((peak_price / entry_price - 1.0) >= TRAILING_TRIGGER_PCT)
            and (not np.isnan(prev_2w_low))
            and (close_px < prev_2w_low)
        )
        psar_exit = bool(info["is_psar_broken"])

        sell_reason = ""
        if hard_stop:
            sell_reason = (
                f"[손절(-8%) 도달] 진입 평단가({format_price(entry_price, market)}) 대비 "
                f"{ret_pct:+.2f}% 하락 (손절선 {format_price(stop_px, market)} 이탈)"
            )
        elif trailing_exit:
            sell_reason = (
                f"[트레일링 익절] 진입 평단가({format_price(entry_price, market)}) 대비 최고 "
                f"{peak_ret_pct:+.2f}% 달성 후 직전 2주 최저가({format_price(prev_2w_low, market)}) 이탈"
            )
        elif psar_exit:
            sell_reason = (
                f"[PSAR 추세 이탈] 현재 주봉 종가({format_price(close_px, market)})가 "
                f"PSAR 방어선({format_price(psar_px, market)}) 하향 이탈 (진입 평단가 대비 {ret_pct:+.2f}%)"
            )

        rec = {
            "account": account,
            "market": market,
            "code": code,
            "name": h["name"],
            "entry_price": entry_price,
            "current_price": close_px,
            "rec_exit_price": rec_exit_price,
            "return_pct": round(ret_pct, 2),
            "stop_loss_price": stop_px,
            "psar": psar_px,
            "quantity": h.get("quantity", 0),
            "sell_reason": sell_reason,
        }

        if sell_reason:
            sell_alerts.append(rec)
        else:
            keep_list.append(rec)

    persist_holdings()
    return sell_alerts, keep_list


# ==============================================================================
# 7. Streamlit 모바일 UI 렌더링
# ==============================================================================
def main():
    init_holdings_state()

    st.title("📈 S2 주도주 매매 알림봇")
    st.caption("VCP 변동성 수축 · 52주 신고가 돌파 | 계좌별(일반 · 연금 · 업비트) 실전 스캐너")

    tab_scan, tab_holdings = st.tabs(["🔍 매수·매도 알림 스캔", "💼 보유종목 & 평단가 관리"])

    # --------------------------------------------------------------------------
    # [탭 1] 계좌별 매수 · 매도 알림 스캔 실행
    # --------------------------------------------------------------------------
    with tab_scan:
        use_bull_filter = st.toggle("시장 추세 필터 적용 (주봉 10주선 상회 장세만 신규 매수)", value=True)
        run_btn = st.button("🚀 지금 계좌별 매수·매도 검색 실행", type="primary", use_container_width=True)

        if run_btn:
            t0 = time.perf_counter()
            end_date = datetime.now().strftime("%Y-%m-%d")
            fetch_start = (pd.Timestamp(end_date) - timedelta(days=WARMUP_DAYS)).strftime("%Y-%m-%d")

            with st.status("계좌별 시장 지수 및 전 종목 주봉 데이터를 분석하고 있습니다...", expanded=True) as status_box:
                st.write("1️⃣ 계좌별 시장 추세(10주선) 점검 중...")
                bull_status = fetch_market_bull_status(end_date, INDEX_MA_WEEKS)
                if not use_bull_filter:
                    bull_status = {"KOSPI": True, "KOSDAQ": True, "ETF": True, "CRYPTO": True}

                st.write("2️⃣ 일반계좌(주식) · 연금계좌(국내ETF) · 업비트계좌(코인) 유니버스 수집 중...")
                df_stocks = load_general_account_stocks(MIN_MARCAP_STOCK)
                df_etfs = load_pension_account_etfs(MIN_MARCAP_ETF)
                df_cryptos = load_upbit_account_cryptos()

                universe_df = pd.concat([df_stocks, df_etfs, df_cryptos], ignore_index=True)
                tasks = [
                    (row.Code, row.Name, row.Market, row.Account, fetch_start, end_date)
                    for row in universe_df.itertuples(index=False)
                ]

                st.write(f"3️⃣ 총 {len(tasks)}개 대상 S2(VCP · 52주 신고가) 주봉 스캔 중...")
                scanned_map = {}
                prog_bar = st.progress(0)
                total_tasks = max(1, len(tasks))

                with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
                    futures = [executor.submit(_worker_scan_ticker, t) for t in tasks]
                    for idx_done, fut in enumerate(as_completed(futures), start=1):
                        res = fut.result()
                        if res is not None:
                            scanned_map[res["code"]] = res
                        if idx_done % 25 == 0 or idx_done == total_tasks:
                            prog_bar.progress(min(1.0, idx_done / total_tasks))

                st.write("4️⃣ 등록된 보유 종목(진입 평단가 기준) 매도 신호 점검 중...")
                sell_alerts, keep_list = evaluate_holdings_sell_signals(
                    st.session_state["holdings"], scanned_map, fetch_start, end_date
                )

                buy_recs = {"일반계좌": [], "연금계좌": [], "업비트계좌": []}
                for res in scanned_map.values():
                    if not res["is_buy"]:
                        continue
                    if not bull_status.get(res["market"], False):
                        continue
                    buy_recs[res["account"]].append(res)

                for acc in buy_recs:
                    buy_recs[acc].sort(key=lambda x: x["mom_12w_pct"], reverse=True)
                    buy_recs[acc] = buy_recs[acc][:TOP_N_PER_ACCOUNT]

                st.session_state["last_scan_result"] = {
                    "end_date": end_date,
                    "elapsed": round(time.perf_counter() - t0, 1),
                    "bull_status": bull_status,
                    "buy_recs": buy_recs,
                    "sell_alerts": sell_alerts,
                    "keep_list": keep_list,
                }
                status_box.update(label=f"✅ 스캔 완료! ({time.perf_counter() - t0:.1f}초 소요)", state="complete", expanded=False)

        # 스캔 결과 화면 표시
        result = st.session_state.get("last_scan_result")
        if result:
            bull = result["bull_status"]
            st.info(
                f"**기준일: {result['end_date']}** | 시장 추세(10주선): "
                f"일반(KOSPI {'🟢ON' if bull['KOSPI'] else '🔴OFF'} / KOSDAQ {'🟢ON' if bull['KOSDAQ'] else '🔴OFF'}) · "
                f"연금(ETF {'🟢ON' if bull['ETF'] else '🔴OFF'}) · "
                f"업비트(BTC {'🟢ON' if bull['CRYPTO'] else '🔴OFF'})"
            )

            # [A] 매도(청산) 추천 섹션
            st.subheader(f"🔴 보유 종목 매도(청산) 추천 ({len(result['sell_alerts'])}건)")
            if not result["sell_alerts"]:
                st.success("진입 평단가 기준 손절(-8%), 트레일링 익절, PSAR 이탈에 해당하는 매도 종목이 없습니다.")
            else:
                for s in result["sell_alerts"]:
                    with st.container(border=True):
                        st.markdown(f"**[{s['account']}] {s['name']} ({s['code']})** — 수익률 `{s['return_pct']:+.2f}%`")
                        st.write(
                            f"- **진입 평단가:** {format_price(s['entry_price'], s['market'])} → "
                            f"**현재가:** {format_price(s['current_price'], s['market'])} "
                            f"(예상 청산가: {format_price(s['rec_exit_price'], s['market'])})"
                        )
                        st.error(f"**매도 선정 사유:** {s['sell_reason']}")

            # [B] 계좌별 신규 매수 추천 섹션
            st.subheader("🟢 계좌별 신규 매수 추천")
            account_guides = [
                ("일반계좌", "KOSPI · KOSDAQ 시총 3,000억↑ 개별주"),
                ("연금계좌", "국내 상장 ETF 순자산 1,000억↑ (레버리지·인버스 제외)"),
                ("업비트계좌", "업비트 KRW 마켓 시총 상위 가상화폐"),
            ]
            for acc_name, acc_desc in account_guides:
                recs = result["buy_recs"][acc_name]
                st.markdown(f"#### 📌 {acc_name} ({acc_desc}) — {len(recs)}종목")
                if not recs:
                    st.caption("현재 장세 필터 및 S2(VCP · 52주 신고가 돌파) 조건을 통과한 신규 매수 종목이 없습니다.")
                    continue

                for rank, r in enumerate(recs, start=1):
                    with st.container(border=True):
                        st.markdown(
                            f"**{rank}. {r['name']} (`{r['code']}` | {r['market']})** · "
                            f"12주 모멘텀 `{r['mom_12w_pct']:+.2f}%`"
                        )
                        st.write(
                            f"- **권장 진입 평단가:** `{format_price(r['rec_entry_price'], r['market'])}` "
                            f"(기준종가 {format_price(r['close'], r['market'])} / "
                            f"매수상한 {format_price(r['max_limit_price'], r['market'])} / "
                            f"손절선 {format_price(r['stop_loss_price'], r['market'])})"
                        )
                        st.info(f"**매수 선정 사유:** {r['buy_reason']}")

            # [C] 보유 유지(HOLD) 종목 현황
            if result["keep_list"]:
                st.subheader(f"🔵 보유 유지(HOLD) 모니터링 ({len(result['keep_list'])}종목)")
                for k in result["keep_list"]:
                    st.write(
                        f"- **[{k['account']}] {k['name']}({k['code']})** | "
                        f"진입 평단가: `{format_price(k['entry_price'], k['market'])}` | "
                        f"현재가: `{format_price(k['current_price'], k['market'])}` (`{k['return_pct']:+.2f}%`) | "
                        f"손절가: {format_price(k['stop_loss_price'], k['market'])} | "
                        f"PSAR 방어선: {format_price(k['psar'], k['market'])}"
                    )

    # --------------------------------------------------------------------------
    # [탭 2] 보유 종목 & 진입 평단가 등록·삭제 (터미널 명령어 대체 UI)
    # --------------------------------------------------------------------------
    with tab_holdings:
        st.subheader("➕ 매수 체결 종목 & 진입 평단가 등록")
        st.caption("여기에 등록한 진입 평단가를 기준으로 매도(손절 -8% / 트레일링 익절 / PSAR 이탈) 알림을 계산합니다.")

        with st.form("add_holding_form", clear_on_submit=True):
            acc_input = st.selectbox("매매 계좌 선택", ["일반계좌", "연금계좌", "업비트계좌"])
            code_input = st.text_input("종목코드 (예: 삼성전자 005930 / ETF 360750 / 업비트 KRW-BTC)")
            name_input = st.text_input("종목명 (예: 삼성전자, TIGER 미국S&P500, 비트코인)")
            col1, col2 = st.columns(2)
            with col1:
                price_input = st.number_input("진입 평단가 (원)", min_value=0.0, step=100.0, format="%.2f")
            with col2:
                qty_input = st.number_input("보유 수량", min_value=0.0, step=1.0, format="%.4f")

            submitted = st.form_submit_button("💾 보유 종목 저장", use_container_width=True)
            if submitted:
                clean_code = code_input.strip().upper()
                if not clean_code or price_input <= 0:
                    st.error("종목코드와 진입 평단가(0원 초과)를 정확히 입력해 주세요.")
                else:
                    if acc_input == "업비트계좌" and not clean_code.startswith("KRW-"):
                        clean_code = f"KRW-{clean_code}"
                    elif acc_input in ("일반계좌", "연금계좌") and clean_code.isdigit():
                        clean_code = clean_code.zfill(6)

                    mkt = "CRYPTO" if acc_input == "업비트계좌" else ("ETF" if acc_input == "연금계좌" else "KOSPI")
                    clean_name = name_input.strip() if name_input.strip() else clean_code

                    st.session_state["holdings"] = [
                        h for h in st.session_state["holdings"]
                        if not (h["code"] == clean_code and h["account"] == acc_input)
                    ]
                    st.session_state["holdings"].append({
                        "account": acc_input,
                        "market": mkt,
                        "code": clean_code,
                        "name": clean_name,
                        "entry_date": datetime.now().strftime("%Y-%m-%d"),
                        "entry_price": float(price_input),
                        "peak_price": float(price_input),
                        "quantity": float(qty_input),
                    })
                    persist_holdings()
                    st.success(f"[{acc_input}] {clean_name}({clean_code}) | 진입 평단가 {price_input:,.2f}원 등록 완료!")

        st.divider()
        st.subheader(f"📋 현재 등록된 보유 종목 ({len(st.session_state['holdings'])}종목)")

        if not st.session_state["holdings"]:
            st.info("등록된 보유 종목이 없습니다. 위 폼에서 매수한 종목과 진입 평단가를 등록해 주세요.")
        else:
            for idx_h, h in enumerate(st.session_state["holdings"]):
                c1, c2 = st.columns([4, 1])
                with c1:
                    st.write(
                        f"**[{h['account']}] {h['name']} (`{h['code']}`)** — "
                        f"진입 평단가: `{float(h['entry_price']):,.2f}원` | 수량: `{h.get('quantity', 0)}`"
                    )
                with c2:
                    if st.button("삭제", key=f"del_{idx_h}_{h['code']}"):
                        st.session_state["holdings"].pop(idx_h)
                        persist_holdings()
                        st.rerun()

        # Streamlit Cloud 재부팅 대비 JSON 백업/복원
        st.divider()
        st.caption("💡 Streamlit Cloud는 앱 재시작 시 서버 파일이 초기화될 수 있으므로 JSON 백업을 권장합니다.")
        b_col1, b_col2 = st.columns(2)
        with b_col1:
            st.download_button(
                label="⬇️ 보유목록 백업 다운로드 (holdings.json)",
                data=json.dumps(st.session_state["holdings"], ensure_ascii=False, indent=2),
                file_name="holdings.json",
                mime="application/json",
                use_container_width=True,
            )
        with b_col2:
            uploaded_file = st.file_uploader("⬆️ 백업 파일 복원", type=["json"], label_visibility="collapsed")
            if uploaded_file is not None:
                try:
                    loaded = json.load(uploaded_file)
                    if isinstance(loaded, list):
                        st.session_state["holdings"] = loaded
                        persist_holdings()
                        st.success("보유 목록 복원 완료!")
                        st.rerun()
                except Exception:
                    st.error("올바른 JSON 파일이 아닙니다.")


if __name__ == "__main__":
    main()
