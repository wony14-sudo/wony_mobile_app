import os
import sys
import json
import time
import warnings
from datetime import datetime, timedelta
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import pandas as pd
import requests
from bs4 import BeautifulSoup
import FinanceDataReader as fdr

warnings.filterwarnings("ignore")

# ==============================================================================
# 1. 백테스트 검증 전략 파라미터 (동일 유지)
# ==============================================================================
WARMUP_DAYS = 450
MIN_MARCAP = 300_000_000_000             # 주식 매수 기준 시총: 3,000억 원 이상
INDEX_MA_WEEKS = 10                      # 시장별(KOSPI/KOSDAQ/BTC) 10주선 필터

PSAR_AF_START = 0.025
PSAR_AF_STEP = 0.025
PSAR_AF_MAX = 0.25

STOCK_MA_WEEKS = 20                      # 20주 이평선 정배열 및 우상향
HIGH_52W_MIN_RATIO = 0.85                # 52주 신고가 대비 85% 이상
MIN_WEEKLY_TRADING_VAL = 20_000_000_000  # 주간 거래대금 200억 원 이상
VOL_SURGE_RATIO = 1.30                   # 직전 10주 평균 거래량 대비 1.3배 이상
MIN_CANDLE_STRENGTH = 0.60               # 주봉 양봉 강도 60% 이상
RSI_PERIOD = 14
RSI_MIN = 55.0
RSI_MAX = 78.0
MOMENTUM_WEEKS = 12

TRAILING_TRIGGER_PCT = 0.25              # +25% 도달 시 트레일링 가동
TRAILING_LOW_WEEKS = 2                   # 직전 2주 최저가 이탈 시 익절
HARD_STOP_LOSS_PCT = -0.08               # -8% 이탈 시 즉시 칼손절

DEFAULT_TOP10_CRYPTO = [
    ("BTC/KRW", "비트코인"),
    ("ETH/KRW", "이더리움"),
    ("XRP/KRW", "리플"),
    ("SOL/KRW", "솔라나"),
    ("BNB/KRW", "바이낸스코인"),
    ("DOGE/KRW", "도지코인"),
    ("ADA/KRW", "에이다"),
    ("TRX/KRW", "트론"),
    ("AVAX/KRW", "아발란체"),
    ("LINK/KRW", "체인링크"),
]

PORTFOLIO_FILE = "portfolio_holdings.json"
ALERT_LOG_FILE = "sent_alerts_history.json"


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
# 3. 실시간 데이터 수집 및 신호 분석 엔진
# ==============================================================================
def normalize_daily_index(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    idx = pd.to_datetime(df.index)
    if getattr(idx, "tz", None) is not None:
        idx = idx.tz_localize(None)
    df.index = idx.normalize()
    return df[~df.index.duplicated(keep="last")].sort_index()


def fetch_upbit_daily(symbol_krw: str, start_date: str, end_date: str) -> pd.DataFrame:
    base = symbol_krw.split("/")[0].upper()
    market = f"KRW-{base}"
    url = "https://api.upbit.com/v1/candles/days"
    headers = {"Accept": "application/json"}

    start_ts = pd.Timestamp(start_date)
    to_dt = pd.Timestamp(end_date) + timedelta(days=1)
    all_rows = []

    for _ in range(10):
        params = {"market": market, "to": to_dt.strftime("%Y-%m-%dT00:00:00Z"), "count": 200}
        res = requests.get(url, params=params, headers=headers, timeout=8)
        if res.status_code != 200:
            break
        data = res.json()
        if not data or not isinstance(data, list):
            break

        for item in data:
            dt = pd.Timestamp(item["candle_date_time_kst"][:10])
            all_rows.append({
                "Date": dt,
                "Open": float(item["opening_price"]),
                "High": float(item["high_price"]),
                "Low": float(item["low_price"]),
                "Close": float(item["trade_price"]),
                "Volume": float(item["candle_acc_trade_volume"]),
            })

        oldest_dt = pd.Timestamp(data[-1]["candle_date_time_kst"][:10])
        if oldest_dt <= start_ts:
            break
        to_dt = oldest_dt
        time.sleep(0.08)

    if not all_rows:
        return pd.DataFrame()

    df = pd.DataFrame(all_rows).set_index("Date")
    df = normalize_daily_index(df)
    return df[(df.index >= start_ts) & (df.index <= pd.Timestamp(end_date))]


def fetch_asset_daily(ticker: str, market: str, start_date: str, end_date: str) -> pd.DataFrame:
    if market != "CRYPTO":
        try:
            daily = fdr.DataReader(ticker, start_date, end_date)
            return normalize_daily_index(daily) if daily is not None and not daily.empty else pd.DataFrame()
        except Exception:
            return pd.DataFrame()

    for sym in [ticker, ticker.replace("/", "-")]:
        try:
            daily = fdr.DataReader(sym, start_date, end_date)
            if daily is not None and len(daily) >= 100:
                return normalize_daily_index(daily)
        except Exception:
            continue

    try:
        return fetch_upbit_daily(ticker, start_date, end_date)
    except Exception:
        return pd.DataFrame()


def get_market_regime() -> dict:
    """KOSPI, KOSDAQ, BTC/KRW 주봉 10주선 돌파 여부 실시간 판별"""
    today_str = datetime.now().strftime("%Y-%m-%d")
    start_str = (datetime.now() - timedelta(days=180)).strftime("%Y-%m-%d")
    regime = {}

    for mkt, syms in [("KOSPI", ["KS11", "^KS11"]), ("KOSDAQ", ["KQ11", "^KQ11"])]:
        regime[mkt] = {"bull": False, "close": 0.0, "ma10": 0.0}
        for sym in syms:
            try:
                daily = fdr.DataReader(sym, start_str, today_str)
                if daily is not None and not daily.empty:
                    daily = normalize_daily_index(daily)
                    weekly = daily.resample("W-FRI").agg({"Close": "last"}).dropna()
                    weekly["MA10"] = weekly["Close"].rolling(INDEX_MA_WEEKS).mean()
                    last_row = weekly.iloc[-1]
                    regime[mkt] = {
                        "bull": bool(last_row["Close"] > last_row["MA10"]),
                        "close": float(last_row["Close"]),
                        "ma10": float(last_row["MA10"]),
                    }
                    break
            except Exception:
                continue

    btc_daily = fetch_asset_daily("BTC/KRW", "CRYPTO", start_str, today_str)
    if btc_daily is not None and not btc_daily.empty:
        btc_weekly = btc_daily.resample("W-FRI").agg({"Close": "last"}).dropna()
        btc_weekly["MA10"] = btc_weekly["Close"].rolling(INDEX_MA_WEEKS).mean()
        last_btc = btc_weekly.iloc[-1]
        regime["CRYPTO"] = {
            "bull": bool(last_btc["Close"] > last_btc["MA10"]),
            "close": float(last_btc["Close"]),
            "ma10": float(last_btc["MA10"]),
        }
    else:
        regime["CRYPTO"] = {"bull": True, "close": 0.0, "ma10": 0.0}

    return regime


def fetch_naver_marcap(min_marcap_won: int) -> pd.DataFrame:
    headers = {"User-Agent": "Mozilla/5.0"}
    min_marcap_eok = min_marcap_won / 1e8
    rows = []
    for sosok, mkt_name in [(0, "KOSPI"), (1, "KOSDAQ")]:
        for page in range(1, 40):
            url = f"https://finance.naver.com/sise/sise_market_sum.naver?sosok={sosok}&page={page}"
            res = requests.get(url, headers=headers, timeout=8)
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
                rows.append({"Code": code, "Name": name, "Market": mkt_name, "Marcap": marcap_eok * 1e8})
            if stop_market:
                break
    return pd.DataFrame(rows)


def get_scan_universe(top_stock_limit: int = 0) -> pd.DataFrame:
    """실시간 검색 대상 유니버스(시총 3,000억+ 주식 + 상위 10개 암호화폐) 로드"""
    try:
        krx = fdr.StockListing("KRX")
        code_col = "Code" if "Code" in krx.columns else "Symbol"
        if "Market" in krx.columns:
            krx = krx[krx["Market"].isin(["KOSPI", "KOSDAQ", "KOSDAQ GLOBAL"])].copy()
            krx["Market"] = krx["Market"].replace({"KOSDAQ GLOBAL": "KOSDAQ"})
        else:
            krx["Market"] = "KOSPI"
        krx["Marcap"] = pd.to_numeric(krx["Marcap"], errors="coerce")
        stocks = krx[krx["Marcap"] >= MIN_MARCAP][[code_col, "Name", "Market", "Marcap"]].copy()
        stocks.columns = ["Code", "Name", "Market", "Marcap"]
    except Exception:
        stocks = fetch_naver_marcap(MIN_MARCAP)

    stocks = stocks.sort_values(by="Marcap", ascending=False).drop_duplicates(subset=["Code"])
    if top_stock_limit > 0:
        stocks = stocks.head(top_stock_limit)

    cryptos = pd.DataFrame([
        {"Code": code, "Name": name, "Market": "CRYPTO", "Marcap": 10_000_000_000_000}
        for code, name in DEFAULT_TOP10_CRYPTO
    ])
    return pd.concat([stocks, cryptos], ignore_index=True)


def analyze_single_ticker(row_info: dict, start_str: str, end_str: str) -> dict | None:
    ticker = row_info["Code"]
    name = row_info["Name"]
    mkt = row_info["Market"]

    daily = fetch_asset_daily(ticker, mkt, start_str, end_str)
    if daily is None or len(daily) < 100:
        return None

    last_daily_date = daily.index[-1].strftime("%Y-%m-%d")
    weekly = daily.resample("W-FRI").agg({
        "Open": "first",
        "High": "max",
        "Low": "min",
        "Close": "last",
        "Volume": "sum",
    }).dropna()

    if len(weekly) < 55:
        return None

    weekly["PSAR"] = calculate_psar(weekly, PSAR_AF_START, PSAR_AF_STEP, PSAR_AF_MAX)
    weekly["MA20_W"] = weekly["Close"].rolling(STOCK_MA_WEEKS).mean()
    weekly["High_52W"] = weekly["High"].rolling(52, min_periods=26).max()
    weekly["Trading_Val"] = weekly["Close"] * weekly["Volume"]
    weekly["Avg_Vol_10W"] = weekly["Volume"].rolling(10).mean().shift(1)
    weekly["RSI_14"] = calculate_rsi(weekly["Close"], RSI_PERIOD)
    weekly["Mom_12W"] = weekly["Close"].pct_change(MOMENTUM_WEEKS)
    weekly["Prev_2W_Low"] = weekly["Low"].rolling(TRAILING_LOW_WEEKS).min().shift(1)

    curr = weekly.iloc[-1]
    prev = weekly.iloc[-2]

    psar_cross_up = (prev["Close"] <= prev["PSAR"]) and (curr["Close"] > curr["PSAR"])
    psar_below = curr["Close"] < curr["PSAR"]
    cond_ma20 = (curr["Close"] > curr["MA20_W"]) and (curr["MA20_W"] > prev["MA20_W"])
    cond_52w = curr["Close"] >= (curr["High_52W"] * HIGH_52W_MIN_RATIO)

    candle_range = curr["High"] - curr["Low"]
    candle_strength = ((curr["Close"] - curr["Low"]) / candle_range) if candle_range > 0 else 0.5
    vol_ratio = (curr["Volume"] / curr["Avg_Vol_10W"]) if pd.notna(curr["Avg_Vol_10W"]) and curr["Avg_Vol_10W"] > 0 else 0.0

    cond_supply = (
        (curr["Trading_Val"] >= MIN_WEEKLY_TRADING_VAL)
        and (vol_ratio >= VOL_SURGE_RATIO)
        and (curr["Close"] > curr["Open"])
        and (candle_strength >= MIN_CANDLE_STRENGTH)
    )
    cond_rsi = pd.notna(curr["RSI_14"]) and (RSI_MIN <= curr["RSI_14"] <= RSI_MAX)
    buy_signal = bool(psar_cross_up and cond_ma20 and cond_52w and cond_supply and cond_rsi and pd.notna(curr["Mom_12W"]))

    return {
        "Code": ticker,
        "Name": name,
        "Market": mkt,
        "Last_Date": last_daily_date,
        "Close": float(curr["Close"]),
        "High_Week": float(curr["High"]),
        "PSAR": float(curr["PSAR"]),
        "MA20_W": float(curr["MA20_W"]),
        "High_52W_Ratio": float((curr["Close"] / curr["High_52W"]) * 100) if curr["High_52W"] > 0 else 0.0,
        "Trading_Val_Eok": float(curr["Trading_Val"] / 1e8),
        "Vol_Ratio": float(vol_ratio),
        "RSI_14": float(curr["RSI_14"]) if pd.notna(curr["RSI_14"]) else 0.0,
        "Mom_12W_Pct": float(curr["Mom_12W"] * 100) if pd.notna(curr["Mom_12W"]) else 0.0,
        "Prev_2W_Low": float(curr["Prev_2W_Low"]) if pd.notna(curr["Prev_2W_Low"]) else np.nan,
        "Buy_Signal": buy_signal,
        "PSAR_Below": bool(psar_below),
    }


def run_realtime_scan(universe_df: pd.DataFrame, max_workers: int = 8) -> pd.DataFrame:
    today_str = datetime.now().strftime("%Y-%m-%d")
    start_str = (datetime.now() - timedelta(days=WARMUP_DAYS)).strftime("%Y-%m-%d")
    records = universe_df.to_dict("records")
    results = []

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {executor.submit(analyze_single_ticker, r, start_str, today_str): r for r in records}
        for future in as_completed(futures):
            res = future.result()
            if res is not None:
                results.append(res)

    if not results:
        return pd.DataFrame()
    return pd.DataFrame(results).sort_values(by="Mom_12W_Pct", ascending=False).reset_index(drop=True)


# ==============================================================================
# 4. 보유 종목 저장/로드 및 청산 알람 판별 + 텔레그램 발송기
# ==============================================================================
def load_json_file(path: str, default):
    if os.path.exists(path):
        try:
            with open(path, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return default
    return default


def save_json_file(path: str, data):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def evaluate_holdings_exits(holdings: list, scan_df: pd.DataFrame) -> list:
    """보유 종목의 -8% 칼손절 / +25% 트레일링 익절 / PSAR 하향 이탈 여부 진단"""
    if not holdings:
        return []

    today_str = datetime.now().strftime("%Y-%m-%d")
    start_str = (datetime.now() - timedelta(days=WARMUP_DAYS)).strftime("%Y-%m-%d")
    scan_map = {r["Code"]: r for r in scan_df.to_dict("records")} if not scan_df.empty else {}
    evaluated = []

    for h in holdings:
        code = h["Code"]
        info = scan_map.get(code)
        if info is None:
            info = analyze_single_ticker(
                {"Code": code, "Name": h["Name"], "Market": h["Market"]},
                start_str,
                today_str,
            )
        if info is None:
            continue

        buy_price = float(h["Buy_Price"])
        curr_price = float(info["Close"])
        peak_price = max(float(h.get("Peak_Price", buy_price)), curr_price, float(info["High_Week"]))
        h["Peak_Price"] = peak_price  # 최고가 자동 갱신

        ret_pct = (curr_price / buy_price - 1.0) * 100
        peak_ret_pct = (peak_price / buy_price - 1.0) * 100

        hard_stop = (curr_price / buy_price - 1.0) <= HARD_STOP_LOSS_PCT
        trailing_active = (peak_price / buy_price - 1.0) >= TRAILING_TRIGGER_PCT
        trailing_exit = (
            trailing_active
            and pd.notna(info["Prev_2W_Low"])
            and (curr_price < info["Prev_2W_Low"])
        )
        psar_exit = bool(info["PSAR_Below"])

        reasons = []
        if hard_stop:
            reasons.append("🚨 칼손절(-8% 이탈)")
        if trailing_exit:
            reasons.append("💰 트레일링 익절(+25% 후 2주저가 이탈)")
        if psar_exit:
            reasons.append("📉 PSAR 추세 이탈")

        evaluated.append({
            "Code": code,
            "Name": h["Name"],
            "Market": h["Market"],
            "Buy_Price": buy_price,
            "Curr_Price": curr_price,
            "Peak_Price": peak_price,
            "Return_Pct": round(ret_pct, 2),
            "Peak_Return_Pct": round(peak_ret_pct, 2),
            "Stop_Price": round(buy_price * (1 + HARD_STOP_LOSS_PCT), 2),
            "Trailing_Price": round(info["Prev_2W_Low"], 2) if pd.notna(info["Prev_2W_Low"]) else None,
            "PSAR_Price": round(info["PSAR"], 2),
            "Trailing_Active": trailing_active,
            "Exit_Alert": len(reasons) > 0,
            "Exit_Reasons": ", ".join(reasons) if reasons else "정상 보유 유지",
        })

    save_json_file(PORTFOLIO_FILE, holdings)
    return evaluated


def send_telegram_message(bot_token: str, chat_id: str, text: str) -> tuple[bool, str]:
    if not bot_token or not chat_id:
        return False, "텔레그램 Bot Token 또는 Chat ID가 설정되지 않았습니다."
    url = f"https://api.telegram.org/bot{bot_token.strip()}/sendMessage"
    payload = {"chat_id": str(chat_id).strip(), "text": text, "parse_mode": "HTML"}
    try:
        res = requests.post(url, json=payload, timeout=10)
        if res.status_code == 200:
            return True, "텔레그램 알람 발송 성공"
        return False, f"텔레그램 API 오류({res.status_code}): {res.text}"
    except Exception as e:
        return False, f"네트워크 오류: {e}"


def dispatch_alerts(
    regime: dict,
    buy_df: pd.DataFrame,
    exit_list: list,
    bot_token: str,
    chat_id: str,
    force_send: bool = False,
) -> tuple[bool, str]:
    """중복 발송을 방지하면서 신규 매수 및 보유 청산 신호를 텔레그램으로 전송"""
    today_key = datetime.now().strftime("%Y-%m-%d")
    sent_history = load_json_file(ALERT_LOG_FILE, {})
    today_sent = set(sent_history.get(today_key, []))

    new_buys = []
    if not buy_df.empty:
        for _, r in buy_df.iterrows():
            mkt = r["Market"]
            if not regime.get(mkt, {}).get("bull", False):
                continue
            alert_id = f"BUY:{r['Code']}"
            if force_send or alert_id not in today_sent:
                new_buys.append((alert_id, r))

    new_exits = []
    for item in exit_list:
        if item["Exit_Alert"]:
            alert_id = f"EXIT:{item['Code']}"
            if force_send or alert_id not in today_sent:
                new_exits.append((alert_id, item))

    if not new_buys and not new_exits:
        return False, "새롭게 발송할 미전송 매매 신호가 없습니다."

    now_str = datetime.now().strftime("%Y-%m-%d %H:%M")
    lines = [f"<b>📡 [PSAR 주도주 매매알람봇]</b> ({now_str})", ""]
    lines.append(
        f"• 시장 필터(10주선): KOSPI {'🟢' if regime['KOSPI']['bull'] else '🔴'} | "
        f"KOSDAQ {'🟢' if regime['KOSDAQ']['bull'] else '🔴'} | "
        f"CRYPTO {'🟢' if regime['CRYPTO']['bull'] else '🔴'}"
    )

    if new_exits:
        lines.append("\n<b>🚨 [보유 종목 청산 신호]</b>")
        for _, item in new_exits:
            lines.append(
                f"- <b>{item['Name']}({item['Code']})</b> [{item['Market']}]\n"
                f"  사유: {item['Exit_Reasons']} | 현재가: {item['Curr_Price']:,.2f} ({item['Return_Pct']:+.2f}%)"
            )

    if new_buys:
        lines.append("\n<b>🚀 [신규 매수 검색식 포착 TOP 10]</b>")
        for _, r in new_buys[:10]:
            lines.append(
                f"- <b>{r['Name']}({r['Code']})</b> [{r['Market']}]\n"
                f"  현재가: {r['Close']:,.2f} | 12주모멘텀: <b>{r['Mom_12W_Pct']:+.1f}%</b> | RSI: {r['RSI_14']:.1f}"
            )

    ok, msg = send_telegram_message(bot_token, chat_id, "\n".join(lines))
    if ok:
        for aid, _ in new_buys + new_exits:
            today_sent.add(aid)
        sent_history[today_key] = list(today_sent)
        save_json_file(ALERT_LOG_FILE, sent_history)
    return ok, msg


# ==============================================================================
# 5. 헤드리스 자동 알람 모드 (--alert-only : GitHub Actions / Crontab용)
# ==============================================================================
def run_headless_alert():
    bot_token = os.getenv("TELEGRAM_BOT_TOKEN", "")
    chat_id = os.getenv("TELEGRAM_CHAT_ID", "")
    print(f"[{datetime.now()}] 헤드리스 실시간 매매알람 스캔 시작...")

    regime = get_market_regime()
    universe_df = get_scan_universe(top_stock_limit=0)
    scan_df = run_realtime_scan(universe_df)
    buy_df = scan_df[scan_df["Buy_Signal"]].copy() if not scan_df.empty else pd.DataFrame()

    holdings = load_json_file(PORTFOLIO_FILE, [])
    exit_list = evaluate_holdings_exits(holdings, scan_df)

    ok, msg = dispatch_alerts(regime, buy_df, exit_list, bot_token, chat_id, force_send=False)
    print(f"알람 처리 결과: {ok} - {msg}")


# ==============================================================================
# 6. Streamlit 모바일/웹 실시간 대시보드 UI
# ==============================================================================
def run_streamlit_app():
    import streamlit as st

    st.set_page_config(
        page_title="PSAR 주도주 매매알람봇",
        page_icon="📡",
        layout="wide",
        initial_sidebar_state="collapsed",
    )

    st.markdown(
        """
        <style>
        .block-container { padding-top: 1.2rem; padding-bottom: 2rem; }
        .signal-card {
            border: 1px solid rgba(128,128,128,0.25);
            border-radius: 12px;
            padding: 14px 16px;
            margin-bottom: 10px;
            background-color: rgba(255,255,255,0.03);
        }
        .exit-alert { border-left: 5px solid #e53935; }
        .safe-hold { border-left: 5px solid #1e88e5; }
        .buy-card { border-left: 5px solid #00c853; }
        </style>
        """,
        unsafe_allow_html=True,
    )

    st.title("📡 PSAR 주도주 실시간 매매알람봇")
    st.caption("주봉(W-FRI) PSAR(0.025/0.25) + 20주선 + 52주 신고가 + 수급 + RSI(14) 복합 검색기")

    # 사이드바: 텔레그램 연동 및 스캔 옵션 설정
    with st.sidebar:
        st.header("⚙️ 알람 및 스캔 설정")
        default_token = st.secrets.get("TELEGRAM_BOT_TOKEN", os.getenv("TELEGRAM_BOT_TOKEN", ""))
        default_chat_id = st.secrets.get("TELEGRAM_CHAT_ID", os.getenv("TELEGRAM_CHAT_ID", ""))

        bot_token = st.text_input("Telegram Bot Token", value=default_token, type="password")
        chat_id = st.text_input("Telegram Chat ID", value=default_chat_id)

        if st.button("📨 텔레그램 테스트 메시지 발송", use_container_width=True):
            ok, msg = send_telegram_message(
                bot_token,
                chat_id,
                "✅ <b>[PSAR 매매알람봇]</b> 텔레그램 알람 연동이 정상적으로 완료되었습니다!",
            )
            if ok:
                st.success(msg)
            else:
                st.error(msg)

        st.divider()
        scan_scope = st.radio(
            "주식 스캔 범위",
            options=["전체 유니버스 (시총 3,000억+ 전체 + 코인 10종)", "빠른 스캔 (시총 상위 120종목 + 코인 10종)"],
            index=1,
        )
        top_limit = 0 if "전체 유니버스" in scan_scope else 120
        only_bull_market = st.checkbox("10주선 돌파 상승장 시장만 매수 후보 표시", value=True)
        auto_push = st.checkbox("스캔 완료 시 신규 신호 텔레그램 자동 발송", value=True)

    # 상단 실시간 스캔 실행 버튼
    col_btn1, col_btn2 = st.columns([2, 1])
    with col_btn1:
        run_now = st.button("🔍 지금 실시간 검색기 & 청산 알람 스캔 실행", type="primary", use_container_width=True)
    with col_btn2:
        force_push = st.button("📲 현재 포착 결과 텔레그램 강제 전송", use_container_width=True)

    if run_now or "scan_df" not in st.session_state:
        with st.spinner("KOSPI·KOSDAQ·암호화폐 시장 10주선 및 주봉 복합 검색식 분석 중..."):
            regime = get_market_regime()
            universe_df = get_scan_universe(top_stock_limit=top_limit)
            scan_df = run_realtime_scan(universe_df)
            holdings = load_json_file(PORTFOLIO_FILE, [])
            exit_list = evaluate_holdings_exits(holdings, scan_df)

            st.session_state["regime"] = regime
            st.session_state["scan_df"] = scan_df
            st.session_state["exit_list"] = exit_list
            st.session_state["last_scan_time"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

            if auto_push and bot_token and chat_id:
                buy_df_push = scan_df[scan_df["Buy_Signal"]].copy() if not scan_df.empty else pd.DataFrame()
                ok, msg = dispatch_alerts(regime, buy_df_push, exit_list, bot_token, chat_id, force_send=False)
                if ok:
                    st.toast(f"텔레그램 알람 발송 완료: {msg}")

    regime = st.session_state.get("regime", {})
    scan_df = st.session_state.get("scan_df", pd.DataFrame())
    exit_list = st.session_state.get("exit_list", [])
    last_scan_time = st.session_state.get("last_scan_time", "-")

    if force_push:
        buy_df_push = scan_df[scan_df["Buy_Signal"]].copy() if not scan_df.empty else pd.DataFrame()
        ok, msg = dispatch_alerts(regime, buy_df_push, exit_list, bot_token, chat_id, force_send=True)
        if ok:
            st.success(msg)
        else:
            st.warning(msg)

    # 시장별 10주선 마켓 타이밍 상태 신호등
    st.caption(f"마지막 스캔 시각: {last_scan_time}")
    m1, m2, m3 = st.columns(3)
    for col, mkt_key, label in [(m1, "KOSPI", "코스피 (KOSPI)"), (m2, "KOSDAQ", "코스닥 (KOSDAQ)"), (m3, "CRYPTO", "암호화폐 (BTC 기준)")]:
        info = regime.get(mkt_key, {"bull": False, "close": 0, "ma10": 0})
        status_txt = "🟢 10주선 위 (매수 허용)" if info["bull"] else "🔴 10주선 아래 (매수 중단)"
        col.metric(label=label, value=status_txt, delta=f"지수 {info['close']:,.1f} / 10주선 {info['ma10']:,.1f}")

    # 모바일 친화적 3단 탭 구성
    tab_buy, tab_hold, tab_all = st.tabs(["🚀 신규 매수 포착", "🛡️ 내 보유종목 청산 감시", "📊 전체 스캔 현황"])

    # 탭 1: 신규 매수 포착 종목
    with tab_buy:
        if scan_df.empty:
            st.info("스캔된 데이터가 없습니다.")
        else:
            buy_df = scan_df[scan_df["Buy_Signal"]].copy()
            if only_bull_market:
                buy_df = buy_df[buy_df["Market"].map(lambda m: regime.get(m, {}).get("bull", False))]

            if buy_df.empty:
                st.warning("현재 시점 기준 복합 검색식과 시장 10주선 필터를 모두 통과한 신규 매수 후보가 없습니다.")
            else:
                st.success(f"총 {len(buy_df)}개 주도주 매수 신호 포착 (12주 모멘텀 상위 순)")
                for idx, r in buy_df.iterrows():
                    price_fmt = f"{r['Close']:,.2f}원" if r["Market"] == "CRYPTO" else f"{r['Close']:,.0f}원"
                    st.markdown(
                        f"""
                        <div class="signal-card buy-card">
                            <b>#{idx + 1} {r['Name']} ({r['Code']})</b> · <code>{r['Market']}</code><br>
                            현재가: <b>{price_fmt}</b> | 12주 모멘텀: <b>{r['Mom_12W_Pct']:+.1f}%</b> | 주간 RSI: <b>{r['RSI_14']:.1f}</b><br>
                            <small>52주고가대비: {r['High_52W_Ratio']:.1f}% · 주간거래대금: {r['Trading_Val_Eok']:,.0f}억 · 거래량비율: {r['Vol_Ratio']:.2f}x · 기준일: {r['Last_Date']}</small>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

    # 탭 2: 보유 종목 등록 및 실시간 손절·트레일링 익절 감시
    with tab_hold:
        with st.expander("➕ 보유 종목 추가하기", expanded=False):
            with st.form("add_holding_form", clear_on_submit=True):
                c1, c2 = st.columns(2)
                in_code = c1.text_input("종목코드 (예: 005930 또는 BTC/KRW)").strip().upper()
                in_name = c2.text_input("종목명 (예: 삼성전자 또는 비트코인)").strip()
                c3, c4 = st.columns(2)
                in_mkt = c3.selectbox("시장 구분", ["KOSPI", "KOSDAQ", "CRYPTO"])
                in_price = c4.number_input("매수 단가 (원)", min_value=0.0, step=100.0)

                if st.form_submit_button("보유 목록에 저장", use_container_width=True):
                    if in_code and in_price > 0:
                        holdings = load_json_file(PORTFOLIO_FILE, [])
                        holdings = [h for h in holdings if h["Code"] != in_code]
                        holdings.append({
                            "Code": in_code,
                            "Name": in_name or in_code,
                            "Market": in_mkt,
                            "Buy_Price": float(in_price),
                            "Peak_Price": float(in_price),
                            "Buy_Date": datetime.now().strftime("%Y-%m-%d"),
                        })
                        save_json_file(PORTFOLIO_FILE, holdings)
                        st.success(f"{in_name or in_code} 저장 완료! 상단 스캔 버튼을 눌러 실시간 진단하세요.")
                        st.rerun()

        if not exit_list:
            st.info("등록된 보유 종목이 없습니다. 위 '+ 보유 종목 추가하기'에서 매수한 종목을 등록하면 -8% 손절, +25% 트레일링 익절, PSAR 이탈을 자동 감시합니다.")
        else:
            for item in exit_list:
                card_cls = "exit-alert" if item["Exit_Alert"] else "safe-hold"
                trail_badge = "🔥 트레일링 익절 가동중(+25% 돌파)" if item["Trailing_Active"] else "대기(+25% 미도달)"
                st.markdown(
                    f"""
                    <div class="signal-card {card_cls}">
                        <b>{item['Name']} ({item['Code']})</b> · <code>{item['Market']}</code> · <b>{item['Exit_Reasons']}</b><br>
                        매수가: {item['Buy_Price']:,.2f}원 → 현재가: <b>{item['Curr_Price']:,.2f}원 ({item['Return_Pct']:+.2f}%)</b> (보유최고: {item['Peak_Return_Pct']:+.2f}%)<br>
                        <small>손절가(-8%): {item['Stop_Price']:,.2f}원 | 2주저가(트레일링): {item['Trailing_Price']}원 | PSAR: {item['PSAR_Price']:,.2f}원 | {trail_badge}</small>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            del_target = st.selectbox("목록에서 삭제할 종목 선택", ["선택 안 함"] + [f"{x['Name']} ({x['Code']})" for x in exit_list])
            if del_target != "선택 안 함" and st.button("선택 종목 삭제"):
                target_code = del_target.split("(")[-1].replace(")", "")
                holdings = [h for h in load_json_file(PORTFOLIO_FILE, []) if h["Code"] != target_code]
                save_json_file(PORTFOLIO_FILE, holdings)
                st.rerun()

    # 탭 3: 전체 스캔 데이터 테이블
    with tab_all:
        if not scan_df.empty:
            display_cols = ["Code", "Name", "Market", "Close", "Mom_12W_Pct", "RSI_14", "High_52W_Ratio", "Trading_Val_Eok", "Vol_Ratio", "Buy_Signal"]
            st.dataframe(scan_df[display_cols], use_container_width=True, hide_index=True)


if __name__ == "__main__":
    if "--alert-only" in sys.argv:
        run_headless_alert()
    else:
        run_streamlit_app()
