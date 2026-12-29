import argparse
import base64
import csv
import io
import json
import os
import re
import time
import warnings
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone

import FinanceDataReader as fdr
import numpy as np
import pandas as pd
from zoneinfo import ZoneInfo
import requests
import streamlit as st
from bs4 import BeautifulSoup
from PIL import Image

warnings.filterwarnings("ignore")

# 한국 표준시 (KST = UTC+9) 고정 (Streamlit Cloud 해외 서버 시차 방지)
KST = timezone(timedelta(hours=9))

# ==============================================================================
# 0. Streamlit 모바일 웹앱 기본 설정 및 기본 인증 정보
# ==============================================================================
DEFAULT_TELEGRAM_BOT_TOKEN = ""  # st.secrets 또는 환경변수에 설정
DEFAULT_TELEGRAM_CHAT_ID = ""  # st.secrets 또는 환경변수에 설정
DEFAULT_TELEGRAM_REPORT_CHAT_ID = "-5401038625"  # DART 5단계 심층 리포트 전용방
DEFAULT_GEMINI_API_KEY = ""  # st.secrets 또는 환경변수에 설정
DEFAULT_OPENDART_API_KEY = ""  # st.secrets 또는 환경변수에 설정
DEFAULT_GITHUB_GIST_TOKEN = ""  # st.secrets 또는 환경변수에 설정
DEFAULT_GITHUB_GIST_ID = ""  # st.secrets 또는 환경변수에 설정

if "STREAMLIT_SERVER_PORT" in os.environ or os.getenv("RUN_CLI") != "1":
    try:
        st.set_page_config(
            page_title="PSAR 주도주 단기스윙 실전 알림봇",
            page_icon="📈",
            layout="centered",
        )
    except Exception:
        pass

# ==============================================================================
# 1. 실전 매매 시간대 제어 및 백테스팅 검증 단기 매매주기 프리셋
# ==============================================================================

# 국내 정규장 실제 데이터 갱신 시간 (09:00 ~ 15:35 KST)
KRX_REGULAR_OPEN_HM = 900
KRX_REGULAR_CLOSE_HM = 1535

# [실전 보완 1] 일봉 종가 확정 임박 매수 시간대 (장중 거짓 돌파 및 업비트 09시 초기화 회피)
KRX_BUY_CONFIRM_START_HM = 1450        # 주식·ETF 매수 확정 시작 (14:50 KST)
KRX_BUY_CONFIRM_END_HM = 1525          # 일반 주식 매수 마감 (15:25 KST)
ETF_BUY_CONFIRM_END_HM = 1519          # ETF LP 호가 공백(15:20~15:30) 직전 마감 (15:19 KST)
CRYPTO_BUY_CONFIRM_START_HM = 830      # 업비트 일봉(09:00 마감) 확정 구간 시작 (08:30 KST)
CRYPTO_BUY_CONFIRM_END_HM = 858        # 업비트 일봉 초기화 직전 마감 (08:58 KST)

CRYPTO_ALWAYS_OPEN = True              # 업비트 보유종목 리스크 감시 24시간 상시 가동
WARMUP_DAYS = 900                      # 장기 지표 및 신고가 안정화 기간
MAX_WORKERS = 8                        # Naver/KRX IP 차단 방지용 안전 병렬 스레드 수
DEFAULT_TOP_N_PER_ACCOUNT = 5          # 실전 수동 주문 피로도 완화를 위한 기본 3종목 분할

# 계좌별 유니버스 시가총액/순자산 기준
MIN_MARCAP_STOCK = 300_000_000_000     # 일반계좌(KOSPI/KOSDAQ): 시가총액 3,000억 원 이상
MIN_MARCAP_ETF = 100_000_000_000       # 연금계좌(국내 ETF): 순자산총액 1,000억 원 이상
EXCLUDE_LEVERAGED_INVERSE_ETF = True   # 연금계좌 매수 불가(레버리지·인버스·곱버스) 자동 제외

# 기본 매매주기 모드 ("1D_SWING": 단기 일봉 스윙)
DEFAULT_CYCLE_MODE = "1D_SWING"
USE_MARKET_FILTER = True
INTRADAY_HARD_STOP = True              # 장중 저가 기준 손절선 터치 시 즉시 알림
HARD_STOP_LOSS_PCT = -0.08             # 1차 칼손절 (-8%)
EMERGENCY_STOP_LOSS_PCT = -0.12        # 2차 긴급 급락 경보 (-12%, 1차 알림 후 추가 급락 시 재발송)

# 기준 주간 거래대금 (주기별 val_scale 배율이 자동 곱해짐)
BASE_MIN_VAL_STOCK = 20_000_000_000    # 일반계좌(주식) 주간 기준 200억 (1D_SWING: 일간 50억)
BASE_MIN_VAL_ETF = 5_000_000_000       # 연금계좌(ETF) 주간 기준 50억 (1D_SWING: 일간 12.5억)
BASE_MIN_VAL_US = 200_000_000            # 미국주식 주간 $2억 (1D_SWING: 일간 $5,000만)
BASE_MIN_VAL_CRYPTO = 20_000_000_000   # 업비트계좌(코인) 주간 기준 200억 (1D_SWING: 일간 50억)

# 실전 지정가 주문 및 슬리피지 가이드
SLIPPAGE_RATE = 0.001                  # 예상 슬리피지 (0.1%)
LIMIT_ORDER_BUFFER_PCT = 0.015         # 실전 지정가 주문 권장 상한 (+1.5%)
MAX_CHASE_GAP_PCT = 0.025              # 익일 시가 추격 매수 절대 상한 (+2.5%)

# [주식 주도주 조건] 1D_SWING의 일반계좌 주식에만 적용 (백테스트 검증 전 후보 조건)
USE_STOCK_LEADER_FILTER = True         # [최종확정] True: 주도주 필터 활성화
LEADER_MA_BARS = 120                   # 종가 > 120일선
LEADER_HIGH_BARS = 252                 # 252일 고가의
LEADER_HIGH_RATIO = 0.90               # 90% 이상
LEADER_RS_BARS = 120                   # 120일 수익률이
LEADER_RS_PCT = 0.90                   # 대상 주식 중 상위 10%
LEADER_INDEX_MA = 20                   # 지수가 20일선 위일 때만 신규 매수 허용

# [백테스트 방식] 1D_SWING: 완성된 일봉으로 판정 → 다음 거래일 시가 매매, -8% 손절만 즉시
BACKTEST_MODE = True

# [관심 후보] 전략 매수 신호가 없는 계좌에 완화 조건 1종목을 참고용으로 알림 (백테스트 안 됨)
WATCH_PICK_ENABLED = True
WATCH_IGNORE_MARKET_FILTER = False   # True면 하락장에서도 후보를 냄

# [기본 전략] 주봉 PSAR 상향 전환 (AF 시작 0.01, 증가 0.01, 최대 0.4)
# [AI 고속 필터] Gemini API 자동 판정 및 [패스] 종목 알림 제외 옵션
ENABLE_GEMINI_FAST_FILTER = True     # True: 포착 시 뉴스+재무 수집 후 AI 1차 판정 카드 자동 첨부
SKIP_AI_PASS_ALERTS = True           # True: AI가 [패스]로 판정한 종목은 텔레그램 알림 발송 생략
ENABLE_DART_5STEP_REPORT = True      # True: [추적 매수] 종목에 한해 OpenDART 1년치 공시 수집 후 5단계 통합 리포트 자동 발송
DART_CORP_CACHE_FILE = "dart_corp_map_cache.json"

WEEKLY_PSAR_MODE = True
WEEKLY_PSAR_AF = (0.01, 0.01, 0.40)
WEEKLY_TRAIL_TRIGGER = 0.25            # +25% 후
WEEKLY_TRAIL_WEEKS = 2                 # (weekly_psar_state 내부 호환용)
TRAIL_MA_BARS = 20                     # [최종확정] 트레일링 익절 기준선: 일봉 20일선 데드크로스
USE_CLOSE_STOP = True                  # [최종확정] True: 일봉 종가 기준 -8% 손절
BANNED_KEYWORDS = ("레버리지", "인버스", "2X", "곱버스", "선물인버스", "ETN")  # [최종확정] 제외 키워드

# [가짜 상승 필터] 4개 항목 중 통과해야 하는 최소 개수 (0 = 끔)
FAKE_FILTER_MIN = 3                    # [최종확정] 4개 중 3개 이상 통과 (과열아님은 가점 항목)

# [엘리엇 파동 1-2-3파 돌파 필터] 1차 상승(1파) → 피보나치 눌림(2파) → 1차 저항선 돌파(3파 초입)
ENABLE_ELLIOTT_FILTER = False          # True: 엘리엇 1-2-3파 돌파 조건 충족 시에만 매수 포착 (UI 토글 가능)
ELLIOTT_W1_MIN_GAIN = 0.15             # 1파 최소 상승폭 (+15%)
ELLIOTT_W1_MAX_GAIN = 0.60             # 1파 최대 상승폭 (+60%, 과열 테마 제외)
ELLIOTT_W2_MIN_RETRACE = 0.30          # 2파 최소 되돌림 (30%, 피보나치 38.2% 허용오차)
ELLIOTT_W2_MAX_RETRACE = 0.65          # 2파 최대 되돌림 (65%, 피보나치 61.8% 허용오차)
ELLIOTT_MAX_BREAKOUT_PCT = 0.05        # 1차 저항선(R1) 대비 최대 돌파 허용폭 (+5%, 고점 추격 방지)

# [단기 박스권 돌파 후 익일 안착] 일봉 40봉 박스권 → 어제 거래량 돌파 양봉 → 오늘 안착 지지
BOX_LOOKBACK_BARS = 40                 # 박스권 기간: 2봉전 기준 이전 40개 봉
BOX_MAX_RANGE_RATIO = 0.45             # 박스권 최대 변동폭: 45% 이내
BOX_VOL_SURGE_RATIO = 2.0              # 어제 거래량 폭발 배수: 2봉전 대비 200% 이상
BOX_HOLD_TOLERANCE = 0.98              # 오늘 지지 허용 오차: 어제 종가 대비 -2% 이내

# [별도 ETF 데이터 파일] 삽입·삭제·테마 분류는 etf_universe.csv 에서 직접 관리
ETF_UNIVERSE_FILE = "etf_universe.csv"
ETF_UNIVERSE_COLUMNS = ["code", "name", "region", "theme", "role", "enabled", "note"]
DEFAULT_ROTATION_DEFENSE_ETF_CODE = "411060"  # CSV에 role=defense 항목이 없을 때 기본값

# [ETF 투트랙 순환·초입집중 + 4중 방어 파라미터]
ROT_TRACK_A_DRAWDOWN = -0.20            # 트랙A: 252일 고가 대비 -20% 이하
ROT_TRACK_A_VOL_MULT = 1.20             # 트랙A: 최근 5일 거래대금 ≥ 직전 20일 × 1.2배
ROT_BOX_LOOKBACK_DAYS = 40              # 트랙B: 40거래일 베이스 박스권
ROT_BOX_MAX_RANGE = 0.45                # 트랙B: 박스 변동폭 45% 이내
ROT_HIGH_252_MIN_RATIO = 0.85           # 트랙B: 252일 고가의 85% 이상
ROT_HIGH_252_MAX_RATIO = 0.96           # 트랙B: 252일 고가의 96% 이하
ROT_MAX_BREAKOUT_PCT = 0.05             # 트랙B: 박스 상단 돌파 +5% 이내
ROT_RS_SHORT_BARS = 60                  # 60일 상대강도
ROT_RS_LONG_BARS = 120                  # 120일 상대강도
ROT_RS_SHORT_PCT = 0.75                 # 60일 RS 상위 25% 이상
ROT_RS_LONG_MIN_PCT = 0.45              # 120일 RS 중위권 이상
ROT_RS_LONG_MAX_PCT = 0.95              # 120일 RS 최상위 과열 제외
ROT_VOL_SURGE_RATIO = 1.50              # 최근 5일 거래대금 ≥ 직전 20일 × 1.5배
ROT_MAX_DISPARITY_20 = 0.10             # 20일선 이격 +10% 초과 제외
ROT_MAX_DISPARITY_120 = 0.20            # 120일선 이격 +20% 초과 제외
ROT_MAX_WEEKLY_RSI = 75.0               # 주간 RSI(14) 75 이상 과열 제외
ROT_TRACK_B_MIN_SCORE = 3               # 테마 맵 사용 시 4개 중 3개 이상
ROT_MIN_CLUSTER_COUNT = 2               # 동일 테마 동시 강세 최소 종목 수

ROT_CLOSE_STOP_1 = -0.08                # 1차 방어: 종가 -8% → 50% 축소
ROT_CLOSE_STOP_2 = -0.12                # 2차 방어: 종가/장중 -12% → 긴급 정리
ROT_TIME_STOP_DAYS = 35                 # 시간 손절: 진입 후 35거래일(약 7주)
ROT_TIME_STOP_BAND = 0.03               # -3% ~ +3% 정체 구간
ROT_TIME_STOP_RS_PCT = 0.50             # 120일 RS 하위 50% 미만
ROT_INDEX_WEEK_MA = 20                  # 지수 20주선 방어 필터
ROT_TRAIL_TRIGGER_PCT = 0.25            # +25% 도달 후 일봉 20일선 이탈 익절

# 백테스팅 검증 주기별 파라미터 프리셋
CYCLE_PRESETS = {
    "ETF_ROTATION_2TRACK": {
        "label": "ETF 투트랙 순환·초입집중 (ETF_ROTATION_2TRACK)",
        "desc": "etf_universe.csv 등록 ETF 전용 | 트랙B(박스돌파·60일RS상위25%·거래대금1.5배·이격과열제외) + 트랙A(252일-20%↑ 주봉전환) | 20주선 방어·종가-8%절반/-12%·주봉PSAR전량·7주시간손절",
        "bar_unit": "일",
        "resample_rule": None,
        "leader_filter": False,
        "box_breakout_only": False,
        "elliott_only": False,
        "etf_rotation_only": True,
        "index_ma_bars": 20,
        "stock_ma_bars": 20,           # 100이면 신규 상장 ETF 보유분이 감시에서 빠짐 (매수는 130봉 별도 요구)
        "high_lookback_bars": 252,
        "high_min_ratio": 0.80,
        "val_scale": 0.25,
        "vol_avg_bars": 20,
        "vol_surge_ratio": ROT_VOL_SURGE_RATIO,
        "min_candle_strength": 0.50,
        "rsi_period": 14,
        "rsi_min": 45.0,
        "rsi_max": 75.0,
        "mom_bars": 60,
        "trailing_trigger_pct": ROT_TRAIL_TRIGGER_PCT,
        "trailing_low_bars": 10,
        "hard_stop_pct": ROT_CLOSE_STOP_1,
        "psar_af": WEEKLY_PSAR_AF,
    },
    "BOX_BREAKOUT_HOLD": {
        "label": "단기 박스권 돌파 후 익일 안착 (BOX_BREAKOUT_HOLD)",
        "desc": "40봉 박스권(변동폭 45%↓) → 어제 상단 돌파 양봉(거래량 2배↑) → 오늘 안착·지지(-2% 이내)",
        "bar_unit": "일",
        "resample_rule": None,
        "leader_filter": False,
        "box_breakout_only": True,
        "index_ma_bars": 20,
        "stock_ma_bars": 20,
        "high_lookback_bars": 60,
        "high_min_ratio": 0.90,
        "val_scale": 0.25,
        "vol_avg_bars": 20,
        "vol_surge_ratio": 1.50,
        "min_candle_strength": 0.60,
        "rsi_period": 14,
        "rsi_min": 55.0,
        "rsi_max": 78.0,
        "mom_bars": 20,
        "trailing_trigger_pct": 0.15,
        "trailing_low_bars": 5,
        "hard_stop_pct": HARD_STOP_LOSS_PCT,
        "psar_af": (0.03, 0.03, 0.25),
    },
    "ELLIOTT_123": {
        "label": "엘리엇 1-2-3파 돌파 (ELLIOTT_123)",
        "desc": "1차 상승(+15~60%) → 2파 눌림(30~65% 되돌림) → 1차 저항선(R1) 돌파(+5% 이내, 고점추격 방지)",
        "bar_unit": "일",
        "resample_rule": None,
        "leader_filter": True,
        "elliott_only": True,
        "index_ma_bars": 20,
        "stock_ma_bars": 20,
        "high_lookback_bars": 60,
        "high_min_ratio": 0.90,
        "val_scale": 0.25,             # 일간 거래대금 (주식 50억, ETF 12.5억, 코인 50억)
        "vol_avg_bars": 20,
        "vol_surge_ratio": 1.50,
        "min_candle_strength": 0.60,
        "rsi_period": 14,
        "rsi_min": 55.0,
        "rsi_max": 78.0,
        "mom_bars": 20,
        "trailing_trigger_pct": 0.15,  # +15% 도달 시 트레일링 가동
        "trailing_low_bars": 5,        # 직전 5거래일 최저가 이탈 시 익절
        "hard_stop_pct": HARD_STOP_LOSS_PCT,
        "psar_af": (0.03, 0.03, 0.25),
    },
    "1D_SWING": {
        "label": "단기 일봉 스윙 (1D_SWING)",
        "desc": "매일 종가임박 판정 / 20일선·60일신고가 / +15% 후 5일저가 트레일링",
        "bar_unit": "일",
        "resample_rule": None,
        "leader_filter": True,
        "index_ma_bars": 20,
        "stock_ma_bars": 20,
        "high_lookback_bars": 60,
        "high_min_ratio": 0.90,
        "val_scale": 0.25,             # 일간 거래대금 (주식 50억, ETF 12.5억, 코인 50억)
        "vol_avg_bars": 20,
        "vol_surge_ratio": 1.50,
        "min_candle_strength": 0.60,
        "rsi_period": 14,
        "rsi_min": 55.0,
        "rsi_max": 78.0,
        "mom_bars": 20,
        "trailing_trigger_pct": 0.15,  # +15% 도달 시 트레일링 가동
        "trailing_low_bars": 5,        # 직전 5거래일 최저가 이탈 시 익절
        "hard_stop_pct": HARD_STOP_LOSS_PCT,
        "psar_af": (0.03, 0.03, 0.25),
    },
    "2D": {
        "label": "2일봉 스윙 (2D)",
        "desc": "2일 단위 캔들 / 30봉선·90봉신고가 / +20% 후 4봉저가 트레일링",
        "bar_unit": "봉(2일)",
        "resample_rule": "2D",
        "index_ma_bars": 20,
        "stock_ma_bars": 30,
        "high_lookback_bars": 90,
        "high_min_ratio": 0.88,
        "val_scale": 0.40,
        "vol_avg_bars": 15,
        "vol_surge_ratio": 1.40,
        "min_candle_strength": 0.60,
        "rsi_period": 14,
        "rsi_min": 55.0,
        "rsi_max": 78.0,
        "mom_bars": 25,
        "trailing_trigger_pct": 0.20,
        "trailing_low_bars": 4,
        "hard_stop_pct": HARD_STOP_LOSS_PCT,
        "psar_af": (0.025, 0.025, 0.25),
    },
    "W-FRI": {
        "label": "원본 주봉 (W-FRI)",
        "desc": "주봉 기준 / 20주선·52주신고가 / +25% 후 2주저가 트레일링",
        "bar_unit": "주",
        "resample_rule": "W-FRI",
        "index_ma_bars": 10,
        "stock_ma_bars": 20,
        "high_lookback_bars": 52,
        "high_min_ratio": 0.85,
        "val_scale": 1.00,
        "vol_avg_bars": 10,
        "vol_surge_ratio": 1.30,
        "min_candle_strength": 0.60,
        "rsi_period": 14,
        "rsi_min": 55.0,
        "rsi_max": 78.0,
        "mom_bars": 12,
        "trailing_trigger_pct": 0.25,
        "trailing_low_bars": 2,
        "hard_stop_pct": HARD_STOP_LOSS_PCT,
        "psar_af": (0.025, 0.025, 0.25),
    },
}

UPBIT_CRYPTO_LIST = [
    "KRW-BTC", "KRW-ETH", "KRW-XRP", "KRW-SOL", "KRW-DOGE",
    "KRW-ADA", "KRW-TRX", "KRW-AVAX", "KRW-LINK", "KRW-SUI",
    "KRW-XLM", "KRW-HBAR", "KRW-SHIB", "KRW-BCH", "KRW-DOT",
]

CRYPTO_KR_NAME_MAP = {
    "KRW-BTC": "비트코인",
    "KRW-ETH": "이더리움",
    "KRW-XRP": "리플",
    "KRW-SOL": "솔라나",
    "KRW-DOGE": "도지코인",
    "KRW-ADA": "에이다",
    "KRW-TRX": "트론",
    "KRW-AVAX": "아발란체",
    "KRW-LINK": "체인링크",
    "KRW-SUI": "수이",
    "KRW-XLM": "스텔라루멘",
    "KRW-HBAR": "헤데라",
    "KRW-SHIB": "시바이누",
    "KRW-BCH": "비트코인캐시",
    "KRW-DOT": "폴카닷",
}

HOLDINGS_FILE = "holdings.json"
SENT_LOG_FILE = "sent_alerts_log.json"
CATALOG_CACHE_FILE = "symbol_catalog_cache.json"


# ==============================================================================
# 2. 실전 시간대 판별 (정규장 / 종가 확정 구간 / ETF LP 공백 회피) 및 지표 함수
# ==============================================================================
def get_kst_now() -> datetime:
    return datetime.now(KST)


def is_krx_regular_session(now_kst: datetime) -> bool:
    """국내 주식·ETF 정규장 데이터 갱신 시간 판별 (평일 09:00 ~ 15:35 KST)"""
    if now_kst.weekday() >= 5:
        return False
    hm = now_kst.hour * 100 + now_kst.minute
    return KRX_REGULAR_OPEN_HM <= hm <= KRX_REGULAR_CLOSE_HM


def is_etf_lp_restricted(now_kst: datetime) -> bool:
    """국내 ETF 유동성공급자(LP) 호가 의무 면제 구간 판별 (09:00~09:05, 15:20~15:30)"""
    if now_kst.weekday() >= 5:
        return True
    hm = now_kst.hour * 100 + now_kst.minute
    return (900 <= hm <= 905) or (1520 <= hm <= 1530)


def is_buy_confirm_window(now_kst: datetime, market: str, cycle_mode: str = DEFAULT_CYCLE_MODE) -> bool:
    """
    일봉(또는 주봉) 완성 직전 신규 매수 신호 확정 시간대 판별
    - CRYPTO: 매일 08:30 ~ 08:58 KST (09:00 일봉 리셋 직전)
    - ETF: 평일 14:50 ~ 15:19 KST (15:20 LP 철수 직전)
    - KOSPI/KOSDAQ: 평일 14:50 ~ 15:25 KST
    - W-FRI(주봉)일 경우 금요일에만 확정 판정
    """
    hm = now_kst.hour * 100 + now_kst.minute
    if market == "CRYPTO":
        if cycle_mode == "W-FRI" and now_kst.weekday() != 4:
            return False
        return CRYPTO_BUY_CONFIRM_START_HM <= hm <= CRYPTO_BUY_CONFIRM_END_HM

    if now_kst.weekday() >= 5:
        return False
    if cycle_mode in ("W-FRI", "ETF_ROTATION_2TRACK") and now_kst.weekday() != 4:
        return False

    if market == "ETF":
        return KRX_BUY_CONFIRM_START_HM <= hm <= ETF_BUY_CONFIRM_END_HM
    return KRX_BUY_CONFIRM_START_HM <= hm <= KRX_BUY_CONFIRM_END_HM


def get_session_status_summary(now_kst: datetime, cycle_mode: str) -> dict:
    """현재 시각 기준 시장별 매수 확정 여부 및 감시 모드 요약"""
    krx_open = is_krx_regular_session(now_kst)
    stock_buy_ok = is_buy_confirm_window(now_kst, "KOSPI", cycle_mode)
    etf_buy_ok = is_buy_confirm_window(now_kst, "ETF", cycle_mode)
    crypto_buy_ok = is_buy_confirm_window(now_kst, "CRYPTO", cycle_mode)
    lp_gap = is_etf_lp_restricted(now_kst)

    return {
        "krx_open": krx_open,
        "stock_buy_ok": stock_buy_ok,
        "etf_buy_ok": etf_buy_ok,
        "crypto_buy_ok": crypto_buy_ok,
        "etf_lp_gap": lp_gap,
    }


BAR_ANCHOR = pd.Timestamp("2000-01-03")  # 2일·3일봉 묶음의 고정 기준일 (조회 시작일과 무관)


def resample_bars(daily_df: pd.DataFrame, rule: str, agg: dict) -> pd.DataFrame:
    """일봉을 상위 주기 봉으로 변환. N일봉은 고정 기준일로 묶어 매일 동일한 구성을 유지"""
    if rule != "2D":
        return daily_df.resample(rule).agg(agg).dropna()
    keys = (daily_df.index.normalize() - BAR_ANCHOR).days // int(rule[0])
    bars = daily_df.assign(_date=daily_df.index).groupby(keys).agg({**agg, "_date": "last"})
    return bars.set_index("_date").dropna()


def _bt_buy_prefix(cycle_mode: str) -> str:
    return {"1D_SWING": "", "ETF_ROTATION_2TRACK": "ROT", "ELLIOTT_123": "ELL",
            "BOX_BREAKOUT_HOLD": "BOX"}.get(cycle_mode, f"{cycle_mode}_")


def _bt_buy_key(cycle_mode, pre, acc, code, day_date) -> str:
    return f"{_bt_buy_prefix(cycle_mode)}{'PRE' if pre else 'BUY'}|{acc}|{code}|{day_date}"


def is_cycle_bar_close_day(cycle_mode, now_kst, us_only=False, crypto_only=False, confirmed=False) -> bool:
    """2D는 2일봉 마감일(주식·ETF는 금요일 포함), W-FRI·투트랙은 금요일 봉 마감일"""
    if cycle_mode not in ("2D", "W-FRI", "ETF_ROTATION_2TRACK"):
        return True
    if us_only:
        day = now_kst.astimezone(ZoneInfo("America/New_York")).date()
    elif crypto_only and confirmed:
        day = (now_kst - timedelta(hours=9, days=1)).date()
    else:
        day = now_kst.date()
    if cycle_mode != "2D":
        return day.weekday() == 4
    closes = (pd.Timestamp(day) - BAR_ANCHOR).days % 2 == 1
    return closes or (not crypto_only and day.weekday() == 4)


def calculate_psar(df: pd.DataFrame, af_start=0.03, af_step=0.03, af_max=0.25) -> pd.Series:
    """Wilder Parabolic SAR (PSAR) 계산"""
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
    """Wilder 방식(ewm(alpha=1/14)) RSI 계산"""
    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))


def account_market(acc: str) -> str:
    return {"업비트계좌": "CRYPTO", "연금계좌": "ETF", "미국계좌": "US_SP"}.get(acc, "KOSPI")


def format_price(px: float, market: str = "KOSPI") -> str:
    """자산군별 원화 단가 표기"""
    if pd.isna(px):
        return "-"
    if market.startswith("US"):
        return f"${px:,.2f}"
    if market == "CRYPTO" and px < 1000:
        return f"{px:,.2f}원"
    return f"{px:,.0f}원"


def format_qty(qty: float) -> str:
    """보유 수량 표기 (정수는 정수형, 소수는 4자리)"""
    if pd.isna(qty):
        return "0"
    if float(qty).is_integer():
        return f"{int(qty):,}"
    return f"{qty:,.4f}"


# ==============================================================================
# 3. 계좌별 유니버스 및 고속 종목 사전(Catalog) 조회
# ==============================================================================
def _fetch_naver_mobile_market_page(mkt_name: str, page: int, page_size: int = 100) -> list[dict]:
    """네이버 모바일 시가총액 JSON API 단건 페이지 고속 조회"""
    url = f"https://m.stock.naver.com/api/stocks/marketValue/{mkt_name}?page={page}&pageSize={page_size}"
    rows = []
    try:
        res = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=4)
        if res.status_code != 200:
            return rows
        stocks = res.json().get("stocks", [])
        for s in stocks:
            code = str(s.get("itemCode", "")).strip().zfill(6)
            name = str(s.get("stockName", "")).strip()
            mv_txt = str(s.get("marketValue", "0")).replace(",", "").strip()
            marcap_won = float(mv_txt) * 1e8 if mv_txt.replace(".", "", 1).isdigit() else 0.0
            if code.isdigit() and len(code) == 6 and name:
                rows.append({
                    "Code": code,
                    "Name": name,
                    "Market": mkt_name,
                    "Account": "일반계좌",
                    "Marcap": marcap_won,
                })
    except Exception:
        pass
    return rows


def fetch_fast_krx_stocks(min_marcap_won: int, max_pages_per_mkt: int = 12) -> pd.DataFrame:
    """KOSPI/KOSDAQ 종목 고속 병렬 조회"""
    tasks = [
        (mkt, pg)
        for mkt in ("KOSPI", "KOSDAQ")
        for pg in range(1, max_pages_per_mkt + 1)
    ]
    all_rows = []
    with ThreadPoolExecutor(max_workers=8) as ex:
        futs = [ex.submit(_fetch_naver_mobile_market_page, m, p, 100) for m, p in tasks]
        for fut in as_completed(futs):
            all_rows.extend(fut.result())

    if not all_rows:
        return pd.DataFrame()

    df = pd.DataFrame(all_rows).drop_duplicates(subset=["Code"])
    if min_marcap_won > 0:
        df = df[df["Marcap"] >= min_marcap_won].copy()
    return df.reset_index(drop=True)


def fetch_naver_marcap(min_marcap_won: int) -> pd.DataFrame:
    """KRX 조회 실패 시 고속 병렬 크롤링 Fallback"""
    fast_df = fetch_fast_krx_stocks(min_marcap_won, max_pages_per_mkt=12 if min_marcap_won == 0 else 6)
    if not fast_df.empty:
        return fast_df

    headers = {"User-Agent": "Mozilla/5.0"}
    min_marcap_eok = min_marcap_won / 1e8
    rows = []
    max_pg = 12 if min_marcap_won > 0 else 20

    for sosok, mkt_name in [(0, "KOSPI"), (1, "KOSDAQ")]:
        for page in range(1, max_pg + 1):
            url = f"https://finance.naver.com/sise/sise_market_sum.naver?sosok={sosok}&page={page}"
            try:
                res = requests.get(url, headers=headers, timeout=4)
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
                    if min_marcap_eok > 0 and marcap_eok < min_marcap_eok:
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
    """일반계좌 대상에서 네이버 시총 목록에 섞인 ETF·ETN 제외"""
    df = _load_general_account_raw(min_marcap)
    if df.empty:
        return df
    etfs = load_pension_account_etfs(0, exclude_lev_inv=False)
    etf_codes = set(etfs["Code"]) if not etfs.empty else set()
    banned_mask = df["Name"].str.upper().apply(lambda x: any(kw in x for kw in BANNED_KEYWORDS))
    keep = ~df["Code"].isin(etf_codes) & ~banned_mask
    return df[keep].reset_index(drop=True)


def _load_general_account_raw(min_marcap: int) -> pd.DataFrame:
    """[일반계좌 매매 대상] KOSPI 및 KOSDAQ 종목"""
    fast_df = fetch_fast_krx_stocks(min_marcap, max_pages_per_mkt=30 if min_marcap == 0 else 15)
    if not fast_df.empty:
        return fast_df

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
def load_pension_account_etfs(min_marcap: int, exclude_lev_inv: bool = EXCLUDE_LEVERAGED_INVERSE_ETF) -> pd.DataFrame:
    """[연금계좌 매매 대상] 국내 상장 ETF"""
    records = []
    try:
        url = "https://finance.naver.com/api/sise/etfItemList.nhn"
        resp = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=5)
        if resp.status_code == 200:
            items = resp.json().get("result", {}).get("etfItemList", [])
            for item in items:
                code = str(item.get("itemcode", "")).strip().upper().zfill(6)
                name = str(item.get("itemname", "")).strip()
                marcap_eok = float(item.get("marketSum", 0) or 0)
                marcap = marcap_eok * 1e8
                if re.fullmatch(r"[0-9A-Z]{6}", code) and marcap >= min_marcap:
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

    if exclude_lev_inv:
        banned_keywords = ("레버리지", "인버스", "2X", "곱버스", "선물인버스")
        df = df[~df["Name"].apply(lambda x: any(kw in x.upper() for kw in banned_keywords))].copy()

    return df.drop_duplicates(subset=["Code"]).reset_index(drop=True)


def load_etf_universe_raw_df(path: str = ETF_UNIVERSE_FILE) -> pd.DataFrame:
    """별도 ETF 데이터 파일(CSV) 전체 행 로드 (UI 편집용 · enabled=N 포함)"""
    if not os.path.exists(path):
        return pd.DataFrame(columns=ETF_UNIVERSE_COLUMNS)
    # 엑셀에서 'CSV(쉼표)'로 저장하면 CP949가 되므로 두 인코딩을 모두 시도
    for enc in ("utf-8-sig", "cp949"):
        try:
            with open(path, "r", encoding=enc, newline="") as f:
                raw_rows = list(csv.DictReader(f))
            return pd.DataFrame(normalize_etf_rows(raw_rows), columns=ETF_UNIVERSE_COLUMNS)
        except UnicodeDecodeError:
            continue
        except Exception:
            break
    return pd.DataFrame(columns=ETF_UNIVERSE_COLUMNS)


def normalize_etf_rows(raw_rows: list) -> list[dict]:
    """코드·역할·활성 여부 표준화 (빈 값 제거, 중복 코드는 마지막 행 우선)"""
    result = {}
    for raw in raw_rows:
        def text(key, default=""):
            v = raw.get(key)
            if v is None or (isinstance(v, float) and np.isnan(v)):
                return default
            return str(v).strip() or default

        code = re.sub(r"\s+", "", text("code")).upper()
        if not code:
            continue
        code = code.zfill(6)  # 엑셀이 지운 앞자리 0 복원
        if not re.fullmatch(r"[0-9A-Z]{6}", code):
            continue
        role = text("role", "theme").lower()
        enabled = text("enabled", "Y").upper()
        result.pop(code, None)
        result[code] = {
            "code": code,
            "name": text("name"),
            "region": text("region", "국내"),
            "theme": text("theme"),
            "role": role if role in ("theme", "core", "defense") else "theme",
            "enabled": "Y" if enabled in ("Y", "YES", "1", "TRUE", "O") else "N",
            "note": text("note"),
        }
    return list(result.values())


def save_etf_universe_raw_df(df: pd.DataFrame, path: str = ETF_UNIVERSE_FILE) -> int:
    """UI에서 수정한 ETF 목록을 UTF-8 BOM CSV(엑셀 호환)로 저장하고 유효 건수를 반환"""
    clean_rows = normalize_etf_rows(df.to_dict("records")) if df is not None else []
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=ETF_UNIVERSE_COLUMNS)
        writer.writeheader()
        writer.writerows(clean_rows)
    return len(clean_rows)


def load_managed_etf_universe(
    path: str = ETF_UNIVERSE_FILE,
    exclude_lev_inv: bool = EXCLUDE_LEVERAGED_INVERSE_ETF,
) -> pd.DataFrame:
    """
    [연금계좌 스캔 전용] etf_universe.csv 에 등록되고 enabled=Y 인 ETF만 반환.
    파일이 없거나 비어 있으면 빈 DataFrame을 반환(네이버 전체 ETF로 임의 확장하지 않음).
    """
    columns = ["Code", "Name", "Market", "Account", "Marcap", "Theme", "Role", "Region"]
    raw_df = load_etf_universe_raw_df(path)
    active = raw_df[raw_df["enabled"] == "Y"]
    if active.empty:
        print(f"[경고] {path} 에 활성 ETF가 없어 ETF 스캔을 건너뜁니다.")
        return pd.DataFrame(columns=columns)

    # 종목명이 비어 있는 행 및 순자산총액(Marcap)은 네이버 전체 목록에서 보조 조회
    meta_map = {}
    try:
        naver_all = load_pension_account_etfs(0, exclude_lev_inv=False)
        for row in naver_all.itertuples(index=False):
            meta_map[str(row.Code).upper()] = (str(row.Name), float(row.Marcap))
    except Exception:
        pass

    records = []
    banned_keywords = ("레버리지", "인버스", "2X", "곱버스", "선물인버스")
    for row in active.itertuples(index=False):
        nv_name, nv_marcap = meta_map.get(row.code, ("", 0.0))
        final_name = row.name or nv_name or row.code
        if exclude_lev_inv and any(kw in final_name.upper() for kw in banned_keywords):
            continue
        records.append({
            "Code": row.code, "Name": final_name, "Market": "ETF", "Account": "연금계좌",
            "Marcap": nv_marcap, "Theme": row.theme, "Role": row.role, "Region": row.region,
        })
    return pd.DataFrame(records, columns=columns)


def get_managed_etf_maps() -> tuple[dict[str, str], str]:
    """etf_universe.csv 기준 테마 동시성 매핑({code: theme})과 방어 자산 코드 반환"""
    raw_df = load_etf_universe_raw_df()
    active = raw_df[raw_df["enabled"] == "Y"]
    theme_map = {r.code: r.theme for r in active.itertuples(index=False) if r.role == "theme" and r.theme}
    defs = active[active["role"] == "defense"]["code"].tolist()
    return theme_map, (defs[0] if defs else DEFAULT_ROTATION_DEFENSE_ETF_CODE)


def load_upbit_account_cryptos() -> pd.DataFrame:
    """[업비트계좌 매매 대상] 업비트 KRW 마켓 주요 가상화폐"""
    rows = []
    for market_code in UPBIT_CRYPTO_LIST:
        sym = market_code.replace("KRW-", "")
        kr_name = CRYPTO_KR_NAME_MAP.get(market_code, f"{sym}/KRW")
        rows.append({
            "Code": market_code,
            "Name": kr_name,
            "Market": "CRYPTO",
            "Account": "업비트계좌",
            "Marcap": np.inf,
        })
    return pd.DataFrame(rows)


@st.cache_data(ttl=86400, show_spinner=False)
def get_symbol_lookup_catalog() -> dict:
    """Gemini 추출 결과 검증 및 표 편집용 고속 종목 사전 (로컬 JSON 캐시 우선 사용)"""
    today_tag = get_kst_now().strftime("%Y-%m-%d")
    if os.path.exists(CATALOG_CACHE_FILE):
        try:
            with open(CATALOG_CACHE_FILE, "r", encoding="utf-8") as f:
                cached = json.load(f)
            if cached.get("date") == today_tag and cached.get("by_code"):
                return cached
        except Exception:
            pass

    by_code = {}
    by_norm_name = {}

    df_stocks = load_general_account_stocks(0)
    df_etfs = load_pension_account_etfs(0, exclude_lev_inv=False)
    df_cryptos = load_upbit_account_cryptos()

    for df_part in [df_etfs, df_stocks, df_cryptos]:
        if df_part is None or df_part.empty:
            continue
        for row in df_part.itertuples(index=False):
            code = str(row.Code).strip().upper()
            name = str(row.Name).strip()
            acc = str(row.Account).strip()
            mkt = str(row.Market).strip()
            info = {"code": code, "name": name, "account": acc, "market": mkt}
            by_code[code] = info
            norm_n = re.sub(r"\s+", "", name).upper()
            if norm_n:
                by_norm_name[norm_n] = info

    aliases = {
        "하이닉스": "000660",
        "SK하이닉스": "000660",
        "삼성전자": "005930",
        "카페24": "042000",
        "인텔리안테크": "189300",
        "이마트": "139480",
    }
    for alias_name, target_code in aliases.items():
        if target_code in by_code:
            by_norm_name[re.sub(r"\s+", "", alias_name).upper()] = by_code[target_code]

    for m_code, kr_name in CRYPTO_KR_NAME_MAP.items():
        sym = m_code.replace("KRW-", "")
        info = {"code": m_code, "name": kr_name, "account": "업비트계좌", "market": "CRYPTO"}
        by_code[m_code] = info
        by_code[sym] = info
        by_norm_name[kr_name] = info
        by_norm_name[sym] = info
        by_norm_name[f"{sym}/KRW"] = info

    catalog_data = {"date": today_tag, "by_code": by_code, "by_norm_name": by_norm_name}
    try:
        with open(CATALOG_CACHE_FILE, "w", encoding="utf-8") as f:
            json.dump(catalog_data, f, ensure_ascii=False)
    except Exception:
        pass

    return catalog_data


# ==============================================================================
# 4. Gemini Vision API 기반 계좌잔고 캡쳐 자동 추출 엔진
# ==============================================================================
def get_gemini_api_key() -> str:
    """세션 입력값 -> 환경변수 -> st.secrets -> 기본값 순으로 Gemini API Key 조회"""
    key = st.session_state.get("ui_gemini_api_key", "").strip()
    if not key:
        key = os.getenv("GEMINI_API_KEY", "").strip() or os.getenv("GOOGLE_API_KEY", "").strip()
    try:
        if not key and "GEMINI_API_KEY" in st.secrets:
            key = str(st.secrets["GEMINI_API_KEY"]).strip()
        if not key and "GOOGLE_API_KEY" in st.secrets:
            key = str(st.secrets["GOOGLE_API_KEY"]).strip()
    except Exception:
        pass
    if not key:
        key = DEFAULT_GEMINI_API_KEY.strip()
    return key


def extract_holdings_with_gemini(image_bytes: bytes, api_key: str) -> tuple[pd.DataFrame, str]:
    """
    Gemini Vision API(gemini-3.8-flash / gemini-flash-latest)를 호출하여 계좌잔고 캡쳐화면에서
    보유 종목(계좌구분, 종목코드, 종목명, 진입 평단가, 보유 수량)을 고속 JSON 구조화 출력으로 정밀 추출
    """
    columns = ["선택", "계좌 구분", "종목코드", "종목명", "진입 평단가 (원)", "보유 수량", "손절가 (-8%)"]
    if not api_key:
        return pd.DataFrame(columns=columns), "Gemini API Key가 입력되지 않았습니다."

    pil_img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    max_w = 1280
    if pil_img.width > max_w:
        ratio = max_w / float(pil_img.width)
        new_h = max(1, int(pil_img.height * ratio))
        pil_img = pil_img.resize((max_w, new_h), Image.Resampling.LANCZOS)

    buf = io.BytesIO()
    pil_img.save(buf, format="JPEG", quality=88)
    b64_image = base64.b64encode(buf.getvalue()).decode("utf-8")

    prompt = """
한국 증권사(삼성증권 mPOP, 키움, 미래에셋, 한국투자, NH나무, 토스증권 등) 및 업비트(Upbit) 계좌잔고 캡쳐 이미지에서 보유 종목을 추출해 JSON 배열로 반환하세요.

[추출 규칙]
1. name: 화면에 표시된 종목명 또는 코인명 (예: "삼성전자", "SK하이닉스", "TIGER 미국S&P500", "비트코인")
2. code: 6자리 종목코드(예: "005930") 또는 업비트 코드(예: "KRW-BTC")가 보이면 기입, 없으면 ""
3. account: 업비트/코인이면 "업비트계좌", ETF(KODEX, TIGER, ACE, SOL, RISE, KBSTAR, PLUS 등) 또는 연금계좌면 "연금계좌", 일반 국내주식은 "일반계좌"
4. entry_price: 반드시 '매입단가', '평균단가', '매수평균가', '평단가', '매입가' 숫자만 추출 ('현재가', '평가금액', '매입금액'과 혼동 금지, entry_price × quantity ≈ 매입금액)
5. quantity: '보유수량', '잔고수량', '수량', '보유' 숫자 추출
6. 보이는 모든 보유 종목을 순서대로 누락 없이 포함하세요.
""".strip()

    base_gen_config = {
        "temperature": 0.0,
        "responseMimeType": "application/json",
        "responseSchema": {
            "type": "ARRAY",
            "items": {
                "type": "OBJECT",
                "properties": {
                    "account": {
                        "type": "STRING",
                        "enum": ["일반계좌", "연금계좌", "업비트계좌", "미국계좌"],
                    },
                    "code": {"type": "STRING"},
                    "name": {"type": "STRING"},
                    "entry_price": {"type": "NUMBER"},
                    "quantity": {"type": "NUMBER"},
                },
                "required": ["account", "code", "name", "entry_price", "quantity"],
            },
        },
    }

    last_err = ""
    raw_items = None
    attempts = [
        ("gemini-3.8-flash", True),
        ("gemini-3.8-flash", False),
        ("gemini-flash-latest", True),
        ("gemini-flash-latest", False),
    ]

    for model_name, disable_thinking in attempts:
        gen_cfg = dict(base_gen_config)
        if disable_thinking:
            gen_cfg["thinkingConfig"] = {"thinkingBudget": 0}

        payload = {
            "contents": [
                {
                    "parts": [
                        {"text": prompt},
                        {
                            "inline_data": {
                                "mime_type": "image/jpeg",
                                "data": b64_image,
                            }
                        },
                    ]
                }
            ],
            "generationConfig": gen_cfg,
        }

        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_name}:generateContent?key={api_key}"
        try:
            resp = requests.post(url, json=payload, timeout=(10, 90))
            if resp.status_code != 200:
                try:
                    err_msg = resp.json().get("error", {}).get("message", resp.text[:200])
                except Exception:
                    err_msg = resp.text[:200]
                last_err = f"Gemini API 오류 ({resp.status_code}): {err_msg}"
                continue

            res_json = resp.json()
            candidates = res_json.get("candidates", [])
            if not candidates:
                last_err = "Gemini 응답에 결과가 비어 있습니다."
                continue

            text_out = candidates[0].get("content", {}).get("parts", [{}])[0].get("text", "").strip()
            text_out = re.sub(r"^```(?:json)?\s*|\s*```$", "", text_out).strip()
            parsed = json.loads(text_out)
            if isinstance(parsed, list):
                raw_items = parsed
                break
        except Exception as e:
            last_err = f"Gemini 호출 예외: {e}"

    if raw_items is None:
        return pd.DataFrame(columns=columns), last_err or "Gemini 추출 실패"

    catalog = get_symbol_lookup_catalog()
    by_code = catalog["by_code"]
    by_norm_name = catalog["by_norm_name"]

    rows = []
    for item in raw_items:
        name = str(item.get("name", "") or "").strip()
        code = str(item.get("code", "") or "").strip().upper()
        acc = str(item.get("account", "일반계좌") or "일반계좌").strip()
        if acc not in ("일반계좌", "연금계좌", "업비트계좌", "미국계좌"):
            acc = "일반계좌"

        try:
            entry_px = float(str(item.get("entry_price", 0)).replace(",", ""))
        except Exception:
            entry_px = 0.0

        try:
            qty_val = float(str(item.get("quantity", 0)).replace(",", ""))
        except Exception:
            qty_val = 0.0

        if not name and not code:
            continue

        norm_n = re.sub(r"\s+", "", name).upper()
        if code.isdigit() and len(code) < 6 and acc in ("일반계좌", "연금계좌"):
            code = code.zfill(6)

        if not code and norm_n in by_norm_name:
            matched = by_norm_name[norm_n]
            code = matched["code"]
            if matched["account"] in ("연금계좌", "업비트계좌"):
                acc = matched["account"]
        elif code in by_code:
            matched = by_code[code]
            if not name:
                name = matched["name"]
            if matched["account"] in ("연금계좌", "업비트계좌"):
                acc = matched["account"]

        if acc == "업비트계좌" and code and not code.startswith("KRW-"):
            code = f"KRW-{code}"

        mkt = account_market(acc)
        stop_px = entry_px * (1.0 + HARD_STOP_LOSS_PCT)

        rows.append({
            "선택": True,
            "계좌 구분": acc,
            "종목코드": code,
            "종목명": name,
            "진입 평단가 (원)": round(entry_px, 2),
            "보유 수량": round(qty_val, 4),
            "손절가 (-8%)": format_price(stop_px, mkt) if entry_px > 0 else "0원",
        })

    return pd.DataFrame(rows, columns=columns), ""


def normalize_edited_holdings_df(df: pd.DataFrame) -> pd.DataFrame:
    """사용자가 표에서 수정·추가한 행의 종목코드/종목명 보완 및 손절가(-8%) 계산"""
    columns = ["선택", "계좌 구분", "종목코드", "종목명", "진입 평단가 (원)", "보유 수량", "손절가 (-8%)"]
    if df is None or df.empty:
        return pd.DataFrame(columns=columns)

    catalog = get_symbol_lookup_catalog()
    by_code = catalog["by_code"]
    by_norm_name = catalog["by_norm_name"]

    normalized = []
    for _, row in df.iterrows():
        sel = bool(row.get("선택", True))
        acc = str(row.get("계좌 구분", "일반계좌") or "일반계좌").strip()
        if acc not in ("일반계좌", "연금계좌", "업비트계좌", "미국계좌"):
            acc = "일반계좌"

        code = str(row.get("종목코드", "") or "").strip().upper()
        name = str(row.get("종목명", "") or "").strip()

        if code.isdigit() and len(code) < 6 and acc in ("일반계좌", "연금계좌"):
            code = code.zfill(6)

        if code and not name and code in by_code:
            name = by_code[code]["name"]

        if name and not code:
            norm_n = re.sub(r"\s+", "", name).upper()
            if norm_n in by_norm_name:
                code = by_norm_name[norm_n]["code"]
                acc = by_norm_name[norm_n]["account"]

        if acc == "업비트계좌" and code and not code.startswith("KRW-"):
            code = f"KRW-{code}"

        try:
            entry_px = float(row.get("진입 평단가 (원)", 0.0) or 0.0)
        except Exception:
            entry_px = 0.0

        try:
            qty_val = float(row.get("보유 수량", 0.0) or 0.0)
        except Exception:
            qty_val = 0.0

        mkt = account_market(acc)
        stop_px = entry_px * (1.0 + HARD_STOP_LOSS_PCT)

        normalized.append({
            "선택": sel,
            "계좌 구분": acc,
            "종목코드": code,
            "종목명": name,
            "진입 평단가 (원)": entry_px,
            "보유 수량": qty_val,
            "손절가 (-8%)": format_price(stop_px, mkt) if entry_px > 0 else "0원",
        })

    return pd.DataFrame(normalized, columns=columns)


# ==============================================================================
# 5. 실시간 시세 수집 및 계좌별 시장 추세 마켓 타이밍 필터
# ==============================================================================
def fetch_upbit_daily(market_code: str, start_date: str, end_date: str) -> pd.DataFrame:
    """업비트 실시간 일봉(현재가 포함) 수집"""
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


@st.cache_data(ttl=86400, show_spinner=False)
def load_us_account_stocks() -> pd.DataFrame:
    """[미국계좌] S&P500 + 나스닥100"""
    found = {}
    try:
        for row in fdr.StockListing("S&P500").itertuples():
            sym = {"BRKB": "BRK-B", "BFB": "BF-B"}.get(row.Symbol, row.Symbol.replace(".", "-"))
            found[sym] = (row.Name, "US_SP")
    except Exception as e:
        print("S&P500 목록 조회 실패:", e)
    try:
        r = requests.get("https://api.nasdaq.com/api/quote/list-type/nasdaq100",
                         headers={"User-Agent": "Mozilla/5.0", "Accept": "application/json"}, timeout=15)
        for row in r.json()["data"]["data"]["rows"]:
            sym = row["symbol"].replace(".", "-")
            found.setdefault(sym, (row["companyName"], "US_NQ"))
    except Exception as e:
        print("나스닥100 목록 조회 실패:", e)
    return pd.DataFrame([dict(Code=k, Name=v[0], Market=v[1], Account="미국계좌") for k, v in found.items()],
                        columns=["Code", "Name", "Market", "Account"])


def fetch_market_bull_status(end_date: str, cfg: dict, crypto_only: bool = False, live: bool = False,
                             confirmed_close: bool = False) -> dict:
    """선택된 매매주기(cfg) 기준 시장별 지수 이평선 마켓 타이밍 필터 점검"""
    if not USE_MARKET_FILTER:
        return {"KOSPI": True, "KOSDAQ": True, "ETF": True, "CRYPTO": True, "US_SP": True, "US_NQ": True}

    rule = cfg["resample_rule"]
    ma_bars = cfg["index_ma_bars"]
    fetch_start = (pd.Timestamp(end_date) - timedelta(days=250)).strftime("%Y-%m-%d")
    status = {"KOSPI": False, "KOSDAQ": False, "ETF": False, "CRYPTO": False}

    def _check_bull(daily_df: pd.DataFrame) -> bool:
        if daily_df is None or daily_df.empty:
            return False
        if rule:
            bar_df = resample_bars(daily_df, rule, {"Close": "last"})
        else:
            bar_df = daily_df[["Close"]].dropna().copy()
        if len(bar_df) < ma_bars:
            return False
        bar_df["MA"] = bar_df["Close"].rolling(window=ma_bars).mean()
        return bool(bar_df["Close"].iloc[-1] > bar_df["MA"].iloc[-1])

    if not crypto_only:
        for mkt, syms in [("KOSPI", ["KS11", "^KS11"]), ("KOSDAQ", ["KQ11", "^KQ11"])]:
            for sym in syms:
                try:
                    daily = fdr.DataReader(sym, fetch_start, end_date)
                    if daily is not None and not daily.empty:
                        status[mkt] = _check_bull(completed_bars(daily, "KOSPI", get_kst_now()) if (bt_active(cfg) or confirmed_close) and not live else daily)
                        break
                except Exception:
                    continue
        status["ETF"] = status["KOSPI"]  # ETF는 기존대로 20일선만 적용

        if USE_STOCK_LEADER_FILTER and cfg.get("leader_filter") and LEADER_INDEX_MA != ma_bars:
            for mkt, sym in [("KOSPI", "KS11"), ("KOSDAQ", "KQ11")]:
                try:
                    daily = fdr.DataReader(sym, fetch_start, end_date)
                    if bt_active(cfg) and not live:
                        daily = completed_bars(daily, "KOSPI", get_kst_now())
                    close = daily["Close"].dropna()
                    status[mkt] &= bool(close.iloc[-1] > close.rolling(LEADER_INDEX_MA).mean().iloc[-1])
                except Exception:
                    status[mkt] = False  # 지수 확인 실패 시 신규 매수 보류

    if not crypto_only:
        for mkt, sym in [("US_SP", "US500"), ("US_NQ", "IXIC")]:
            try:
                daily = fdr.DataReader(sym, fetch_start, end_date)
                status[mkt] = _check_bull(completed_bars(daily, mkt, get_kst_now()))
            except Exception:
                status[mkt] = False

    if not crypto_only and cfg.get("etf_rotation_only"):
        w_start = (pd.Timestamp(end_date) - timedelta(days=400)).strftime("%Y-%m-%d")
        for mkt, sym in [("KOSPI", "KS11"), ("US_SP", "US500")]:
            try:
                daily = fdr.DataReader(sym, w_start, end_date)
                if bt_active(cfg) and not live:
                    daily = completed_bars(daily, mkt, get_kst_now())
                w_close = resample_bars(daily, "W-FRI", {"Close": "last"})["Close"]
                status[mkt] = bool(len(w_close) >= ROT_INDEX_WEEK_MA
                                   and w_close.iloc[-1] > w_close.rolling(ROT_INDEX_WEEK_MA).mean().iloc[-1])
            except Exception:
                status[mkt] = False
        status["ETF"] = bool(status["KOSPI"] or status["US_SP"])

    btc_daily = fetch_upbit_daily("KRW-BTC", fetch_start, end_date)
    status["CRYPTO"] = _check_bull(completed_bars(btc_daily, "CRYPTO", get_kst_now())
                                   if (bt_active(cfg) or confirmed_close) and not btc_daily.empty else btc_daily)

    return status


# ==============================================================================
# 6. 단기/주기별 복합 검색식 판정 및 실전 주문 가이드 산출
# ==============================================================================
def bt_active(cfg: dict) -> bool:
    return BACKTEST_MODE and bool(
        cfg.get("leader_filter") or cfg.get("box_breakout_only") or cfg.get("etf_rotation_only"))


def completed_bars(daily: pd.DataFrame, market: str, now: datetime) -> pd.DataFrame:
    """확정된 일봉만 남김 (주식·ETF는 15:40 이후 당일 확정, 코인은 다음날 09:00 확정)"""
    days = daily.index.date
    if market.startswith("US"):  # 뉴욕 시간 16:15 이후 당일 확정
        et = now.astimezone(ZoneInfo("America/New_York"))
        keep_today = et.hour * 100 + et.minute >= 1615
        return daily[days <= et.date()] if keep_today else daily[days < et.date()]
    if market == "CRYPTO":
        return daily[days < (now - timedelta(hours=9)).date()]
    if now.hour * 100 + now.minute >= 1540:
        return daily[days <= now.date()]
    return daily[days < now.date()]


def weekly_psar_state(daily: pd.DataFrame) -> pd.DataFrame:
    """날짜별로 '그날까지 알 수 있는' 주봉 PSAR 값 계산 (앱·백테스트 공용, 미래 데이터 미사용)
    buy: 진행 중인 주봉이 처음 상향 전환한 날 / w_*: 마지막 확정 주봉"""
    af0, step, af_max = WEEKLY_PSAR_AF
    d = daily[["High", "Low", "Close"]].dropna()
    weeks = d.index.to_period("W-FRI")
    groups = [g for _, g in d.groupby(weeks, sort=True)]
    H, L, C, P = [], [], [], []
    rows, done = [], (np.nan, np.nan, np.nan, None)
    bull, ep, af = True, np.nan, af0

    def next_sar(high, low):
        sar = P[-1] + af * (ep - P[-1])
        if bull:
            sar = min(sar, L[-1], L[-2])
            return (ep, True) if low < sar else (sar, False)
        sar = max(sar, H[-1], H[-2])
        return (ep, True) if high > sar else (sar, False)

    for i, g in enumerate(groups):
        high = g["High"].cummax().values
        low = g["Low"].cummin().values
        close = g["Close"].values
        fired = False
        for k, day in enumerate(g.index):
            buy = False
            if i >= 2:
                sar, _ = next_sar(high[k], low[k])
                cross = C[-1] <= P[-1] and close[k] > sar
                buy, fired = bool(cross and not fired), fired or bool(cross)
            if day.weekday() >= 4 and i >= 2:  # 금요일 이후면 이번 주 확정
                prev_low = min(L[-WEEKLY_TRAIL_WEEKS:])
                rows.append((day, buy, close[k], next_sar(high[k], low[k])[0], prev_low, day))
            else:
                rows.append((day, buy, *done))

        # 주 마감: PSAR 상태 갱신
        wh, wl, wc = high[-1], low[-1], close[-1]
        if i == 0:
            P.append(np.nan)
        elif i == 1:
            bull = wc >= C[0]
            P.append(L[0] if bull else H[0])
            ep = wh if bull else wl
        else:
            sar, flipped = next_sar(wh, wl)
            if flipped:
                bull = not bull
                ep, af = (wh if bull else wl), af0
            elif (bull and wh > ep) or (not bull and wl < ep):
                ep, af = (wh if bull else wl), min(af + step, af_max)
            done = (wc, sar, min(L[-WEEKLY_TRAIL_WEEKS:]), g.index[-1])
            P.append(sar)
        H.append(wh)
        L.append(wl)
        C.append(wc)
    return pd.DataFrame(rows, columns=["date", "buy", "w_close", "w_psar", "w_prev_low", "week_date"]).set_index("date")


def fake_rally_score(daily: pd.DataFrame) -> pd.DataFrame:
    """날짜별 4개 점검 결과 (그날까지의 데이터만 사용)"""
    c, v = daily["Close"], daily["Volume"]
    ma100 = c.rolling(100).mean()
    low5, high5 = daily["Low"].rolling(5).min(), daily["High"].rolling(5).max()
    return pd.DataFrame({
        "거래량증가": v.rolling(5).mean() >= v.rolling(20).mean().shift(5) * 1.2,
        "장기추세": (c > ma100) & (ma100 > ma100.shift(20)),
        "고점마감": (c - low5) >= (high5 - low5) * 0.6,
        "과열아님": c <= c.rolling(20).mean() * 1.15,
    })


def check_elliott_123_breakout(daily: pd.DataFrame) -> tuple[bool, str]:
    """
    엘리엇 파동 1차 상승(1파) -> 피보나치 눌림(2파) -> 1차 저항선 돌파(3파 초입) 판정
    """
    if daily is None or len(daily) < 70:
        return False, ""

    df = daily.tail(70).copy()
    close = float(df["Close"].iloc[-1])
    prev_close = float(df["Close"].iloc[-2])

    # 최근 5~55일 구간에서 1파 고점(R1) 탐색 (당일 및 직전 4일은 돌파/접근 구간으로 제외)
    lookback = df.iloc[-55:-5]
    if len(lookback) < 30:
        return False, ""

    r1_idx = lookback["High"].idxmax()
    r1_price = float(lookback.loc[r1_idx, "High"])
    r1_pos = df.index.get_loc(r1_idx)

    # 1파 고점 이전 구간에서 1파 저점(L1) 탐색
    before_r1 = df.iloc[:r1_pos]
    if len(before_r1) < 5:
        return False, ""
    l1_price = float(before_r1["Low"].min())
    if l1_price <= 0:
        return False, ""
    wave1_gain = (r1_price / l1_price) - 1.0

    # 1) 1파 상승폭 검증: +15% ~ +60% (과열 테마 제외)
    if not (ELLIOTT_W1_MIN_GAIN <= wave1_gain <= ELLIOTT_W1_MAX_GAIN):
        return False, ""

    # 2) 2파 눌림목 검증: R1 이후 저점이 1파 상승폭의 30% ~ 65% 되돌림 구간 안에 있어야 함
    wave2_slice = df.iloc[r1_pos + 1 : -1]
    if len(wave2_slice) < 5:
        return False, ""
    l2_price = float(wave2_slice["Low"].min())
    retrace_ratio = (r1_price - l2_price) / (r1_price - l1_price)

    if not (ELLIOTT_W2_MIN_RETRACE <= retrace_ratio <= ELLIOTT_W2_MAX_RETRACE):
        return False, ""
    if l2_price <= l1_price:  # 1파 저점 이탈 시 파동 무효
        return False, ""

    # 3) 3파 초입 돌파 검증: 어제는 R1 아래(또는 근접), 오늘은 R1 돌파하되 +5% 이내(추격매수 방지)
    broke_r1 = (prev_close <= r1_price * 1.01) and (close > r1_price)
    not_chasing = close <= r1_price * (1.0 + ELLIOTT_MAX_BREAKOUT_PCT)
    if broke_r1 and not_chasing:
        reason = (
            f"엘리엇 1-2-3파 돌파 | 1파({wave1_gain*100:.1f}%) → "
            f"2파 눌림({retrace_ratio*100:.1f}%) → 1차 저항선({r1_price:,.0f}) 돌파"
        )
        return True, reason

    return False, ""


def check_box_breakout_hold(daily: pd.DataFrame) -> tuple[bool, str]:
    """
    단기 박스권 돌파 후 익일 안착 (일봉 기준)
    - 0봉전(today): iloc[-1], 1봉전(yest): iloc[-2], 2봉전(prev2): iloc[-3]
    - 박스권 구간(2봉전 ~ 41봉전, 총 40봉): iloc[-(BOX_LOOKBACK_BARS + 2):-2]
    반환: (조건 통과 여부 Boolean, 포착 사유 요약 문자열)
    """
    required_cols = ["Open", "High", "Low", "Close", "Volume"]
    if daily is None or daily.empty or not all(col in daily.columns for col in required_cols):
        return False, ""

    df = daily[required_cols].apply(pd.to_numeric, errors="coerce").dropna().sort_index()
    if len(df) < BOX_LOOKBACK_BARS + 5:
        return False, ""

    today = df.iloc[-1]       # 0봉전 (오늘)
    yest = df.iloc[-2]        # 1봉전 (어제)
    prev2 = df.iloc[-3]       # 2봉전 (그제)
    box_df = df.iloc[-(BOX_LOOKBACK_BARS + 2):-2]  # 2봉전 ~ 41봉전 (총 40봉)

    # 예외 처리: 최근 3봉 가격·거래량 또는 박스권 가격에 0 이하 값이 있는 경우 제외
    recent_bars = df.iloc[-3:]
    if (recent_bars[required_cols] <= 0).any().any():
        return False, ""
    if (box_df[["Open", "High", "Low", "Close"]] <= 0).any().any():
        return False, ""

    # [조건 1] 박스권 형성 (변동폭 45% 이내)
    box_high = float(box_df["High"].max())
    box_low = float(box_df["Low"].min())
    if not np.isfinite(box_high) or not np.isfinite(box_low) or box_high <= 0 or box_low <= 0:
        return False, ""

    box_range = (box_high - box_low) / box_high
    if box_range > BOX_MAX_RANGE_RATIO:
        return False, ""

    # [조건 2] 어제(1봉전) 돌파: 양봉 + 박스 상단 돌파 + 2봉전 대비 거래량 2배 이상
    yest_open = float(yest["Open"])
    yest_close = float(yest["Close"])
    yest_vol = float(yest["Volume"])
    prev2_vol = float(prev2["Volume"])

    if not (yest_close > yest_open):
        return False, ""
    if not (yest_close > box_high):
        return False, ""
    if prev2_vol <= 0:
        return False, ""

    vol_ratio = yest_vol / prev2_vol
    if vol_ratio < BOX_VOL_SURGE_RATIO:
        return False, ""

    # [조건 3] 오늘(0봉전) 안착 및 장중 지지 (두 조건 모두 충족)
    today_close = float(today["Close"])
    today_low = float(today["Low"])
    hold_floor = yest_close * BOX_HOLD_TOLERANCE

    cond_close_hold = today_close >= hold_floor
    cond_low_support = (today_low > yest_open) or (today_low >= hold_floor)
    if not (cond_close_hold and cond_low_support):
        return False, ""

    box_range_pct = box_range * 100.0
    today_chg_pct = (today_close / yest_close - 1.0) * 100.0
    low_support_pct = (today_low / yest_close - 1.0) * 100.0

    reason = (
        f"단기 박스권 돌파 후 익일 안착 | "
        f"박스권 {BOX_LOOKBACK_BARS}봉(변동폭 {box_range_pct:.1f}%) | "
        f"어제 거래량 {vol_ratio:.2f}배 | "
        f"오늘 종가 {today_chg_pct:+.2f}% | "
        f"오늘 저가 지지 {low_support_pct:+.2f}%"
    )
    return True, reason


def evaluate_etf_rotation_2track(daily: pd.DataFrame) -> tuple[bool, str, dict]:
    """etf_universe.csv 개별 종목 투트랙(트랙A 저점매집 / 트랙B 강세초입) 1차 판정"""
    required_cols = ["Open", "High", "Low", "Close", "Volume"]
    if daily is None or daily.empty or not all(col in daily.columns for col in required_cols):
        return False, "", {}
    df = daily[required_cols].apply(pd.to_numeric, errors="coerce").dropna().sort_index()
    if len(df) < 130 or (df.tail(5)[["Open", "High", "Low", "Close"]] <= 0).any().any():
        return False, "", {}

    close = float(df["Close"].iloc[-1])
    ma20 = float(df["Close"].rolling(20).mean().iloc[-1])
    ma120 = float(df["Close"].rolling(120).mean().iloc[-1])
    high_252 = float(df["High"].tail(252).max())
    if ma20 <= 0 or ma120 <= 0 or close <= 0 or high_252 <= 0:
        return False, "", {}

    drawdown_252 = (close / high_252) - 1.0
    high_ratio_252 = close / high_252
    disp_20 = (close / ma20) - 1.0
    disp_120 = (close / ma120) - 1.0
    ret_60 = float(df["Close"].pct_change(ROT_RS_SHORT_BARS).iloc[-1])
    ret_120 = float(df["Close"].pct_change(ROT_RS_LONG_BARS).iloc[-1])

    tv = df["Close"] * df["Volume"]
    tv_prev20 = float(tv.iloc[-25:-5].mean())
    tv_ratio = float(tv.tail(5).mean()) / tv_prev20 if tv_prev20 > 0 else 0.0

    w_df = resample_bars(df, "W-FRI", {
        "Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"
    })
    w_ma20_ser = w_df["Close"].rolling(20).mean()
    w_ma20 = float(w_ma20_ser.iloc[-1]) if len(w_ma20_ser) else np.nan
    w_rsi = float(calculate_rsi(w_df["Close"], 14).iloc[-1]) if len(w_df) >= 16 else np.nan

    w_buy = bool(weekly_psar_state(df).iloc[-1]["buy"])
    w_recover_ma20 = bool(
        len(w_ma20_ser) >= 21 and pd.notna(w_ma20_ser.iloc[-2])
        and w_df["Close"].iloc[-2] <= w_ma20_ser.iloc[-2]
        and w_df["Close"].iloc[-1] > w_ma20
    )

    in_box_breakout = False
    box_df = df.iloc[-(ROT_BOX_LOOKBACK_DAYS + 5):-5]
    box_high, box_low = float(box_df["High"].max()), float(box_df["Low"].min())
    if box_high > 0 and box_low > 0:
        in_box_breakout = bool(
            ((box_high - box_low) / box_high) <= ROT_BOX_MAX_RANGE
            and box_high < close <= box_high * (1.0 + ROT_MAX_BREAKOUT_PCT)
        )

    cond_base = bool(in_box_breakout or (ROT_HIGH_252_MIN_RATIO <= high_ratio_252 <= ROT_HIGH_252_MAX_RATIO))
    cond_vol_b = bool(tv_ratio >= ROT_VOL_SURGE_RATIO)
    cond_trend_b = bool(close > ma20 and close > ma120 and (pd.isna(w_ma20) or close > w_ma20))
    not_overheated = bool(
        disp_20 <= ROT_MAX_DISPARITY_20
        and disp_120 <= ROT_MAX_DISPARITY_120
        and (pd.isna(w_rsi) or w_rsi < ROT_MAX_WEEKLY_RSI)
    )
    # 최소 거래대금 (ETF 일간 12.5억) 미달 종목은 매수 제외
    liquid = bool(tv.tail(5).mean() >= BASE_MIN_VAL_ETF * 0.25)
    track_a_ok = bool(liquid and drawdown_252 <= ROT_TRACK_A_DRAWDOWN and (w_buy or w_recover_ma20)
                      and tv_ratio >= ROT_TRACK_A_VOL_MULT)
    track_b_pre = bool(liquid and not_overheated and cond_trend_b)

    meta = {
        "track_a_ok": track_a_ok, "track_b_pre": track_b_pre,
        "cond_base": cond_base, "cond_vol_b": cond_vol_b,
        "drawdown_252": round(drawdown_252 * 100.0, 1),
        "disp_20": round(disp_20 * 100.0, 1), "disp_120": round(disp_120 * 100.0, 1),
        "tv_ratio": round(tv_ratio, 2),
        "w_rsi": round(w_rsi, 1) if pd.notna(w_rsi) else np.nan,
        "ret_60": ret_60, "ret_120": ret_120, "score": 0,
    }
    reason = (
        f"[트랙A-저점매집] 252일 고가대비 {drawdown_252*100:.1f}% | "
        f"주봉 {'PSAR전환' if w_buy else '20주선회복'} | 거래대금 {tv_ratio:.2f}배"
        if track_a_ok else ""
    )
    return bool(track_a_ok or track_b_pre), reason, meta


def apply_weekly_psar(res: dict, daily: pd.DataFrame, market: str, cfg: dict) -> None:
    """검색 결과의 매수·매도 판정을 주봉 PSAR 기준으로 교체 (거래량·RSI·캔들 조건 없음)"""
    last = weekly_psar_state(daily).iloc[-1]
    base = (BASE_MIN_VAL_US if market.startswith("US") else
            {"ETF": BASE_MIN_VAL_ETF, "CRYPTO": BASE_MIN_VAL_CRYPTO}.get(market, BASE_MIN_VAL_STOCK))
    value = (daily["Close"] * daily["Volume"]).tail(5).mean()
    checks = fake_rally_score(daily).iloc[-1]
    res["score"] = int(checks.sum())
    res["is_buy"] = bool(last["buy"] and value >= base * cfg["val_scale"] and res["score"] >= FAKE_FILTER_MIN)
    res["buy_reason"] = (f"주봉 PSAR 상향 전환 (AF {WEEKLY_PSAR_AF[1]}/{WEEKLY_PSAR_AF[2]}) "
                         f"| 가짜상승 점검 {res['score']}/4: {', '.join(checks[checks].index) or '없음'}")
    e_ok, e_reason = check_elliott_123_breakout(daily)
    res["elliott_ok"] = e_ok
    res["elliott_reason"] = e_reason
    if e_ok:
        res["buy_reason"] = f"{res['buy_reason']} | {e_reason}"
    if pd.notna(last["week_date"]):
        res["sell_close"] = float(last["w_close"])
        res["sell_psar"] = float(last["w_psar"])
        res["sell_prev_low"] = float(last["w_prev_low"])
        res["week_date"] = last["week_date"].strftime("%Y-%m-%d")


def evaluate_composite_screener(daily_df: pd.DataFrame, market: str, cfg: dict) -> dict | None:
    """선택된 주기(cfg)의 복합 검색식 조건(PSAR+이평선+신고가+수급+RSI) 실시간 판정"""
    if daily_df is None or daily_df.empty:
        return None

    rule = cfg["resample_rule"]
    if rule:
        df = resample_bars(daily_df, rule, {
            "Open": "first",
            "High": "max",
            "Low": "min",
            "Close": "last",
            "Volume": "sum",
        })
    else:
        df = daily_df[["Open", "High", "Low", "Close", "Volume"]].dropna().copy()

    min_required = max(30, cfg["stock_ma_bars"] + 5, cfg["vol_avg_bars"] + 5)
    if len(df) < min_required:
        return None

    af_start, af_step, af_max = cfg["psar_af"]
    df["PSAR"] = calculate_psar(df, af_start, af_step, af_max)
    psar_cross_up = (df["Close"].shift(1) <= df["PSAR"].shift(1)) & (df["Close"] > df["PSAR"])
    psar_cross_down = (df["Close"].shift(1) >= df["PSAR"].shift(1)) & (df["Close"] < df["PSAR"])

    df["MA_TREND"] = df["Close"].rolling(window=cfg["stock_ma_bars"]).mean()
    cond_ma = (df["Close"] > df["MA_TREND"]) & (df["MA_TREND"] > df["MA_TREND"].shift(1))

    min_p = max(10, cfg["high_lookback_bars"] // 2)
    df["High_Lookback"] = df["High"].rolling(window=cfg["high_lookback_bars"], min_periods=min_p).max()
    cond_high = df["Close"] >= (df["High_Lookback"] * cfg["high_min_ratio"])

    df["Trading_Val"] = df["Close"] * df["Volume"]
    df["Avg_Vol"] = df["Volume"].rolling(window=cfg["vol_avg_bars"]).mean().shift(1)
    candle_range = (df["High"] - df["Low"]).replace(0, np.nan)
    df["Candle_Strength"] = ((df["Close"] - df["Low"]) / candle_range).fillna(0.5)

    if market == "ETF":
        min_val_req = BASE_MIN_VAL_ETF * cfg["val_scale"]
    elif market.startswith("US"):
        min_val_req = BASE_MIN_VAL_US * cfg["val_scale"]
    elif market == "CRYPTO":
        min_val_req = BASE_MIN_VAL_CRYPTO * cfg["val_scale"]
    else:
        min_val_req = BASE_MIN_VAL_STOCK * cfg["val_scale"]

    cond_supply = (
        (df["Trading_Val"] >= min_val_req)
        & (df["Volume"] >= df["Avg_Vol"] * cfg["vol_surge_ratio"])
        & (df["Close"] > df["Open"])
        & (df["Candle_Strength"] >= cfg["min_candle_strength"])
    )

    df["RSI_14"] = calculate_rsi(df["Close"], cfg["rsi_period"])
    cond_rsi = (df["RSI_14"] >= cfg["rsi_min"]) & (df["RSI_14"] <= cfg["rsi_max"])

    df["Mom"] = df["Close"].pct_change(cfg["mom_bars"])
    df["Prev_Low"] = df["Low"].rolling(window=cfg["trailing_low_bars"]).min().shift(1)

    df["Buy_Signal"] = (
        psar_cross_up
        & cond_ma
        & cond_high
        & cond_supply
        & cond_rsi
        & df["Mom"].notna()
    )
    df["Sell_Signal"] = psar_cross_down

    row = df.iloc[-1]
    close_px = float(row["Close"])
    high_px = float(row["High"])
    low_px = float(row["Low"])
    psar_px = float(row["PSAR"])
    ma_px = float(row["MA_TREND"])
    high_lb_px = float(row["High_Lookback"])
    t_val_eok = float(row["Trading_Val"]) / 1e8
    vol_mult = float(row["Volume"] / row["Avg_Vol"]) if pd.notna(row["Avg_Vol"]) and row["Avg_Vol"] > 0 else 0.0
    c_str = float(row["Candle_Strength"])
    rsi_val = float(row["RSI_14"]) if pd.notna(row["RSI_14"]) else np.nan
    mom_pct = float(row["Mom"]) * 100.0 if pd.notna(row["Mom"]) else 0.0
    pct_high = (close_px / high_lb_px * 100.0) if high_lb_px > 0 else 0.0
    prev_low = float(row["Prev_Low"]) if pd.notna(row["Prev_Low"]) else np.nan

    is_buy = bool(row["Buy_Signal"])
    box_ok, box_reason = False, ""
    rot_ok, rot_reason, rot_meta = False, "", {}
    if cfg.get("box_breakout_only"):
        box_ok, box_reason = check_box_breakout_hold(daily_df)
        is_buy = box_ok
    elif cfg.get("etf_rotation_only"):
        rot_ok, rot_reason, rot_meta = evaluate_etf_rotation_2track(daily_df)
        is_buy = rot_ok

    # 주도주 조건 (상대강도 순위는 전체 스캔 후 판정)
    ret_leader = np.nan
    if USE_STOCK_LEADER_FILTER and cfg.get("leader_filter") and market in ("KOSPI", "KOSDAQ"):
        ma_long = df["Close"].rolling(LEADER_MA_BARS).mean().iloc[-1]
        high_long = df["High"].rolling(LEADER_HIGH_BARS, min_periods=120).max().iloc[-1]
        ret_leader = df["Close"].pct_change(LEADER_RS_BARS).iloc[-1]
        is_buy = bool(is_buy and close_px > ma_long and close_px >= high_long * LEADER_HIGH_RATIO)
    is_psar_sell = bool(row["Sell_Signal"])

    rec_entry_price = close_px * (1.0 + SLIPPAGE_RATE)
    limit_rec_price = close_px * (1.0 + LIMIT_ORDER_BUFFER_PCT)
    max_limit_price = close_px * (1.0 + MAX_CHASE_GAP_PCT)
    stop_loss_price = rec_entry_price * (1.0 + cfg["hard_stop_pct"])

    bar_u = cfg["bar_unit"]
    val_label = "주간 거래대금" if cfg["resample_rule"] == "W-FRI" else f"{bar_u}간 거래대금"

    buy_reason = ""
    if cfg.get("box_breakout_only"):
        if is_buy:
            buy_reason = box_reason
    elif cfg.get("etf_rotation_only"):
        buy_reason = rot_reason
    elif is_buy:
        buy_reason = (
            f"Wilder PSAR({format_price(psar_px, market)}) 상향 돌파 + "
            f"{cfg['stock_ma_bars']}{bar_u}선({format_price(ma_px, market)}) 우상향 | "
            f"{cfg['high_lookback_bars']}{bar_u} 고가 대비 {pct_high:.1f}% | "
            f"거래량 {vol_mult:.2f}배({val_label} {f'${t_val_eok * 100:,.0f}M' if market.startswith('US') else f'{t_val_eok:,.1f}억'}) | "
            f"양봉강도 {c_str:.2f} | RSI(14) {rsi_val:.1f}"
        )

    last_day = daily_df.dropna(subset=["Close"])

    return {
        "day_date": last_day.index[-1].strftime("%Y-%m-%d"),
        "day_high": float(last_day["High"].iloc[-1]),
        "day_low": float(last_day["Low"].iloc[-1]),
        "as_of_date": df.index[-1].strftime("%Y-%m-%d"),
        "close": close_px,
        "high": high_px,
        "low": low_px,
        "psar": psar_px,
        "ma_trend": ma_px,
        "prev_low": prev_low,
        "rsi14": rsi_val,
        "trading_val_eok": round(t_val_eok, 1),
        "vol_mult": round(vol_mult, 2),
        "pct_high": round(pct_high, 1),
        "mom_pct": round(mom_pct, 2),
        "is_buy": is_buy,
        "box_ok": box_ok,
        "box_reason": box_reason,
        "rot_ok": rot_ok,
        "rot_reason": rot_reason,
        "rot_meta": rot_meta,
        "rot_score": int(rot_meta.get("score", 0)),
        "rot_ret60": float(rot_meta.get("ret_60", np.nan)),
        "rot_ret120": float(rot_meta.get("ret_120", np.nan)),
        "rot_rs120_pct": np.nan,
        "elliott_ok": check_elliott_123_breakout(daily_df)[0],
        "elliott_reason": check_elliott_123_breakout(daily_df)[1],
        "ret_leader": float(ret_leader),
        "is_psar_sell": is_psar_sell,
        "buy_reason": buy_reason,
        "rec_entry_price": rec_entry_price,
        "limit_rec_price": limit_rec_price,
        "max_limit_price": max_limit_price,
        "stop_loss_price": stop_loss_price,
    }


def _worker_scan_ticker(task: tuple):
    code, name, market, account, fetch_start, end_date, cfg = task[:7]
    marcap = task[7] if len(task) > 7 else 0.0
    confirmed_close = task[8] if len(task) > 8 else False
    for attempt in range(2):
        try:
            if market == "CRYPTO":
                daily = fetch_upbit_daily(code, fetch_start, end_date)
            else:
                daily = fdr.DataReader(code, fetch_start, end_date)

            if daily is None or len(daily) < 35:
                if attempt == 0:
                    time.sleep(0.15)
                    continue
                return None

            bars = completed_bars(daily, market, get_kst_now()) if (bt_active(cfg) or confirmed_close) else daily
            res = evaluate_composite_screener(bars, market, cfg)
            if res is None:
                return None

            if bt_active(cfg):
                live = daily.dropna(subset=["Close"]).iloc[-1]
                res.update(live_date=live.name.strftime("%Y-%m-%d"), live_low=float(live["Low"]),
                           live_close=float(live["Close"]), bars=bars[["High", "Low", "Close"]].tail(260))
                res["limit_rec_price"] = res["max_limit_price"] = res["close"] * (1 + MAX_CHASE_GAP_PCT)
                res["watch_ok"] = is_watch_ok(bars, market, cfg)
                if WEEKLY_PSAR_MODE:
                    apply_weekly_psar(res, bars, market, cfg)
                    if cfg.get("box_breakout_only"):
                        res["is_buy"] = bool(res.get("box_ok", False))
                        res["buy_reason"] = res.get("box_reason", "")
                        res["score"] = 0
                    elif cfg.get("etf_rotation_only"):
                        res["is_buy"] = bool(res.get("rot_ok", False))
                        res["buy_reason"] = res.get("rot_reason", "")
                        res["score"] = int(res.get("rot_score", 0))
                now = get_kst_now()
                win_cycle = "ETF_ROTATION_2TRACK" if cfg.get("etf_rotation_only") else DEFAULT_CYCLE_MODE
                if (market != "CRYPTO" and is_buy_confirm_window(now, market, win_cycle)
                        and res["live_date"] == now.strftime("%Y-%m-%d")):
                    pre = evaluate_composite_screener(daily, market, cfg)
                    if pre is not None:
                        pre.update(watch_ok=is_watch_ok(daily, market, cfg))
                        pre.update(code=code, name=name, market=market, account=account, preview=True,
                                   limit_rec_price=pre["close"] * (1 + MAX_CHASE_GAP_PCT),
                                   max_limit_price=pre["close"] * (1 + MAX_CHASE_GAP_PCT))
                        if WEEKLY_PSAR_MODE:
                            apply_weekly_psar(pre, daily, market, cfg)
                            if cfg.get("box_breakout_only"):
                                pre["is_buy"] = bool(pre.get("box_ok", False))
                                pre["buy_reason"] = pre.get("box_reason", "")
                                pre["score"] = 0
                            elif cfg.get("etf_rotation_only"):
                                pre["is_buy"] = bool(pre.get("rot_ok", False))
                                pre["buy_reason"] = pre.get("rot_reason", "")
                                pre["score"] = int(pre.get("rot_score", 0))
                        res["preview"] = pre

            res["code"] = code
            res["name"] = name
            res["market"] = market
            res["account"] = account
            res["marcap"] = marcap
            return res
        except Exception:
            if attempt == 0:
                time.sleep(0.2)
    return None


# ==============================================================================
# 7. 영구 저장소 (로컬 JSON + 선택적 GitHub Gist 클라우드 자동 동기화)
# ==============================================================================
def get_gist_credentials() -> tuple[str, str]:
    """Streamlit Cloud 재부팅 시에도 잔고·최고가를 보존하기 위한 GitHub Gist 설정 조회"""
    token = st.session_state.get("ui_gist_token", "").strip()
    gist_id = st.session_state.get("ui_gist_id", "").strip()
    if not token:
        token = os.getenv("GITHUB_GIST_TOKEN", "").strip()
    if not gist_id:
        gist_id = os.getenv("GITHUB_GIST_ID", "").strip()
    try:
        if not token and "GITHUB_GIST_TOKEN" in st.secrets:
            token = str(st.secrets["GITHUB_GIST_TOKEN"]).strip()
        if not gist_id and "GITHUB_GIST_ID" in st.secrets:
            gist_id = str(st.secrets["GITHUB_GIST_ID"]).strip()
    except Exception:
        pass
    if not token:
        token = DEFAULT_GITHUB_GIST_TOKEN
    if not gist_id:
        gist_id = DEFAULT_GITHUB_GIST_ID
    return token, gist_id


def _read_from_gist(filename: str):
    token, gist_id = get_gist_credentials()
    if not token or not gist_id:
        return None
    try:
        url = f"https://api.github.com/gists/{gist_id}"
        resp = requests.get(
            url,
            headers={"Authorization": f"token {token}", "Accept": "application/vnd.github.v3+json"},
            timeout=6,
        )
        if resp.status_code == 200:
            files = resp.json().get("files", {})
            if filename in files and files[filename].get("content"):
                return json.loads(files[filename]["content"])
    except Exception:
        pass
    return None


def _write_to_gist(filename: str, data) -> bool:
    token, gist_id = get_gist_credentials()
    if not token or not gist_id:
        return False
    try:
        url = f"https://api.github.com/gists/{gist_id}"
        payload = {"files": {filename: {"content": json.dumps(data, ensure_ascii=False, indent=2)}}}
        resp = requests.patch(
            url,
            headers={"Authorization": f"token {token}", "Accept": "application/vnd.github.v3+json"},
            json=payload,
            timeout=6,
        )
        return resp.status_code == 200
    except Exception:
        return False


def load_json_file(path: str, default_val):
    # 1. 로컬 파일 우선 확인
    if os.path.exists(path):
        try:
            with open(path, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            pass

    # 2. 서버 재시작 등으로 로컬 파일이 없으면 GitHub Gist 클라우드 백업에서 자동 복원
    gist_data = _read_from_gist(os.path.basename(path))
    if gist_data is not None:
        try:
            with open(path, "w", encoding="utf-8") as f:
                json.dump(gist_data, f, ensure_ascii=False, indent=2)
        except Exception:
            pass
        return gist_data

    return default_val


def save_json_file(path: str, data):
    try:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
    except Exception:
        pass
    # GitHub Gist가 설정되어 있으면 클라우드에도 동시 저장
    _write_to_gist(os.path.basename(path), data)


def get_telegram_credentials() -> tuple[str, str]:
    """세션 입력값 -> 환경변수 -> st.secrets -> 내장 기본값 순으로 텔레그램 인증 조회"""
    token = st.session_state.get("ui_tg_token", "").strip()
    chat_id = st.session_state.get("ui_tg_chat_id", "").strip()

    if not token:
        token = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
    if not chat_id:
        chat_id = os.getenv("TELEGRAM_CHAT_ID", "").strip()

    try:
        if not token and "TELEGRAM_BOT_TOKEN" in st.secrets:
            token = str(st.secrets["TELEGRAM_BOT_TOKEN"]).strip()
        if not chat_id and "TELEGRAM_CHAT_ID" in st.secrets:
            chat_id = str(st.secrets["TELEGRAM_CHAT_ID"]).strip()
    except Exception:
        pass

    if not token:
        token = DEFAULT_TELEGRAM_BOT_TOKEN
    if not chat_id:
        chat_id = DEFAULT_TELEGRAM_CHAT_ID
    return token, chat_id


def get_telegram_report_chat_id() -> str:
    """DART 5단계 리포트 전용 Chat ID 조회 (미설정 시 기존 매수/매도 방으로 대체)"""
    cid = st.session_state.get("ui_tg_report_chat_id", "").strip()
    if not cid:
        cid = os.getenv("TELEGRAM_REPORT_CHAT_ID", "").strip()
    try:
        if not cid and "TELEGRAM_REPORT_CHAT_ID" in st.secrets:
            cid = str(st.secrets["TELEGRAM_REPORT_CHAT_ID"]).strip()
    except Exception:
        pass
    if not cid:
        cid = DEFAULT_TELEGRAM_REPORT_CHAT_ID.strip()
    return cid or get_telegram_credentials()[1]


@st.cache_data(ttl=21600, show_spinner=False)
def fetch_stock_analysis_summary(code: str, market: str, marcap_won: float = 0.0) -> dict:
    """텔레그램 복사·분석용 최근 연매출, 영업이익, 시가총액 고속 조회 (네이버 모바일 API)"""
    out = {"revenue": "정보없음", "op_profit": "정보없음", "marcap": "정보없음"}
    if market in ("ETF", "CRYPTO") or market.startswith("US"):
        return {"revenue": "해당없음", "op_profit": "해당없음", "marcap": "해당없음"}

    # 시가총액 포맷팅 (스캔 시 받아온 Marcap 우선 사용)
    if marcap_won and np.isfinite(marcap_won) and marcap_won > 0:
        out["marcap"] = f"{marcap_won / 1e8:,.0f}억"

    headers = {"User-Agent": "Mozilla/5.0"}
    # 1) 시가총액 미전달 시 basic API에서 보완
    if out["marcap"] == "정보없음":
        try:
            r_basic = requests.get(
                f"https://m.stock.naver.com/api/stock/{code}/basic",
                headers=headers,
                timeout=4,
            )
            if r_basic.status_code == 200:
                mv = r_basic.json().get("marketValue", "")
                if mv:
                    out["marcap"] = f"{mv}억" if not str(mv).endswith("억") else str(mv)
        except Exception:
            pass

    # 2) 최근 연간 매출액 / 영업이익 조회 (finance/annual)
    try:
        r_fin = requests.get(
            f"https://m.stock.naver.com/api/stock/{code}/finance/annual",
            headers=headers,
            timeout=4,
        )
        if r_fin.status_code == 200:
            fi = r_fin.json().get("financeInfo", {})
            rows = fi.get("rowList", [])
            tr_cols = [c["key"] for c in fi.get("trTitleList", []) if c.get("isConsensus") != "Y"]
            if rows and tr_cols:
                latest_key = tr_cols[-1]
                for row in rows:
                    title = str(row.get("title", "")).strip()
                    val = row.get("columns", {}).get(latest_key, {}).get("value", "")
                    if val and val != "-":
                        if "매출액" in title and out["revenue"] == "정보없음":
                            out["revenue"] = f"{val}억"
                        elif "영업이익" in title and "률" not in title and out["op_profit"] == "정보없음":
                            out["op_profit"] = f"{val}억"
    except Exception:
        pass

    return out


def format_analysis_footer(r: dict) -> str:
    """제미나이 노트북 복사·분석용 1줄 요약 텍스트 생성"""
    market = r.get("market", "KOSPI")
    code = r.get("code", "")
    name = r.get("name", "")
    marcap = float(r.get("marcap", 0.0) or 0.0)
    reason = str(r.get("buy_reason", "")).strip() or "PSAR 조건 포착"

    # 포착 사유가 너무 길면 핵심만 한 줄로 축약
    if len(reason) > 48:
        reason = reason.split("|")[0].strip()

    fin = fetch_stock_analysis_summary(code, market, marcap)
    return (
        f"[종목명: {name}] / [포착 사유: {reason}] / "
        f"[최근 연매출: {fin['revenue']}] / [최근 영업이익: {fin['op_profit']}] / "
        f"[시가총액: {fin['marcap']}]"
    )


def fetch_latest_news_titles(code: str, market: str, max_items: int = 5) -> list[str]:
    """네이버 금융에서 종목의 최근 뉴스 제목 고속 수집"""
    if market in ("ETF", "CRYPTO") or market.startswith("US"):
        return []
    titles = []
    try:
        url = f"https://m.stock.naver.com/api/news/stock/{code}?pageSize={max_items}&page=1"
        r = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=4)
        if r.status_code == 200:
            for item in r.json():
                for art in item.get("items", []):
                    t = art.get("title", "").replace("&quot;", '"').replace("&amp;", "&").strip()
                    if t:
                        titles.append(t)
                    if len(titles) >= max_items:
                        return titles
    except Exception:
        pass
    return titles


def analyze_with_gemini_fast_filter(r: dict) -> tuple[str, bool]:
    """
    Gemini API로 알림봇 포착 종목 고속 필터링 카드 생성
    반환: (ai_card_text, is_pass)
    """
    if not ENABLE_GEMINI_FAST_FILTER:
        return "", False

    api_key = get_gemini_api_key()
    if not api_key:
        return "", False

    name = r.get("name", "")
    code = r.get("code", "")
    market = r.get("market", "KOSPI")
    marcap = float(r.get("marcap", 0.0) or 0.0)
    reason = str(r.get("buy_reason", "")).strip()

    fin = fetch_stock_analysis_summary(code, market, marcap)
    news_list = fetch_latest_news_titles(code, market, max_items=5)
    news_text = "\n".join(f"- {t}" for t in news_list) if news_list else "최근 뉴스 없음"

    prompt = f"""
당신은 헤지펀드 트레이딩 데스크의 '고속 이벤트 필터 애널리스트'입니다.
아래 알림봇 포착 종목 데이터를 보고 **텔레그램에서 5초 만에 읽을 수 있는 짧은 의사결정 카드**를 작성하세요.

[종목 데이터]
- 종목명: {name} ({code} / {market})
- 포착 사유: {reason}
- 최근 연매출: {fin['revenue']} / 최근 영업이익: {fin['op_profit']} / 시가총액: {fin['marcap']}
- 최근 뉴스 제목:
{news_text}

[작성 규칙]
1. 인사말 없이 아래 양식만 깔끔하게 출력하세요.
2. 확실하지 않은 정보는 절대 지어내지 말고 "추가 확인 필요"로 적으세요.
3. 적자 지속·테마성 급등·오버행 우려가 크면 과감히 [패스]로 판정하세요.

[출력 양식]
🤖 AI 1차 판정: [추적 매수 / 눌림목 대기 / 관망 / 패스] (이유 1줄)
• 체력 진단: 매출·영업이익 대비 시가총액 적정성 1줄
• 재료/리스크: 뉴스 기반 호재 지속성 및 주의할 리스크 1줄
• 다음 액션: [노트북 심층 분석 GO / 보류 / 패스]
""".strip()

    url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent?key={api_key}"
    payload = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {"temperature": 0.2},
    }
    try:
        resp = requests.post(url, json=payload, timeout=(10, 30))
        if resp.status_code == 200:
            cands = resp.json().get("candidates", [])
            if cands:
                card_text = cands[0]["content"]["parts"][0]["text"].strip()
                is_pass = bool(re.search(r"AI\s*1차\s*판정\s*:\s*\[\s*패스\s*\]", card_text))
                return card_text, is_pass
    except Exception:
        pass
    return "", False


def get_opendart_api_key() -> str:
    """세션 입력값 -> 환경변수 -> st.secrets -> 기본값 순으로 OpenDART API Key 조회"""
    key = st.session_state.get("ui_opendart_api_key", "").strip()
    if not key:
        key = os.getenv("OPENDART_API_KEY", "").strip() or os.getenv("DART_API_KEY", "").strip()
    try:
        if not key and "OPENDART_API_KEY" in st.secrets:
            key = str(st.secrets["OPENDART_API_KEY"]).strip()
        if not key and "DART_API_KEY" in st.secrets:
            key = str(st.secrets["DART_API_KEY"]).strip()
    except Exception:
        pass
    if not key:
        key = DEFAULT_OPENDART_API_KEY.strip()
    return key


def get_dart_corp_code_map(api_key: str) -> dict:
    """종목코드(6자리) -> DART 고유번호(8자리) 매핑 딕셔너리 (일일 로컬 캐시)"""
    import zipfile
    import xml.etree.ElementTree as ET

    today_tag = get_kst_now().strftime("%Y-%m-%d")
    if os.path.exists(DART_CORP_CACHE_FILE):
        try:
            with open(DART_CORP_CACHE_FILE, "r", encoding="utf-8") as f:
                cached = json.load(f)
            if cached.get("date") == today_tag and cached.get("map"):
                return cached["map"]
        except Exception:
            pass

    mapping = {}
    try:
        url = f"https://opendart.fss.or.kr/api/corpCode.xml?crtfc_key={api_key}"
        resp = requests.get(url, timeout=25)
        if resp.status_code == 200 and resp.content[:2] == b"PK":
            with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
                xml_bytes = zf.read("CORPCODE.xml")
            root = ET.fromstring(xml_bytes)
            for item in root.findall("list"):
                sc = (item.findtext("stock_code") or "").strip()
                cc = (item.findtext("corp_code") or "").strip()
                if sc and cc:
                    mapping[sc] = cc
            if mapping:
                with open(DART_CORP_CACHE_FILE, "w", encoding="utf-8") as f:
                    json.dump({"date": today_tag, "map": mapping}, f, ensure_ascii=False)
    except Exception:
        pass
    return mapping


def fetch_dart_1y_deep_context(stock_code: str, api_key: str) -> dict:
    """
    OpenDART에서 최근 1년간 핵심 데이터 압축 추출:
    1) 최근 1년 정기보고서 목록 및 접수번호 (A: 사업·반기·분기)
    2) 최근 1년 주요사항보고서(오버행: CB/BW/EB/유상증자 등) 공시 목록 (B)
    3) 최근 사업연도 주요 재무제표 계정 (매출액, 영업이익, 당기순이익, 영업활동현금흐름, 부채총계, 자본총계, 유동부채 등)
    """
    ctx = {
        "regular_reports": [],
        "overhang_disclosures": [],
        "financial_summary": [],
        "corp_code": "",
    }
    corp_map = get_dart_corp_code_map(api_key)
    corp_code = corp_map.get(stock_code, "")
    if not corp_code:
        return ctx
    ctx["corp_code"] = corp_code

    end_dt = get_kst_now()
    bgn_dt = end_dt - timedelta(days=365)
    bgn_s = bgn_dt.strftime("%Y%m%d")
    end_s = end_dt.strftime("%Y%m%d")

    # 1) 최근 1년 정기보고서 (A)
    try:
        r_a = requests.get(
            "https://opendart.fss.or.kr/api/list.json",
            params={
                "crtfc_key": api_key,
                "corp_code": corp_code,
                "bgn_de": bgn_s,
                "end_de": end_s,
                "pblntf_ty": "A",
                "page_count": 10,
            },
            timeout=10,
        ).json()
        for row in r_a.get("list", [])[:6]:
            ctx["regular_reports"].append(
                f"{row.get('report_nm', '')} (접수일: {row.get('rcept_dt', '')}, rcpNo={row.get('rcept_no', '')})"
            )
    except Exception:
        pass

    # 2) 최근 1년 주요사항보고서 (B) - CB/BW/EB/유상증자/전환가액 조정 등 오버행 탐지
    try:
        r_b = requests.get(
            "https://opendart.fss.or.kr/api/list.json",
            params={
                "crtfc_key": api_key,
                "corp_code": corp_code,
                "bgn_de": bgn_s,
                "end_de": end_s,
                "pblntf_ty": "B",
                "page_count": 30,
            },
            timeout=10,
        ).json()
        keywords = ("전환사채", "신주인수권부사채", "교환사채", "유상증자", "무상증자", "주식매수선택권", "전환가액", "자기주식")
        for row in r_b.get("list", []):
            nm = str(row.get("report_nm", ""))
            if any(kw in nm for kw in keywords):
                ctx["overhang_disclosures"].append(f"{nm} (접수일: {row.get('rcept_dt', '')})")
    except Exception:
        pass

    # 3) 재무제표 단일회사 주요계정 (최근 확정 사업연도 -> 없으면 전년도 시도)
    target_years = [str(end_dt.year - 1), str(end_dt.year - 2)]
    key_accounts = (
        "매출액", "영업이익", "당기순이익", "영업활동현금흐름", "영업활동으로인한현금흐름",
        "자산총계", "부채총계", "자본총계", "유동부채", "단기차입금",
    )
    for bsns_year in target_years:
        try:
            r_fin = requests.get(
                "https://opendart.fss.or.kr/api/fnlttSinglAcnt.json",
                params={
                    "crtfc_key": api_key,
                    "corp_code": corp_code,
                    "bsns_year": bsns_year,
                    "reprt_code": "11011",  # 사업보고서
                },
                timeout=10,
            ).json()
            if r_fin.get("status") == "000" and r_fin.get("list"):
                seen = set()
                # 연결재무제표(CFS) 우선
                items = sorted(r_fin["list"], key=lambda x: 0 if x.get("fs_div") == "CFS" else 1)
                for row in items:
                    acct = str(row.get("account_nm", "")).strip()
                    if any(ka in acct for ka in key_accounts) and acct not in seen:
                        seen.add(acct)
                        th = row.get("thstrm_amount", "-")
                        fr = row.get("frmtrm_amount", "-")
                        ctx["financial_summary"].append(
                            f"[{bsns_year} 사업보고서/{row.get('fs_div', '')}] {acct}: 당기 {th}원 / 전기 {fr}원"
                        )
                if ctx["financial_summary"]:
                    break
        except Exception:
            continue

    return ctx


def analyze_with_gemini_5step_dart_report(r: dict) -> str:
    """
    [방법 B: 100% 완전 자동화]
    [추적 매수] 판정 종목에 대해 OpenDART 1년치 핵심 공시/재무를 수집하고
    Gemini API로 '전문가용 5단계 통합 리포트'를 생성해 반환
    """
    if not ENABLE_DART_5STEP_REPORT:
        return ""
    market = r.get("market", "KOSPI")
    if market in ("ETF", "CRYPTO") or market.startswith("US"):
        return ""

    gemini_key = get_gemini_api_key()
    dart_key = get_opendart_api_key()
    if not gemini_key or not dart_key:
        return ""

    code = r.get("code", "")
    name = r.get("name", "")
    marcap = float(r.get("marcap", 0.0) or 0.0)
    marcap_str = f"{marcap / 1e8:,.0f}억" if marcap > 0 else "정보없음"
    close_px = float(r.get("close", 0.0) or 0.0)
    stop_px = float(r.get("stop_loss_price", close_px * 0.92) or 0.0)
    limit_px = float(r.get("max_limit_price", close_px * 1.025) or 0.0)
    psar_px = float(r.get("psar", 0.0) or 0.0)
    ma_px = float(r.get("ma_trend", 0.0) or 0.0)
    vol_mult = r.get("vol_mult", "-")
    t_val_eok = r.get("trading_val_eok", "-")
    pct_high = r.get("pct_high", "-")
    mom_pct = r.get("mom_pct", "-")
    rsi14 = r.get("rsi14", "-")
    news_list = fetch_latest_news_titles(code, market, max_items=5)
    news_text = "\n".join(f"- {t}" for t in news_list) if news_list else "최근 뉴스 없음"

    dart_ctx = fetch_dart_1y_deep_context(code, dart_key)
    reg_txt = "\n".join(f"- {x}" for x in dart_ctx["regular_reports"]) or "최근 1년 정기보고서 조회 결과 없음"
    oh_txt = "\n".join(f"- {x}" for x in dart_ctx["overhang_disclosures"]) or "최근 1년 CB/BW/EB/유상증자 등 주요사항보고서 없음"
    fin_txt = "\n".join(f"- {x}" for x in dart_ctx["financial_summary"]) or "재무제표 주요계정 조회 결과 없음"

    prompt = f"""
# 역할
당신은 글로벌 매크로 및 이벤트 드리븐(Event-Driven) 전략을 구사하는 '헤지펀드 트레이딩 데스크 애널리스트'입니다.

# 분석 목적
알림봇에 포착된 [{name}({code})] 종목이 '일시적 잡음(Noise/테마)'인지, 아니면 '추세적 상승의 초입(Signal/실적·구조적 변화)'인지 1분 안에 판별하여 실행 가능한(Actionable) 인사이트를 도출합니다.

# 답변 원칙
1. 장황한 기업 소개는 생략하고, '지금 이 순간의 변화(Delta)'에만 집중하세요.
2. 모든 판단의 근거는 제공된 공시, 뉴스, 재무 및 가격 데이터 내 팩트와 수치로만 제시하고, 근거가 부족한 부분은 "추가 확인 필요"로 명시하세요.
3. 애매한 중립 의견 대신 [추적 매수 / 눌림목 대기 / 관망 / 패스] 중 하나로 명확한 결론을 내리세요.

[기본 및 수급·가격 지표]
- 종목명: {name} ({code} / {market}) / 시가총액: {marcap_str}
- 현재 기준가: {format_price(close_px, market)} / 매수 상한가: {format_price(limit_px, market)} / 손절가(-8%): {format_price(stop_px, market)}
- 추세 지지선: Wilder PSAR {format_price(psar_px, market)} / 추세 이평선 {format_price(ma_px, market)}
- 수급·탄력: 거래량 배수 {vol_mult}배 / 거래대금 {t_val_eok}억 / 고가대비 {pct_high}% / 모멘텀 {mom_pct}% / RSI(14) {rsi14}
- 포착 사유: {r.get('buy_reason', '')}

[최근 1년 정기보고서(사업·반기·분기)]
{reg_txt}

[최근 1년 재무제표 주요계정]
{fin_txt}

[최근 1년 오버행·희석 관련 주요사항보고서(CB/BW/EB/유상증자 등)]
{oh_txt}

[최근 뉴스 제목]
{news_text}

[출력 양식]
📑 [{name} ({code}) 알림봇 고속 필터 리포트]

1. [실전 1단계] 알림 트리거 & 재료의 질 검증
- 트리거 요약: 지금 시장이 반응하는 핵심 이벤트(수주, 실적 서프라이즈, 신기술, 정책, M&A 등) 한 줄 요약
- 재료의 크기(정량화): 최근 연간 매출액/영업이익 대비 몇 % 규모인지 계산 (단순 MOU나 금액 미공개 계약은 '실효성 낮음' 경고)
- 일회성 vs 지속성: 단발성(일회성 수익/테마)인지, 향후 2~4분기 이상 실적을 우상향시킬 구조적 변화인지 판별 및 근거
- 선반영 여부: 이미 알려진 뉴스(재료 소멸)인지, 시장 예상치를 뛰어넘는 서프라이즈인지 평가

2. [실전 2단계] 핵심 리스크 & '가짜 돌파' 필터링
아래 4개 항목을 점검하여 간결하게 정리하세요.
- 오버행 및 희석 리스크: 미상환 CB/BW, 유상증자 예정, 대주주/기관 보호예수 해제 물량 존재 여부
- 펀더멘털 괴리: 주가/기대감만 앞서가고 영업이익률(OPM)이나 영업현금흐름(OCF)은 악화되지 않았는지 점검
- 섹터 동조화 여부: 독자적 호재인지, 대장주 따라 움직이는 후발주(키맞추기)인지 평가
- 뉴스의 신뢰도: 확정된 공시/실적 수치인지, '추진 중/검토 중/전망' 같은 불확실한 보도인지 평가

3. [실전 3단계] 30초 '트레이딩 의사결정 카드'
- 최종 판정: [추적 매수 / 눌림목 대기 / 관망 / 패스] (택 1 및 이유 1줄)
- 핵심 상승 논리(Thesis): 지금 이 종목을 사야 하는 가장 강력한 이유 1가지
- 상승 모멘텀 유효 기간: [단기(1~5일) / 스윙(2~6주) / 중기(1~2분기 이상)]
- 손절/아이디어 폐기 조건(Invalidation): 이 사실이나 숫자가 깨지면 뒤도 돌아보지 않고 매도해야 하는 기준 2가지 (기본 손절가: {format_price(stop_px, market)})
- 다음 체크포인트: 앞으로 다가올 가장 중요한 일정(실적 발표일, 본계약 체결 시한, 규제 발표 등)과 날짜
""".strip()

    for model_name in ("gemini-2.5-flash", "gemini-2.5-pro"):
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_name}:generateContent?key={gemini_key}"
        payload = {
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {"temperature": 0.1},
        }
        try:
            resp = requests.post(url, json=payload, timeout=(10, 45))
            if resp.status_code == 200:
                cands = resp.json().get("candidates", [])
                if cands:
                    return cands[0]["content"]["parts"][0]["text"].strip()
        except Exception:
            continue
    return ""


def send_telegram_text(text_msg: str, token: str = "", chat_id: str = "") -> tuple[bool, str]:
    """텔레그램 봇 API 메시지 발송"""
    if not token or not chat_id:
        token, chat_id = get_telegram_credentials()
    if not token or not chat_id:
        return False, "텔레그램 Bot Token 또는 Chat ID가 설정되지 않았습니다."

    url = f"https://api.telegram.org/bot{token}/sendMessage"
    chunks = [text_msg[i:i + 3800] for i in range(0, len(text_msg), 3800)]
    for chunk in chunks:
        try:
            resp = requests.post(url, json={"chat_id": chat_id, "text": chunk}, timeout=10)
            if resp.status_code != 200:
                return False, f"텔레그램 API 오류 ({resp.status_code}): {resp.text}"
        except Exception as e:
            return False, f"텔레그램 네트워크 오류: {e}"
    return True, "발송 성공"

def send_telegram_with_dart_button(
    text_msg: str,
    code: str,
    name: str,
    market: str = "KOSPI",
    token: str = "",
    chat_id: str = "",
) -> tuple[bool, str]:
    """인라인 버튼([📑 5단계 심층 리포트 보기])을 붙여 텔레그램 메시지 발송"""
    if not token or not chat_id:
        token, chat_id = get_telegram_credentials()
    if not token or not chat_id:
        return False, "텔레그램 Bot Token 또는 Chat ID가 설정되지 않았습니다."

    # Telegram callback_data 64바이트 제한 고려: code|market 우선 전달
    cb_data = f"DART|{code}|{market}"
    reply_markup = {
        "inline_keyboard": [
            [{"text": f"📑 {name} 5단계 심층 리포트 보기", "callback_data": cb_data}]
        ]
    }
    url = f"https://api.telegram.org/bot{token}/sendMessage"
    try:
        resp = requests.post(
            url,
            json={
                "chat_id": chat_id,
                "text": text_msg[:3800],
                "reply_markup": reply_markup,
            },
            timeout=10,
        )
        if resp.status_code != 200:
            return False, f"텔레그램 API 오류 ({resp.status_code}): {resp.text}"
        return True, "발송 성공"
    except Exception as e:
        return False, f"텔레그램 네트워크 오류: {e}"


def evaluate_holdings_sell_signals(
    holdings: list,
    scanned_map: dict,
    fetch_start: str,
    end_date: str,
    cfg: dict,
    intraday_hard_stop: bool = INTRADAY_HARD_STOP,
    confirmed_close: bool = False,
):
    """등록된 보유 종목의 진입 평단가와 손절가 기준 매도(청산) 신호 판정 (1차 -8% / 2차 -12% 긴급 경보 포함)"""
    sell_alerts = []
    keep_list = []

    hard_stop_pct = cfg["hard_stop_pct"]
    trailing_trigger_pct = cfg["trailing_trigger_pct"]
    trailing_low_bars = cfg["trailing_low_bars"]
    bar_u = cfg["bar_unit"]

    for h in holdings:
        code = h["code"]
        account = h["account"]
        market = h.get("market", account_market(account))
        entry_price = float(h["entry_price"])
        peak_price = max(float(h.get("peak_price", entry_price)), entry_price)

        info = scanned_map.get(code)
        if info is None:
            info = _worker_scan_ticker((code, h["name"], market, account, fetch_start, end_date, cfg, 0.0, confirmed_close))

        if info is None or entry_price <= 0:
            continue

        close_px = info["close"]
        # 매수(등록) 당일의 고가·저가는 매수 전 가격일 수 있으므로 현재가만 사용
        after_entry = str(h.get("entry_date", "")) < info["day_date"]
        high_px = info["day_high"] if after_entry else close_px
        low_px = info["day_low"] if after_entry else close_px
        psar_px = info["psar"]
        prev_low = info["prev_low"]

        peak_price = max(peak_price, close_px, high_px)
        h["peak_price"] = peak_price

        ret_pct = (close_px / entry_price - 1.0) * 100.0
        low_ret_pct = (low_px / entry_price - 1.0) * 100.0
        peak_ret_pct = (peak_price / entry_price - 1.0) * 100.0
        rec_exit_price = close_px * (1.0 - SLIPPAGE_RATE)
        stop_px = entry_price * (1.0 + hard_stop_pct)

        # 2단계 급락 경보 (-12%) 및 1단계 칼손절 (-8%) 판정
        min_ref_ret = min(close_px / entry_price - 1.0, (low_px / entry_price - 1.0) if intraday_hard_stop else 0.0)
        emergency_stop = min_ref_ret <= EMERGENCY_STOP_LOSS_PCT
        close_stop = (close_px / entry_price - 1.0) <= hard_stop_pct
        intra_stop = intraday_hard_stop and ((low_px / entry_price - 1.0) <= hard_stop_pct)
        hard_stop = close_stop or intra_stop

        trailing_exit = (
            ((peak_price / entry_price - 1.0) >= trailing_trigger_pct)
            and (not np.isnan(prev_low))
            and (close_px < prev_low)
        )
        psar_exit = bool(info["is_psar_sell"]) or (close_px < psar_px)

        sell_reason = ""
        sell_type = ""
        if emergency_stop:
            sell_type = "EMERGENCY_STOP_12"
            sell_reason = (
                f"[긴급 급락 경보(-12% 초과)] 진입 평단가({format_price(entry_price, market)}) 대비 "
                f"현재 {ret_pct:+.2f}% (장중 저가 {low_ret_pct:+.2f}%) 급락! 즉시 시장가/최우선 지정가 청산 점검 요망"
            )
        elif hard_stop:
            sell_type = "INTRADAY_STOP" if (intra_stop and not close_stop) else "HARD_STOP"
            if intra_stop and not close_stop:
                sell_reason = (
                    f"[장중 칼손절(-8%) 터치] 진입 평단가({format_price(entry_price, market)}) 대비 "
                    f"장중 저가 {format_price(low_px, market)}({low_ret_pct:+.2f}%)로 손절가({format_price(stop_px, market)}) 하향 이탈"
                )
            else:
                sell_reason = (
                    f"[칼손절(-8%) 도달] 진입 평단가({format_price(entry_price, market)}) 대비 "
                    f"{ret_pct:+.2f}% 하락하여 손절가({format_price(stop_px, market)}) 하향 이탈"
                )
        elif trailing_exit:
            sell_type = "TRAILING_STOP"
            sell_reason = (
                f"[트레일링 익절(+{int(trailing_trigger_pct * 100)}%)] 진입 평단가({format_price(entry_price, market)}) 대비 최고 "
                f"{peak_ret_pct:+.2f}% 달성 후 직전 {trailing_low_bars}{bar_u} 최저가({format_price(prev_low, market)}) 이탈"
            )
        elif psar_exit:
            sell_type = "PSAR_EXIT"
            sell_reason = (
                f"[PSAR 하향 이탈] 현재 {bar_u}봉 종가({format_price(close_px, market)})가 "
                f"Wilder PSAR({format_price(psar_px, market)}) 하향 이탈 (진입 평단가 대비 {ret_pct:+.2f}%)"
            )

        rec = {
            "account": account,
            "market": market,
            "code": code,
            "name": h["name"],
            "entry_price": entry_price,
            "stop_loss_price": stop_px,
            "current_price": close_px,
            "rec_exit_price": rec_exit_price,
            "return_pct": round(ret_pct, 2),
            "day_date": info["day_date"],
            "psar": psar_px,
            "quantity": h.get("quantity", 0),
            "sell_type": sell_type,
            "sell_reason": sell_reason,
        }

        if sell_reason:
            sell_alerts.append(rec)
        else:
            keep_list.append(rec)

    return sell_alerts, keep_list


def is_watch_ok(bars: pd.DataFrame, market: str, cfg: dict) -> bool:
    """완화 조건: 상승 추세 유지(PSAR·20일선), 60일 고가 90% 이상, RSI 50~78, 거래대금 충족"""
    c = bars["Close"]
    ma = c.rolling(cfg["stock_ma_bars"]).mean()
    base = (BASE_MIN_VAL_US if market.startswith("US") else
            {"ETF": BASE_MIN_VAL_ETF, "CRYPTO": BASE_MIN_VAL_CRYPTO}.get(market, BASE_MIN_VAL_STOCK))
    rsi = calculate_rsi(c, cfg["rsi_period"]).iloc[-1]
    return bool(c.iloc[-1] > calculate_psar(bars, *cfg["psar_af"]).iloc[-1]
                and c.iloc[-1] > ma.iloc[-1] > ma.iloc[-2]
                and c.iloc[-1] >= bars["High"].tail(cfg["high_lookback_bars"]).max() * 0.90
                and 50 <= rsi <= 78
                and c.iloc[-1] * bars["Volume"].iloc[-1] >= base * cfg["val_scale"])


def select_watch_picks(buy_map, bull_status, holdings, buy_recs, now):
    """전략 신호가 없는 계좌마다 완화 조건 모멘텀 1위 1종목"""
    latest = {}
    for r in buy_map.values():
        latest[r["market"]] = max(latest.get(r["market"], ""), r["day_date"])
    et = now.astimezone(ZoneInfo("America/New_York"))
    held = {h["code"] for h in holdings}
    picks = {}
    for acc, found in buy_recs.items():
        if found:
            continue
        running = False
        if acc == "미국계좌":
            running = et.weekday() < 5 and 930 <= et.hour * 100 + et.minute < 1615
        elif acc != "업비트계좌":
            running = now.weekday() < 5 and 900 <= now.hour * 100 + now.minute < 1540
        pool = [r for r in buy_map.values()
                if r["account"] == acc and r.get("watch_ok") and r["code"] not in held
                and r["day_date"] == latest[r["market"]]
                and (not running or r.get("preview"))
                and (WATCH_IGNORE_MARKET_FILTER or bull_status.get(r["market"], False))]
        if pool:
            picks[acc] = max(pool, key=lambda r: r["mom_pct"])
    return picks


def evaluate_holdings_backtest(holdings, scanned_map, fetch_start, end_date, cfg):
    """최종 확정 백테스트 청산 규칙: 종가 -8% 손절 → +25% 후 20일선 이탈 익절 → 주봉 PSAR 이탈(다음 시가)"""
    sells, keeps = [], []
    defense_code = get_managed_etf_maps()[1] if cfg.get("etf_rotation_only") else ""
    for h in holdings:
        account = h["account"]
        market = h.get("market", account_market(account))
        entry = float(h["entry_price"])
        entry_date = str(h.get("entry_date", ""))
        info = scanned_map.get(h["code"]) or _worker_scan_ticker(
            (h["code"], h["name"], market, account, fetch_start, end_date, cfg))
        if info is None or entry <= 0:
            keeps.append(dict(account=account, market=market, code=h["code"], name=h["name"], entry_price=entry,
                              stop_loss_price=entry * 0.92, current_price=np.nan, rec_exit_price=np.nan,
                              return_pct=0.0, psar=np.nan, quantity=h.get("quantity", 0), sell_type="",
                              sell_reason="", missing=True))
            continue

        stop = entry * (1 + cfg["hard_stop_pct"])
        px = info["live_close"]
        bars = info["bars"]
        since = bars[bars.index.strftime("%Y-%m-%d") >= entry_date]
        peak = max(entry, float(since["High"].max())) if len(since) else entry
        h["peak_price"] = peak
        armed = peak / entry - 1 >= (WEEKLY_TRAIL_TRIGGER if WEEKLY_PSAR_MODE else cfg["trailing_trigger_pct"])
        ma20_val = float(bars["Close"].rolling(TRAIL_MA_BARS).mean().iloc[-1]) if len(bars) >= TRAIL_MA_BARS else np.nan
        close_px = float(info["close"])
        sell_type = reason = ""

        # 1) 종가 기준 -8% 칼손절 (장중 저가 대신 종가 사용)
        if cfg.get("etf_rotation_only"):
            stop_12 = entry * (1 + ROT_CLOSE_STOP_2)
            live_after_entry = bool(entry_date and info["live_date"] >= entry_date)
            days_held = len(since) if entry_date else 0
            ret_close = close_px / entry - 1.0
            rs120_pct = info.get("rot_rs120_pct", np.nan)

            if close_px <= stop_12 or (live_after_entry and info["live_low"] <= stop_12):
                sell_type = "EMERGENCY_12"
                reason = (f"[긴급방어(-12%)] 현재 {format_price(px, market)} / 손절선 {format_price(stop_12, market)} "
                          f"→ 즉시 50%↑ 축소 및 잔여 정리 검토 (대피: {defense_code})")
            elif armed and not np.isnan(ma20_val) and close_px < ma20_val:
                sell_type = "TRAILING"
                reason = (f"[트레일링 익절] +25% 후 종가({format_price(close_px, market)}) < "
                          f"{TRAIL_MA_BARS}일선({format_price(ma20_val, market)}) → 본진 익절")
            elif info.get("week_date", "") >= entry_date and len(since) and info["sell_close"] < info["sell_psar"]:
                sell_type = "PSAR"
                reason = (f"[2차방어(주봉 PSAR 이탈)] 주간 종가 {format_price(info['sell_close'], market)} "
                          f"→ 잔여 전량 정리 (대피: {defense_code})")
            elif close_px <= stop:
                sell_type = "STOP_50"
                reason = (f"[1차방어(종가 -8%)] 종가 {format_price(close_px, market)} ≤ {format_price(stop, market)} "
                          f"→ 보유량 50% 선축소, 1회 알림 (잔여는 주봉 PSAR 대기)")
            elif (days_held >= ROT_TIME_STOP_DAYS
                  and -ROT_TIME_STOP_BAND <= ret_close <= ROT_TIME_STOP_BAND
                  and pd.notna(rs120_pct) and rs120_pct < ROT_TIME_STOP_RS_PCT):
                sell_type = "TIME_STOP_50"
                reason = (f"[시간손절({days_held}거래일)] 정체({ret_close*100:+.1f}%) + "
                          f"120일 RS 백분위 {rs120_pct*100:.0f}% → 50% 정리 후 강세초입 교체, 1회 알림")
        elif USE_CLOSE_STOP:
            if close_px <= stop:
                sell_type = "STOP"
                reason = f"[종가손절(-8%)] 종가 {format_price(close_px, market)} ≤ 손절가 {format_price(stop, market)} → 다음 시가 매도"
        else:
            if info["live_date"] >= entry_date and info["live_low"] <= stop:
                sell_type = "STOP"
                reason = f"[손절] 저가가 손절가 {format_price(stop, market)} 이하 → 지금 매도"
            elif len(since) and float(since["Low"].min()) <= stop:
                sell_type = "STOP"
                reason = f"[손절 누락] 매수 후 손절가 {format_price(stop, market)} 이탈 이력 → 즉시 매도 점검"

        # 2) 트레일링 익절 (+25% 도달 후 일봉 20일선 하향 이탈)
        if not sell_type and WEEKLY_PSAR_MODE and not cfg.get("etf_rotation_only"):
            if armed and not np.isnan(ma20_val) and close_px < ma20_val:
                sell_type = "TRAILING"
                reason = (f"[트레일링 익절] +25% 후 종가({format_price(close_px, market)})가 "
                          f"{TRAIL_MA_BARS}일선({format_price(ma20_val, market)}) 이탈 → 다음 시가 매도")
            elif info.get("week_date", "") >= entry_date and len(since) and info["sell_close"] < info["sell_psar"]:
                sell_type = "PSAR"
                reason = f"[주봉 PSAR 이탈] 주간 종가 {format_price(info['sell_close'], market)} → 다음 시가 매도"
        elif not sell_type and not cfg.get("etf_rotation_only") and len(since):
            if armed and info["close"] < info["prev_low"]:
                sell_type = "TRAILING"
                reason = (f"[익절] 최고 {peak / entry - 1:+.1%} 후 종가가 직전 {cfg['trailing_low_bars']}일 "
                          f"저가 {format_price(info['prev_low'], market)} 이탈 → 다음 시가 매도")
            elif info["is_psar_sell"] or info["close"] < info["psar"]:
                sell_type = "PSAR"
                reason = f"[PSAR 이탈] 종가 {format_price(info['close'], market)} → 다음 시가 매도"

        rec = dict(account=account, market=market, code=h["code"], name=h["name"], entry_price=entry,
                   stop_loss_price=stop, current_price=px, rec_exit_price=px * (1 - SLIPPAGE_RATE),
                   return_pct=round((px / entry - 1) * 100, 2), psar=info["psar"],
                   quantity=h.get("quantity", 0), sell_type=sell_type, sell_reason=reason,
                   week_date=info.get("week_date", info["day_date"]),
                   day_date=info["day_date"], live_date=info["live_date"], entry_date=entry_date,
                   armed=armed and not sell_type, missing=False,
                   trail_px=(ma20_val if WEEKLY_PSAR_MODE
                             else float(bars["Low"].tail(cfg["trailing_low_bars"]).min())))
        (sells if sell_type else keeps).append(rec)
    return sells, keeps


def select_backtest_buys(scanned_map, bull_status, holdings, sells, top_n, now):
    """확정 일봉 매수 신호 → 모멘텀 순, 빈 자리만큼 선정"""
    buys = {"일반계좌": [], "연금계좌": [], "업비트계좌": [], "미국계좌": []}
    wait = {"일반계좌": [], "연금계좌": [], "업비트계좌": [], "미국계좌": []}
    latest = {}
    for r in scanned_map.values():
        latest[r["market"]] = max(latest.get(r["market"], ""), r["day_date"])
    krx_running = now.weekday() < 5 and 900 <= now.hour * 100 + now.minute < 1540
    for acc in buys:
        held = {h["code"] for h in holdings if h["account"] == acc}
        partial = ("STOP_50", "TIME_STOP_50")  # 절반 매도는 빈 자리가 생기지 않음
        slots = max(0, top_n - len(held) + sum(s["account"] == acc and s["sell_type"] not in partial for s in sells))
        found = [r for r in scanned_map.values()
                 if r["account"] == acc and r["is_buy"] and r["code"] not in held
                 and r["day_date"] == latest[r["market"]] and bull_status.get(r["market"], False)]
        found = sorted(found, key=lambda r: (r.get("score", 0), r["mom_pct"]), reverse=True)[:slots]
        # 장중에는 당일 시가가 이미 지났으므로 주식·ETF 신규 매수 알림 보류
        et = now.astimezone(ZoneInfo("America/New_York"))
        us_running = et.weekday() < 5 and 930 <= et.hour * 100 + et.minute < 1615
        running = us_running if acc == "미국계좌" else (krx_running and acc != "업비트계좌")
        if running:
            buys[acc] = [r for r in found if r.get("preview")]
            wait[acc] = [r for r in found if not r.get("preview")]
        else:
            buys[acc] = found
    return buys, wait


def dispatch_backtest_alerts(result: dict, allow_duplicate: bool = False) -> tuple[bool, str]:
    today = result["today_str"]
    full_log = load_json_file(SENT_LOG_FILE, {})
    full_log = full_log if isinstance(full_log, dict) else {}
    log = full_log.get("bt", {})
    cycle_mode = result.get("cycle_mode", DEFAULT_CYCLE_MODE)
    cycle_label = result.get("cycle_label", cycle_mode)
    oldest = (get_kst_now() - timedelta(days=30)).strftime("%Y-%m-%d")
    log = {k: v for k, v in log.items() if v >= oldest}
    lines, keys = [], []

    def add(key, text):
        if allow_duplicate or key not in log:
            keys.append(key)
            lines.append(text)

    for x in result["sell_alerts"]:
        if x["sell_type"] in ("STOP", "EMERGENCY_12"):
            market_today = (get_kst_now().astimezone(ZoneInfo("America/New_York")).strftime("%Y-%m-%d")
                            if x["market"].startswith("US") else today)
            if x["market"] != "CRYPTO" and x["live_date"] != market_today:
                continue
            key = f"{x['sell_type']}|{x['account']}|{x['code']}|{today}"
        elif x["sell_type"] in ("STOP_50", "TIME_STOP_50"):
            key = f"{x['sell_type']}|{x['account']}|{x['code']}|{x['entry_date']}"  # 포지션당 1회
        else:
            when = x["week_date"] if WEEKLY_PSAR_MODE else x["day_date"]
            key = f"{x['sell_type']}|{x['account']}|{x['code']}|{when}"
        add(key, f"🔴 매도 [{x['account']}] {x['name']} ({x['code']})\n"
                 f"  {x['sell_reason']}\n  평단 {format_price(x['entry_price'], x['market'])} | "
                 f"현재 {format_price(x['current_price'], x['market'])} ({x['return_pct']:+.2f}%)")
    for x in result["keep_list"]:
        if x.get("missing"):
            add(f"MISS|{x['code']}|{today}", f"⚠️ {x['name']}: 시세 조회 실패, 직접 확인하세요")
        elif x.get("armed"):
            add(f"ARM|{x['account']}|{x['code']}|{x['entry_date']}",
                f"💰 익절 감시 시작 (아직 매도 아님) {x['name']} {x['return_pct']:+.2f}%\n"
                f"  종가가 {format_price(x['trail_px'], x['market'])} 아래면 익절 신호 (기준가는 매일 변동)")
    analysis_footers = []
    skipped_pass_keys = []
    skip_pass = result.get("skip_ai_pass", SKIP_AI_PASS_ALERTS)

    for acc, items in result["buy_recs"].items():
        for r in items:
            pre = r.get("preview", False)
            rot = result.get("cycle_mode") == "ETF_ROTATION_2TRACK"
            b_key = _bt_buy_key(cycle_mode, pre, acc, r["code"], r["day_date"])
            if not allow_duplicate and b_key in log:
                continue
            ai_card, is_pass = analyze_with_gemini_fast_filter(r)
            if skip_pass and is_pass:
                skipped_pass_keys.append(b_key)
                continue
            head = ("🟡 14:50 매수 후보 (종가 확정 전)" if pre else
                    "🟢 확정 매수 신호")
            how = (f"오늘 종가 또는 다음 시가 매수 (현재 {format_price(r['close'], r['market'])})" if pre
                   else "다음 미국 개장 시가 매수" if acc == "미국계좌"
                   else "다음 시가 매수 (코인은 지금)")
            size_guide = (
                f"1차 선발대: 슬롯(1/{result['top_n']})의 30% (수익·지지 시 2차 40% → 3차 30%) | "
                "종가 -8% 절반 / -12%·주봉PSAR 전량"
                if rot else f"투자금: 계좌총액의 1/{result['top_n']} | 손절가: 체결가의 92%"
            )
            add(b_key,
                f"{head} [{acc}] {r['name']} ({r['code']}) · {r['day_date']}\n"
                f"  {how}, {format_price(r['max_limit_price'], r['market'])} 초과 시 포기\n"
                f"  {size_guide}\n  {r['buy_reason']}")
            footer = format_analysis_footer(r)
            if ai_card:
                footer += f"\n{ai_card}"
                if "추적 매수" in ai_card and result.get("enable_dart_5step", ENABLE_DART_5STEP_REPORT):
                    dart_report = analyze_with_gemini_5step_dart_report(r)
                    if dart_report:
                        report_chat_id = get_telegram_report_chat_id()
                        send_telegram_text(
                            f"📊 [DART 5단계 심층 검증] {r['name']} ({r['code']})\n\n{dart_report}",
                            chat_id=report_chat_id,
                        )
            analysis_footers.append(footer)

    for acc, r in result.get("watch", {}).items():
        w_key = f"WATCH|{acc}|{r['day_date']}"
        if not allow_duplicate and w_key in log:
            continue
        r_watch = {**r, "buy_reason": "관심 후보(완화 조건)"}
        ai_card, is_pass = analyze_with_gemini_fast_filter(r_watch)
        if skip_pass and is_pass:
            skipped_pass_keys.append(w_key)
            continue
        add(w_key,
            f"🔎 관심 후보 (전략 매수 신호 아님) [{acc}] {r['name']} ({r['code']}) · {r['day_date']}\n"
            f"  종가·현재가 {format_price(r['close'], r['market'])} | 20일 수익률 {r['mom_pct']:+.1f}%\n"
            f"  백테스트하지 않은 완화 조건입니다. 차트를 보고 직접 판단하세요.")
        footer = format_analysis_footer(r_watch)
        if ai_card:
            footer += f"\n{ai_card}"
        analysis_footers.append(footer)

    # 14:50에 알린 후보가 종가 기준으로 조건을 벗어난 경우
    for key in (list(log) if result.get("cycle_mode") != "ETF_ROTATION_2TRACK" else []):
        parts = key.split("|")
        if parts[0] == f"{_bt_buy_prefix(cycle_mode)}PRE" and parts[-1] == today and result["close_confirmed"].get(parts[2]) is False:
            add(f"GONE|{parts[2]}|{today}" if cycle_mode == "1D_SWING" else f"GONE|{cycle_mode}|{parts[2]}|{today}",
                f"⚪ 신호 소멸 [{cycle_label} · {parts[1]}] {parts[2]}: 종가 기준 조건 미충족 (백테스트라면 매수하지 않음)")

    if skipped_pass_keys:
        log.update({k: today for k in skipped_pass_keys})
        save_json_file(SENT_LOG_FILE, {**full_log, "bt": log})

    if not lines:
        if skipped_pass_keys:
            return False, f"AI [패스] 판정으로 {len(skipped_pass_keys)}건 알림 생략됨"
        return False, "새로 보낼 신호가 없습니다."
    full_msg = f"🚨 PSAR 알림 | {cycle_label} ({result['timestamp']} KST)\n\n" + "\n\n".join(lines)
    if analysis_footers:
        full_msg += "\n\n" + "\n".join(analysis_footers)
    ok, msg = send_telegram_text(full_msg)
    if not ok:
        return False, msg
    # 국내 주식 매수·관심 종목에 대해 DART 리포트 요청용 인라인 버튼 발송
    btn_sent_codes = set()
    for acc, items in result["buy_recs"].items():
        for r in items:
            if r["market"] not in ("ETF", "CRYPTO") and not r["market"].startswith("US") and r["code"] not in btn_sent_codes:
                b_key = _bt_buy_key(cycle_mode, r.get("preview", False), acc, r["code"], r["day_date"])
                if b_key in keys:
                    send_telegram_with_dart_button(
                        f"👇 [{r['name']} ({r['code']})] 원할 때 아래 버튼을 누르면 DART 5단계 심층 리포트를 생성해 리포트방으로 보냅니다.",
                        code=r["code"],
                        name=r["name"],
                        market=r["market"],
                    )
                    btn_sent_codes.add(r["code"])
    for acc, r in result.get("watch", {}).items():
        if r["market"] not in ("ETF", "CRYPTO") and not r["market"].startswith("US") and r["code"] not in btn_sent_codes:
            w_key = f"WATCH|{acc}|{r['day_date']}"
            if w_key in keys:
                send_telegram_with_dart_button(
                    f"👇 [관심 후보: {r['name']} ({r['code']})] 원할 때 아래 버튼을 누르면 DART 5단계 심층 리포트를 생성해 리포트방으로 보냅니다.",
                    code=r["code"],
                    name=r["name"],
                    market=r["market"],
                )
                btn_sent_codes.add(r["code"])
    log.update({k: today for k in keys})
    save_json_file(SENT_LOG_FILE, {**full_log, "bt": log})
    return True, f"{len(keys)}건 텔레그램 발송 완료"


# ==============================================================================
# 8. 실시간 스캔 엔진 및 신규 포착 종목 텔레그램 리포트 발송
# ==============================================================================
def execute_full_scan(
    holdings: list,
    cycle_mode: str = DEFAULT_CYCLE_MODE,
    top_n_per_account: int = DEFAULT_TOP_N_PER_ACCOUNT,
    use_bull_filter: bool = True,
    intraday_hard_stop: bool = INTRADAY_HARD_STOP,
    enforce_confirm_window: bool = True,
    is_manual_scan: bool = False,
    crypto_only: bool = False,
    progress_callback=None,
    holdings_only: bool = False,
    us_only: bool = False,
    use_elliott_filter: bool = ENABLE_ELLIOTT_FILTER,
    confirmed_close: bool = False,
    enable_watch: bool = True,
) -> dict:
    t0 = time.perf_counter()
    cfg = CYCLE_PRESETS.get(cycle_mode, CYCLE_PRESETS[DEFAULT_CYCLE_MODE])

    now_dt = get_kst_now()
    today_str = now_dt.strftime("%Y-%m-%d")
    query_end_str = (now_dt + timedelta(days=1)).strftime("%Y-%m-%d")
    fetch_start_str = (now_dt - timedelta(days=WARMUP_DAYS)).strftime("%Y-%m-%d")

    bull_status = fetch_market_bull_status(query_end_str, cfg, crypto_only=crypto_only, confirmed_close=confirmed_close)
    if not use_bull_filter:
        bull_status = {"KOSPI": True, "KOSDAQ": True, "ETF": True, "CRYPTO": True, "US_SP": True, "US_NQ": True}

    if holdings_only:
        universe_df = pd.DataFrame(columns=["Code", "Name", "Market", "Account"])
        target_holdings = holdings
    elif us_only:
        universe_df = load_us_account_stocks()
        target_holdings = [h for h in holdings if h.get("account") == "미국계좌"]
    elif crypto_only:
        universe_df = load_upbit_account_cryptos()
        target_holdings = [h for h in holdings if h.get("account") == "업비트계좌"]
    elif cfg.get("etf_rotation_only"):
        universe_df = load_managed_etf_universe()
        target_holdings = [h for h in holdings if h.get("market") == "ETF" or h.get("account") == "연금계좌"]
    else:
        df_stocks = load_general_account_stocks(MIN_MARCAP_STOCK)
        df_etfs = load_managed_etf_universe()  # 모든 주기에서 CSV 등록 ETF만 스캔
        df_cryptos = load_upbit_account_cryptos()
        frames = [df_stocks, df_etfs, df_cryptos]
        if bt_active(cfg):
            frames.append(load_us_account_stocks())
        universe_df = pd.concat(frames, ignore_index=True)
        target_holdings = holdings

    tasks = [
        (
            row.Code, row.Name, row.Market, row.Account,
            fetch_start_str, query_end_str, cfg,
            getattr(row, "Marcap", 0.0),
            confirmed_close,
        )
        for row in universe_df.itertuples(index=False)
    ]

    scanned_map = {}
    total_tasks = max(1, len(tasks))
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        futures = [executor.submit(_worker_scan_ticker, t) for t in tasks]
        for idx_done, fut in enumerate(as_completed(futures), start=1):
            res = fut.result()
            if res is not None:
                scanned_map[res["code"]] = res
            if progress_callback and (idx_done % 25 == 0 or idx_done == total_tasks):
                progress_callback(min(1.0, idx_done / total_tasks))

    scan_coverage_pct = round(len(scanned_map) / total_tasks * 100.0, 1) if tasks else 100.0

    buy_map = {c: r.get("preview", r) for c, r in scanned_map.items()}
    if bt_active(cfg) and use_bull_filter and any(r.get("preview") for r in buy_map.values()):
        live_status = fetch_market_bull_status(query_end_str, cfg, live=True)
        bull_status.update({k: live_status[k] for k in ("KOSPI", "KOSDAQ", "ETF")})

    # ETF 투트랙: 유니버스 내 상대강도 순위·테마 동시성으로 최종 판정
    if cfg.get("etf_rotation_only"):
        etfs = [r for r in buy_map.values() if r["market"] == "ETF"]
        if etfs:
            rot_theme_map, _ = get_managed_etf_maps()
            rank60 = pd.Series({r["code"]: r.get("rot_ret60", np.nan) for r in etfs}, dtype=float).rank(pct=True)
            rank120 = pd.Series({r["code"]: r.get("rot_ret120", np.nan) for r in etfs}, dtype=float).rank(pct=True)

            theme_hot_count: dict[str, int] = {}
            for r in etfs:
                theme = rot_theme_map.get(r["code"], "")
                p60 = float(rank60.get(r["code"], np.nan))
                if theme and ((pd.notna(p60) and p60 >= ROT_RS_SHORT_PCT)
                              or float(r.get("rot_meta", {}).get("tv_ratio", 0.0)) >= ROT_TRACK_A_VOL_MULT):
                    theme_hot_count[theme] = theme_hot_count.get(theme, 0) + 1

            for r in etfs:
                code = r["code"]
                m = r.get("rot_meta", {})
                p60, p120 = float(rank60.get(code, np.nan)), float(rank120.get(code, np.nan))
                r["rot_rs120_pct"] = p120
                if code in scanned_map:
                    scanned_map[code]["rot_rs120_pct"] = p120

                cond_rs = bool(pd.notna(p60) and pd.notna(p120) and p60 >= ROT_RS_SHORT_PCT
                               and ROT_RS_LONG_MIN_PCT <= p120 <= ROT_RS_LONG_MAX_PCT)
                cond_base, cond_vol_b = bool(m.get("cond_base", False)), bool(m.get("cond_vol_b", False))
                track_a_ok, track_b_pre = bool(m.get("track_a_ok", False)), bool(m.get("track_b_pre", False))

                if rot_theme_map:
                    c_cnt = theme_hot_count.get(rot_theme_map.get(code, ""), 0)
                    b_score = int(cond_base) + int(cond_rs) + int(c_cnt >= ROT_MIN_CLUSTER_COUNT) + int(cond_vol_b)
                    track_b_ok = bool(track_b_pre and b_score >= ROT_TRACK_B_MIN_SCORE)
                    score_txt = f"초입 {b_score}/4(테마{c_cnt}종)"
                else:
                    b_score = int(cond_base) + int(cond_rs) + int(cond_vol_b)
                    track_b_ok = bool(track_b_pre and b_score >= 3)
                    score_txt = f"초입 {b_score}/3(테마미설정)"

                if track_b_ok or track_a_ok:
                    tag = ("[트랙B-강세초입+A전환]" if (track_b_ok and track_a_ok)
                           else ("[트랙B-강세초입]" if track_b_ok else "[트랙A-저점매집]"))
                    rsi_txt = f"{m['w_rsi']:.1f}" if pd.notna(m.get("w_rsi")) else "-"
                    rs_txt = f"상위 {max(0.1, (1 - p60) * 100):.1f}%" if pd.notna(p60) else "-"
                    r["is_buy"] = True
                    r["score"] = (b_score + 10) if track_b_ok else 1
                    r["buy_reason"] = (
                        f"{tag} {score_txt} | 252일 고가대비 {m.get('drawdown_252', 0):+.1f}% | "
                        f"이격(20/120일) {m.get('disp_20', 0):+.1f}%/{m.get('disp_120', 0):+.1f}% | "
                        f"60일RS {rs_txt} | 거래대금 {m.get('tv_ratio', 0):.2f}배 | 주간RSI {rsi_txt}"
                    )
                else:
                    r["is_buy"] = False
                    r["score"] = 0

    # 상대강도: 대상 주식 전체의 120일 수익률 순위 (상위 10%만 매수 인정)
    if USE_STOCK_LEADER_FILTER and cfg.get("leader_filter"):
        stocks = [r for r in buy_map.values() if r["market"] in ("KOSPI", "KOSDAQ")]
        rank = pd.Series({r["code"]: r["ret_leader"] for r in stocks}, dtype=float).rank(pct=True)
        for r in stocks:
            pct = rank.get(r["code"], np.nan)
            r["is_buy"] = bool(r["is_buy"] and pct >= LEADER_RS_PCT)
            if r["is_buy"]:
                r["buy_reason"] += (f" | {LEADER_RS_BARS}일 수익률 {r['ret_leader']:+.1%} "
                                    f"(상위 {max(0.1, (1 - pct) * 100):.1f}%)")

    # 엘리엇 파동 1-2-3파 돌파 필터 (매매주기 ELLIOTT_123 선택 시 또는 CLI --elliott 시 적용)
    if use_elliott_filter or cfg.get("elliott_only", False):
        for r in buy_map.values():
            if r["is_buy"] and not r.get("elliott_ok", False):
                r["is_buy"] = False

    # 확정 매수 추천(buy_recs) vs 장중 미확정 예비 후보(prelim_recs) 분리
    buy_recs = {"일반계좌": [], "연금계좌": [], "업비트계좌": [], "미국계좌": []}
    prelim_recs = {"일반계좌": [], "연금계좌": [], "업비트계좌": [], "미국계좌": []}

    for res in scanned_map.values():
        if not res["is_buy"]:
            continue
        if not bull_status.get(res["market"], False):
            continue

        in_confirm_win = confirmed_close or is_buy_confirm_window(now_dt, res["market"], cycle_mode)
        res["is_confirmed_window"] = in_confirm_win

        if res["market"].startswith("US"):
            stale = res["day_date"] != now_dt.astimezone(ZoneInfo("America/New_York")).strftime("%Y-%m-%d")
        elif res["market"] == "CRYPTO":
            stale = confirmed_close and res["day_date"] != (now_dt - timedelta(hours=9, days=1)).strftime("%Y-%m-%d")
        else:
            stale = res["day_date"] != today_str
        if stale:
            res["is_confirmed_window"] = False

        if not stale and (not enforce_confirm_window or in_confirm_win):
            buy_recs[res["account"]].append(res)
        else:
            prelim_recs[res["account"]].append(res)

    for acc in buy_recs:
        buy_recs[acc].sort(key=lambda x: x["mom_pct"], reverse=True)
        buy_recs[acc] = buy_recs[acc][:top_n_per_account]

        prelim_recs[acc].sort(key=lambda x: x["mom_pct"], reverse=True)
        prelim_recs[acc] = prelim_recs[acc][:top_n_per_account]

    if bt_active(cfg):
        sell_alerts, keep_list = evaluate_holdings_backtest(
            target_holdings, scanned_map, fetch_start_str, query_end_str, cfg)
        buy_recs, prelim_recs = select_backtest_buys(
            buy_map, bull_status, holdings, sell_alerts, top_n_per_account, now_dt)
    else:
        sell_alerts, keep_list = evaluate_holdings_sell_signals(
            target_holdings,
            scanned_map,
            fetch_start_str,
            query_end_str,
            cfg,
            intraday_hard_stop=intraday_hard_stop,
            confirmed_close=confirmed_close,
        )

    # 최고가 갱신분을 '전체' 보유목록으로 저장 (빈 목록으로는 덮어쓰지 않음)
    if holdings:
        save_json_file(HOLDINGS_FILE, holdings)

    watch = {}
    if bt_active(cfg) and WATCH_PICK_ENABLED and enable_watch:
        watch = select_watch_picks(buy_map, bull_status, holdings, buy_recs, now_dt)

    return {
        "watch": watch,
        "backtest": bt_active(cfg),
        "close_confirmed": {r["code"]: bool(r["is_buy"] and bull_status.get(r["market"], False))
                            for r in buy_map.values()
                            if r["day_date"] == today_str and not r.get("preview") and r["market"] != "CRYPTO"},
        "timestamp": now_dt.strftime("%Y-%m-%d %H:%M:%S"),
        "today_str": today_str,
        "elapsed": round(time.perf_counter() - t0, 1),
        "scanned_count": len(scanned_map),
        "total_universe": total_tasks,
        "scan_coverage_pct": scan_coverage_pct,
        "cycle_mode": cycle_mode,
        "cycle_label": cfg["label"],
        "top_n": top_n_per_account,
        "bar_unit": cfg["bar_unit"],
        "mom_bars": cfg["mom_bars"],
        "index_ma_bars": cfg["index_ma_bars"],
        "trailing_trigger_pct": cfg["trailing_trigger_pct"],
        "trailing_low_bars": cfg["trailing_low_bars"],
        "enforce_confirm_window": enforce_confirm_window,
        "is_manual_scan": is_manual_scan,
        "crypto_only": crypto_only,
        "bull_status": bull_status,
        "buy_recs": buy_recs,
        "prelim_recs": prelim_recs,
        "sell_alerts": sell_alerts,
        "keep_list": keep_list,
    }


def dispatch_telegram_if_signals(result: dict, allow_duplicate: bool = False) -> tuple[bool, str]:
    """
    확정 매수 또는 매도 신호 발생 시 텔레그램 리포트 발송
    - 현금 확보를 위해 매도 신호를 상단에 먼저 출력
    - 계좌별 1/N 분할 비중 및 지정가 주문 권장가 명시
    """
    if result.get("backtest"):
        return dispatch_backtest_alerts(result, allow_duplicate)

    today_str = result["today_str"]
    cycle_mode = result.get("cycle_mode", DEFAULT_CYCLE_MODE)
    top_n = result.get("top_n", DEFAULT_TOP_N_PER_ACCOUNT)
    slot_weight_pct = round(100.0 / max(1, top_n), 1)

    sent_log = load_json_file(SENT_LOG_FILE, {})
    today_sent_keys = set(sent_log.get(today_str, []))

    new_buys = {"일반계좌": [], "연금계좌": [], "업비트계좌": [], "미국계좌": []}
    new_sells = []

    for acc in ["일반계좌", "연금계좌", "업비트계좌", "미국계좌"]:
        for r in result["buy_recs"][acc]:
            key = f"BUY|{cycle_mode}|{acc}|{r['code']}"
            if allow_duplicate or (key not in today_sent_keys):
                new_buys[acc].append((key, r))

    for s in result["sell_alerts"]:
        market_today = (get_kst_now().astimezone(ZoneInfo("America/New_York")).strftime("%Y-%m-%d")
                        if s["market"].startswith("US") else today_str)
        if s["market"] != "CRYPTO" and s["day_date"] != market_today:
            continue  # 휴장일·데이터 미갱신: 과거 시세로는 알림을 보내지 않음
        key = f"SELL|{cycle_mode}|{s['account']}|{s['code']}|{s['sell_type']}"
        if allow_duplicate or (key not in today_sent_keys):
            new_sells.append((key, s))

    total_new_count = sum(len(v) for v in new_buys.values()) + len(new_sells)
    if total_new_count == 0:
        return False, "신규 확정된 매수·매도 신호가 없어 텔레그램 발송을 생략했습니다."

    lines = [
        f"🚨 [PSAR 단기스윙 실전 알림봇 | {result.get('cycle_label', cycle_mode)}] ({result['timestamp']} KST)",
        "=" * 34,
    ]

    if result.get("scan_coverage_pct", 100.0) < 90.0:
        lines.append(
            f"⚠️ [데이터 수집 경고] 전체 {result['total_universe']}종목 중 {result['scanned_count']}종목만 조회됨 ({result['scan_coverage_pct']}%)"
        )

    # 1. 매도 추천 최우선 출력 (신규 매수 전 현금 확보 유도)
    if new_sells:
        lines.append(f"\n🔴 [1순위: 보유 종목 매도 추천 - 현금 확보] ({len(new_sells)}종목)")
        for _, s in new_sells:
            lines.append(
                f"• [{s['account']} 매도] {s['name']} ({s['code']})\n"
                f"  - 진입 평단가: {format_price(s['entry_price'], s['market'])} | 손절가(-8%): {format_price(s['stop_loss_price'], s['market'])}\n"
                f"  - 현재가: {format_price(s['current_price'], s['market'])} ({s['return_pct']:+.2f}%)\n"
                f"  - 선정 사유: {s['sell_reason']}"
            )

    # 2. 계좌별 확정 신규 매수 추천 (AI 1차 필터 적용)
    skip_pass = result.get("skip_ai_pass", SKIP_AI_PASS_ALERTS)
    analysis_footers = []
    skipped_pass_keys = []
    kept_buys = {"일반계좌": [], "연금계좌": [], "업비트계좌": [], "미국계좌": []}

    for acc in ["일반계좌", "연금계좌", "업비트계좌", "미국계좌"]:
        items = new_buys[acc]
        if not items:
            continue
        acc_kept = []
        for key, r in items:
            ai_card, is_pass = analyze_with_gemini_fast_filter(r)
            if skip_pass and is_pass:
                skipped_pass_keys.append(key)
                continue
            acc_kept.append((key, r))
            footer = format_analysis_footer(r)
            if ai_card:
                footer += f"\n{ai_card}"
                if "추적 매수" in ai_card and result.get("enable_dart_5step", ENABLE_DART_5STEP_REPORT):
                    dart_report = analyze_with_gemini_5step_dart_report(r)
                    if dart_report:
                        report_chat_id = get_telegram_report_chat_id()
                        send_telegram_text(
                            f"📊 [DART 5단계 심층 검증] {r['name']} ({r['code']})\n\n{dart_report}",
                            chat_id=report_chat_id,
                        )
            analysis_footers.append(footer)
        kept_buys[acc] = acc_kept
        if acc_kept:
            lines.append(f"\n🟢 [{acc} 신규 매수] ({len(acc_kept)}종목 | 1종목당 계좌총자산의 {slot_weight_pct}% 배분)")
            for _, r in acc_kept:
                lines.append(
                    f"• {r['name']} ({r['code']} | {r['market']})\n"
                    f"  - 현재 기준가: {format_price(r['close'], r['market'])} | 매수 상한가: {format_price(r['limit_rec_price'], r['market'])}\n"
                    f"  - 손절가(-8%): {format_price(r['stop_loss_price'], r['market'])}\n"
                    f"  - 선정 사유: {r['buy_reason']}"
                )

    if skipped_pass_keys:
        for key in skipped_pass_keys:
            today_sent_keys.add(key)
        keep_since = (get_kst_now() - timedelta(days=14)).strftime("%Y-%m-%d")
        sent_log = {k: v for k, v in sent_log.items() if k == "bt" or k >= keep_since}
        sent_log[today_str] = sorted(list(today_sent_keys))
        save_json_file(SENT_LOG_FILE, sent_log)

    if not new_sells and sum(len(v) for v in kept_buys.values()) == 0:
        return False, f"AI [패스] 판정으로 {len(skipped_pass_keys)}건 알림 생략됨"

    new_buys = kept_buys
    if analysis_footers:
        lines.append("")
        lines.extend(analysis_footers)

    report_msg = "\n".join(lines)
    ok, status_msg = send_telegram_text(report_msg)
    if ok:
        for acc in new_buys:
            for _, r in new_buys[acc]:
                if r["market"] not in ("ETF", "CRYPTO") and not r["market"].startswith("US"):
                    send_telegram_with_dart_button(
                        f"👇 [{r['name']} ({r['code']})] 원할 때 아래 버튼을 누르면 DART 5단계 심층 리포트를 생성해 리포트방으로 보냅니다.",
                        code=r["code"],
                        name=r["name"],
                        market=r["market"],
                    )
        for acc in new_buys:
            for key, _ in new_buys[acc]:
                today_sent_keys.add(key)
        for key, _ in new_sells:
            today_sent_keys.add(key)
        keep_since = (get_kst_now() - timedelta(days=14)).strftime("%Y-%m-%d")
        sent_log = {k: v for k, v in sent_log.items() if k == "bt" or k >= keep_since}
        sent_log[today_str] = sorted(list(today_sent_keys))
        save_json_file(SENT_LOG_FILE, sent_log)
        return True, f"신규 포착 {total_new_count}건 텔레그램 발송 완료!"

    return False, status_msg


# ==============================================================================
# 9. Streamlit 모바일 웹 UI 렌더링
# ==============================================================================
def run_streamlit_app():
    if "holdings" not in st.session_state:
        st.session_state["holdings"] = load_json_file(HOLDINGS_FILE, [])

    st.session_state.setdefault("ui_tg_token", DEFAULT_TELEGRAM_BOT_TOKEN)
    st.session_state.setdefault("ui_tg_chat_id", DEFAULT_TELEGRAM_CHAT_ID)
    st.session_state.setdefault("ui_tg_report_chat_id", DEFAULT_TELEGRAM_REPORT_CHAT_ID)
    st.session_state.setdefault("ui_gist_token", DEFAULT_GITHUB_GIST_TOKEN)
    st.session_state.setdefault("ui_gist_id", DEFAULT_GITHUB_GIST_ID)
    if "ui_gemini_api_key" not in st.session_state:
        st.session_state["ui_gemini_api_key"] = ""

    draft_cols = ["선택", "계좌 구분", "종목코드", "종목명", "진입 평단가 (원)", "보유 수량", "손절가 (-8%)"]
    if "ocr_draft_df" not in st.session_state:
        st.session_state["ocr_draft_df"] = pd.DataFrame(columns=draft_cols)

    st.title("📈 PSAR 주도주 단기스윙 실전 알림봇")
    st.caption("종가 확정 구간 매수 포착 · -8% 손절 점검 알림 · 클라우드 잔고 동기화")

    with st.expander("⚙️ 텔레그램 · Gemini API · 클라우드 잔고 백업 설정", expanded=False):
        st.caption("계좌잔고 캡쳐 스캔용 Gemini API Key, 텔레그램 알림, 서버 재부팅 대비 Gist 백업을 설정합니다.")
        st.text_input(
            "Gemini API Key (계좌잔고 캡쳐 · AI 고속 필터 · 5단계 리포트용)",
            type="password",
            key="ui_gemini_api_key",
            placeholder="AIzaSy... (Google AI Studio에서 발급)",
        )
        st.text_input(
            "OpenDART API Key (추적 매수 종목 1년치 공시 5단계 심층 검증용)",
            type="password",
            key="ui_opendart_api_key",
            placeholder="opendart.fss.or.kr 무료 발급 키",
        )
        st.divider()
        tg_t_in = st.text_input("Telegram Bot Token", type="password", key="ui_tg_token")
        tg_c_in = st.text_input("Telegram Chat ID (매수·매도 알림방)", key="ui_tg_chat_id")
        tg_rc_in = st.text_input(
            "Telegram Report Chat ID (DART 5단계 리포트 전용방)",
            key="ui_tg_report_chat_id",
            placeholder="예: -5401038625 (비워두면 기존 방으로 발송)",
        )
        if st.button("📨 텔레그램 연결 테스트 발송", use_container_width=True):
            now_str = get_kst_now().strftime("%Y-%m-%d %H:%M:%S")
            test_ok, test_msg = send_telegram_text(
                f"✅ [PSAR 실전 알림봇] 텔레그램 연동 테스트 성공! ({now_str} KST)",
                token=tg_t_in.strip(),
                chat_id=tg_c_in.strip(),
            )
            if test_ok:
                st.success(test_msg)
            else:
                st.error(test_msg)

        st.divider()
        st.caption("☁️ **GitHub Gist 영구 저장소 (선택사항):** 입력 시 서버가 재시작되어도 보유종목과 최고가(peak_price)가 자동 복원됩니다.")
        st.text_input("GitHub Personal Access Token (gist 권한)", type="password", key="ui_gist_token")
        st.text_input("GitHub Gist ID", key="ui_gist_id", placeholder="예: a1b2c3d4e5f6...")

    if BACKTEST_MODE:
        st.info("기본 주기(1D_SWING): 주봉 PSAR(AF 0.01/0.4) 상향 전환 + 주도주 필터(120일선·신고가 90%·상위 10%) 종목을 매수 후보로 알립니다"
                "(주식·ETF는 14:50, ETF 15:19·주식 15:25까지). 매도는 종가 기준 -8% 손절, +25% 후 20일선 이탈 익절, 확정 주봉 PSAR 이탈입니다. "
                "보유종목의 매수일·평단가를 정확히 입력하고, 판 종목은 삭제하세요.")

    tab_scan, tab_holdings, tab_etf = st.tabs(["🔍 종목 검색", "💼 보유종목 등록 (스캔 & 확인)", "📋 ETF 목록 관리"])

    # --------------------------------------------------------------------------
    # [탭 1] 수동 종목 검색 (자동 검색·알림은 GitHub Actions가 담당)
    # --------------------------------------------------------------------------
    with tab_scan:
        c_top1, c_top2 = st.columns([2.3, 1.0])
        with c_top1:
            cycle_options = list(CYCLE_PRESETS.keys())
            selected_cycle = st.selectbox(
                "⚡ 매매주기 기법 선택",
                options=cycle_options,
                index=cycle_options.index(DEFAULT_CYCLE_MODE),
                format_func=lambda k: f"{CYCLE_PRESETS[k]['label']}",
            )
        with c_top2:
            top_n_choice = st.selectbox(
                "계좌당 분할수",
                options=[2, 3, 4, 5],
                index=[2, 3, 4, 5].index(DEFAULT_TOP_N_PER_ACCOUNT),
                format_func=lambda n: f"{n}종목 ({100//n}%)",
            )

        active_cfg = CYCLE_PRESETS[selected_cycle]
        if active_cfg.get("box_breakout_only"):
            st.caption(f"📋 **적용 규칙:** {active_cfg['desc']} · 시장 {active_cfg['index_ma_bars']}{active_cfg['bar_unit']}선 · -8% 손절")
        elif active_cfg.get("elliott_only"):
            st.caption(f"📋 **적용 규칙:** {active_cfg['desc']} · 시장 20일선 · -8% 손절")
        elif active_cfg.get("etf_rotation_only"):
            st.caption(f"📋 **적용 규칙:** {active_cfg['desc']} · 금요일 14:50~15:19 확정 · 수동 점검: 계좌 MDD(-5/-10/-15%) & 동일 실물 섹터 30% 상한")
        elif WEEKLY_PSAR_MODE and bt_active(active_cfg):
            st.caption(f"📋 **적용 규칙:** 주봉 PSAR 상향 전환 · 거래대금 · 시장 20일선 · 가짜상승 점검 {FAKE_FILTER_MIN}/4 이상 · -8% 손절")
        else:
            st.caption(f"📋 **적용 규칙:** {active_cfg['desc']}")
        if USE_STOCK_LEADER_FILTER and active_cfg.get("leader_filter"):
            st.caption("🏆 **주식 추가 조건:** 120일선 위 · 252일 고가 90% 이상 · 120일 수익률 상위 10% · 지수 20일선 위")
            
        c_opt1, c_opt2 = st.columns(2)
        with c_opt1:
            enforce_confirm = st.toggle(
                "🎯 종가 확정 시간대만 신규 매수",
                value=True,
                help="거짓 돌파 방지를 위해 주식·ETF는 14:50~15:19, 코인은 08:30~08:58에만 신규 매수를 확정합니다. 그 외 시간엔 보유종목 손절·익절만 감시합니다.",
            )
            st.caption(
                f"📊 **{active_cfg['index_ma_bars']}{active_cfg['bar_unit']}선 시장 추세 필터:** 항상 적용 (ON/OFF 해제됨)"
            )
        with c_opt2:
            intra_stop = st.toggle("🛡️ 장중 칼손절(-8% / -12%) 감지", value=INTRADAY_HARD_STOP)
            allow_dup = st.toggle("🔁 이미 알림 보낸 종목 재발송", value=False)
            skip_ai_pass = st.toggle("🚫 AI [패스] 판정 종목 알림 제외", value=SKIP_AI_PASS_ALERTS)
            enable_dart_5step = st.toggle("📑 [추적 매수] DART 5단계 심층 리포트 자동 발송", value=ENABLE_DART_5STEP_REPORT)

        @st.fragment
        def scanner_fragment():
            now_kst = get_kst_now()
            sess = get_session_status_summary(now_kst, selected_cycle)

            krx_badge = (
                "🟢 매수확정(14:50~15:25)"
                if sess["stock_buy_ok"]
                else ("🟡 장중(보유종목 손절감시)" if sess["krx_open"] else "⏸️ 장마감 대기")
            )
            crypto_badge = (
                "🟢 매수확정(08:30~08:58)"
                if sess["crypto_buy_ok"]
                else "🟡 24시간 시장"
            )
            st.caption(
                f"현재 시각: `{now_kst.strftime('%Y-%m-%d %H:%M:%S')} KST` | "
                f"주식·ETF: **{krx_badge}** | 업비트: **{crypto_badge}**"
            )
            if sess["etf_lp_gap"]:
                st.caption("⚠️ 현재 시간대는 국내 ETF LP 호가 의무 면제 구간(09:00~09:05, 15:20~15:30)이므로 ETF 신규 매수가 자동 보류됩니다.")

            if not st.session_state.get("last_scan_result"):
                try:
                    _cur_bull = fetch_market_bull_status(now_kst.strftime("%Y-%m-%d"), active_cfg, live=True)
                    _idx_lbl = "20주선" if selected_cycle == "ETF_ROTATION_2TRACK" else f"{active_cfg.get('index_ma_bars', 20)}{active_cfg.get('bar_unit', '일')}선"
                    _mkt_line = (
                        f"일반(KOSPI {'🟢ON' if _cur_bull.get('KOSPI') else '🔴OFF'} / KOSDAQ {'🟢ON' if _cur_bull.get('KOSDAQ') else '🔴OFF'}) · "
                        f"연금(ETF {'🟢ON' if _cur_bull.get('ETF') else '🔴OFF'}) · "
                        f"업비트(BTC {'🟢ON' if _cur_bull.get('CRYPTO') else '🔴OFF'}) · "
                        f"미국(S&P500 {'🟢ON' if _cur_bull.get('US_SP') else '🔴OFF'} / 나스닥 {'🟢ON' if _cur_bull.get('US_NQ') else '🔴OFF'})"
                    )
                    st.info(f"**시장 추세({_idx_lbl}):** {_mkt_line}")
                except Exception:
                    pass

            manual_clicked = st.button("🚀 지금 즉시 전체 계좌 수동 검색", type="primary", use_container_width=True)

            run_mode_label = f"수동 전체 스캔 [{selected_cycle}]"

            if manual_clicked:
                with st.status(f"🔄 {run_mode_label} 진행 중... ({now_kst.strftime('%H:%M:%S')} KST)", expanded=False) as status_box:
                    prog_bar = st.progress(0)
                    scan_res = execute_full_scan(
                        st.session_state["holdings"],
                        cycle_mode=selected_cycle,
                        top_n_per_account=top_n_choice,
                        use_bull_filter=True,
                        intraday_hard_stop=intra_stop,
                        enforce_confirm_window=enforce_confirm,
                        is_manual_scan=manual_clicked,
                        progress_callback=lambda p: prog_bar.progress(p),
                        use_elliott_filter=active_cfg.get("elliott_only", False),
                    )
                    scan_res["skip_ai_pass"] = skip_ai_pass
                    scan_res["enable_dart_5step"] = enable_dart_5step
                    tg_sent, tg_info = dispatch_telegram_if_signals(scan_res, allow_duplicate=allow_dup)
                    scan_res["tg_sent"] = tg_sent
                    scan_res["tg_info"] = tg_info
                    scan_res["run_mode"] = run_mode_label
                    scan_res["skip_ai_pass"] = skip_ai_pass
                    st.session_state["last_scan_result"] = scan_res
                    status_box.update(
                        label=f"✅ {run_mode_label} 완료 ({scan_res['elapsed']}초 | 조회율 {scan_res['scan_coverage_pct']}%) | {tg_info}",
                        state="complete",
                        expanded=False,
                    )

            result = st.session_state.get("last_scan_result")
            if result and result.get("watch"):
                st.markdown("**🔎 관심 후보 (전략 매수 신호 아님 · 백테스트 안 됨)**")
                for acc, r in result["watch"].items():
                    st.write(f"[{acc}] {r['name']} ({r['code']}) · {format_price(r['close'], r['market'])} · 신호일 {r['day_date']}")
            if result:
                bull = result["bull_status"]
                tg_badge = f"📨 {result.get('tg_info', '')}"
                idx_ma_lbl = "20주선" if result.get("cycle_mode") == "ETF_ROTATION_2TRACK" else f"{result.get('index_ma_bars', 20)}{result.get('bar_unit', '일')}선"
                cov_pct = result.get("scan_coverage_pct", 100.0)

                if result.get("crypto_only"):
                    market_line = f"업비트(BTC {'🟢ON' if bull['CRYPTO'] else '🔴OFF'}) *(주식·ETF는 09:00~15:35 정규장에 스캔됩니다)*"
                else:
                    market_line = (
                        f"일반(KOSPI {'🟢ON' if bull['KOSPI'] else '🔴OFF'} / KOSDAQ {'🟢ON' if bull['KOSDAQ'] else '🔴OFF'}) · "
                        f"연금(ETF {'🟢ON' if bull['ETF'] else '🔴OFF'}) · "
                        f"업비트(BTC {'🟢ON' if bull['CRYPTO'] else '🔴OFF'}) · "
                        f"미국(S&P500 {'🟢ON' if bull.get('US_SP') else '🔴OFF'} / 나스닥 {'🟢ON' if bull.get('US_NQ') else '🔴OFF'})"
                    )

                st.info(
                    f"**마지막 스캔:** `{result['timestamp']} KST` ({result.get('run_mode', '')} · 조회율 `{cov_pct}%`)\n\n"
                    f"**텔레그램 상태:** {tg_badge}\n\n"
                    f"**시장 추세({idx_ma_lbl}):** {market_line}"
                )

                if cov_pct < 90.0:
                    st.warning(
                        f"⚠️ 일부 종목 시세 조회가 지연되었습니다 ({result['scanned_count']}/{result['total_universe']}종목 완료). 잠시 후 다시 확인하세요."
                    )

                tr_pct_disp = int(result.get("trailing_trigger_pct", 0.15) * 100)
                tr_bars_disp = result.get("trailing_low_bars", 5)
                bar_u_disp = result.get("bar_unit", "일")
                mom_bars_disp = result.get("mom_bars", 20)
                slot_pct_disp = round(100.0 / max(1, result.get("top_n", 3)), 1)

                # 1. 보유 종목 매도 추천 (현금 확보 최우선)
                st.subheader(f"🔴 1순위: 보유 종목 매도 추천 ({len(result['sell_alerts'])}종목)")
                if not result["sell_alerts"]:
                    st.success(
                        ("등록된 보유 종목 중 손절(-8%), 익절(+25% 후 2주 저가 이탈), 주봉 PSAR 이탈 종목이 없습니다."
                         if WEEKLY_PSAR_MODE else
                         f"등록된 보유 종목 중 손절(-8%/-12%), 트레일링 익절(+{tr_pct_disp}% 후 {tr_bars_disp}{bar_u_disp} 저가 이탈), PSAR 이탈 종목이 없습니다.")
                    )
                else:
                    for s in result["sell_alerts"]:
                        with st.container(border=True):
                            st.markdown(
                                f"**[{s['account']} 매도 추천] {s['name']} (`{s['code']}`)** · "
                                f"수익률 `{s['return_pct']:+.2f}%`"
                            )
                            st.write(
                                f"- **진입 평단가:** `{format_price(s['entry_price'], s['market'])}` | "
                                f"**손절가(-8%):** `{format_price(s['stop_loss_price'], s['market'])}`\n"
                                f"- **현재가:** `{format_price(s['current_price'], s['market'])}` "
                                f"(예상 청산가 `{format_price(s['rec_exit_price'], s['market'])}`)"
                            )
                            st.error(f"**매도 선정 사유:** {s['sell_reason']}")

                # 2. 계좌별 확정 신규 매수 추천
                st.subheader(f"🟢 2순위: 계좌별 확정 신규 매수 추천 (1종목당 계좌자산의 {slot_pct_disp}%)")
                account_meta = [
                    ("일반계좌", "KOSPI · KOSDAQ 시총 3,000억↑ (종가 확정 구간: 평일 14:50~15:25)"),
                    ("연금계좌", f"{ETF_UNIVERSE_FILE} 등록·활성화 ETF 전용 (LP 호가 안정 구간: 평일 14:50~15:19)"),
                    ("미국계좌", "S&P500 · 나스닥100 (미국 장 마감 확정 후, 다음 개장 시가 · 단가는 달러)"),
                    ("업비트계좌", "업비트 KRW 마켓 주요 코인 (일봉 마감 확정 구간: 매일 08:30~08:58)"),
                ]
                for acc_name, acc_guide in account_meta:
                    recs = result["buy_recs"][acc_name]
                    st.markdown(f"#### 📌 {acc_name} 확정 매수 추천 ({len(recs)}종목)")
                    st.caption(acc_guide)

                    if not recs:
                        st.write(f"현재 확정된 {acc_name} 신규 매수 신호가 없습니다.")
                        continue

                    for rank, r in enumerate(recs, start=1):
                        with st.container(border=True):
                            st.markdown(
                                f"**{rank}. [{acc_name} 확정 매수] {r['name']} (`{r['code']}` | {r['market']})** · "
                                f"{mom_bars_disp}{bar_u_disp} 모멘텀 `{r['mom_pct']:+.2f}%`"
                            )
                            st.write(
                                f"- **현재 기준가:** `{format_price(r['close'], r['market'])}` | "
                                f"**매수 상한가:** `{format_price(r['limit_rec_price'], r['market'])}`\n"
                                f"- **손절가(-8%):** `{format_price(r['stop_loss_price'], r['market'])}` "
                                f"(1차 PSAR 지지선: {format_price(r['psar'], r['market'])})"
                            )
                            st.info(f"**매수 선정 사유:** {r['buy_reason']}")

                # 3. 장중 미확정 예비 포착 후보 (거짓 돌파 필터로 보류된 장중 진행형 종목)
                prelim_all = result.get("prelim_recs", {})
                total_prelim = sum(len(v) for v in prelim_all.values())
                if total_prelim > 0:
                    with st.expander(f"⏳ 장중 미확정 예비 포착 후보 ({total_prelim}종목) — 종가 확정 시간대 전까지 알림 보류", expanded=result.get("is_manual_scan", False)):
                        st.caption("현재 시점 기준 검색식 조건을 만족하고 있으나, 일봉 마감 전 거짓 돌파 방지를 위해 매수 알림이 보류된 종목입니다.")
                        for acc_name in ["일반계좌", "연금계좌", "업비트계좌", "미국계좌"]:
                            for r in prelim_all.get(acc_name, []):
                                st.write(
                                    f"- **[{acc_name} 예비] {r['name']} (`{r['code']}`)** | "
                                    f"현재가: `{format_price(r['close'], r['market'])}` | "
                                    f"모멘텀: `{r['mom_pct']:+.2f}%` | {r['buy_reason']}"
                                )

                # 4. 보유 유지(HOLD) 현황
                if result["keep_list"]:
                    st.subheader(f"🔵 보유 유지(HOLD) 현황 ({len(result['keep_list'])}종목)")
                    for k in result["keep_list"]:
                        st.write(
                            f"- **[{k['account']}] {k['name']} (`{k['code']}`)** | "
                            f"진입 평단가: `{format_price(k['entry_price'], k['market'])}` | "
                            f"손절가: `{format_price(k['stop_loss_price'], k['market'])}` | "
                            f"현재가: `{format_price(k['current_price'], k['market'])}` (`{k['return_pct']:+.2f}%`)"
                        )

        scanner_fragment()

    # --------------------------------------------------------------------------
    # [탭 2] 1단계 계좌잔고 캡쳐 Gemini AI 스캔 -> 2단계 확인 및 수정 -> 일괄 등록
    # --------------------------------------------------------------------------
    with tab_holdings:
        @st.fragment
        def holdings_manager_fragment():
            st.subheader("💼 계좌잔고 캡쳐 스캔 & 보유종목 등록")
            st.caption("1단계로 계좌잔고 캡쳐화면을 올려 Gemini AI로 정밀 추출하고, 2단계에서 확인·수정하여 등록하세요.")

            with st.container(border=True):
                st.markdown("#### 📸 1단계: 계좌잔고 캡쳐화면 Gemini AI 자동 스캔")

                active_gemini_key = get_gemini_api_key()
                if not active_gemini_key:
                    st.info("🔑 [Google AI Studio](https://aistudio.google.com/apikey)에서 발급받은 무료 Gemini API Key를 입력하면 캡쳐화면이 자동 스캔됩니다.")
                    entered_key = st.text_input(
                        "Gemini API Key 입력",
                        type="password",
                        placeholder="AIzaSy...",
                        key="inline_gemini_key_input",
                    )
                    if entered_key.strip():
                        st.session_state["ui_gemini_api_key"] = entered_key.strip()
                        st.rerun()

                uploaded_img = st.file_uploader(
                    "계좌잔고 캡쳐화면 업로드 (.png, .jpg, .jpeg, .webp)",
                    type=["png", "jpg", "jpeg", "webp"],
                    key="balance_screenshot_uploader",
                )

                if uploaded_img is not None:
                    active_gemini_key = get_gemini_api_key()
                    file_sig = f"{uploaded_img.name}_{uploaded_img.size}_{active_gemini_key[:8]}"
                    img_bytes = uploaded_img.getvalue()

                    col_re1, col_re2 = st.columns([3, 1])
                    with col_re2:
                        rescan_clicked = st.button("🔄 다시 추출", use_container_width=True)

                    if active_gemini_key and (st.session_state.get("last_gemini_file_sig") != file_sig or rescan_clicked):
                        with st.spinner("✨ Gemini AI가 계좌잔고 이미지에서 종목·평단가·수량을 정밀 추출하는 중..."):
                            parsed_df, err_msg = extract_holdings_with_gemini(img_bytes, active_gemini_key)
                            st.session_state["ocr_draft_df"] = parsed_df
                            st.session_state["last_gemini_file_sig"] = file_sig
                            st.session_state["last_gemini_count"] = len(parsed_df)
                            st.session_state["last_gemini_error"] = err_msg

                    with col_re1:
                        if not active_gemini_key:
                            st.warning("⚠️ 상단에 Gemini API Key를 먼저 입력해 주세요.")
                        elif st.session_state.get("last_gemini_error"):
                            st.error(f"❌ {st.session_state['last_gemini_error']}")
                        else:
                            ext_cnt = st.session_state.get("last_gemini_count", 0)
                            if ext_cnt > 0:
                                st.success(
                                    f"✅ Gemini 스캔 성공! 이미지에서 총 **{ext_cnt}개**의 보유 종목(평단가 및 수량)을 정확히 추출했습니다."
                                )
                            else:
                                st.warning(
                                    "⚠️ 이미지에서 보유 종목을 찾지 못했습니다. 잔고 내역이 보이는 캡쳐로 다시 올리거나 아래 표에서 직접 추가해 주세요."
                                )

                    with st.expander("🖼️ 업로드한 캡쳐 이미지 미리보기", expanded=False):
                        st.image(img_bytes, width=260)

            with st.container(border=True):
                st.markdown("#### 🔍 2단계: 추출 결과 확인 및 수정")
                st.caption("💡 Gemini가 추출한 정보가 정확한지 확인하시고, 수정할 항목이 있으면 표에서 직접 클릭하여 고치세요.")

                edited_df = st.data_editor(
                    st.session_state["ocr_draft_df"],
                    num_rows="dynamic",
                    use_container_width=True,
                    hide_index=True,
                    key="holdings_review_editor",
                    column_config={
                        "선택": st.column_config.CheckboxColumn(
                            "선택",
                            help="일괄 등록할 종목을 선택하세요.",
                            default=True,
                            width="small",
                        ),
                        "계좌 구분": st.column_config.SelectboxColumn(
                            "계좌 구분",
                            options=["일반계좌", "연금계좌", "업비트계좌", "미국계좌"],
                            default="일반계좌",
                            required=True,
                        ),
                        "종목코드": st.column_config.TextColumn(
                            "종목코드",
                            help="예: 005930, 360750, KRW-BTC",
                        ),
                        "종목명": st.column_config.TextColumn(
                            "종목명",
                            help="예: 삼성전자, TIGER 미국S&P500, 비트코인",
                        ),
                        "진입 평단가 (원)": st.column_config.NumberColumn(
                            "진입 평단가 (원)",
                            min_value=0.0,
                            format="%,.2f",
                        ),
                        "보유 수량": st.column_config.NumberColumn(
                            "보유 수량",
                            min_value=0.0,
                            format="%,.4f",
                        ),
                        "손절가 (-8%)": st.column_config.TextColumn(
                            "손절가 (-8%)",
                            disabled=True,
                            help="최종 등록 시 진입 평단가 기준 -8% 손절가가 자동 반영됩니다.",
                        ),
                    },
                )

                normalized_df = normalize_edited_holdings_df(edited_df)
                selected_rows = normalized_df[normalized_df["선택"] == True] if not normalized_df.empty else normalized_df
                selected_count = len(selected_rows)

                st.caption("🇺🇸 미국계좌: 종목코드에 티커(예: AAPL), 평단가는 달러, 매수일은 미국 현지 날짜로 입력하세요.")
                buy_date = st.date_input("새로 등록하는 종목의 실제 매수일", value=get_kst_now().date())
                col_add_btn, col_gap, col_save_btn = st.columns([1.3, 1.0, 2.7])
                with col_add_btn:
                    if st.button("➕ 종목 추가", use_container_width=True):
                        new_row = pd.DataFrame([{
                            "선택": True,
                            "계좌 구분": "일반계좌",
                            "종목코드": "",
                            "종목명": "",
                            "진입 평단가 (원)": 0.0,
                            "보유 수량": 0.0,
                            "손절가 (-8%)": "0원",
                        }])
                        st.session_state["ocr_draft_df"] = pd.concat(
                            [normalized_df, new_row], ignore_index=True
                        )
                        st.rerun()

                with col_save_btn:
                    if st.button(
                        f"💾 확인 완료 - 보유 종목 최종 일괄 등록 ({selected_count}건)",
                        type="primary",
                        use_container_width=True,
                    ):
                        st.session_state["ocr_draft_df"] = normalized_df
                        if selected_count == 0:
                            st.error("등록할 종목을 1개 이상 선택해 주세요.")
                        else:
                            valid_added = []
                            invalid_msgs = []
                            for _, r in selected_rows.iterrows():
                                acc_v = r["계좌 구분"]
                                code_v = str(r["종목코드"]).strip().upper()
                                name_v = str(r["종목명"]).strip()
                                px_v = float(r["진입 평단가 (원)"])
                                qty_v = float(r["보유 수량"])

                                if not code_v and not name_v:
                                    invalid_msgs.append("종목코드 또는 종목명이 비어 있는 행이 있습니다.")
                                    continue
                                if px_v <= 0:
                                    invalid_msgs.append(f"[{name_v or code_v}] 진입 평단가를 0원보다 크게 입력해 주세요.")
                                    continue

                                if not code_v:
                                    code_v = name_v
                                if not name_v:
                                    name_v = code_v

                                mkt_v = account_market(acc_v)
                                valid_added.append({
                                    "account": acc_v,
                                    "market": mkt_v,
                                    "code": code_v,
                                    "name": name_v,
                                    "entry_date": buy_date.strftime("%Y-%m-%d"),
                                    "entry_price": px_v,
                                    "peak_price": px_v,
                                    "quantity": qty_v,
                                })

                            if invalid_msgs:
                                for msg in invalid_msgs:
                                    st.error(msg)
                            elif valid_added:
                                updated_holdings = list(st.session_state["holdings"])
                                for item in valid_added:
                                    for old in updated_holdings:  # 기존 보유분은 원래 매수일 유지
                                        if old["code"] == item["code"] and old["account"] == item["account"]:
                                            item["entry_date"] = old.get("entry_date", item["entry_date"])
                                    updated_holdings = [
                                        h for h in updated_holdings
                                        if not (h["code"] == item["code"] and h["account"] == item["account"])
                                    ]
                                    updated_holdings.append(item)

                                st.session_state["holdings"] = updated_holdings
                                save_json_file(HOLDINGS_FILE, updated_holdings)
                                st.success(f"✅ 총 {len(valid_added)}개 보유 종목이 최종 등록되었습니다!")

            st.markdown(f"#### 📋 현재 등록된 보유 종목 현황 ({len(st.session_state['holdings'])}종목)")
            if not st.session_state["holdings"]:
                st.info("현재 등록된 보유 종목이 없습니다. 위 1·2단계를 통해 잔고를 등록해 주세요.")
            else:
                holdings_list = st.session_state["holdings"]
                for start_i in range(0, len(holdings_list), 4):
                    cols = st.columns(4)
                    for offset in range(4):
                        idx_h = start_i + offset
                        if idx_h >= len(holdings_list):
                            break
                        h = holdings_list[idx_h]
                        ep = float(h["entry_price"])
                        qty = float(h.get("quantity", 0))
                        mkt = h.get("market", account_market(h["account"]))
                        ep_disp = format_price(ep, mkt)
                        qty_disp = format_qty(qty)

                        with cols[offset]:
                            with st.container(border=True):
                                st.markdown(f"**{h['name']}**")
                                st.caption(f"{ep_disp}, {qty_disp}")

                with st.expander("🗑️ 보유 종목 개별 삭제 및 백업 · 복원 관리", expanded=False):
                    for idx_h, h in enumerate(st.session_state["holdings"]):
                        ep = float(h["entry_price"])
                        sl = ep * (1.0 + HARD_STOP_LOSS_PCT)
                        c_info, c_del = st.columns([4, 1])
                        with c_info:
                            st.write(
                                f"**[{h['account']}] {h['name']} (`{h['code']}`)** | "
                                f"평단가: `{ep:,.2f}원` | 손절가(-8%): `{sl:,.2f}원` | 수량: `{format_qty(h.get('quantity', 0))}`"
                            )
                        with c_del:
                            if st.button("삭제", key=f"del_registered_{idx_h}_{h['code']}"):
                                st.session_state["holdings"].pop(idx_h)
                                save_json_file(HOLDINGS_FILE, st.session_state["holdings"])
                                st.rerun()

                    st.divider()
                    b1, b2 = st.columns(2)
                    with b1:
                        st.download_button(
                            label="⬇️ 보유목록 백업 (holdings.json)",
                            data=json.dumps(st.session_state["holdings"], ensure_ascii=False, indent=2),
                            file_name="holdings.json",
                            mime="application/json",
                            use_container_width=True,
                        )
                    with b2:
                        up_file = st.file_uploader("⬆️ 백업 복원", type=["json"], label_visibility="collapsed")
                        if up_file is not None:
                            try:
                                loaded = json.load(up_file)
                                if isinstance(loaded, list):
                                    st.session_state["holdings"] = loaded
                                    save_json_file(HOLDINGS_FILE, loaded)
                                    st.success("복원 완료!")
                                    st.rerun()
                            except Exception:
                                st.error("올바른 JSON 파일이 아닙니다.")

        holdings_manager_fragment()

    with tab_etf:
        st.subheader(f"📋 검색 대상 ETF 목록 관리 (`{ETF_UNIVERSE_FILE}`)")
        st.caption("여기에 등록되고 enabled=`Y` 인 ETF만 모든 매매주기에서 스캔합니다. 종목명 칸을 비우면 네이버 목록에서 자동 보충됩니다.")
        ver = st.session_state.setdefault("etf_ver", 0)  # 저장·업로드 후 편집기·업로더 초기화용
        raw_etf_df = load_etf_universe_raw_df()
        active_cnt = int((raw_etf_df["enabled"] == "Y").sum())
        st.info(f"현재 등록: 총 **{len(raw_etf_df)}종** · 스캔 활성(`Y`): **{active_cnt}종**")
        if raw_etf_df.empty:
            st.warning(f"`{ETF_UNIVERSE_FILE}` 파일이 없거나 비어 있습니다. 아래 표에 행을 추가하거나 CSV를 업로드하세요.")

        edited_etf_df = st.data_editor(
            raw_etf_df,
            num_rows="dynamic",
            use_container_width=True,
            key=f"etf_universe_editor_{ver}",
            column_config={
                "code": st.column_config.TextColumn("종목코드(6자리)", required=True),
                "name": st.column_config.TextColumn("종목명(선택)"),
                "region": st.column_config.SelectboxColumn("지역", options=["국내", "미국", "글로벌", "현물", "기타"], default="국내"),
                "theme": st.column_config.TextColumn("테마(동시성 그룹)"),
                "role": st.column_config.SelectboxColumn("역할", options=["theme", "core", "defense"], default="theme"),
                "enabled": st.column_config.SelectboxColumn("활성", options=["Y", "N"], default="Y"),
                "note": st.column_config.TextColumn("메모"),
            },
        )
        c_e1, c_e2 = st.columns(2)
        with c_e1:
            if st.button("💾 ETF 목록 저장", type="primary", use_container_width=True):
                save_etf_universe_raw_df(edited_etf_df)
                st.session_state["etf_ver"] = ver + 1
                st.rerun()
        with c_e2:
            st.download_button(
                "⬇️ etf_universe.csv 다운로드",
                data=raw_etf_df.to_csv(index=False).encode("utf-8-sig"),
                file_name=ETF_UNIVERSE_FILE,
                mime="text/csv",
                use_container_width=True,
            )
        up_csv = st.file_uploader("⬆️ CSV 파일 업로드 교체", type=["csv"], key=f"etf_upload_{ver}")
        if up_csv is not None:
            try:
                try:
                    new_df = pd.read_csv(up_csv, dtype=str, encoding="utf-8-sig")
                except UnicodeDecodeError:
                    up_csv.seek(0)
                    new_df = pd.read_csv(up_csv, dtype=str, encoding="cp949")
                if "code" not in new_df.columns or not normalize_etf_rows(new_df.to_dict("records")):
                    st.error("`code` 열과 유효한 종목코드가 있어야 합니다. 기존 목록은 유지됩니다.")
                else:
                    save_etf_universe_raw_df(new_df)
                    st.session_state["etf_ver"] = ver + 1
                    st.rerun()
            except Exception as exc:
                st.error(f"CSV 읽기 실패: {exc}")


# ==============================================================================
# 10. 실행 진입점 (Streamlit 웹앱 기본 / CLI 스케줄 실행 겸용)
# ==============================================================================
if __name__ == "__main__":
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--cli", action="store_true")
    parser.add_argument("--cycle", type=str, default=DEFAULT_CYCLE_MODE, choices=list(CYCLE_PRESETS.keys()))
    parser.add_argument("--top-n", type=int, default=DEFAULT_TOP_N_PER_ACCOUNT)
    parser.add_argument("--holdings", action="store_true")  # 보유종목만 빠르게 점검
    parser.add_argument("--us", action="store_true")  # 미국주식만 스캔
    parser.add_argument("--report", action="store_true")  # 신호가 없어도 검색 결과 요약 발송
    parser.add_argument("--elliott", action="store_true")  # 엘리엇 1-2-3파 돌파 필터 활성화
    parser.add_argument("--crypto", action="store_true")          # 업비트 코인만 스캔
    parser.add_argument("--confirmed", action="store_true")       # 마감 확정 봉 사용 (2D·W-FRI)
    parser.add_argument("--no-watch", action="store_true")        # 관심 후보 생략
    parser.add_argument("--bar-close-only", action="store_true")  # 2D/W-FRI 봉 완성일만 실행
    args, _ = parser.parse_known_args()

    if args.cli:
        now_cli = get_kst_now()
        if BACKTEST_MODE:  # 평일 09시 이후는 주식 포함, 그 외는 코인만
            crypto_only_cli = not (now_cli.weekday() < 5 and now_cli.hour >= 9)
        else:
            crypto_only_cli = not is_krx_regular_session(now_cli)
        crypto_cli = args.crypto or (crypto_only_cli and not args.us)
        if args.bar_close_only and not is_cycle_bar_close_day(
                args.cycle, now_cli, us_only=args.us, crypto_only=crypto_cli, confirmed=args.confirmed):
            print(f"봉 완성일이 아니므로 건너뜀 (주기={args.cycle})")
            raise SystemExit(0)
        holdings_cli = load_json_file(HOLDINGS_FILE, [])
        res_cli = execute_full_scan(
            holdings_cli,
            cycle_mode=args.cycle,
            top_n_per_account=args.top_n,
            use_bull_filter=True,
            intraday_hard_stop=INTRADAY_HARD_STOP,
            enforce_confirm_window=not args.confirmed,
            is_manual_scan=False,
            crypto_only=crypto_cli,
            holdings_only=args.holdings,
            us_only=args.us,
            use_elliott_filter=(args.elliott or ENABLE_ELLIOTT_FILTER),
            confirmed_close=args.confirmed,
            enable_watch=not args.no_watch,
        )
        sent, info = dispatch_telegram_if_signals(res_cli, allow_duplicate=False)
        if args.report and not sent:
            ok, err = send_telegram_text(
                f"✅ 검색 완료 [{res_cli['cycle_label']}] ({res_cli['timestamp']} KST)\n새로 알릴 신호 없음 | "
                f"조회 {res_cli['scanned_count']}종목 ({res_cli['scan_coverage_pct']}%)")
            info = info if ok else err
        print(
            f"[{res_cli['timestamp']} KST] 스캔 완료 (주기={args.cycle}, 조회율={res_cli['scan_coverage_pct']}%) | "
            f"텔레그램 발송: {sent} ({info})"
        )
    else:
        run_streamlit_app()
