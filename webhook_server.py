import io
import json
import os
import xml.etree.ElementTree as ET
import zipfile
from datetime import datetime, timedelta, timezone

import requests
from fastapi import BackgroundTasks, FastAPI, Request

app = FastAPI()

KST = timezone(timedelta(hours=9))
TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
TELEGRAM_REPORT_CHAT_ID = os.getenv("TELEGRAM_REPORT_CHAT_ID", "").strip()
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
OPENDART_API_KEY = os.getenv("OPENDART_API_KEY", "").strip()

# 메모리 캐시 (서버 재시작 전까지 DART 고유번호 매핑 재사용)
_CORP_MAP_CACHE: dict[str, str] = {}


def get_dart_corp_code_map() -> dict[str, str]:
    global _CORP_MAP_CACHE
    if _CORP_MAP_CACHE or not OPENDART_API_KEY:
        return _CORP_MAP_CACHE

    url = f"https://opendart.fss.or.kr/api/corpCode.xml?crtfc_key={OPENDART_API_KEY}"
    resp = requests.get(url, timeout=25)
    if resp.status_code == 200 and resp.content[:2] == b"PK":
        with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
            xml_bytes = zf.read("CORPCODE.xml")
        root = ET.fromstring(xml_bytes)
        mapping = {}
        for item in root.findall("list"):
            sc = (item.findtext("stock_code") or "").strip()
            cc = (item.findtext("corp_code") or "").strip()
            if sc and cc:
                mapping[sc] = cc
        _CORP_MAP_CACHE = mapping
    return _CORP_MAP_CACHE


def fetch_latest_news_titles(code: str, max_items: int = 5) -> list[str]:
    titles = []
    try:
        url = f"https://m.stock.naver.com/api/news/stock/{code}?pageSize={max_items}&page=1"
        r = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=5)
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


def fetch_dart_1y_context(stock_code: str) -> dict:
    ctx = {"regular_reports": [], "overhang_disclosures": [], "financial_summary": []}
    corp_code = get_dart_corp_code_map().get(stock_code, "")
    if not corp_code:
        return ctx

    end_dt = datetime.now(KST)
    bgn_s = (end_dt - timedelta(days=365)).strftime("%Y%m%d")
    end_s = end_dt.strftime("%Y%m%d")

    # 1) 정기보고서 (A)
    try:
        r_a = requests.get(
            "https://opendart.fss.or.kr/api/list.json",
            params={"crtfc_key": OPENDART_API_KEY, "corp_code": corp_code, "bgn_de": bgn_s, "end_de": end_s, "pblntf_ty": "A", "page_count": 10},
            timeout=10,
        ).json()
        for row in r_a.get("list", [])[:6]:
            ctx["regular_reports"].append(f"{row.get('report_nm', '')} ({row.get('rcept_dt', '')})")
    except Exception:
        pass

    # 2) 주요사항보고서/오버행 (B)
    try:
        r_b = requests.get(
            "https://opendart.fss.or.kr/api/list.json",
            params={"crtfc_key": OPENDART_API_KEY, "corp_code": corp_code, "bgn_de": bgn_s, "end_de": end_s, "pblntf_ty": "B", "page_count": 30},
            timeout=10,
        ).json()
        keywords = ("전환사채", "신주인수권부사채", "교환사채", "유상증자", "무상증자", "주식매수선택권", "전환가액", "자기주식")
        for row in r_b.get("list", []):
            nm = str(row.get("report_nm", ""))
            if any(kw in nm for kw in keywords):
                ctx["overhang_disclosures"].append(f"{nm} ({row.get('rcept_dt', '')})")
    except Exception:
        pass

    # 3) 재무제표 주요계정
    key_accounts = ("매출액", "영업이익", "당기순이익", "영업활동현금흐름", "자산총계", "부채총계", "자본총계", "유동부채", "단기차입금")
    for bsns_year in (str(end_dt.year - 1), str(end_dt.year - 2)):
        try:
            r_fin = requests.get(
                "https://opendart.fss.or.kr/api/fnlttSinglAcnt.json",
                params={"crtfc_key": OPENDART_API_KEY, "corp_code": corp_code, "bsns_year": bsns_year, "reprt_code": "11011"},
                timeout=10,
            ).json()
            if r_fin.get("status") == "000" and r_fin.get("list"):
                seen = set()
                items = sorted(r_fin["list"], key=lambda x: 0 if x.get("fs_div") == "CFS" else 1)
                for row in items:
                    acct = str(row.get("account_nm", "")).strip()
                    if any(ka in acct for ka in key_accounts) and acct not in seen:
                        seen.add(acct)
                        ctx["financial_summary"].append(
                            f"[{bsns_year}/{row.get('fs_div', '')}] {acct}: 당기 {row.get('thstrm_amount', '-')}원 / 전기 {row.get('frmtrm_amount', '-')}원"
                        )
                if ctx["financial_summary"]:
                    break
        except Exception:
            continue

    return ctx


def send_telegram_text(chat_id: str, text_msg: str):
    url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendMessage"
    for i in range(0, len(text_msg), 3800):
        requests.post(url, json={"chat_id": chat_id, "text": text_msg[i : i + 3800]}, timeout=10)


def generate_and_send_dart_report(code: str, name: str, market: str, target_chat_id: str):
    if market in ("ETF", "CRYPTO") or market.startswith("US"):
        send_telegram_text(target_chat_id, f"ℹ️ {name}({code})는 국내 상장 주식이 아니므로 DART 공시 리포트 대상이 아닙니다.")
        return

    dart_ctx = fetch_dart_1y_context(code)
    news_list = fetch_latest_news_titles(code, max_items=5)

    reg_txt = "\n".join(f"- {x}" for x in dart_ctx["regular_reports"]) or "최근 1년 정기보고서 없음"
    oh_txt = "\n".join(f"- {x}" for x in dart_ctx["overhang_disclosures"]) or "최근 1년 CB/BW/EB/유상증자 등 주요사항보고서 없음"
    fin_txt = "\n".join(f"- {x}" for x in dart_ctx["financial_summary"]) or "재무제표 주요계정 없음"
    news_txt = "\n".join(f"- {x}" for x in news_list) or "최근 뉴스 없음"

    prompt = f"""
당신은 기관 투자자 소속 시니어 트레이딩 & 펀더멘털 애널리스트입니다.
아래 OpenDART 최근 1년 공시·재무 데이터와 뉴스만을 근거로,
텔레그램에서 빠르게 의사결정(진입 vs 패스)할 수 있는 [{name}({code}) 심층 검증 리포트]를 작성하세요.
제공된 데이터에 없는 내용은 절대 지어내지 말고 "추가 확인 필요"로 표기하세요.

[최근 1년 정기보고서]
{reg_txt}

[최근 1년 재무제표 주요계정]
{fin_txt}

[최근 1년 오버행·희석 공시(CB/BW/EB/유상증자 등)]
{oh_txt}

[최근 뉴스 제목]
{news_txt}

[출력 양식]
📑 [{name} ({code}) 심층 검증 리포트]
① 왜 지금 움직였는가 (재료의 질)
- 핵심 재료 및 등급: [실적/수주/구조적 성장 / 정책·테마 / 단순 급등·불명확] (일회성 여부 포함)

② 진짜 돈이 붙는가 (수급·지속성)
- 실적·재무 뒷받침: 당기 vs 전기 매출·영업이익·현금흐름 추이
- 오버행·지뢰 점검: CB/BW/EB/유상증자 공시 유무 및 희석 리스크

③ 진입 vs 패스 판정 (손익비·무효화 조건)
- 최종 결론: [즉시 추적 매수 / 눌림목 대기 / 패스]
- 무효화 조건: 아이디어가 즉시 깨지는 기준 1줄
- 핵심 리스크 2가지
""".strip()

    report_text = ""
    for model_name in ("gemini-2.5-flash", "gemini-2.5-pro"):
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_name}:generateContent?key={GEMINI_API_KEY}"
        try:
            resp = requests.post(
                url,
                json={"contents": [{"parts": [{"text": prompt}]}], "generationConfig": {"temperature": 0.1}},
                timeout=(10, 45),
            )
            if resp.status_code == 200:
                cands = resp.json().get("candidates", [])
                if cands:
                    report_text = cands[0]["content"]["parts"][0]["text"].strip()
                    break
        except Exception:
            continue

    if report_text:
        send_telegram_text(target_chat_id, report_text)
    else:
        send_telegram_text(target_chat_id, f"⚠️ {name}({code}) 리포트 생성에 실패했습니다. 잠시 후 다시 눌러주세요.")


@app.get("/")
def health_check():
    return {"status": "ok"}


@app.post("/webhook")
async def telegram_webhook(request: Request, background_tasks: BackgroundTasks):
    data = await request.json()
    cb = data.get("callback_query")
    if not cb:
        return {"ok": True}

    cb_data = cb.get("data", "")
    if not cb_data.startswith("DART|"):
        return {"ok": True}

    parts = cb_data.split("|")
    code = parts[1] if len(parts) > 1 else ""
    market = parts[2] if len(parts) > 2 else "KOSPI"
    name = parts[3] if len(parts) > 3 else code

    # 1) 텔레그램 버튼 스피너 즉시 해제 (1초 내 응답)
    requests.post(
        f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/answerCallbackQuery",
        json={"callback_query_id": cb["id"], "text": f"📑 {name}({code}) 심층 리포트 생성 중..."},
        timeout=5,
    )

    # 2) 리포트방으로 백그라운드 생성·전송
    target_chat = TELEGRAM_REPORT_CHAT_ID or str(cb["message"]["chat"]["id"])
    background_tasks.add_task(generate_and_send_dart_report, code, name, market, target_chat)
    return {"ok": True}