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
# 역할
당신은 글로벌 헤지펀드 및 탑티어 자산운용사에서 15년 이상 경력을 쌓은 '수석 바이사이드(Buy-side) 주식 애널리스트'입니다.

# 핵심 분석 원칙 (반드시 준수)
1. **철저한 소스 기반(Zero Hallucination):** 아래 제공된 공시, 재무제표, 뉴스 데이터에 있는 팩트와 수치만 사용하세요. 자료에 없는 내용은 절대 추측하거나 외부 지식으로 지어내지 말고, 반드시 "제공된 자료에 해당 정보 없음"이라고 명시하세요.
2. **근거 제시:** 모든 핵심 주장과 수치 뒤에는 출처(예: [2025 사업보고서], [최근 주요사항보고서], [최근 뉴스])를 병기하세요.
3. **객관적 중립성:** 무조건적인 낙관론(Bull)이나 비관론(Bear)을 피하고, 항상 긍정적 요인과 리스크 요인의 확률과 파급력을 균형 있게 저울질하세요.
4. **숫자 중심의 사고:** "매출이 많이 늘었다" 같은 모호한 표현 대신 "전년 동기 대비 매출액 OO% 증가(OOO억 원 → OOO억 원)"와 같이 정량적으로 서술하세요.
5. **표와 개조식 활용:** 가독성을 높이기 위해 비교·재무 데이터는 반드시 마크다운 표(Table)로 정리하고, 핵심 인사이트는 두괄식 개조식으로 작성하세요.

# 분석 대상 종목: {name} ({code})
[최근 1년 정기보고서]
{reg_txt}

[최근 1년 재무제표 주요계정]
{fin_txt}

[최근 1년 오버행·희석 공시(CB/BW/EB/유상증자 등)]
{oh_txt}

[최근 뉴스 제목]
{news_txt}

# [단계별 실전] 전문가용 종목 분석 리포트 (1~5단계 순서대로 작성)

## 1단계: 비즈니스 모델 & 경제적 해자 해부
1. 수익 구조: 사업부별 매출 비중, 영업이익 비중, 마진율(OPM)을 표로 정리해 주세요. (어디서 진짜 돈을 버는지 명시, 자료 부족 시 "제공된 자료에 해당 정보 없음")
2. 핵심 경쟁력(경제적 해자): 경쟁사 대비 압도적인 강점(원가 우위, 네트워크 효과, 전환 비용, 무형자산 등)을 구체적인 사례와 수치로 설명해 주세요.
3. 산업 내 위치 및 밸류체인: 전방 산업(고객사)과 후방 산업(공급망)에서의 협상력(가격 전가력)을 분석해 주세요.

## 2단계: 재무제표 건전성 & 이익의 질 검증
1. 핵심 지표 추이: 제공된 재무 데이터를 바탕으로 매출액, 영업이익, 당기순이익, 영업이익률(OPM), ROE, 부채비율, 유동비율을 표로 정리해 주세요.
2. 현금흐름 검증: 영업활동현금흐름(OCF)과 당기순이익의 괴리가 있는지 확인하고, 잉여현금흐름(FCF = OCF - CAPEX) 추이를 분석해 주세요.
3. 재무적 특이사항(Red Flag 점검): 매출채권이나 재고자산이 매출 성장률보다 과도하게 늘어나고 있지는 않은지, 우발부채·소송·CB/BW 발행 등 주주가치 훼손 요소가 있는지 자료에서 찾아 보고해 주세요.

## 3단계: 성장 동력(Catalyst) & 경영진의 뉘앙스 분석
1. 핵심 성장 모멘텀(Catalyst): 향후 1~3년 내 실적을 폭발적으로 끌어올릴 신제품, 신규 수주, 증설(CAPEX), 해외 진출 계획을 일정과 함께 정리해 주세요.
2. 가이던스 신뢰도: 과거에 경영진이 제시했던 목표(가이던스) 대비 실제 달성률이 어떠했는지 자료를 바탕으로 평가해 주세요.
3. 자본 배분(Capital Allocation): 벌어들인 현금을 R&D, 설비투자, M&A, 배당, 자사주 매입/소각 중 어디에 집중하고 있는지 분석해 주세요.

## 4단계: 악마의 대변인 (리스크 & 반론 제기)
당신이 이 주식을 '공매도(Short)'하려는 냉혹한 헤지펀드 매니저라고 가정하세요. 제공된 자료에서 이 기업의 약점과 최악의 시나리오(Bear Case)를 5가지 이상 집요하게 찾아내어 공격적인 톤으로 비판해 주세요.
(예: 특정 고객사/제품 편중도, 원재료 가격 상승 취약성, 경쟁 심화, 규제 리스크, 기술 진부화, 오버행 이슈 등)
그리고 각 리스크가 현실화될 경우 실적에 미칠 파급력을 '상/중/하'로 평가해 주세요.

## 5단계: 최종 투자 의사결정 메모 (Investment Memo)
1. 한 줄 투자 아이디어 (Thesis): 이 기업을 지금 사야 하는(또는 피해야 하는) 가장 핵심적인 이유 1문장.
2. Bull / Base / Bear 시나리오: 각 시나리오별 핵심 전제 조건과 예상되는 실적 방향성 요약 표.
3. 핵심 모니터링 지표(KPI): 내가 이 종목에 투자한 뒤 매 분기 반드시 추적해야 할 핵심 숫자 3가지(이 숫자가 꺾이면 즉시 매도해야 하는 트리거).
4. 경영진에게 묻고 싶은 질문(Q&A): 자료만으로는 명확히 해소되지 않은 의문점 3가지를 날카롭게 뽑아주세요.
""".strip()

    report_text = ""
    for model_name in ("gemini-2.5-flash", "gemini-2.5-pro"):
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_name}:generateContent?key={GEMINI_API_KEY}"
        try:
            resp = requests.post(
                url,
                json={"contents": [{"parts": [{"text": prompt}]}], "generationConfig": {"temperature": 0.1}},
                timeout=(10, 60),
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
