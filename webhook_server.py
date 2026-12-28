import io
import os
import re
import xml.etree.ElementTree as ET
import zipfile
from collections import Counter
from datetime import datetime, timedelta, timezone

import requests
from fastapi import BackgroundTasks, FastAPI, Request

app = FastAPI()

KST = timezone(timedelta(hours=9))
TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
TELEGRAM_REPORT_CHAT_ID = os.getenv("TELEGRAM_REPORT_CHAT_ID", "").strip()
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
OPENDART_API_KEY = os.getenv("OPENDART_API_KEY", "").strip()

_CORP_MAP_CACHE: dict[str, str] = {}
# DART 자료 없음으로 대기 중인 종목 정보 (chat_id -> {"code": ..., "name": ..., "market": ...})
_PENDING_UPLOAD: dict[str, dict] = {}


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


def fetch_weekly_theme_news(code: str, name: str = "", max_fetch: int = 50) -> tuple[list[str], list[tuple[str, int]]]:
    """최근 1주일간 뉴스 제목과 가장 빈도수가 높은 핵심 테마/키워드 TOP 5 추출"""
    titles = []
    cutoff_dt = datetime.now(KST) - timedelta(days=7)
    try:
        url = f"https://m.stock.naver.com/api/news/stock/{code}?pageSize={max_fetch}&page=1"
        r = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=6)
        if r.status_code == 200:
            for item in r.json():
                for art in item.get("items", []):
                    dt_str = str(art.get("datetime", "")).strip()  # YYYYMMDDHHMMSS
                    if len(dt_str) >= 8 and dt_str[:8].isdigit():
                        try:
                            art_dt = datetime.strptime(dt_str[:8], "%Y%m%d").replace(tzinfo=KST)
                            if art_dt < cutoff_dt:
                                continue
                        except Exception:
                            pass
                    t = art.get("title", "").replace("&quot;", '"').replace("&amp;", "&").strip()
                    if t:
                        titles.append(t)
    except Exception:
        pass

    # 불용어 제거 후 빈도수 TOP 5 키워드(테마) 추출
    stopwords = {
        "오늘", "내일", "이번", "지난", "올해", "내년", "최근", "현재", "전망", "발표",
        "기자", "뉴스", "속보", "특징주", "주식", "주가", "증시", "상승", "하락", "급등",
        "급락", "강세", "약세", "마감", "장중", "국내", "미국", "중국", "한국", "시장",
        "투자", "매수", "매도", "목표가", "리포트", "분석", "관련", "대비", "최대", "최고",
        "record", "stock", "news",
    }
    if name:
        stopwords.add(name)

    words = []
    for t in titles:
        tokens = re.findall(r"[가-힣A-Za-z0-9]{2,}", t)
        for w in tokens:
            if w in stopwords or w.isdigit():
                continue
            words.append(w)

    top_themes = Counter(words).most_common(5)
    return titles[:10], top_themes


def fetch_dart_1y_context(stock_code: str) -> dict:
    ctx = {"regular_reports": [], "overhang_disclosures": [], "order_disclosures": [], "financial_summary": []}
    corp_code = get_dart_corp_code_map().get(stock_code, "")
    if not corp_code:
        return ctx

    end_dt = datetime.now(KST)
    bgn_s = (end_dt - timedelta(days=365)).strftime("%Y%m%d")
    end_s = end_dt.strftime("%Y%m%d")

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

    # 거래소공시(I)에서 수주/단일판매ㆍ공급계약체결 공시 조회
    try:
        r_i = requests.get(
            "https://opendart.fss.or.kr/api/list.json",
            params={
                "crtfc_key": OPENDART_API_KEY,
                "corp_code": corp_code,
                "bgn_de": bgn_s,
                "end_de": end_s,
                "pblntf_ty": "I",
                "page_count": 30,
            },
            timeout=10,
        ).json()
        for row in r_i.get("list", []):
            nm = str(row.get("report_nm", ""))
            if "공급계약" in nm or "단일판매" in nm or "수주" in nm:
                ctx["order_disclosures"].append(f"{nm} ({row.get('rcept_dt', '')})")
    except Exception:
        pass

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

    # 전체 재무제표(CF: 현금흐름표)에서 FCF 워터폴용 세부 계정 추가 조회
    cf_keywords = ("감가상각비", "무형자산상각비", "유형자산의 취득", "무형자산의 취득", "매출채권", "재고자산")
    for bsns_year in (str(end_dt.year - 1), str(end_dt.year - 2)):
        try:
            r_all = requests.get(
                "https://opendart.fss.or.kr/api/fnlttSinglAcntAll.json",
                params={
                    "crtfc_key": OPENDART_API_KEY,
                    "corp_code": corp_code,
                    "bsns_year": bsns_year,
                    "reprt_code": "11011",
                    "fs_div": "CFS",
                },
                timeout=12,
            ).json()
            if r_all.get("status") == "000" and r_all.get("list"):
                for row in r_all["list"]:
                    if row.get("sj_div") != "CF":
                        continue
                    acct = str(row.get("account_nm", "")).strip()
                    if any(kw in acct for kw in cf_keywords):
                        ctx["financial_summary"].append(
                            f"[{bsns_year}/CF] {acct}: 당기 {row.get('thstrm_amount', '-')}원 / 전기 {row.get('frmtrm_amount', '-')}원"
                        )
                break
        except Exception:
            continue

    return ctx


def send_telegram_text(chat_id: str, text_msg: str, header: str = ""):
    url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendMessage"
    max_len = 3600  # 헤더 길이를 고려해 여유 있게 분할
    chunks = [text_msg[i : i + max_len] for i in range(0, len(text_msg), max_len)] or [text_msg]
    total = len(chunks)

    for idx, chunk in enumerate(chunks, start=1):
        prefix = ""
        if header:
            part_txt = f" ({idx}/{total})" if total > 1 else ""
            prefix = f"📌 {header}{part_txt}\n{'─' * 18}\n"
        requests.post(url, json={"chat_id": chat_id, "text": prefix + chunk}, timeout=10)


def _call_gemini_report(prompt: str) -> str:
    last_err = ""
    # 에러 메시지가 안내한 최신 모델(gemini-3.8-flash)로 교체
    for model_name in ("gemini-3.8-flash",):
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_name}:generateContent?key={GEMINI_API_KEY}"
        try:
            resp = requests.post(
                url,
                json={"contents": [{"parts": [{"text": prompt}]}], "generationConfig": {"temperature": 0.1}},
                timeout=(10, 120),
            )
            if resp.status_code == 200:
                cands = resp.json().get("candidates", [])
                if cands:
                    return cands[0]["content"]["parts"][0]["text"].strip()
            else:
                last_err = f"[{model_name}] HTTP {resp.status_code}: {resp.text[:200]}"
                print(last_err)
        except Exception as e:
            last_err = f"[{model_name}] Error: {e}"
            print(last_err)
            continue
    return f"⚠️ 리포트 생성 실패 원인:\n{last_err}"


def _build_5step_prompt(name: str, code: str, reg_txt: str, fin_txt: str, oh_txt: str, news_txt: str, theme_txt: str, extra_doc_txt: str = "") -> str:
    extra_block = f"\n[사용자 직접 업로드 자료]\n{extra_doc_txt[:25000]}\n" if extra_doc_txt else ""
    return f"""
# 역할
당신은 글로벌 매크로 및 이벤트 드리븐(Event-Driven) 전략을 구사하는 '헤지펀드 트레이딩 데스크 애널리스트'입니다.

# 분석 목적
알림봇에 포착된 종목이 '일시적 잡음(Noise/테마)'인지, 아니면 '추세적 상승의 초입(Signal/실적·구조적 변화)'인지 1분 안에 판별하여 실행 가능한(Actionable) 인사이트를 도출합니다.

# 답변 원칙 (반드시 준수)
1. 장황한 기업 소개는 생략하고, '지금 이 순간의 변화(Delta)'에만 집중하세요.
2. 모든 판단의 근거는 아래 제공된 공시, 뉴스, 보고서 내 팩트와 수치로만 제시하고, 근거가 부족한 부분은 반드시 "추가 확인 필요"로 명시하세요.
3. 애매한 중립 의견 대신 [추적 매수 / 관망 / 패스(제외)] 중 하나로 명확한 1차 결론을 내리세요.

# 분석 대상 종목: {name} ({code})
[최근 1주일간 가장 빈도수가 높은 핵심 테마/키워드 TOP 5]
{theme_txt}

[최근 1주일 주요 뉴스 제목]
{news_txt}

[최근 1년 정기보고서]
{reg_txt}

[최근 1년 재무제표 주요계정]
{fin_txt}

[최근 1년 오버행·희석 공시(CB/BW/EB/유상증자 등)]
{oh_txt}

{extra_block}

# [알림봇 포착 종목 전용] 고속 검증 리포트 (1~3단계 순서대로 작성)

## [실전 1단계] 알림 트리거 & 재료의 질 검증
1. 트리거 요약: 지금 시장이 반응하는 핵심 이벤트(수주, 실적 서프라이즈, 신기술, 정책, M&A 등)를 한 줄로 요약해 주세요.
2. 재료의 크기(정량화): 이 이벤트가 기업의 최근 연간 매출액 또는 영업이익 대비 몇 % 규모인지 계산해 주세요. (단순 MOU나 금액 미공개 계약은 '실효성 낮음'으로 경고)
3. 일회성 vs 지속성: 이 호재가 단발성(일회성 수익/테마)인지, 향후 2~4분기 이상 실적을 우상향시킬 구조적 변화인지 판별하고 근거를 대세요.
4. 선반영 여부: 이미 시장에 알려진 뉴스(재료 소멸)인지, 아니면 시장의 예상치를 뛰어넘는 서프라이즈인지 평가해 주세요.

## [실전 2단계] 3가지 핵심 리스크 & '가짜 돌파' 필터링
추격 매수 시 물릴 수 있는 함정(Trap)을 냉정하게 찾아내어 **마크다운 표(Table)**로 정리해 주세요.
(필수 점검 항목:
1. 오버행 및 희석 리스크: 미상환 CB/BW, 유상증자 예정, 대주주/기관의 보호예수 해제 물량 존재 여부
2. 펀더멘털 괴리: 주가/기대감만 앞서가고 영업이익률(OPM)이나 영업현금흐름(OCF)이 악화되고 있는지 여부
3. 섹터 동조화 여부: 독자적 호재인지, 섹터 대장주를 따라 움직이는 후발주(키맞추기)인지 여부
4. 뉴스의 신뢰도: 확정된 공시/실적 수치인지, '추진 중/검토 중/전망' 같은 불확실한 보도인지 여부)

## [실전 3단계] 1장짜리 '트레이딩 의사결정 카드'
30초 안에 의사결정을 내릴 수 있도록 아래 양식으로 압축해 출력해 주세요.
- 최종 판정: [추적 매수 / 눌림목 대기 / 관망 / 패스] (택 1 및 이유 1줄)
- 핵심 상승 논리(Thesis): 지금 이 종목을 사야 하는 가장 강력한 이유 1가지
- 상승 모멘텀 유효 기간: [단기(1~5일) / 스윙(2~6주) / 중기(1~2분기 이상)]
- 손절/아이디어 폐기 조건(Invalidation): 이 사실이나 숫자가 깨지면 뒤도 돌아보지 않고 매도해야 하는 기준 2가지
- 다음 체크포인트: 앞으로 다가올 가장 중요한 일정(실적 발표일, 본계약 체결 시한, 규제 발표 등)과 날짜
""".strip()



def _build_7step_deep_prompt(name: str, code: str, reg_txt: str, fin_txt: str, oh_txt: str, order_txt: str, news_txt: str, theme_txt: str, extra_doc_txt: str = "") -> str:
    extra_block = f"\n[사용자 직접 업로드 자료]\n{extra_doc_txt[:25000]}\n" if extra_doc_txt else ""
    return f"""
# 역할
당신은 기관급 바이사이드(Buy-side) 리서치 센터의 수석 애널리스트입니다.

# 분석 원칙
1. 아래 제공된 공시, 재무제표, 뉴스, 업로드 자료에 있는 팩트와 수치만 사용하세요. 자료에 없는 내용은 추측하지 말고 "제공된 자료에 해당 정보 없음(추가 확인 필요)"으로 명시하세요.
2. 비교·재무·시나리오 데이터는 반드시 마크다운 표(Table)로 깔끔하게 정리하세요.
3. 모호한 서술 대신 수치 중심(증감률 %, 금액 억 원 등)으로 간결하게 작성하세요.

# 분석 대상 종목: {name} ({code})
[최근 1주일간 가장 빈도수가 높은 핵심 테마/키워드 TOP 5]
{theme_txt}

[최근 1주일 주요 뉴스 제목]
{news_txt}

[최근 1년 정기보고서]
{reg_txt}

[최근 1년 재무제표 주요계정]
{fin_txt}

[최근 1년 오버행·희석 공시(CB/BW/EB/유상증자 등)]
{oh_txt}

[최근 1년 수주·단일판매ㆍ공급계약 체결 공시]
{order_txt}
{extra_block}

# [후속 심층 리포트] 기관급 7단계 종목 분석

## 1. 산업 밸류체인 & 경쟁사(Peer) 마진 비교
- 사업 분야 내 위치, 대표 제품, 경쟁사 대비 매출총이익률(GPM)/판관비율/영업이익률(OPM) 비교 표를 작성하세요.

## 2. 수익성 구조 & 제품·지역 믹스
- 매출액 → 매출원가 → 판관비 → 영업이익 구조 분해 (매출 1억 원당 영업이익 환산)
- 제품별·내수/수출 매출 비중을 정리하세요.

## 3. 최근 분기 실적 & 마진 변동 요인 (원가·환율·선적)
- 전분기 대비(QoQ) / 전년 동기 대비(YoY) 매출·영업이익·OPM 변화 표
- 원재료 사용액, 환율, 선적/인도 이연 등 마진 압박·개선 요인을 짚어주세요.

## 4. 잉여현금흐름(FCF) 워터폴 & 운전자본 진단
- 영업이익 → 추정세금 → NOPAT → 상각비 → CAPEX → 운전자본(매출채권·재고) → FCF 흐름을 표로 정리하세요.
- FCF 변동의 가장 큰 원인 1가지를 명시하세요.

## 5. 수주 현황 & 핵심 고객사 시나리오
- 누적 신규 수주액, 수주잔고, 주요 공급계약 공시 요약 표
- 핵심 고객사(또는 전방 산업) 확장 시 보수/기준/상향 수주 시나리오를 제시하세요.

## 6. 정책·관세·매크로 변수 점검
- 해당 산업에 영향을 주는 관세, 세액공제, 인허가, 규제 등 핵심 변수와 유불리를 판단하세요.

## 7. 다음 분기 시나리오 & 요약 표
- 보수 / 기준 / 상향 시나리오 표 (매출액, 영업이익, FCF)
""".strip()


def generate_and_send_dart_report(code: str, name: str, market: str, target_chat_id: str, extra_doc_txt: str = ""):
    if market in ("ETF", "CRYPTO") or market.startswith("US"):
        send_telegram_text(target_chat_id, f"ℹ️ {name}({code})는 국내 상장 주식이 아니므로 DART 공시 리포트 대상이 아닙니다.")
        return

    dart_ctx = fetch_dart_1y_context(code)
    has_dart = bool(dart_ctx["regular_reports"] or dart_ctx["financial_summary"] or dart_ctx["overhang_disclosures"] or dart_ctx.get("order_disclosures"))
    news_list, top_themes = fetch_weekly_theme_news(code, name=name, max_fetch=50)

    theme_txt = "\n".join(f"- {kw} ({cnt}회 언급)" for kw, cnt in top_themes) or "최근 1주일간 추출된 테마 키워드 없음"
    news_txt = "\n".join(f"- {x}" for x in news_list) or "최근 1주일 뉴스 없음"

    # DART 자료도 없고 사용자 업로드 자료도 없을 때 -> 업로드 대기 안내
    if not has_dart and not extra_doc_txt:
        _PENDING_UPLOAD[target_chat_id] = {"code": code, "name": name, "market": market}
        send_telegram_text(
            target_chat_id,
            f"⚠️ [{name} ({code})] OpenDART에서 최근 1년 공시·재무 자료를 찾지 못했습니다.\n\n"
            f"📌 현재 채팅방에 **사업보고서/IR PDF 또는 텍스트 파일**을 올려주시거나 내용을 붙여넣어 주시면,\n"
            f"최근 1주일 테마 뉴스({', '.join(kw for kw, _ in top_themes[:3]) or '없음'})와 합쳐서 1~5단계 심층 리포트를 자동 작성해 드립니다!"
        )
        return

    reg_txt = "\n".join(f"- {x}" for x in dart_ctx["regular_reports"]) or "최근 1년 정기보고서 없음"
    oh_txt = "\n".join(f"- {x}" for x in dart_ctx["overhang_disclosures"]) or "최근 1년 CB/BW/EB/유상증자 등 주요사항보고서 없음"
    fin_txt = "\n".join(f"- {x}" for x in dart_ctx["financial_summary"]) or "재무제표 주요계정 없음"
    order_txt = "\n".join(f"- {x}" for x in dart_ctx.get("order_disclosures", [])) or "최근 1년 공급계약 공시 없음"

    # 1차: 기존 알림봇 전용 고속 필터 리포트 (1~3단계 트레이딩 의사결정 카드)
    fast_prompt = _build_5step_prompt(name, code, reg_txt, fin_txt, oh_txt, news_txt, theme_txt, extra_doc_txt)
    fast_report = _call_gemini_report(fast_prompt)

    if fast_report:
        send_telegram_text(
            target_chat_id,
            fast_report,
            header=f"{name} ({code}) 1차 고속 필터 리포트",
        )
    else:
        send_telegram_text(target_chat_id, f"⚠️ {name}({code}) 1차 리포트 생성에 실패했습니다. 잠시 후 다시 시도해 주세요.")
        return

    # 2차(후속): 예시 리포트 스타일 기관급 7단계 심층 분석 리포트
    deep_prompt = _build_7step_deep_prompt(name, code, reg_txt, fin_txt, oh_txt, order_txt, news_txt, theme_txt, extra_doc_txt)
    deep_report = _call_gemini_report(deep_prompt)

    if deep_report:
        send_telegram_text(
            target_chat_id,
            deep_report,
            header=f"{name} ({code}) 후속 7단계 심층 리포트",
        )


def _extract_text_from_telegram_file(file_id: str, file_name: str) -> str:
    """텔레그램에 업로드된 PDF/TXT 파일에서 텍스트 추출"""
    meta = requests.get(
        f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/getFile",
        params={"file_id": file_id},
        timeout=10,
    ).json()
    file_path = meta.get("result", {}).get("file_path", "")
    if not file_path:
        return ""
    file_bytes = requests.get(
        f"https://api.telegram.org/file/bot{TELEGRAM_BOT_TOKEN}/{file_path}",
        timeout=30,
    ).content

    if file_name.lower().endswith(".pdf"):
        try:
            from pypdf import PdfReader
            reader = PdfReader(io.BytesIO(file_bytes))
            return "\n".join(page.extract_text() or "" for page in reader.pages[:25])
        except Exception:
            return ""
    return file_bytes.decode("utf-8", errors="ignore")


@app.get("/")
def health_check():
    return {"status": "ok"}


@app.post("/webhook")
async def telegram_webhook(request: Request, background_tasks: BackgroundTasks):
    data = await request.json()

    # 1) 인라인 버튼 클릭 처리
    cb = data.get("callback_query")
    if cb:
        cb_data = cb.get("data", "")
        if not cb_data.startswith("DART|"):
            return {"ok": True}

        parts = cb_data.split("|")
        code = parts[1] if len(parts) > 1 else ""
        market = parts[2] if len(parts) > 2 else "KOSPI"
        name = parts[3] if len(parts) > 3 else code

        requests.post(
            f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/answerCallbackQuery",
            json={"callback_query_id": cb["id"], "text": f"📑 {name}({code}) 심층 리포트 생성 중..."},
            timeout=5,
        )
        target_chat = TELEGRAM_REPORT_CHAT_ID or str(cb["message"]["chat"]["id"])
        background_tasks.add_task(generate_and_send_dart_report, code, name, market, target_chat)
        return {"ok": True}

    # 2) 사용자가 직접 업로드한 파일 또는 텍스트 처리 (DART 자료 없을 때 보완)
    msg = data.get("message")
    if msg:
        chat_id = str(msg["chat"]["id"])
        pending = _PENDING_UPLOAD.get(chat_id)
        if not pending:
            return {"ok": True}

        extra_txt = ""
        if "document" in msg:
            doc = msg["document"]
            send_telegram_text(chat_id, f"📥 '{doc.get('file_name', '파일')}' 확인 중입니다. 곧 리포트를 작성해 드릴게요...")
            extra_txt = _extract_text_from_telegram_file(doc["file_id"], doc.get("file_name", ""))
        elif "text" in msg and len(msg["text"]) > 50:
            extra_txt = msg["text"]

        if extra_txt.strip():
            _PENDING_UPLOAD.pop(chat_id, None)
            background_tasks.add_task(
                generate_and_send_dart_report,
                pending["code"],
                pending["name"],
                pending["market"],
                chat_id,
                extra_txt,
            )

    return {"ok": True}
