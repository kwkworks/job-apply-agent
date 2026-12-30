"""공고와 내 자료를 읽고, 숫자로 정해지는 조건을 코드로 거른다. LLM 을 부르지 않는다."""
import json
import re
from datetime import date
from pathlib import Path
from threading import Lock

from dotenv import load_dotenv
from langchain_core.tools import tool

HERE = Path(__file__).resolve().parent
load_dotenv(HERE / ".env")
FOLDERS = {"sample": HERE / "data" / "sample", "my": HERE / "my"}      # my 는 .gitignore 에 있다
KEYS = ["회사", "공고", "지역", "주소", "평점", "연봉", "마감"]
CONTACT = re.compile(r"[\w.+-]{1,64}@[\w-]{1,64}\.[\w.]{2,32}|01\d[- ]?\d{3,4}[- ]?\d{4}|\d{6}-[1-4]\d{6}")


def hide(text: str) -> str:
    """이메일, 휴대폰, 주민등록번호는 모델에게 보내기 전에 가린다."""
    return CONTACT.sub("○○", text)


def squash(s: str) -> str:
    return re.sub(r"\s+", "", s)


class Box:
    """한 번 실행에 쓰는 자료 묶음: 조건, 내 자료, 공고"""

    def __init__(self, folder: str, ids: list[str] | None = None):
        root = FOLDERS[folder]
        self.cond = json.loads((root / "conditions.json").read_text(encoding="utf-8"))
        self.profile = {p.stem: hide(p.read_text(encoding="utf-8")) for p in sorted((root / "profile").glob("*.md"))}
        self.posts = {p.stem: parse(p.read_text(encoding="utf-8")) for p in sorted((root / "postings").glob("*.md"))
                      if not ids or p.stem in ids}

    def questions(self, pid: str) -> list[dict]:
        """지원서 문항과 글자 수 제한. 공고에 문항이 없으면 기본 두 개를 쓴다."""
        part = self.posts[pid]["body"].partition("## 지원서 문항")[2]
        out = []
        for m in re.finditer(r"^\s*(\d+)\.\s*(.+?)(?:\s*\((\d[\d,]*)자[^)]*\))?\s*$", part, re.M):
            out.append({"no": int(m[1]), "text": m[2], "limit": int((m[3] or "500").replace(",", ""))})
        return out or [{"no": 1, "text": "지원 동기", "limit": 500}, {"no": 2, "text": "직무 관련 경험", "limit": 500}]


def parse(text: str) -> dict:
    head, _, body = text.partition("\n---")
    meta = dict.fromkeys(KEYS, "")
    for line in head.splitlines():
        k, sep, v = line.partition(":")
        if sep and k.strip() in KEYS:
            meta[k.strip()] = v.strip()
    return {**meta, "body": hide(body.strip())}


def gate(post: dict, cond: dict) -> tuple[list[str], list[str]]:
    """(제외 이유, 확인이 필요한 점). 값이 없으면 떨어뜨리지 않고 확인할 점으로 남긴다."""
    out, ask = [], []
    place = f"{post['지역']} {post['주소']}"
    if not place.strip():
        ask.append("지역 미확인")
    elif not any(g in place for g in cond["지역 순위"]):
        out.append(f"원하는 지역이 아님 ({post['지역']})")
    for g in cond["제외 지역"]:
        if g in place:
            out.append(f"제외한 지역 ({g})")
    try:
        if float(post["평점"]) < cond["평점 하한"]:
            out.append(f"평점 {post['평점']} (기준 {cond['평점 하한']})")
    except ValueError:
        ask.append("평점 미확인")
    pay = [int(n.replace(",", "")) for n in re.findall(r"\d[\d,]*", post["연봉"])]
    if not pay:
        ask.append("연봉 미확인")
    elif max(pay) < cond["연봉 하한(만원)"]:
        out.append(f"연봉 상한 {max(pay):,}만원 (기준 {cond['연봉 하한(만원)']:,}만원)")
    try:
        if date.fromisoformat(post["마감"]) < date.fromisoformat(cond["기준일"] or date.today().isoformat()):
            out.append(f"마감됨 ({post['마감']})")
    except ValueError:
        ask.append("마감일 미확인")
    return out, ask


def region_rank(post: dict, cond: dict) -> int:
    place = f"{post['지역']} {post['주소']}"
    return next((i for i, g in enumerate(cond["지역 순위"], 1) if g in place), len(cond["지역 순위"]) + 1)


def make_tools(box: Box, allowed: list[str], budget: int):
    """맡은 공고와 내 자료만 읽는 도구. 두 도구가 예산 하나를 함께 쓴다."""
    trace, lock = [], Lock()

    def use(name: str, arg: str, fn) -> str:
        with lock:
            if len(trace) >= budget:
                return "도구 호출을 모두 썼습니다. 지금까지 읽은 내용으로 답을 내세요."
            trace.append({"tool": name, "arg": arg, "chars": 0})
            row = trace[-1]
        text = fn()
        row["chars"] = len(text)
        return text

    @tool
    def read_posting(posting_id: str) -> str:
        """맡은 공고 하나의 전체 내용을 읽는다."""
        def fn():
            if posting_id not in allowed:
                return f"맡은 공고가 아닙니다. 읽을 수 있는 공고: {', '.join(allowed)}"
            p = box.posts[posting_id]
            return "\n".join(f"{k}: {p[k] or '없음'}" for k in KEYS) + "\n\n" + p["body"]
        return use("read_posting", posting_id, fn)

    @tool
    def read_profile(name: str) -> str:
        """지원자의 자료 하나를 읽는다. 이름은 받은 자료 목록에 있는 그대로 쓴다."""
        return use("read_profile", name, lambda: box.profile.get(name.removesuffix(".md"))
                   or f"없는 자료입니다. 있는 자료: {', '.join(box.profile)}")

    return [read_posting, read_profile], trace
