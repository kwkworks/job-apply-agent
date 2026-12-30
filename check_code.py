"""LLM 없이 거르기, 도구, 점검 코드를 확인한다. python check_code.py"""
import os
import time

import graph
from graph import check_answer, find_id, check_report, judge, split
from jobs import gate, hide, make_tools

os.environ["OPENAI_API_KEY"] = os.getenv("OPENAI_API_KEY") or "not-used"     # 모델 객체만 만들고 호출하지 않는다
box, dropped, left = split("sample", [])
why = {d["company"]: d["reason"] for d in dropped}
assert set(why) == {"성실산업", "라온미디어", "가람서비스"}, why
assert "평점" in why["성실산업"] and "상암동" in why["라온미디어"] and "연봉" in why["가람서비스"]
p1 = "01_도담물류"
assert gate({**box.posts[p1], "평점": "2.5"}, box.cond)[0] == [], "기준과 같은 평점은 통과다"
assert gate({**box.posts[p1], "평점": "없음"}, box.cond) == ([], ["평점 미확인"]), "모르는 값으로 떨어뜨리면 안 된다"
assert gate({**box.posts[p1], "마감": "2026-12-29"}, box.cond)[0] and not gate({**box.posts[p1], "마감": "2026-12-30"}, box.cond)[0]
assert [q["limit"] for q in box.questions(p1)] == [400, 500] and len(box.questions("02_새록교육")) == 3
assert hide("a@b.co.kr 010-1234-5678") == "○○ ○○"

tools, trace = make_tools(box, [p1], 2)
assert "맡은 공고가 아닙니다" in tools[0].invoke({"posting_id": "02_새록교육"})
assert "도담물류" in tools[0].invoke({"posting_id": p1})
assert "모두 썼습니다" in tools[1].invoke({"name": "경력"}) and len(trace) == 2, "예산을 넘은 호출은 실행되면 안 된다"

fact = {"file": "프로젝트_서가노트", "quote": "- 명단을 옮겨 적던 일이 매주 3시간에서 20분으로 줄었다."}
good = {"no": 1, "text": "도담물류의 반복 보고를 줄이고 싶습니다. 명단 정리를 매주 3시간에서 20분으로 줄였습니다. " * 4, "facts": [fact]}
assert check_answer(good, p1, box) == []
for wrong in ({"text": good["text"] + "효율 95% 개선"}, {"text": good["text"] + "LangGraph"}, {"text": good["text"] + "한결오피스"},
              {"text": good["text"] + "नियमित"}, {"text": "짧음"}, {"text": good["text"] * 3}, {"facts": []}, {"facts": [{**fact, "quote": "지어낸 문장"}]}, {"no": 9}):
    assert check_answer({**good, **wrong}, p1, box), wrong

checks = [{"name": n, "result": "괜찮음", "quote": "- 월~금 09:00~18:00, 정규직", "note": ""} for n in graph.CHECKS]
rep = {"checks": checks, "needs": [], "answers": [good, {**good, "no": 2, "text": good["text"] + good["text"][:80]}], "commute": "", "ask": []}
assert check_report(rep, p1, box) == [] and judge(rep, p1, box)["verdict"] == "추천"
assert any("답하지 않은" in x for x in check_report({**rep, "answers": [good]}, p1, box))
assert check_report({**rep, "checks": [{**checks[0], "quote": ""}, *checks[1:]]}, p1, box) == [], "제외 직무가 없으면 인용이 없어도 된다"
assert check_report({**rep, "checks": [checks[0], {**checks[1], "quote": ""}, checks[2]]}, p1, box)
no = {**rep, "checks": [{**checks[0], "result": "안 맞음"}, *checks[1:]], "answers": []}
assert check_report(no, p1, box) == [] and judge(no, p1, box)["verdict"] == "제외"

assert find_id("[01_도담물류] 물류 운영지원 / 마포구", left) == p1 and find_id("없는 회사", left) == ""

# 워커 한 명이 실패해도 다른 결과가 남고, 실패한 회사만 다시 맡기는지 본다
real = graph.create_agent


def broken(*a, **k):
    raise RuntimeError("일부러 낸 오류")


graph.create_agent = broken
bad = graph.worker({"folder": "sample", "t0": time.time(), "idx": 1, "task": {"id": "03_한결오피스", "brief": ""}, "round": 1,
                    "problems": [], "previous": None})["results"][0]
graph.create_agent = real
ok = {**bad, "idx": 0, "error": "", "report": rep}
state = {"folder": "sample", "ids": [], "tasks": [{"id": p1}, {"id": "03_한결오피스"}], "todo": [0, 1], "round": 1, "results": [ok, bad]}
first = graph.review(state)
assert "일부러 낸 오류" in bad["error"] and first["todo"] == [1] and first["round"] == 2
assert graph.review({**state, "todo": [1], "round": 2})["todo"] == [], "상한에 닿으면 멈춰야 한다"
print("점검 코드 확인 통과")
