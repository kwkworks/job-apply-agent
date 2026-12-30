"""데모 화면. 실행: streamlit run app.py"""
import json
import os
import re
import threading
from datetime import datetime, timedelta, timezone

import altair as alt
import pandas as pd
import streamlit as st

from compare import INPUTS, KINDS, RUNS
from graph import MAX_ROUNDS, TOOL_BUDGET, latest, stream_team
from jobs import FOLDERS, KEYS, Box

st.set_page_config(page_title="구직 지원 준비 팀", layout="wide")
# 새로 실행할 수 있는 횟수. 데모에 넣은 API 키의 비용을 막으려고 둔다
DAILY_LIMIT = int(os.getenv("DEMO_DAILY_LIMIT", "15"))      # 모든 방문자를 합쳐 하루
PERSON_LIMIT = int(os.getenv("DEMO_PERSON_LIMIT", "3"))     # 한 사람(접속 하나)이 하루
MARK = {"추천": "✅ 추천", "제외": "⛔ 제외", "확인 못 함": "⚠️ 확인 못 함"}


@st.cache_resource
def usage() -> dict:
    """오늘 실행한 횟수. 모든 방문자가 함께 쓰고, 앱이 다시 켜지면 0부터 센다."""
    return {"day": "", "count": 0, "lock": threading.Lock()}


def runs_left(take: bool = False) -> tuple[int, int]:
    """오늘 남은 횟수 (이 사람, 전체). take=True 면 한 번을 쓰고, 이미 다 썼으면 (-1, -1) 을 돌려준다.
    로그인이 없어 새로고침하면 사람별 횟수는 다시 센다. 비용을 막는 것은 전체 횟수다."""
    u, me = usage(), st.session_state.setdefault("used", {})
    today = datetime.now(timezone(timedelta(hours=9))).strftime("%Y-%m-%d")
    with u["lock"]:
        if u["day"] != today:
            u.update(day=today, count=0)
        mine = me.get(today, 0)
        if take:
            if u["count"] >= DAILY_LIMIT or mine >= PERSON_LIMIT:
                return -1, -1
            u["count"] += 1
            me[today] = mine = mine + 1
        return max(PERSON_LIMIT - mine, 0), max(DAILY_LIMIT - u["count"], 0)


def left_text(mine: int, total: int) -> str:
    if mine and total:
        return f"오늘 남은 실행: 나 {mine}번 / 전체 {total}번"
    return ("오늘 전체 실행 횟수를 모두 썼습니다." if not total else f"한 사람이 하루에 {PERSON_LIMIT}번까지 실행할 수 있습니다.") + " '저장된 기록' 탭은 계속 볼 수 있습니다."


def md(s: str) -> str:
    """물결표 두 개가 취소선으로 그려지는 것을 막는다."""
    return s.replace("~", "\\~")


def draft_text(r: dict, box: Box) -> str:
    qs = {q["no"]: q for q in box.questions(r["id"])}
    return f"{r['company']} · {r['title']}\n\n" + "\n\n".join(
        f"{a['no']}. {qs[a['no']]['text'] if a['no'] in qs else ''}\n{a['text']}" for a in r["report"]["answers"])


def show_board(run: dict, key: str):
    board, box = run["board"], Box(run["folder"], run["ids"])
    st.header("지원 순위표")
    st.write(md(board["headline"]))
    good = [r for r in board["companies"] if r["verdict"] == "추천"]
    for n, r in enumerate(good, 1):
        with st.container(border=True):
            a, b = st.columns([2, 3])
            a.subheader(f"{n}. {r['company']}")
            a.write(r["title"])
            a.caption(md(f"{r['region']} · 평점 {r['rating']} · 연봉 {r['salary']}만원 · 마감 {r['deadline']}"))
            a.progress(r["met"] / r["total"] if r["total"] else 0.0, text=f"자격과 우대 {r['total']}개 중 {r['met']}개 충족")
            b.write(md(r["reason"]))
            if r["ask"]:
                b.markdown("**제출 전에 확인할 점**\n" + md("\n".join(f"- {x}" for x in r["ask"])))
            b.caption(md(r["report"]["commute"]))
            if r["problems"]:
                st.warning("코드 점검에서 남은 문제\n" + md("\n".join(f"- {x}" for x in r["problems"])))
            with st.expander("지원서 초안과 근거 보기"):
                qs = {q["no"]: q for q in box.questions(r["id"])}
                for x in r["report"]["answers"]:
                    q = qs.get(x["no"], {"text": "", "limit": 0})
                    st.markdown(f"**{x['no']}. {q['text']}** ({len(x['text'])}/{q['limit']}자)")
                    st.write(md(x["text"]))
                    st.caption(md("근거: " + " / ".join(f"[{f['file']}] {f['quote'].lstrip('- ')}" for f in x["facts"])))
                st.dataframe(pd.DataFrame([{"충족": x["met"], "공고의 요건": x["need"].lstrip("- "), "내 자료의 근거": x["quote"].lstrip("- ")}
                                           for x in r["report"]["needs"]]), hide_index=True, width="stretch")
            ok = st.checkbox("초안을 읽고 사실과 다른 곳이 없는지 확인했습니다", key=f"{key}_{r['id']}")
            st.download_button("초안 내려받기", draft_text(r, box), file_name=f"{r['company']}_지원서.txt", disabled=not ok,
                               key=f"{key}_{r['id']}_dl")
    st.caption("이 프로그램은 회사에 아무것도 보내지 않습니다. 제출은 채용 사이트에서 직접 합니다.")

    st.subheader("추천하지 않는 공고와 이유")
    rows = [{"거른 단계": "① 코드", "회사": d["company"], "이유": md(d["reason"])} for d in run["dropped"]]
    rows += [{"거른 단계": "② 코디네이터", "회사": box.posts[s["id"]]["회사"] if s["id"] in box.posts else s["id"], "이유": md(s["reason"])}
             for s in run["skipped"]]
    for r in board["companies"]:
        if r["verdict"] != "추천":
            no = [c for c in (r["report"] or {"checks": []})["checks"] if c["result"] == "안 맞음"]
            rows.append({"거른 단계": "③ 본문 확인", "회사": r["company"],
                         "이유": md(" / ".join(f"{c['name']}: {c['quote'].lstrip('- ')}" for c in no)) or MARK[r["verdict"]]})
    if rows:
        st.table(pd.DataFrame(rows, index=range(1, len(rows) + 1)))
    else:
        st.write("없습니다.")


def show_team(run: dict):
    name = {r["id"]: r["company"] for r in run["board"]["companies"]}
    who = [name.get(t["id"], t["id"]) for t in run["tasks"]]
    st.header("팀이 일한 과정")
    if not run["tasks"]:
        st.write("워커에게 맡긴 회사가 없습니다.")
        return
    st.subheader("코디네이터가 나눈 과제")
    st.table(pd.DataFrame([{"회사": w, "지시": md(t["brief"])} for w, t in zip(who, run["tasks"])], index=range(1, len(who) + 1)))

    st.subheader("워커가 출발하고 돌아온 시간")
    bars = pd.DataFrame([{"워커": who[r["idx"]], "시작": r["start"], "끝": r["end"],
                          "구분": "처음" if r["round"] == 1 else "다시 맡김"} for r in run["results"]])
    st.altair_chart(alt.Chart(bars).mark_bar(height=18, cornerRadius=3).encode(
        x=alt.X("시작:Q", title="실행 시작 후 지난 시간(초)"), x2="끝:Q",
        y=alt.Y("워커:N", title=None, sort=None, axis=alt.Axis(labelLimit=260)),
        color=alt.Color("구분:N", scale=alt.Scale(domain=["처음", "다시 맡김"], range=["#2a78d6", "#eb6834"]),
                        legend=alt.Legend(orient="top", title=None)),
        tooltip=["워커", "구분", "시작", "끝"]).properties(height=alt.Step(34)), width="stretch")

    st.subheader("다시 맡긴 일")
    again = [r for r in run["reviews"] if r["problems"]]
    if not again:
        st.write("점검에서 문제가 나오지 않아 다시 맡긴 일이 없습니다.")
    for r in again:
        for i, probs in r["problems"].items():
            tail = "다시 맡김" if r["round"] < MAX_ROUNDS else "상한에 닿아 초안에 표시"
            st.markdown(f"**{who[int(i)]}** ({r['round']}번째 점검, {tail})\n" + md("\n".join(f"- {p}" for p in probs)))

    st.subheader("워커마다 받은 과제와 돌려준 결과")
    last = latest(run["results"])
    for r in sorted(run["results"], key=lambda r: (r["idx"], r["round"])):
        used = "순위표에 쓴 결과" if last[r["idx"]]["round"] == r["round"] else "다시 맡기기 전 결과"
        with st.expander(f"{who[r['idx']]}{'' if r['round'] == 1 else ' (다시 맡김)'} · 도구 {len(r['trace'])}/{TOOL_BUDGET}번 · "
                         f"{r['tokens']:,}토큰 · {r['end'] - r['start']:.0f}초 · {used}"):
            a, b = st.columns(2)
            a.markdown("**받은 과제**")
            a.text(r["order"])
            b.markdown("**읽은 자료**")
            b.dataframe(pd.DataFrame(r["trace"]).rename(columns={"tool": "도구", "arg": "대상", "chars": "읽은 글자"}),
                        hide_index=True, width="stretch")
            st.markdown("**돌려준 결과**")
            if r["report"]:
                st.dataframe(pd.DataFrame([{"조건": c["name"], "판단": c["result"], "공고 문장": c["quote"].lstrip("- "), "이유": c["note"]}
                                           for c in r["report"]["checks"]]), hide_index=True, width="stretch")
                for x in r["report"]["answers"]:
                    st.markdown(f"**{x['no']}번 답**")
                    st.write(md(x["text"]))
            else:
                st.error(r["error"])


def add_posting():
    """내 공고 넣기: my/postings 에만 저장한다. 이 폴더는 저장소에 올라가지 않는다."""
    with st.expander("내 공고 넣기"):
        with st.form("post", clear_on_submit=True):
            cols = st.columns(3)
            hint = {"평점": "예: 3.2 (없으면 비움)", "연봉": "예: 3400~3800", "마감": "예: 2027-01-15", "지역": "예: 마포구"}
            v = {k: cols[i % 3].text_input(k, placeholder=hint.get(k, "")) for i, k in enumerate(KEYS)}
            body = st.text_area("공고 본문 붙여넣기", height=220)
            if st.form_submit_button("저장"):
                stem = re.sub(r"[^\w가-힣]+", "_", v["회사"]).strip("_")
                if not stem or not body.strip():
                    st.error("회사 이름과 공고 본문은 꼭 있어야 합니다.")
                else:
                    d = FOLDERS["my"] / "postings"
                    d.mkdir(parents=True, exist_ok=True)
                    (d / f"{stem}.md").write_text("\n".join(f"{k}: {x}" for k, x in v.items()) + f"\n\n---\n{body.strip()}\n", encoding="utf-8")
                    st.success(f"{v['회사']} 공고를 저장했습니다.")


st.title("구직 지원 준비 팀")
st.write("공고를 넣으면 코드가 조건으로 거르고, 회사마다 워커가 한 명씩 붙어 숨은 조건을 확인하고 지원서 초안을 씁니다. 제출은 직접 합니다.")
if not os.getenv("OPENAI_API_KEY"):
    st.info("OPENAI_API_KEY가 없어 새로 실행할 수 없습니다. 저장된 기록은 볼 수 있습니다.")

run_tab, saved_tab = st.tabs(["새로 실행", "저장된 기록"])
with run_tab:
    mine = (FOLDERS["my"] / "conditions.json").exists()
    choice = st.selectbox("입력", [*INPUTS] + (["my"] if mine else []), index=1,
                          format_func=lambda k: INPUTS[k]["title"] if k in INPUTS else "내 공고 (내 컴퓨터에만 저장)")
    folder, ids, ready = ("my", [], True) if choice == "my" else (INPUTS[choice]["folder"], INPUTS[choice]["postings"], True)
    if choice == "my":
        add_posting()
        ready = any((FOLDERS["my"] / "profile").glob("*.md")) and any((FOLDERS["my"] / "postings").glob("*.md"))
        if not ready:
            st.info("my/profile 폴더의 경력 자료와 공고가 하나 이상 있어야 실행할 수 있습니다.")
    else:
        st.caption("가상 인물과 가상 회사로 만든 연습용 자료입니다.")
    box = Box(folder, ids)
    if box.posts:
        with st.expander(f"공고 {len(box.posts)}개 보기"):
            st.dataframe(pd.DataFrame([{k: p[k] for k in KEYS} for p in box.posts.values()]), hide_index=True, width="stretch")
    mine, total = runs_left()
    note = st.empty()
    if os.getenv("OPENAI_API_KEY"):
        note.caption(left_text(mine, total))
    go = st.button("지원 준비 시작", type="primary", disabled=not (ready and mine and total and os.getenv("OPENAI_API_KEY")))
    if go and (now := runs_left(take=True))[1] < 0:
        st.warning("방금 오늘 실행 횟수를 모두 썼습니다. 내일 다시 실행할 수 있습니다.")
    elif go:
        note.caption(left_text(*now))
        st.session_state.pop("run", None)
        with st.status("에이전트 팀이 일하고 있습니다", expanded=True) as status:
            try:
                for kind, value in stream_team(folder, ids):
                    if kind == "log":
                        st.text(value)
                    else:
                        st.session_state.run = value
                status.update(label="끝났습니다", state="complete", expanded=False)
            except Exception as e:
                status.update(label="실행하지 못했습니다", state="error")
                st.error(f"{type(e).__name__}: {str(e)[:300]}")
    if run := st.session_state.get("run"):
        st.caption(f"도구 {run['tool_calls']}번 · {run['tokens']:,}토큰 · {run['seconds']:.0f}초")
        show_board(run, "new")
        show_team(run)

with saved_tab:
    files = sorted(RUNS.glob("*.json"))
    if not files:
        st.write("저장된 기록이 없습니다.")
    else:
        def label(p):
            name, kind, n = p.stem.rsplit("_", 2)
            return f"{INPUTS[name]['title']} · {KINDS[kind]} {n}회"
        pick = st.selectbox("기록", files, format_func=label)
        old = json.loads(pick.read_text(encoding="utf-8"))
        st.caption(f"도구 {old['tool_calls']}번 · {old['tokens']:,}토큰 · {old['seconds']:.0f}초")
        show_board(old, pick.stem)
        if old["kind"] == "team":
            show_team(old)
