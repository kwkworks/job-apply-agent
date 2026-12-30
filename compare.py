"""팀과 단일 에이전트를 같은 입력으로 돌리고 지표를 잰다.
  python compare.py small medium large --repeat 2   실행하고 저장
  python compare.py --table                         저장된 기록으로 표만 다시 만든다"""
import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from difflib import SequenceMatcher
from itertools import combinations

from baseline import run_single
from graph import LEAD_MODEL, WORKER_MODEL, run_team
from jobs import HERE, Box

KINDS = {"team": "팀", "big": "단일(큰 모델)", "mini": "단일(작은 모델)"}     # 기록 파일 이름에 쓰는 구분
RUNS = HERE / "output" / "runs"
INPUTS = json.loads((HERE / "data" / "inputs.json").read_text(encoding="utf-8"))


def measure(run: dict, answer: dict) -> dict:
    """LLM 을 부르지 않고 실행 기록만 센다."""
    rows = run["board"]["companies"]
    said = {d["id"]: "제외" for d in run["dropped"] + run["skipped"]} | {r["id"]: r["verdict"] for r in rows}
    drafts = [(r["id"], a) for r in rows if r["report"] for a in r["report"]["answers"]]
    # 같은 번호의 답끼리만 견준다. 회사 이름만 바꿔 붙였으면 높게 나온다
    pairs = [SequenceMatcher(None, a["text"], b["text"], autojunk=False).ratio()
             for (i, a), (j, b) in combinations(drafts, 2) if i != j and a["no"] == b["no"]]
    box = Box(run["folder"], run["ids"])
    fill = [len(a["text"]) / q["limit"] for i, a in drafts for q in box.questions(i) if q["no"] == a["no"]]
    first = sum(map(len, run["reviews"][0]["problems"].values())) if run["kind"] == "team" and run["reviews"] \
        else sum(len(r["problems"]) for r in rows)
    return {
        "추천·제외가 정답과 같은 공고": f"{sum(said.get(k) == v for k, v in answer.items())}/{len(answer)}",
        "문제없이 완성된 지원서": f"{sum(r['verdict'] == '추천' and not r['problems'] for r in rows)}/"
                         f"{sum(v == '추천' for v in answer.values())}",
        "처음 냈을 때 걸린 문제": first,
        "최종 남은 문제": sum(len(r["problems"]) for r in rows),
        "답 하나의 근거 수": round(sum(len(a["facts"]) for _, a in drafts) / len(drafts), 1) if drafts else 0,
        "글자 수 채운 비율(%)": round(100 * sum(fill) / len(fill)) if fill else 0,
        "회사끼리 답이 겹치는 정도(%)": round(100 * sum(pairs) / len(pairs)) if pairs else "-",
        "도구 호출": run["tool_calls"],
        "토큰": run["tokens"],
        "걸린 시간(초)": round(run["seconds"]),
    }


def save(name: str, kind: str, n: int, run: dict):
    RUNS.mkdir(parents=True, exist_ok=True)
    (RUNS / f"{name}_{kind}_{n}.json").write_text(json.dumps(run, ensure_ascii=False, indent=1), encoding="utf-8")


def one(name: str, n: int):
    spec = INPUTS[name]
    team = run_team(spec["folder"], spec["postings"], echo=lambda s: print(f"[{name} {n}] {s}", flush=True))
    save(name, "team", n, team)
    def single(kind, model):
        r = run_single(spec["folder"], spec["postings"], budget=team["tool_calls"], model=model)    # 팀이 실제로 쓴 만큼
        save(name, kind, n, r)
        print(f"[{name} {n}] {KINDS[kind]} 끝 {r['error']}", flush=True)
    with ThreadPoolExecutor(2) as ex:
        list(ex.map(single, ["big", "mini"], [LEAD_MODEL, WORKER_MODEL]))


def table() -> str:
    out = []
    for name, spec in INPUTS.items():
        runs = {k: [json.loads(p.read_text(encoding="utf-8")) for p in sorted(RUNS.glob(f"{name}_{k}_*.json"))]
                for k in KINDS}
        if not runs["team"]:
            continue
        cols = [(k, m) for k in runs for m in (measure(r, spec["answer"]) for r in runs[k])]
        head = [f"{KINDS[k]} {sum(c[0] == k for c in cols[:j + 1])}회" for j, (k, _) in enumerate(cols)]
        out += [f"### {spec['title']}", "", "| 지표 | " + " | ".join(head) + " |", "| --- |" + " ---: |" * len(cols)]
        out += [f"| {key} | " + " | ".join(f"{m[key]:,}" if isinstance(m[key], int) else str(m[key]) for _, m in cols) + " |"
                for key in cols[0][1]]
        out.append("")
    return "\n".join(out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("names", nargs="*")
    ap.add_argument("--repeat", type=int, default=2)
    ap.add_argument("--table", action="store_true")
    a = ap.parse_args()
    if not a.table:
        with ThreadPoolExecutor(3) as ex:      # 입력끼리만 동시에 돌린다. 같은 입력의 반복은 차례로 돈다
            list(ex.map(lambda x: [one(x, n) for n in range(1, a.repeat + 1)], a.names))
    (HERE / "output" / "compare.md").write_text(table(), encoding="utf-8")
    print(table())
