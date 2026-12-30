"""비교 대상: 같은 거르기, 같은 도구, 팀이 실제로 쓴 만큼의 호출 횟수를 준 에이전트 하나.
팀이 두 모델을 쓰므로 코디네이터의 큰 모델과 워커의 작은 모델로 각각 돌린다."""
import time

from langchain.agents import create_agent
from langchain.agents.middleware import ModelCallLimitMiddleware
from langchain.agents.structured_output import ToolStrategy
from langchain_core.callbacks import get_usage_metadata_callback
from pydantic import BaseModel

from graph import LEAD_MODEL, MAX_WORKERS, RULES, Report, Skip, chat, find_id, judge, make_board, my_rules, overview, split, tokens
from jobs import make_tools


class CompanyReport(Report):
    id: str


class SingleReport(BaseModel):
    companies: list[CompanyReport]
    skipped: list[Skip]


SINGLE_PROMPT = ("너는 구직자의 지원 준비를 혼자 맡은 에이전트다. 공고를 골라 확인하고, 조건에 맞는 회사마다 지원서 초안을 쓴다. 제출은 지원자가 직접 한다.\n"
                 "- 희망 직무와 전혀 다르거나 경력으로 지원할 수 없는 것이 분명한 공고만 skipped 에 넣는다. 애매하면 본문을 확인한다.\n"
                 f"- 받은 공고는 모두 companies 나 skipped 중 한 곳에 넣는다. companies 는 최대 {MAX_WORKERS}개.\n" + RULES)


def run_single(folder: str, ids: list, budget: int, model: str = LEAD_MODEL) -> dict:
    t0 = time.time()
    box, dropped, left = split(folder, ids)
    tools, trace = make_tools(box, left, budget)
    board, skipped, error = {"headline": "", "companies": []}, [], ""
    with get_usage_metadata_callback() as cb:
        try:
            agent = create_agent(chat(model), tools=tools, system_prompt=SINGLE_PROMPT.format(budget=budget),
                                 response_format=ToolStrategy(SingleReport),
                                 middleware=[ModelCallLimitMiddleware(run_limit=budget + 5)])
            out = agent.invoke({"messages": [{"role": "user", "content": my_rules(box) + "\n\n" + overview(box, left)}]})
            r = out["structured_response"].model_dump()
            for x in r["skipped"] + r["companies"]:
                x["id"] = find_id(x["id"], left)
            skipped = r["skipped"]
            board = make_board([judge(c, c["id"], box) for c in r["companies"][:MAX_WORKERS] if c["id"] in left])
        except Exception as e:
            error = f"{type(e).__name__}: {str(e)[:200]}"
    return {"kind": "single", "model": model, "folder": folder, "ids": ids, "budget": budget, "dropped": dropped, "skipped": skipped,
            "board": board, "error": error, "trace": trace, "tool_calls": len(trace), "tokens": tokens(cb),
            "tokens_by_model": {m: u["total_tokens"] for m, u in cb.usage_metadata.items()},
            "seconds": round(time.time() - t0, 1)}
