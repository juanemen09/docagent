"""The agent: a LangGraph state machine with explicit, observable tool steps.

    decide ──answer───────────────────────────────────► END
      │ tool call (checked by guard)
      ├──budget spent / repeated call / tool errors──► stop ─► END
      ▼
     act (call the MCP tool, record the step) ──► decide

A policy decides the next step (an LLM, or a deterministic baseline); the graph enforces the
limits, so a confused policy ends in a clear stop reason instead of an endless loop. After the
graph ends, the answer must pass rag-eval-es's groundedness check against the sections the agent
actually read, or it is replaced by a refusal. Every run is written as one JSON trace.
"""
import json
import time
import uuid
from pathlib import Path
from typing import Any, Awaitable, Callable, TypedDict

from langgraph.graph import END, START, StateGraph
from rageval import grounding
from rageval.generate import ABSTAIN

Tools = dict[str, Callable[[dict], Awaitable[str]]]


class AgentState(TypedDict, total=False):
    question: str
    steps: list[dict]          # every tool call: tool, args, result, ms, error
    sources: list[dict]        # sections read, in order; citation [n] = sources[n-1]
    pending: dict | None       # the tool call the policy wants next
    answer: str
    stop_reason: str           # answered | refused | budget | loop | tool_errors
    errors: int


def build_graph(policy, tools: Tools, max_steps: int = 6, max_errors: int = 2):
    async def decide(state: AgentState) -> AgentState:
        action = await policy.next(state["question"], state["steps"], state["sources"])
        if "answer" in action:
            refused = action["answer"].startswith(ABSTAIN)
            return {"answer": action["answer"], "pending": None,
                    "stop_reason": "refused" if refused else "answered"}
        return {"pending": {"tool": action["tool"], "args": action.get("args", {}),
                            "call_id": action.get("call_id")}}

    def guard(state: AgentState) -> str:
        """Route after decide: finish, stop on a limit, or run the tool."""
        p = state.get("pending")
        if not p:
            return END
        if len(state["steps"]) >= max_steps:
            return "stop_budget"
        if any(s["tool"] == p["tool"] and s["args"] == p["args"] for s in state["steps"]):
            return "stop_loop"
        if state.get("errors", 0) >= max_errors:
            return "stop_errors"
        return "act"

    async def act(state: AgentState) -> AgentState:
        p = state["pending"]
        t = time.perf_counter()
        step = {"n": len(state["steps"]) + 1, "tool": p["tool"], "args": p["args"],
                "call_id": p.get("call_id")}
        errors, sources = state.get("errors", 0), list(state["sources"])
        try:
            if p["tool"] not in tools:
                raise ValueError(f"unknown tool: {p['tool']}")
            raw = await tools[p["tool"]](p["args"])
            result = json.loads(raw) if isinstance(raw, str) else raw
            if isinstance(result, dict) and "error" in result:
                raise ValueError(result["error"])
            step["result"] = result
            if p["tool"] == "read_section" and all(s["id"] != result["id"] for s in sources):
                sources.append(result)
        except Exception as e:  # a failed tool is recorded and counted, not fatal
            step["error"], errors = str(e), errors + 1
        step["ms"] = round((time.perf_counter() - t) * 1000, 2)
        return {"steps": state["steps"] + [step], "sources": sources, "errors": errors,
                "pending": None}

    def stopper(reason: str):
        def stop(state: AgentState) -> AgentState:
            return {"answer": f"{ABSTAIN} (me detuve: {reason})", "stop_reason": reason,
                    "pending": None}
        return stop

    g = StateGraph(AgentState)
    g.add_node("decide", decide)
    g.add_node("act", act)
    for reason in ("budget", "loop", "errors"):
        g.add_node(f"stop_{reason}", stopper("tool_errors" if reason == "errors" else reason))
        g.add_edge(f"stop_{reason}", END)
    g.add_edge(START, "decide")
    g.add_conditional_edges("decide", guard, ["act", "stop_budget", "stop_loop", "stop_errors", END])
    g.add_edge("act", "decide")
    return g.compile()


async def run(question: str, policy, tools: Tools, max_steps: int = 6,
              trace_path: Path | None = None) -> dict:
    t = time.perf_counter()
    graph = build_graph(policy, tools, max_steps=max_steps)
    state = await graph.ainvoke({"question": question, "steps": [], "sources": [], "errors": 0},
                                {"recursion_limit": 4 * max_steps + 10})
    answer, stop = state["answer"], state["stop_reason"]
    check: dict[str, Any] = {"verdict": "not_checked"}
    if stop == "answered":
        texts = [f"{s['section']}\n{s['text']}" for s in state["sources"]]
        check = grounding.check(answer, texts) if texts else {"verdict": "fail", "reason": "no sources read"}
        if check["verdict"] != "pass":
            answer, stop = f"{ABSTAIN} (la respuesta no pasó el chequeo de fuentes)", "ungrounded"
    result = {
        "id": uuid.uuid4().hex[:12], "question": question, "policy": policy.name,
        "answer": answer, "stop_reason": stop,
        "citations": [{"n": n, "id": s["id"], "page": s["page"], "section": s["section"]}
                      for n, s in enumerate(state["sources"], start=1)],
        "steps": state["steps"], "grounding": check,
        "total_ms": round((time.perf_counter() - t) * 1000, 2),
    }
    if trace_path:
        trace_path.parent.mkdir(parents=True, exist_ok=True)
        with trace_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(result, ensure_ascii=False) + "\n")
    return result
