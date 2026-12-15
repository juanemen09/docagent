import asyncio
import json
from types import SimpleNamespace

import pytest

from docagent.agent import run
from docagent.index import get_index
from docagent.policies import HeuristicPolicy, LLMPolicy, ScriptedPolicy
from docagent.tools import local_tools, mcp_tools
from rageval.generate import ABSTAIN

Q_FORMS = "¿Qué paquete instalo para recibir formularios?"


@pytest.fixture(scope="module")
def tools():
    get_index()
    return local_tools()


def ask(question, policy, tools, **kw):
    return asyncio.run(run(question, policy, tools, **kw))


def test_search_tool_finds_cors_and_reports_unknown_names(tools):
    out = json.loads(asyncio.run(tools["search_docs"]({"query": "CORSMiddleware y allow_origins con Kafka"})))
    assert "tutorial/cors.md" in [r["page"] for r in out["results"]]
    assert out["names_not_in_docs"] == ["Kafka"]


def test_read_section_unknown_id_is_an_error(tools):
    assert "error" in json.loads(asyncio.run(tools["read_section"]({"section_id": "nope"})))


def test_heuristic_answers_with_citations_after_reading(tools):
    r = ask(Q_FORMS, HeuristicPolicy(get_index().embedder), tools)
    assert r["stop_reason"] == "answered" and "python-multipart" in r["answer"]
    assert [s["tool"] for s in r["steps"]][:2] == ["search_docs", "read_section"]
    assert r["grounding"]["verdict"] == "pass" and r["citations"]


def test_heuristic_refuses_unknown_product_in_one_step(tools):
    r = ask("¿Cómo integro FastAPI con Apache Kafka?", HeuristicPolicy(), tools)
    assert r["stop_reason"] == "refused" and len(r["steps"]) == 1


def test_repeated_call_stops_as_loop(tools):
    search = {"tool": "search_docs", "args": {"query": "cors"}}
    r = ask("cors", ScriptedPolicy([search]), tools)
    assert r["stop_reason"] == "loop" and len(r["steps"]) == 1 and r["answer"].startswith(ABSTAIN)


def test_step_budget_is_enforced(tools):
    class Wanderer:
        name = "wanderer"
        async def next(self, q, steps, sources):
            return {"tool": "search_docs", "args": {"query": f"cors {len(steps)}"}}
    r = ask("cors", Wanderer(), tools, max_steps=3)
    assert r["stop_reason"] == "budget" and len(r["steps"]) == 3


def test_tool_errors_stop_the_run(tools):
    class BadReader:
        name = "bad"
        async def next(self, q, steps, sources):
            return {"tool": "read_section", "args": {"section_id": f"missing-{len(steps)}"}}
    r = ask("x", BadReader(), tools)
    assert r["stop_reason"] == "tool_errors" and all("error" in s for s in r["steps"])


def test_invented_answer_is_replaced_by_refusal(tools):
    hit = json.loads(asyncio.run(tools["search_docs"]({"query": "CORS"})))["results"][0]
    policy = ScriptedPolicy([{"tool": "read_section", "args": {"section_id": hit["id"]}},
                             {"answer": "FastAPI incluye un balanceador de carga cuántico. [1]"}])
    r = ask("¿Qué es CORS?", policy, tools)
    assert r["stop_reason"] == "ungrounded" and r["answer"].startswith(ABSTAIN)


class StubClient:
    """Plays an LLM: first asks for a search, then a read, then answers from the read section."""
    def __init__(self):
        self.calls = []
        self.messages = SimpleNamespace(create=self.create)

    async def create(self, **kw):
        self.calls.append(kw)
        msgs = kw["messages"]
        if len(msgs) == 1:
            return SimpleNamespace(content=[SimpleNamespace(type="tool_use", id="t1", name="search_docs",
                                                            input={"query": msgs[0]["content"]})])
        last = json.loads(msgs[-1]["content"][0]["content"])
        if "results" in last:
            return SimpleNamespace(content=[SimpleNamespace(type="tool_use", id="t2", name="read_section",
                                                            input={"section_id": last["results"][0]["id"]})])
        sentence = next(s for s in last["text"].split("\n") if "python-multipart" in s)
        return SimpleNamespace(content=[SimpleNamespace(type="text", text=f"{sentence.strip()} [1]")])


def test_llm_policy_round_trip_with_stub_model(tools):
    client = StubClient()
    r = ask(Q_FORMS, LLMPolicy(tool_specs=[], client=client, model="stub"), tools)
    assert r["stop_reason"] == "answered" and [s["tool"] for s in r["steps"]] == ["search_docs", "read_section"]
    # the third call carried both tool results back to the model
    assert [m["role"] for m in client.calls[-1]["messages"]] == ["user", "assistant", "user", "assistant", "user"]


def test_agent_over_real_mcp_server():
    async def go():
        async with mcp_tools() as (tools, specs):
            assert {s["name"] for s in specs} == {"search_docs", "read_section", "list_pages"}
            return await run(Q_FORMS, HeuristicPolicy(get_index().embedder), tools)
    r = asyncio.run(go())
    assert r["stop_reason"] == "answered" and r["grounding"]["verdict"] == "pass"
