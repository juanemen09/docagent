"""Policies decide the agent's next step from the question and the steps so far.

Each returns either {"tool": name, "args": {...}} or {"answer": text}. They are stateless: the
graph's state (steps, sources read) is the only memory, so every decision is visible in the trace.

- HeuristicPolicy: deterministic baseline, offline. search -> refuse or read the best sections ->
  extractive answer with citations. It is what the evals run without an API key.
- LLMPolicy: Anthropic's Messages API with the MCP tools as tool definitions.
- ScriptedPolicy: replays fixed actions (tests for the stop conditions).
"""
import json
import os

from rageval.generate import ABSTAIN, extractive


class HeuristicPolicy:
    name = "heuristic"

    def __init__(self, embedder=None, min_coverage: float = 0.25, max_reads: int = 2):
        self.embedder, self.min_coverage, self.max_reads = embedder, min_coverage, max_reads

    async def next(self, question, steps, sources):
        searches = [s for s in steps if s["tool"] == "search_docs" and "result" in s]
        if not searches:
            return {"tool": "search_docs", "args": {"query": question, "k": 5}}
        found = searches[-1]["result"]
        if found["names_not_in_docs"]:
            return {"answer": f"{ABSTAIN} La documentación no menciona: "
                              f"{', '.join(found['names_not_in_docs'])}."}
        results = found["results"]
        if not results or results[0]["coverage"] < self.min_coverage:
            return {"answer": ABSTAIN}
        read_ids = {s["id"] for s in sources}
        best = results[0]["coverage"]
        wanted = [r["id"] for r in results[: self.max_reads] if r["coverage"] >= 0.6 * best]
        for rid in wanted:
            if rid not in read_ids:
                return {"tool": "read_section", "args": {"section_id": rid}}
        return {"answer": extractive(question, [s["text"] for s in sources], self.embedder)}


SYSTEM = f"""Eres un asistente que responde preguntas sobre la documentación en español de FastAPI.
Usa las herramientas: busca con search_docs y lee con read_section las secciones que necesites.
Responde en español, solo con información de las secciones que leíste con read_section.
Cada oración termina con la cita de su sección, numeradas en el orden en que las leíste: [1], [2].
Si la documentación no lo cubre (por ejemplo search_docs reporta names_not_in_docs), responde
exactamente: "{ABSTAIN}". Usa pocas llamadas: normalmente una búsqueda y una o dos lecturas."""


class LLMPolicy:
    name = "llm"

    def __init__(self, tool_specs: list[dict], client=None, model: str | None = None):
        self.tool_specs, self.model = tool_specs, model or os.environ.get("DOCAGENT_MODEL")
        if client is None:
            import anthropic
            client = anthropic.AsyncAnthropic()
        self.client = client

    def _messages(self, question, steps):
        msgs = [{"role": "user", "content": question}]
        for s in steps:
            cid = s.get("call_id") or f"call_{s['n']}"
            msgs.append({"role": "assistant", "content": [
                {"type": "tool_use", "id": cid, "name": s["tool"], "input": s["args"]}]})
            content = json.dumps(s["result"], ensure_ascii=False) if "result" in s else s["error"]
            msgs.append({"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": cid, "content": content,
                 "is_error": "error" in s}]})
        return msgs

    async def next(self, question, steps, sources):
        msg = await self.client.messages.create(
            model=self.model, max_tokens=800, system=SYSTEM, tools=self.tool_specs,
            messages=self._messages(question, steps))
        for block in msg.content:
            if getattr(block, "type", "") == "tool_use":
                return {"tool": block.name, "args": dict(block.input), "call_id": block.id}
        text = "".join(b.text for b in msg.content if getattr(b, "type", "") == "text").strip()
        return {"answer": text or ABSTAIN}


class ScriptedPolicy:
    name = "scripted"

    def __init__(self, actions: list[dict]):
        self.actions = actions

    async def next(self, question, steps, sources):
        return self.actions[min(len(steps), len(self.actions) - 1)]
