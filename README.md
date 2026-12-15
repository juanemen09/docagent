# docagent

A LangGraph agent that answers questions about FastAPI's Spanish documentation by calling
retrieval tools served over **MCP**. The point is an agent whose steps you can see and whose
failures are bounded: every tool call is recorded, the graph enforces a step budget and stop
conditions, and an answer is only returned if it is grounded in the sections the agent actually
read. Companion to [rag-eval-es](https://github.com/juanemen09/rag-eval-es), whose corpus, retrievers and gold questions it reuses.

```
$ python -m docagent ask "¿Qué paquete instalo para recibir formularios?"
Para recibir archivos subidos y/o form data, primero instala `python-multipart`. [1] Cuando
necesitas recibir campos de formulario en lugar de JSON, puedes usar `Form`. [2] ...

[1] tutorial/request-forms-and-files.md - Formularios y archivos del request
[2] tutorial/request-forms.md - Form Data

steps: search_docs({"query": "...", "k": 5}) -> read_section({"section_id": "tutorial/request-forms-and-files.md#h0"}) -> read_section({"section_id": "tutorial/request-forms.md#h0"})
stop: answered | grounding pass | 16.94 ms | trace caca27da8bd6

$ python -m docagent ask "¿Cómo integro FastAPI con Apache Kafka?"
No encontré esto en la documentación. La documentación no menciona: Apache, Kafka.
steps: search_docs({...})
stop: refused
```

## How it works

```
 MCP server (stdio)                     LangGraph agent
 ┌────────────────────────┐             decide ──answer────────────────────────────► END
 │ search_docs(query, k)  │               │ tool call
 │  BM25 + FAISS, RRF,    │◄───────────── ├─ budget spent / same call twice / tool errors ─► stop ─► END
 │  reranker              │               ▼
 │ read_section(id)       │              act (call tool, record step) ──► decide
 │ list_pages(prefix)     │
 └────────────────────────┘             then: groundedness gate on the answer -> trace JSONL
```

- **Tools over MCP** (`docagent/server.py`): `search_docs` returns the top sections with page,
  section path, reranked score, query coverage and `names_not_in_docs` (names in the question
  the docs never mention, e.g. "Kafka"). Any MCP client can use the same server.
- **Retrieval** (`docagent/index.py`): FAISS inner-product index over normalized Spanish
  word-vector embeddings, BM25, weighted reciprocal rank fusion, then a reranker. Fusion and
  reranker weights are the ones rag-eval-es fitted on its dev split.
- **Graph** (`docagent/agent.py`): the policy proposes one action at a time; the graph decides
  whether it runs. Stop reasons: `answered`, `refused`, `budget`, `loop`, `tool_errors`,
  `ungrounded`.
- **Policies** (`docagent/policies.py`): `heuristic`, a deterministic baseline that runs offline
  (search, refuse or read the best sections, answer with cited sentences), and `llm`, which
  gives the MCP tools to a Claude model through the Anthropic API.
- **Groundedness gate**: rag-eval-es's checker runs on the final answer against the sections
  read; an unsupported or uncited sentence turns the answer into a refusal.
- **Traces**: one JSON line per run in `traces/` with every step's arguments, result and ms.

## Evaluation

`python -m docagent eval` runs the agent on rag-eval-es's 46 gold questions with the same split
(odd ids dev, even ids test). The heuristic policy's one knob (minimum query coverage to answer)
is chosen on dev. Test split, heuristic policy, tools called over MCP:

| metric | test |
|---|---|
| answer-or-refuse decision accuracy | 0.87 |
| tool path valid (search first, read before answering) | 1.00 |
| answers citing a gold page | 0.74 |
| answers containing the expected API name | 0.53 |
| refusals on the 3 unanswerable test questions | 1 of 3 |
| mean tool calls per question | 2.5 |
| p50 latency | ~20 ms |

What it shows
- Refusing works when the question names something the docs never mention (Sentry, Kafka,
  Stripe, scikit-learn: all refused across dev and test). It fails when the question is
  off-topic but uses words the docs do use: "rate limiting per IP" and "how much does FastAPI
  Cloud cost" both get confident wrong answers. That's the case an LLM policy is for.
- 53% of answers contain the exact API name the question needs. That is the extractive
  answerer's ceiling more than the retriever's: 74% of answers already cite the right page.
- The gate fired once on test: an answer whose sentences weren't supported was turned into a
  refusal (counted as a wrong decision, since the question was answerable).
- The `llm` policy is covered by a test with a stub model (tool calls round-trip, results go back
  as `tool_result` blocks) but has not been evaluated against a real model here; with an API key,
  `python -m docagent eval --policy llm` produces the same table.

## Run it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install https://github.com/explosion/spacy-models/releases/download/es_core_news_md-3.8.0/es_core_news_md-3.8.0-py3-none-any.whl

python -m docagent ask "¿Cómo declaro un parámetro de query opcional?"     # tools over MCP
python -m docagent ask "..." --local --max-steps 4                          # tools in-process
python -m docagent eval
pytest -q            # 10 tests, including the agent against the real MCP server
```

LLM policy: `export ANTHROPIC_API_KEY=... DOCAGENT_MODEL=<a Claude model id>` then
`python -m docagent ask "..." --policy llm`.

Use the MCP server from another client (Claude Desktop or Claude Code config):

```json
{"mcpServers": {"fastapi-docs-es": {"command": "python", "args": ["-m", "docagent", "serve"],
  "cwd": "/path/to/docagent"}}}
```

---

### En español

Agente con LangGraph que responde preguntas sobre la documentación de FastAPI usando
herramientas de búsqueda servidas por un servidor MCP (búsqueda híbrida BM25 + FAISS con
reranking). El grafo controla el presupuesto de pasos, corta llamadas repetidas y errores de
herramientas, y solo devuelve respuestas respaldadas por las secciones que leyó. Cada ejecución
deja una traza con todos los pasos. Incluye evaluación del agente con split dev/test.
