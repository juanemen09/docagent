# AGENTS.md

Entry point for anyone (person or coding agent) working here. One responsibility per file:

| File | Contract |
|---|---|
| `docagent/index.py` | Builds the index from rag-eval-es's chunks: FAISS inner-product index over normalized embeddings, BM25, weighted RRF, reranker. Fitted weights come from `rag-eval-es/pipeline/tuned.json`. |
| `docagent/server.py` | MCP server (stdio). Tools: `search_docs`, `read_section`, `list_pages`. Tools return JSON text and never raise; errors come back as `{"error": ...}`. |
| `docagent/agent.py` | LangGraph graph. The graph owns the limits (step budget, repeated-call stop, tool-error stop) and the groundedness gate; policies never bypass them. |
| `docagent/policies.py` | Policies are stateless: they see the question, the steps and the sections read, and return one action. |
| `docagent/evaluate.py` | Agent evals on rag-eval-es's gold set, same dev/test split. Anything tuned is tuned on dev. |

Rules
- Every run returns a trace with every tool call, its arguments, result and timing.
- An answer is only returned if every sentence cites a section the agent read and is supported by it.
- `pytest -q` must pass, including the test that runs the agent against the real MCP server.
