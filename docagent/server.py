"""MCP server exposing the FastAPI-docs index as tools (stdio transport).

    python -m docagent serve          # or: mcp dev docagent/server.py

Any MCP client can use it (Claude Desktop, Claude Code, the LangGraph agent in this repo).
Tools return JSON text so every client sees the same thing the agent's traces record.
"""
import json

from mcp.server.fastmcp import FastMCP

from .index import get_index

mcp = FastMCP("fastapi-docs-es", log_level="WARNING")


@mcp.tool()
def search_docs(query: str, k: int = 5) -> str:
    """Search FastAPI's Spanish documentation (hybrid BM25 + FAISS dense, fused with RRF).
    Returns the top k sections with id, page, section path, score, query coverage and a snippet,
    plus `names_not_in_docs`: names in the query the docs never mention."""
    ix = get_index()
    k = max(1, min(int(k), 10))
    return json.dumps({"query": query, "results": ix.search(query, k),
                       "names_not_in_docs": ix.unknown_names(query)}, ensure_ascii=False)


@mcp.tool()
def read_section(section_id: str) -> str:
    """Read the full text of one section by the id that search_docs returned."""
    doc = get_index().read(section_id)
    return json.dumps(doc or {"error": f"unknown section id: {section_id}"}, ensure_ascii=False)


@mcp.tool()
def list_pages(prefix: str = "") -> str:
    """List documentation pages, optionally only those whose path starts with prefix
    (e.g. 'tutorial/security/')."""
    return json.dumps(get_index().pages(prefix), ensure_ascii=False)


def main():
    get_index()   # build before the first request, not during it
    mcp.run()


if __name__ == "__main__":
    main()
