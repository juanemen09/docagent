"""Two ways to get the same tools: over MCP (the real path) or in-process (fast tests)."""
import sys
from contextlib import asynccontextmanager
from pathlib import Path

from . import server


def local_tools():
    async def call(fn, args):
        return fn(**args)
    return {name: (lambda a, fn=fn: call(fn, a)) for name, fn in
            (("search_docs", server.search_docs), ("read_section", server.read_section),
             ("list_pages", server.list_pages))}


@asynccontextmanager
async def mcp_tools():
    """Start the MCP server over stdio and yield (tools, tool_specs) for the agent and the LLM."""
    from langchain_mcp_adapters.tools import load_mcp_tools
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    params = StdioServerParameters(command=sys.executable, args=["-m", "docagent", "serve"],
                                   cwd=str(Path(__file__).resolve().parent.parent))
    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            lc_tools = await load_mcp_tools(session)
            tools = {t.name: (lambda a, t=t: _text(t.ainvoke(a))) for t in lc_tools}
            specs = [{"name": t.name, "description": t.description,
                      "input_schema": t.args_schema if isinstance(t.args_schema, dict)
                      else t.args_schema.model_json_schema()} for t in lc_tools]
            yield tools, specs


async def _text(coro):
    out = await coro
    if isinstance(out, tuple):            # (content, artifact) for content_and_artifact tools
        out = out[0]
    if isinstance(out, list):             # list of content blocks
        out = "".join(b.get("text", "") if isinstance(b, dict) else str(b) for b in out)
    return out
