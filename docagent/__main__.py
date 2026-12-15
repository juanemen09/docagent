"""CLI.
    python -m docagent serve                       # MCP server on stdio
    python -m docagent ask "pregunta" [--policy heuristic|llm] [--local] [--max-steps 6]
    python -m docagent eval [--policy ...] [--local]
"""
import argparse
import asyncio
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def make_policy(name, specs):
    from .policies import HeuristicPolicy, LLMPolicy
    if name == "llm":
        return LLMPolicy(specs)
    from .index import get_index
    return HeuristicPolicy(embedder=get_index().embedder)


async def _with_tools(local, fn):
    from .tools import local_tools, mcp_tools
    if local:
        return await fn(local_tools(), [])
    async with mcp_tools() as (tools, specs):
        return await fn(tools, specs)


def main():
    ap = argparse.ArgumentParser(prog="docagent")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("serve")
    for name in ("ask", "eval"):
        p = sub.add_parser(name)
        if name == "ask":
            p.add_argument("question")
        p.add_argument("--policy", choices=["heuristic", "llm"], default="heuristic")
        p.add_argument("--local", action="store_true", help="call tools in-process, not over MCP")
        p.add_argument("--max-steps", type=int, default=6)
    a = ap.parse_args()

    if a.cmd == "serve":
        from .server import main as serve
        return serve()

    if a.cmd == "ask":
        from .agent import run

        async def go(tools, specs):
            return await run(a.question, make_policy(a.policy, specs), tools, a.max_steps,
                             trace_path=ROOT / "traces" / "ask.jsonl")
        r = asyncio.run(_with_tools(a.local, go))
        print(r["answer"], "\n")
        for c in r["citations"]:
            print(f"[{c['n']}] {c['page']} - {c['section']}")
        print("\nsteps:", " -> ".join(f"{s['tool']}({json.dumps(s['args'], ensure_ascii=False)})"
                                      for s in r["steps"]))
        print(f"stop: {r['stop_reason']} | grounding {r['grounding']['verdict']} | "
              f"{r['total_ms']} ms | trace {r['id']}")
        return

    from .evaluate import run_eval

    async def go(tools, specs):
        return await run_eval(make_policy(a.policy, specs), tools, a.max_steps)
    print(json.dumps(asyncio.run(_with_tools(a.local, go))["summary"], indent=1))


if __name__ == "__main__":
    main()
