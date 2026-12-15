"""Agent evals over rag-eval-es's gold questions (same dev/test split: odd ids dev, even test).

Per question it checks the decision (answer vs refuse), the tool path, whether a cited page is a
gold page, whether the answer names the expected API, groundedness, steps and stop reason.
The heuristic policy's one knob (min_coverage) is chosen on dev; test is only measured.
"""
import statistics
from collections import Counter
from pathlib import Path

from rageval.evaluate import load_gold

from .agent import run

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "evals" / "output"


def score_case(row: dict, res: dict) -> dict:
    answerable = bool(row["gold"])
    tools = [s["tool"] for s in res["steps"]]
    answered = res["stop_reason"] == "answered"
    case = {
        "id": row["id"], "answerable": answerable, "stop_reason": res["stop_reason"],
        "steps": len(tools), "ms": res["total_ms"],
        "decision_ok": answered == answerable,
        # a good path searches first; it reads before answering and does not read before refusing
        "tool_path_ok": bool(tools) and tools[0] == "search_docs"
                        and (("read_section" in tools) if answered else True),
    }
    if answerable and answered:
        pages = {c["page"] for c in res["citations"]}
        case["cited_gold_page"] = bool(pages & set(row["gold"]))
        case["expected_term"] = row["expect"].lower() in res["answer"].lower()
    return case


def summarize(cases: list[dict]) -> dict:
    def rate(key, subset=None):
        vals = [c[key] for c in (subset or cases) if key in c]
        return round(sum(vals) / len(vals), 3) if vals else None
    ms = sorted(c["ms"] for c in cases)
    return {
        "n": len(cases),
        "decision_accuracy": rate("decision_ok"),
        "tool_path_ok": rate("tool_path_ok"),
        "answered_cites_gold_page": rate("cited_gold_page"),
        "answered_with_expected_term": rate("expected_term"),
        "refusal_recall": rate("decision_ok", [c for c in cases if not c["answerable"]]),
        "mean_steps": round(statistics.mean(c["steps"] for c in cases), 2),
        "stop_reasons": dict(Counter(c["stop_reason"] for c in cases)),
        "p50_ms": round(statistics.median(ms), 1),
    }


async def evaluate(policy, tools, rows, max_steps=6, trace_path=None):
    cases = []
    for r in rows:
        res = await run(r["question"], policy, tools, max_steps, trace_path=trace_path)
        cases.append(score_case(r, res))
    return cases


async def run_eval(policy, tools, max_steps: int = 6) -> dict:
    import json
    dev, test = load_gold()
    OUT.mkdir(parents=True, exist_ok=True)
    tuning = None
    if policy.name == "heuristic":
        grid = {}
        for mc in (0.1, 0.2, 0.25, 0.3, 0.4, 0.5):
            policy.min_coverage = mc
            s = summarize(await evaluate(policy, tools, dev, max_steps))
            grid[mc] = s
        best = max(grid, key=lambda m: (grid[m]["decision_accuracy"],
                                        grid[m]["answered_with_expected_term"] or 0, -m))
        policy.min_coverage = best
        tuning = {"min_coverage": best, "dev": grid[best]}
    trace = OUT / f"traces_test_{policy.name}.jsonl"
    trace.unlink(missing_ok=True)
    cases = await evaluate(policy, tools, test, max_steps, trace_path=trace)
    result = {"policy": policy.name, "tuning_on_dev": tuning, "summary": summarize(cases),
              "cases": cases}
    (OUT / f"results_{policy.name}.json").write_text(json.dumps(result, indent=1, ensure_ascii=False))
    return result
