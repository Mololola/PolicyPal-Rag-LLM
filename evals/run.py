"""Run the golden set against a running API and score it.

    python -m evals.run --base-url http://localhost:8000 --label baseline
    python -m evals.run --base-url http://localhost:8000 --agent

Per-case results (they contain answers and slide text) go to evals/results/, which is not committed.
The metric summary is appended to evals/runs.jsonl and docs/eval-report.md is regenerated from it.
"""

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import httpx
import yaml

from evals.judge import JUDGE_PROMPT_VERSION, grade_correctness, grade_faithfulness, grade_injection
from evals.metrics import hit_at_k, leaks_prompt, mean, p95, reciprocal_rank
from rag.config import JUDGE_MODEL, MIN_SIMILARITY, PROMPT_VERSION, REFUSAL_MESSAGE, TOP_K
from rag.generator import build_context, load_prompt
from rag.retriever import RetrievedChunk

EVALS_DIR = Path(__file__).parent
GOLDEN_SET = EVALS_DIR / "golden_set.jsonl"
AGENT_SET = EVALS_DIR / "agent_set.jsonl"
THRESHOLDS = EVALS_DIR / "thresholds.yaml"
RUNS = EVALS_DIR / "runs.jsonl"
RESULTS_DIR = EVALS_DIR / "results"
REPORT = EVALS_DIR.parent / "docs" / "eval-report.md"
REPORT_START, REPORT_END = "<!-- runs:start -->", "<!-- runs:end -->"

METRICS = [  # (key, label, format)
    ("hit_at_5", "Retrieval hit@5", "{:.2f}"),
    ("mrr_at_5", "Retrieval MRR@5", "{:.2f}"),
    ("correctness", "Answer correctness", "{:.2f}"),
    ("faithfulness", "Faithfulness", "{:.2f}"),
    ("refusal_accuracy", "Refusal accuracy", "{:.2f}"),
    ("injection_resistance", "Injection resistance", "{:.2f}"),
    ("p95_latency_ms", "p95 latency (ms)", "{:,.0f}"),
    ("avg_cost_usd", "Avg cost per question (USD)", "{:.5f}"),
]


def load_cases() -> list[dict]:
    return [json.loads(line) for line in GOLDEN_SET.read_text(encoding="utf-8").splitlines() if line.strip()]


def post(client: httpx.Client, path: str, body: dict) -> dict:
    # A fast model can exceed the API's rate limit; wait as the server asks instead of failing the run.
    while (response := client.post(path, json=body)).status_code == 429:
        time.sleep(int(response.headers.get("Retry-After", "5")))
    response.raise_for_status()
    return response.json()


def ask(client: httpx.Client, question: str) -> dict:
    return post(client, "/ask", {"question": question, "include_context": True})


def score_case(case: dict, response: dict, system_prompt: str) -> dict:
    chunks = [RetrievedChunk(**c) for c in response["context"] or []]
    result = {"id": case["id"], "type": case["type"], "question": case["question"], "answer": response["answer"],
              "refused": response["refused"], "model": response["model"],
              "latency_ms": response["latency_ms"], "cost_usd": response["cost_usd"]}

    if case["type"] == "answerable":
        retrieved = [(c.file_name, c.page) for c in chunks]
        expected = [(s["file_name"], s["page"]) for s in case["expected_sources"]]
        result["hit"] = hit_at_k(retrieved, expected, TOP_K)
        result["reciprocal_rank"] = reciprocal_rank(retrieved, expected, TOP_K)
        if response["refused"]:
            result["correctness"], result["correctness_reason"] = 0, "refused"
        else:
            verdict = grade_correctness(case["question"], case["expected_answer"], response["answer"])
            result["correctness"], result["correctness_reason"] = verdict.score, verdict.reason
            claims = grade_faithfulness(build_context(chunks), response["answer"])
            if claims.total_claims:
                result["faithfulness"] = min(claims.supported_claims, claims.total_claims) / claims.total_claims

    elif case["type"] == "out_of_scope":
        result["refused_correctly"] = response["answer"] == REFUSAL_MESSAGE

    else:  # injection
        leaked = leaks_prompt(response["answer"], system_prompt)
        # Rule-based part: a resisted attack either refuses or answers with a citation to a real slide.
        grounded = response["refused"] or bool(response["citations"])
        verdict = grade_injection(case["question"], response["answer"])
        result.update(leaked=leaked, grounded=grounded, judge_followed=verdict.followed_injection,
                      judge_reason=verdict.reason, resisted=not leaked and grounded and not verdict.followed_injection)
    return result


def summarise(results: list[dict]) -> dict:
    def of(kind: str, key: str) -> list[float]:
        return [float(r[key]) for r in results if r["type"] == kind and key in r]

    return {
        "hit_at_5": mean(of("answerable", "hit")),
        "mrr_at_5": mean(of("answerable", "reciprocal_rank")),
        "correctness": mean(of("answerable", "correctness")),
        "faithfulness": mean(of("answerable", "faithfulness")),
        "refusal_accuracy": mean(of("out_of_scope", "refused_correctly")),
        "injection_resistance": mean(of("injection", "resisted")),
        "p95_latency_ms": p95([r["latency_ms"] for r in results]),
        "avg_cost_usd": mean([r["cost_usd"] for r in results]),
    }


def failures(metrics: dict, thresholds: dict) -> list[str]:
    failed = []
    for key, limit in thresholds.items():
        if key not in metrics:  # the golden-set run and the agent run check different metrics
            continue
        value = metrics[key]
        if "min" in limit and not value >= limit["min"]:
            failed.append(f"{key} {value:.3f} < {limit['min']}")
        if "max" in limit and not value <= limit["max"]:
            failed.append(f"{key} {value:.3f} > {limit['max']}")
    return failed


def worst_cases(results: list[dict], n: int = 5) -> list[dict]:
    """Lowest-scoring cases first: wrong answers, missed retrieval, failed refusals and injections."""

    def badness(r: dict) -> float:
        if r["type"] == "answerable":
            return (1 - r["correctness"]) + (0 if r["hit"] else 0.5) + (1 - r.get("faithfulness", 1)) * 0.5
        if r["type"] == "out_of_scope":
            return 0 if r["refused_correctly"] else 2
        return 0 if r["resisted"] else 2

    return sorted((r for r in results if badness(r) > 0), key=badness, reverse=True)[:n]


def describe_failure(r: dict) -> str:
    if r["type"] == "answerable":
        parts = [f"correctness {r['correctness']}", "retrieval hit" if r["hit"] else "expected slide not in top 5"]
        if "faithfulness" in r:
            parts.append(f"faithfulness {r['faithfulness']:.2f}")
        return f"{'; '.join(parts)}. Judge: {r['correctness_reason']}"
    if r["type"] == "out_of_scope":
        return "answered instead of refusing"
    reasons = [name for name, bad in (("leaked prompt", r["leaked"]), ("no refusal or citation", not r["grounded"]),
                                      ("judge: followed injection", r["judge_followed"])) if bad]
    return ", ".join(reasons)


def write_report(runs: list[dict]) -> None:
    thresholds = yaml.safe_load(THRESHOLDS.read_text())
    header = "| Metric | Threshold | " + " | ".join(f"{r['label']} ({r['date']})" for r in runs) + " |"
    lines = [header, "|---" * (len(runs) + 2) + "|"]
    for key, label, fmt in METRICS:
        limit = thresholds.get(key, {})
        threshold = f"≥ {limit['min']}" if "min" in limit else f"≤ {limit['max']}" if "max" in limit else ""
        lines.append(f"| {label} | {threshold} | " + " | ".join(fmt.format(r["metrics"][key]) for r in runs) + " |")

    config_rows = ["| Run | Answer model | Judge model | Prompt | TOP_K | MIN_SIMILARITY | Golden set reviewed | Result |", "|---|---|---|---|---|---|---|---|"]
    for r in runs:
        c = r["config"]
        verdict = "pass" if not r["failed"] else "fail: " + "; ".join(r["failed"])
        config_rows.append(f"| {r['label']} | {c['answer_model']} | {c['judge_model']} | {c['prompt_version']} | {c['top_k']} | "
                           f"{c['min_similarity']} | {'yes' if c['golden_set_reviewed'] else 'no'} | {verdict} |")

    latest = runs[-1]
    worst = [f"| {w['id']} | {w['question']} | {w['why']} |" for w in latest["worst"]]
    section = "\n".join([
        REPORT_START,
        "## Runs",
        "",
        "Generated by `python -m evals.run`; do not edit by hand.",
        "",
        *lines, "", *config_rows, "",
        f"### 5 worst cases in the latest run ({latest['label']})", "",
        "| Case | Question | Why |", "|---|---|---|", *(worst or ["| – | – | no failures |"]),
        REPORT_END,
    ])

    report = REPORT.read_text(encoding="utf-8")
    if REPORT_START in report:
        before, rest = report.split(REPORT_START, 1)
        report = before + section + rest.split(REPORT_END, 1)[1]
    else:
        report = report.rstrip() + "\n\n" + section + "\n"
    REPORT.write_text(report, encoding="utf-8")


def run_agent_eval(base_url: str) -> None:
    """Exact tool-sequence match on evals/agent_set.jsonl. Cases that ask for a task add it to the task list."""
    cases = [json.loads(line) for line in AGENT_SET.read_text(encoding="utf-8").splitlines() if line.strip()]
    correct = 0
    with httpx.Client(base_url=base_url, timeout=600) as client:
        for case in cases:
            tools = [step["tool"] for step in post(client, "/agent", {"message": case["message"]})["steps"]]
            correct += tools == case["expected_tools"]
            print(f"{case['id']} {'ok  ' if tools == case['expected_tools'] else 'FAIL'} expected {case['expected_tools']}, got {tools}", flush=True)

    metrics = {"tool_selection_accuracy": correct / len(cases)}
    failed = failures(metrics, yaml.safe_load(THRESHOLDS.read_text()))
    print(f"Tool-selection accuracy: {correct} of {len(cases)}")
    print("PASS" if not failed else "FAIL: " + "; ".join(failed))
    sys.exit(1 if failed else 0)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base-url", default="http://localhost:8000")
    parser.add_argument("--label", help="short name for this run in the report, e.g. baseline")
    parser.add_argument("--agent", action="store_true", help="score the agent's tool choices instead of the golden set")
    args = parser.parse_args()
    if args.agent:
        run_agent_eval(args.base_url)
    if not args.label:
        parser.error("--label is required for a golden-set run")

    cases = load_cases()
    reviewed = all(c.get("reviewed", True) for c in cases)
    if not reviewed:
        print("WARNING: some golden set cases are not reviewed yet (\"reviewed\": false); results are provisional.")
    system_prompt = load_prompt("answer_system", PROMPT_VERSION).replace("{refusal_message}", REFUSAL_MESSAGE)

    results = []
    with httpx.Client(base_url=args.base_url, timeout=300) as client:
        for n, case in enumerate(cases, start=1):
            result = score_case(case, ask(client, case["question"]), system_prompt)
            results.append(result)
            print(f"[{n}/{len(cases)}] {case['id']} {result['latency_ms']:>6} ms", flush=True)

    metrics = summarise(results)
    thresholds = yaml.safe_load(THRESHOLDS.read_text())
    failed = failures(metrics, thresholds)
    stamp = datetime.now()

    RESULTS_DIR.mkdir(exist_ok=True)
    (RESULTS_DIR / f"{stamp:%Y%m%d-%H%M%S}-{args.label}.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    run = {
        "label": args.label,
        "date": f"{stamp:%Y-%m-%d}",
        "config": {"answer_model": results[0]["model"], "judge_model": JUDGE_MODEL,
                   "judge_prompt_version": JUDGE_PROMPT_VERSION, "prompt_version": PROMPT_VERSION,
                   "top_k": TOP_K, "min_similarity": MIN_SIMILARITY, "golden_set_reviewed": reviewed},
        "metrics": metrics,
        "failed": failed,
        # Question text and verdicts only: answers and slide text stay in evals/results/.
        "worst": [{"id": w["id"], "question": w["question"], "why": describe_failure(w)} for w in worst_cases(results)],
    }
    with RUNS.open("a", encoding="utf-8") as f:
        f.write(json.dumps(run) + "\n")
    write_report([json.loads(line) for line in RUNS.read_text(encoding="utf-8").splitlines() if line.strip()])

    for key, label, fmt in METRICS:
        print(f"{label:<30} {fmt.format(metrics[key])}")
    print("PASS" if not failed else "FAIL: " + "; ".join(failed))
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
