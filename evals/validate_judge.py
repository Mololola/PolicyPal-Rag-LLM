"""Check the correctness judge against trusted reference grades (P4-3).

1. python -m evals.validate_judge prepare
   Writes evals/results/judge-validation.csv with 10 answered cases from the latest run.
2. Fill reference_score with 0, 0.5 or 1 for each row, graded by a person (or another trusted grader;
   say which in docs/eval-report.md).
3. python -m evals.validate_judge check
   Re-grades the 10 answers with the configured judge (set JUDGE_MODEL to compare models) and prints
   how many agree with the reference. The plan requires at least 8 of 10.
"""

import csv
import json
import sys

from evals.judge import grade_correctness
from evals.run import GOLDEN_SET, RESULTS_DIR
from rag.config import JUDGE_MODEL

SHEET = RESULTS_DIR / "judge-validation.csv"
SAMPLE_SIZE = 10
TARGET = 8


def latest_results() -> list[dict]:
    files = sorted(RESULTS_DIR.glob("*-*.json"))
    if not files:
        sys.exit("No eval results yet: run python -m evals.run first.")
    return json.loads(files[-1].read_text(encoding="utf-8"))


def prepare() -> None:
    cases = map(json.loads, GOLDEN_SET.read_text(encoding="utf-8").splitlines())
    expected = {c["id"]: c["expected_answer"] for c in cases if c["type"] == "answerable"}
    answered = [r for r in latest_results() if r["type"] == "answerable" and not r["refused"]]
    # Spread the sample across the run instead of taking the first lectures only.
    sample = answered[:: max(1, len(answered) // SAMPLE_SIZE)][:SAMPLE_SIZE]
    with SHEET.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["id", "question", "expected_answer", "answer", "reference_score"])
        for r in sample:
            writer.writerow([r["id"], r["question"], expected[r["id"]], r["answer"], ""])
    print(f"Wrote {len(sample)} cases to {SHEET}. Fill in reference_score, then run: python -m evals.validate_judge check")


def check() -> None:
    with SHEET.open(newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    missing = [r["id"] for r in rows if not r["reference_score"].strip()]
    if missing:
        sys.exit(f"Fill in reference_score for: {', '.join(missing)}")

    agree = 0
    for r in rows:
        verdict = grade_correctness(r["question"], r["expected_answer"], r["answer"])
        same = float(r["reference_score"]) == float(verdict.score)
        agree += same
        print(f"{r['id']}: reference {r['reference_score']:>3}, judge {verdict.score:>3}  {'agree' if same else 'DISAGREE'}  {verdict.reason}")
    print(f"{JUDGE_MODEL}: {agree} of {len(rows)} agree ({'meets' if agree >= TARGET else 'below'} the {TARGET} of 10 target)")


if __name__ == "__main__":
    {"prepare": prepare, "check": check}.get(sys.argv[1] if len(sys.argv) > 1 else "", lambda: sys.exit(__doc__))()
