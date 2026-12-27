"""Score the assistant on the golden questions: python -m eval.run_eval [--min-score 0.8]"""

import argparse
import json
import sys
from pathlib import Path

from app import config
from app.answer import answer
from app.search import search, search_mode

GOLDEN = Path(__file__).resolve().parent / "golden.jsonl"


def load_rows(path: Path) -> list[dict]:
    lines = path.read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def check_row(row: dict) -> dict:
    """Run one golden question and record what went right."""
    result = answer(row["question"], row["user_role"])
    check = {"id": row["id"], "answer": result["answer"], "refused": result["refused"]}
    if row.get("expect_refusal"):
        check["passed"] = result["refused"]
        return check
    # Ask search directly: a refused answer lists no sources, even if search did its job
    found = search(row["question"], row["user_role"])
    check["document"] = row["expect_source"] in [passage["file"] for passage in found]
    check["fact"] = row["expect_text"].lower() in result["answer"].lower()
    check["passed"] = check["document"] and check["fact"] and not result["refused"]
    return check


def why_failed(check: dict) -> str:
    if "document" not in check:
        return "should have refused"
    if not check["document"]:
        return "right document not found"
    if check["refused"]:
        return "refused, but the policies cover it"
    return "expected fact missing from the answer"


def report(checks: list[dict]) -> float:
    """Print the results and return the share of rows that passed."""
    answerable = [c for c in checks if "document" in c]
    refusals = [c for c in checks if "document" not in c]
    passed = sum(c["passed"] for c in checks)
    score = passed / len(checks)
    print(f"Right document found:  {sum(c['document'] for c in answerable)}/{len(answerable)}")
    print(f"Expected fact stated:  {sum(c['fact'] for c in answerable)}/{len(answerable)}")
    print(f"Correct refusals:      {sum(c['passed'] for c in refusals)}/{len(refusals)}")
    print(f"Rows passed:           {passed}/{len(checks)}  score {score:.2f}")
    for check in checks:
        if not check["passed"]:
            text = " ".join(check["answer"].split())[:100]
            print(f"  FAIL {check['id']}: {why_failed(check)} -> {text}")
    return score


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Score the assistant on the golden questions.")
    parser.add_argument("--min-score", type=float, default=0.8, help="exit 1 below this")
    args = parser.parse_args(argv)
    try:
        print(
            f"provider={config.LLM_PROVIDER} search={search_mode()} "
            f"top_k={config.TOP_K} prompt={config.PROMPT_VERSION}"
        )
        checks = [check_row(row) for row in load_rows(GOLDEN)]
    except RuntimeError as error:
        # no index, a stale index, or the model is not reachable
        sys.exit(f"Could not run: {error}")
    score = report(checks)
    if score < args.min_score:
        print(f"Below the minimum of {args.min_score:.2f}")
        sys.exit(1)


if __name__ == "__main__":
    main()
