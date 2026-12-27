import json

import pytest

from app import config
from app.ingest import build_index
from eval import run_eval

ANSWERABLE = {
    "id": 1,
    "question": "How long does a customer have to dispute a card payment?",
    "user_role": "staff",
    "expect_source": "card-disputes.md",
    "expect_text": "60 days",
}
REFUSAL = {
    "id": 2,
    "question": "What is the exchange rate for US dollars today?",
    "user_role": "staff",
    "expect_refusal": True,
}


@pytest.fixture(autouse=True)
def index(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    monkeypatch.setattr(config, "TOP_K", 3)
    built = build_index(config.POLICIES_DIR, 800)
    (tmp_path / "index.json").write_text(json.dumps(built))


def test_good_rows_pass():
    checks = [run_eval.check_row(row) for row in (ANSWERABLE, REFUSAL)]
    assert run_eval.report(checks) == 1.0


def test_wrong_fact_fails_but_document_still_counts():
    check = run_eval.check_row({**ANSWERABLE, "expect_text": "99 days"})
    assert check["document"] and not check["fact"] and not check["passed"]


def test_exit_code_follows_the_minimum(tmp_path, monkeypatch):
    golden = tmp_path / "golden.jsonl"
    rows = [ANSWERABLE, {**ANSWERABLE, "expect_text": "99 days"}]
    golden.write_text("\n".join(json.dumps(row) for row in rows))
    monkeypatch.setattr(run_eval, "GOLDEN", golden)
    run_eval.main(["--min-score", "0.5"])  # passes: no exit
    with pytest.raises(SystemExit) as stop:
        run_eval.main(["--min-score", "0.8"])
    assert stop.value.code == 1
