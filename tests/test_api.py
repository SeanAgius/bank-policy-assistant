import pytest
from fastapi.testclient import TestClient

from app import config
from app.ingest import build_index
from app.main import app

client = TestClient(app)


@pytest.fixture(autouse=True)
def index(tmp_path, monkeypatch):
    """A fresh index of the real policies in a temporary folder."""
    import json

    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    monkeypatch.setattr(config, "TOP_K", 3)
    built = build_index(config.POLICIES_DIR, 800)
    (tmp_path / "index.json").write_text(json.dumps(built))


def ask(question, role="staff"):
    return client.post("/ask", json={"question": question, "user_role": role}).json()


def test_health_and_metrics():
    assert client.get("/health").json() == {"status": "ok"}
    assert "ask_requests_total" in client.get("/metrics").text


def test_answer_names_its_sources():
    result = ask("How long does a customer have to dispute a card payment?")
    assert "60 days" in result["answer"]
    assert result["sources"][0]["file"] == "card-disputes.md"
    assert result["refused"] is False
    assert result["prompt_version"] == config.PROMPT_VERSION


def test_uncovered_question_is_refused():
    result = ask("What is the exchange rate for US dollars today?")
    assert result["answer"] == "I don't know"
    assert result["refused"] is True
    assert result["sources"] == []


def test_credit_rules_only_for_credit():
    question = "What is the lowest deposit an exception allows?"
    assert ask(question)["refused"] is True
    assert "7 percent" in ask(question, "credit")["answer"]


def test_empty_question_is_rejected():
    response = client.post("/ask", json={"question": "", "user_role": "staff"})
    assert response.status_code == 422
