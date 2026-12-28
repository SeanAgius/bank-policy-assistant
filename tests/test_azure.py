"""Azure Search and Content Safety, with stand-ins: no account or key needed."""

import pytest

from app import azure_client, config, content_safety
from app.answer import answer
from app.ingest import main as ingest


@pytest.fixture
def azure(tmp_path, monkeypatch):
    """Pretend to be both Azure services and record every request."""
    sent = []
    state = {"attack": False, "severity": 0, "hidden": []}
    rows = []

    def request(method, url, key_header, body=None):
        sent.append((method, url, body))
        if "docs/index" in url:
            rows[:] = body["value"]
            return {"value": [{"key": row["id"], "status": True} for row in rows]}
        if "docs/search" in url:
            # deliberately ignores the filter, to prove the app checks roles too
            found = [r for r in rows if "disput" in r["text"].lower() or r["audience"] != "all"]
            return {"value": [{**r, "@search.score": 0.03} for r in found[: body["top"]]]}
        if "text:analyze" in url:
            return {"categoriesAnalysis": [{"category": "Hate", "severity": state["severity"]}]}
        if "text:shieldPrompt" in url:
            flags = state["hidden"] or [False] * len(body["documents"])
            return {
                "userPromptAnalysis": {"attackDetected": state["attack"]},
                "documentsAnalysis": [{"attackDetected": flag} for flag in flags],
            }
        return {}

    monkeypatch.setattr(azure_client, "request", request)
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    monkeypatch.setattr(config, "SEARCH_BACKEND", "azure")
    monkeypatch.setattr(config, "CONTENT_SAFETY", "azure")
    for name in ("AZURE_SEARCH_ENDPOINT", "AZURE_CONTENT_SAFETY_ENDPOINT"):
        monkeypatch.setattr(config, name, "https://example.invalid/")
    for name in ("AZURE_SEARCH_KEY", "AZURE_CONTENT_SAFETY_KEY"):
        monkeypatch.setattr(config, name, "not-a-real-key")
    ingest()
    return sent, state


def test_ingest_rebuilds_the_index(azure):
    sent, _ = azure
    assert [method for method, _, _ in sent] == ["DELETE", "PUT", "POST"]


def test_search_filters_by_role_in_azure_and_again_here(azure):
    sent, _ = azure
    result = answer("How long does a customer have to dispute a card payment?", "staff")
    query = next(body for _, url, body in sent if "docs/search" in url)
    assert query["filter"] == "audience eq 'all' or audience eq 'staff'"
    assert result["sources"] and "credit-exceptions.md" not in str(result["sources"])


def test_a_role_cannot_break_out_of_the_filter(azure):
    sent, _ = azure
    answer("card disputes", "x' or audience ne 'x")
    query = next(body for _, url, body in sent if "docs/search" in url)
    assert query["filter"].endswith("audience eq 'x'' or audience ne ''x'")


def test_harmful_text_is_refused(azure):
    _, state = azure
    state["severity"] = 4
    assert answer("something", "staff")["reason"] == "unsafe question"


def test_prompt_attack_is_refused(azure):
    _, state = azure
    state["attack"] = True
    assert answer("How do I dispute a card payment?", "staff")["reason"] == "prompt attack"


def test_missing_settings_are_explained(monkeypatch):
    monkeypatch.setattr(config, "AZURE_CONTENT_SAFETY_KEY", "")
    with pytest.raises(RuntimeError, match=".env"):
        content_safety.harmful("hello")
