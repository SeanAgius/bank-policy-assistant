"""OpenAI mode, with a stand-in for OpenAI so tests cost nothing and need no key."""

import json

import pytest

import agent
from app import config, openai_client
from app.answer import answer
from app.ingest import build_index


@pytest.fixture
def openai(tmp_path, monkeypatch):
    """Switch to OpenAI mode and record every call instead of sending it."""
    calls = []
    flags = []

    def post(path, body):
        calls.append((path, body))
        if path == "/embeddings":
            data = [{"index": i, "embedding": [1.0, 0.0]} for i in range(len(body["input"]))]
            return {"data": data}
        if path == "/moderations":
            return {"results": [{"flagged": body["input"] in flags}]}
        return {"choices": [{"message": {"content": "Within 60 days."}}]}

    monkeypatch.setattr(config, "LLM_PROVIDER", "openai")
    monkeypatch.setattr(config, "SEARCH_MODE", "vector")
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    monkeypatch.setattr(openai_client, "post", post)
    built = build_index(config.POLICIES_DIR, 800)
    (tmp_path / "index.json").write_text(json.dumps(built))
    assert built["embed_model"] == config.OPENAI_EMBED_MODEL
    calls.clear()
    return calls, flags


def paths(calls):
    return [path for path, _ in calls]


def test_answer_checks_safety_before_and_after_the_model(openai):
    calls, _ = openai
    result = answer("How long to dispute a card payment?", "staff")
    assert result["answer"] == "Within 60 days."
    assert paths(calls) == ["/moderations", "/embeddings", "/chat/completions", "/moderations"]
    chat = calls[2][1]
    assert chat["model"] == config.OPENAI_CHAT_MODEL and chat["reasoning_effort"] == "none"
    assert "temperature" not in chat


def test_unsafe_question_never_reaches_the_model(openai):
    calls, flags = openai
    flags.append("something nasty")
    result = answer("something nasty", "staff")
    assert result["refused"] and result["reason"] == "unsafe question"
    assert paths(calls) == ["/moderations"]


def test_unsafe_answer_is_not_returned(openai):
    _, flags = openai
    flags.append("Within 60 days.")
    result = answer("How long to dispute a card payment?", "staff")
    assert result["refused"] and result["reason"] == "unsafe answer" and not result["sources"]


def test_missing_key_is_explained(monkeypatch):
    monkeypatch.setattr(config, "OPENAI_API_KEY", "")
    with pytest.raises(RuntimeError, match=".env"):
        openai_client.post("/moderations", {})


def test_agent_calls_the_tool_then_answers(monkeypatch):
    call = {"id": "c1", "type": "function", "function": {
        "name": "ask_policy_assistant", "arguments": json.dumps({"question": "Chatbots?"})}}
    replies = [{"role": "assistant", "content": None, "tool_calls": [call]},
               {"role": "assistant", "content": "Never."}]
    seen = []

    def post(path, body):
        seen.append(json.loads(json.dumps(body)))
        return {"choices": [{"message": replies.pop(0)}]}

    monkeypatch.setattr(openai_client, "post", post)
    monkeypatch.setattr(agent, "ask_policy_assistant", lambda question: '{"answer": "Never"}')
    assert agent.run("My card 4111111111111111, can I paste it?") == "Never."
    assert "4111111111111111" not in json.dumps(seen)
    assert seen[1]["messages"][-1] == {"role": "tool", "tool_call_id": "c1", "content": '{"answer": "Never"}'}
