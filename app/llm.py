"""Ask the chat model to answer from the passages, and nothing else."""

import json
import urllib.error
import urllib.request

from app import config, openai_client


def load_prompt() -> str:
    path = config.PROMPTS_DIR / f"answer_{config.PROMPT_VERSION}.md"
    return path.read_text(encoding="utf-8")


def format_passages(passages: list[dict]) -> str:
    return "\n\n".join(f"[{p['file']} | {p['heading']}]\n{p['text']}" for p in passages)


def messages(question: str, passages: list[dict]) -> list[dict]:
    return [
        {"role": "system", "content": load_prompt()},
        {
            "role": "user",
            "content": f"Passages:\n{format_passages(passages)}\n\nQuestion: {question}",
        },
    ]


def generate(question: str, passages: list[dict]) -> str:
    if config.LLM_PROVIDER == "openai":
        body = {
            "model": config.OPENAI_CHAT_MODEL,
            "messages": messages(question, passages),
            "reasoning_effort": "none",  # quick and cheap: the answer is in the passages
        }
        reply = openai_client.post("/chat/completions", body)
        return (reply["choices"][0]["message"]["content"] or "").strip()
    if config.LLM_PROVIDER != "ollama":
        raise RuntimeError(f"No chat model for LLM_PROVIDER={config.LLM_PROVIDER!r}")
    body = {
        "model": config.CHAT_MODEL,
        "messages": messages(question, passages),
        "stream": False,
        "options": {"temperature": 0},  # the same question should give the same answer
    }
    request = urllib.request.Request(
        f"{config.OLLAMA_URL}/api/chat",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(request, timeout=120) as response:
            return json.load(response)["message"]["content"].strip()
    except urllib.error.HTTPError as error:
        raise RuntimeError(
            f"Ollama refused the request ({error.code}). Try: ollama pull {config.CHAT_MODEL}"
        ) from error
    except urllib.error.URLError as error:
        raise RuntimeError(f"Cannot reach Ollama at {config.OLLAMA_URL}. Is it running?") from error
