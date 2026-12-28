"""Call OpenAI's REST API: one place for the key, the errors and nothing else."""

import json
import re
import urllib.error
import urllib.request

from app import config

BASE_URL = "https://api.openai.com/v1"


def post(path: str, body: dict) -> dict:
    """Send JSON to OpenAI and return the JSON reply."""
    if not config.OPENAI_API_KEY:
        raise RuntimeError("OPENAI_API_KEY is empty. Add it to .env")
    request = urllib.request.Request(
        f"{BASE_URL}{path}",
        data=json.dumps(body).encode(),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {config.OPENAI_API_KEY}",
        },
    )
    try:
        with urllib.request.urlopen(request, timeout=120) as response:
            return json.load(response)
    except urllib.error.HTTPError as error:
        raise RuntimeError(f"OpenAI refused the request ({error.code}): {reason(error)}") from error
    except urllib.error.URLError as error:
        raise RuntimeError(f"Cannot reach OpenAI: {error.reason}") from error


def reason(error: urllib.error.HTTPError) -> str:
    """OpenAI's own explanation, with anything that looks like a key removed."""
    try:
        message = json.load(error)["error"]["message"]
    except (ValueError, KeyError, TypeError):
        return "no explanation given"
    return re.sub(r"sk-[\w*-]+", "sk-***", message)


def flagged(text: str) -> bool:
    """Content safety: OpenAI's free moderation check (violence, hate, self-harm and so on)."""
    result = post("/moderations", {"model": "omni-moderation-latest", "input": text})
    return result["results"][0]["flagged"]
