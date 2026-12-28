"""Turn text into vectors (lists of numbers) that are close when the meaning is close."""

import json
import urllib.error
import urllib.request

from app import config, openai_client


def embed(texts: list[str], kind: str) -> list[list[float]]:
    """One vector per text. kind is "document" (a policy chunk) or "query" (a question)."""
    if config.LLM_PROVIDER == "openai":
        reply = openai_client.post("/embeddings", {"model": config.embed_model(), "input": texts})
        return [item["embedding"] for item in sorted(reply["data"], key=lambda item: item["index"])]
    if config.LLM_PROVIDER != "ollama":
        raise ValueError(f"No embeddings for LLM_PROVIDER={config.LLM_PROVIDER!r}")
    # nomic models are trained to be told which side of the search a text is on
    if config.EMBED_MODEL.startswith("nomic-embed-text"):
        texts = [f"search_{kind}: {text}" for text in texts]
    request = urllib.request.Request(
        f"{config.OLLAMA_URL}/api/embed",
        data=json.dumps({"model": config.EMBED_MODEL, "input": texts}).encode(),
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(request, timeout=120) as response:
            return json.load(response)["embeddings"]
    except urllib.error.HTTPError as error:
        raise RuntimeError(
            f"Ollama refused the request ({error.code}). Try: ollama pull {config.EMBED_MODEL}"
        ) from error
    except urllib.error.URLError as error:
        raise RuntimeError(f"Cannot reach Ollama at {config.OLLAMA_URL}. Is it running?") from error
