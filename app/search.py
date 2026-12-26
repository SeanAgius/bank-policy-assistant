"""Find the chunks closest to a question: python -m app.search "question" [user_role]"""

import json
import math
import sys

from app import config
from app.embeddings import embed


def load_index() -> list[dict]:
    path = config.DATA_DIR / "index.json"
    if not path.exists():
        raise RuntimeError("No index yet. Run: python -m app.ingest")
    index = json.loads(path.read_text(encoding="utf-8"))
    # Vectors from different models cannot be compared, so refuse a stale index.
    wrong_model = config.LLM_PROVIDER != "fake" and index["embed_model"] != config.EMBED_MODEL
    if index["provider"] != config.LLM_PROVIDER or wrong_model:
        raise RuntimeError("The index was built with other settings. Run: python -m app.ingest")
    return index["chunks"]


def allowed(chunk: dict, user_role: str) -> bool:
    return chunk["audience"] in ("all", user_role)


def cosine(a: list[float], b: list[float]) -> float:
    """1 means the vectors point the same way, around 0 means unrelated."""
    lengths = math.hypot(*a) * math.hypot(*b)
    return sum(x * y for x, y in zip(a, b)) / lengths if lengths else 0.0


def rank(query: list[float], chunks: list[dict], user_role: str, top_k: int) -> list[dict]:
    """Return the top_k closest chunks this role may read, best first."""
    # Filter before ranking, so restricted text never leaves this function.
    results = [
        {
            "file": chunk["file"],
            "heading": chunk["heading"],
            "text": chunk["text"],
            "score": cosine(query, chunk["embedding"]),
        }
        for chunk in chunks
        if allowed(chunk, user_role)
    ]
    return sorted(results, key=lambda result: result["score"], reverse=True)[:top_k]


def vector_search(question: str, user_role: str) -> list[dict]:
    chunks = load_index()
    query = embed([question], "query")[0]
    return rank(query, chunks, user_role, config.TOP_K)


def main() -> None:
    if len(sys.argv) < 2:
        sys.exit('Usage: python -m app.search "question" [user_role]')
    user_role = sys.argv[2] if len(sys.argv) > 2 else "staff"
    for result in vector_search(sys.argv[1], user_role):
        print(f"{result['score']:.2f}  {result['file']}  |  {result['heading']}")


if __name__ == "__main__":
    main()
