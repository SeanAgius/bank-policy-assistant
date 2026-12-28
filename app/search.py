"""Find the chunks that best match a question: python -m app.search "question" [user_role]"""

import json
import math
import sys

from app import azure_search, config
from app.embeddings import embed
from app.keyword_search import keyword_scores


def load_index() -> list[dict]:
    path = config.DATA_DIR / "index.json"
    if not path.exists():
        raise RuntimeError("No index yet. Run: python -m app.ingest")
    index = json.loads(path.read_text(encoding="utf-8"))
    # Vectors from different models cannot be compared, so refuse a stale index.
    wrong_model = config.LLM_PROVIDER != "fake" and index["embed_model"] != config.embed_model()
    if index["provider"] != config.LLM_PROVIDER or wrong_model:
        raise RuntimeError("The index was built with other settings. Run: python -m app.ingest")
    return index["chunks"]


def allowed(chunk: dict, user_role: str) -> bool:
    return chunk["audience"] in ("all", user_role)


def cosine(a: list[float], b: list[float]) -> float:
    """1 means the vectors point the same way, around 0 means unrelated."""
    lengths = math.hypot(*a) * math.hypot(*b)
    return sum(x * y for x, y in zip(a, b)) / lengths if lengths else 0.0


def best_first(chunks: list[dict], scores: list[float]) -> list[tuple[float, dict]]:
    return sorted(zip(scores, chunks), key=lambda pair: pair[0], reverse=True)


def by_vector(query: list[float], chunks: list[dict]) -> list[tuple[float, dict]]:
    return best_first(chunks, [cosine(query, chunk["embedding"]) for chunk in chunks])


def by_keyword(question: str, chunks: list[dict]) -> list[tuple[float, dict]]:
    ranked = best_first(chunks, keyword_scores(question, chunks))
    return [(score, chunk) for score, chunk in ranked if score > 0]


def combine(*rankings: list[tuple[float, dict]]) -> list[tuple[float, dict]]:
    """Reciprocal rank fusion: score by position, since the two score scales differ."""
    totals, found = {}, {}
    for ranking in rankings:
        for position, (_, chunk) in enumerate(ranking, start=1):
            key = id(chunk)
            totals[key] = totals.get(key, 0.0) + 1 / (60 + position)
            found[key] = chunk
    return best_first(list(found.values()), list(totals.values()))


def search_mode() -> str:
    if config.SEARCH_BACKEND == "azure":
        return "azure"  # Azure does keyword and vector together and merges them
    # fake mode has no model, so it can only match words
    if config.LLM_PROVIDER == "fake":
        return "keyword"
    if config.SEARCH_MODE not in ("vector", "keyword", "hybrid"):
        raise ValueError(f"SEARCH_MODE must be vector, keyword or hybrid, not {config.SEARCH_MODE!r}")
    return config.SEARCH_MODE


def search(question: str, user_role: str) -> list[dict]:
    """Return the TOP_K best chunks this role may read, best first."""
    mode = search_mode()
    if mode == "azure":
        vector = None if config.LLM_PROVIDER == "fake" else embed([question], "query")[0]
        found = azure_search.query(question, vector, user_role, config.TOP_K)
        # Azure has already filtered by role; check again rather than trust one lock
        return [
            {key: chunk[key] for key in ("file", "heading", "text", "score")}
            for chunk in found
            if allowed(chunk, user_role)
        ]
    # Filter before ranking, so restricted text never leaves this function.
    chunks = [chunk for chunk in load_index() if allowed(chunk, user_role)]
    if mode == "keyword":
        ranked = by_keyword(question, chunks)
    else:
        ranked = by_vector(embed([question], "query")[0], chunks)
        if mode == "hybrid":
            ranked = combine(ranked, by_keyword(question, chunks))
    return [
        {
            "file": chunk["file"],
            "heading": chunk["heading"],
            "text": chunk["text"],
            "score": score,
        }
        for score, chunk in ranked[: config.TOP_K]
    ]


def main() -> None:
    if len(sys.argv) < 2:
        sys.exit('Usage: python -m app.search "question" [user_role]')
    user_role = sys.argv[2] if len(sys.argv) > 2 else "staff"
    results = search(sys.argv[1], user_role)
    print(f"mode: {search_mode()}")
    if not results:
        print("no matches")
    for result in results:
        print(f"{result['score']:.3f}  {result['file']}  |  {result['heading']}")


if __name__ == "__main__":
    main()
