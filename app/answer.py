"""Search, then answer from what was found, or say "I don't know"."""

from app import config
from app.keyword_search import words
from app.llm import generate
from app.search import search

DONT_KNOW = "I don't know"
# fake mode: how much of the question the best passage must contain
MIN_WORD_SHARE = 0.5


def word_share(question: str, passage: dict) -> float:
    asked = set(words(question))
    present = set(words(f"{passage['heading']} {passage['text']}"))
    return len(asked & present) / len(asked) if asked else 0.0


def says_dont_know(text: str) -> bool:
    return DONT_KNOW.lower() in text.lower().replace("\u2019", "'")


def answer(question: str, user_role: str) -> dict:
    passages = search(question, user_role)
    if not passages:
        text = DONT_KNOW
    elif config.LLM_PROVIDER == "fake":
        # No model to judge the passage, so require enough shared words
        covered = word_share(question, passages[0]) >= MIN_WORD_SHARE
        text = passages[0]["text"] if covered else DONT_KNOW
    else:
        text = generate(question, passages)
    refused = says_dont_know(text)
    return {
        "answer": DONT_KNOW if refused else text,
        "sources": []
        if refused
        else [{"file": p["file"], "heading": p["heading"], "score": p["score"]} for p in passages],
        "refused": refused,
        "prompt_version": config.PROMPT_VERSION,
    }
