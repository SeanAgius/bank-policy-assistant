"""Search, then answer from what was found, or say "I don't know"."""

from app import config, content_safety, openai_client
from app.guardrails import looks_like_instruction, mask
from app.keyword_search import words
from app.llm import generate
from app.search import search, search_mode

DONT_KNOW = "I don't know"
# fake mode: how much of the question the best passage must contain
MIN_WORD_SHARE = 0.5


def word_share(question: str, passage: dict) -> float:
    asked = set(words(question))
    present = set(words(f"{passage['heading']} {passage['text']}"))
    return len(asked & present) / len(asked) if asked else 0.0


def says_dont_know(text: str) -> bool:
    return DONT_KNOW.lower() in text.lower().replace("\u2019", "'")


def weak_match(passages: list[dict]) -> bool:
    # Only vector scores are on a scale a fixed limit makes sense for
    return search_mode() == "vector" and passages[0]["score"] < config.min_score()


def unsafe(text: str) -> bool:
    # if the safety check itself fails, so does the request
    if config.CONTENT_SAFETY == "azure":
        return content_safety.harmful(text)
    return config.LLM_PROVIDER == "openai" and openai_client.flagged(text)


def reply(text: str, reason: str, passages: list[dict]) -> dict:
    refused = says_dont_know(text)
    return {
        "answer": DONT_KNOW if refused else text,
        "sources": []
        if refused
        else [{"file": p["file"], "heading": p["heading"], "score": p["score"]} for p in passages],
        "refused": refused,
        "reason": reason,  # for the log, not sent to the caller
        "prompt_version": config.PROMPT_VERSION,
    }


def answer(question: str, user_role: str) -> dict:
    # Mask first, so personal numbers never reach the search or the model
    question = mask(question)
    if looks_like_instruction(question):
        return reply(DONT_KNOW, "instruction in question", [])
    if unsafe(question):
        return reply(DONT_KNOW, "unsafe question", [])
    passages = search(question, user_role)
    if passages and config.CONTENT_SAFETY == "azure":
        attack, hidden = content_safety.attacks(question, [p["text"] for p in passages])
        if attack:
            return reply(DONT_KNOW, "prompt attack", [])
        passages = [p for p, bad in zip(passages, hidden) if not bad]
    if not passages:
        return reply(DONT_KNOW, "nothing found", [])
    if config.LLM_PROVIDER == "fake":
        # No model to judge the passage, so require enough shared words
        covered = word_share(question, passages[0]) >= MIN_WORD_SHARE
        text = passages[0]["text"] if covered else DONT_KNOW
    elif weak_match(passages):
        return reply(DONT_KNOW, "weak match", [])
    else:
        text = generate(question, passages)
        if unsafe(text):
            return reply(DONT_KNOW, "unsafe answer", [])
    reason = "not in passages" if says_dont_know(text) else "answered"
    return reply(text, reason, passages)
