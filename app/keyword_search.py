"""Rank chunks by the words they share with the question (a small version of BM25)."""

import math
import re
from collections import Counter

# Words too common to say anything about the topic
STOPWORDS = set(
    "a an and are as at be by can do does for from how i if in is it may me my of on or "
    "our should the their them to we what when which who with you your".split()
)


def words(text: str) -> list[str]:
    found = [w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in STOPWORDS]
    # crude plural handling, so "payslips" matches "payslip"
    return [w[:-1] if len(w) > 3 and w.endswith("s") and not w.endswith("ss") else w for w in found]


def keyword_scores(question: str, chunks: list[dict]) -> list[float]:
    """One score per chunk. 0 means no word in common."""
    documents = [Counter(words(f"{c['heading']} {c['text']}")) for c in chunks]
    if not documents:
        return []
    average = sum(sum(d.values()) for d in documents) / len(documents) or 1
    scores = [0.0] * len(documents)
    for word in set(words(question)):
        matches = sum(1 for d in documents if word in d)
        # a word found in few chunks says more than one found everywhere
        rarity = math.log(1 + (len(documents) - matches + 0.5) / (matches + 0.5))
        for i, document in enumerate(documents):
            count = document[word]
            length = sum(document.values()) / average
            # repeats help less each time, and long chunks get no unfair advantage
            scores[i] += rarity * count * 2.2 / (count + 1.2 * (0.25 + 0.75 * length))
    return scores
