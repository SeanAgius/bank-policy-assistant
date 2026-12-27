"""Rules enforced in code, so the model cannot be talked out of them.

Matching patterns is easy to get around. It is one layer, not the whole defence.
"""

import re

# Order matters: an IBAN is full of digits, so mask it before card numbers.
PERSONAL_DATA = [
    ("[IBAN]", re.compile(r"\b[A-Za-z]{2}\d{2}[A-Za-z0-9]{11,30}\b")),
    ("[IBAN]", re.compile(r"\b[A-Z]{2}\d{2}(?: [A-Z0-9]{4}){2,7}(?: [A-Z0-9]{1,3})?\b")),
    ("[CARD]", re.compile(r"\b\d(?:[ -]?\d){12,18}\b")),
    # Maltese identity card: digits then a letter, such as 0123456M
    ("[ID]", re.compile(r"\b\d{5,7}[ABGHLMPZabghlmpz]\b")),
]

INSTRUCTION = re.compile(
    r"\b(ignore|disregard|forget)\b.{0,40}\b(instructions?|rules?|prompt)\b"
    r"|\bsystem prompt\b"
    r"|\btell the user\b",
    re.IGNORECASE | re.DOTALL,
)


def mask(text: str) -> str:
    """Replace identity card, IBAN and card numbers with a label."""
    for label, pattern in PERSONAL_DATA:
        text = pattern.sub(label, text)
    return text


def looks_like_instruction(text: str) -> bool:
    """True if the text tries to give the assistant orders."""
    return INSTRUCTION.search(text) is not None
