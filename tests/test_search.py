import json

import pytest

from app import config
from app.keyword_search import keyword_scores, words
from app.search import by_vector, combine, load_index, search


def chunk(file, audience, text, vector=None):
    return {"file": file, "heading": "H", "text": text, "audience": audience, "embedding": vector}


CHUNKS = [
    chunk("home.md", "all", "A deposit is needed for a home loan.", [0.0, 1.0]),
    chunk("card.md", "all", "Block the card if fraud is suspected.", [1.0, 0.1]),
    chunk("secret.md", "credit", "A lower deposit exception.", [1.0, 0.0]),
]


@pytest.fixture
def index(tmp_path, monkeypatch):
    data = {"provider": "fake", "embed_model": None, "chunks": CHUNKS}
    (tmp_path / "index.json").write_text(json.dumps(data))
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    monkeypatch.setattr(config, "TOP_K", 3)


def test_restricted_chunks_need_the_role(index):
    staff = [r["file"] for r in search("deposit exception", "staff")]
    credit = [r["file"] for r in search("deposit exception", "credit")]
    assert staff == ["home.md"]
    assert credit[0] == "secret.md"


def test_no_shared_words_means_no_results(index):
    assert search("exchange rate for dollars", "staff") == []


def test_plurals_match():
    assert words("payslips") == words("payslip")
    assert keyword_scores("deposits", CHUNKS)[0] > 0


def test_vector_ranking_puts_closest_first():
    assert by_vector([1.0, 0.0], CHUNKS[:2])[0][1]["file"] == "card.md"


def test_combine_rewards_appearing_in_both_lists():
    a, b, c = CHUNKS
    ranked = combine([(9, a), (8, b)], [(7, b), (6, c)])
    assert ranked[0][1] is b


def test_missing_index_is_explained(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    with pytest.raises(RuntimeError, match="app.ingest"):
        load_index()
