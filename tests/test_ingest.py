import pytest

from app import config
from app.ingest import build_index, chunk_documents, read_document, split_long


def test_one_chunk_per_section():
    chunks = chunk_documents(config.POLICIES_DIR, 800)
    headings = [c["heading"] for c in chunks if c["file"] == "card-disputes.md"]
    assert headings == ["Time limits", "What staff do", "Refunds"]


def test_audience_is_kept():
    chunks = chunk_documents(config.POLICIES_DIR, 800)
    audiences = {c["file"]: c["audience"] for c in chunks}
    assert audiences["credit-exceptions.md"] == "credit"
    assert audiences["home-loans.md"] == "all"


def test_long_text_is_cut_between_words():
    text = "one two three four five six seven"
    pieces = split_long(text, 10)
    assert all(len(piece) <= 10 for piece in pieces)
    assert " ".join(pieces) == text


def test_missing_audience_is_an_error(tmp_path):
    path = tmp_path / "bad.md"
    path.write_text("---\nversion: 1\n---\n## A\ntext\n")
    with pytest.raises(ValueError):
        read_document(path)


def test_fake_index_has_no_vectors():
    index = build_index(config.POLICIES_DIR, 800)
    assert index["provider"] == "fake"
    assert all("embedding" not in chunk for chunk in index["chunks"])
