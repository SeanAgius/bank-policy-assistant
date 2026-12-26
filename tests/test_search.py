import pytest

from app import config
from app.search import load_index, rank


def chunk(file, audience, vector):
    return {"file": file, "heading": "H", "text": "T", "audience": audience, "embedding": vector}


# Hand-made vectors, so no model is needed
CHUNKS = [
    chunk("far.md", "all", [0.0, 1.0]),
    chunk("near.md", "all", [1.0, 0.1]),
    chunk("secret.md", "credit", [1.0, 0.0]),
]


def test_closest_first_and_limited_to_top_k():
    results = rank([1.0, 0.0], CHUNKS, "staff", 1)
    assert [r["file"] for r in results] == ["near.md"]


def test_restricted_chunks_need_the_role():
    staff = [r["file"] for r in rank([1.0, 0.0], CHUNKS, "staff", 3)]
    credit = [r["file"] for r in rank([1.0, 0.0], CHUNKS, "credit", 3)]
    assert "secret.md" not in staff
    assert credit[0] == "secret.md"


def test_missing_index_is_explained(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    with pytest.raises(RuntimeError, match="app.ingest"):
        load_index()
