"""Read the policies, cut them into chunks and save them: python -m app.ingest"""

import json
from pathlib import Path

from app import azure_search, config
from app.embeddings import embed
from app.guardrails import looks_like_instruction


def read_document(path: Path) -> tuple[dict, str]:
    """Split a policy file into its front matter (between the --- lines) and body."""
    text = path.read_text(encoding="utf-8")
    parts = text.split("---\n", 2)
    if len(parts) != 3 or parts[0]:
        raise ValueError(f"{path.name}: missing front matter")
    meta = dict(line.split(":", 1) for line in parts[1].splitlines() if ":" in line)
    meta = {key.strip(): value.strip() for key, value in meta.items()}
    # No guessing: a document that does not say who may read it is an error.
    if not meta.get("audience"):
        raise ValueError(f"{path.name}: missing audience")
    return meta, parts[2]


def split_sections(body: str) -> list[tuple[str, str]]:
    """Return (heading, text) for each '## ' section. The '# ' title is the fallback heading."""
    heading, lines, sections = "", [], []
    for line in body.splitlines():
        if line.startswith("## "):
            sections.append((heading, "\n".join(lines).strip()))
            heading, lines = line[3:].strip(), []
        elif line.startswith("# ") and not heading:
            heading = line[2:].strip()
        else:
            lines.append(line)
    sections.append((heading, "\n".join(lines).strip()))
    return [(heading, text) for heading, text in sections if text]


def split_long(text: str, size: int) -> list[str]:
    """Cut text into pieces of at most `size` characters, never inside a word."""
    pieces, current = [], ""
    for line in text.splitlines():
        separator = "\n"
        for word in line.split():
            candidate = f"{current}{separator}{word}" if current else word
            if current and len(candidate) > size:
                pieces.append(current)
                current = word
            else:
                current = candidate
            separator = " "
    if current:
        pieces.append(current)
    return pieces


def chunk_documents(folder: Path, size: int) -> list[dict]:
    chunks = []
    for path in sorted(folder.glob("*.md")):
        meta, body = read_document(path)
        for heading, text in split_sections(body):
            for piece in split_long(text, size):
                chunks.append(
                    {
                        "file": path.name,
                        "heading": heading,
                        "audience": meta["audience"],
                        "text": piece,
                    }
                )
    return chunks


def build_index(folder: Path, size: int) -> dict:
    """Chunk the documents and, unless the provider is fake, add a vector to each chunk."""
    chunks, skipped = [], []
    for chunk in chunk_documents(folder, size):
        # A policy states rules for staff. Orders aimed at the assistant stay out.
        if looks_like_instruction(f"{chunk['heading']}\n{chunk['text']}"):
            skipped.append(f"{chunk['file']} | {chunk['heading']}")
        else:
            chunks.append(chunk)
    index = {"provider": config.LLM_PROVIDER, "embed_model": None, "chunks": chunks, "skipped": skipped}
    # fake mode searches by keyword, so it needs no vectors
    if config.LLM_PROVIDER != "fake":
        texts = [f"{chunk['heading']}\n{chunk['text']}" for chunk in chunks]
        for chunk, vector in zip(chunks, embed(texts, "document")):
            chunk["embedding"] = vector
        index["embed_model"] = config.embed_model()
    return index


def main() -> None:
    index = build_index(config.POLICIES_DIR, config.CHUNK_SIZE)
    chunks = index["chunks"]
    config.DATA_DIR.mkdir(exist_ok=True)
    index_path = config.DATA_DIR / "index.json"
    index_path.write_text(json.dumps(index, indent=2), encoding="utf-8")
    files = {chunk["file"] for chunk in chunks}
    print(f"{len(chunks)} chunks from {len(files)} files written to {index_path} (provider: {config.LLM_PROVIDER})")
    if config.SEARCH_BACKEND == "azure":
        azure_search.upload(chunks)
        print(f"{len(chunks)} chunks uploaded to Azure AI Search")
    for name in index["skipped"]:
        print(f"SKIPPED suspicious passage: {name}")


if __name__ == "__main__":
    main()
