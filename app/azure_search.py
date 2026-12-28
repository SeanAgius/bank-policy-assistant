"""Azure AI Search as the index: upload the chunks, then hybrid search with a role filter."""

from app import azure_client, config

API_VERSION = "2026-04-01"
INDEX = "policies"


def call(method: str, path: str, body: dict | None = None) -> dict:
    if not (config.AZURE_SEARCH_ENDPOINT and config.AZURE_SEARCH_KEY):
        raise RuntimeError("Add AZURE_SEARCH_ENDPOINT and AZURE_SEARCH_KEY to .env")
    url = f"{config.AZURE_SEARCH_ENDPOINT.rstrip('/')}{path}?api-version={API_VERSION}"
    return azure_client.request(method, url, {"api-key": config.AZURE_SEARCH_KEY}, body)


def index_definition(dimensions: int) -> dict:
    """The index is a table: these are its columns."""
    fields = [
        {"name": "id", "type": "Edm.String", "key": True},
        {"name": "file", "type": "Edm.String"},
        {"name": "heading", "type": "Edm.String", "searchable": True},
        {"name": "audience", "type": "Edm.String", "filterable": True},
        {"name": "text", "type": "Edm.String", "searchable": True},
    ]
    definition = {"name": INDEX, "fields": fields}
    if dimensions:
        fields.append(
            {
                "name": "embedding",
                "type": "Collection(Edm.Single)",
                "searchable": True,
                "dimensions": dimensions,
                "vectorSearchProfile": "vectors",
            }
        )
        definition["vectorSearch"] = {
            "algorithms": [{"name": "nearest", "kind": "hnsw", "hnswParameters": {"metric": "cosine"}}],
            "profiles": [{"name": "vectors", "algorithm": "nearest"}],
        }
    return definition


def upload(chunks: list[dict]) -> None:
    """Rebuild the index from scratch, so removed or rejected text does not linger."""
    dimensions = len(chunks[0].get("embedding", []))
    call("DELETE", f"/indexes/{INDEX}")
    call("PUT", f"/indexes/{INDEX}", index_definition(dimensions))
    rows = [{"@search.action": "upload", "id": str(n), **chunk} for n, chunk in enumerate(chunks)]
    reply = call("POST", f"/indexes/{INDEX}/docs/index", {"value": rows})
    failed = [item["key"] for item in reply.get("value", []) if not item.get("status")]
    if failed:
        raise RuntimeError(f"Azure did not accept chunks: {', '.join(failed)}")


def role_filter(user_role: str) -> str:
    """Azure only searches what this role may read. Quotes are doubled so a role cannot break out."""
    role = user_role.replace("'", "''")
    return f"audience eq 'all' or audience eq '{role}'"


def query(question: str, vector: list[float] | None, user_role: str, top: int) -> list[dict]:
    body = {
        "search": question,  # keyword half
        "filter": role_filter(user_role),
        "select": "file,heading,audience,text",
        "top": top,
    }
    if vector:  # vector half; Azure merges the two rankings
        body["vectorQueries"] = [{"kind": "vector", "vector": vector, "fields": "embedding", "k": top}]
        body["vectorFilterMode"] = "preFilter"
    reply = call("POST", f"/indexes/{INDEX}/docs/search", body)
    return [{**item, "score": item["@search.score"]} for item in reply["value"]]
