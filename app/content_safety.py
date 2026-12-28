"""Azure AI Content Safety: harmful content, and attempts to hijack the model."""

from app import azure_client, config

API_VERSION = "2024-09-01"
BLOCK_AT = 2  # severity is 0, 2, 4 or 6: block anything above "safe"


def call(operation: str, body: dict) -> dict:
    if not (config.AZURE_CONTENT_SAFETY_ENDPOINT and config.AZURE_CONTENT_SAFETY_KEY):
        raise RuntimeError("Add AZURE_CONTENT_SAFETY_ENDPOINT and AZURE_CONTENT_SAFETY_KEY to .env")
    url = f"{config.AZURE_CONTENT_SAFETY_ENDPOINT.rstrip('/')}/contentsafety/{operation}?api-version={API_VERSION}"
    key = {"Ocp-Apim-Subscription-Key": config.AZURE_CONTENT_SAFETY_KEY}
    return azure_client.request("POST", url, key, body)


def harmful(text: str) -> bool:
    reply = call("text:analyze", {"text": text})
    return any(item["severity"] >= BLOCK_AT for item in reply["categoriesAnalysis"])


def attacks(question: str, passages: list[str]) -> tuple[bool, list[bool]]:
    """Prompt Shields: is the question an attack, and which passages carry hidden orders?"""
    reply = call("text:shieldPrompt", {"userPrompt": question, "documents": passages})
    return (
        reply["userPromptAnalysis"]["attackDetected"],
        [item["attackDetected"] for item in reply["documentsAnalysis"]],
    )
