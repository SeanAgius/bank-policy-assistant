"""Settings, read from the environment (and from .env if there is one)."""

import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
POLICIES_DIR = ROOT / "policies"
DATA_DIR = ROOT / "data"

# override=False: a real environment variable beats the same line in .env
load_dotenv(ROOT / ".env", override=False)

CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "800"))
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "ollama")
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
EMBED_MODEL = os.getenv("EMBED_MODEL", "nomic-embed-text")
TOP_K = int(os.getenv("TOP_K", "3"))
SEARCH_MODE = os.getenv("SEARCH_MODE", "vector")  # vector, keyword or hybrid
CHAT_MODEL = os.getenv("CHAT_MODEL", "llama3.2")
PROMPT_VERSION = os.getenv("PROMPT_VERSION", "v1")
PROMPTS_DIR = ROOT / "prompts"
# vector search only: below this best score, do not even ask the model
MIN_SCORE = float(os.getenv("MIN_SCORE", "0.55"))
# OpenAI (LLM_PROVIDER=openai). The key has no default and lives only in .env
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
OPENAI_CHAT_MODEL = os.getenv("OPENAI_CHAT_MODEL", "gpt-6-luna")
OPENAI_EMBED_MODEL = os.getenv("OPENAI_EMBED_MODEL", "text-embedding-3-small")
# each embedding model scores on its own scale, so it needs its own limit
OPENAI_MIN_SCORE = float(os.getenv("OPENAI_MIN_SCORE", "0.25"))


# Where to search: local (the file under data/) or azure (Azure AI Search)
SEARCH_BACKEND = os.getenv("SEARCH_BACKEND", "local")
# Safety service: auto (OpenAI moderation in openai mode) or azure (Content Safety)
CONTENT_SAFETY = os.getenv("CONTENT_SAFETY", "auto")
AZURE_SEARCH_ENDPOINT = os.getenv("AZURE_SEARCH_ENDPOINT", "")
AZURE_SEARCH_KEY = os.getenv("AZURE_SEARCH_KEY", "")
AZURE_CONTENT_SAFETY_ENDPOINT = os.getenv("AZURE_CONTENT_SAFETY_ENDPOINT", "")
AZURE_CONTENT_SAFETY_KEY = os.getenv("AZURE_CONTENT_SAFETY_KEY", "")


def embed_model() -> str:
    return OPENAI_EMBED_MODEL if LLM_PROVIDER == "openai" else EMBED_MODEL


def min_score() -> float:
    return OPENAI_MIN_SCORE if LLM_PROVIDER == "openai" else MIN_SCORE
