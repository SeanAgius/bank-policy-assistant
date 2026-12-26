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
