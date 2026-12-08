from pathlib import Path
import os
from typing import Optional

from dotenv import load_dotenv

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "data"
SAMPLE_POLICIES_DIR = DATA_DIR / "sample_policies"
CONTROLS_PATH = DATA_DIR / "iso27001_controls.yaml"

SERVICE_NAME = "iso27001-llm-reviewer"
SERVICE_VERSION = "1.0.0"

UPLOAD_DIR = Path(os.getenv("UPLOAD_DIR", str(DATA_DIR / "uploaded")))
VECTORSTORE_DIR = Path(os.getenv("VECTORSTORE_DIR", str(BASE_DIR / "vectorstore")))

EMBEDDING_MODEL_NAME = os.getenv(
    "EMBEDDING_MODEL_NAME", "sentence-transformers/all-MiniLM-L6-v2"
)

OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")
OPENROUTER_BASE_URL = os.getenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1")
OPENROUTER_MODEL = os.getenv("OPENROUTER_MODEL", "anthropic/claude-3.5-haiku")

CHUNK_MAX_WORDS = int(os.getenv("CHUNK_MAX_WORDS", "220"))
CHUNK_OVERLAP_WORDS = int(os.getenv("CHUNK_OVERLAP_WORDS", "40"))
DEFAULT_TOP_K = int(os.getenv("DEFAULT_TOP_K", "5"))
MAX_UPLOAD_MB = int(os.getenv("MAX_UPLOAD_MB", "25"))


def get_upload_dir() -> Path:
    return Path(os.getenv("UPLOAD_DIR", str(UPLOAD_DIR)))


def get_vectorstore_dir() -> Path:
    return Path(os.getenv("VECTORSTORE_DIR", str(VECTORSTORE_DIR)))


def get_embedding_model_name() -> str:
    return os.getenv("EMBEDDING_MODEL_NAME", EMBEDDING_MODEL_NAME)


def get_openrouter_api_key() -> Optional[str]:
    val = os.getenv("OPENROUTER_API_KEY")
    if val is not None:
        return val.strip() or None
    return OPENROUTER_API_KEY.strip() if OPENROUTER_API_KEY else None


def get_openrouter_base_url() -> str:
    return os.getenv("OPENROUTER_BASE_URL", OPENROUTER_BASE_URL)


def get_openrouter_model() -> str:
    return os.getenv("OPENROUTER_MODEL", OPENROUTER_MODEL)
