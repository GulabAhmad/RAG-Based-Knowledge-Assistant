"""
Application configuration loaded from `.env` via pydantic-settings / python-dotenv.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_ROOT / ".env")


@dataclass(frozen=True)
class Settings:
    # Azure AI Foundry / OpenAI-compatible v1 endpoint
    azure_endpoint: str = os.getenv("AZURE_OPENAI_ENDPOINT", "")
    azure_api_key: str = os.getenv("AZURE_OPENAI_API_KEY", "")
    azure_api_version: str = os.getenv("AZURE_OPENAI_API_VERSION", "2025-11-13")
    chat_deployment: str = os.getenv("AZURE_OPENAI_CHAT_DEPLOYMENT", "gpt-5.1")
    embedding_deployment: str = os.getenv(
        "AZURE_OPENAI_EMBEDDING_DEPLOYMENT", "text-embedding-3-large"
    )

    # Paths
    project_root: Path = PROJECT_ROOT
    documents_dir: Path = PROJECT_ROOT / os.getenv("DOCUMENTS_DIR", "data/documents")
    vector_store_dir: Path = PROJECT_ROOT / os.getenv(
        "VECTOR_STORE_DIR", "data/vector_store"
    )
    metadata_manifest_path: Path = PROJECT_ROOT / os.getenv(
        "METADATA_MANIFEST_PATH", "data/metadata/metadata_manifest.json"
    )
    evaluation_dir: Path = PROJECT_ROOT / "evaluation"

    # Chunking defaults (updated after chunking experiment if needed)
    chunk_size: int = int(os.getenv("CHUNK_SIZE", "600"))
    chunk_overlap: int = int(os.getenv("CHUNK_OVERLAP", "100"))

    # Retrieval defaults
    default_retrieval_mode: str = os.getenv("DEFAULT_RETRIEVAL_MODE", "hybrid")
    default_top_k: int = int(os.getenv("DEFAULT_TOP_K", "5"))
    min_relevance_threshold: float = float(
        os.getenv("MIN_RELEVANCE_THRESHOLD", "0.25")
    )

    # API & CORS
    api_host: str = os.getenv("API_HOST", "0.0.0.0")
    api_port: int = int(os.getenv("API_PORT", "8000"))
    cors_origins: tuple[str, ...] = tuple(
        origin.strip()
        for origin in os.getenv(
            "CORS_ORIGINS", "http://localhost:3000,http://127.0.0.1:3000"
        ).split(",")
        if origin.strip()
    )


ROLE_HIERARCHY: dict[str, set[str]] = {
    "public": {"public"},
    "staff": {"public", "staff"},
    "admin": {"public", "staff", "admin"},
}


def get_allowed_roles(user_role: str) -> set[str]:
    """Return all document access_roles permitted for a given caller role."""
    normalized = (user_role or "public").strip().lower()
    if normalized not in ROLE_HIERARCHY:
        raise ValueError(
            f"Invalid role '{user_role}'. Allowed roles: {sorted(ROLE_HIERARCHY.keys())}"
        )
    return ROLE_HIERARCHY[normalized]


settings = Settings()
