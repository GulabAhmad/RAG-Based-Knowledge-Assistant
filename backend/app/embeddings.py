"""
Azure AI Foundry Embeddings Wrapper (LangChain Embeddings Interface)
====================================================================
Wraps Azure AI Foundry's OpenAI-compatible `/openai/v1` embeddings endpoint,
batches requests cleanly, and tracks API call counts so we can verify zero
re-embedding of unchanged documents when reusing the persistent vector index.
"""

from __future__ import annotations

from typing import List

from langchain_core.embeddings import Embeddings
from openai import OpenAI

from backend.app.config import settings


class AzureFoundryEmbeddings(Embeddings):
    """LangChain-compatible embeddings client for Azure AI Foundry."""

    def __init__(
        self,
        endpoint: str | None = None,
        api_key: str | None = None,
        deployment: str | None = None,
        batch_size: int = 64,
    ) -> None:
        self.endpoint = endpoint or settings.azure_endpoint
        self.api_key = api_key or settings.azure_api_key
        self.deployment = deployment or settings.embedding_deployment
        self.batch_size = batch_size

        if not self.endpoint or not self.api_key:
            raise ValueError(
                "AZURE_OPENAI_ENDPOINT and AZURE_OPENAI_API_KEY must be set in .env"
            )

        self._client = OpenAI(
            base_url=self.endpoint,
            api_key=self.api_key,
            timeout=30.0,
            max_retries=3,
        )
        self.api_call_count: int = 0
        self.embedded_text_count: int = 0

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        if not texts:
            return []
        vectors: List[List[float]] = []
        for start in range(0, len(texts), self.batch_size):
            batch = [t if t.strip() else " " for t in texts[start : start + self.batch_size]]
            resp = self._client.embeddings.create(
                model=self.deployment,
                input=batch,
            )
            self.api_call_count += 1
            self.embedded_text_count += len(batch)
            # Preserve exact input ordering by index
            ordered = sorted(resp.data, key=lambda item: item.index)
            vectors.extend([item.embedding for item in ordered])
        return vectors

    def embed_query(self, text: str) -> List[float]:
        resp = self._client.embeddings.create(
            model=self.deployment,
            input=[text if text.strip() else " "],
        )
        self.api_call_count += 1
        self.embedded_text_count += 1
        return resp.data[0].embedding

    def reset_counters(self) -> None:
        self.api_call_count = 0
        self.embedded_text_count = 0
