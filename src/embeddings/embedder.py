"""Embeddings: NVIDIA API by default, local fastembed model as switch.

Default path is the NVIDIA API (OpenAI-compatible embeddings endpoint):
the same NVIDIA_API_KEY the LLM calls use authenticates the embeddings
calls; the model is env-configurable (EMBEDDING_MODEL, default
nvidia/nemotron-3.5-embed-8b, 4096-dim). The 8b model requires an
`input_type`: "query" for search queries, "passage" for documents being
indexed. embed() defaults to "passage" (indexing); embed_one() uses
"query" (retrieval).

Local path (EMBEDDING_PROVIDER=local, added 2026-12-31 after NVIDIA's
embedding models went DEGRADED/EOL): BAAI/bge-small-en-v1.5 via
fastembed (ONNX, CPU, 384-dim), model files baked into the Docker image
under FASTEMBED_CACHE_PATH (default /app/models) so no download happens
at runtime. Queries use fastembed's query_embed (adds the bge query
instruction), documents use passage_embed. With the local provider set
EMBEDDING_DIM=384 and use a 384-dim Qdrant collection.

Both clients/models are imported lazily so importing this module never
needs the `openai`/`fastembed` packages (the CI test env doesn't install
them) and never makes a network call.
"""
import os

import numpy as np

from ..config import settings

EMBED_TIMEOUT_S = 120  # first NVIDIA call can be slow (cold start)


class Embedder:
    def __init__(self, model_name: str | None = None, dim: int | None = None):
        self.provider = (settings.embedding_provider or "nvidia").lower()
        if self.provider == "local":
            # Callers pass settings.embedding_model (the NVIDIA model id);
            # with the local provider the local model always wins.
            self.model_name = settings.local_embedding_model
        else:
            self.model_name = model_name or settings.embedding_model
        self._dim = dim if dim is not None else settings.embedding_dim
        self._client = None
        self._local_model = None

    def _get_client(self):
        if self._client is None:
            if not settings.nvidia_api_key:
                raise RuntimeError(
                    "NVIDIA_API_KEY is not set — embeddings need the NVIDIA API key"
                )
            from openai import OpenAI

            self._client = OpenAI(
                api_key=settings.nvidia_api_key,
                base_url=settings.nvidia_base_url,
                timeout=EMBED_TIMEOUT_S,
                max_retries=3,
            )
        return self._client

    def _get_local_model(self):
        if self._local_model is None:
            from fastembed import TextEmbedding

            self._local_model = TextEmbedding(
                model_name=self.model_name,
                cache_dir=os.environ.get("FASTEMBED_CACHE_PATH", "/app/models"),
            )
        return self._local_model

    @staticmethod
    def _normalize(vec) -> list[float]:
        arr = np.asarray(vec, dtype=np.float32)
        norm = np.linalg.norm(arr)
        if norm > 0:
            arr = arr / norm
        return arr.tolist()

    def embed(
        self,
        texts: list[str],
        batch_size: int = 64,
        input_type: str = "passage",
    ) -> list[list[float]]:
        """Embed texts -> L2-normalized vectors (cosine-ready).

        `input_type` is "passage" for documents being indexed, "query"
        for search queries.
        """
        if not texts:
            return []
        if self.provider == "local":
            model = self._get_local_model()
            if input_type == "query":
                vectors = model.query_embed(texts)
            else:
                vectors = model.passage_embed(texts)
            return [self._normalize(v) for v in vectors]
        client = self._get_client()
        out: list[list[float]] = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            resp = client.embeddings.create(
                model=self.model_name,
                input=batch,
                extra_body={"input_type": input_type},
            )
            for item in resp.data:
                out.append(self._normalize(item.embedding))
        return out

    def embed_one(self, text: str) -> list[float]:
        return self.embed([text], input_type="query")[0]

    @property
    def dim(self) -> int:
        return self._dim
