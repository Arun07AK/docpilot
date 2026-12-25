"""Local sentence-transformers embedder (free, offline after the first download).

`model.encode` is a blocking torch call. It runs in a worker thread via
asyncio.to_thread so the event loop keeps serving requests. Concurrency is 1
because torch already uses every core inside a single call.
"""

from __future__ import annotations

import asyncio
import threading

import numpy as np
import structlog

from docpilot.embed.base import Embedder

log = structlog.get_logger()
_models: dict[str, object] = {}
_lock = threading.Lock()


def _load(name: str):
    with _lock:
        if name not in _models:
            _models[name] = _open(name)
        return _models[name]


# Without these the model can still load, but as a different one: no sentence_bert_config.json means a
# 512-token window instead of 256, so different vectors. Missing weights or pooling files raise instead.
_NEEDED = ("modules.json", "sentence_bert_config.json", "tokenizer.json", "tokenizer_config.json")


def _open(name: str):
    """Load from the local Hugging Face cache when it is complete, otherwise through the Hub.

    By default every load asks the Hub about files it already has, so a restart with no network
    spent 70 s on retries before using the cache.
    """
    from huggingface_hub import try_to_load_from_cache
    from sentence_transformers import SentenceTransformer

    try:
        if all(isinstance(try_to_load_from_cache(name, f), str) for f in _NEEDED):
            return SentenceTransformer(name, device="cpu", local_files_only=True)
    except Exception as exc:  # half-downloaded cache, or `name` is a local folder: take the normal path
        log.info("embed.cache_incomplete", model=name, error=type(exc).__name__)
    return SentenceTransformer(name, device="cpu")


class LocalEmbedder(Embedder):
    def __init__(self, model_name: str, batch_size: int = 64, cache=None):
        super().__init__(batch_size=batch_size, concurrency=1, cache=cache)
        self.model_name = model_name
        self.name = f"local:{model_name}"
        self.dim = 384

    def warm(self) -> None:
        m = _load(self.model_name)
        self.dim = m.get_sentence_embedding_dimension()

    async def _embed_batch(self, texts: list[str]) -> np.ndarray:
        model = await asyncio.to_thread(_load, self.model_name)
        return await asyncio.to_thread(
            model.encode, texts, batch_size=self.batch_size, normalize_embeddings=True,
            convert_to_numpy=True, show_progress_bar=False)
