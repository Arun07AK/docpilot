"""One interface for vector stores, so FAISS and Chroma swap by config.

Both stores receive pre-normalised vectors and return a similarity score in
[-1, 1] (cosine), so retrieval code and thresholds don't care which one runs.
"""

from __future__ import annotations

import hashlib
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class Hit:
    id: str
    score: float
    meta: dict
    text: str


def in_section(heading_path: str, section: str | None) -> bool:
    """True for the section itself and its subsections ("A > B" holds "A > B > C", not "A > Bc")."""
    return not section or heading_path == section or heading_path.startswith(section + " > ")


class VectorStore(ABC):
    name: str
    _version: str | None = None

    def version(self) -> str:
        """Fingerprint of the indexed text (ids are content hashes). Backends reset it in add and delete."""
        if self._version is None:
            self._version = hashlib.sha256("".join(sorted(self.ids())).encode()).hexdigest()[:16]
        return self._version

    @abstractmethod
    def add(self, chunks: list, vectors: np.ndarray) -> None: ...

    @abstractmethod
    def search(self, vector: np.ndarray, k: int) -> list[Hit]: ...

    @abstractmethod
    def ids(self) -> set[str]: ...

    @abstractmethod
    def delete(self, ids: list[str]) -> None: ...

    @abstractmethod
    def count(self) -> int: ...

    @abstractmethod
    def persist(self) -> None: ...

    @abstractmethod
    def all_meta(self) -> list[dict]: ...

    def get(self, ids: list[str]) -> list[Hit]:
        raise NotImplementedError

    def by_doc(self, doc_path: str, section: str | None = None) -> list[Hit]:
        raise NotImplementedError


def get_store(backend: str | None = None, path: Path | None = None) -> VectorStore:
    from docpilot.config import settings

    backend = backend or settings.vector_backend
    path = path or settings.index_dir(backend)
    if backend == "chroma":
        from docpilot.store.chroma_store import ChromaStore

        return ChromaStore(path)
    from docpilot.store.faiss_store import FaissStore

    return FaissStore(path)
