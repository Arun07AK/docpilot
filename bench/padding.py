"""How much of the embedding work is padding, and how much text the model never reads.

A transformer pads every text in a batch to the longest one. This runs the corpus
through the real embedder with the model call replaced by a counter, so it measures
the batches the code really builds. It counts in the model's own word pieces, after
the model's input limit (256 for MiniLM). Chunk sizes are counted with tiktoken,
which makes fewer tokens of the same text, so some chunks are longer than the limit
and are cut. Nothing is timed; it needs the corpus and the local model.
  python -m bench.padding
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import numpy as np

from docpilot.embed.base import get_embedder
from docpilot.embed.local import _load
from docpilot.ingest.pipeline import chunk_corpus

OUT = Path(__file__).parent / "results"


def main():
    emb = get_embedder("local")
    model = _load(emb.model_name)
    limit = model.max_seq_length

    def lengths(texts: list[str]) -> np.ndarray:
        return np.array([len(ids) for ids in model.tokenizer(texts, truncation=False)["input_ids"]])

    async def carried(texts: list[str], sort_by_length: bool) -> int:
        """Tokens the model multiplies through for these texts, padding included."""
        total = 0

        async def count(batch: list[str]) -> np.ndarray:
            nonlocal total
            total += int(np.minimum(lengths(batch), limit).max()) * len(batch)
            return np.ones((len(batch), emb.dim), dtype=np.float32)

        emb._embed_batch, emb.sort_by_length = count, sort_by_length
        await emb.embed(texts)
        return total

    rows = []
    for size, overlap in ((256, 32), (512, 64)):
        texts = [c.text for c in chunk_corpus(size, overlap, workers=1)[0]]
        full = lengths(texts)
        read = int(np.minimum(full, limit).sum())
        rows.append({"chunk_tokens": size, "chunks": len(texts), "batch_size": emb.batch_size, "model_limit": limit,
                     "padding_document_order": round(asyncio.run(carried(texts, False)) / read, 2),
                     "padding_sorted_by_length": round(asyncio.run(carried(texts, True)) / read, 2),
                     "chunks_cut": int((full > limit).sum()), "tokens": int(full.sum()), "tokens_cut": int(full.sum()) - read})
        print(rows[-1])
    (OUT / "padding.json").write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
