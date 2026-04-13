"""
src/embedder.py
----------------
Generates embeddings using sentence-transformers all-MiniLM-L6-v2.

WHY all-MiniLM-L6-v2 instead of bge-large-en-v1.5:
┌─────────────────────┬──────────────────────┬──────────────────────┐
│ Property            │ bge-large-en-v1.5    │ all-MiniLM-L6-v2     │
├─────────────────────┼──────────────────────┼──────────────────────┤
│ Download size       │ 1.3 GB               │ 80 MB   ← winner     │
│ RAM usage           │ ~2.5 GB              │ ~200 MB ← winner     │
│ Embedding dim       │ 1024                 │ 384     (sufficient) │
│ CPU inference/batch │ ~8 sec               │ ~0.3 sec ← winner    │
│ GPU required        │ Recommended          │ No      ← winner     │
│ MTEB score          │ 63.6                 │ 56.3                 │
└─────────────────────┴──────────────────────┴──────────────────────┘

For a 5,000-chunk regulatory corpus on an 8GB laptop, all-MiniLM-L6-v2
is the correct choice. The accuracy difference (~7 MTEB points) is far
outweighed by the 16x size reduction and 26x speed advantage on CPU.

At 5,000 chunks, retrieval accuracy is determined more by chunking
quality and query construction than by embedding dimensionality.
The 384-dim model is more than sufficient for this use case.
"""

import os
import numpy as np
from typing import List, Dict, Any

MODEL_NAME = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")


class LegalEmbedder:
    """
    CPU-friendly embedder using all-MiniLM-L6-v2.
    Lazy-loads the model on first use — startup is instant.
    Model stays in memory for the lifetime of the pipeline object.
    """

    def __init__(self, model_name: str = MODEL_NAME):
        self.model_name = model_name
        self._model = None
        self.dim = 384  # all-MiniLM-L6-v2 fixed dimension
        print(f"  Embedder: {model_name}  (384-dim, CPU-only, ~80 MB)")

    def _load(self):
        if self._model is None:
            print(f"\n  Loading embedding model...")
            print("  First run: downloads ~80 MB to ~/.cache/huggingface/")
            print("  Subsequent runs: loads from cache in ~1 second\n")
            from sentence_transformers import SentenceTransformer
            # Force CPU — never needs GPU for this model
            self._model = SentenceTransformer(self.model_name, device="cpu")
            self._model.to("cpu")
            print(f"  ✓ Model ready  |  dim={self.dim}  |  device=cpu")

    def embed_documents(
        self,
        texts: List[str],
        batch_size: int = 64,
        show_progress: bool = True,
    ) -> np.ndarray:
        """
        Embed a list of document chunk texts.

        Returns np.ndarray of shape (N, 384), L2-normalised.
        Normalised embeddings → cosine similarity = dot product (fast in FAISS).
        """
        self._load()
        vecs = self._model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=show_progress,
            normalize_embeddings=True,  # L2-norm → cosine via dot product
            convert_to_numpy=True,
        )
        return vecs.astype(np.float32)  # FAISS requires float32

    def embed_query(self, query: str) -> np.ndarray:
        """
        Embed a single search query.
        Returns np.ndarray of shape (384,), L2-normalised.

        Note: all-MiniLM-L6-v2 is a symmetric model — no instruction prefix
        needed (unlike BGE asymmetric models). Documents and queries are
        embedded identically.
        """
        self._load()
        vec = self._model.encode(
            [query],
            normalize_embeddings=True,
            convert_to_numpy=True,
        )
        return vec[0].astype(np.float32)

    def embed_chunks(
        self,
        chunks: List[Dict[str, Any]],
        batch_size: int = 64,
    ) -> np.ndarray:
        """Embed a list of chunk dicts. Returns shape (N, 384)."""
        texts = [c["text"] for c in chunks]
        return self.embed_documents(texts, batch_size=batch_size)
