"""
src/vector_store.py
--------------------
FAISS-based local vector store for regulatory document chunks.

WHY FAISS instead of ChromaDB for this free/low-resource setup:
┌──────────────────┬───────────────────────┬──────────────────────┐
│ Property         │ ChromaDB              │ FAISS (this file)    │
├──────────────────┼───────────────────────┼──────────────────────┤
│ Storage          │ SQLite + hnswlib       │ Single .faiss file   │
│ RAM (5k chunks)  │ ~300 MB               │ ~8 MB    ← winner    │
│ Load time        │ ~2 sec                │ ~100 ms  ← winner    │
│ Install size     │ ~400 MB               │ ~20 MB   ← winner    │
│ Metadata filter  │ Built-in              │ JSON sidecar file    │
│ Persistence      │ Auto                  │ Manual save/load     │
│ Server needed    │ No                    │ No       ← both ok   │
└──────────────────┴───────────────────────┴──────────────────────┘

For 5,000 chunks at 384 dimensions:
  Index size on disk: 5000 × 384 × 4 bytes = ~7.5 MB
  RAM footprint: ~8 MB
  Search time (top-5): < 1 ms

Architecture:
  legal_index.faiss  — FAISS IndexFlatIP (inner product = cosine on L2-norm vecs)
  legal_meta.json    — parallel list of chunk metadata dicts
  Index position i   ↔ metadata[i]  (strict positional correspondence)

FAISS IndexFlatIP chosen over IndexIVFFlat because:
  - At 5k chunks, flat exact search is faster than IVF approximate search
  - No training required (IVF needs train() call)
  - Deterministic results (no quantisation error)
  - Memory is negligible at this scale
"""

import os
import json
import numpy as np
from typing import List, Dict, Any, Optional
from pathlib import Path


class LegalVectorStore:
    """
    FAISS flat index with JSON metadata sidecar.
    Designed for 8GB RAM laptops — zero server, minimal dependencies.
    """

    def __init__(
        self,
        index_path: str = "vector_db/legal_index.faiss",
        meta_path:  str = "vector_db/legal_meta.json",
        dim:        int = 384,  # all-MiniLM-L6-v2 dimension
    ):
        self.index_path = Path(index_path)
        self.meta_path  = Path(meta_path)
        self.dim        = dim
        self._index     = None   # faiss.Index
        self._meta: List[Dict]  = []   # parallel metadata list

    # ── Build / load ──────────────────────────────────────────────────────────

    def _build_empty_index(self):
        """Create a fresh FAISS IndexFlatIP (inner product = cosine for L2-normalised)."""
        import faiss
        self._index = faiss.IndexFlatIP(self.dim)
        self._meta  = []

    def add_chunks(
        self,
        chunks:     List[Dict[str, Any]],
        embeddings: np.ndarray,
    ) -> None:
        """
        Add chunks and their embeddings to the FAISS index.

        Embeddings MUST be L2-normalised (done by LegalEmbedder).
        Saved automatically after adding.

        Args:
            chunks:     List of chunk dicts (chunk_id, text, metadata)
            embeddings: np.ndarray shape (N, 384), float32, L2-normalised
        """
        import faiss

        if self._index is None:
            self._build_empty_index()

        # FAISS requires float32
        vecs = embeddings.astype(np.float32)
        if vecs.ndim == 1:
            vecs = vecs.reshape(1, -1)

        self._index.add(vecs)

        # Store metadata parallel to index positions
        for chunk in chunks:
            flat_meta = {}
            for k, v in chunk["metadata"].items():
                flat_meta[k] = str(v) if not isinstance(v, (str, int, float, bool)) else v
            self._meta.append({
                "chunk_id": chunk["chunk_id"],
                "text":     chunk["text"],
                **flat_meta,
            })

        self.save()
        print(f"\n  ✓ FAISS index: {self._index.ntotal} vectors stored")
        print(f"    Index file : {self.index_path}")
        print(f"    Meta file  : {self.meta_path}")
        print(f"    RAM usage  : ~{self._index.ntotal * self.dim * 4 // 1024} KB")

    def save(self) -> None:
        """Persist index and metadata to disk."""
        import faiss
        self.index_path.parent.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self._index, str(self.index_path))
        self.meta_path.write_text(json.dumps(self._meta, ensure_ascii=False), encoding="utf-8")

    def load(self) -> bool:
        """
        Load index and metadata from disk.
        Returns True if loaded successfully, False if files don't exist.
        """
        if not self.index_path.exists() or not self.meta_path.exists():
            return False
        import faiss
        self._index = faiss.read_index(str(self.index_path))
        self._meta  = json.loads(self.meta_path.read_text(encoding="utf-8"))
        print(f"  ✓ FAISS index loaded: {self._index.ntotal} vectors  (~{self._index.ntotal * self.dim * 4 // 1024} KB)")
        return True

    # ── Search ────────────────────────────────────────────────────────────────

    def search(
        self,
        query_embedding: np.ndarray,
        top_k:          int = 5,
        jurisdiction:   Optional[str] = None,
        min_score:      float = 0.20,
    ) -> List[Dict[str, Any]]:
        """
        Retrieve the top-k most relevant chunks for a query.

        Uses FAISS IndexFlatIP (inner product).
        Since all vectors are L2-normalised, inner product = cosine similarity.

        Args:
            query_embedding: np.ndarray shape (384,), L2-normalised
            top_k:          Number of results to return
            jurisdiction:   Filter to "US" | "EU" | "global" (post-filter)
            min_score:      Minimum cosine similarity threshold (0–1)

        Returns:
            List of dicts: { chunk_id, text, score, metadata{} }
            Sorted by score descending.
        """
        if self._index is None or self._index.ntotal == 0:
            return []

        # Over-fetch to allow for post-filtering by jurisdiction
        fetch_k = min(top_k * 4, self._index.ntotal)
        q = query_embedding.astype(np.float32).reshape(1, -1)

        scores, indices = self._index.search(q, fetch_k)
        scores  = scores[0]   # shape (fetch_k,)
        indices = indices[0]  # shape (fetch_k,)

        results = []
        for score, idx in zip(scores, indices):
            if idx < 0:          # FAISS sentinel for "not enough results"
                continue
            if score < min_score:
                continue

            meta = self._meta[idx]
            chunk_jurisdiction = meta.get("jurisdiction", "global")

            # Jurisdiction filter: allow "global" docs always
            if jurisdiction and jurisdiction != "global":
                if chunk_jurisdiction not in (jurisdiction, "global"):
                    continue

            results.append({
                "chunk_id": meta.get("chunk_id", f"chunk_{idx}"),
                "text":     meta.get("text", ""),
                "score":    round(float(score), 4),
                "metadata": {k: v for k, v in meta.items()
                             if k not in ("chunk_id", "text")},
            })

            if len(results) >= top_k:
                break

        return results  # already sorted by score (FAISS returns descending)

    # ── Utils ─────────────────────────────────────────────────────────────────

    def is_populated(self) -> bool:
        """Return True if the index has been built and contains vectors."""
        if self._index is not None:
            return self._index.ntotal > 0
        return self.load() and self._index.ntotal > 0

    def get_stats(self) -> Dict[str, Any]:
        if self._index is None:
            self.load()
        n = self._index.ntotal if self._index else 0
        return {
            "total_chunks": n,
            "dimension":    self.dim,
            "index_path":   str(self.index_path),
            "meta_path":    str(self.meta_path),
            "size_kb":      n * self.dim * 4 // 1024,
        }

    def reset(self) -> None:
        """Delete the FAISS index and metadata, start fresh."""
        if self.index_path.exists():
            self.index_path.unlink()
        if self.meta_path.exists():
            self.meta_path.unlink()
        self._build_empty_index()
        print("  ✓ FAISS index reset")
