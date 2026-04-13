"""
ingest.py
----------
Builds the FAISS vector index from all regulatory documents.

Run ONCE before using the pipeline:
    python ingest.py

What it does:
  1. Loads documents from data/legal_docs/ (PDF, HTML, TXT)
  2. Chunks them into 400-token sections with 60-token overlap
  3. Embeds each chunk using all-MiniLM-L6-v2 (CPU, batch 64)
  4. Stores all embeddings in FAISS IndexFlatIP
  5. Saves index → vector_db/legal_index.faiss
  6. Saves metadata → vector_db/legal_meta.json

Time estimates on a normal laptop (8GB RAM, no GPU):
  Model download (first run):  ~30 seconds (80 MB)
  Embedding 3,000 chunks:      ~2-4 minutes on CPU
  Saving FAISS index:          < 1 second
  Total first run:             ~3-5 minutes

Subsequent runs (model cached):
  Embedding only:              ~2-4 minutes (CPU)
  Use --reset only if you want to rebuild from scratch.

Usage:
    python ingest.py                     # Normal run
    python ingest.py --reset             # Wipe and rebuild
    python ingest.py --stats             # Show current index stats
    python ingest.py --chunk-size 300    # Smaller chunks (more precise)
    python ingest.py --chunk-size 600    # Larger chunks (more context)
"""

import sys
import os
import time
import argparse
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.document_loader import load_all_documents
from src.chunker         import chunk_all_documents
from src.embedder        import LegalEmbedder
from src.vector_store    import LegalVectorStore


def main():
    parser = argparse.ArgumentParser(
        description="Build the FAISS legal knowledge base"
    )
    parser.add_argument("--reset",      action="store_true",
                        help="Delete existing index and rebuild from scratch")
    parser.add_argument("--stats",      action="store_true",
                        help="Show current index stats without rebuilding")
    parser.add_argument("--docs-dir",   default="data/legal_docs",
                        help="Path to regulatory documents directory")
    parser.add_argument("--index-path", default="vector_db/legal_index.faiss",
                        help="Output path for FAISS index file")
    parser.add_argument("--meta-path",  default="vector_db/legal_meta.json",
                        help="Output path for metadata JSON file")
    parser.add_argument("--chunk-size", type=int, default=400,
                        help="Tokens per chunk (default: 400)")
    parser.add_argument("--overlap",    type=int, default=60,
                        help="Token overlap between chunks (default: 60)")
    parser.add_argument("--batch-size", type=int, default=64,
                        help="Embedding batch size (default: 64 — safe for 8GB RAM)")
    args = parser.parse_args()

    print("\n" + "=" * 65)
    print("  Visa Legal RAG — FAISS Index Builder")
    print("  all-MiniLM-L6-v2 + FAISS (CPU-only, laptop-friendly)")
    print("=" * 65)

    store = LegalVectorStore(
        index_path=args.index_path,
        meta_path=args.meta_path,
    )

    # Stats-only mode
    if args.stats:
        if store.is_populated():
            stats = store.get_stats()
            print(f"\n  Total chunks : {stats['total_chunks']}")
            print(f"  Dimension    : {stats['dimension']}")
            print(f"  Index size   : {stats['size_kb']} KB on disk")
            print(f"  Index file   : {stats['index_path']}")
            print(f"  Meta file    : {stats['meta_path']}")
        else:
            print("\n  Index is empty. Run: python ingest.py")
        return

    # Reset mode
    if args.reset:
        print("\n  Resetting FAISS index...")
        store.reset()

    # Check if already populated
    if store.is_populated() and not args.reset:
        stats = store.get_stats()
        print(f"\n  Index already populated: {stats['total_chunks']} chunks")
        answer = input("  Re-ingest? This will rebuild the index. [y/N]: ").strip().lower()
        if answer != "y":
            print("  Skipped. Use --reset to force a full rebuild.")
            return
        store.reset()

    t_start = time.perf_counter()

    # ── Step 1: Load documents ─────────────────────────────────────────────
    print("\n[1/4] Loading regulatory documents...")
    docs = load_all_documents(docs_dir=args.docs_dir)

    if not docs:
        print("\n  ✗ No documents found in", args.docs_dir)
        print("  Run: python scripts/download_docs.py")
        sys.exit(1)

    print(f"      Loaded {len(docs)} documents")

    # ── Step 2: Chunk ──────────────────────────────────────────────────────
    print(f"\n[2/4] Chunking (size={args.chunk_size} tokens, overlap={args.overlap})...")
    chunks = chunk_all_documents(
        docs,
        chunk_size=args.chunk_size,
        overlap=args.overlap,
    )

    if not chunks:
        print("  ✗ No chunks generated. Check document content.")
        sys.exit(1)

    # ── Step 3: Embed ──────────────────────────────────────────────────────
    print(f"\n[3/4] Embedding {len(chunks)} chunks with all-MiniLM-L6-v2...")
    print("      First run: downloads 80 MB model to ~/.cache/huggingface/")
    print("      Subsequent runs: loads from cache in ~1 second")
    print(f"      Batch size: {args.batch_size}  |  CPU mode  |  ~0.3 sec/batch\n")

    embedder = LegalEmbedder()
    embeddings = embedder.embed_chunks(chunks, batch_size=args.batch_size)
    print(f"\n      ✓ Embeddings: shape {embeddings.shape}, dtype {embeddings.dtype}")

    # ── Step 4: Store in FAISS ─────────────────────────────────────────────
    print(f"\n[4/4] Storing in FAISS index...")
    store.add_chunks(chunks, embeddings)

    elapsed = time.perf_counter() - t_start
    stats   = store.get_stats()

    print("\n" + "=" * 65)
    print("  Ingestion Complete")
    print("=" * 65)
    print(f"  Documents loaded : {len(docs)}")
    print(f"  Chunks created   : {len(chunks)}")
    print(f"  Vectors stored   : {stats['total_chunks']}")
    print(f"  Index size       : {stats['size_kb']} KB on disk")
    print(f"  Time elapsed     : {elapsed:.1f}s")
    print(f"  Index file       : {stats['index_path']}")
    print()
    print("  Next step: python main.py")
    print("  With Groq: set GROQ_API_KEY in .env then python main.py --provider groq")
    print("=" * 65 + "\n")


if __name__ == "__main__":
    main()
