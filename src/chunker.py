"""
src/chunker.py
--------------
Splits regulatory documents into overlapping chunks for embedding.

WHY this chunking strategy:
  - Regulatory text has natural section breaks (§, ===, Article N)
    We exploit these to split at semantic boundaries, not mid-sentence.
  - Chunk size 600 tokens (~450 words): large enough for a complete
    regulatory provision, small enough for precise retrieval.
  - Overlap 80 tokens: ensures a provision split across chunk boundaries
    is still fully retrievable.
  - Each chunk carries full metadata (source, section header, jurisdiction)
    so the LLM can cite the exact source.

Output per chunk:
  {
    "chunk_id":   "visa_core_rules_007",
    "text":       "...",
    "metadata": {
      "source_name": "Visa Core Rules & Product Service Rules",
      "jurisdiction": "global",
      "section":  "Section 11.3 Chargebacks",
      "doc_id":   "visa_core_rules",
      "chunk_idx": 7,
      "char_count": 412
    }
  }
"""

import re
from typing import List, Dict, Any

try:
    import tiktoken
    _TOKENIZER = tiktoken.get_encoding("cl100k_base")
    def count_tokens(text: str) -> int:
        return len(_TOKENIZER.encode(text))
except Exception:
    # Fallback: approximate 1 token ≈ 4 chars
    def count_tokens(text: str) -> int:
        return len(text) // 4


# ── Section heading patterns in regulatory text ────────────────────────────
# These mark natural split points
SECTION_PATTERNS = [
    re.compile(r"^={3,}.*={3,}$", re.MULTILINE),          # === HEADING ===
    re.compile(r"^\[Page \d+\]", re.MULTILINE),            # [Page N] PDF markers
    re.compile(r"^Article \d+", re.MULTILINE),              # Article 72
    re.compile(r"^§\s*\d+[\d\.]*", re.MULTILINE),          # §1005.11
    re.compile(r"^Section \d+[\d\.]*", re.MULTILINE),      # Section 11.3
    re.compile(r"^\d+\.\d+[\d\.]*\s+—", re.MULTILINE),    # 10.4 — Title
    re.compile(r"^SERIES \d+", re.MULTILINE),               # SERIES 10
    re.compile(r"^=== .+ ===$", re.MULTILINE),              # === SERIES 10 ===
]


def _find_section_header(text: str, start: int) -> str:
    """
    Look backwards from `start` to find the nearest section heading.
    Used to label chunks with their section context.
    """
    snippet = text[max(0, start - 500):start]
    lines = snippet.split("\n")
    for line in reversed(lines):
        line = line.strip()
        if len(line) > 5 and any(p.match(line) for p in SECTION_PATTERNS):
            return line[:120]
        if line.startswith("===") or line.startswith("Article") or line.startswith("§"):
            return line[:120]
    return ""


def _split_into_sections(text: str) -> List[str]:
    """
    Split document text at section boundaries.
    Falls back to paragraph splitting if no section markers found.
    """
    # Try to split at known section markers
    positions = set()
    for pattern in SECTION_PATTERNS:
        for m in pattern.finditer(text):
            positions.add(m.start())

    if len(positions) < 3:
        # No clear section structure — split at paragraph breaks
        return [p.strip() for p in re.split(r"\n{2,}", text) if p.strip()]

    # Split at section boundaries
    positions = sorted(positions)
    sections = []
    prev = 0
    for pos in positions:
        chunk = text[prev:pos].strip()
        if chunk:
            sections.append(chunk)
        prev = pos
    if prev < len(text):
        sections.append(text[prev:].strip())

    return [s for s in sections if s]


def _merge_short_sections(sections: List[str], min_tokens: int = 80) -> List[str]:
    """Merge very short sections into the next one to avoid tiny chunks."""
    merged = []
    buffer = ""
    for section in sections:
        if count_tokens(buffer + " " + section) < min_tokens:
            buffer = (buffer + "\n\n" + section).strip()
        else:
            if buffer:
                merged.append(buffer)
            buffer = section
    if buffer:
        merged.append(buffer)
    return merged


def chunk_document(
    doc: Dict[str, Any],
    chunk_size: int = 600,
    overlap: int = 80,
) -> List[Dict[str, Any]]:
    """
    Chunk a single document into token-bounded overlapping chunks.

    Strategy:
      1. Split at natural section boundaries (§, Article, ===)
      2. If a section is under chunk_size tokens → emit as single chunk
      3. If a section is over chunk_size tokens → sliding window sub-chunk
      4. Each chunk gets a section header label for citation
    """
    text = doc["text"]
    base_meta = doc["metadata"].copy()
    doc_id = doc["doc_id"]

    sections = _split_into_sections(text)
    sections = _merge_short_sections(sections)

    chunks = []
    chunk_idx = 0

    for section in sections:
        section_tokens = count_tokens(section)
        section_header = ""

        # Extract section header from first line
        first_line = section.split("\n")[0].strip()
        if len(first_line) > 5:
            section_header = first_line[:120]

        if section_tokens <= chunk_size:
            # Section fits in one chunk — emit directly
            chunks.append({
                "chunk_id": f"{doc_id}_{chunk_idx:04d}",
                "text": section,
                "metadata": {
                    **base_meta,
                    "doc_id": doc_id,
                    "section": section_header,
                    "chunk_idx": chunk_idx,
                    "char_count": len(section),
                    "token_count": section_tokens,
                },
            })
            chunk_idx += 1
        else:
            # Section too large — sliding window sub-chunk
            words = section.split()
            # Approximate: 1 token ≈ 0.75 words
            word_chunk = int(chunk_size * 0.75)
            word_overlap = int(overlap * 0.75)

            start = 0
            while start < len(words):
                end = min(start + word_chunk, len(words))
                chunk_text = " ".join(words[start:end])

                chunks.append({
                    "chunk_id": f"{doc_id}_{chunk_idx:04d}",
                    "text": chunk_text,
                    "metadata": {
                        **base_meta,
                        "doc_id": doc_id,
                        "section": section_header,
                        "chunk_idx": chunk_idx,
                        "char_count": len(chunk_text),
                        "token_count": count_tokens(chunk_text),
                    },
                })
                chunk_idx += 1

                if end >= len(words):
                    break
                start = end - word_overlap

    return chunks


def chunk_all_documents(
    documents: List[Dict[str, Any]],
    chunk_size: int = 600,
    overlap: int = 80,
) -> List[Dict[str, Any]]:
    """
    Chunk all loaded documents and return a flat list of chunks.
    """
    all_chunks = []
    for doc in documents:
        doc_chunks = chunk_document(doc, chunk_size, overlap)
        all_chunks.extend(doc_chunks)
        print(f"  Chunked: {doc['source']:40s} → {len(doc_chunks):3d} chunks")

    print(f"\n  Total chunks: {len(all_chunks)}")
    return all_chunks
