"""
src/document_loader.py
-----------------------
Loads all regulatory documents from data/legal_docs/ into a unified
list of raw text documents ready for chunking.

Supports:
  - PDF  → pypdf
  - HTML → BeautifulSoup (strips tags, keeps structure)
  - TXT  → direct read

Each loaded document becomes a dict:
  {
    "doc_id":   "visa_core_rules",
    "source":   "01_visa_core_rules.pdf",
    "text":     "...",
    "metadata": { "filename": "...", "type": "pdf", "jurisdiction": "global" }
  }
"""

import re
from pathlib import Path
from typing import List, Dict, Any

# ── Document metadata registry ─────────────────────────────────────────────
# Maps filename → metadata for retrieval display and jurisdiction filtering
DOC_REGISTRY = {
    "01_visa_core_rules.pdf": {
        "doc_id": "visa_core_rules",
        "source_name": "Visa Core Rules & Product Service Rules",
        "jurisdiction": "global",
        "authority": "Visa Inc.",
        "type": "pdf",
    },
    "02_regulation_e_12cfr1005.html": {
        "doc_id": "regulation_e",
        "source_name": "Regulation E — 12 CFR Part 1005",
        "jurisdiction": "US",
        "authority": "CFPB / Federal Reserve",
        "type": "html",
    },
    "03_cfpb_reg_e_faq.pdf": {
        "doc_id": "cfpb_reg_e_faq",
        "source_name": "CFPB Regulation E FAQ",
        "jurisdiction": "US",
        "authority": "CFPB",
        "type": "pdf",
    },
    "04_psd2_directive_eu.html": {
        "doc_id": "psd2_directive",
        "source_name": "EU PSD2 Directive 2015/2366",
        "jurisdiction": "EU",
        "authority": "European Commission",
        "type": "html",
    },
    "05_visa_compelling_evidence_3.pdf": {
        "doc_id": "visa_ce30",
        "source_name": "Visa Compelling Evidence 3.0 Guide",
        "jurisdiction": "global",
        "authority": "Visa Inc.",
        "type": "pdf",
    },
    "06_visa_chargeback_reason_codes.txt": {
        "doc_id": "chargeback_codes",
        "source_name": "Visa Chargeback Reason Code Taxonomy",
        "jurisdiction": "global",
        "authority": "Visa Inc.",
        "type": "txt",
    },
}


def _load_pdf(path: Path) -> str:
    """Extract text from PDF using pypdf."""
    try:
        from pypdf import PdfReader
        reader = PdfReader(str(path))
        pages = []
        for i, page in enumerate(reader.pages):
            text = page.extract_text() or ""
            if text.strip():
                pages.append(f"[Page {i + 1}]\n{text}")
        return "\n\n".join(pages)
    except Exception as e:
        print(f"  ⚠  PDF load error for {path.name}: {e}")
        return ""


def _load_html(path: Path) -> str:
    """Extract meaningful text from HTML, preserving structure."""
    try:
        from bs4 import BeautifulSoup
        html = path.read_text(encoding="utf-8", errors="replace")
        soup = BeautifulSoup(html, "lxml")

        # Remove navigation, scripts, styles
        for tag in soup(["script", "style", "nav", "footer", "header",
                          "aside", "noscript", "meta", "link"]):
            tag.decompose()

        # Extract text while preserving heading structure
        lines = []
        for elem in soup.find_all(["h1", "h2", "h3", "h4", "p", "li", "td", "div"]):
            text = elem.get_text(separator=" ", strip=True)
            if len(text) > 30:  # skip short nav fragments
                tag = elem.name
                if tag in ("h1", "h2", "h3", "h4"):
                    lines.append(f"\n=== {text} ===\n")
                else:
                    lines.append(text)

        raw = "\n".join(lines)
        return _clean_text(raw)
    except Exception as e:
        print(f"  ⚠  HTML load error for {path.name}: {e}")
        return ""


def _load_txt(path: Path) -> str:
    """Load plain text file."""
    return path.read_text(encoding="utf-8", errors="replace")


def _clean_text(text: str) -> str:
    """
    Normalize whitespace, remove control chars, collapse blank lines.
    Keeps structure (double newlines = paragraph breaks).
    """
    # Remove control characters except newlines and tabs
    text = re.sub(r"[^\x09\x0A\x0D\x20-\x7E\u00A0-\uFFFF]", " ", text)
    # Collapse multiple spaces (but not newlines)
    text = re.sub(r"[ \t]+", " ", text)
    # Collapse 3+ newlines to 2
    text = re.sub(r"\n{3,}", "\n\n", text)
    # Remove lines that are just whitespace
    lines = [ln.rstrip() for ln in text.split("\n")]
    text = "\n".join(lines)
    return text.strip()


def load_all_documents(docs_dir: str = "data/legal_docs") -> List[Dict[str, Any]]:
    """
    Load all regulatory documents from docs_dir.

    Returns a list of document dicts ready for chunking.
    """
    docs_path = Path(docs_dir)
    if not docs_path.exists():
        raise FileNotFoundError(
            f"Legal docs directory not found: {docs_path.resolve()}\n"
            "Run: python scripts/download_docs.py"
        )

    documents = []
    loaders = {".pdf": _load_pdf, ".html": _load_html, ".txt": _load_txt}

    for filename, meta in DOC_REGISTRY.items():
        file_path = docs_path / filename
        if not file_path.exists():
            print(f"  ⚠  Missing: {filename}  (run scripts/download_docs.py)")
            continue

        ext = file_path.suffix.lower()
        loader = loaders.get(ext)
        if not loader:
            print(f"  ⚠  Unsupported file type: {filename}")
            continue

        print(f"  Loading: {filename} ...", end=" ", flush=True)
        raw_text = loader(file_path)
        clean = _clean_text(raw_text)

        if len(clean) < 100:
            print(f"⚠  Very short ({len(clean)} chars) — check file")
            continue

        documents.append({
            "doc_id":   meta["doc_id"],
            "source":   filename,
            "text":     clean,
            "metadata": {
                "filename":     filename,
                "source_name":  meta["source_name"],
                "jurisdiction": meta["jurisdiction"],
                "authority":    meta["authority"],
                "file_type":    meta["type"],
                "char_count":   len(clean),
            },
        })
        print(f"✓  {len(clean):,} chars")

    print(f"\n  Loaded {len(documents)} documents")
    return documents
