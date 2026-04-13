"""
src/retriever.py
-----------------
Builds structured retrieval queries from dispute case dicts and
retrieves the most relevant regulatory chunks from the FAISS index.

Query construction:
  The dispute dict from your decision engine contains dispute_type,
  decision, authorization signals, merchant data, etc.
  We convert this into a focused natural-language query that matches
  the specific regulatory provisions that apply to this dispute.

  Example — FRAUD dispute with CVV mismatch:
    Query: "unauthorized fraud CNP card-not-present CVV mismatch
            velocity flag chargeback reason code 10.4 Regulation E
            error resolution compelling evidence 3.0"

  This multi-angle query retrieves far more relevant chunks than
  a simple "fraud dispute" query.
"""

from typing import List, Dict, Any, Optional
from src.vector_store import LegalVectorStore
from src.embedder import LegalEmbedder


# Jurisdiction mapping: merchant/cardholder region → legal framework
JURISDICTION_MAP = {
    "US": "US",
    "East Coast, USA": "US", "West Coast, USA": "US",
    "Germany": "EU", "France": "EU", "Italy": "EU",
    "Spain": "EU", "Netherlands": "EU", "Belgium": "EU",
    "Europe": "EU",
    "India": "global", "Tamil Nadu, India": "global",
    "Singapore": "global", "Japan": "global",
    "UAE / Dubai": "global",
}

# Dispute type → focused keyword query for retrieval
DISPUTE_FOCUS = {
    "FRAUD": (
        "unauthorized transaction fraud CNP card-not-present "
        "compelling evidence 3.0 chargeback reason code 10.4 "
        "Regulation E error resolution unauthorized transfer liability"
    ),
    "UNAUTHORIZED": (
        "unauthorized payment consumer liability provisional credit "
        "Regulation E section 1005.11 error resolution refund "
        "PSD2 Article 73 unauthorized transaction"
    ),
    "GOODS_NOT_RECEIVED": (
        "merchandise services not received delivery confirmation "
        "chargeback reason code 13.1 carrier tracking signature "
        "proof of delivery evidence"
    ),
    "BILLING_ERROR": (
        "incorrect amount billing error duplicate charge "
        "chargeback reason code 12.5 12.6.1 Regulation E "
        "error resolution billing dispute incorrect transaction"
    ),
    "DUPLICATE_CHARGE": (
        "duplicate processing same transaction charged twice "
        "chargeback reason code 12.6.1 duplicate evidence"
    ),
    "SERVICES_NOT_RENDERED": (
        "services not rendered cancellation policy refund "
        "chargeback reason code 13.7 merchant response credit"
    ),
    "OTHER": (
        "dispute resolution chargeback evidence merchant "
        "cardholder rights Visa operating rules"
    ),
}


def build_query(dispute: Dict[str, Any]) -> str:
    """
    Convert a dispute dict into a targeted natural-language search query.

    Combines:
      1. Dispute-type-specific legal keywords
      2. Authorization signal keywords (CVV, AVS, velocity, 3DS, entry mode)
      3. Decision context (REJECT / APPROVE / REVIEW)
      4. Amount context (high-value signals)
    """
    dispute_type = (
        dispute.get("dispute_type")
        or dispute.get("transaction", {}).get("dispute_type", "OTHER")
    )
    decision  = dispute.get("decision", "REVIEW")
    amount    = float(dispute.get("amount", 0))
    auth      = dispute.get("authorization", {})
    fired     = dispute.get("hybrid_scores", {}).get("fired_rules", [])

    parts = [DISPUTE_FOCUS.get(dispute_type, DISPUTE_FOCUS["OTHER"])]

    # Auth signal terms
    if auth.get("velocity_flag"):
        parts.append("velocity fraud multiple rapid transactions")
    if auth.get("cvv_match") == "NO_MATCH":
        parts.append("CVV mismatch card data stolen unauthorized")
    if auth.get("avs_result") == "NO_MATCH":
        parts.append("AVS billing address mismatch card not present")
    if auth.get("three_ds_status") in ("FAILED", "NOT_PERFORMED"):
        parts.append("3D Secure authentication failed SCA strong customer")
    if auth.get("entry_mode") == "CNP":
        parts.append("card not present CNP online transaction e-commerce")

    # Decision context
    decision_terms = {
        "REJECT":  "deny chargeback merchant evidence rejected",
        "APPROVE": "approve refund credit provisional cardholder",
        "REVIEW":  "review escalate additional evidence analyst",
    }
    parts.append(decision_terms.get(decision, ""))

    # Amount context
    if amount > 5000:
        parts.append("high value large amount senior review")
    elif amount > 1000:
        parts.append("significant amount evidence required")

    return " ".join(p for p in parts if p).strip()


def detect_jurisdiction(dispute: Dict[str, Any]) -> str:
    """Determine which legal framework applies based on region."""
    region = (
        dispute.get("merchant", {}).get("region", "")
        or dispute.get("merchant_region", "")
        or dispute.get("cardholder", {}).get("region", "")
    )
    return JURISDICTION_MAP.get(region, "global")


class LegalRetriever:
    """
    Converts a dispute case into a search query, embeds it,
    and retrieves the top-k most relevant regulatory chunks.
    """

    def __init__(
        self,
        vector_store: LegalVectorStore,
        embedder:     LegalEmbedder,
        top_k:        int = 5,
    ):
        self.store    = vector_store
        self.embedder = embedder
        self.top_k    = top_k

    def retrieve(
        self,
        dispute:  Dict[str, Any],
        top_k:    Optional[int] = None,
        verbose:  bool = False,
    ) -> List[Dict[str, Any]]:
        """
        Full retrieval pipeline:
          1. Build query from dispute facts
          2. Detect jurisdiction
          3. Embed query (all-MiniLM-L6-v2, CPU, < 0.5 sec)
          4. FAISS inner-product search with jurisdiction post-filter
          5. Return top-k results sorted by relevance score

        Args:
            dispute: Full dispute dict from your decision engine
            top_k:   Override default top_k
            verbose: Print query and retrieved chunk summaries

        Returns:
            List of { chunk_id, text, score, metadata }
        """
        k     = top_k or self.top_k
        query = build_query(dispute)
        jx    = detect_jurisdiction(dispute)

        if verbose:
            print(f"\n  Query  : {query[:100]}...")
            print(f"  Juris. : {jx}")

        query_vec = self.embedder.embed_query(query)
        results   = self.store.search(query_vec, top_k=k, jurisdiction=jx)

        if verbose:
            print(f"\n  Retrieved {len(results)} chunks:")
            for i, r in enumerate(results):
                src = r["metadata"].get("source_name", "?")[:40]
                sec = r["metadata"].get("section", "")[:45]
                print(f"    [{i+1}] score={r['score']:.3f}  {src} — {sec}")

        return results

    def format_context(
        self,
        chunks: List[Dict[str, Any]],
        max_chars_per_chunk: int = 600,
    ) -> str:
        """
        Format retrieved chunks into the context block injected into the LLM prompt.

        max_chars_per_chunk trims each chunk before sending to LLM.
        Default 600 chars (~150 tokens) keeps total prompt under 1500 tokens,
        giving fast responses on Groq 8B. Increase for richer context.
        Use max_chars_per_chunk=1200 when calling llama-3.1-70b-versatile.
        """
        if not chunks:
            return "No specific regulatory provisions retrieved for this dispute type."

        parts = []
        for i, chunk in enumerate(chunks):
            meta    = chunk["metadata"]
            source  = meta.get("source_name", "Regulatory Document")
            section = meta.get("section", "")
            jx      = meta.get("jurisdiction", "")
            score   = chunk.get("score", 0)

            # Trim chunk text to keep prompt size manageable for fast inference
            text = chunk["text"]
            if len(text) > max_chars_per_chunk:
                # Break at word boundary so we don't cut mid-word
                text = text[:max_chars_per_chunk].rsplit(" ", 1)[0] + "..."

            header = f"[SOURCE {i+1}] {source}"
            if section:
                header += f" — {section}"
            if jx:
                header += f" ({jx.upper()})"
            header += f"  [relevance: {score:.2f}]"

            parts.append(f"{header}\n{text}")

        sep = "\n\n" + "─" * 50 + "\n\n"
        return "\n\n" + "─" * 50 + "\n\n" + sep.join(parts) + "\n\n" + "─" * 50
