"""
src/api.py
-----------
FastAPI endpoint exposing the Legal RAG Pipeline (Free Stack) as an HTTP service.

Integrates with your existing Visa dispute resolution FastAPI backend.

Two ways to use:
  A) Mount the router in your existing main.py (recommended):
       from legal_rag_free.src.api import legal_router
       app.include_router(legal_router, prefix="/legal", tags=["Legal Generator"])

  B) Run standalone on port 8001:
       uvicorn src.api:app --port 8001 --reload

Then from your dispute pipeline call:
  POST http://localhost:8001/legal/generate
  Body: full DisputeDetailResponse JSON from GET /disputes/{id}/details
"""

import os
import logging
from typing import Optional, Dict, Any

from fastapi import FastAPI, HTTPException, status, APIRouter
from pydantic import BaseModel, Field
from dotenv import load_dotenv

load_dotenv()
logger = logging.getLogger(__name__)

# ── Pydantic schemas ──────────────────────────────────────────────────────────

class LegalGenerateRequest(BaseModel):
    """
    Accepts the full dispute case dict.
    Matches your existing DisputeDetailResponse format exactly.
    At minimum requires dispute_type, decision, amount.
    """
    dispute_id:      Optional[str]   = None
    transaction_id:  Optional[str]   = None
    dispute_type:    str             = Field(..., description="FRAUD | UNAUTHORIZED | BILLING_ERROR | ...")
    decision:        str             = Field(..., description="APPROVE | REJECT | REVIEW")
    amount:          float           = Field(..., gt=0)
    currency:        str             = "USD"
    merchant_name:   Optional[str]   = None
    merchant_region: Optional[str]   = None
    risk_score:      Optional[float] = None

    # Full enrichment sub-dicts (optional but improve letter quality)
    transaction:    Optional[Dict[str, Any]] = None
    authorization:  Optional[Dict[str, Any]] = None
    merchant:       Optional[Dict[str, Any]] = None
    cardholder:     Optional[Dict[str, Any]] = None
    hybrid_scores:  Optional[Dict[str, Any]] = None
    enrichment:     Optional[Dict[str, Any]] = None

    model_config = {"extra": "allow"}


class LegalGenerateResponse(BaseModel):
    dispute_id:             Optional[str]
    letter:                 str
    quality_score:          Dict[str, Any]
    retrieved_chunks_count: int
    processing_time_ms:     float
    llm_model:              str
    llm_provider:           str
    requires_human_review:  bool


class HealthResponse(BaseModel):
    status:             str
    vector_store_chunks: int
    llm_provider:       str
    llm_model:          str
    embedding_model:    str


# ── Pipeline singleton ────────────────────────────────────────────────────────
_pipeline = None

def get_pipeline():
    global _pipeline
    if _pipeline is None:
        from rag_pipeline import LegalRAGPipeline
        _pipeline = LegalRAGPipeline()
    return _pipeline


# ── Standalone FastAPI app ────────────────────────────────────────────────────
app = FastAPI(
    title="Visa Legal RAG API — Free Stack",
    description=(
        "Groq LLaMA 3.1 + FAISS + all-MiniLM-L6-v2. "
        "Generates compliance-grade dispute response letters."
    ),
    version="2.0.0",
)

# ── Router (for mounting in your existing app) ───────────────────────────────
legal_router = APIRouter()


@legal_router.get("/health", response_model=HealthResponse, summary="Health check")
async def health_check():
    """Check if the Legal RAG service is operational."""
    try:
        pipeline = get_pipeline()
        stats    = pipeline.vector_store.get_stats()
        return HealthResponse(
            status="ok",
            vector_store_chunks=stats["total_chunks"],
            llm_provider=pipeline.generator.provider,
            llm_model=pipeline.generator.model,
            embedding_model=pipeline.embedder.model_name,
        )
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Legal RAG service error: {e}",
        )


@legal_router.post(
    "/generate",
    response_model=LegalGenerateResponse,
    summary="Generate dispute response letter",
)
async def generate_legal_letter(request: LegalGenerateRequest):
    """
    Generate a compliance-grade dispute response letter using RAG.

    Accepts the full dispute case dict from your existing pipeline
    (DisputeDetailResponse format) and returns a generated letter
    grounded in the regulatory corpus.

    Example:
        curl -X POST http://localhost:8001/legal/generate \\
          -H "Content-Type: application/json" \\
          -d @data/sample_cases/fraud_high_risk.json
    """
    try:
        pipeline = get_pipeline()
        dispute  = request.model_dump(exclude_none=True)

        # Merge enrichment sub-dict if present (from /disputes/{id}/details)
        if request.enrichment:
            for key in ("transaction", "authorization", "merchant",
                        "cardholder", "hybrid_scores"):
                if key in request.enrichment and key not in dispute:
                    dispute[key] = request.enrichment[key]

        result = pipeline.generate_letter(dispute)

        return LegalGenerateResponse(
            dispute_id=request.dispute_id,
            letter=result["letter"],
            quality_score=result["quality_score"],
            retrieved_chunks_count=len(result["retrieved_chunks"]),
            processing_time_ms=result["processing_time_ms"],
            llm_model=result["llm_metadata"]["model"],
            llm_provider=result["llm_metadata"]["provider"],
            requires_human_review=result["quality_score"]["requires_human_review"],
        )

    except Exception as e:
        logger.exception("Legal letter generation failed: %s", e)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Letter generation failed: {e}",
        )


@legal_router.get("/stats", summary="FAISS index statistics")
async def get_stats():
    """Return FAISS index statistics — chunk count, size, paths."""
    try:
        return get_pipeline().vector_store.get_stats()
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# Mount router on standalone app
app.include_router(legal_router, prefix="/legal", tags=["Legal Generator"])


@app.get("/")
async def root():
    return {
        "service":   "Visa Legal RAG API — Free Stack",
        "version":   "2.0.0",
        "stack":     "Groq LLaMA 3.1 + FAISS + all-MiniLM-L6-v2 + LlamaIndex",
        "docs":      "/docs",
        "health":    "/legal/health",
        "generate":  "POST /legal/generate",
        "stats":     "/legal/stats",
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("src.api:app", host="0.0.0.0", port=8001, reload=True)
