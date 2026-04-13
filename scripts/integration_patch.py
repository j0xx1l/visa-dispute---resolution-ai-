"""
scripts/integration_patch.py
------------------------------
Shows EXACTLY how to connect the Legal RAG Pipeline to your existing
FastAPI dispute resolution backend.

CURRENT STATE of your system:
  - routes/queue_routes.py has GET /disputes/{id}/details
  - DetailModal.js shows a "Legal Action" button
  - LegalPage.js renders a static mock letter

AFTER THIS INTEGRATION:
  - Clicking "Legal Action" in the UI calls POST /legal/generate
  - The backend fetches the full enrichment for that dispute
  - Passes it to the RAG pipeline
  - Returns a real AI-generated grounded letter
  - LegalPage.js displays the real letter with citations highlighted

=======================================================================
STEP 1 — Add to your existing main.py
=======================================================================
"""

MAIN_PY_PATCH = '''
# Add this to your existing backend/main.py

import sys
sys.path.insert(0, "../legal_rag")   # path to legal_rag project

from legal_rag.src.api import legal_router   # ← import the router

def create_app() -> FastAPI:
    application = FastAPI(...)

    # ... your existing middleware and routers ...

    # ← Add this line
    application.include_router(legal_router, prefix="/legal", tags=["Legal Generator"])

    return application
'''

# =======================================================================
# STEP 2 — New endpoint in queue_routes.py
# =======================================================================
QUEUE_ROUTES_PATCH = '''
# Add to your existing routes/queue_routes.py

import httpx   # pip install httpx

LEGAL_RAG_URL = os.getenv("LEGAL_RAG_URL", "http://localhost:8001")

@router.post(
    "/{dispute_id}/generate-letter",
    summary="Generate AI legal response letter for a resolved dispute",
)
async def generate_legal_letter(dispute_id: str):
    """
    Fetches the full dispute detail and sends it to the Legal RAG service
    to generate a compliance-grade dispute response letter.
    """
    # 1. Get full dispute details (your existing endpoint)
    dispute_detail = await get_dispute_details(dispute_id)
    dispute_dict = dispute_detail.model_dump()

    # 2. Call Legal RAG service
    async with httpx.AsyncClient(timeout=60.0) as client:
        response = await client.post(
            f"{LEGAL_RAG_URL}/legal/generate",
            json=dispute_dict,
        )
        response.raise_for_status()

    return response.json()
'''

# =======================================================================
# STEP 3 — Update LegalPage.js to call the real endpoint
# =======================================================================
LEGAL_PAGE_PATCH = '''
// In src/pages/LegalPage.js
// Replace the static mockLegalLetter import with this real API call:

const API_BASE = process.env.REACT_APP_API_URL || "http://localhost:8000";

async function fetchGeneratedLetter(disputeId) {
  const response = await fetch(
    `${API_BASE}/disputes/${disputeId}/generate-letter`,
    { method: "POST" }
  );
  if (!response.ok) throw new Error(`HTTP ${response.status}`);
  return response.json();
  // Returns: { letter, quality_score, retrieved_chunks_count, ... }
}

// In your LegalPage component:
export default function LegalPage({ disputeId }) {
  const [letterData, setLetterData] = useState(null);
  const [loading, setLoading] = useState(false);

  useEffect(() => {
    if (disputeId) {
      setLoading(true);
      fetchGeneratedLetter(disputeId)
        .then(setLetterData)
        .finally(() => setLoading(false));
    }
  }, [disputeId]);

  const letterText = letterData?.letter || mockLegalLetter;  // fallback to mock
  const qualityScore = letterData?.quality_score;

  // ... rest of your existing LegalPage render code
  // The letter variable already feeds into highlightLetter() and the textarea
}
'''

# =======================================================================
# STEP 4 — Passing disputeId from DisputeOperations to LegalPage
# =======================================================================
APP_JS_PATCH = '''
// In src/App.js, the "Legal Action" button in DetailModal already calls:
//   window.__navigateTo("legal")

// Enhance this to pass the dispute ID:
if (typeof window !== "undefined") {
  window.__navigateTo = (page, params = {}) => {
    setActivePage(page);
    setPageParams(params);   // new state: const [pageParams, setPageParams] = useState({})
  };
}

// In DetailModal.js handleGoToLegal:
const handleGoToLegal = () => {
  onClose();
  if (window.__navigateTo) {
    window.__navigateTo("legal", { disputeId: disputeId });
  }
};

// In renderPage():
case "legal": return <LegalPage disputeId={pageParams.disputeId} />;
'''

# =======================================================================
# Full integration checklist
# =======================================================================
CHECKLIST = """
Integration Checklist
======================

Backend:
  [ ] pip install httpx  (for async HTTP calls between services)
  [ ] Start legal RAG service:  uvicorn src.api:app --port 8001
  [ ] Add legal_router to main.py  (see MAIN_PY_PATCH above)
  [ ] Add generate-letter endpoint to queue_routes.py
  [ ] Set env var: LEGAL_RAG_URL=http://localhost:8001

Legal RAG Service:
  [ ] python scripts/download_docs.py  (downloads 6 regulatory docs)
  [ ] python ingest.py                 (builds vector DB — run once)
  [ ] Set OPENAI_API_KEY in .env       (or use LLM_PROVIDER=mock for testing)
  [ ] uvicorn src.api:app --port 8001  (run the RAG service)

Frontend:
  [ ] Update LegalPage.js to call real API (see LEGAL_PAGE_PATCH above)
  [ ] Pass disputeId from DetailModal to LegalPage (see APP_JS_PATCH above)
  [ ] Set REACT_APP_API_URL=http://localhost:8000 in frontend .env

Testing:
  [ ] curl http://localhost:8001/legal/health
  [ ] python main.py  (mock test — no API key needed)
  [ ] pytest tests/ -v
  [ ] curl -X POST http://localhost:8001/legal/generate -d @data/sample_cases/fraud_high_risk.json
"""

if __name__ == "__main__":
    print("=" * 70)
    print("  Legal RAG Integration Guide")
    print("=" * 70)
    print("\nSTEP 1 — Patch main.py:")
    print(MAIN_PY_PATCH)
    print("\nSTEP 2 — Add endpoint to queue_routes.py:")
    print(QUEUE_ROUTES_PATCH)
    print("\nSTEP 3 — Update LegalPage.js:")
    print(LEGAL_PAGE_PATCH)
    print("\nSTEP 4 — Pass disputeId:")
    print(APP_JS_PATCH)
    print("\n" + CHECKLIST)
