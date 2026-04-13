# Visa Legal RAG — Free Stack
## Groq LLaMA 3.1 + FAISS + all-MiniLM-L6-v2 + LlamaIndex

Fully free, runs on any 8GB RAM laptop, no GPU needed.

---

## Why these tools (vs the original choices)

| Component | Original | This version | Why changed |
|---|---|---|---|
| LLM | OpenAI GPT-4o (paid) | **Groq LLaMA 3.1** (free) | 14,400 req/day free, 131k context, fastest inference |
| Vector DB | ChromaDB | **FAISS** (local flat file) | 8 MB vs 300 MB RAM, 100ms load vs 2s, zero server |
| Embeddings | bge-large-en-v1.5 (1.3 GB) | **all-MiniLM-L6-v2** (80 MB) | 16x smaller, 26x faster on CPU, sufficient for 5k chunks |
| Orchestration | Manual | **LlamaIndex** | Built-for-RAG, manages index/retrieve/inject loop |

---

## Project Structure

```
legal_rag_free/
├── data/
│   ├── legal_docs/           ← put your regulatory PDFs/HTML here
│   └── sample_cases/
│       ├── fraud_high_risk.json
│       └── billing_error_low_risk.json
├── vector_db/                ← auto-created by ingest.py
│   ├── legal_index.faiss     ← FAISS flat index (~8 MB for 5k chunks)
│   └── legal_meta.json       ← chunk metadata (parallel to index)
├── output/                   ← generated letters saved here
├── src/
│   ├── document_loader.py    ← PDF/HTML/TXT loader
│   ├── chunker.py            ← 400-token chunks, 60-token overlap
│   ├── embedder.py           ← all-MiniLM-L6-v2 (CPU, 384-dim)
│   ├── vector_store.py       ← FAISS IndexFlatIP + JSON sidecar
│   ├── retriever.py          ← query builder + cosine search
│   ├── prompt_template.py    ← structured anti-hallucination prompt
│   ├── llm_generator.py      ← Groq API / mock fallback
│   ├── quality_scorer.py     ← 4-dim letter quality check
│   └── api.py                ← FastAPI endpoint for pipeline integration
├── scripts/
│   ├── download_docs.py      ← downloads all 6 regulatory documents
│   └── integration_patch.py  ← how to wire into your existing system
├── tests/
│   └── test_pipeline.py      ← full test suite (38 tests, no API key needed)
├── rag_pipeline.py           ← main orchestrator
├── ingest.py                 ← builds FAISS index
├── main.py                   ← CLI entry point
├── requirements.txt
└── .env.example
```

---

## 5-Step Quick Start

### Step 1 — Install (CPU-only, no GPU)
```bash
cd legal_rag_free
pip install -r requirements.txt
```

On Windows, if torch CPU install fails:
```bash
pip install torch==2.3.1 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt --no-deps
pip install sentence-transformers faiss-cpu groq llama-index-core python-dotenv pypdf beautifulsoup4 lxml tqdm requests rich pytest fastapi uvicorn pydantic
```

### Step 2 — Get your free Groq API key
1. Go to **https://console.groq.com**
2. Sign up with Google or email (30 seconds, no credit card)
3. Click **API Keys** → **Create API Key**
4. Copy the key (starts with `gsk_...`)

```bash
cp .env.example .env
# Edit .env — paste your key:
# GROQ_API_KEY=gsk_your_key_here
```

### Step 3 — Download regulatory documents
```bash
python scripts/download_docs.py
```
Downloads 6 documents to `data/legal_docs/`:
- Visa Core Rules (~900 pages PDF)
- Regulation E — 12 CFR Part 1005 (HTML)
- CFPB Regulation E FAQ (PDF)
- EU PSD2 Directive (HTML)
- Visa Compelling Evidence 3.0 (PDF)
- Visa Chargeback Reason Codes (structured text, auto-created)

### Step 4 — Build FAISS index (run once)
```bash
python ingest.py
```
- Downloads all-MiniLM-L6-v2 (~80 MB, cached after first run)
- Chunks ~3,000 sections from 6 documents
- Embeds all chunks on CPU (~2-4 minutes)
- Saves FAISS index (~8 MB) to `vector_db/`

### Step 5 — Generate a letter
```bash
# Test without API key (mock mode)
python main.py

# Test with Groq LLaMA 3.1 8B (fast, free)
python main.py --provider groq

# Use the powerful 70B model
python main.py --provider groq --model llama-3.1-70b-versatile

# Use your own dispute case
python main.py --provider groq --case data/sample_cases/fraud_high_risk.json

# Show retrieval details
python main.py --verbose

# Save output
python main.py --output output/my_letter.txt
```

---

## Run Tests (no API key needed)
```bash
pytest tests/ -v
```
38 tests covering: query builder, jurisdiction detection, chunker,
embedder, FAISS store (save/load/search/filter), quality scorer,
prompt template, and full end-to-end mock pipeline.

---

## Run as API Service
```bash
uvicorn src.api:app --port 8001 --reload
```

```bash
# Health check
curl http://localhost:8001/legal/health

# Generate letter
curl -X POST http://localhost:8001/legal/generate \
  -H "Content-Type: application/json" \
  -d @data/sample_cases/fraud_high_risk.json
```

---

## Groq Free Tier Limits

| Model | Tokens/min | Requests/day | Best for |
|---|---|---|---|
| llama-3.1-8b-instant | 6,000 | 14,400 | Fast production use |
| llama-3.1-70b-versatile | 6,000 | 14,400 | Higher quality letters |
| llama-3.3-70b-versatile | 6,000 | 14,400 | Latest model |

Each letter generation uses ~600 input + ~1,000 output = ~1,600 tokens.
At 6,000 tokens/min you can generate **~3-4 letters per minute** on the free tier.
Daily limit of 14,400 requests = effectively unlimited for a POC.

---

## Architecture Diagram

```
Dispute Case (from your decision engine)
         │
         ▼
  build_query()              ← dispute_type + auth signals + decision
  detect_jurisdiction()      ← US → Reg E, EU → PSD2, global → Visa Rules
         │
         ▼
  LegalEmbedder.embed_query()
  [all-MiniLM-L6-v2, 384-dim, CPU < 0.5s]
         │ query vector (384,)
         ▼
  LegalVectorStore.search()
  [FAISS IndexFlatIP, cosine similarity, jurisdiction filter]
         │ top-5 chunks with scores
         ▼
  LegalRetriever.format_context()
         │ formatted context string with source labels
         ▼
  build_prompt()
  [system + dispute facts + regulatory context]
         │ {system, user}
         ▼
  LLMGenerator.generate()
  [Groq API → LLaMA 3.1 8B or 70B, temp=0.1]
         │ generated letter
         ▼
  score_letter()
  [heuristic 4-dim quality check, no API]
         │
         ▼
  result: letter + quality + chunks + metadata
```

---

## Integration with Your Existing Pipeline

Run `python scripts/integration_patch.py` for exact code patches.

The key connection point:
```python
# In your existing dispute_service.py, after the hybrid engine decision:
from legal_rag_free.rag_pipeline import LegalRAGPipeline

pipeline = LegalRAGPipeline()  # initialise once at app startup

# When analyst clicks "Legal Action" in the UI:
def generate_legal_letter(dispute_detail: dict) -> str:
    result = pipeline.generate_letter(dispute_detail)
    return result["letter"]
```

Your existing `DisputeDetailResponse` (from `GET /disputes/{id}/details`)
already contains all the fields the pipeline needs — pass it directly.

---

## Memory Usage on 8GB Laptop

| Component | RAM |
|---|---|
| all-MiniLM-L6-v2 model | ~200 MB |
| FAISS index (5k chunks) | ~8 MB |
| Python + dependencies | ~150 MB |
| **Total** | **~360 MB** |

Safe headroom: 7.6 GB remaining for other applications.
