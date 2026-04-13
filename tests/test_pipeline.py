"""
tests/test_pipeline.py
-----------------------
Full test suite for the free-stack Legal RAG Pipeline.
All tests run WITHOUT API keys — mock LLM mode only.

Run:
    pytest tests/ -v
    pytest tests/ -v -k "Chunker"        # run one class
    pytest tests/ -v --tb=short          # shorter tracebacks
"""

import sys, os, json, pytest, tempfile
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))


# ── Fixtures ──────────────────────────────────────────────────────────────────

@pytest.fixture
def fraud_case():
    p = Path("data/sample_cases/fraud_high_risk.json")
    if p.exists():
        return json.loads(p.read_text())
    return {
        "dispute_id": "DIS-TEST-001", "dispute_type": "FRAUD",
        "decision": "REJECT", "amount": 2850.0, "currency": "USD",
        "merchant_name": "Test Merchant", "merchant_region": "US",
        "risk_score": 98.3,
        "transaction": {"dispute_type": "FRAUD", "amount": 2850.0,
                        "currency": "USD", "date": "2026-04-10",
                        "merchant_name": "Test Merchant"},
        "authorization": {"entry_mode": "CNP", "avs_result": "NO_MATCH",
                          "cvv_match": "NO_MATCH", "three_ds_status": "FAILED",
                          "velocity_flag": True},
        "merchant": {"name": "Test Merchant", "category": "Travel",
                     "region": "US", "risk_score": 68},
        "cardholder": {"full_name": "Test User", "dispute_frequency": 4,
                       "risk_profile": "HIGH", "region": "East Coast, USA"},
        "hybrid_scores": {
            "rule_score": 1.0, "rule_score_pct": 100.0,
            "fired_rules": ["velocity_flag_triggered", "cvv_no_match",
                            "avs_no_match", "three_ds_failed",
                            "entry_mode_cnp", "dispute_type_FRAUD"],
            "xgb_score": 99.96, "iso_score": 100.0,
            "ai_score_pct": 100.0, "final_score": 0.9999,
            "final_score_pct": 100.0, "decision": "REJECT",
            "hybrid_confidence": "HIGH", "adjustments": [],
            "weights": {"rule": 0.60, "ai": 0.40},
        },
    }

@pytest.fixture
def billing_case():
    p = Path("data/sample_cases/billing_error_low_risk.json")
    if p.exists():
        return json.loads(p.read_text())
    return {
        "dispute_id": "DIS-TEST-002", "dispute_type": "BILLING_ERROR",
        "decision": "APPROVE", "amount": 45.0, "currency": "USD",
        "merchant_name": "Netflix Inc.", "merchant_region": "US",
        "authorization": {"entry_mode": "CNP", "avs_result": "MATCH",
                          "cvv_match": "MATCH", "three_ds_status": "AUTHENTICATED",
                          "velocity_flag": False},
        "merchant": {"name": "Netflix Inc.", "region": "US", "risk_score": 10},
        "cardholder": {"dispute_frequency": 0, "risk_profile": "LOW",
                       "region": "West Coast, USA"},
        "hybrid_scores": {"rule_score": 0.0, "fired_rules": [],
                          "final_score": 0.012, "final_score_pct": 1.2,
                          "decision": "APPROVE", "hybrid_confidence": "HIGH"},
    }


# ── 1. Query builder ──────────────────────────────────────────────────────────

class TestQueryBuilder:

    def test_fraud_query_contains_fraud_terms(self, fraud_case):
        from src.retriever import build_query
        q = build_query(fraud_case)
        assert "fraud" in q.lower() or "unauthorized" in q.lower()
        assert len(q) > 50

    def test_billing_query_contains_billing_terms(self, billing_case):
        from src.retriever import build_query
        q = build_query(billing_case)
        assert any(t in q.lower() for t in ["billing", "duplicate", "error", "incorrect"])

    def test_velocity_flag_adds_velocity_terms(self, fraud_case):
        from src.retriever import build_query
        assert "velocity" in build_query(fraud_case).lower()

    def test_cvv_mismatch_adds_cvv_terms(self, fraud_case):
        from src.retriever import build_query
        q = build_query(fraud_case)
        assert "cvv" in q.lower() or "card" in q.lower()

    def test_minimal_input_does_not_crash(self):
        from src.retriever import build_query
        q = build_query({"dispute_type": "OTHER", "decision": "REVIEW", "amount": 100})
        assert len(q) > 5


# ── 2. Jurisdiction detection ─────────────────────────────────────────────────

class TestJurisdictionDetection:

    def test_us_returns_us(self, fraud_case):
        from src.retriever import detect_jurisdiction
        assert detect_jurisdiction(fraud_case) == "US"

    def test_germany_returns_eu(self):
        from src.retriever import detect_jurisdiction
        assert detect_jurisdiction({"merchant": {"region": "Germany"}}) == "EU"

    def test_india_returns_global(self):
        from src.retriever import detect_jurisdiction
        assert detect_jurisdiction({"merchant": {"region": "India"}}) == "global"

    def test_unknown_returns_global(self):
        from src.retriever import detect_jurisdiction
        assert detect_jurisdiction({"merchant": {"region": "Mars"}}) == "global"

    def test_no_region_returns_global(self):
        from src.retriever import detect_jurisdiction
        assert detect_jurisdiction({}) == "global"


# ── 3. Chunker ────────────────────────────────────────────────────────────────

class TestChunker:

    def _make_doc(self, text, doc_id="test"):
        return {
            "doc_id": doc_id,
            "text": text,
            "metadata": {"source_name": "Test", "jurisdiction": "US",
                         "authority": "Test", "file_type": "txt"},
        }

    def test_short_doc_produces_chunk(self):
        from src.chunker import chunk_document
        doc = self._make_doc("=== Section 1 ===\nCardholder rights under Regulation E. " * 5)
        chunks = chunk_document(doc)
        assert len(chunks) >= 1

    def test_chunk_has_required_fields(self):
        from src.chunker import chunk_document
        chunks = chunk_document(self._make_doc("Regulatory content. " * 50))
        for c in chunks:
            assert "chunk_id" in c and "text" in c and "metadata" in c
            assert len(c["text"].strip()) > 5

    def test_long_doc_produces_multiple_chunks(self):
        from src.chunker import chunk_document
        doc = self._make_doc("This is regulatory content. " * 500)
        chunks = chunk_document(doc, chunk_size=100, overlap=20)
        assert len(chunks) > 1

    def test_chunk_id_uses_doc_id(self):
        from src.chunker import chunk_document
        chunks = chunk_document(self._make_doc("Content " * 30, doc_id="visa_rules"))
        assert all(c["chunk_id"].startswith("visa_rules_") for c in chunks)

    def test_all_chunk_texts_non_empty(self):
        from src.chunker import chunk_document
        chunks = chunk_document(self._make_doc("Regulation E governs disputes. " * 60))
        assert all(len(c["text"].strip()) > 0 for c in chunks)


# ── 4. Embedder ───────────────────────────────────────────────────────────────

class TestEmbedder:

    def test_embed_query_returns_float32(self):
        from src.embedder import LegalEmbedder
        emb = LegalEmbedder()
        vec = emb.embed_query("fraud CVV mismatch unauthorized transaction")
        assert vec.dtype == np.float32
        assert vec.shape == (384,)

    def test_embed_query_is_normalised(self):
        from src.embedder import LegalEmbedder
        emb = LegalEmbedder()
        vec = emb.embed_query("billing error duplicate charge")
        norm = np.linalg.norm(vec)
        assert abs(norm - 1.0) < 1e-5, f"Not L2-normalised: norm={norm}"

    def test_embed_documents_correct_shape(self):
        from src.embedder import LegalEmbedder
        emb = LegalEmbedder()
        texts = ["Regulation E error resolution", "Visa Core Rules chargeback", "PSD2 liability"]
        vecs = emb.embed_documents(texts, show_progress=False)
        assert vecs.shape == (3, 384)
        assert vecs.dtype == np.float32

    def test_similar_texts_higher_score_than_dissimilar(self):
        from src.embedder import LegalEmbedder
        emb = LegalEmbedder()
        q   = emb.embed_query("fraud unauthorized transaction")
        sim = emb.embed_documents([
            "unauthorized fraud transaction CVV mismatch",  # similar
            "cat food recipes for pets",                    # unrelated
        ], show_progress=False)
        score_similar    = float(np.dot(q, sim[0]))
        score_dissimilar = float(np.dot(q, sim[1]))
        assert score_similar > score_dissimilar, "Similar text should score higher"

    def test_embed_chunks_works(self):
        from src.embedder import LegalEmbedder
        emb = LegalEmbedder()
        chunks = [
            {"text": "Regulation E §1005.11 error resolution", "chunk_id": "c1"},
            {"text": "Visa chargeback reason code 10.4", "chunk_id": "c2"},
        ]
        vecs = emb.embed_chunks(chunks, batch_size=2)
        assert vecs.shape == (2, 384)


# ── 5. FAISS vector store ─────────────────────────────────────────────────────

class TestVectorStore:

    @pytest.fixture
    def tmp_store(self, tmp_path):
        from src.vector_store import LegalVectorStore
        return LegalVectorStore(
            index_path=str(tmp_path / "test.faiss"),
            meta_path=str(tmp_path  / "test.json"),
            dim=384,
        )

    @pytest.fixture
    def populated_store(self, tmp_path):
        from src.vector_store import LegalVectorStore
        from src.embedder import LegalEmbedder
        store = LegalVectorStore(
            index_path=str(tmp_path / "pop.faiss"),
            meta_path=str(tmp_path  / "pop.json"),
            dim=384,
        )
        emb = LegalEmbedder()
        chunks = [
            {"chunk_id": f"c{i}", "text": t,
             "metadata": {"source_name": "Reg E", "jurisdiction": "US",
                          "authority": "CFPB", "section": f"§{i}", "file_type": "txt"}}
            for i, t in enumerate([
                "Regulation E §1005.11 error resolution provisional credit",
                "Visa Core Rules chargeback reason code fraud condition 10.4",
                "PSD2 Article 73 unauthorized payment liability EU",
                "CVV mismatch velocity flag unauthorized CNP transaction",
                "Compelling Evidence 3.0 prior undisputed transaction device",
            ])
        ]
        vecs = emb.embed_chunks(chunks, batch_size=5)
        store.add_chunks(chunks, vecs)
        return store

    def test_empty_store_not_populated(self, tmp_store):
        assert not tmp_store.is_populated()

    def test_add_chunks_populates_store(self, populated_store):
        assert populated_store.is_populated()
        assert populated_store.get_stats()["total_chunks"] == 5

    def test_search_returns_results(self, populated_store):
        from src.embedder import LegalEmbedder
        emb = LegalEmbedder()
        q = emb.embed_query("fraud CVV mismatch unauthorized")
        results = populated_store.search(q, top_k=3)
        assert len(results) > 0
        assert "text" in results[0]
        assert "score" in results[0]

    def test_scores_between_0_and_1(self, populated_store):
        from src.embedder import LegalEmbedder
        q = LegalEmbedder().embed_query("Regulation E error resolution")
        for r in populated_store.search(q, top_k=5):
            assert 0.0 <= r["score"] <= 1.0, f"Score out of range: {r['score']}"

    def test_results_sorted_descending(self, populated_store):
        from src.embedder import LegalEmbedder
        q = LegalEmbedder().embed_query("visa chargeback fraud")
        results = populated_store.search(q, top_k=5)
        scores = [r["score"] for r in results]
        assert scores == sorted(scores, reverse=True)

    def test_jurisdiction_filter_us(self, populated_store):
        from src.embedder import LegalEmbedder
        q = LegalEmbedder().embed_query("Regulation E provisional credit")
        results = populated_store.search(q, top_k=5, jurisdiction="US")
        for r in results:
            jx = r["metadata"].get("jurisdiction", "global")
            assert jx in ("US", "global"), f"Got EU chunk with US filter: {jx}"

    def test_save_and_reload(self, tmp_path):
        from src.vector_store import LegalVectorStore
        from src.embedder import LegalEmbedder
        idx = str(tmp_path / "reload.faiss")
        meta = str(tmp_path / "reload.json")

        s1 = LegalVectorStore(index_path=idx, meta_path=meta, dim=384)
        emb = LegalEmbedder()
        chunks = [{"chunk_id": "x0", "text": "Regulation E dispute rights",
                   "metadata": {"source_name": "Test", "jurisdiction": "US",
                                "authority": "CFPB", "file_type": "txt"}}]
        vecs = emb.embed_chunks(chunks)
        s1.add_chunks(chunks, vecs)

        s2 = LegalVectorStore(index_path=idx, meta_path=meta, dim=384)
        assert s2.load()
        assert s2.get_stats()["total_chunks"] == 1


# ── 6. Quality scorer ─────────────────────────────────────────────────────────

class TestQualityScorer:

    GOOD = """
    CASE REFERENCE: VSA-DIS-TEST-001  Date: April 10, 2026
    SUMMARY: The cardholder filed a FRAUD dispute. CHARGEBACK DENIED — REJECTED.
    REGULATORY FRAMEWORK: Pursuant to Regulation E 12 CFR §1005.11(c)(2)(ii),
    provisional credit is required. Per Visa Core Rules Section 11.3, the merchant
    must respond within 30 days. PSD2 Article 73 applies to EU transactions.
    Visa Compelling Evidence 3.0 (CE3.0) requires two prior undisputed transactions.
    EVIDENCE: CVV mismatch, AVS NO_MATCH, velocity flag triggered, 3DS FAILED, CNP mode.
    DECISION: CHARGEBACK DENIED — FRAUD CLAIM REJECTED by Visa Dispute Resolution.
    REQUIRED ACTION: Merchant has 30 days to submit rebuttal evidence.
    Provisional credit within 10 business days per §1005.11(c)(2)(ii).
    Sincerely, Visa Dispute Resolution Team, Global Dispute Operations.
    Reference: VSA-DIS-TEST-001
    """
    POOR = "The dispute was denied."

    def test_good_letter_scores_above_60(self, fraud_case):
        from src.quality_scorer import score_letter
        r = score_letter(self.GOOD, fraud_case, [])
        assert r["overall"] >= 60, f"Good letter scored too low: {r['overall']}"

    def test_poor_letter_scores_below_good(self, fraud_case):
        from src.quality_scorer import score_letter
        good = score_letter(self.GOOD, fraud_case, [])["overall"]
        poor = score_letter(self.POOR, fraud_case, [])["overall"]
        assert good > poor

    def test_result_has_all_keys(self, fraud_case):
        from src.quality_scorer import score_letter
        r = score_letter(self.GOOD, fraud_case, [])
        for key in ["overall", "grade", "regulatory_compliance",
                    "evidence_coverage", "decision_clarity",
                    "structural_completeness", "hallucination_flags",
                    "requires_human_review"]:
            assert key in r

    def test_score_in_valid_range(self, fraud_case):
        from src.quality_scorer import score_letter
        r = score_letter(self.GOOD, fraud_case, [])
        assert 0 <= r["overall"] <= 100
        assert r["grade"] in ("A", "B", "C", "D", "F")

    def test_no_hallucinations_in_good_letter(self, fraud_case):
        from src.quality_scorer import score_letter
        r = score_letter(self.GOOD, fraud_case, [])
        assert len(r["hallucination_flags"]) == 0


# ── 7. Prompt template ────────────────────────────────────────────────────────

class TestPromptTemplate:

    def test_prompt_has_system_and_user(self, fraud_case):
        from src.prompt_template import build_prompt
        p = build_prompt(fraud_case, "Context here.", [])
        assert "system" in p and "user" in p

    def test_system_has_anti_hallucination_rules(self, fraud_case):
        from src.prompt_template import build_prompt
        p = build_prompt(fraud_case, "Context.", [])
        assert any(kw in p["system"].lower() for kw in ["do not", "only cite", "hallucin"])

    def test_context_injected_into_user_prompt(self, fraud_case):
        from src.prompt_template import build_prompt
        context = "UNIQUE_CONTEXT_STRING_XYZ_789"
        p = build_prompt(fraud_case, context, [])
        assert context in p["user"]

    def test_all_letter_sections_in_prompt(self, fraud_case):
        from src.prompt_template import build_prompt
        p = build_prompt(fraud_case, "Context.", [])
        for section in ["CASE REFERENCE HEADER", "SUMMARY OF DISPUTE",
                        "REGULATORY FRAMEWORK", "EVIDENCE ANALYSIS",
                        "DECISION AND JUSTIFICATION",
                        "REQUIRED ACTION", "CLOSING"]:
            assert section in p["user"], f"Missing: {section}"

    def test_amount_in_prompt(self, fraud_case):
        from src.prompt_template import build_prompt
        p = build_prompt(fraud_case, "Context.", [])
        assert "2,850" in p["user"] or "2850" in p["user"]


# ── 8. Full mock pipeline end-to-end ─────────────────────────────────────────

class TestMockPipeline:

    @pytest.fixture(autouse=True)
    def _set_env(self):
        os.environ["LLM_PROVIDER"] = "mock"

    def _pipeline(self, tmp_path):
        from rag_pipeline import LegalRAGPipeline
        return LegalRAGPipeline(
            faiss_index_path=str(tmp_path / "idx.faiss"),
            faiss_meta_path=str(tmp_path  / "meta.json"),
            llm_provider="mock",
        )

    def test_pipeline_init_without_error(self, tmp_path):
        p = self._pipeline(tmp_path)
        assert p is not None
        assert p.generator.provider == "mock"

    def test_generate_returns_required_keys(self, tmp_path, fraud_case):
        result = self._pipeline(tmp_path).generate_letter(fraud_case)
        for key in ["letter", "quality_score", "retrieved_chunks",
                    "regulatory_context", "prompt", "llm_metadata",
                    "processing_time_ms"]:
            assert key in result, f"Missing: {key}"

    def test_letter_is_non_empty_string(self, tmp_path, fraud_case):
        result = self._pipeline(tmp_path).generate_letter(fraud_case)
        assert isinstance(result["letter"], str) and len(result["letter"]) > 100

    def test_processing_time_positive(self, tmp_path, fraud_case):
        result = self._pipeline(tmp_path).generate_letter(fraud_case)
        assert result["processing_time_ms"] > 0

    def test_quality_score_has_overall(self, tmp_path, fraud_case):
        result = self._pipeline(tmp_path).generate_letter(fraud_case)
        assert 0 <= result["quality_score"]["overall"] <= 100

    def test_mock_letter_contains_decision(self, tmp_path, fraud_case):
        result = self._pipeline(tmp_path).generate_letter(fraud_case)
        upper = result["letter"].upper()
        assert any(kw in upper for kw in ["REJECT", "DENIED", "APPROVED", "REVIEW"])

    def test_billing_case_generates_letter(self, tmp_path, billing_case):
        result = self._pipeline(tmp_path).generate_letter(billing_case)
        assert len(result["letter"]) > 50

    def test_minimal_input_no_crash(self, tmp_path):
        result = self._pipeline(tmp_path).generate_letter(
            {"dispute_type": "OTHER", "decision": "REVIEW", "amount": 100.0}
        )
        assert "letter" in result

    def test_prompt_contains_dispute_type(self, tmp_path, fraud_case):
        result = self._pipeline(tmp_path).generate_letter(fraud_case)
        assert "FRAUD" in result["prompt"]["user"] or "Fraud" in result["prompt"]["user"]
