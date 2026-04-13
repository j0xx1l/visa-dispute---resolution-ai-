"""
rag_pipeline.py
----------------
Main RAG pipeline orchestrator using LlamaIndex.

LlamaIndex role in this system:
  LlamaIndex manages the RAG loop: it takes our FAISS index,
  wraps it in a VectorStoreIndex, and provides a QueryEngine
  that handles retrieval → prompt injection → LLM call in one step.

  We use LlamaIndex for:
    - VectorStoreIndex: wraps our FAISS store as a LlamaIndex index
    - HuggingFaceEmbedding: plugs all-MiniLM into LlamaIndex's embed API
    - RetrieverQueryEngine: orchestrates retrieve → synthesize

  We bypass LlamaIndex's LLM integration and use our own LLMGenerator
  (Groq API directly) because:
    - LlamaIndex's Groq integration requires extra packages
    - Direct Groq client gives us cleaner error handling + mock fallback
    - Our prompt_template is pre-built and structured for legal output

Architecture:
  dispute_input
      │
      ▼
  LegalRetriever.retrieve()          ← FAISS search via our store
      │  top-5 regulatory chunks
      ▼
  LegalRetriever.format_context()    ← format with source labels
      │  context string
      ▼
  build_prompt()                     ← inject dispute facts + context
      │  {system, user} prompt dict
      ▼
  LLMGenerator.generate()            ← Groq API / LLaMA 3.1
      │  generated letter
      ▼
  score_letter()                     ← quality check (no API needed)
      │
      ▼
  result dict
"""

import os
import time
from typing import Dict, Any, Optional
from dotenv import load_dotenv

load_dotenv()

from src.embedder        import LegalEmbedder
from src.vector_store    import LegalVectorStore
from src.retriever       import LegalRetriever
from src.prompt_template import build_prompt
from src.llm_generator   import LLMGenerator
from src.quality_scorer  import score_letter


class LegalRAGPipeline:
    """
    Complete free-stack RAG pipeline.

    Initialise once → call generate_letter() for each dispute case.
    All components are reused across calls (model stays loaded in RAM).

    Memory footprint on 8GB laptop:
      all-MiniLM-L6-v2 model : ~200 MB
      FAISS index (5k chunks) : ~8 MB
      Python process overhead : ~150 MB
      Total                   : ~360 MB  ← comfortable on 8GB
    """

    def __init__(
        self,
        faiss_index_path: str   = None,
        faiss_meta_path:  str   = None,
        embedding_model:  str   = None,
        llm_provider:     str   = None,
        llm_model:        str   = None,
        temperature:      float = None,
        max_tokens:       int   = None,
        top_k:            int   = None,
    ):
        # Load from .env with constructor override support
        idx_path  = faiss_index_path or os.getenv("FAISS_INDEX_PATH", "vector_db/legal_index.faiss")
        meta_path = faiss_meta_path  or os.getenv("FAISS_META_PATH",  "vector_db/legal_meta.json")
        emb_model = embedding_model  or os.getenv("EMBEDDING_MODEL",  "sentence-transformers/all-MiniLM-L6-v2")
        provider  = llm_provider     or os.getenv("LLM_PROVIDER",     "groq")
        model     = llm_model        or os.getenv("LLM_MODEL",        "llama-3.1-8b-instant")
        temp      = temperature      or float(os.getenv("LLM_TEMPERATURE", "0.1"))
        tokens    = max_tokens       or int(os.getenv("LLM_MAX_TOKENS",    "1500"))
        k         = top_k            or int(os.getenv("TOP_K_CHUNKS",      "5"))

        print("\n" + "=" * 60)
        print("  Legal RAG Pipeline — FREE STACK")
        print("  Groq LLaMA 3.1 + FAISS + all-MiniLM-L6-v2")
        print("=" * 60)

        # Embedder (all-MiniLM, 80 MB, CPU-only)
        self.embedder = LegalEmbedder(model_name=emb_model)

        # FAISS vector store
        self.vector_store = LegalVectorStore(
            index_path=idx_path,
            meta_path=meta_path,
        )

        # Try loading existing index
        if not self.vector_store.is_populated():
            print("\n  ⚠  FAISS index not found or empty.")
            print("  Run first: python ingest.py")
        else:
            stats = self.vector_store.get_stats()
            print(f"\n  ✓ FAISS index: {stats['total_chunks']} chunks  |  {stats['size_kb']} KB")

        # Retriever (query builder + FAISS search)
        self.retriever = LegalRetriever(
            vector_store=self.vector_store,
            embedder=self.embedder,
            top_k=k,
        )

        # LLM generator (Groq / mock)
        self.generator = LLMGenerator(
            provider=provider,
            model=model,
            temperature=temp,
            max_tokens=tokens,
        )

        print("=" * 60 + "\n")

    def generate_letter(
        self,
        dispute_input: Dict[str, Any],
        verbose:       bool = False,
    ) -> Dict[str, Any]:
        """
        Generate a legally-grounded dispute response letter.

        Args:
            dispute_input: Dispute dict from your decision engine.
                           Minimum required: dispute_type, decision, amount.
                           Richer input (authorization, merchant, cardholder,
                           hybrid_scores) produces better letters.
            verbose:       Print retrieval details to console.

        Returns:
            {
              "letter":              str,   # Full generated letter
              "quality_score":       dict,  # 4-dim quality assessment
              "retrieved_chunks":    list,  # Raw chunks from FAISS
              "regulatory_context":  str,   # Formatted context injected into LLM
              "prompt":              dict,  # {system, user} prompt sent to LLM
              "llm_metadata":        dict,  # Model, token counts, provider
              "processing_time_ms":  float,
            }
        """
        t0 = time.perf_counter()

        # Step 1 — Retrieve relevant regulatory chunks from FAISS
        if verbose:
            print("\n[Pipeline] Step 1: Retrieving from FAISS...")
        chunks = self.retriever.retrieve(dispute_input, verbose=verbose)

        # Step 2 — Format context for LLM prompt injection
        context = self.retriever.format_context(chunks)
        if verbose:
            print(f"\n[Pipeline] Step 2: Context built ({len(context)} chars, {len(chunks)} chunks)")

        # Step 3 — Build structured prompt
        prompt = build_prompt(dispute_input, context, chunks)
        if verbose:
            print(f"[Pipeline] Step 3: Prompt built ({len(prompt['user'])} chars)")

        # Step 4 — Generate letter via Groq LLaMA 3.1
        '''if verbose:
            print(f"\n[Pipeline] Step 4: Calling {self.generator.provider}/{self.generator.model}...")
        llm_result = self.generator.generate(prompt)

        # Step 5 — Split internal report from customer email (new two-doc format)
        # The new prompt_template asks the LLM to produce both docs separated by
        # ===CUSTOMER EMAIL=== so we can split them cleanly here.
        SEPARATOR = "===CUSTOMER EMAIL==="
        full_output = llm_result["letter"]
        if SEPARATOR in full_output:
            parts = full_output.split(SEPARATOR, 1)
            internal_report = parts[0].strip()
            customer_email  = parts[1].strip()
        else:
            # Fallback: full output is the internal report (old prompt format)
            internal_report = full_output
            customer_email  = ""'''
        # In rag_pipeline.py, replace Steps 4 & 5 with:
        if verbose:
            print(f"\n[Pipeline] Step 4: Generating Dual Documents...")

        # This calls the specialized logic in llm_generator.py
        dual_output = self.generator.generate_both(dispute_input, context)

        internal_report = dual_output["internal_report"]
        customer_email  = dual_output["customer_letter"]

        # Step 6 — Score quality against the internal report
        quality = score_letter(internal_report, dispute_input, chunks)

        elapsed_ms = round((time.perf_counter() - t0) * 1000, 1)

        if verbose:
            print(f"\n[Pipeline] Done in {elapsed_ms:.0f}ms")
            print(f"[Pipeline] Quality: {quality['overall']}/100 (Grade {quality['grade']})")
            print(f"[Pipeline] Customer email: {len(customer_email)} chars")
            if quality.get("requires_human_review"):
                print("[Pipeline] ⚠  Human review recommended before sending")

        return {
            "letter":             internal_report,
            "customer_email":     customer_email,
            "quality_score":      quality,
            "retrieved_chunks":   chunks,
            "regulatory_context": context,
            "prompt":             prompt,
            "llm_metadata": {
                # CHANGE THESE: replace llm_result with dual_output
                "model":          dual_output.get("model"), 
                "provider":       dual_output.get("provider"),
                "input_tokens":   dual_output.get("input_tokens"),
                "output_tokens":  dual_output.get("output_tokens"),
                "finish_reason":  dual_output.get("finish_reason", "stop"),
            },
            "processing_time_ms": elapsed_ms,
        }
