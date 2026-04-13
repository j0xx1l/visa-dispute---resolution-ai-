"""
main.py
--------
Command-line entry point for the Legal RAG Pipeline (Free Stack).

QUICK START:
  # Step 1 — Install
  pip install -r requirements.txt

  # Step 2 — Set Groq API key (free at console.groq.com)
  cp .env.example .env
  # Edit .env: GROQ_API_KEY=gsk_...

  # Step 3 — Download regulatory docs
  python scripts/download_docs.py

  # Step 4 — Build FAISS index (one time, ~3-5 min)
  python ingest.py

  # Step 5 — Test with mock (no API key needed)
  python main.py

  # Step 6 — Test with Groq LLaMA 3.1
  python main.py --provider groq

  # Step 7 — Use a specific case file
  python main.py --case data/sample_cases/fraud_high_risk.json

  # Step 8 — Save output to file
  python main.py --output output/my_letter.txt

  # Step 9 — Also generate customer-facing letter
  python main.py --provider groq  (customer letter generated automatically)

GROQ FREE TIER LIMITS (as of 2026):
  llama-3.1-8b-instant   : 6,000 tokens/min, 14,400 req/day
  llama-3.1-70b-versatile: 6,000 tokens/min, 14,400 req/day
  Each letter generation uses ~600 input + 1,000 output tokens
  = ~1,600 tokens per call → you can generate ~225 letters/hour free
"""

import sys
import os
import json
import argparse
from pathlib import Path
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from dotenv import load_dotenv
load_dotenv()

from rag_pipeline import LegalRAGPipeline
from src.customer_letter import generate_customer_letter

# ── Built-in sample dispute (zero-config testing) ─────────────────────────────
SAMPLE_DISPUTE = {
    "dispute_id":    "DIS-20260410141522-SAMPLE01",
    "transaction_id":"TXN-20260410-SAMPLE",
    "merchant_name": "Expedia Group LLC",
    "amount":        2850.00,
    "currency":      "USD",
    "dispute_type":  "FRAUD",
    "priority":      "HIGH",
    "decision":      "REJECT",
    "risk_score":    98.3,
    "merchant_region": "US",
    "created_at":    "2026-04-10T14:15:22Z",
    "transaction": {
        "transaction_id": "TXN-20260410-SAMPLE",
        "amount":  2850.00, "currency": "USD",
        "date":    "2026-04-10",
        "merchant_name": "Expedia Group LLC",
        "dispute_type":  "FRAUD",
        "description":   "Cardholder reports they did not make this booking.",
    },
    "authorization": {
        "entry_mode":     "CNP",
        "avs_result":     "NO_MATCH",
        "cvv_match":      "NO_MATCH",
        "three_ds_status":"FAILED",
        "velocity_flag":  True,
    },
    "merchant": {
        "name":      "Expedia Group LLC", "category": "Travel",
        "region":    "US", "risk_score": 68,
        "dispute_rate_pct": 2.8, "win_rate_pct": 42.0,
    },
    "cardholder": {
        "full_name": "Jane Smith", "age": 38,
        "region":    "East Coast, USA",
        "dispute_frequency": 1, "risk_profile": "LOW",
    },
    "hybrid_scores": {
        "rule_score": 1.0, "rule_score_pct": 100.0,
        "fired_rules": [
            "velocity_flag_triggered", "cvv_no_match", "avs_no_match",
            "three_ds_failed", "entry_mode_cnp", "dispute_type_FRAUD",
            "amount_high_>1000", "merchant_risk_very_high",
        ],
        "xgb_score": 99.96, "iso_score": 100.0,
        "ai_score_pct": 100.0,
        "final_score": 0.9999, "final_score_pct": 100.0,
        "decision": "REJECT", "hybrid_confidence": "HIGH",
        "adjustments": [],
        "weights": {"rule": 0.60, "ai": 0.40},
        "model_version": "2.0",
    },
}


def print_line(char="─", width=65):
    print(char * width)


def print_quality(q: dict):
    print_line()
    print("  QUALITY ASSESSMENT")
    print_line()
    grade_icon = {"A": "✓✓", "B": "✓", "C": "~", "D": "!", "F": "✗"}.get(q["grade"], "?")
    print(f"  Overall Score      : {q['overall']}/100  [{grade_icon} Grade {q['grade']}]")
    print(f"  Regulatory Cites   : {q['regulatory_compliance']}/100")
    print(f"  Evidence Coverage  : {q['evidence_coverage']}/100")
    print(f"  Decision Clarity   : {q['decision_clarity']}/100")
    print(f"  Structure Complete : {q['structural_completeness']}/100")
    if q.get("hallucination_flags"):
        print(f"\n  ⚠  Hallucination flags: {q['hallucination_flags']}")
    if q.get("missing_sections"):
        print(f"  ⚠  Missing sections  : {', '.join(q['missing_sections'])}")
    if q.get("requires_human_review"):
        print("\n  ⚠  REQUIRES HUMAN REVIEW before sending")
    else:
        print("\n  ✓  Letter passes all quality checks")


def main():
    parser = argparse.ArgumentParser(
        description="Visa Legal RAG — Free Stack (Groq + FAISS + MiniLM)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py                                         # mock mode (instant, no API key)
  python main.py --provider groq                         # Groq LLaMA 3.1 8B (~10-15s)
  python main.py --provider groq --fast                  # 8B fast mode (~6-8s)
  python main.py --provider groq --model llama-3.1-70b-versatile  # 70B higher quality
  python main.py --case data/sample_cases/fraud_high_risk.json
  python main.py --verbose                               # show retrieval details
  python main.py --output output/letter.txt              # save to file

Speed guide (Groq free tier = 100 tok/sec on 8B):
  --fast          : max_tokens=600, ~6-8s,  concise letter
  (default)       : max_tokens=1000, ~10-15s, balanced
  --max-tokens 1500: ~20-26s, full detailed letter
  --model llama-3.1-70b-versatile: same speed, better quality
        """
    )
    parser.add_argument("--case",     type=str, default=None,
                        help="Path to dispute case JSON. Defaults to built-in sample.")
    parser.add_argument("--provider", type=str, default=None,
                        choices=["groq", "mock"],
                        help="LLM provider. Default: reads from .env (LLM_PROVIDER=groq)")
    parser.add_argument("--model",    type=str, default=None,
                        help="Groq model name. E.g. llama-3.1-70b-versatile")
    parser.add_argument("--output",   type=str, default=None,
                        help="Save letter to this file path.")
    parser.add_argument("--verbose",  action="store_true",
                        help="Print retrieval details (query, scores, chunks).")
    parser.add_argument("--top-k",      type=int,  default=None,
                        help="Number of regulatory chunks to retrieve (default: 5).")
    parser.add_argument("--fast",       action="store_true",
                        help="Fast mode: max_tokens=600 for quicker generation (~6-8s).")
    parser.add_argument("--max-tokens", type=int,  default=None,
                        help="Override max output tokens (default: 1000). Lower=faster.")
    parser.add_argument("--no-customer-letter", action="store_true",
                        help="Skip customer letter generation (internal report only).")
    args = parser.parse_args()

    # Load dispute case
    if args.case:
        case_path = Path(args.case)
        if not case_path.exists():
            print(f"✗ Case file not found: {args.case}")
            sys.exit(1)
        dispute = json.loads(case_path.read_text())
        print(f"\n  Case loaded : {args.case}")
    else:
        dispute = SAMPLE_DISPUTE
        print("\n  Using built-in sample: FRAUD / HIGH-RISK / REJECT")
        print("  (Use --case to load your own dispute JSON)")

    # Determine token budget
    if args.fast:
        max_tok = 600
        print("  ⚡ Fast mode: max_tokens=600 (~6-8s on Groq 8B)")
    elif args.max_tokens:
        max_tok = args.max_tokens
    else:
        max_tok = None  # uses .env default (1000)

    # Initialise pipeline
    pipeline = LegalRAGPipeline(
        llm_provider=args.provider,
        llm_model=args.model,
        top_k=args.top_k,
        max_tokens=max_tok,
    )

    # Display case summary
    print_line("═")
    print(f"  Dispute Type  : {dispute.get('dispute_type', 'N/A')}")
    print(f"  AI Decision   : {dispute.get('decision', 'N/A')}")
    print(f"  Amount        : {dispute.get('currency','USD')} {float(dispute.get('amount',0)):,.2f}")
    print(f"  Merchant      : {dispute.get('merchant_name', dispute.get('merchant',{}).get('name','N/A'))}")
    print_line("═")
    print()

    # Generate letter
    print("  Generating dispute response letter...")
    result = pipeline.generate_letter(dispute, verbose=args.verbose)

    # Print letter
    print_line("═")
    print("  GENERATED DISPUTE RESPONSE LETTER")
    print_line("═")
    print(result["letter"])

    # Stats
    meta = result["llm_metadata"]
    print(f"\n  Generated via : {meta['provider']} / {meta['model']}")
    print(f"  Tokens used   : {meta.get('input_tokens','N/A')} in / {meta.get('output_tokens','N/A')} out")
    print(f"  Time          : {result['processing_time_ms']:.0f}ms total")

    # Retrieved chunks summary
    chunks = result["retrieved_chunks"]
    if chunks:
        print(f"\n  Regulatory chunks retrieved: {len(chunks)}")
        for i, c in enumerate(chunks):
            src = c["metadata"].get("source_name", "?")[:45]
            sec = c["metadata"].get("section", "")[:40]
            print(f"    [{i+1}] score={c['score']:.3f}  {src} — {sec}")
    else:
        print("\n  ⚠  No chunks retrieved (FAISS index may be empty — run ingest.py)")

    # Quality report
    print()
    print_quality(result["quality_score"])
    print_line()

    # ── Save internal report ──────────────────────────────────────────────
    output_dir = Path("output")
    output_dir.mkdir(exist_ok=True)
    ts      = datetime.now().strftime("%Y%m%d_%H%M%S")
    did     = str(dispute.get("dispute_id", "case"))[-8:]

    internal_path = output_dir / f"internal_report_{ts}_{did}.txt"
    internal_path.write_text(result["letter"], encoding="utf-8")
    print(f"\n  ✓ Internal report  : {internal_path}")

    if args.output:
        out = Path(args.output)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(result["letter"], encoding="utf-8")
        print(f"  ✓ Saved to         : {out}")

    # ── Generate and save customer letter ─────────────────────────────────
    if not args.no_customer_letter:
        try:
            customer_result = generate_customer_letter(
                internal_report=result["letter"],
                generator=pipeline.generator,
                dispute=dispute,
            )
            customer_letter = customer_result["customer_letter"]

            # Save customer letter
            case_id        = dispute.get("dispute_id", "case")
            customer_path  = output_dir / f"customer_letter_{case_id}.txt"
            customer_path.write_text(customer_letter, encoding="utf-8")

            print_line("═")
            print("  CUSTOMER-FACING DISPUTE LETTER")
            print_line("═")
            print(customer_letter)
            print_line()
            print(f"  ✓ Customer letter  : {customer_path}")
            mode = customer_result.get("generation_mode", "?")
            print(f"  ✓ Generation mode  : {mode}")

            result["customer_letter"]       = customer_letter
            result["customer_letter_path"]  = str(customer_path)
            result["transformed_data"]      = customer_result["transformed_data"]

        except Exception as e:
            print(f"\n  ⚠ Customer letter generation failed: {e}")
            print("  Internal report was saved successfully.")
    else:
        print("  (Customer letter skipped — use without --no-customer-letter to enable)")

    return result


if __name__ == "__main__":
    main()
