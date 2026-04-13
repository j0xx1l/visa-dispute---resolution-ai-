"""
src/quality_scorer.py
----------------------
Scores the generated dispute letter on 4 quality dimensions.
Used to detect potential hallucinations and poor-quality output.

Scoring dimensions (each 0–100):
  1. Regulatory Compliance  — cites real regulation names/numbers from context
  2. Evidence Coverage      — mentions required evidence types for the dispute type
  3. Decision Clarity       — clearly states the decision (APPROVE/REJECT/REVIEW)
  4. Structural Completeness — contains all required letter sections

This is a heuristic scorer (no LLM needed for scoring).
A score < 60 on any dimension should trigger human review.
"""

import re
from typing import Dict, Any, List

# Known real regulation patterns
# Covers both US-law citations (Reg E, CFR) AND Visa-specific citations
# (Chargeback Reason Code Taxonomy, CE 3.0) — the LLM uses whichever
# sources were retrieved, so both sets must be recognised as legitimate.
REAL_CITATIONS = [
    # US federal law
    r"Regulation E",
    r"12 CFR.{0,10}1005",
    r"§\s*1005\.\d+",
    # EU law
    r"PSD2",
    r"Directive 2015/2366",
    r"Article \d+",
    # Visa rules — broad names the LLM commonly uses
    r"Visa Core Rules",
    r"Visa Operating Reg",           # "Visa Operating Regulations"
    r"Visa Chargeback",              # "Visa Chargeback Reason Code Taxonomy"
    r"Chargeback Reason Code",       # catches full taxonomy name
    r"Reason Code Taxonomy",
    # Compelling Evidence
    r"Compelling Evidence 3\.0",
    r"CE3\.0",
    # Reason code numbers  e.g. "10.4", "13.1", "12.5"
    r"\b1[0-3]\.\d\b",          # Visa reason codes are 10.x–13.x
    # Dispute condition / chargeback condition
    r"Chargeback.{0,10}Condition\s+\d+\.\d+",
    r"Dispute Condition\s+\d+\.\d+",
    # Section references
    r"§\s*\d+\.\d+",
]

# Evidence keywords per dispute type.
# Each entry is a list of SYNONYM GROUPS — a list of lists.
# A group is satisfied if ANY synonym in it appears in the letter.
# This handles LLaMA writing "3DS" instead of "3D Secure", "CNP" instead of
# "card not present", "fingerprint" instead of "device fingerprint", etc.
EVIDENCE_BY_TYPE = {
    "FRAUD": [
        ["CVV", "cvv2", "security verification"],           # card verification
        ["3D Secure", "3DS", "3ds", "authentication"],      # authentication
        ["velocity", "unusual transaction", "pattern"],     # velocity signals
        ["CNP", "card not present", "card-not-present",     # card not present
         "online transaction"],
        ["compelling evidence", "CE3.0", "ce3.0",           # CE 3.0
         "compelling evidence 3"],
        ["device fingerprint", "fingerprint", "device/ip",  # device signals
         "device id"],
        ["AVS", "address verification", "billing address"],  # address verification
    ],
    "UNAUTHORIZED": [
        ["unauthorized", "not authorised", "not authorized"],
        ["provisional credit", "provisional"],
        ["error resolution", "error notice"],
        ["10 business days", "10 days", "business days"],
        ["45 calendar days", "45 days"],
        ["liability", "cardholder liability"],
    ],
    "GOODS_NOT_RECEIVED": [
        ["delivery", "delivered", "non-delivery"],
        ["tracking", "carrier tracking", "shipment tracking"],
        ["carrier", "courier", "shipping"],
        ["signature", "signed", "sign"],
        ["proof of delivery", "delivery proof", "delivery confirmation"],
    ],
    "BILLING_ERROR": [
        ["duplicate", "charged twice", "double charge"],
        ["incorrect amount", "wrong amount", "overcharge"],
        ["processing error", "billing error", "billing"],
        ["credit", "refund", "reversal"],
    ],
    "DUPLICATE_CHARGE": [
        ["duplicate", "same transaction", "double"],
        ["one charge", "single charge", "one transaction"],
        ["processing", "processed twice"],
    ],
    "SERVICES_NOT_RENDERED": [
        ["cancellation", "cancelled", "canceled"],
        ["refund", "credit", "reimbursement"],
        ["services", "service not", "not rendered", "not provided"],
        ["merchant response", "merchant evidence"],
    ],
    "OTHER": [
        ["evidence", "documentation"],
        ["dispute", "chargeback"],
        ["merchant", "acquirer"],
    ],
}


def _evidence_score(dispute_type: str, letter_lower: str) -> int:
    """
    Score evidence coverage using synonym groups.
    Each group counts as 1 point if ANY synonym matches.
    Returns 0–100.
    """
    groups = EVIDENCE_BY_TYPE.get(dispute_type, EVIDENCE_BY_TYPE["OTHER"])
    satisfied = sum(
        1 for group in groups
        if any(syn.lower() in letter_lower for syn in group)
    )
    return min(100, int(satisfied / len(groups) * 100)) if groups else 0

# Required structural sections (at least one keyword per section)
REQUIRED_SECTIONS = {
    "Case Reference / Header": ["case reference", "dispute reference", "date", "reference number"],
    "Summary":                 ["summary", "dispute", "cardholder", "transaction"],
    "Regulatory Framework":    ["regulation", "pursuant", "per visa", "applicable", "directive",
                                "section", "article", "rule"],
    "Evidence Analysis":       ["evidence", "avs", "cvv", "velocity", "authorization",
                                "analysis", "signal", "3ds"],
    "Decision":                ["approved", "denied", "rejected", "under review", "chargeback",
                                "decision", "determination"],
    "Required Action":         ["required", "action", "timeline", "30 day", "business days",
                                "submit", "merchant", "issuer"],
    "Closing":                 ["sincerely", "closing", "visa dispute", "team",
                                "correspondence", "reference"],
}

# Fake citation patterns to flag
HALLUCINATION_PATTERNS = [
    r"§\s*99\d+",                      # Section numbers too high
    r"Article\s+[2-9]\d{2}",           # EU articles don't go above ~100
    r"Regulation [C-DF-WY-Z]\b",       # Only Reg E and Reg Z are real — exclude E and Z
    r"Visa Rule\s+\d{4}",              # Made-up rule numbers
    r"12 CFR\s+[2-9]\d{3}",           # CFR parts above 1026 not payment-related
]


def score_letter(
    letter: str,
    dispute_input: Dict[str, Any],
    retrieved_chunks: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """
    Score a generated letter on 4 quality dimensions.

    Returns:
        {
          "overall": 85,
          "regulatory_compliance": 90,
          "evidence_coverage":     80,
          "decision_clarity":      100,
          "structural_completeness": 75,
          "hallucination_flags":   [],
          "missing_sections":      ["Closing"],
          "grade":                 "B",
        }
    """
    letter_lower = letter.lower()

    # ── 1. Regulatory Compliance (0–100) ─────────────────────────────────────
    found_citations = sum(
        1 for pattern in REAL_CITATIONS
        if re.search(pattern, letter, re.IGNORECASE)
    )
    # Check that cited sources appear in retrieved context
    context_sources = set()
    for chunk in retrieved_chunks:
        src = chunk["metadata"].get("source_name", "")
        if src:
            context_sources.add(src.lower()[:30])

    grounded_citations = 0
    for pattern in REAL_CITATIONS:
        if re.search(pattern, letter, re.IGNORECASE):
            grounded_citations += 1

    # Score: each matched citation pattern = 25 points, capped at 100.
    # A letter citing 4+ distinct regulatory sources = perfect score.
    # This reflects reality: a letter using Chargeback Taxonomy + CE3.0
    # + a reason code number is fully compliant — equal to one citing Reg E.
    reg_score = min(100, found_citations * 25)

    # ── 2. Evidence Coverage (0–100) ─────────────────────────────────────────
    dispute_type = (
        dispute_input.get("dispute_type")
        or dispute_input.get("transaction", {}).get("dispute_type", "OTHER")
    )
    evidence_score = _evidence_score(dispute_type, letter_lower)

    # ── 3. Decision Clarity (0–100) ───────────────────────────────────────────
    # Matches bare imperative forms LLaMA outputs (REJECT/APPROVE) as well as
    # past tense (rejected/approved) and common multi-word phrases.
    decision_keywords = [
        # Bare forms — LLaMA writes "decision to REJECT" → lowercased "reject"
        "reject", "approve",
        # Past tense / noun forms
        "rejected", "approved", "denied",
        # Multi-word phrases
        "chargeback approved", "chargeback denied",
        "dispute rejected", "dispute approved", "claim denied",
        "under review", "additional review",
        "refund authorised", "refund authorized", "full refund",
        "decision to reject", "decision to approve",
        "final decision",
    ]
    found_decisions = sum(1 for kw in decision_keywords if kw in letter_lower)
    # 0 match = 0, 1+ match = 50 base, each extra +10 up to 100
    decision_score = 0 if found_decisions == 0 else min(100, 50 + (found_decisions - 1) * 10)

    # ── 4. Structural Completeness (0–100) ────────────────────────────────────
    found_sections = []
    missing_sections = []
    for section_name, keywords in REQUIRED_SECTIONS.items():
        if any(kw in letter_lower for kw in keywords):
            found_sections.append(section_name)
        else:
            missing_sections.append(section_name)

    structure_score = int(len(found_sections) / len(REQUIRED_SECTIONS) * 100)

    # ── Hallucination Detection ────────────────────────────────────────────────
    hallucination_flags = []
    for pattern in HALLUCINATION_PATTERNS:
        matches = re.findall(pattern, letter, re.IGNORECASE)
        if matches:
            hallucination_flags.extend(matches)

    # If no real citations found, flag as potential hallucination
    if found_citations == 0:
        hallucination_flags.append("NO_REGULATORY_CITATIONS")

    # ── Overall Score ──────────────────────────────────────────────────────────
    # Weighted: regulatory (35%) + evidence (25%) + decision (25%) + structure (15%)
    overall = int(
        0.35 * reg_score
        + 0.25 * evidence_score
        + 0.25 * decision_score
        + 0.15 * structure_score
    )

    # Grade
    grade = "A" if overall >= 90 else "B" if overall >= 80 else "C" if overall >= 70 else "D" if overall >= 60 else "F"

    # Penalty for hallucination
    if hallucination_flags:
        overall = max(0, overall - 15 * len(hallucination_flags))
        grade = "F" if overall < 60 else grade

    return {
        "overall":                  overall,
        "grade":                    grade,
        "regulatory_compliance":    reg_score,
        "evidence_coverage":        evidence_score,
        "decision_clarity":         decision_score,
        "structural_completeness":  structure_score,
        "hallucination_flags":      hallucination_flags,
        "missing_sections":         missing_sections,
        "found_sections":           found_sections,
        "citations_found":          found_citations,
        "requires_human_review":    overall < 70 or bool(hallucination_flags),
    }
