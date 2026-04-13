"""
src/prompt_template.py
-----------------------
Cleaned version: Handles formatting of dispute facts into the User Prompt.
The System Prompt and dual-document logic are now managed in llm_generator.py.
"""

from typing import Dict, Any, List

# ─────────────────────────────────────────────────────────────────────────────
# USER PROMPT TEMPLATE
# ─────────────────────────────────────────────────────────────────────────────
USER_PROMPT_TEMPLATE = """Generate TWO documents for the following dispute case.

═══════════════════════════════════════════════════
DISPUTE CASE FACTS
═══════════════════════════════════════════════════

Case Reference:      {case_reference}
Dispute ID:          {dispute_id}
Dispute Type:        {dispute_type}
Amount:              {currency} {amount}
Date:                {transaction_date}
Merchant:            {merchant_name}


Final Decision:      {decision}
Cardholder Profile:  {cardholder_risk_profile} risk (prior disputes: {cardholder_freq})

Authorization findings:
  Entry Mode:        {entry_mode}
  CVV Verification:  {cvv_match}
  Address Check:     {avs_result}
  Authentication:    {three_ds_status}
  Activity Pattern:  {velocity_flag_label}

Key signals flagged: {fired_rules_formatted}

═══════════════════════════════════════════════════
RETRIEVED REGULATORY CONTEXT
(Cite ONLY from here — maximum 1–2 regulations)
═══════════════════════════════════════════════════

{regulatory_context}

═══════════════════════════════════════════════════
DOCUMENT A — INTERNAL LEGAL DOCUMENT
═══════════════════════════════════════════════════

Write the internal document using EXACTLY these section headers:

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
VISA DISPUTE RESOLUTION — OFFICIAL RESPONSE
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
DATE:           [today's date]
CASE REFERENCE: {case_reference}
DISPUTE TYPE:   {dispute_type}
AMOUNT:         {currency} {amount}
MERCHANT:       {merchant_name}
DECISION:       {decision}

1. SUMMARY OF DISPUTE
2. KEY FINDINGS
3. REGULATORY BASIS
4. DECISION AND JUSTIFICATION
5. NEXT STEPS
6. RECOMMENDATIONS

===CUSTOMER EMAIL===

═══════════════════════════════════════════════════
DOCUMENT B — CUSTOMER EMAIL
═══════════════════════════════════════════════════

Subject: Dispute Resolution Update – {case_reference}

Dear Valued Customer,

→ Provide a professional and empathetic explanation of the decision.
→ Translate technical terms like CVV, AVS, and 3DS into plain English.
→ For APPROVED: Explain refund timeline.
→ For REJECTED: Explain the option for further evidence.

Sincerely,
Visa Dispute Resolution Team
Reference: {case_reference}

Write both complete documents now:"""


def format_fired_rules(fired_rules: List[str]) -> str:
    """Format fired rules into readable plain-language signals."""
    if not fired_rules:
        return "None"
    translations = {
        "velocity_flag_triggered":  "Unusual transaction velocity detected",
        "cvv_no_match":             "Card security code could not be verified",
        "cvv_match":                "Card security code verified",
        "avs_no_match":             "Billing address mismatch",
        "avs_match":                "Billing address verified",
        "three_ds_failed":          "Payment authentication failed",
        "three_ds_authenticated":   "Payment authentication passed",
        "entry_mode_cnp":           "Online / card-not-present transaction",
        "entry_mode_chip":          "Chip card transaction",
        "dispute_type_fraud":       "Transaction flagged as fraud",
        "merchant_risk_very_high":  "Merchant elevated risk profile",
        "merchant_risk_high":       "Merchant high risk profile",
        "amount_high_>1000":        "High-value transaction",
        "amount_high_>5000":        "Very high-value transaction",
    }
    result = []
    for rule in fired_rules[:6]:
        key = rule.lower()
        label = translations.get(key, rule.replace("_", " ").title())
        result.append(f"  • {label}")
    return "\n".join(result)


def build_prompt(
    dispute_input: Dict[str, Any],
    regulatory_context: str,
    retrieved_chunks: List[Dict[str, Any]],
) -> Dict[str, str]:
    """
    Build the User Prompt component. 
    Note: SYSTEM_PROMPT is now handled by the LLMGenerator class.
    """
    tx    = dispute_input.get("transaction", {})
    auth  = dispute_input.get("authorization", {})
    merch = dispute_input.get("merchant", {})
    ch    = dispute_input.get("cardholder", {})
    hs    = dispute_input.get("hybrid_scores", {})

    fired_rules  = hs.get("fired_rules", dispute_input.get("fired_rules", []))
    velocity_on  = auth.get("velocity_flag", False)

    case_ref = f"VSA-{dispute_input.get('dispute_id', 'UNKNOWN')[:18]}".replace("DIS-", "VSA-")

    # Translation logic
    velocity_label = "Unusual activity detected" if velocity_on else "Normal activity"
    cvv_label = {"MATCH": "Verified", "NO_MATCH": "Could not be verified"}.get(auth.get("cvv_match", ""), "N/A")
    avs_label = {"MATCH": "Address verified", "NO_MATCH": "Address mismatch"}.get(auth.get("avs_result", ""), "N/A")
    tds_label = {"AUTHENTICATED": "Completed successfully", "FAILED": "Failed"}.get(auth.get("three_ds_status", ""), "N/A")
    entry_label = {"CNP": "Online", "CHIP_PIN": "Chip and PIN"}.get(auth.get("entry_mode", ""), "N/A")

    user_prompt = USER_PROMPT_TEMPLATE.format(
        case_reference          = case_ref,
        dispute_id              = dispute_input.get("dispute_id", "N/A"),
        dispute_type            = tx.get("dispute_type", dispute_input.get("dispute_type", "UNKNOWN")).replace("_", " "),
        currency                = tx.get("currency", dispute_input.get("currency", "USD")),
        amount                  = f"{float(tx.get('amount', dispute_input.get('amount', 0))):,.2f}",
        transaction_date        = tx.get("date", dispute_input.get("created_at", "N/A")[:10]),
        merchant_name           = merch.get("name", dispute_input.get("merchant_name", "Unknown Merchant")),
        merchant_category       = merch.get("category", "N/A"),
        merchant_region         = merch.get("region", dispute_input.get("merchant_region", "N/A")),
        cardholder_risk_profile = ch.get("risk_profile", "N/A"),
        cardholder_freq         = ch.get("dispute_frequency", "N/A"),
        decision                = hs.get("decision", dispute_input.get("decision", "REVIEW")),
        entry_mode              = entry_label,
        cvv_match               = cvv_label,
        avs_result              = avs_label,
        three_ds_status         = tds_label,
        velocity_flag_label     = velocity_label,
        fired_rules_formatted   = format_fired_rules(fired_rules),
        regulatory_context      = regulatory_context,
    )

    return {"user": user_prompt}