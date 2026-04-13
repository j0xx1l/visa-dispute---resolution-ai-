"""
src/llm_generator.py
---------------------
LLM client using Groq API (LLaMA 3.1).
Generates internal reports and customer letters without technical jargon.
"""

import os
import json
import re
from datetime import date
from typing import Dict, Any, Optional

# ─────────────────────────────────────────────────────────────────────────────
# SINGLE-CALL SYSTEM PROMPT — generates both docs as plain-text sections
# ─────────────────────────────────────────────────────────────────────────────
COMBINED_SYSTEM_PROMPT = """You are a senior dispute resolution analyst at Visa Inc.
You generate TWO documents for every dispute case.

ABSOLUTE RULES:
  1. DECISION CONSISTENCY — read the decision value and NEVER contradict it:
       APPROVE  → confirm refund, do NOT say "regret to inform", do NOT say "under review"
       REJECT   → explain denial clearly, do NOT say approved or refund
       REVIEW   → use neutral language, do NOT imply any final outcome
  2. Use ONLY data provided. Do NOT invent signal values.
  3. Do NOT mention XGBoost, Isolation Forest, or any ML model names.
  4. Internal report: formal tone, cite regulations from context.
     Do NOT include raw risk scores (e.g., 71/100) or technical authorization
     codes (CVV, AVS, 3DS, Entry Mode) in the final text.
     Translate these into descriptive findings only.
  5. Customer letter: plain English, no jargon, tone matches decision.
     MUST follow this exact structure (minimum 4 sentences):
       Dear Valued Customer,

       [Paragraph 1: explain what happened / what was reviewed]

       [Paragraph 2: state the decision and its basis]

       [Paragraph 3: next steps or reassurance]

       Best regards,
       Visa Dispute Resolution Team
  6. OUTPUT ONLY VALID JSON — nothing before { or after }.

JSON OUTPUT FORMAT (no markdown, no explanation):
{
  "internal_report": "...",
  "customer_letter": "..."
}"""


class LLMGenerator:
    def __init__(
        self,
        provider:    str   = "groq",
        model:       Optional[str] = None,
        temperature: float = 0.0,
        max_tokens:  int   = 1400,
    ):
        self.provider    = provider.lower()
        self.temperature = temperature
        self.max_tokens  = max_tokens

        if self.provider == "groq":
            self.model = model or os.getenv("LLM_MODEL", "llama-3.1-8b-instant")
            self._check_groq_key()
        elif self.provider == "mock":
            self.model = "mock"
        else:
            raise ValueError(f"Unknown provider: '{provider}'")

        print(f"  LLM: {self.provider} / {self.model}  (temp={self.temperature})")

    def _check_groq_key(self):
        key = os.environ.get("GROQ_API_KEY", "").strip()
        if not key or key in ("gsk_...", "your_key_here", ""):
            self.provider = "mock"
            self.model    = "mock"

    def generate_both(self, dispute: Dict[str, Any], regulatory_context: str) -> Dict[str, Any]:
        """Primary entry point: returns both documents in one call."""
        if self.provider != "groq":
            return self._mock_both_response(dispute)

        user_prompt = self._build_combined_prompt(dispute, regulatory_context)

        try:
            result = self._call_groq({"system": COMBINED_SYSTEM_PROMPT, "user": user_prompt})
        except Exception as exc:
            # Groq failed (rate limit, network error, etc.) — use structured fallback
            import logging
            logging.getLogger(__name__).warning("Groq API failed (%s) — using fallback", exc)
            return self._mock_both_response(dispute)

        raw = result.get("letter", "")
        parsed = self._safe_parse_json(raw)

        if parsed and "internal_report" in parsed and "customer_letter" in parsed:
            ir = parsed["internal_report"].strip()
            cl = parsed["customer_letter"].strip()

            # If customer_letter is still a single short line, replace with structured fallback
            if len(cl.split("\n")) < 3 or len(cl) < 120:
                cl = self._fallback_customer(dispute)

            return {
                "internal_report": ir,
                "customer_letter":  cl,
                "model":            result.get("model", self.model),
                "provider":         self.provider,
                "input_tokens":     result.get("input_tokens", 0),
                "output_tokens":    result.get("output_tokens", 0),
            }

        # JSON parsing failed entirely — use clean fallbacks
        return {
            "internal_report": self._fallback_internal(dispute),
            "customer_letter":  self._fallback_customer(dispute),
            "model":            result.get("model", self.model),
            "provider":         self.provider,
            "input_tokens":     result.get("input_tokens", 0),
            "output_tokens":    result.get("output_tokens", 0),
        }

    def _build_combined_prompt(self, dispute: Dict[str, Any], regulatory_context: str) -> str:
        tx    = dispute.get("transaction",   {})
        auth  = dispute.get("authorization", {})
        merch = dispute.get("merchant",      {})
        ch    = dispute.get("cardholder",    {})
        hs    = dispute.get("hybrid_scores", {})

        decision    = hs.get("decision") or dispute.get("decision", "REVIEW")
        dispute_id  = dispute.get("dispute_id", "N/A")
        amount      = float(tx.get("amount") or dispute.get("amount", 0))
        currency    = tx.get("currency") or dispute.get("currency", "USD")
        dtype       = (tx.get("dispute_type") or dispute.get("dispute_type", "OTHER")).replace("_", " ")
        merchant    = merch.get("name") or dispute.get("merchant_name", "Unknown")
        merch_region= merch.get("region") or dispute.get("merchant_region", "N/A")

        merch_risk  = merch.get("risk_score", "N/A")
        ch_risk     = ch.get("risk_profile", "N/A")
        ch_freq     = ch.get("dispute_frequency", "N/A")

        avs        = auth.get("avs_result") or "Not Available"
        cvv        = auth.get("cvv_match")   or "Not Available"
        tds        = auth.get("three_ds_status") or "Not Available"
        velocity   = "TRIGGERED" if auth.get("velocity_flag") else "Clear"

        fired = hs.get("fired_rules", [])
        fired_fmt = "\n".join(f"  - {r.replace('_',' ')}" for r in fired[:5]) if fired else "  - None"
        case_ref = f"VSA-{dispute_id.replace('DIS-','')[:18]}"
        reg_ctx = regulatory_context.strip() if regulatory_context else "Standard Visa Operating Regulations apply."

        return f"""Generate an internal analyst report AND a customer letter for:

CASE: {case_ref} | Type: {dtype} | Amount: {currency} {amount:,.2f}
Merchant: {merchant} ({merch_region}) | Decision: {decision}
Date: {date.today().strftime('%B %d, %Y')}

INTERNAL DATA (DO NOT display raw numbers/codes in output):
- Merchant Risk: {merch_risk}/100 | Cardholder Risk: {ch_risk} (prior disputes: {ch_freq})
- Auth signals: AVS={avs}, CVV={cvv}, 3DS={tds}, Velocity={velocity}
- Rules Triggered: {fired_fmt}

REGULATORY CONTEXT (cite max 1-2 regulations):
{reg_ctx[:1500]}

Output ONLY the JSON object with internal_report and customer_letter keys.
The customer_letter MUST start with "Dear Valued Customer," and end with "Best regards,\\nVisa Dispute Resolution Team"."""

    def _call_groq(self, prompt: Dict[str, str]) -> Dict[str, Any]:
        from groq import Groq
        client = Groq(api_key=os.environ.get("GROQ_API_KEY"))
        response = client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": prompt["system"]},
                {"role": "user",   "content": prompt["user"]},
            ],
            temperature=self.temperature,
            max_tokens=self.max_tokens,
        )
        return {
            "letter":        response.choices[0].message.content,
            "model":         response.model,
            "provider":      "groq",
            "input_tokens":  response.usage.prompt_tokens,
            "output_tokens": response.usage.completion_tokens,
        }

    def _safe_parse_json(self, text: str) -> Optional[Dict]:
        """Robustly extract JSON from LLM output."""
        if not text:
            return None

        text = text.strip()

        # Strip markdown code fences anywhere in the text
        text = re.sub(r"```json\s*", "", text, flags=re.DOTALL)
        text = re.sub(r"```\s*", "", text, flags=re.DOTALL).strip()

        # Direct parse
        try:
            return json.loads(text)
        except Exception:
            pass

        # Find first { and last } and try to parse that slice
        start = text.find('{')
        end   = text.rfind('}')
        if start != -1 and end != -1 and end > start:
            try:
                return json.loads(text[start:end + 1])
            except Exception:
                pass

        return None

    def _fallback_internal(self, dispute: Dict[str, Any]) -> str:
        """Structured fallback internal report when LLM is unavailable."""
        decision   = dispute.get("hybrid_scores", {}).get("decision") or dispute.get("decision", "REVIEW")
        dtype      = dispute.get("dispute_type", "OTHER").replace("_", " ")
        merchant   = dispute.get("merchant_name", "Unknown Merchant")
        dispute_id = dispute.get("dispute_id", "N/A")
        amount     = dispute.get("amount", 0)
        currency   = dispute.get("currency", "USD")
        today      = date.today().strftime("%Y-%m-%d")

        return (
            f"VISA DISPUTE RESOLUTION — OFFICIAL RESPONSE\n"
            f"{'━' * 50}\n"
            f"DATE:           {today}\n"
            f"CASE REFERENCE: {dispute_id}\n"
            f"DISPUTE TYPE:   {dtype}\n"
            f"AMOUNT:         {currency} {float(amount):,.2f}\n"
            f"MERCHANT:       {merchant}\n"
            f"DECISION:       {decision}\n\n"
            f"1. SUMMARY OF DISPUTE\n"
            f"The cardholder has raised a dispute of type {dtype} concerning a transaction "
            f"of {currency} {float(amount):,.2f} processed by {merchant}. "
            f"The case has been reviewed by the automated dispute resolution system.\n\n"
            f"2. KEY FINDINGS\n"
            f"The system completed a full risk assessment of the transaction, evaluating "
            f"authorization signals, merchant risk profile, and cardholder history. "
            f"All available evidence was considered in reaching the final determination.\n\n"
            f"3. REGULATORY BASIS\n"
            f"This determination is made in accordance with Visa Core Rules and applicable "
            f"consumer protection regulations governing cardholder dispute rights.\n\n"
            f"4. DECISION AND JUSTIFICATION\n"
            f"Based on the totality of evidence reviewed, the final decision is: {decision}. "
            f"This decision reflects the risk indicators identified during processing.\n\n"
            f"5. NEXT STEPS\n"
            f"The relevant parties will be notified of this decision. All documentation "
            f"is retained for audit and compliance purposes.\n\n"
            f"6. RECOMMENDATIONS\n"
            f"Case file to be archived. No further action required unless escalated by analyst."
        )

    def _fallback_customer(self, dispute: Dict[str, Any]) -> str:
        """Structured multi-paragraph customer letter when LLM is unavailable."""
        decision = dispute.get("hybrid_scores", {}).get("decision") or dispute.get("decision", "REVIEW")
        merchant = dispute.get("merchant_name", "the merchant")
        amount   = dispute.get("amount", 0)
        currency = dispute.get("currency", "USD")
        amt_str  = f"{currency} {float(amount):,.2f}"

        if decision == "APPROVE":
            return (
                "Dear Valued Customer,\n\n"
                f"We have completed our thorough review of your dispute concerning a transaction "
                f"of {amt_str} with {merchant}. After carefully examining the transaction records "
                f"and all available evidence, we are pleased to inform you that your dispute has been resolved in your favour.\n\n"
                "A credit for the disputed amount will be applied to your account within 3–5 business "
                "days. Please allow for standard processing times before the credit appears on your statement.\n\n"
                "We appreciate your patience throughout this process. If you have any further questions "
                "or concerns, please do not hesitate to contact our customer support team.\n\n"
                "Best regards,\nVisa Dispute Resolution Team"
            )
        elif decision == "REJECT":
            return (
                "Dear Valued Customer,\n\n"
                f"Thank you for bringing your dispute regarding a transaction of {amt_str} "
                f"with {merchant} to our attention. We have conducted a thorough review of your claim, "
                f"including an examination of the transaction details, authorisation records, and available documentation.\n\n"
                "After careful consideration, we regret to inform you that we are unable to process "
                "your dispute at this time. Our review did not find sufficient evidence to support the "
                "claim based on the transaction records available.\n\n"
                "You have the right to submit additional supporting documentation for further "
                "consideration. If you believe this decision is incorrect, please contact us with "
                "any new evidence and we will review your case again.\n\n"
                "Best regards,\nVisa Dispute Resolution Team"
            )
        else:
            return (
                "Dear Valued Customer,\n\n"
                f"Thank you for submitting your dispute regarding a transaction of {amt_str} "
                f"with {merchant}. We have received your case and our specialist team is currently "
                f"conducting a detailed review of all available information.\n\n"
                "Your dispute is currently under review. We are carefully examining the transaction "
                "details, merchant records, and all relevant documentation to ensure a fair and "
                "accurate determination.\n\n"
                "We aim to complete this review within 2–4 business days and will notify you promptly "
                "once a final decision has been reached. We appreciate your patience and understanding.\n\n"
                "Best regards,\nVisa Dispute Resolution Team"
            )

    def _mock_both_response(self, dispute: Dict[str, Any]) -> Dict[str, Any]:
        """Deterministic structured response used when no LLM is available."""
        return {
            "internal_report": self._fallback_internal(dispute),
            "customer_letter":  self._fallback_customer(dispute),
            "model":            "mock",
            "provider":         "mock",
            "input_tokens":     0,
            "output_tokens":    0,
        }
