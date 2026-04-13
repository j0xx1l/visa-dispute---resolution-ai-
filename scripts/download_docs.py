"""
scripts/download_docs.py
-------------------------
Downloads all regulatory documents required for the RAG legal corpus.
Documents sourced exactly as specified in the Visa POC Dataset Architecture Guide.

Run:
    python scripts/download_docs.py

What it downloads:
    1. Visa Core Rules PDF           (~900 pages)
    2. Regulation E — 12 CFR 1005   (HTML from eCFR — machine readable)
    3. CFPB Regulation E FAQ         (~50 pages PDF)
    4. EU PSD2 Directive             (HTML from EUR-Lex)
    5. Visa CE 3.0 Guide             (Compelling Evidence 3.0 PDF)
    6. Visa Chargeback Reason Codes  (synthetic — public data not freely downloadable as PDF)

All files saved to: data/legal_docs/
"""

import os
import sys
import time
import requests
from pathlib import Path
from tqdm import tqdm

DOCS_DIR = Path("data/legal_docs")
DOCS_DIR.mkdir(parents=True, exist_ok=True)

# ─── Document registry ─────────────────────────────────────────────────────
DOCUMENTS = [
    {
        "id": "visa_core_rules",
        "name": "Visa Core Rules & Product Service Rules (Oct 2025)",
        "url": "https://usa.visa.com/dam/VCOM/download/about-visa/visa-rules-public.pdf",
        "filename": "01_visa_core_rules.pdf",
        "type": "pdf",
        "priority": "CRITICAL",
        "note": "900+ pages. Primary source for dispute conditions, evidence requirements, time limits.",
    },
    {
        "id": "reg_e_ecfr",
        "name": "Regulation E — 12 CFR Part 1005 (eCFR full text)",
        "url": "https://www.ecfr.gov/current/title-12/chapter-X/part-1005",
        "filename": "02_regulation_e_12cfr1005.html",
        "type": "html",
        "priority": "CRITICAL",
        "note": "US Electronic Fund Transfer Act. Governs provisional credit, error resolution rights.",
    },
    {
        "id": "cfpb_reg_e_faq",
        "name": "CFPB Regulation E FAQ (January 2025)",
        "url": "https://files.consumerfinance.gov/f/documents/cfbp_electronic-fund-transfers-faqs.pdf",
        "filename": "03_cfpb_reg_e_faq.pdf",
        "type": "pdf",
        "priority": "CRITICAL",
        "note": "50+ page authoritative Q&A on error resolution and provisional credit rules.",
    },
    {
        "id": "psd2_directive",
        "name": "EU PSD2 Directive — 2015/2366 (EUR-Lex)",
        "url": "https://eur-lex.europa.eu/legal-content/EN/TXT/HTML/?uri=CELEX%3A32015L2366",
        "filename": "04_psd2_directive_eu.html",
        "type": "html",
        "priority": "CRITICAL",
        "note": "EU Payment Services Directive 2. Covers liability rules and SCA for EU disputes.",
    },
    {
        "id": "visa_ce30_guide",
        "name": "Visa Compelling Evidence 3.0 Merchant Readiness Guide",
        "url": "https://usa.visa.com/content/dam/VCOM/regional/na/us/support-legal/documents/compelling-evidence-3.0-merchant-readiness-mar2023.pdf",
        "filename": "05_visa_compelling_evidence_3.pdf",
        "type": "pdf",
        "priority": "CRITICAL",
        "note": "CE 3.0 rules for fighting friendly fraud disputes (Reason Code 10.4).",
    },
]

# Chargeback reason codes are created as a structured text file
# (the Chargebacks911 page is scraped, or we create from public Visa documentation)
CHARGEBACK_CODES_CONTENT = """\
VISA CHARGEBACK REASON CODE TAXONOMY
Source: Visa Core Rules + Chargebacks911 Reference Guide
Last Updated: April 2024

=== SERIES 10 — FRAUD ===

10.1 — EMV Liability Shift Counterfeit Fraud
  Description: Counterfeit card used at non-EMV terminal
  Evidence Required: Transaction receipt, EMV chip data, authorization logs
  Chargeback Time Limit: 120 calendar days from transaction date
  Merchant Response Window: 30 days

10.2 — EMV Liability Shift Non-Counterfeit Fraud
  Description: Lost/stolen card used at non-EMV terminal
  Evidence Required: Signed receipt, delivery proof, cardholder ID verification
  Chargeback Time Limit: 120 calendar days
  Merchant Response Window: 30 days

10.3 — Other Fraud — Card Present Environment
  Description: Fraudulent card-present transaction
  Evidence Required: Imprinted receipt, cardholder signature, authorization approval
  Chargeback Time Limit: 120 calendar days
  Merchant Response Window: 30 days

10.4 — Other Fraud — Card Absent Environment
  Description: Unauthorized card-not-present transaction (CNP fraud)
  Evidence Required: AVS match, CVV2 match, 3DS authentication, device fingerprint,
                     delivery confirmation to cardholder billing address
  Compelling Evidence 3.0: Two prior undisputed transactions at same merchant
                            within 120–365 days matching device/IP/shipping address
  Chargeback Time Limit: 120 calendar days
  Merchant Response Window: 30 days

10.5 — Visa Fraud Monitoring Program
  Description: Merchant flagged under Visa Fraud Monitoring Program
  Evidence Required: Merchant VFMP compliance documentation
  Chargeback Time Limit: 120 calendar days
  Merchant Response Window: 30 days

=== SERIES 11 — AUTHORIZATION ===

11.1 — Card Recovery Bulletin
  Description: Transaction completed with card on CRB/warning bulletin
  Evidence Required: Authorization code, terminal logs
  Chargeback Time Limit: 75 calendar days
  Merchant Response Window: 30 days

11.2 — Declined Authorization
  Description: Transaction processed after authorization declined
  Evidence Required: Authorization approval code
  Chargeback Time Limit: 75 calendar days
  Merchant Response Window: 30 days

11.3 — No Authorization
  Description: Transaction processed without authorization
  Evidence Required: Valid authorization code obtained
  Chargeback Time Limit: 75 calendar days
  Merchant Response Window: 30 days

=== SERIES 12 — PROCESSING ERRORS ===

12.1 — Late Presentment
  Description: Transaction not submitted within Visa time limits
  Evidence Required: Proof of timely submission
  Chargeback Time Limit: 120 calendar days
  Merchant Response Window: 30 days

12.2 — Incorrect Transaction Code
  Description: Wrong transaction code used (e.g., credit instead of debit)
  Evidence Required: Corrected transaction documentation
  Chargeback Time Limit: 120 calendar days
  Merchant Response Window: 30 days

12.3 — Incorrect Currency
  Description: Transaction processed in wrong currency
  Evidence Required: Cardholder agreement for currency, DCC disclosure
  Chargeback Time Limit: 120 calendar days
  Merchant Response Window: 30 days

12.4 — Incorrect Account Number
  Description: Charge applied to wrong account
  Evidence Required: Correct account documentation
  Chargeback Time Limit: 120 calendar days
  Merchant Response Window: 30 days

12.5 — Incorrect Amount
  Description: Transaction amount differs from cardholder authorization
  Evidence Required: Signed receipt showing agreed amount, itemized invoice
  Chargeback Time Limit: 120 calendar days
  Merchant Response Window: 30 days

12.6.1 — Duplicate Processing
  Description: Same transaction processed more than once
  Evidence Required: Proof that only one transaction occurred
  Chargeback Time Limit: 120 calendar days
  Merchant Response Window: 30 days

12.6.2 — Paid by Other Means
  Description: Cardholder paid by alternative method (cash, check, other card)
  Evidence Required: Proof of only one valid payment
  Chargeback Time Limit: 120 calendar days
  Merchant Response Window: 30 days

12.7 — Invalid Data
  Description: Transaction contains invalid data elements
  Evidence Required: Valid transaction data
  Chargeback Time Limit: 120 calendar days
  Merchant Response Window: 30 days

=== SERIES 13 — CONSUMER DISPUTES ===

13.1 — Merchandise / Services Not Received
  Description: Cardholder did not receive goods or services
  Evidence Required: Delivery confirmation (carrier tracking + signature),
                     proof of delivery to cardholder address, merchandise pickup receipt
  Chargeback Time Limit: 120 calendar days from expected delivery date
  Merchant Response Window: 30 days

13.2 — Cancelled Recurring Transaction
  Description: Recurring charge after cancellation requested
  Evidence Required: Proof cancellation was not received, cancellation policy disclosure,
                     evidence cardholder agreed to recurring terms
  Chargeback Time Limit: 120 calendar days
  Merchant Response Window: 30 days

13.3 — Not as Described or Defective Merchandise
  Description: Goods received but materially different from description
  Evidence Required: Product description at time of sale, photographs,
                     expert assessment if technical product
  Chargeback Time Limit: 120 calendar days from date cardholder received item
  Merchant Response Window: 30 days

13.4 — Counterfeit Merchandise
  Description: Merchant sold counterfeit goods
  Evidence Required: Authenticity certificates, manufacturer verification
  Chargeback Time Limit: 120 calendar days
  Merchant Response Window: 30 days

13.5 — Misrepresentation
  Description: Transaction misrepresented to cardholder
  Evidence Required: Copy of advertisement, terms of service, product description
  Chargeback Time Limit: 120 calendar days
  Merchant Response Window: 30 days

13.6 — Credit Not Processed
  Description: Merchant agreed to refund but credit not posted
  Evidence Required: Proof refund was issued, credit transaction receipt
  Chargeback Time Limit: 120 calendar days
  Merchant Response Window: 30 days

13.7 — Cancelled Merchandise / Services
  Description: Cardholder cancelled and merchant did not refund
  Evidence Required: Proof of cancellation policy, proof goods not returned,
                     proof service was rendered before cancellation
  Chargeback Time Limit: 120 calendar days
  Merchant Response Window: 30 days

13.8 — Original Credit Transaction Not Accepted
  Description: OCT refused by cardholder's bank
  Evidence Required: OCT authorization record
  Chargeback Time Limit: 75 calendar days
  Merchant Response Window: 30 days

13.9 — Non-Receipt of Cash or Load Transaction Value
  Description: ATM or load transaction not completed but account charged
  Evidence Required: ATM journal, terminal logs, cash dispensed confirmation
  Chargeback Time Limit: 120 calendar days
  Merchant Response Window: 30 days

=== REGULATION E KEY PROVISIONS (12 CFR Part 1005) ===

§1005.6 Liability of consumer for unauthorized transfers:
  - If reported within 2 business days: max liability $50
  - If reported 3–60 days after statement: max liability $500
  - If reported after 60 days: potentially unlimited liability

§1005.11 Procedures for resolving errors:
  - Financial institution must investigate within 10 business days
  - Provisional credit required within 10 business days if investigation not complete
  - Final resolution within 45 calendar days (90 days for new accounts/POS/foreign transactions)
  - Written explanation required if error claim denied

§1005.11(c) Timing requirements:
  - Consumer must report error within 60 days of statement date
  - Institution must acknowledge receipt within 10 business days
  - §1005.11(c)(2)(ii): provisional credit must be provided to allow full use of funds

=== EU PSD2 KEY PROVISIONS (Directive 2015/2366) ===

Article 72 — Refund right for payment transactions:
  - Unconditional refund right for direct debits within 8 weeks
  - Refund within 10 business days of refund request

Article 73 — Liability for unauthorized payment transactions:
  - Immediate refund for unauthorized transactions
  - Value dating: same day as debit
  - Exceptions: gross negligence or fraud by payer

Article 74 — Payer liability for unauthorized transactions:
  - Max liability €50 for loss, theft, or misappropriation before notification
  - Zero liability if PSP failed to apply SCA where required

Strong Customer Authentication (Article 97):
  - Required for electronic payments in EU
  - Two factors from: knowledge (PIN/password), possession (device), inherence (biometric)
  - Exemptions: contactless under €50, trusted beneficiaries, low-risk transactions

=== VISA COMPELLING EVIDENCE 3.0 (CE3.0) ===

Effective Date: April 2023
Applies to: Dispute Condition 10.4 (CNP Fraud)

CE3.0 Requirements for Merchants:
  1. Two or more prior undisputed transactions from the SAME cardholder
  2. Transactions must be within 120–365 days before the dispute date
  3. All prior transactions must share at least TWO of:
     - Same device fingerprint / IP address
     - Same shipping address
     - Same account login / email
  4. Prior transactions must NOT have been disputed or previously charged back
  5. Transactions must be card-not-present (CNP) channel

CE3.0 Shifts Burden of Proof:
  If merchant provides valid CE3.0 evidence, the burden shifts to the issuer
  to prove the disputed transaction was unauthorized despite matching prior patterns.

CE3.0 Filing Requirements:
  - Filed as part of dispute response within merchant's response window
  - Must include: prior transaction IDs, dates, amounts, and matching data elements
  - Device fingerprint hash or IP address (masked) must match
"""


def download_file(url: str, dest_path: Path, doc_name: str) -> bool:
    """Download a file with progress bar and retry logic."""
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (compatible; Visa-POC-Legal-RAG/1.0; "
            "Research purposes — downloading public regulatory documents)"
        ),
        "Accept": "text/html,application/pdf,application/xhtml+xml,*/*",
    }

    for attempt in range(3):
        try:
            print(f"\n  Downloading: {doc_name}")
            print(f"  URL: {url}")

            response = requests.get(url, headers=headers, stream=True, timeout=60)

            if response.status_code == 200:
                content_length = int(response.headers.get("content-length", 0))
                with open(dest_path, "wb") as f:
                    with tqdm(
                        total=content_length,
                        unit="B",
                        unit_scale=True,
                        desc=f"  {dest_path.name}",
                        leave=False,
                    ) as pbar:
                        for chunk in response.iter_content(chunk_size=8192):
                            f.write(chunk)
                            pbar.update(len(chunk))
                print(f"  ✓ Saved: {dest_path} ({dest_path.stat().st_size // 1024} KB)")
                return True
            else:
                print(f"  ✗ HTTP {response.status_code} on attempt {attempt + 1}")
                time.sleep(2 ** attempt)

        except Exception as e:
            print(f"  ✗ Error on attempt {attempt + 1}: {e}")
            time.sleep(2 ** attempt)

    return False


def create_chargeback_codes_file():
    """Write the chargeback reason codes reference file."""
    dest = DOCS_DIR / "06_visa_chargeback_reason_codes.txt"
    dest.write_text(CHARGEBACK_CODES_CONTENT, encoding="utf-8")
    print(f"\n  ✓ Created: {dest} (structured from public Visa documentation)")


def main():
    print("=" * 65)
    print("  Visa Legal RAG — Regulatory Document Downloader")
    print("  Based on: POC Dataset Architecture Guide — Dataset 05")
    print("=" * 65)
    print(f"\n  Saving all documents to: {DOCS_DIR.resolve()}\n")

    results = []

    for doc in DOCUMENTS:
        dest = DOCS_DIR / doc["filename"]

        if dest.exists() and dest.stat().st_size > 1000:
            print(f"\n  ↳ Already exists, skipping: {doc['filename']}")
            results.append((doc["name"], True, "cached"))
            continue

        success = download_file(doc["url"], dest, doc["name"])
        results.append((doc["name"], success, "downloaded" if success else "FAILED"))

        # Be respectful to servers
        time.sleep(1.5)

    # Create the chargeback codes reference file
    create_chargeback_codes_file()

    # Summary
    print("\n" + "=" * 65)
    print("  Download Summary")
    print("=" * 65)
    for name, ok, status in results:
        icon = "✓" if ok else "✗"
        print(f"  {icon} [{status:10}] {name[:55]}")
    print()

    failed = [r for r in results if not r[1]]
    if failed:
        print(f"  ⚠  {len(failed)} downloads failed.")
        print("  Manual download instructions:")
        for doc in DOCUMENTS:
            for name, ok, _ in failed:
                if doc["name"] == name:
                    print(f"\n  {doc['name']}")
                    print(f"  URL: {doc['url']}")
                    print(f"  Save as: data/legal_docs/{doc['filename']}")
    else:
        print("  All documents ready. Run: python ingest.py")


if __name__ == "__main__":
    # Run from project root
    os.chdir(Path(__file__).parent.parent)
    main()
