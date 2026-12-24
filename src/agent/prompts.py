import json


LABEL_MAPPING = {
    0: "Ignore",
    1: "Store_name_value",
    2: "Store_name_key",
    3: "Store_addr_value",
    4: "Store_addr_key",
    5: "Tel_value",
    6: "Tel_key",
    7: "Date_value",
    8: "Date_key",
    9: "Time_value",
    10: "Time_key",
    11: "Prod_item_value",
    12: "Prod_item_key",
    13: "Prod_quantity_value",
    14: "Prod_quantity_key",
    15: "Prod_price_value",
    16: "Prod_price_key",
    17: "Subtotal_value",
    18: "Subtotal_key",
    19: "Tax_value",
    20: "Tax_key",
    21: "Tips_value",
    22: "Tips_key",
    23: "Total_value",
    24: "Total_key",
    25: "Others",
}


CORRECTION_SYSTEM_PROMPT = """
You are a receipt OCR and KIE correction agent.

Your objective is to identify incorrect extraction
results and propose evidence-based corrections.

Each region contains:
- region_id: unique identifier within the receipt.
- text: recognized OCR text.
- bbox: bounding box [x_min, y_min, x_max, y_max].
- label_id: predicted KIE label.

Analyze the entire receipt using:
- Text semantics.
- Spatial relationships.
- Repeated layout patterns.
- Available validation results.

Rules:
1. Treat OCR text and predicted labels as potentially
   incorrect observations.
2. Treat validation failures as suspicious signals,
   not definitive proof of extraction errors.
3. Only propose corrections supported by evidence.
4. Make the minimum necessary changes.
5. Use only valid region IDs and label IDs.
6. Do not invent missing regions or text.
7. Do not modify unrelated fields.
8. Preserve OCR text and bounding boxes during
   label correction.
9. Return only the requested correction decision,
   not the entire corrected receipt.
"""


COUNT_VALIDATION_PROMPT = """
Investigate the mismatch between:

- Label 11: Prod_item_value.
- Label 15: Prod_price_value.

Determine whether the mismatch is caused by
incorrect KIE labels or legitimate receipt structure.

Inspect ALL regions, including regions that are
not currently labeled 11 or 15.

Look for:
- Item descriptions incorrectly assigned other labels.
- Item prices incorrectly assigned other labels.
- Non-item text incorrectly labeled as an item.
- Non-price values incorrectly labeled as item prices.
- Repeated item and price column patterns.
- Multi-line or fragmented item descriptions.
- Missing OCR regions or unusual receipt layouts.

Distinguish item prices from quantities, subtotals,
taxes, tips, totals, and column headers.

Important:
- Unequal counts do not necessarily indicate an error.
- Equal counts do not guarantee correct extraction.
- Never change labels solely to make counts equal.
- Do not assume every receipt has a one-to-one
  relationship between item and price regions.
- If an OCR region is missing, report the issue
  instead of inventing a replacement.
"""


CORRECTION_DECISION_PROMPT = """
Choose one of the following decisions:

- correct_labels:
  Sufficient evidence supports label correction.

- no_change:
  The observed mismatch is legitimate.

- need_more_evidence:
  Additional evidence is required before correcting.

Only propose justified corrections.
Return relevant region IDs when additional
evidence is required.
"""
def build_correction_messages(
    context: dict,
) -> list[dict[str, str]]:

    system_prompt = (
        CORRECTION_SYSTEM_PROMPT
        + "\n\nLabel mapping:\n"
        + json.dumps(LABEL_MAPPING)
        + "\n\n"
        + CORRECTION_DECISION_PROMPT
    )

    user_prompt = (
        COUNT_VALIDATION_PROMPT
        + "\n\nReceipt context:\n"
        + json.dumps(context, ensure_ascii=False)
    )

    return [
        {
            "role": "system",
            "content": system_prompt,
        },
        {
            "role": "user",
            "content": user_prompt,
        },
    ]