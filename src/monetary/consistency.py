"""Arithmetic-only consistency checks on predicted KIE labels."""

from decimal import Decimal
import re
import unicodedata

PRICE, SUBTOTAL, TAX, TIP, TOTAL = 15, 17, 19, 21, 23
LABELS = {PRICE, SUBTOTAL, TAX, TIP, TOTAL}
# A single numeric amount, with optional currency and separated tax markers.
# Keep the decimal/grouping separators and sign; do not concatenate digits
# from multiple numbers in one OCR region.
_AMOUNT = re.compile(
    r"(?P<sign_before>[+-]?)\s*(?:[A-Za-z]+\s*)?"
    r"(?P<sign_after>[+-]?)\s*"
    r"(?P<number>(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)(?:\.[0-9]+)?)"
    r"(?P<suffix>\s*[A-Za-z]+)?",
    re.IGNORECASE,
)


def parse_amount(text: str) -> Decimal:
    # Currency symbols ($, €, £, etc.) are formatting, not part of the value.
    normalized = "".join(" " if unicodedata.category(ch) == "Sc" else ch for ch in text)
    match = _AMOUNT.fullmatch(normalized.strip())
    if match is None:
        raise ValueError(f"Unrecognized monetary amount: {text!r}")
    sign_before, sign_after = match["sign_before"], match["sign_after"]
    suffix = match["suffix"]
    # Don't silently read an OCR error like "1O" as the integer 1.
    if (sign_before and sign_after) or (
        suffix and not suffix[0].isspace() and "." not in match["number"]
        and len(suffix) == 1
    ):
        raise ValueError(f"Unrecognized monetary amount: {text!r}")
    return Decimal((sign_before or sign_after) + match["number"].replace(",", ""))


def analyze_consistency(result: dict) -> dict:
    """Use only predicted monetary labels, never dataset annotations."""
    regions = {region["region_id"]: region for region in result["regions"]}
    if len(regions) != len(result["regions"]):
        raise ValueError("Duplicate OCR region IDs.")
    nodes = result["closedset"]["nodes"]
    if len({node["region_id"] for node in nodes}) != len(nodes):
        raise ValueError("Duplicate KIE region IDs.")

    fields = {label: [] for label in sorted(LABELS)}
    for node in nodes:
        label = node["label_id"]
        if label in fields:
            region = regions[node["region_id"]]
            fields[label].append({"region_id": node["region_id"], "text": region["text"]})

    has_subtotal = bool(fields[SUBTOTAL])
    errors = []
    warnings = []
    amounts = {}
    # Missing tax/tip are zero; present but invalid amounts cause failure.

    for label, entries in fields.items():
        values = []
        for entry in entries:
            try:
                value = parse_amount(entry["text"])
            except ValueError:
                entry["amount"] = None
                errors.append(f"invalid_amount:{label}:{entry['region_id']}")
            else:
                entry["amount"] = str(value)
                values.append(value)
        amounts[label] = sum(values, Decimal(0)) if len(values) == len(entries) else None

    if not fields[PRICE]:
        errors.append("missing_item_prices")
    total = None
    if not fields[TOTAL]:
        errors.append("missing_total")
    elif amounts[TOTAL] is not None:
        total_values = {Decimal(entry["amount"]) for entry in fields[TOTAL]}
        if len(total_values) == 1:
            total = Decimal(fields[TOTAL][0]["amount"])
            if len(fields[TOTAL]) > 1:
                warnings.append("duplicate_totals_same_amount")
        else:
            errors.append("multiple_totals")
    elif len(fields[TOTAL]) > 1:
        errors.append("multiple_totals")
    if has_subtotal and len(fields[SUBTOTAL]) != 1:
        errors.append("multiple_subtotals")

    item_sum = amounts[PRICE] if fields[PRICE] else None
    subtotal = amounts[SUBTOTAL] if len(fields[SUBTOTAL]) == 1 else None
    tax, tip = amounts[TAX], amounts[TIP]
    expected_item_sum = (
        subtotal if has_subtotal
        else total - tax - tip
        if all(v is not None for v in (total, tax, tip)) else None
    )
    base_amount = subtotal if has_subtotal else item_sum
    expected_total = (
        base_amount + tax + tip
        if all(v is not None for v in (base_amount, tax, tip)) else None
    )

    items_match = (
        item_sum is not None
        and expected_item_sum is not None
        and item_sum == expected_item_sum
    )
    total_matches = (
        expected_total is not None and total is not None and expected_total == total
    )
    if not items_match:
        errors.append("item_sum_mismatch")
    if not total_matches:
        errors.append("subtotal_tax_tip_total_mismatch" if has_subtotal else "item_tax_tip_total_mismatch")

    def serialize(value):
        return str(value) if value is not None else None

    return {
        "sample_id": result["sample_id"],
        "status": "failure" if errors else "success",
        "category": "subtotal" if has_subtotal else "no_subtotal",
        "fields": {str(label): entries for label, entries in fields.items()},
        "item_price_sum": serialize(item_sum),
        "subtotal": serialize(subtotal),
        "tax": serialize(tax),
        "tip": serialize(tip),
        "total": serialize(total),
        "expected_item_sum": serialize(expected_item_sum),
        "expected_total": serialize(expected_total),
        "item_difference": serialize(
            expected_item_sum - item_sum
            if expected_item_sum is not None and item_sum is not None else None
        ),
        "total_difference": serialize(
            total - expected_total
            if total is not None and expected_total is not None else None
        ),
        "items_match": items_match,
        "total_matches": total_matches,
        "errors": errors,
        "warnings": warnings,
    }
