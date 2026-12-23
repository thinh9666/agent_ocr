"""Arithmetic-only consistency checks on predicted KIE labels."""

from decimal import Decimal
import re
import unicodedata

PRICE, SUBTOTAL, TAX, TIP, TOTAL = 15, 17, 19, 21, 23
LABELS = {PRICE, SUBTOTAL, TAX, TIP, TOTAL}
# Recognize one amount only. Commas with exactly two trailing digits
# are decimal separators; comma groups of three are thousands separators.
# With both separators, validate the grouping before removing it.
_AMOUNT = re.compile(
    r"(?P<sign_before>[+-]?)\s*(?:[A-Za-z]+\s*)?"
    r"(?P<sign_after>[+-]?)\s*"
    r"(?P<number>"
    r"(?P<comma_decimal>(?:[0-9]{1,3}(?:\.[0-9]{3})+|[0-9]*),[0-9]{2})"
    r"|(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)(?:\.[0-9]+)?"
    r"|\.[0-9]+)"
    r"(?P<suffix>(?:\s*-?\s*[A-Za-z]+)(?:\s+[A-Za-z]+)*)?",
    re.IGNORECASE,
)


def parse_amount(text: str) -> Decimal:
    '''
    convert str to decimal to calculate
    '''
    # Currency symbols ($, €, £, etc.) are formatting, not part of the value.
    normalized = "".join(" " if unicodedata.category(ch) == "Sc" else ch for ch in text)
    #replace all currency character with space
    
    match = _AMOUNT.fullmatch(normalized.strip())
    if match is None:
        raise ValueError(f"Unrecognized monetary amount: {text!r}")
    sign_before, sign_after = match["sign_before"], match["sign_after"]
    suffix = match["suffix"]
    number = match["number"]
    comma_decimal = match["comma_decimal"] is not None
    # Don't silently read an OCR error like "1O" as the integer 1.
    if (sign_before and sign_after) or (
        suffix and not suffix[0].isspace()
        and "." not in number and not comma_decimal
        and len(suffix) == 1
    ):
        raise ValueError(f"Unrecognized monetary amount: {text!r}")
    if comma_decimal:
        number = number.replace(".", "").replace(",", ".")
    else:
        number = number.replace(",", "")
    return Decimal((sign_before or sign_after) + number)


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
        '''
        {
            "region_id": 1,
            "label_id": 1,
            "label_name": "Store_name_value",
            "confidence": 0.998101532459259
        }
        '''
        label = node["label_id"]
        if label in fields:
            region = regions[node["region_id"]]
            fields[label].append({"region_id": node["region_id"], "text": region["text"]})
        '''
        fields:
        {
            15: [
                {"region_id": 5, "text": "10.00"},
                {"region_id": 7, "text": "20.00"},
                {"region_id": 9, "text": "5.00"}
            ],
            17: [
                {"region_id": 12, "text": "35.00"}
            ],
            19,21,23
        }
        '''
    has_subtotal = bool(fields[SUBTOTAL])
    errors = []
    warnings = []
    if len(fields[TIP]) > 1:
        warnings.append("multiple_tips")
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
                entry["amount"] = str(value) # add ammount to entry
                values.append(value)
        amounts[label] = sum(values, Decimal(0)) if len(values) == len(entries) else None
    '''
    amounts = {
        15: Decimal("30.00"),  # Item prices
        17: Decimal("30.00"),  # Subtotal
        19: Decimal("2.50"),   # Tax
        21: Decimal("0"),      # Tip
        23: Decimal("32.50")   # Total
    }
    '''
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
    subtotal = None
    if has_subtotal and amounts[SUBTOTAL] is not None:
        subtotal_values = {Decimal(entry["amount"]) for entry in fields[SUBTOTAL]}
        if len(subtotal_values) == 1:
            subtotal = Decimal(fields[SUBTOTAL][0]["amount"])
            if len(fields[SUBTOTAL]) > 1:
                warnings.append("duplicate_subtotals_same_amount")
        else:
            errors.append("multiple_subtotals")
    elif len(fields[SUBTOTAL]) > 1:
        errors.append("multiple_subtotals")

    item_sum = amounts[PRICE] if fields[PRICE] else None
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
