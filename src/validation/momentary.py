"""Validate monetary consistency using saved OCR and KIE predictions."""

import json
import re
import unicodedata
from decimal import Decimal
from pathlib import Path

__all__ = ["validate_momentary"]

KIE_UNWARP_ROOT = Path(__file__).resolve().parents[2] / "artifacts" / "kie_unwarp"
PRICE, SUBTOTAL, TAX, TIP, TOTAL = 15, 17, 19, 21, 23
ZERO = Decimal("0")


def _normalize(text: str) -> str:
    return unicodedata.normalize("NFKC", text).strip().replace("−", "-")


def _parse_money(
    text: str,
    decimal_separator: str | None = None,
) -> Decimal:
    if decimal_separator not in (None, ".", ","):
        raise ValueError("Invalid decimal separator")

    text = _normalize(text)
    has_percentage = "%" in text

    text = re.sub(r"(?i)\bRs\.", "", text)
    text = re.sub(r"\b[TF]\d\b", "", text)
    text = re.sub(r"\d+(?:[.,]\d+)?\s*%\s*:", "", text)

    currency = (
        r"(?:[$€£₹¥₩₱]|USD|EUR|GBP|RM|RO|OMR|AED|Rs\.?|EC|Z|R)"
    )

    # OCR may replace the decimal separator in a zero amount with whitespace.
    # Restrict recovery to zero so nonzero amounts stay ambiguous.
    if not has_percentage and re.fullmatch(
        rf"\s*(?:{currency}\s*)?0\s+00(?:\s*{currency})?\s*",
        text,
        flags=re.IGNORECASE,
    ):
        return ZERO

    tokens = re.findall(r"\d+(?:[.,]\d+)*|[.,]\d+", text)

    if not tokens or len(set(tokens)) != 1 or "%" in text:
        raise ValueError(f"Ambiguous monetary value: {text!r}")

    raw_amount = tokens[0]
    amount = raw_amount

    parts = re.split(r"[.,]", amount)
    separators = re.findall(r"[.,]", amount)

    # One separator
    if len(parts) == 2:
        left, right = parts
        separator = separators[0]

        if len(right) <= 2:
            amount = left + "." + right

        elif len(right) == 3:
            if not left or left == "0" or len(left) > 3:
                amount = left + "." + right

            elif decimal_separator == separator:
                amount = left + "." + right

            elif decimal_separator is not None:
                amount = left + right

            else:
                raise ValueError(
                    f"Ambiguous decimal separator: {text!r}"
                )

        else:
            raise ValueError(
                f"Ambiguous monetary separators: {text!r}"
            )

    # Multiple separators
    elif len(parts) > 2:
        if (
            parts[0]
            and len(set(separators)) == 1
            and all(len(p) == 3 for p in parts[1:])
        ):
            amount = "".join(parts)

        elif (
            parts[0]
            and all(len(p) == 3 for p in parts[1:-1])
            and (
                len(parts[-1]) <= 2
                or (
                    len(parts[-1]) == 3
                    and len(set(separators[:-1])) == 1
                    and separators[-1] != separators[0]
                )
            )
        ):
            amount = "".join(parts[:-1]) + "." + parts[-1]

        else:
            raise ValueError(
                f"Ambiguous monetary separators: {text!r}"
            )

    # Detect accounting-style negative amounts
    accounting_negative = (
        not has_percentage
        and re.search(
            rf"\(\s*(?:{currency}\s*)*"
            rf"{re.escape(raw_amount)}"
            rf"\s*(?:{currency}\s*)*\)",
            text,
            flags=re.IGNORECASE,
        )
    )

    value = Decimal(amount)

    if "-" in text or accounting_negative:
        value = -value

    return value


def _single_value(regions: list[dict]) -> Decimal | None:
    """Accept repeated equal values, but reject conflicting values."""
    values = {_parse_money(region["text"]) for region in regions}
    if len(values) > 1:
        raise ValueError("Conflicting monetary values")
    return next(iter(values), None)
    #return unique value of set


def _resolve_tip(regions: list[dict]) -> Decimal:
    """
    Resolve the tip amount from regions labeled as TIP (label 21).

    Rules:
        - No tip regions: return ZERO.
        - One tip region: parse and return its monetary value.
        - Multiple tip regions:
            - If any region contains multiple percentage rates, return ZERO.
            - Remove percentage rates, associated separators, and parentheses
            from suggested-tip text before parsing.
            - If all parsed values are identical, return the value once.
            - If parsed values differ, treat them as suggested tips and return ZERO.

    Args:
        regions: List of OCR regions containing tip values.

    Returns:
        Decimal: Resolved tip amount, or ZERO if tips are absent or ignored.

    Raises:
        ValueError: If a monetary value cannot be parsed.
    """
    if not regions:
        return ZERO
    if len(regions) == 1:
        return _parse_money(regions[0]["text"])

    values = set()
    for region in regions:
        text = _normalize(region["text"])

        # Suggested-tip boxes can include a percentage and a money amount.
        rates = re.findall(r"\d+(?:[.,]\d+)?\s*%", text)
        if len(rates) > 1:
            return ZERO
        if rates:
            text = re.sub(
                r"\d+(?:[.,]\d+)?\s*%\s*(?:Tip\s*)?[-=:]?\s*",
                "",
                text,
                flags=re.IGNORECASE,
            )
            text = text.replace("(", "").replace(")", "")

        values.add(_parse_money(text))
        if len(values) > 1:
            return ZERO

    return next(iter(values))


def _center_y(region: dict) -> float:
    return (region["bbox"][1] + region["bbox"][3]) / 2


def _passes_momentary(result: dict) -> bool:
    '''
    Validate the monetary consistency of receipts using OCR and KIE results.
    Check whether item prices, subtotal, tax, tip, and total satisfy
    the supported monetary relationships, including tax-inclusive
    and tax-exclusive cases.

    Duplicate tip values are counted once, while conflicting
    suggested tip amounts are ignored.

    Args:
        sample_ids (list[int]): IDs of receipt samples to validate.

    Returns:
        list[int]: IDs of samples that pass monetary validation,
            preserving the original input order.
    '''
    regions = {region["region_id"]: region for region in result["regions"]}
    groups = {label: [] for label in (PRICE, SUBTOTAL, TAX, TIP, TOTAL)}
    for node in result["closedset"]["nodes"]:
        label = node["label_id"]
        if label in groups:
            groups[label].append(regions[node["region_id"]])

    if not groups[PRICE] or not groups[TOTAL]:
        return False

    try:
        sum_price = sum(
            (_parse_money(region["text"]) for region in groups[PRICE]), ZERO
        )
        total = _single_value(groups[TOTAL])
        tip = _resolve_tip(groups[TIP])
    except ValueError:
        return False
    #sum_proce = sum of 15 label
    # Direct reconciliation, even if subtotal or tax is inconsistent.
    # A real nonzero tip must not be silently ignored.
    if tip == ZERO and sum_price == total:
        return True

    try:
        subtotal = _single_value(groups[SUBTOTAL])
        tax_values = [
            (_center_y(region), _parse_money(region["text"]))
            for region in groups[TAX]
        ]
    except ValueError:
        return False

    tax = sum((value for _, value in tax_values), ZERO)

    if subtotal is None:
        return (
            sum_price + tax + tip == total
            or sum_price + tip == total
        )

    subtotal_y = min(_center_y(region) for region in groups[SUBTOTAL])
    tax_before = sum(
        (value for y, value in tax_values if y < subtotal_y), ZERO
    )
    tax_after = tax - tax_before

    # Exclusive: add each tax amount according to its position.
    exclusive = (
        sum_price + tax_before == subtotal
        and subtotal + tax_after + tip == total
    )

    # Inclusive: tax is already included in the recorded amounts.
    inclusive = (
        sum_price == subtotal
        and subtotal + tip == total
    )

    return exclusive or inclusive


def validate_momentary(sample_ids: list[int]) -> list[int]:
    """Return monetary-consistent sample IDs in input order."""
    passed_ids = []

    for sample_id in sample_ids:
        path = KIE_UNWARP_ROOT / str(sample_id) / "result.json"
        result = json.loads(path.read_text(encoding="utf-8-sig"))

        if _passes_momentary(result):
            passed_ids.append(sample_id)

    return passed_ids
