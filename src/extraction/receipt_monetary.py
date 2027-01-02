"""Extract monetary fields from OCR/KIE results using existing validation rules.

Tax values retain their top-to-bottom order. An unparseable tax region
is represented by None in the list, so other tax values are not lost.
Tax type is None when the existing monetary relationships cannot
establish whether the taxes are already included in the item prices.

This module does not change monetary validation or correct KIE labels.
"""

from decimal import Decimal

from src.validation.momentary import (
    PRICE,
    SUBTOTAL,
    TAX,
    TIP,
    TOTAL,
    ZERO,
    _center_y,
    _parse_money,
    _resolve_tip,
    _single_value,
)

__all__ = ["extract_monetary"]


def _tax_type(
    groups: dict[int, list[dict]],
    tax_values: list[Decimal | None],
    tip: Decimal | None,
    subtotal: Decimal | None,
    total: Decimal | None,
) -> str | None:
    """Classify tax using the exclusive/inclusive validation equations."""
    if (
        not groups[PRICE]
        or not tax_values
        or any(value is None for value in tax_values)
        or tip is None
        or total is None
    ):
        return None

    # A conflicting or unparseable subtotal is not a missing subtotal.
    if groups[SUBTOTAL] and subtotal is None:
        return None

    try:
        sum_price = sum(
            (_parse_money(region["text"]) for region in groups[PRICE]), ZERO
        )
    except ValueError:
        return None

    # All tax values are known at this point.
    tax = sum((value for value in tax_values if value is not None), ZERO)

    if subtotal is None:
        exclusive = sum_price + tax + tip == total
        inclusive = sum_price + tip == total
    else:
        subtotal_y = min(_center_y(region) for region in groups[SUBTOTAL])
        tax_before = sum(
            (
                value
                for region, value in zip(groups[TAX], tax_values)
                if value is not None and _center_y(region) < subtotal_y
            ),
            ZERO,
        )
        tax_after = tax - tax_before

        exclusive = (
            sum_price + tax_before == subtotal
            and subtotal + tax_after + tip == total
        )
        # Subtotal may be shown before tax even when item prices include it.
        inclusive = (
            (sum_price == subtotal and subtotal + tip == total)
            or (sum_price == subtotal + tax and sum_price + tip == total)
        )

    # If both equations pass (e.g. zero tax), the type is ambiguous.
    # Direct reconciliation alone may also pass validation without proving
    # either equation when subtotal or tax is inconsistent.
    if exclusive == inclusive:
        return None

    return "exclusive" if exclusive else "inclusive"


def extract_monetary(
    result: dict, issues: list[dict] | None = None
) -> dict:
    """Return JSON-serializable tax, tax_type, tip, subtotal and total."""
    regions = {region["region_id"]: region for region in result["regions"]}
    groups = {label: [] for label in (PRICE, SUBTOTAL, TAX, TIP, TOTAL)}

    for node in result["closedset"]["nodes"]:
        label = node["label_id"]
        if label in groups:
            groups[label].append(regions[node["region_id"]])

    groups[TAX].sort(key=lambda region: (_center_y(region), region["region_id"]))

    def warn(code: str, label: int, source: list[dict], detail: str) -> None:
        if issues is not None:
            issues.append({
                "sample_id": result.get("sample_id"),
                "code": code,
                "label_id": label,
                "region_ids": [region["region_id"] for region in source],
                "raw": [region["text"] for region in source],
                "detail": detail,
            })

    def read_single(label: int, code: str) -> Decimal | None:
        try:
            return _single_value(groups[label])
        except ValueError as exc:
            warn(code, label, groups[label], str(exc))
            return None

    subtotal = read_single(SUBTOTAL, "subtotal_unparsed")
    total = read_single(TOTAL, "total_unparsed")
    if not groups[TOTAL]:
        warn("total_missing", TOTAL, [], "No region labeled as total.")

    try:
        tip = _resolve_tip(groups[TIP])
    except ValueError as exc:
        tip = None
        warn("tip_unparsed", TIP, groups[TIP], str(exc))

    tax_values: list[Decimal | None] = []
    for region in groups[TAX]:
        try:
            tax_values.append(_parse_money(region["text"]))
        except ValueError as exc:
            tax_values.append(None)
            warn("tax_unparsed", TAX, [region], str(exc))

    tax_type = _tax_type(groups, tax_values, tip, subtotal, total)
    if (
        tax_type is None
        and tax_values
        and all(value is not None for value in tax_values)
        and any(value != ZERO for value in tax_values)
    ):
        warn(
            "tax_type_unresolved",
            TAX,
            groups[TAX],
            "Cannot uniquely determine tax type from monetary relationships.",
        )

    def to_number(value: Decimal | None) -> float | None:
        return None if value is None else float(value)

    return {
        "subtotal": to_number(subtotal),
        "tax": [to_number(value) for value in tax_values],
        "tax_type": tax_type,
        "tip": to_number(tip),
        "total": to_number(total),
    }
