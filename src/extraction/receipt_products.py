"""Extract products from count/spatial/overlap-validated receipt results.

Groups closedset labels 11, 13, 15 and matches by increasing bbox center y.
No spatial matching or KIE correction is performed here.

Public API:
    extract_products(result, issues=None) -> list[dict]

An unresolved field is None, never a made-up price/quantity. Pass a list
as issues to collect warnings with region IDs and raw OCR text. A count
mismatch raises ValueError rather than dropping unmatched regions.
"""

import re
import unicodedata
from decimal import Decimal

from src.validation.momentary import _parse_money

__all__ = ["extract_products"]
ITEM, QUANTITY, PRICE = 11, 13, 15

# A quantity may have a fractional part (e.g. 0.482 kg or 21.026 GAL).
_Q = r"[+-]?(?:\d+(?:[.,]\d+)?|[.,]\d+)"
# Distinguish physical measurements from count units (pcs, ea, etc.).
_MEASURE_UNIT = (
    r"(?:mg|g|kg|[µμu]g|milligrams?|grams?|kilograms?|"
    r"lbs?|1bs?|pounds?|oz|ounces?|"
    r"fl\.?\s*oz|fluid\s+ounces?|"
    r"ml|cl|dl|l|millilit(?:er|re)s?|centilit(?:er|re)s?|"
    r"decilit(?:er|re)s?|lit(?:er|re)s?|"
    r"gallons?|gal|quarts?|qt|pints?|pt)"
)
_UNIT = rf"(?:{_MEASURE_UNIT}\.?|pcs?|pk|bt|tn|ea|ct)"
_MEASURE_PREFIX = re.compile(rf"^{_Q}\s*{_MEASURE_UNIT}(?!\w)", re.I)
_AMOUNT = r"(?:\d+(?:[.,]\d+)*|[.,]\d+)"
_CURRENCY = r"(?:EC\$|ECS|USD\$|USD|EUR|GBP|AED|OMR|VND|PHP|RM|RO|EC|Rs\.?|HKD|SGD|R|S|E|[$€£₹¥₩₱])"
# Suffixes observed on WildReceipt item prices (tax/category codes).
_PRICE_CODE = r"(?:[A-Z]|FB|TF|SR|FS|TFW|FT|TL|FA|NF|VW|VA|[TFNS]\d)"

_X_PREFIX = re.compile(
    rf"^({_Q})\s*[x×]\s*((?![x×])[^\W\d_].*|"
    rf"{_Q}\s*{_MEASURE_UNIT}(?!\w).*)$", re.I
)
_AT_SUFFIX = re.compile(
    rf"^(.+?)\s*\(\s*({_Q})\s*@\s*"
    rf"(?:{_CURRENCY}\s*)?({_AMOUNT})\s*\)?$", re.I
)
_X_SUFFIX = re.compile(rf"^(.+?)\s+[x×]\s*({_Q})$", re.I)
_QTY_SUFFIX = re.compile(rf"^(.+?)\s+\(?QTY\s*[:=]?\s*({_Q})\s*\)?$", re.I)
_AT_PREFIX = re.compile(
    rf"^({_Q})\s*@\s*(?:{_CURRENCY}\s*)?({_AMOUNT})\s+(.+)$", re.I
)
_MARKED_PRICE_SUFFIX = re.compile(
    rf"^(.+?)\s*(?:\(\s*)?[@à]\s*(?:{_CURRENCY}\s*)?({_AMOUNT})\s*\)?$", re.I
)
_CURRENCY_PRICE_SUFFIX = re.compile(
    rf"^(.+?)\s+(?:[$€£₹¥₩₱]|USD|EUR|GBP|Rs\.?)\s*({_AMOUNT})$", re.I
)
_BARE_PRICE_SUFFIX = re.compile(r"^(.+?)\s+(\d+[.,]\d{2})$")
_BARE_COUNT_SUFFIX = re.compile(r"^(.+?)\s+(\d{1,3})$")
_OCR_AT_SUFFIX = re.compile(
    rf"^(.+?)\s*\(\s*({_Q})\s+([0OeEo6]?{_AMOUNT})\s*\)?$"
)
_PLAIN_PREFIX = re.compile(rf"^({_Q})\s+(.+)$")
_EXPLICIT_QTY_PRICE = re.compile(
    rf"^QTY\s*[:=]?\s*({_Q})\s+PRICE\s*[:=]?\s*(.+)$", re.I
)

# Whole monetary fields only. Do not blindly discard arbitrary words.
_SINGLE_MONEY = re.compile(
    rf"^\s*\*?\s*(?P<open>\()?\s*(?P<sign>[+-])?\s*"
    rf"(?:{_CURRENCY}\s*)?(?P<sign2>[+-])?\s*"
    rf"(?P<amount>{_AMOUNT})\s*(?P<minus>-)?\s*"
    rf"(?:{_CURRENCY}|{_PRICE_CODE})?\s*(?P<minus2>-)?\s*"
    rf"(?P<close>\))?\s*[*↓]?\s*$", re.I
)


def _normalize(text: str) -> str:
    return unicodedata.normalize("NFKC", text).replace("−", "-").strip()


def _quantity_number(text: str) -> Decimal:
    # For quantities, a single separator denotes a fractional quantity.
    # Unlike money, e.g. 1.000 may be a measured amount.
    return Decimal(text.replace(",", "."))


def _parse_quantity(text: str) -> Decimal | None:
    """Recognize common label-13 formats; reject uncertain OCR."""
    text = _normalize(text)
    if text.startswith("(") and text.endswith(")"):
        text = text[1:-1].strip()

    patterns = (
        rf"^({_Q})$",                         # 1, -1, 1.00
        rf"^({_Q})\s*[x×*]$",                # 1x, 2 ×
        rf"^({_Q})\s*{_UNIT}$",              # 0.482 kg
        rf"^({_Q})\s*(?:{_UNIT})?\s*"
        rf"(?:@|\bAT\b|[x×])\s*.*$",       # 2@8.99, 2pc @ 11.90
        rf"^TO:\s*({_Q})\s*{_UNIT}$", # TO: 0.44 LB
        rf"^({_Q})\s+FOR\s+.+$",            # 2 FOR $5.95
        rf"^({_Q})\s+QTY\b.*$",             # 1 QTY 2/
        rf"^({_Q})\s+{_AMOUNT}$",            # 4.00 60.00
    )
    for pattern in patterns:
        match = re.fullmatch(pattern, text, re.I)
        if match:
            return _quantity_number(match[1])
    # I, 05.11.13, 2 Pellegrino, $1.29, etc. are not blindly accepted.
    return None


def _explicit_item(text: str) -> tuple[Decimal, str] | None:
    """Detect explicit quantity markers in a product description."""
    match = _AT_SUFFIX.fullmatch(text)
    if match:
        return _quantity_number(match[2]), match[1].strip()
    match = _AT_PREFIX.fullmatch(text)
    if match:
        return _quantity_number(match[1]), match[3].strip()
    match = _X_PREFIX.fullmatch(text)
    if match:
        return _quantity_number(match[1]), match[2].strip()
    match = _QTY_SUFFIX.fullmatch(text)
    if match:
        return _quantity_number(match[2]), match[1].strip()
    match = _X_SUFFIX.fullmatch(text)
    if match:
        # A long integer following X can be a barcode rather than quantity.
        token = match[2]
        if len(token.lstrip("+-").split(".")[0].split(",")[0]) > 3:
            return None
        return _quantity_number(token), match[1].strip()
    return None


def _ocr_item_suffix(
    text: str, total: Decimal, separator: str | None
) -> tuple[Decimal, str] | None:
    """Recover an OCR-damaged @ only if the line total confirms it."""
    match = _OCR_AT_SUFFIX.fullmatch(text)
    if not match:
        return None
    name, raw_quantity, raw_unit_price = match.groups()
    quantity = _quantity_number(raw_quantity)
    candidates = [raw_unit_price]
    if raw_unit_price[0] in "0OeEo6":
        candidates.append(raw_unit_price[1:])
    for candidate in candidates:
        try:
            unit = _single_money(candidate, separator)
        except ValueError:
            continue
        if quantity != 0 and unit != 0 and quantity * unit == total:
            return quantity, name.strip()
    return None


def _plain_item(text: str) -> tuple[Decimal, str] | None:
    """Split a leading count, but preserve measurements in the item name."""
    if _MEASURE_PREFIX.match(text):
        return None
    match = _PLAIN_PREFIX.fullmatch(text)
    if not match:
        return None
    token, name = match.groups()
    return _quantity_number(token), name


def _decimal_separator(price_texts: list[str]) -> str | None:
    """Infer decimal convention from unambiguous individual money fields."""
    evidence: set[str] = set()
    for text in price_texts:
        match = _SINGLE_MONEY.fullmatch(text)
        if not match:
            continue
        amount = match["amount"]
        if "." in amount and "," in amount:
            evidence.add("." if amount.rfind(".") > amount.rfind(",") else ",")
        elif "." in amount or "," in amount:
            sep = "." if "." in amount else ","
            parts = amount.split(sep)
            if len(parts) == 2 and (
                len(parts[-1]) in (1, 2)
                or (len(parts[-1]) == 3 and parts[0] in ("", "0"))
            ):
                evidence.add(sep)
    return next(iter(evidence)) if len(evidence) == 1 else None


def _single_money(text: str, separator: str | None) -> Decimal:
    """Reuse the project's monetary parser after validating field shape."""
    match = _SINGLE_MONEY.fullmatch(text)
    if not match or bool(match["open"]) != bool(match["close"]):
        raise ValueError(f"Unrecognized money format: {text!r}")
    if match["sign"] and match["sign2"]:
        raise ValueError(f"Multiple signs: {text!r}")
    negative = any(
        match[key] == "-" for key in ("sign", "sign2", "minus", "minus2")
    ) or bool(match["open"])
    # Pass only the amount to the existing parser: codes such as F1 are
    # not extra monetary tokens. Preserve the negative sign explicitly.
    return _parse_money(
        ("-" if negative else "") + match["amount"],
        decimal_separator=separator,
    )


def _price_parts(
    text: str, separator: str | None
) -> tuple[Decimal | None, Decimal | None, Decimal]:
    """Return embedded quantity, unit price (if any), and line total.

    For two/three separated values, interpretation is checked later.
    Do not guess how to split concatenated OCR such as 100.00200.00.
    """
    try:
        return None, None, _single_money(text.removeprefix("@").strip(), separator)
    except ValueError:
        pass

    explicit = _EXPLICIT_QTY_PRICE.fullmatch(text)
    if explicit:
        quantity = _quantity_number(explicit[1])
        # QTY 1 Price 1.99 is unambiguous; for other quantities, Price
        # alone does not tell us whether this is unit price or line total.
        if quantity != 1:
            raise ValueError(f"Ambiguous Price field: {text!r}")
        return quantity, None, _single_money(explicit[2], separator)

    # Only split visible columns. Avoid splitting a space-grouped amount
    # (e.g. 1 200.00) into a quantity and a price.
    tokens = text.split()
    if len(tokens) == 3 and re.fullmatch(_Q, tokens[0]):
        if not all(re.search(r"[.,]\d", token) for token in tokens[1:]):
            raise ValueError(f"Ambiguous money columns: {text!r}")
        return (
            _quantity_number(tokens[0]),
            _single_money(tokens[1], separator),
            _single_money(tokens[2], separator),
        )
    if len(tokens) == 2 and all(re.search(r"[.,]\d", token) for token in tokens):
        return (
            None, _single_money(tokens[0], separator),
            _single_money(tokens[1], separator),
        )
    raise ValueError(f"Unrecognized product price: {text!r}")


def _item_price_cleanup(
    text: str,
    quantity: Decimal | None,
    price_text: str,
    separator: str | None,
) -> tuple[str, tuple[Decimal, str] | None]:
    """Remove embedded unit price without adding a price field to the item.

    Explicit quantity + price forms are handled by _explicit_item. A bare
    suffix is removed only when there is supporting quantity/price evidence.
    """
    explicit = _explicit_item(text)
    if explicit and (_AT_PREFIX.fullmatch(text) or _AT_SUFFIX.fullmatch(text)):
        return text, explicit

    marked = _MARKED_PRICE_SUFFIX.fullmatch(text)
    currency = _CURRENCY_PRICE_SUFFIX.fullmatch(text)
    bare = _BARE_PRICE_SUFFIX.fullmatch(text)
    match = marked or currency or bare
    if match:
        name, raw_unit = match.groups()
        name = name.strip()
        try:
            _, _, line_total = _price_parts(price_text, separator)
            unit = _single_money(raw_unit, separator)
        except ValueError:
            line_total = unit = None

        # A bare number just before @ can represent a trailing quantity
        # (e.g. Rice 2 @ 3.00), or part of a product name (e.g. Wine 12).
        prefix = _explicit_item(name) or _plain_item(name)
        suffix = _BARE_COUNT_SUFFIX.fullmatch(name) if marked and not prefix else None
        if suffix:
            candidate = _quantity_number(suffix[2])
            if candidate == quantity or (
                unit is not None and unit != 0 and candidate * unit == line_total
            ):
                return name, (candidate, suffix[1].strip())

        if marked or currency:
            return name, None

        # Bare trailing decimals also appear as sizes (e.g. Cola 0,31).
        # Require a match to the recorded line price, rather than stripping
        # every decimal, and preserve the product descriptor otherwise.
        count = quantity if quantity is not None else (prefix[0] if prefix else Decimal(1))
        if unit is not None and unit >= 1 and (
            unit == line_total or count * unit == line_total
        ):
            return name, None

    return text, None


def _center_y(region: dict) -> float:
    return (region["bbox"][1] + region["bbox"][3]) / 2


def _groups(result: dict) -> dict[int, list[dict]]:
    regions = {region["region_id"]: region for region in result["regions"]}
    groups = {label: [] for label in (ITEM, QUANTITY, PRICE)}
    for node in result["closedset"]["nodes"]:
        label = node["label_id"]
        if label in groups:
            groups[label].append(regions[node["region_id"]])
    for group in groups.values():
        group.sort(key=lambda region: (_center_y(region), region["region_id"]))
    return groups


def extract_products(
    result: dict, issues: list[dict] | None = None
) -> list[dict]:
    """Extract product rows as JSON-serializable dictionaries.

    Label 15 means line total, not unit price. Numeric calculations use
    Decimal internally; results are converted to int/float for JSON.
    """
    groups = _groups(result)
    items, quantities, prices = (groups[label] for label in (ITEM, QUANTITY, PRICE))
    if len(items) != len(prices) or len(quantities) not in (0, len(items)):
        raise ValueError(
            f"Product count mismatch: 11={len(items)}, "
            f"13={len(quantities)}, 15={len(prices)}"
        )

    item_texts = [_normalize(region["text"]) for region in items]
    price_texts = [_normalize(region["text"]) for region in prices]
    separator = _decimal_separator(price_texts)
    products = []

    for index, (item, price) in enumerate(zip(items, prices)):
        quantity_region = quantities[index] if quantities else None
        name = item_texts[index]
        price_text = price_texts[index]
        qty_text = _normalize(quantity_region["text"]) if quantity_region else None

        def warn(code: str, detail: str) -> None:
            if issues is not None:
                issues.append({
                    "sample_id": result.get("sample_id"),
                    "product_index": index,
                    "region_ids": {
                        "11": item["region_id"],
                        "13": quantity_region["region_id"] if quantity_region else None,
                        "15": price["region_id"],
                    },
                    "raw": {"11": item["text"], "13": qty_text, "15": price["text"]},
                    "code": code,
                    "detail": detail,
                })

        quantity = _parse_quantity(qty_text) if qty_text is not None else None
        if qty_text is not None and quantity is None:
            warn("quantity_13_unparsed", "Cannot confidently parse label 13.")

        name, embedded_item = _item_price_cleanup(name, quantity, price_text, separator)
        explicit = embedded_item or _explicit_item(name)
        plain = _plain_item(name)

        # An unmarked trailing integer is ambiguous. Only split it when
        # label 13 corroborates it, and never override a leading quantity.
        if not explicit and not plain and quantity is not None:
            suffix = _BARE_COUNT_SUFFIX.fullmatch(name)
            if suffix and _quantity_number(suffix[2]) == quantity:
                explicit = quantity, suffix[1].strip()

        if explicit:
            candidate, cleaned_name = explicit
            if quantity is None or quantity == candidate:
                quantity, name = candidate, cleaned_name
            else:
                warn("quantity_conflict", "Label 11 and label 13 disagree.")
                # Explicit markers identify metadata even when label 13 wins.
                name = cleaned_name
        elif plain:
            candidate, cleaned_name = plain
            if quantity is None or quantity == candidate:
                quantity, name = candidate, cleaned_name
            else:
                warn("quantity_conflict", "Leading number disagrees with label 13; kept name.")

        line_price = None
        try:
            embedded_qty, unit_price, candidate_price = _price_parts(price_text, separator)
            if price_text.startswith("@"):
                warn("price_at_marker", "Price has an @ marker; verify it represents line total.")
            if not explicit:
                recovered = _ocr_item_suffix(name, candidate_price, separator)
                if recovered:
                    recovered_qty, recovered_name = recovered
                    if quantity is None or quantity == recovered_qty:
                        quantity, name = recovered_qty, recovered_name
                    else:
                        warn("quantity_conflict", "OCR quantity suffix disagrees with other labels.")
            if embedded_qty is not None:
                if quantity is None:
                    quantity = embedded_qty
                elif quantity != embedded_qty:
                    raise ValueError("Quantity in label 15 conflicts with other labels.")
            if unit_price is not None:
                # Equal unit/line totals support a quantity of one.
                if quantity is None and unit_price == candidate_price and unit_price != 0:
                    quantity = Decimal(1)
                if quantity is None or quantity * unit_price != candidate_price:
                    raise ValueError("Unit price × quantity does not match line total.")
            line_price = candidate_price
        except ValueError as exc:
            warn("price_unparsed", str(exc))

        if quantity is None:
            suspicious_suffix = bool(
                re.search(rf"\(\s*{_Q}(?:\s*@|\s+[0OeEo6\d])", name)
            )
            suspicious_price = bool(_EXPLICIT_QTY_PRICE.fullmatch(price_text))
            if (qty_text is None and not plain and not explicit
                    and not suspicious_suffix and not suspicious_price):
                quantity = Decimal(1)
            else:
                warn("quantity_unresolved", "Quantity remains ambiguous.")

        # Preserve the entire name after a successfully parsed plain prefix.
        if not (plain and not explicit and quantity == plain[0]):
            name = re.sub(r"^\s*\d{6,}\s+", "", name)

        if not name:
            warn("name_empty", "Empty product name.")
        products.append({
            "product_name": name or None,
            "product_quantity": (
                None if quantity is None else
                int(quantity) if quantity == quantity.to_integral_value() else float(quantity)
            ),
            "product_price": None if line_price is None else float(line_price),
        })

    return products

