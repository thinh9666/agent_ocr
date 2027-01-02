"""Extract one receipt currency from OCR/KIE evidence.

Prefer label 15, then other money fields, then all remaining OCR regions.
Each region contributes at most one vote per currency. Return an ISO code
when supported, an ambiguous symbol when no specific code is supported,
or None when there is no evidence or equally supported conflicting currencies.
This does not convert amounts, infer currency from locale, or correct OCR.
"""

import re
import unicodedata
from collections import Counter

__all__ = ["extract_currency"]

PRICE = 15
MONEY_LABELS = {17, 19, 21, 23}

# Explicit codes are preferred over generic symbols. Avoid single-letter
# OCR substitutions (S, E, R) and tax/category codes such as FT.
_CODES = (
    "USD EUR GBP CAD AUD NZD HKD SGD TWD JPY CNY INR PHP MYR VND THB IDR "
    "KRW AED OMR SAR QAR KWD BHD ZAR CHF MXN BRL TRY PLN DKK NOK SEK "
    "CZK HUF RON RSD ISK ILS COP CLP PEN ARS RUB UAH BDT PKR LKR NPR "
    "BND BZD XCD CRC JMD TTD FJD EGP NGN KES UYU"
).split()
_ALIASES = {code: code for code in _CODES}
_ALIASES.update({
    "US$": "USD", "USD$": "USD", "CA$": "CAD", "C$": "CAD",
    "CAD$": "CAD", "A$": "AUD", "AU$": "AUD", "AUD$": "AUD",
    "NZ$": "NZD", "NZD$": "NZD", "HK$": "HKD", "HKD$": "HKD",
    "S$": "SGD", "SG$": "SGD", "SGD$": "SGD", "NT$": "TWD",
    "TWD$": "TWD", "EC$": "XCD", "XCD$": "XCD", "R$": "BRL",
    "MX$": "MXN", "RM": "MYR", "RP": "IDR",
    "RMB": "CNY", "CN¥": "CNY", "JP¥": "JPY",
    "€": "EUR", "£": "GBP", "₹": "INR", "₩": "KRW",
    "₱": "PHP", "₫": "VND", "฿": "THB", "₽": "RUB",
    "ZŁ": "PLN", "KČ": "CZK",
    "$": "$", "¥": "¥", "RS": "Rs", "RS.": "Rs",
    "KR": "kr", "KR.": "kr",
})
_GENERIC = {
    "$": set(
        "USD CAD AUD NZD HKD SGD TWD MXN ARS CLP COP UYU BND BZD "
        "FJD JMD TTD XCD".split()
    ),
    "¥": {"JPY", "CNY"},
    "Rs": {"INR", "PKR", "LKR", "NPR"},
    "kr": {"DKK", "NOK", "SEK", "ISK"},
}

_TOKEN = re.compile(
    r"(?<![A-Za-z])(?:"
    + "|".join(re.escape(alias) for alias in sorted(_ALIASES, key=len, reverse=True))
    + r")(?![A-Za-z])",
    re.I,
)
_AMOUNT_BEFORE = re.compile(r"(?<![\w:.,])(?:\d+(?:[.,]\d+)*|[.,]\d+)\s*[)\]]?\s*$")
_AMOUNT_AFTER = re.compile(r"^\s*[:=(\[]?\s*[+-]?\s*(?:\d+(?:[.,]\d+)*|[.,]\d+)(?![\w:.,])")
_CURRENCY_CONTEXT = re.compile(
    r"\b(?:currency|curr\.?|prices?\s+(?:shown|expressed)\s+in|"
    r"total|subtotal|amount|amt|cash|pay(?:ment)?|tender)\b",
    re.I,
)


def _region_currencies(text: str, label: int | None) -> set[str]:
    """Only accept codes/symbols in price-like or explicit currency contexts."""
    text = unicodedata.normalize("NFKC", text).strip()
    if not text:
        return set()

    currencies = set()
    standalone = text.strip(" :()[]").upper()
    if standalone in _ALIASES and label not in (1, 3, 11):
        currencies.add(_ALIASES[standalone])

    has_context = bool(_CURRENCY_CONTEXT.search(text))
    for match in _TOKEN.finditer(text):
        before = text[:match.start()]
        after = text[match.end():]
        token = match.group()
        code = token.upper()
        # Malaysian company names contain Sdn Bhd, not Bahraini dinars.
        if code == "BHD" and re.search(r"\bSDN[.\s]*$", before, re.I):
            continue
        prefix_amount = bool(_AMOUNT_AFTER.search(after))
        suffix_amount = bool(_AMOUNT_BEFORE.search(before))
        # Avoid lowercase words glued to an OCR digit, e.g. "0pen".
        if before and before[-1].isdigit() and token.isalpha() and token != code:
            suffix_amount = False
        adjacent_amount = prefix_amount or suffix_amount
        # Company/address fields often contain identifiers and street numbers.
        if label in (1, 3) and not has_context:
            continue
        if adjacent_amount or (has_context and len(text) <= 80):
            currencies.add(_ALIASES[code])
    return currencies


def _counts(evidence: list[set[str]]) -> Counter[str]:
    """Merge generic symbols into a uniquely compatible ISO code in this tier."""
    values = set().union(*evidence) if evidence else set()
    aliases = {}
    for generic, compatible in _GENERIC.items():
        specific = compatible & values
        if len(specific) == 1:
            aliases[generic] = next(iter(specific))
    counts: Counter[str] = Counter()
    for region in evidence:
        counts.update({aliases.get(value, value) for value in region})
    return counts


def extract_currency(result: dict, issues: list[dict] | None = None) -> str | None:
    """Return a receipt-level currency; no amount or exchange rate is modified."""
    labels = {
        node["region_id"]: node["label_id"]
        for node in result["closedset"]["nodes"]
    }
    tiers: list[list[set[str]]] = [[], [], []]
    for region in result["regions"]:
        label = labels.get(region["region_id"])
        tier = 0 if label == PRICE else 1 if label in MONEY_LABELS else 2
        values = _region_currencies(region["text"], label)
        if values:
            tiers[tier].append(values)

    counts_by_tier = [_counts(tier) for tier in tiers]

    for index, counts in enumerate(counts_by_tier):
        if not counts:
            continue
        highest = max(counts.values())
        winners = [value for value, count in counts.items() if count == highest]

        if len(winners) != 1:
            if issues is not None:
                issues.append({
                    "sample_id": result.get("sample_id"),
                    "code": "currency_conflict",
                    "detail": "Equally supported currencies in the highest-priority evidence.",
                    "candidates": dict(counts),
                })
            return None

        winner = winners[0]

        # A generic symbol alone does not establish a country. Look for a
        # compatible explicit code in lower-priority receipt regions.
        if winner in _GENERIC:
            compatible = _GENERIC[winner]
            for lower in counts_by_tier[index + 1:]:
                specific = compatible & lower.keys()
                if specific:
                    if len(specific) == 1:
                        winner = next(iter(specific))
                    break
        return winner

    return None
