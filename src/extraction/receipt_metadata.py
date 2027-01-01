"""Extract receipt phone, date and time from OCR + closed-set KIE results.

Search the expected label first (5/7/9), then other OCR regions.
Return None when reliable extraction is impossible or top candidates conflict.
No OCR/KIE labels are modified. Python standard library only.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, asdict
from datetime import date
from typing import Literal

__all__ = ["extract_phone", "extract_date", "extract_time", "extract_metadata"]

DateOrder = Literal["MDY", "DMY"]
TARGETS = {"phone": 5, "date": 7, "time": 9}

PHONE_KEY = re.compile(
    r"\b(?:te[l1i](?:ephone|efono|efon|p|[ée]fs?)?|phone|ph|tf|t&f|call|t(?=\s*:))"
    r"(?![A-Za-z])(?:\s*/\s*fax)?(?:\s*(?:no\.?|number))?"
    r"\s*[:.#-]?\s*(?=[+(\d])", re.I
)
FAX_KEY = re.compile(r"\b(?:fax|facsimile)\b", re.I)
OTHER_NUMBER_KEY = re.compile(
    r"\b(?:vat|gst|tin|abn|tax\s*(?:id|no)|card|auth|transaction|"
    r"receipt\s*(?:id|no|number)|account|invoice\s*(?:id|no|number)|"
    r"store\s*#|order\s*(?:id|no|number)|barcode|rfn|tc#|rec#|"
    r"org\.?\s*nr|company\s*(?:no|reg)|permit|ticket|b[i1]ll\s*no)\b", re.I
)
DATE_KEY = re.compile(r"\b(?:date|data|datum|fecha|printed|vom)\b", re.I)
TIME_KEY = re.compile(r"\b(?:time|t1me|tine|printtime|hora|ora|uhr|heure)\b", re.I)
NON_TRANSACTION = re.compile(
    r"\b(?:expires?|expiry|expiration|valid\s*(?:until|thru|through)|"
    r"offer\s*ends?|return\s*(?:by|until)|opening\s*hours|"
    r"business\s*hours|store\s*hours|park[- ]?dur\.?|duration)\b", re.I
)
PHONE_RUN = re.compile(r"(?<!\d)\+?\s*\(?\s*\d+(?:[ \t()./_-]*\d+)*\)?(?!\d)")
# Common international / national grouped formats. Bare digits alone are
# accepted only with phone context or in a standalone label-5 region.
STRONG_PHONE = re.compile(
    r"(?:\+?1[ .-]*)?\(?\s*\d{3}\s*\)?[ .-]*\d{3}[ .-]+\d{4}"
    r"|\+\s*\d[\d ()/._-]{5,}\d"
    r"|\(\s*\d{2,4}\s*\)[ .-]*\d[\d .-]{4,}\d"
    r"|0\d{1,4}[ /.-]+\d[\d .-]{4,}\d"
    r"|\d{2}(?:[ .-]\d{2}){4}"
)
US_PHONE_FIND = re.compile(
    r"(?<!\d)(?:\+?1[ .-]*)?(?:\(\s*\d{3}\s*\)|\d{3})"
    r"[ .-]*\d{3}[ .-]+\d{4}(?!\d)"
)

# Month spellings observed on multilingual receipts, plus common variants.
MONTHS = {
    1: "jan january janvier janv januar enero gennaio",
    2: "feb february février fevrier févr fevr februar febrero febbraio",
    3: "mar march mars märz maerz marzo mrt",
    4: "apr april avril avr abril aprile",
    5: "may mai mayo maggio",
    6: "jun june juin juni junio giugno",
    7: "jul july juillet juil juli julio luglio ju1",
    8: "aug august août aout agosto",
    9: "sep sept september septembre septiembre settembre",
    10: "oct october octobre oktober octubre ottobre 0ct oot",
    11: "nov november novembre noviembre",
    12: "dec december déc décembre decembre dez dezember diciembre dicembre",
}
MONTH_NUMBER = {s: n for n, names in MONTHS.items() for s in names.split()}
MONTH = "(?:" + "|".join(sorted(map(re.escape, MONTH_NUMBER), key=len, reverse=True)) + ")"
YEAR = r"(?:19\d{2}|20\d{2}|\d{2})"
END_DATE = r"(?:(?!\d)|(?=\d{1,2}:\s*\d{2}))"
DATE_SEP = r"[\s.,/'’°·\\-]*"
# Do not start inside another numeric sequence (e.g. a phone or a long ID).
DATE_START = r"(?<!\d)(?<!\d[./-])"
NUM_DATE = re.compile(
    DATE_START + r"(?P<a>19\d{2}|20\d{2}|\d{1,2})\s*(?P<s>[/.-])\s*"
    r"(?P<b>\d{1,2})\s*(?P=s)\s*(?P<c>" + YEAR + r"|\d{1,2})"
    + END_DATE + r"(?![./-]\d+(?!\d|:))"
)
DAY_MONTH = re.compile(
    DATE_START + r"(?P<d>\d{1,2})" + DATE_SEP + r"(?P<m>" + MONTH + r")"
    + DATE_SEP + r"(?P<y>" + YEAR + r")" + END_DATE, re.I
)
MONTH_DAY = re.compile(
    r"(?<![\w])(?P<m>" + MONTH + r")" + DATE_SEP + r"(?P<d>\d{1,2})"
    + r"[\s.,/'’°·\\-]+" + r"(?P<y>" + YEAR + r")" + END_DATE, re.I
)
MONTH_DAY_TIME_YEAR = re.compile(
    r"(?<!\w)(?P<m>" + MONTH + r")\s+(?P<d>\d{1,2})\s+"
    r"\d{1,2}:\d{2}(?::\d{2})?\s+(?P<y>19\d{2}|20\d{2})(?!\d)", re.I
)
WEEKDAYS = {
    "mon": 0, "monday": 0, "tue": 1, "tues": 1, "tuesday": 1,
    "wed": 2, "wednesday": 2, "thu": 3, "thur": 3, "thurs": 3,
    "thursday": 3, "fri": 4, "friday": 4, "sat": 5, "saturday": 5,
    "sun": 6, "sunday": 6,
}
WEEKDAY = re.compile(r"\b(?:" + "|".join(WEEKDAYS) + r")\b", re.I)
TIME_RE = re.compile(
    r"(?<!\d)(?<!\d[:.])(?P<h>\d{1,2})\s*(?P<sep>[:.])\s*"
    r"(?P<m>\d{2})(?:\s*[:.]\s*(?P<s>\d{2}))?"
    r"(?:\s*(?P<ampm>[AP](?:\.?M\.?|H)?)(?![A-Za-z]))?"
    r"(?!\d|\s*[:.]\s*\d)", re.I
)
TIME_RANGE = re.compile(r"\d{1,2}:\d{2}\s*[-–]\s*\d{1,2}:\d{2}")


@dataclass(frozen=True)
class Candidate:
    values: tuple[str, ...]  # Multiple values = ambiguity, not multiple fields.
    region_id: int
    label_id: int
    text: str
    matched: str
    score: int


def _normalize(text: str) -> str:
    return unicodedata.normalize("NFKC", text).replace("−", "-").replace("–", "-").strip()


def _regions(result: dict):
    labels = {n["region_id"]: n["label_id"]
              for n in result.get("closedset", {}).get("nodes", [])}
    for r in result["regions"]:
        yield r["region_id"], labels.get(r["region_id"], -1), _normalize(r.get("text", ""))


def _year(s: str) -> int:
    n = int(s)
    return n if len(s) == 4 else (1900 + n if n >= 69 else 2000 + n)


def _valid_date(y: int, m: int, d: int) -> str | None:
    try:
        return date(y, m, d).isoformat() if 1900 <= y <= 2099 else None
    except ValueError:
        return None


def _date_matches(text: str, date_order: DateOrder | None = None):
    """Yield match and possible ISO dates. Never invent a missing year."""
    matches = []
    for pattern in (NUM_DATE, DAY_MONTH, MONTH_DAY, MONTH_DAY_TIME_YEAR):
        for match in pattern.finditer(text):
            if pattern == NUM_DATE:
                a, b, c = match.group("a", "b", "c")
                if len(a) == 4 and len(c) <= 2:
                    values = [_valid_date(int(a), int(b), int(c))]
                elif len(a) <= 2 and len(c) in (2, 4):
                    mdy = _valid_date(_year(c), int(a), int(b))
                    dmy = _valid_date(_year(c), int(b), int(a))
                    values = [mdy, dmy]
                    # A printed weekday can resolve numeric dates.
                    days = {WEEKDAYS[x.group().lower()] for x in WEEKDAY.finditer(text)}
                    if len(days) == 1:
                        checked = [v for v in values if v and date.fromisoformat(v).weekday() in days]
                        if checked:
                            values = checked
                    if len(set(v for v in values if v)) > 1 and date_order:
                        values = [mdy if date_order == "MDY" else dmy]
                else:
                    continue
            else:
                values = [_valid_date(_year(match["y"]), MONTH_NUMBER[match["m"].lower()], int(match["d"]))]
            valid = tuple(dict.fromkeys(v for v in values if v))
            if valid:
                matches.append((match, valid))
    # Prefer a complete match over an overlapping shorter match.
    end = -1
    for match, values in sorted(matches, key=lambda x: (x[0].start(), -len(x[0].group()))):
        if match.start() >= end:
            yield match, values
            end = match.end()


def _context_before(text: str, position: int, pattern: re.Pattern) -> bool:
    return bool(pattern.search(text[:position]))


def _mask(text: str, spans) -> str:
    chars = list(text)
    for start, end in spans:
        chars[start:end] = " " * (end - start)
    return "".join(chars)


def _date_candidates(row, date_order):
    rid, label, text = row
    for match, values in _date_matches(text, date_order):
        if _context_before(text, match.start(), NON_TRANSACTION):
            continue
        if PHONE_KEY.search(text) and not DATE_KEY.search(text):
            # A telephone string is not credible date evidence.
            continue
        if label in (11, 13, 15, 17, 19, 21, 23) and not DATE_KEY.search(text):
            continue
        score = 3 if DATE_KEY.search(text) else 2
        yield Candidate(values, rid, label, text, match.group(), score)


def _time_matches(text: str, label: int):
    dates = list(_date_matches(text))
    # Mask dates so glued date/time strings are handled without grabbing the
    # last two digits of the year as an hour. Keep the interposed time in
    # "FEB 11 13:16:47 2017".
    spans = [(m.start(), m.end()) for m, _ in dates if m.re != MONTH_DAY_TIME_YEAR]
    masked = _mask(text, spans)
    for match in TIME_RE.finditer(masked):
        hour, minute, second = int(match["h"]), int(match["m"]), int(match["s"] or 0)
        marker = (match["ampm"] or "").upper().replace(".", "")
        if hour > 23 or minute > 59 or second > 59:
            continue
        if match["sep"] == "." and not (marker or TIME_KEY.search(text) or (label == 9 and match["s"])):
            continue
        if marker.startswith("A"):
            if hour > 12:
                continue
            hour %= 12
        elif marker.startswith("P"):
            if hour == 0:
                continue
            if hour < 12:
                hour += 12
        yield match, f"{hour:02d}:{minute:02d}:{second:02d}", bool(dates), bool(marker)


def _time_candidates(row, near_date: bool = False):
    rid, label, text = row
    if TIME_RANGE.search(text):
        return
    for match, value, has_date, has_marker in _time_matches(text, label):
        explicit = bool(TIME_KEY.search(text))
        if _context_before(text, match.start(), NON_TRANSACTION):
            continue
        if PHONE_KEY.search(text) and not (has_date or explicit):
            continue
        if label in (11, 13, 15, 17, 19, 21, 23) and not (has_date or explicit or has_marker):
            continue
        # Standalone HH:MM under an unrelated label can be a misread price.
        # Accept it only when the entire region is time-like, or when context
        # supports a time. A label-9 prediction is itself supporting evidence.
        standalone = not (text[:match.start()] + text[match.end():]).strip(" -:")
        near_date_and_id = near_date and label in (3, 5, 7, 25, -1) and bool(
            re.fullmatch(r"\s*\d{3,}", text[match.end():])
        ) and not text[:match.start()].strip()
        if not (label == 9 or has_date or explicit or has_marker or match["s"] or standalone or near_date_and_id):
            continue
        score = (3 if explicit or has_date else 2 if has_marker or match["s"] or near_date_and_id else 1)
        yield Candidate((value,), rid, label, text, text[match.start():match.end()], score)


# An explicitly parenthesized trunk zero is optional for these known
# international calling codes. Do not strip ordinary leading zeros or
# assume a bare number has a country code (e.g. an Italian +39 landline).
OPTIONAL_TRUNK_ZERO = re.compile(
    r"^(?P<prefix>(?:\+\s*|00[ .-]*)(?:33|44|49|84|212|353|855))"
    r"[ .-]*\(\s*0\s*\)(?=[\s./_-]*\d)"
)


def _normalize_phone(text: str) -> str:
    text = text.strip()
    text = OPTIONAL_TRUNK_ZERO.sub(r"\g<prefix>", text, count=1)
    digits = re.sub(r"\D", "", text)
    return ("+" if text.startswith("+") else "") + digits


def _phone_candidates(row):
    rid, label, text = row
    # Remove recognized complete dates and times before phone matching.
    dates = list(_date_matches(text))
    times = list(_time_matches(text, label))
    masked = _mask(text, [(m.start(), m.end()) for m, _ in dates]
                   + [(m.start(), m.end()) for m, *_ in times])
    keys = list(PHONE_KEY.finditer(masked))
    # Stop at a fax / another identifier; do not treat it as the store phone.
    if keys:
        segments = []
        for key in keys:
            tail = masked[key.end():]
            stop = re.search(r"(?:\b(?:fax|store\s*#|vat|gst|order|customer|mgr|ext)\b|\bF\s*:)", tail, re.I)
            segments.append((tail[:stop.start()] if stop else tail, True))
    else:
        if OTHER_NUMBER_KEY.search(masked) or dates or times:
            return
        fax = FAX_KEY.search(masked)
        if fax:
            masked = masked[:fax.start()]
            if not masked.strip():
                return
        segments = [(masked, False)]

    for segment, explicit in segments:
        for run in PHONE_RUN.finditer(segment):
            raw = run.group().strip()
            if not raw:
                continue
            # Two full phone numbers separated by '/' are separate candidates.
            parts = re.split(r"\s*/\s*", raw)
            if len(parts) > 1 and all(7 <= len(_normalize_phone(p).lstrip("+")) <= 15 for p in parts):
                candidates = parts
            else:
                digits = _normalize_phone(raw).lstrip("+")
                candidates = [raw] if 7 <= len(digits) <= 15 else [
                    m.group().strip() for m in US_PHONE_FIND.finditer(raw)
                ]
            # Some receipts print two compact national numbers on one line.
            if not candidates and explicit:
                chunks = re.findall(r"(?<!\d)\d{2,4}[-.]\d{5,8}(?!\d)", raw)
                if len(chunks) >= 2:
                    candidates = chunks
            for candidate in candidates:
                value = _normalize_phone(candidate)
                digits = value.lstrip("+")
                if not 7 <= len(digits) <= 15 or len(set(digits)) == 1:
                    continue
                strong = bool(STRONG_PHONE.fullmatch(candidate.strip()))
                standalone = not segment[:run.start()].strip(" .:-(") and not segment[run.end():].strip(" .:-)")
                # A bare numeric ID is not enough evidence in a non-phone
                # region. Likewise, never recover a bare ID from a date/time
                # region merely because that region was mislabeled as phone.
                if not explicit and not strong and not (label == 5 and standalone and not dates and not times):
                    continue
                if not explicit and label in (11, 13, 15, 17, 19, 21, 23):
                    continue
                if not explicit and label != 5 and digits.startswith("00") and not candidate.startswith("+"):
                    continue
                if not explicit and not strong and re.fullmatch(r"\d{5}-\d{4}", candidate):
                    continue  # US ZIP+4
                score = 3 if explicit else 2 if strong else 1
                yield Candidate((value,), rid, label, text, candidate, score)


def _candidates(rows, field: str, date_order: DateOrder | None, date_ids: set[int]):
    for row in rows:
        if field == "phone":
            yield from _phone_candidates(row)
        elif field == "date":
            yield from _date_candidates(row, date_order)
        else:
            near_date = any(abs(row[0] - i) <= 1 for i in date_ids)
            yield from _time_candidates(row, near_date)


def _best(candidates: list[Candidate]) -> str | None:
    if not candidates:
        return None
    highest = max(c.score for c in candidates)
    top = [set(c.values) for c in candidates if c.score == highest]
    common = set.intersection(*top)
    return next(iter(common)) if len(common) == 1 else None


def _extract(result: dict, field: str, date_order: DateOrder | None = None):
    rows = list(_regions(result))
    date_ids = {rid for rid, label, _ in rows if label == 7} if field == "time" else set()
    preferred = list(_candidates((r for r in rows if r[1] == TARGETS[field]),
                                 field, date_order, date_ids))
    value = _best(preferred)
    if value is not None:
        return value, "label", preferred
    fallback = list(_candidates((r for r in rows if r[1] != TARGETS[field]),
                                field, date_order, date_ids))
    if not preferred:
        value = _best(fallback)
        return value, "fallback" if value is not None else "unresolved", fallback
    # Preferred candidates exist but conflict / are ambiguous. Other OCR
    # regions may corroborate one of the preferred values, never override it
    # with an unrelated value.
    alternative = _best(fallback)
    high = max(c.score for c in preferred)
    if alternative is not None and any(alternative in c.values for c in preferred if c.score == high):
        return alternative, "fallback_confirmation", preferred + fallback
    return None, "unresolved", preferred + fallback


def extract_phone(result: dict) -> str | None:
    return _extract(result, "phone")[0]


def extract_date(result: dict, date_order: DateOrder | None = "MDY") -> str | None:
    if date_order not in (None, "MDY", "DMY"):
        raise ValueError("date_order must be MDY, DMY or None")
    return _extract(result, "date", date_order)[0]


def extract_time(result: dict) -> str | None:
    return _extract(result, "time")[0]


def extract_metadata(result: dict, date_order: DateOrder | None = "MDY", *, diagnostics: bool = False) -> dict:
    """Return phone/date/time. Set diagnostics=True to inspect candidates.

    date_order controls ambiguous numeric dates only. Default: MDY (US).
    Use None to leave them unresolved unless corroborated by another region
    or printed weekday. Dates are always returned in ISO YYYY-MM-DD format.
    """
    if date_order not in (None, "MDY", "DMY"):
        raise ValueError("date_order must be MDY, DMY or None")
    fields, details = {}, {}
    for field in TARGETS:
        value, source, candidates = _extract(result, field, date_order)
        fields[field] = value
        if diagnostics:
            details[field] = {"source": source, "candidates": [asdict(c) for c in candidates]}
    if diagnostics:
        fields["diagnostics"] = details
    return fields
