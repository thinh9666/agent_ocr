"""Check item widths and horizontal overlap within item and price columns."""

import json
from itertools import pairwise
from pathlib import Path
from statistics import median

__all__ = ["validate_overlap"]

KIE_UNWARP_ROOT = Path(__file__).resolve().parents[2] / "artifacts" / "kie_unwarp"
ITEM, PRICE = 11, 15
THRESHOLD = 0.5
MAX_ITEM_WIDTH_RATIO = 2.5


def _passes_item_widths(items: list[dict]) -> bool:
    """Flag possible merged OCR boxes when at least three items are present."""
    if len(items) < 3:
        return True

    widths = [item["bbox"][2] - item["bbox"][0] for item in items]
    return max(widths) <= MAX_ITEM_WIDTH_RATIO * median(widths)


def _passes_column(regions: list[dict]) -> bool:
    if len(regions) < 2:
        return True

    # Match the ordering used by spatial_matching.py.
    def sort_key(region):
        points = region["polygon"]
        return (
            sum(y for x, y in points) / len(points),
            sum(x for x, y in points) / len(points),
            region["region_id"],
        )

    for a, b in pairwise(sorted(regions, key=sort_key)):
        left_a, _, right_a, _ = a["bbox"]
        left_b, _, right_b, _ = b["bbox"]
        width = min(right_a - left_a, right_b - left_b)
        overlap = max(0, min(right_a, right_b) - max(left_a, left_b))
        if width <= 0 or overlap / width < THRESHOLD:
            return False
    return True


def validate_overlap(sample_ids: list[int]) -> list[int]:
    """Return passing IDs in input order. Check labels 11 and 15 separately."""
    passed_ids = []
    for sample_id in sample_ids:
        path = KIE_UNWARP_ROOT / str(sample_id) / "result.json"
        result = json.loads(path.read_text(encoding="utf-8-sig"))
        regions = {r["region_id"]: r for r in result["regions"]}
        groups = {ITEM: [], PRICE: []}
        for node in result["closedset"]["nodes"]:
            label = node["label_id"]
            if label in groups:
                groups[label].append(regions[node["region_id"]])

        if not _passes_item_widths(groups[ITEM]):
            continue

        if all(_passes_column(group) for group in groups.values()):
            passed_ids.append(sample_id)
    return passed_ids
