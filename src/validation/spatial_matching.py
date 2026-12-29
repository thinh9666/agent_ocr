"""Filter sample IDs using the saved OCR and KIE predictions."""

import json
from collections import Counter
from dataclasses import dataclass
from math import hypot, isfinite
from pathlib import Path
from typing import Any

__all__ = ["validate_spatial"]

KIE_UNWARP_ROOT = Path(__file__).resolve().parents[2] / "artifacts" / "kie_unwarp"
ITEM, QUANTITY, PRICE = 11, 13, 15
THRESHOLD = 1.0


@dataclass(frozen=True)
class _BoxGeometry:
    region_id: int
    center: tuple[float, float]
    normal: tuple[float, float]
    height: float
    x_min: float
    x_max: float


def _compute_geometry(region: dict[str, Any]) -> _BoxGeometry:
    """Use the four OCR corners in top-left, top-right, bottom-right, bottom-left order."""
    rid = region["region_id"]
    polygon = region["polygon"]
    if len(polygon) != 4 or any(len(point) != 2 for point in polygon):
        raise ValueError(f"Region {rid} needs four (x, y) points")

    points = [(float(x), float(y)) for x, y in polygon]
    if not all(isfinite(v) for point in points for v in point):
        raise ValueError(f"Non-finite coordinates in region {rid}")

    center = (sum(x for x, _ in points) / 4, sum(y for _, y in points) / 4)
    tl, tr, br, bl = points

    # Average the top and bottom edge directions, oriented left to right.
    dx = ((tr[0] - tl[0]) + (br[0] - bl[0])) / 2
    dy = ((tr[1] - tl[1]) + (br[1] - bl[1])) / 2
    length = hypot(dx, dy)
    if length == 0:
        raise ValueError(f"Undefined text direction in region {rid}")
    if dx < 0:
        dx, dy = -dx, -dy
    nx, ny = -dy / length, dx / length

    # Measure height perpendicular to the text, including for rotated boxes.
    projections = [x * nx + y * ny for x, y in points]
    height = max(projections) - min(projections)
    if height <= 0:
        raise ValueError(f"Zero height in region {rid}")
    xs = [x for x, _ in points]
    return _BoxGeometry(rid, center, (nx, ny), height, min(xs), max(xs))


def _signed_distance(item: _BoxGeometry, target: _BoxGeometry) -> float:
    """Project onto the item's normal and normalize by the mean box height."""
    dx = target.center[0] - item.center[0]
    dy = target.center[1] - item.center[1]
    nx, ny = item.normal
    return (dx * nx + dy * ny) / ((item.height + target.height) / 2)


def validate_spatial(sample_ids: list[int]) -> list[int]:
    """Validate spatial consistency between items, prices, and quantities.
    Args:
        sample_ids: Sample IDs that have passed count validation.
    Returns:
        Sample IDs that pass spatial validation, preserving input order.
    """
    passed_ids = []

    for sample_id in sample_ids:
        if type(sample_id) is not int:
            raise TypeError(f"Expected integer sample ID, got {sample_id!r}")

        path = KIE_UNWARP_ROOT / str(sample_id) / "result.json"
        result = json.loads(path.read_text(encoding="utf-8-sig"))

        nodes = result["closedset"]["nodes"]
        regions = {r["region_id"]: r for r in result["regions"]}

        if len(regions) != len(result["regions"]):
            raise ValueError(f"{path}: duplicate OCR region ID")

        groups = {ITEM: [], QUANTITY: [], PRICE: []}
        seen = set()

        for node in nodes:
            label = node["label_id"]

            if label not in groups:
                continue

            rid = node["region_id"]

            if rid in seen or rid not in regions:
                raise ValueError(f"{path}: duplicate or missing region {rid}")

            seen.add(rid)
            groups[label].append(_compute_geometry(regions[rid]))

        n = len(groups[ITEM])

        if len(groups[PRICE]) != n or len(groups[QUANTITY]) not in (0, n):
            raise ValueError(f"Sample {sample_id}: run validate_count() first")

        if n == 0:
            passed_ids.append(sample_id)
            continue

        for boxes in groups.values():
            boxes.sort(
                key=lambda box: (box.center[1], box.center[0], box.region_id)
            )

        ref_idx = (n - 1) // 2
        items = groups[ITEM]
        # Reject any positive horizontal overlap in a matched item-price pair.
        if any(
            max(item.x_min, price.x_min) < min(item.x_max, price.x_max)
            for item, price in zip(items, groups[PRICE], strict=True)
        ):
            continue

        passed = True

        for targets in (groups[PRICE], groups[QUANTITY]):
            if not targets:
                continue

            reference = _signed_distance(
                items[ref_idx], targets[ref_idx]
            )

            if any(
                abs(_signed_distance(item, target) - reference) > THRESHOLD
                for item, target in zip(items, targets, strict=True)
            ):
                passed = False
                break

        if passed:
            passed_ids.append(sample_id)

    return passed_ids