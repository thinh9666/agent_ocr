"""Generate spatial row candidates for later LLM relation selection."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from typing import Any, Iterable

from .row_matching import (
    BoxGeometry,
    compute_geometry,
    perpendicular_distance,
)

DEFAULT_TOP_K = 3
DEFAULT_CANDIDATE_THRESHOLD = 0.7
DEFAULT_MAX_OVERLAP_RATIO = 0.5

Polygon = list[list[float]]


@dataclass(frozen=True)
class RowCandidate:
    target_id: int
    perpendicular_distance: float
    normalized_distance: float


def projection_interval(
    polygon: Polygon, direction: tuple[float, float]
) -> tuple[float, float]:
    """Project all corners onto the anchor's text direction."""
    ux, uy = direction
    values = [x * ux + y * uy for x, y in polygon]
    return min(values), max(values)


def overlap_ratio(
    a: tuple[float, float], b: tuple[float, float]
) -> float:
    """Fraction of the shorter projected interval shared by both boxes."""
    overlap = max(0.0, min(a[1], b[1]) - max(a[0], b[0]))
    width = min(a[1] - a[0], b[1] - b[0])
    return overlap / width if width > 0 else 1.0


def _validate_options(threshold: float, top_k: int, max_overlap_ratio: float) -> None:
    if not isfinite(threshold) or threshold < 0:
        raise ValueError("candidate threshold must be finite and non-negative.")
    if top_k < 1:
        raise ValueError("top_k must be positive.")
    if not isfinite(max_overlap_ratio) or not 0 <= max_overlap_ratio <= 1:
        raise ValueError("max_overlap_ratio must be between 0 and 1.")


def find_right_candidates(
    anchor: BoxGeometry,
    candidates: Iterable[BoxGeometry],
    polygons: dict[int, Polygon],
    threshold: float = DEFAULT_CANDIDATE_THRESHOLD,
    top_k: int = DEFAULT_TOP_K,
    max_overlap_ratio: float = DEFAULT_MAX_OVERLAP_RATIO,
) -> list[RowCandidate]:
    """Rank all eligible right-side boxes by normalized perpendicular distance."""
    _validate_options(threshold, top_k, max_overlap_ratio)
    anchor_interval = projection_interval(polygons[anchor.region_id], anchor.direction)

    ranked = []
    for candidate in candidates:
        if candidate.center[0] <= anchor.center[0] or candidate.region_id == anchor.region_id:
            continue

        candidate_interval = projection_interval(
            polygons[candidate.region_id], anchor.direction
        )
        if overlap_ratio(anchor_interval, candidate_interval) > max_overlap_ratio:
            continue

        distance = perpendicular_distance(anchor, candidate)
        ratio = distance / ((anchor.height + candidate.height) / 2)
        if ratio <= threshold:
            ranked.append(RowCandidate(candidate.region_id, distance, ratio))

    # Region ID breaks exact ties deterministically.
    ranked.sort(key=lambda candidate: (candidate.normalized_distance, candidate.target_id))
    return ranked[:top_k]


def generate_row_candidates(
    result: dict[str, Any],
    threshold: float = DEFAULT_CANDIDATE_THRESHOLD,
    top_k: int = DEFAULT_TOP_K,
    max_overlap_ratio: float = DEFAULT_MAX_OVERLAP_RATIO,
) -> dict[str, Any]:
    """Return up to top_k possible outgoing relations per OCR region."""
    _validate_options(threshold, top_k, max_overlap_ratio)

    boxes = [compute_geometry(region) for region in result["regions"]]
    if len({box.region_id for box in boxes}) != len(boxes):
        raise ValueError("Duplicate region IDs.")
    polygons = {r["region_id"]: r["polygon"] for r in result["regions"]}
    texts = {r["region_id"]: r["text"] for r in result["regions"]}

    ordered = sorted(boxes, key=lambda box: (box.center[0], box.region_id))
    anchors = []
    for index, anchor in enumerate(ordered):
        matches = find_right_candidates(
            anchor, ordered[index + 1:], polygons, threshold, top_k, max_overlap_ratio
        )
        candidates = []
        for rank, match in enumerate(matches, start=1):
            candidates.append({
                "rank": rank,
                "target_id": match.target_id,
                "target_text": texts[match.target_id],
                "perpendicular_distance": match.perpendicular_distance,
                "normalized_distance": match.normalized_distance,
            })
        anchors.append({
            "source_id": anchor.region_id,
            "source_text": texts[anchor.region_id],
            "candidates": candidates,
        })

    # No Union-Find: these are hypotheses, not confirmed connections.
    return {
        "sample_id": result["sample_id"],
        "processed_image_path": result.get("processed_image_path"),
        "threshold": threshold,
        "top_k": top_k,
        "max_overlap_ratio": max_overlap_ratio,
        "rank_by": "normalized_distance",
        "anchors": sorted(anchors, key=lambda anchor: anchor["source_id"]),
    }
