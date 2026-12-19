"""Group OCR regions by their closest same-row neighbor to the right.

Geometry comes only from PaddleOCR polygons in result.json.
Region IDs, OCR text, labels and original coordinates are not modified.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from math import hypot, isfinite, sqrt
from typing import Any, Iterable


DEFAULT_THRESHOLD = 0.3


@dataclass(frozen=True)
class BoxGeometry:
    region_id: int
    center: tuple[float, float]
    direction: tuple[float, float]
    normal: tuple[float, float]
    height: float


@dataclass(frozen=True)
class Connection:
    source_id: int
    target_id: int
    perpendicular_distance: float
    normalized_distance: float
    center_distance: float


def compute_geometry(region: dict[str, Any]) -> BoxGeometry:
    """Calculate geometry from four ordered corners (TL, TR, BR, BL)."""
    region_id = region["region_id"] #int
    polygon = region["polygon"] #list[list[]]

    if len(polygon) != 4 or any(len(p) != 2 for p in polygon):
        raise ValueError(f"Region {region_id}: expected four (x, y) points.")

    points = [(float(x), float(y)) for x, y in polygon] #list[tuple()]
    if not all(isfinite(v) for point in points for v in point):
        raise ValueError(f"Region {region_id}: non-finite polygon coordinate.")

    p0, p1, p2, p3 = points

    center = (
        sum(p[0] for p in points) / 4,
        sum(p[1] for p in points) / 4,
    )

    # Average top and bottom edge vectors, both pointing left to right.
    ux = ((p1[0] - p0[0]) + (p2[0] - p3[0])) / 2
    uy = ((p1[1] - p0[1]) + (p2[1] - p3[1])) / 2
    length = hypot(ux, uy)

    if length <= 0:
        raise ValueError(f"Region {region_id}: degenerate direction vector.")

    ux, uy = ux / length, uy / length
    if ux < 0:
        ux, uy = -ux, -uy

    normal = (-uy, ux)

    # True height along the box normal, not the axis-aligned bbox height.
    projections = [x * normal[0] + y * normal[1] for x, y in points]
    height = max(projections) - min(projections)

    if height <= 0:
        raise ValueError(f"Region {region_id}: degenerate polygon height.")

    return BoxGeometry(region_id, center, (ux, uy), normal, height)


def perpendicular_distance(box_a: BoxGeometry, box_b: BoxGeometry) -> float:
    """Distance from B's center to A's centerline, in pixels."""
    dx = box_b.center[0] - box_a.center[0]
    dy = box_b.center[1] - box_a.center[1]
    nx, ny = box_a.normal
    return abs(dx * nx + dy * ny)


def normalized_distance(box_a: BoxGeometry, box_b: BoxGeometry) -> float:
    """Normalize the perpendicular distance by the mean box height."""
    return perpendicular_distance(box_a, box_b) / (
        (box_a.height + box_b.height) / 2
    )


def center_distance_squared(box_a: BoxGeometry, box_b: BoxGeometry) -> float:
    """Squared Euclidean distance; enough for ranking candidates."""
    dx = box_b.center[0] - box_a.center[0]
    dy = box_b.center[1] - box_a.center[1]
    return dx * dx + dy * dy


def _validate_threshold(threshold: float) -> None:
    if not isfinite(threshold) or threshold < 0:
        raise ValueError("threshold must be finite and non-negative.")


def is_same_row(
    box_a: BoxGeometry,
    box_b: BoxGeometry,
    threshold: float = DEFAULT_THRESHOLD,
) -> bool:
    """Check alignment relative to A's direction (not symmetric)."""
    _validate_threshold(threshold)
    return normalized_distance(box_a, box_b) <= threshold


def find_right_neighbor(
    anchor: BoxGeometry,
    candidates: Iterable[BoxGeometry],
    threshold: float = DEFAULT_THRESHOLD,
) -> Connection | None:
    """Return the nearest right-side candidate passing the row threshold."""
    _validate_threshold(threshold)

    # Filtering and distance sorting before matching allow an early exit.
    ranked = [
        (center_distance_squared(anchor, candidate), candidate)
        for candidate in candidates
        if candidate.center[0] > anchor.center[0]
        and candidate.region_id != anchor.region_id
    ]
    ranked.sort(key=lambda entry: (entry[0], entry[1].region_id))

    for distance_squared, candidate in ranked:
        distance = perpendicular_distance(anchor, candidate)
        ratio = distance / ((anchor.height + candidate.height) / 2)

        if ratio <= threshold:
            return Connection(
                source_id=anchor.region_id,
                target_id=candidate.region_id,
                perpendicular_distance=distance,
                normalized_distance=ratio,
                center_distance=sqrt(distance_squared),
            )

    return None


def build_connections(
    boxes: Iterable[BoxGeometry],
    threshold: float = DEFAULT_THRESHOLD,
) -> list[Connection]:
    """Create at most one outgoing connection per box."""
    _validate_threshold(threshold)
    ordered = sorted(boxes, key=lambda box: (box.center[0], box.region_id))
    if len({box.region_id for box in ordered}) != len(ordered):
        raise ValueError("Duplicate region IDs.")

    connections = []
    for index, anchor in enumerate(ordered):
        # Earlier boxes cannot lie strictly to the right of this anchor.
        connection = find_right_neighbor(anchor, ordered[index + 1:], threshold)
        if connection is not None:
            connections.append(connection)

    return connections


def build_groups(
    boxes: Iterable[BoxGeometry],
    connections: Iterable[Connection],
) -> list[dict[str, Any]]:
    """Build weakly connected groups, including unmatched singleton boxes."""
    boxes = list(boxes)
    connections = list(connections)
    box_map = {box.region_id: box for box in boxes}
    if len(box_map) != len(boxes):
        raise ValueError("Duplicate region IDs.")

    parent = {region_id: region_id for region_id in box_map}

    def find(region_id: int) -> int:
        while parent[region_id] != region_id:
            parent[region_id] = parent[parent[region_id]]
            region_id = parent[region_id]
        return region_id

    # Union-Find: every direct connection joins two components.
    for connection in connections:
        source_root = find(connection.source_id)
        target_root = find(connection.target_id)
        if source_root != target_root:
            parent[target_root] = source_root

    members: dict[int, list[int]] = {}
    for region_id in box_map:
        members.setdefault(find(region_id), []).append(region_id)

    group_connections: dict[int, list[Connection]] = {}
    for connection in connections:
        group_connections.setdefault(find(connection.source_id), []).append(connection)

    def left_to_right(region_id: int) -> tuple[float, int]:
        return box_map[region_id].center[0], region_id

    # Members are ordered left to right; groups approximately top to bottom.
    ordered = [sorted(ids, key=left_to_right) for ids in members.values()]
    ordered.sort(
        key=lambda ids: (
            min(box_map[rid].center[1] for rid in ids),
            box_map[ids[0]].center[0],
            ids[0],
        )
    )

    groups = []
    for group_id, region_ids in enumerate(ordered, start=1):
        edges = group_connections.get(find(region_ids[0]), [])
        edges = sorted(
            edges,
            key=lambda edge: (
                left_to_right(edge.source_id),
                left_to_right(edge.target_id),
            ),
        )
        groups.append({
            "group_id": group_id,
            "region_ids": region_ids,
            "connections": [asdict(edge) for edge in edges],
        })

    return groups


def match_rows(
    result: dict[str, Any],
    threshold: float = DEFAULT_THRESHOLD,
) -> dict[str, Any]:
    """Turn an existing OCR/KIE result.json into JSON-serializable row groups."""
    _validate_threshold(threshold)
    boxes = [compute_geometry(region) for region in result["regions"]]
    connections = build_connections(boxes, threshold)

    return {
        "sample_id": result["sample_id"],
        "threshold": threshold,
        "groups": build_groups(boxes, connections),
    }
