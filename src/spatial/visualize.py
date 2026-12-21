"""Visualize row-matching connections on the original OCR polygons."""

from __future__ import annotations

from math import hypot
from typing import Any

import cv2
import numpy as np


def get_connection_points(
    source_polygon: np.ndarray,
    target_polygon: np.ndarray,
) -> tuple[tuple[int, int], tuple[int, int]]:
    """Return right-edge and left-edge midpoints (TL, TR, BR, BL)."""
    start = (source_polygon[1] + source_polygon[2]) / 2
    end = (target_polygon[0] + target_polygon[3]) / 2
    return tuple(map(round, start)), tuple(map(round, end))


def visualize_connections(
    image: np.ndarray,
    result: dict[str, Any],
    connections: dict[str, Any],
) -> np.ndarray:
    """Draw polygons, KIE label IDs and directed connections on a BGR image.

    The image must use the same coordinate system as result['regions'].
    Connections must follow the output schema of match_rows().
    The input image is not modified.
    """
    canvas, polygons = _draw_regions(image, result)

    for group in connections['groups']:
        for connection in group['connections']:
            source_id = connection['source_id']
            target_id = connection['target_id']
            source = polygons[source_id]
            target = polygons[target_id]
            start, end = get_connection_points(source, target)

            # Skip overlapping/reversed edge midpoints rather than drawing
            # backwards through the connected text regions.
            if end[0] <= start[0]:
                continue

            cv2.arrowedLine(
                canvas, start, end, (0, 200, 0),
                thickness=1,
                line_type=cv2.LINE_AA,
                tipLength=0.08,
            )

    _draw_labels(canvas, result, polygons)
    return canvas


def _draw_regions(image: np.ndarray, result: dict[str, Any]):
    canvas = image.copy()
    polygons: dict[int, np.ndarray] = {}

    for region in result['regions']:
        region_id = region['region_id']
        polygon = np.asarray(region['polygon'], dtype=np.float64)
        if polygon.shape != (4, 2) or not np.isfinite(polygon).all():
            raise ValueError(f'Region {region_id}: invalid polygon.')
        if region_id in polygons:
            raise ValueError(f'Duplicate region ID: {region_id}')
        polygons[region_id] = polygon

    # Draw the original quadrilaterals, without converting to rectangles.
    for polygon in polygons.values():
        corners = np.rint(polygon).astype(np.int32)
        cv2.polylines(canvas, [corners], True, (255, 100, 0), 1, cv2.LINE_AA)

    return canvas, polygons


def _draw_labels(canvas, result, polygons):
    """Draw labels outside boxes, centered vertically on the left edge."""
    labels = {
        node['region_id']: node['label_id']
        for node in result.get('closedset', {}).get('nodes', [])
    }
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.35
    thickness = 1
    gap = 5
    pad = 1
    height, width = canvas.shape[:2]

    for region_id, polygon in polygons.items():
        label = str(labels.get(region_id, '?'))
        (text_width, text_height), baseline = cv2.getTextSize(
            label, font, scale, thickness
        )
        tag_width = text_width + 2 * pad
        tag_height = text_height + baseline + 2 * pad
        left = int(np.floor(polygon[:, 0].min()))
        right = int(np.ceil(polygon[:, 0].max()))
        center_y = (polygon[0, 1] + polygon[3, 1]) / 2

        x = left - gap - tag_width
        if x < 0:
            # A box near the image edge may not have room on its left.
            x = right + gap
        x = max(0, min(x, width - tag_width))
        y = max(0, min(round(center_y - tag_height / 2), height - tag_height))

        cv2.rectangle(
            canvas, (x, y), (x + tag_width - 1, y + tag_height - 1),
            (255, 255, 255), cv2.FILLED,
        )
        cv2.putText(
            canvas, label, (x + pad, y + pad + text_height),
            font, scale, (255, 100, 0), thickness, cv2.LINE_AA,
        )


# OpenCV uses BGR colors.
RANK_COLORS = {
    1: (0, 0, 255),     # red
    2: (200, 70, 150),  # purple
    3: (0, 150, 255),   # orange
}
ARROW_THICKNESS = 1
ARROW_HEAD_PIXELS = 3.0


def _draw_small_arrow(canvas, start, end, color):
    length = hypot(end[0] - start[0], end[1] - start[1])
    if length == 0:
        return
    cv2.arrowedLine(
        canvas, start, end, color, thickness=ARROW_THICKNESS,
        line_type=cv2.LINE_AA,
        tipLength=min(0.5, ARROW_HEAD_PIXELS / length),
    )


def _draw_ranked_arrow(canvas, source, target, rank):
    color = RANK_COLORS[rank]
    start, end = get_connection_points(source, target)
    if end[0] > start[0]:
        _draw_small_arrow(canvas, start, end, color)
        return

    # Nearly touching/overlapping polygons: route via top edges so the arrow
    # remains visible without drawing backward through either connected box.
    start = tuple(map(round, (source[0] + source[1]) / 2))
    end = tuple(map(round, (target[0] + target[1]) / 2))
    route_y = int(min(source[:, 1].min(), target[:, 1].min())) - 6
    if route_y < 0:
        start = tuple(map(round, (source[2] + source[3]) / 2))
        end = tuple(map(round, (target[2] + target[3]) / 2))
        route_y = min(
            canvas.shape[0] - 1,
            int(max(source[:, 1].max(), target[:, 1].max())) + 6,
        )
    points = np.asarray([start, (start[0], route_y), (end[0], route_y)], dtype=np.int32)
    cv2.polylines(canvas, [points], False, color, ARROW_THICKNESS, cv2.LINE_AA)
    _draw_small_arrow(canvas, (end[0], route_y), end, color)


def visualize_candidates(
    image: np.ndarray,
    result: dict[str, Any],
    candidates: dict[str, Any],
    max_rank: int = 3,
) -> np.ndarray:
    """Draw ranked hypotheses directly from candidate JSON, not baseline groups."""
    if max_rank not in (1, 2, 3):
        raise ValueError("max_rank must be 1, 2 or 3.")
    canvas, polygons = _draw_regions(image, result)
    # Draw alternatives first, so Top 1 stays visible even when lines cross.
    for rank in range(max_rank, 0, -1):
        for anchor in candidates["anchors"]:
            for candidate in anchor["candidates"]:
                if candidate["rank"] == rank:
                    _draw_ranked_arrow(
                        canvas, polygons[anchor["source_id"]],
                        polygons[candidate["target_id"]], rank,
                    )
    _draw_labels(canvas, result, polygons)
    return canvas
