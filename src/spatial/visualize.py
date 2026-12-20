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
    """Draw polygons, region IDs and directed connections on a BGR image.

    The image must use the same coordinate system as result['regions'].
    Connections must follow the output schema of match_rows().
    The input image is not modified.
    """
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
    for region_id, polygon in polygons.items():
        corners = np.rint(polygon).astype(np.int32)
        cv2.polylines(canvas, [corners], True, (255, 100, 0), 1, cv2.LINE_AA)
        x, y = corners[0]
        cv2.putText(
            canvas, str(region_id), (max(0, int(x)), max(10, int(y) - 4)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 100, 0), 1, cv2.LINE_AA,
        )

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

            # Keep arrowheads small even for long connections.
            length = hypot(end[0] - start[0], end[1] - start[1])

            cv2.arrowedLine(
                canvas, start, end, (0, 200, 0),
                thickness=1,
                line_type=cv2.LINE_AA,
                tipLength=0.08,
            )

    return canvas
