"""Crop the region containing one or more OCR boxes for visual verification."""

from __future__ import annotations

import json
from math import ceil, floor, isfinite
from pathlib import Path
from typing import Iterable

from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[3]
KIE_UNWARP_ROOT = REPO_ROOT / "artifacts" / "kie_unwarp"
OUTPUT_ROOT = REPO_ROOT / "artifacts" / "spatial"


def crop_regions(
    sample_id: int,
    region_ids: Iterable[int],
    padding: int = 15,
    *,
    kie_unwarp_root: Path = KIE_UNWARP_ROOT,
    output_root: Path = OUTPUT_ROOT,
) -> Path:
    """Save a PNG containing all requested polygons and surrounding context.

    Region IDs are local to this sample's unwarped OCR result. The function
    reads the sibling preprocessed.png, never an annotated visualization.
    The returned path can be used by a vision-capable model.
    """
    if type(sample_id) is not int or sample_id < 1:
        raise ValueError("sample_id must be a positive integer.")
    if type(padding) is not int or padding < 0:
        raise ValueError("padding must be a non-negative integer.")

    ids = list(region_ids)
    if not ids or any(type(rid) is not int or rid < 0 for rid in ids):
        raise ValueError("region_ids must contain at least one non-negative integer.")
    ids = sorted(set(ids))

    directory = (REPO_ROOT / kie_unwarp_root) / str(sample_id)
    result = json.loads((directory / "result.json").read_text(encoding="utf-8"))
    if result["sample_id"] != sample_id:
        raise ValueError("Result sample ID does not match the requested sample.")

    polygons = {region["region_id"]: region["polygon"] for region in result["regions"]}
    points = []
    for rid in ids:
        if rid not in polygons:
            raise ValueError(f"Unknown region ID: {rid}")
        polygon = polygons[rid]
        if len(polygon) != 4 or any(len(point) != 2 for point in polygon):
            raise ValueError(f"Invalid polygon for region {rid}.")
        polygon = [(float(x), float(y)) for x, y in polygon]
        if not all(isfinite(v) for point in polygon for v in point):
            raise ValueError(f"Non-finite polygon coordinate for region {rid}.")
        points.extend(polygon)

    image_path = directory / "preprocessed.png"
    with Image.open(image_path) as image:
        width, height = image.size
        if (width, height) != (result["image_width"], result["image_height"]):
            raise ValueError("Image dimensions do not match the OCR metadata.")

        # Keep the area between the boxes and a margin of nearby text.
        left = max(0, floor(min(x for x, _ in points)) - padding)
        top = max(0, floor(min(y for _, y in points)) - padding)
        right = min(width, ceil(max(x for x, _ in points)) + padding + 1)
        bottom = min(height, ceil(max(y for _, y in points)) + padding + 1)
        if right <= left or bottom <= top:
            raise ValueError("The requested crop is outside the image.")

        cropped = image.crop((left, top, right, bottom))

    output = (REPO_ROOT / output_root) / str(sample_id) / "crops"
    output.mkdir(parents=True, exist_ok=True)
    id_string = "_".join(map(str, ids))
    if len(id_string) > 120:
        from hashlib import sha256

        id_string = sha256(id_string.encode("ascii")).hexdigest()[:20]
    path = output / f"crop_{id_string}_p{padding}.png"
    cropped.save(path, format="PNG")
    return path
