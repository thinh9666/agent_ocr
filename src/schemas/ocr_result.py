from dataclasses import dataclass, field, asdict
from typing import TypeAlias


Point: TypeAlias = tuple[float, float]
Polygon: TypeAlias = list[Point]
BoundingBox: TypeAlias = tuple[float, float, float, float]


@dataclass
class OCRRegion:
    region_id: int
    text: str
    polygon: Polygon
    confidence: float

    @property
    def bbox(self) -> BoundingBox:
        xs = [point[0] for point in self.polygon]
        ys = [point[1] for point in self.polygon]

        return min(xs), min(ys), max(xs), max(ys)

    @property
    def width(self) -> float:
        x_min, _, x_max, _ = self.bbox
        return x_max - x_min

    @property
    def height(self) -> float:
        _, y_min, _, y_max = self.bbox
        return y_max - y_min

    @property
    def center(self) -> Point:
        x_min, y_min, x_max, y_max = self.bbox

        return (
            (x_min + x_max) / 2,
            (y_min + y_max) / 2,
        )


@dataclass
class OCRResult:
    image_path: str
    image_width: int
    image_height: int
    regions: list[OCRRegion] = field(default_factory=list)
    elapsed_time: float = 0.0

    @property
    def num_regions(self) -> int:
        return len(self.regions)

    def to_dict(self) -> dict:
        return asdict(self)