from dataclasses import dataclass , field, asdict

@dataclass
class KIENode:
    region_id : int
    label_id : int
    label_name : str
    confidence: float

@dataclass
class KIEEdge:
    source_id: int
    target_id: int
    label_id : int
    confidence: float

@dataclass
class KIEResult:
    image_path: str
    nodes: list[KIENode] = field(default_factory=list)
    edges: list[KIEEdge] = field(default_factory=list)
    elapsed_time: float = 0.0

    def to_dict(self) -> dict:
        return asdict(self)