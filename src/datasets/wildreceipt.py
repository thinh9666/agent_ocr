import json
from dataclasses import dataclass
from pathlib import Path
from collections.abc import Iterator

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = REPO_ROOT / "data" / "wildreceipt"

@dataclass
class WildReceiptAnnotation:
    text: str
    polygon: list[tuple[float,float]]
    label: int

@dataclass
class WildReceiptSample:
    image_path : Path
    file_name : str
    width: int 
    height: int
    annotations: list[WildReceiptAnnotation]

class WildReceiptDataset:
    def __init__(
        self,
        split: str = "train",
        root: str | Path = DATA_ROOT,
        validate_images : bool = True,
    ) -> None:
        if split not in {"train", "test"}:
            raise ValueError("split must be 'train' or 'test'")
        self.root = Path(root).resolve()
        self.split = split
        self.manifest_path = self.root / f"{split}.txt"
                #REPO_ROOT / "data" / "wildreceipt"/train.txt
        self.samples : list[WildReceiptSample] = []
        with self.manifest_path.open(encoding="utf-8-sig") as file:
            #utf-8-sig can eliminate BOM at the beginning of file, so reading json won't fail
            for line_number, line in enumerate(file, start = 1):
                if not line.strip(): # dòng mà rỗng
                    continue
                try:
                    sample = self._parse_sample(json.loads(line)) #loads chuyển str thành json
                    #sample: WildReceiptSample(image_path, file_name, width, height, annotations)
                except (ValueError, TypeError, AttributeError, KeyError) as exc:
                    raise ValueError(
                        f"Invalid annotation: {self.manifest_path}:{line_number}: {exc}"
                    ) from exc
                if validate_images and not sample.image_path.is_file():
                    raise FileNotFoundError(
                        f"Missing image at manifest line {line_number}: {sample.image_path}"
                    )
                self.samples.append(sample)
    def _parse_sample(self, record: dict ) -> WildReceiptSample:
        file_name = record['file_name']
        image_path = (self.root / file_name).resolve() # convert to absolute path #PATH
        if not image_path.is_relative_to(self.root):
            raise ValueError(f"Image path outside dataset: {file_name}")
        width, height = int(record["width"]), int(record["height"])
        if width <= 0 or height <= 0:
            raise ValueError("Image dimensions must be positive")
        annotations = []
        for annotation in record["annotations"]:
            box = annotation["box"]
            if len(box) != 8:
                raise ValueError(f"Expected 8 polygon coordinates, got {len(box)}")
            polygon = [
                (float(box[i]), float(box[i+1]))
                for i in range(0,8,2)
            ] #list of tuple of coordinate
            text = annotation["text"]
            if not isinstance(text, str):
                raise ValueError("Annotation text must be a string")
            annotations.append(WildReceiptAnnotation(
                text = text,
                polygon = polygon,
                label = int(annotation["label"])
            ))  
        return WildReceiptSample(image_path, file_name, width, height, annotations)
    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> WildReceiptSample:
        return self.samples[index]

    def __iter__(self) -> Iterator[WildReceiptSample]:
        return iter(self.samples)