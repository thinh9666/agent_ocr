import json
from pathlib import Path

import cv2
import numpy as np


ROOT_DIR = Path(__file__).resolve().parents[2]
DATASET_DIR = ROOT_DIR / "data" / "wildreceipt"
OUTPUT_DIR = ROOT_DIR / "data" / "visualize"


def get_label_color(label: int) -> tuple[int, int, int]:
    rng = np.random.default_rng(seed=label)
    color = rng.integers(50, 256, size=3)

    return tuple(int(c) for c in color)


def draw_annotations(
    image: np.ndarray,
    annotations: list[dict],
) -> np.ndarray:
    image = image.copy()

    for annotation in annotations:
        box = annotation["box"]
        label = annotation["label"]

        points = np.array(
            box, dtype=np.float32
        ).reshape(-1, 2)

        points = np.rint(points).astype(np.int32)

        color = get_label_color(label)

        # Draw ground truth polygon
        cv2.polylines(
            image,
            [points],
            isClosed=True,
            color=color,
            thickness=2,
            lineType=cv2.LINE_AA,
        )

        # Find the top-left position of the polygon
        x = int(points[:, 0].min())
        y = int(points[:, 1].min())

        label_text = str(label)

        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.5
        thickness = 1

        (text_width, text_height), baseline = cv2.getTextSize(
            label_text,
            font,
            font_scale,
            thickness,
        )

        # Keep the label inside the image
        x = max(0, min(x, image.shape[1] - text_width - 6))
        y = max(text_height + 6, y - 4)

        # Draw label background
        cv2.rectangle(
            image,
            (x, y - text_height - 4),
            (x + text_width + 6, y + baseline),
            color,
            thickness=-1,
        )

        # Draw label ID
        cv2.putText(
            image,
            label_text,
            (x + 3, y - 2),
            font,
            font_scale,
            (0, 0, 0),
            thickness,
            cv2.LINE_AA,
        )

    return image


def visualize_split(split: str) -> None:
    annotation_file = DATASET_DIR / f"{split}.txt"
    output_dir = OUTPUT_DIR / split

    output_dir.mkdir(parents=True, exist_ok=True)

    with annotation_file.open("r", encoding="utf-8") as f:
        records = [
            json.loads(line)
            for line in f
            if line.strip()
        ]

    total = len(records)
    saved = 0

    for index, record in enumerate(records, start=1):
        relative_path = Path(record["file_name"])
        image_path = DATASET_DIR / relative_path

        image = cv2.imread(str(image_path))

        if image is None:
            print(f"Cannot read image: {image_path}")
            continue

        visualized = draw_annotations(
            image,
            record["annotations"],
        )

        output_path = (
            output_dir
            / relative_path.relative_to("image_files")
        ).with_suffix(".png")

        output_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        if cv2.imwrite(str(output_path), visualized):
            saved += 1
            print(f"[{split}] {index}/{total}: {output_path.name}")
        else:
            print(f"Cannot save image: {output_path}")

    print(f"Completed {split}: {saved}/{total} images")


def main() -> None:
    visualize_split("train")
    visualize_split("test")


if __name__ == "__main__":
    main()