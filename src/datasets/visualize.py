from pathlib import Path

import cv2
import numpy as np

from src.datasets.wildreceipt import (
    WildReceiptAnnotation,
    WildReceiptDataset,
)


ROOT_DIR = Path(__file__).resolve().parents[2]
OUTPUT_DIR = ROOT_DIR / "artifacts" / "visualize"


def get_label_color(label: int) -> tuple[int, int, int]:
    rng = np.random.default_rng(seed=label)
    color = rng.integers(50, 256, size=3)
    return tuple(int(c) for c in color)


def draw_annotations(
    image: np.ndarray,
    annotations: list[WildReceiptAnnotation],
) -> np.ndarray:
    image = image.copy()

    for annotation in annotations:
        points = np.array(annotation.polygon, dtype=np.float32)
        points = np.rint(points).astype(np.int32)
        color = get_label_color(annotation.label)

        cv2.polylines(
            image,
            [points],
            isClosed=True,
            color=color,
            thickness=2,
            lineType=cv2.LINE_AA,
        )

        x = int(points[:, 0].min())
        y = int(points[:, 1].min())
        label_text = str(annotation.label)

        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.5
        thickness = 1

        (text_width, text_height), baseline = cv2.getTextSize(
            label_text, font, font_scale, thickness
        )

        x = max(0, min(x, image.shape[1] - text_width - 6))
        y = max(text_height + 6, y - 4)

        cv2.rectangle(
            image,
            (x, y - text_height - 4),
            (x + text_width + 6, y + baseline),
            color,
            thickness=-1,
        )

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
    dataset = WildReceiptDataset(split=split, validate_images=False)
    output_dir = OUTPUT_DIR / split
    output_dir.mkdir(parents=True, exist_ok=True)

    total = len(dataset)
    saved = 0

    for index, sample in enumerate(dataset, start=1):
        image = cv2.imread(str(sample.image_path))

        if image is None:
            print(f"Cannot read image: {sample.image_path}")
            continue

        visualized = draw_annotations(image, sample.annotations)

        relative_path = Path(sample.file_name)
        output_path = (
            output_dir / relative_path.relative_to("image_files")
        ).with_suffix(".png")

        output_path.parent.mkdir(parents=True, exist_ok=True)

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
