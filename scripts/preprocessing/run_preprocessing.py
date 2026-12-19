import argparse
from pathlib import Path

import cv2
import numpy as np
from paddleocr import DocPreprocessor

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / 'data' / 'wildreceipt' / 'image_files'
OUTPUT = ROOT / 'artifacts' / 'pre_visualize'
EXTENSIONS = {'.jpg', '.jpeg', '.png', '.bmp', '.webp', '.tif', '.tiff'}


def save_image(path: Path, image: np.ndarray) -> None:
    ok, encoded = cv2.imencode('.jpg', image, [cv2.IMWRITE_JPEG_QUALITY, 100])
    if not ok:
        raise RuntimeError(f'Cannot encode {path}')
    encoded.tofile(str(path))


def preprocess(
    pipeline: DocPreprocessor,
    image: np.ndarray,
    *,
    ori: bool,
    warp: bool,
) -> np.ndarray:
    result = next(iter(pipeline.predict(
        input=image.copy(),
        use_doc_orientation_classify=ori,
        use_doc_unwarping=warp,
    )))
    return result['output_img']


def main() -> None:
    parser = argparse.ArgumentParser(description='Visualize document preprocessing.')
    parser.add_argument('--device', default='cpu', help='Paddle device, e.g. cpu or gpu:0')
    parser.add_argument('--data', type=Path, default=DATA, help='Image directory')
    parser.add_argument('--output', type=Path, default=OUTPUT, help='Output directory')
    args = parser.parse_args()

    data = args.data if args.data.is_absolute() else ROOT / args.data
    output = args.output if args.output.is_absolute() else ROOT / args.output
    if not data.is_dir():
        raise FileNotFoundError(data)
    images = sorted(p for p in data.rglob('*') if p.is_file() and p.suffix.lower() in EXTENSIONS)
    if not images:
        raise RuntimeError(f'No images found in {data}')

    pipeline = DocPreprocessor(
        use_doc_orientation_classify=True,
        use_doc_unwarping=True,
        device=args.device,
    )

    for sample_id, path in enumerate(images, start=1):
        folder = output / str(sample_id)
        folder.mkdir(parents=True, exist_ok=True)
        print(f'[{sample_id}/{len(images)}] {path.relative_to(data)}', flush=True)
        original = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
        if original is None:
            print(f'  Cannot read: {path}', flush=True)
            continue
        save_image(folder / f'{sample_id}.jpg', original)
        oriented = preprocess(pipeline, original, ori=True, warp=False)
        save_image(folder / f'{sample_id}_ori.jpg', oriented)

        warped = preprocess(pipeline, original, ori=False, warp=True)
        save_image(folder / f'{sample_id}_warp.jpg', warped)

        # Reuse the oriented image in memory instead of classifying it again.
        oriented_warped = preprocess(pipeline, oriented, ori=False, warp=True)
        save_image(folder / f'{sample_id}_ori_warp.jpg', oriented_warped)


if __name__ == '__main__':
    main()
