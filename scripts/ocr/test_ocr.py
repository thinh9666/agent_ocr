import argparse
import json
import random
import sys
from datetime import datetime
from pathlib import Path
from shutil import copy2
from time import perf_counter

from PIL import Image, ImageDraw, ImageFont

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = REPO_ROOT / 'data'
IMAGE_ROOT = DATA_ROOT / 'wildreceipt' / 'image_files'
ARTIFACTS_ROOT = REPO_ROOT / 'artifacts'
IMAGE_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff', '.webp'}


def select_random_images(root: Path, count: int, seed: int | None = None) -> list[Path]:
    images = sorted(p for p in root.rglob('*') if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)
    if not 1 <= count <= len(images):
        raise ValueError(f'Requested {count} images; found {len(images)} in {root}')
    return random.Random(seed).sample(images, count)


def predict_with_visualization(engine, image_path: Path, visualization_path: Path):
    # Test-only adapter: use the raw result once, without changing the engine.
    from src.schemas.ocr_result import OCRRegion, OCRResult

    with Image.open(image_path) as image:
        image_width, image_height = image.size
    start = perf_counter()
    results = list(engine.model.predict(str(image_path)))
    elapsed_time = perf_counter() - start
    if len(results) != 1:
        raise ValueError('Expected one OCR result per image')
    raw = results[0]
    regions = [OCRRegion(region_id=i, text=text, confidence=float(score),
                         polygon=[(float(x), float(y)) for x, y in polygon])
               for i, (text, score, polygon) in enumerate(zip(
                   raw['rec_texts'], raw['rec_scores'], raw['rec_polys'], strict=True))]
    # Detection polygons refer to the document-preprocessed image.
    # PaddleX output_img is a BGR ndarray.
    processed = results[0]['doc_preprocessor_res']['output_img']
    canvas = Image.fromarray(processed[:, :, ::-1].copy()).convert('RGB')
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default(size=max(10, min(24, canvas.width // 55)))
    line_width = max(1, canvas.width // 450)
    for region in regions:
        points = [(round(x), round(y)) for x, y in region.polygon]
        if not points:
            continue
        score = region.confidence
        color = '#15803d' if score >= 0.95 else '#b77900' if score >= 0.80 else '#dc2626'
        draw.line(points + [points[0]], fill=color, width=line_width)
        label = f'{score:.4f}'
        left, top, right, bottom = draw.textbbox((0, 0), label, font=font)
        w, h = right - left + 4, bottom - top + 4
        x = max(0, min(min(x for x, _ in points), canvas.width - w))
        y = max(0, min(min(y for _, y in points) - h, canvas.height - h))
        draw.rectangle((x, y, x + w, y + h), fill=color)
        draw.text((x + 2 - left, y + 2 - top), label, font=font, fill='white')
    path = visualization_path
    path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(path)
    return OCRResult(image_path=str(image_path), image_width=image_width,
                     image_height=image_height, regions=regions, elapsed_time=elapsed_time)


def main() -> None:
    parser = argparse.ArgumentParser(description='Test OCR on one or more receipts.')
    parser.add_argument('image', nargs='?', type=Path, help='Image path relative to data/ or absolute')
    parser.add_argument('--count', '-n', type=int, default=None)
    parser.add_argument('--seed', type=int)
    parser.add_argument('--device', default='cpu')
    args = parser.parse_args()
    if args.image is not None:
        if args.count not in (None, 1):
            parser.error('--count must be 1 when specifying an image')
        image = (DATA_ROOT / args.image).resolve()
        if not image.is_file():
            parser.error(f'Image not found: {image}')
        images = [image]
    else:
        try:
            images = select_random_images(IMAGE_ROOT, args.count if args.count is not None else 5, args.seed)
        except ValueError as exc:
            parser.error(str(exc))

    sys.path.insert(0, str(REPO_ROOT))
    from src.ocr.paddle_ocr import PaddleOCREngine

    engine = PaddleOCREngine(device=args.device)
    run_dir = ARTIFACTS_ROOT / 'ocr_test' / datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    run_dir.mkdir(parents=True, exist_ok=False)
    records = []
    for index, image in enumerate(images, 1):
        output_dir = run_dir / f'{index:04d}_{image.stem}'
        output_dir.mkdir()
        record = {'image_path': str(image), 'output_dir': output_dir.name}
        print(f'[{index}/{len(images)}] {image}', flush=True)
        try:
            copy2(image, output_dir / f'original{image.suffix}')
            result = predict_with_visualization(engine, image, output_dir / 'ocr_visualization.png')
            payload = result.to_dict()
            payload['num_regions'] = result.num_regions
            payload['polygon_coordinate_space'] = 'OCR preprocessed image; original mapping not verified'
            (output_dir / 'ocr_result.json').write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding='utf-8')
            record.update(status='ok', num_regions=result.num_regions, elapsed_time=result.elapsed_time)
            print(f'  Regions: {result.num_regions} | Inference: {result.elapsed_time:.3f}s')
            for region in result.regions:
                print(f'  [{region.region_id}] {region.confidence:.4f} | {region.text}')
        except Exception as exc:
            record.update(status='error', error=f'{type(exc).__name__}: {exc}')
            print(f'  ERROR: {record["error"]}', file=sys.stderr)
        records.append(record)
    succeeded = sum(r['status'] == 'ok' for r in records)
    summary = {'requested': len(images), 'succeeded': succeeded, 'failed': len(images)-succeeded,
               'device': args.device, 'seed': args.seed, 'images': records}
    (run_dir / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    print(f'Completed {succeeded}/{len(images)} | Artifacts: {run_dir}')
    if succeeded != len(images):
        raise SystemExit(1)


if __name__ == '__main__':
    main()
