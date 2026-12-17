"""Run PaddleOCR on all WildReceipt samples and save numbered visualizations."""
import argparse
import json
import sys
from pathlib import Path
from time import perf_counter

from PIL import Image, ImageDraw, ImageFont, ImageOps

REPO_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_ROOT = REPO_ROOT / "artifacts" / "ocr_run"
sys.path.insert(0, str(REPO_ROOT))

from src.datasets.wildreceipt import WildReceiptDataset, WildReceiptSample
from src.schemas.ocr_result import OCRRegion, OCRResult

OUTPUT_VERSION = 1
GT_COLORS = ("#1d4ed8", "#7e22ce", "#0f766e", "#b45309", "#be185d", "#334155")


def save_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    temporary_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )
    temporary_path.replace(path)


def save_image(image: Image.Image, path: Path) -> None:
    #atomic write
    temporary_path = path.with_suffix(".tmp" + path.suffix)
    if path.suffix == ".jpg": #only apply for ori and ocr, 
        image.save(temporary_path, quality=95, subsampling=0)
    else:
        image.save(temporary_path)#processed image is  applied here for SDMG
    temporary_path.replace(path)


BOX_ID_COLOR = "#2563eb"
CLASS_ID_COLOR = "#dc2626"


def visualize(image: Image.Image, boxes: list) -> Image.Image:
    """Draw polygon outlines and colored labels, ordered left to right."""
    canvas = image.copy()
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default(size=max(8, min(16, canvas.width // 85)))
    line_width = max(1, canvas.width // 500)
    padding = 2
    gap = 4
    badge_gap = 2

    labels = []
    for polygon, badges, color in boxes:
        points = [(round(x), round(y)) for x, y in polygon]
        if len(points) < 3:
            raise ValueError(f"Invalid polygon for box {badges}")
        draw.line(points + [points[0]], fill=color, width=line_width)
        labels.append((points, badges))

    for points, badges in labels:
        measured = []
        for label, color in badges:
            left, top, right, bottom = draw.textbbox((0, 0), label, font=font)
            measured.append((label, color, left, top,
                             right - left + 2 * padding,
                             bottom - top + 2 * padding))
        w = sum(item[4] for item in measured) + badge_gap * (len(measured) - 1)
        h = max(item[5] for item in measured)
        min_x = min(x for x, _ in points)
        min_y = min(y for _, y in points)
        max_y = max(y for _, y in points)
        x = min_x - w - gap
        y = round((min_y + max_y - h) / 2)
        if x < 0:
            x = max(0, min(min_x, canvas.width - w))
            y = min_y - h - gap
        y = max(0, min(y, canvas.height - h))

        for label, color, left, top, bw, bh in measured:
            draw.rectangle((x, y, x + bw - 1, y + h - 1), fill=color)
            draw.text((x + padding - left, y + (h - bh) // 2 + padding - top),
                      label, font=font, fill="white")
            x += bw + badge_gap

    return canvas


def confidence_color(score: float) -> str:
    if score >= 0.95:
        return "#15803d"
    if score >= 0.80:
        return "#b77900"
    return "#dc2626"


def predict_with_processed_image(engine, image_path: Path, original_size: tuple[int, int]):
    '''
        return OCRResult and ndarray of preprocessed image
    '''
    """Use the same raw PaddleOCR output as test_ocr.py, with one model call."""
    start = perf_counter()
    results = list(engine.model.predict(str(image_path)))
    elapsed_time = perf_counter() - start
    if len(results) != 1:
        raise ValueError(f"Expected one OCR result, got {len(results)}")
    raw = results[0]
    # This is the exact document-preprocessed canvas used for rec_polys.
    # PaddleX exposes output_img in BGR (as in the existing test_ocr.py).
    preprocessor = raw.get("doc_preprocessor_res") or {}
    processed = preprocessor.get("output_img")
    if processed is None:
        if raw["model_settings"]["use_doc_preprocessor"]:
            raise ValueError("Missing document preprocessor output")
        import cv2
        processed = cv2.imread(str(image_path))
        if processed is None:
            raise ValueError(f"Cannot read image: {image_path}")
    #preprocessed image
    if processed.ndim != 3 or processed.shape[2] != 3:
        raise ValueError(f"Expected a BGR image, got shape {processed.shape}")
    processed_image = Image.fromarray(processed[:, :, ::-1].copy()).convert("RGB")
    #convert to RGB
    regions = [
        OCRRegion(
            region_id=index,
            text=text,
            polygon=[(float(x), float(y)) for x, y in polygon],
            confidence=float(score),
        )
        for index, (text, score, polygon) in enumerate(
            zip(raw["rec_texts"], raw["rec_scores"], raw["rec_polys"], strict=True),
            #iterate until shortest iterator finishes
            start=1,
        )
    ]
    result = OCRResult(
        image_path=str(image_path),
        image_width=original_size[0],
        image_height=original_size[1],
        regions=regions,
        elapsed_time=elapsed_time,
    )
    return result, processed_image


def output_paths(index: int, output_root: Path = OUTPUT_ROOT) -> dict[str, Path]:
    directory = output_root / str(index)
    return {
        "ori_image": directory / f"{index}_ori.jpg",
        "ocr_image": directory / f"{index}_ocr.jpg",
        "ori_text": directory / f"{index}_ori.json",
        "ocr_text": directory / f"{index}_ocr.json",
        "processed_image": directory / f"{index}_processed.png",
        "full": directory / "ocr_run.json",
    }


def is_complete(paths: dict[str, Path], split: str, sample: WildReceiptSample, index: int, preprocessing: dict) -> bool:
    if not all(path.is_file() and path.stat().st_size > 0 for path in paths.values()):
        return False
    try:
        cached = json.loads(paths["full"].read_text(encoding="utf-8"))
        return (
            cached["output_version"] == OUTPUT_VERSION
            and cached.get("preprocessing", dict.fromkeys(preprocessing, True)) == preprocessing
            and cached["sample_id"] == index
            and cached["split"] == split
            and cached["file_name"] == sample.file_name
            and isinstance(cached["regions"], list)
        )
    except (OSError, ValueError, KeyError, TypeError):
        return False


def run_sample(engine, sample: WildReceiptSample, split: str, index: int, paths: dict[str, Path], preprocessing: dict):
    paths["full"].parent.mkdir(parents=True, exist_ok=True)
    # The full JSON is the completion marker. An interrupted run is retried.
    paths["full"].unlink(missing_ok=True) #delete file in path despite FileNotFoundError
    with Image.open(sample.image_path) as image:
        original = ImageOps.exif_transpose(image).convert("RGB")
    '''
    sample:
    class WildReceiptSample:
        image_path : Path
        file_name : str
        width: int 
        height: int
        annotations: list[WildReceiptAnnotation]
    '''
    if original.size != (sample.width, sample.height):
        raise ValueError(
            f"Image size {original.size} differs from annotation size "
            f"{(sample.width, sample.height)}"
        )

    # Inference uses the original image file only, never ground truth.
    result, processed = predict_with_processed_image(engine, sample.image_path, original.size)
    #result is OCRResult and processed is ndarray of preprocessed image
    ori_text = {}
    gt_boxes = []
    #sample: WildReceiptSample
    for box_id, annotation in enumerate(sample.annotations, start=1):
        ori_text[str(box_id)] = annotation.text
        gt_boxes.append((
            annotation.polygon, #list[tuple[float,float]]
            [(str(annotation.label), CLASS_ID_COLOR), (str(box_id), BOX_ID_COLOR)],
            GT_COLORS[annotation.label % len(GT_COLORS)],
        ))

    ocr_text = {}
    ocr_boxes = []
    for region in result.regions:
        ocr_text[str(region.region_id)] = region.text
        ocr_boxes.append((
            region.polygon,
            [(str(region.region_id), BOX_ID_COLOR)],
            confidence_color(region.confidence),
        ))

    save_image(visualize(original, gt_boxes), paths["ori_image"])
    save_image(visualize(processed, ocr_boxes), paths["ocr_image"])
    # Clean image for visual feature extraction in SDMG-R, not the annotated JPG.
    save_image(processed, paths["processed_image"])
    save_json(paths["ori_text"], ori_text)
    save_json(paths["ocr_text"], ocr_text)
    #resykt: OCRResult
    payload = result.to_dict()
    payload.update(
        output_version=OUTPUT_VERSION,
        preprocessing=preprocessing,
        sample_id=index,
        split=split,
        file_name=sample.file_name,
        num_regions=result.num_regions,
        polygon_coordinate_space="OCR preprocessed image; original mapping not verified",
        processed_image_path=paths["processed_image"].relative_to(REPO_ROOT).as_posix(),
        processed_image_width=processed.width,
        processed_image_height=processed.height,
    )
    # OCRResult.to_dict() retains the full polygon and confidence. The bbox
    # property is not serialized by dataclasses.asdict, so add it explicitly.
    for region, record in zip(result.regions, payload["regions"], strict=True):
        record["bbox"] = list(region.bbox)
    save_json(paths["full"], payload)
    return result #OCRResult


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--limit", type=int, default=None, help="Limit the combined train + test list")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--doc-orientation", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--unwarp", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--textline-orientation", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_ROOT)
    args = parser.parse_args()
    output_root = REPO_ROOT / args.output_dir
    artifacts_root = REPO_ROOT / "artifacts"
    if (not output_root.is_relative_to(artifacts_root)
            or ".." in output_root.parts
            or not output_root.resolve().is_relative_to(artifacts_root.resolve())):
        parser.error("--output-dir must be inside artifacts/")
    preprocessing = {
        "use_doc_orientation_classify": args.doc_orientation,
        "use_doc_unwarping": args.unwarp,
        "use_textline_orientation": args.textline_orientation,
    }
    if args.limit is not None and args.limit <= 0:
        parser.error("--limit must be positive")

    # Stable IDs: manifest order in train.txt, then manifest order in test.txt.
    samples = [
        (split, sample)
        for split in ("train", "test")
        for sample in WildReceiptDataset(split=split, validate_images=False)
    ][:args.limit] #[("train"/"test", WildReceiptSample),.....] 
    output_root.mkdir(parents=True, exist_ok=True)
    succeeded = skipped = 0
    errors = []
    engine = None

    for index, (split, sample) in enumerate(samples, start=1):
        paths = output_paths(index, output_root)
        '''
        {
            "ori_image": directory / f"{index}_ori.jpg",
            "ocr_image": directory / f"{index}_ocr.jpg",
            "ori_text": directory / f"{index}_ori.json",
            "ocr_text": directory / f"{index}_ocr.json",
            "processed_image": directory / f"{index}_processed.png",
            "full": directory / "ocr_run.json",
        }
        '''
        print(f"[{index}/{len(samples)}] [{split}] {sample.file_name}", flush=True)
        #1 train image_001.jpg
        try:
            if not args.overwrite and is_complete(paths, split, sample, index, preprocessing):
                skipped += 1
                print("  Skipped: all outputs already exist")
                continue
            if engine is None:
                from src.ocr.paddle_ocr import PaddleOCREngine
                engine = PaddleOCREngine(device=args.device, **preprocessing)
            result = run_sample(engine, sample, split, index, paths, preprocessing)
            succeeded += 1
            print(f"  Regions: {result.num_regions} | Inference: {result.elapsed_time:.3f}s")
        except Exception as exc:
            error = {
                "sample_id": index,
                "split": split,
                "file_name": sample.file_name,
                "error": f"{type(exc).__name__}: {exc}",
            }
            errors.append(error)
            print(f"  ERROR: {error['error']}", file=sys.stderr)
            if engine is None:
                # A model initialization failure is not a sample-specific error.
                break

    summary = {
        "splits": ["train", "test"],
        "device": args.device,
        "preprocessing": preprocessing,
        "requested": len(samples),
        "succeeded": succeeded,
        "skipped": skipped,
        "failed": len(errors),
        "not_attempted": len(samples) - succeeded - skipped - len(errors),
        "errors": errors,
    }
    save_json(output_root / "summary.json", summary)
    print(f"Completed: {succeeded} new, {skipped} skipped, {len(errors)} failed")
    print(f"Artifacts: {output_root}")
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
