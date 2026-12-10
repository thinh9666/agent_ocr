"""Run PaddleOCR on a WildReceipt split and cache predictions."""
import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_ROOT = REPO_ROOT / "artifacts" / "ocr" / "paddleocr"
sys.path.insert(0, str(REPO_ROOT))

from src.datasets.wildreceipt import WildReceiptDataset


def save_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    temporary_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )
    temporary_path.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=["train", "test"], default="train")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if args.limit is not None and args.limit <= 0:
        parser.error("--limit must be positive")

    dataset = WildReceiptDataset(split=args.split, validate_images=False)
    samples = dataset.samples[:args.limit]
    output_dir = OUTPUT_ROOT / args.split
    succeeded = skipped = 0
    errors = []
    engine = None

    for index, sample in enumerate(samples, start=1):
        relative_path = sample.image_path.relative_to(dataset.root / "image_files")
        output_path = output_dir / relative_path.with_suffix(relative_path.suffix + ".json")
        print(f"[{index}/{len(samples)}] {sample.file_name}", flush=True)

        if output_path.is_file() and not args.overwrite:
            try:
                cached = json.loads(output_path.read_text(encoding="utf-8"))
                if cached["file_name"] == sample.file_name and isinstance(cached["regions"], list):
                    skipped += 1
                    print("  Skipped: prediction already exists")
                    continue
            except (OSError, ValueError, KeyError, TypeError):
                pass

        if engine is None:
            from src.ocr.paddle_ocr import PaddleOCREngine
            engine = PaddleOCREngine(device=args.device)

        try:
            result = engine.predict(sample.image_path)
            payload = result.to_dict()
            payload["file_name"] = sample.file_name
            payload["num_regions"] = result.num_regions
            payload["polygon_coordinate_space"] = (
                "OCR preprocessed image; original mapping not verified"
            )
            save_json(output_path, payload)
            succeeded += 1
            print(f"  Regions: {result.num_regions} | Inference: {result.elapsed_time:.3f}s")
        except Exception as exc:
            error = {"file_name": sample.file_name, "error": f"{type(exc).__name__}: {exc}"}
            errors.append(error)
            print(f"  ERROR: {error['error']}", file=sys.stderr)

    summary = {
        "split": args.split,
        "device": args.device,
        "requested": len(samples),
        "succeeded": succeeded,
        "skipped": skipped,
        "failed": len(errors),
        "errors": errors,
    }
    save_json(output_dir / "summary.json", summary)
    print(f"Completed: {succeeded} new, {skipped} skipped, {len(errors)} failed")
    print(f"Artifacts: {output_dir}")
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
