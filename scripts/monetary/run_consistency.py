"""Classify KIE-unwarp artifacts by monetary consistency and save visualizations."""

import argparse
from collections import Counter
import json
from pathlib import Path
import shutil
import sys

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from src.monetary.consistency import analyze_consistency

ARTIFACTS = REPO_ROOT / "artifacts"
STATUSES = ("success", "failure")
CATEGORIES = ("subtotal", "no_subtotal")
OUTPUT_FILES = ("result.json", "consistency.json", "visualize_full.png")


def save_visualization(directory: Path, spatial_dir: Path, result: dict, output: Path):
    source = spatial_dir / "visualize_full.png"
    if source.is_file():
        shutil.copyfile(source, output)
        return

    # Spatial matching may not have been run for this sample yet.
    import cv2
    from src.spatial.row_candidates import generate_row_candidates
    from src.spatial.visualize import visualize_candidates

    image = cv2.imread(str(directory / "preprocessed.png"))
    if image is None:
        raise ValueError(f"Cannot read preprocessed image: {directory}")
    if image.shape[:2] != (result["image_height"], result["image_width"]):
        raise ValueError("Image dimensions do not match result.json.")
    candidates = generate_row_candidates(result)
    canvas = visualize_candidates(image, result, candidates, max_rank=3)
    if not cv2.imwrite(str(output), canvas):
        raise OSError(f"Cannot save image: {output}")


def save_sample(directory: Path, spatial_root: Path, output_root: Path) -> dict:
    source = directory / "result.json"
    result = json.loads(source.read_text(encoding="utf-8"))
    if result["sample_id"] != int(directory.name):
        raise ValueError("Sample ID does not match directory.")
    analysis = analyze_consistency(result)
    output = output_root / analysis["status"] / analysis["category"] / directory.name
    if output.resolve() == directory.resolve():
        raise ValueError("Output must not overwrite input directory.")
    output.mkdir(parents=True, exist_ok=True)

    # Write the classification marker last, after the image is saved.
    save_visualization(directory, spatial_root / directory.name, result, output / "visualize_full.png")
    shutil.copyfile(source, output / "result.json")
    (output / "consistency.json").write_text(
        json.dumps(analysis, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    # On reruns remove only files produced by this script for the same sample
    # in any previous category, not unrelated user files.
    for status in STATUSES:
        for category in CATEGORIES:
            previous = output_root / status / category / directory.name
            if previous == output or not (previous / "consistency.json").is_file():
                continue
            for name in OUTPUT_FILES:
                (previous / name).unlink(missing_ok=True)
            if not any(previous.iterdir()):
                previous.rmdir()

    return analysis


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kie-unwarp-root", type=Path, default=ARTIFACTS / "kie_unwarp")
    parser.add_argument("--spatial-root", type=Path, default=ARTIFACTS / "spatial")
    parser.add_argument("--output-root", type=Path, default=ARTIFACTS)
    parser.add_argument("--sample-id", type=int, nargs="+")
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()

    kie_root = REPO_ROOT / args.kie_unwarp_root
    spatial_root = REPO_ROOT / args.spatial_root
    output_root = REPO_ROOT / args.output_root
    if not kie_root.is_dir():
        parser.error(f"KIE-unwarp artifacts not found: {kie_root}")
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive.")
    if args.sample_id and any(i < 1 for i in args.sample_id):
        parser.error("--sample-id must be positive.")

    if args.sample_id:
        directories = [kie_root / str(i) for i in dict.fromkeys(args.sample_id)]
    else:
        directories = sorted(
            (p for p in kie_root.iterdir() if p.is_dir() and p.name.isascii()
             and p.name.isdigit() and int(p.name) > 0 and str(int(p.name)) == p.name
             and (p / "result.json").is_file()),
            key=lambda p: int(p.name),
        )
    directories = directories[:args.limit]
    if not directories:
        parser.error("No KIE-unwarp results found.")

    for status in STATUSES:
        for category in CATEGORIES:
            (output_root / status / category).mkdir(parents=True, exist_ok=True)

    counts = Counter()
    execution_errors = []
    for directory in directories:
        try:
            analysis = save_sample(directory, spatial_root, output_root)
            status, category = analysis["status"], analysis["category"]
            counts[(status, category)] += 1
            print(f"[{directory.name}] {status}/{category}", flush=True)
        except Exception as exc:
            execution_errors.append({"sample_id": directory.name, "error": str(exc)})
            print(f"[{directory.name}] {type(exc).__name__}: {exc}", file=sys.stderr)

    summary = {
        "selected": len(directories),
        "success": {category: counts[("success", category)] for category in CATEGORIES},
        "failure": {category: counts[("failure", category)] for category in CATEGORIES},
        "execution_errors": execution_errors,
    }
    (output_root / "monetary_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))
    if execution_errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
