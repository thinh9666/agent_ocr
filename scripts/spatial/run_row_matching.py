"""Run row matching on paired KIE and KIE-unwarp artifacts."""

import argparse
import json
import sys
from math import isfinite
from pathlib import Path

import cv2

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from src.spatial.row_matching import DEFAULT_THRESHOLD, match_rows
from src.spatial.visualize import visualize_connections
from src.spatial.row_candidates import (
    DEFAULT_TOP_K, DEFAULT_CANDIDATE_THRESHOLD, DEFAULT_MAX_OVERLAP_RATIO,
    generate_row_candidates,
)

KIE_ROOT = REPO_ROOT / "artifacts" / "kie"
KIE_UNWARP_ROOT = REPO_ROOT / "artifacts" / "kie_unwarp"
OUTPUT_ROOT = REPO_ROOT / "artifacts" / "spatial"


def process_sample(directory: Path, threshold: float):
    sample_id = int(directory.name)
    result_path = directory / "result.json"
    image_path = directory / "preprocessed.png"

    result = json.loads(result_path.read_text(encoding="utf-8"))
    if result["sample_id"] != sample_id:
        raise ValueError("KIE sample ID does not match its directory.")

    # Use each variant's own image, in the OCR polygon coordinate system.
    image = cv2.imread(str(image_path))
    if image is None:
        raise ValueError(f"Cannot read image: {image_path}")

    height, width = image.shape[:2]
    if (width, height) != (result["image_width"], result["image_height"]):
        raise ValueError(f"Image dimensions do not match KIE metadata: {image_path}")

    connections = match_rows(result, threshold)
    visualized = visualize_connections(image, result, connections)
    return result, connections, visualized


def save_result(output: Path, connections: dict, visualized, suffix: str = "") -> None:
    image_output = output / f"visualization{suffix}.png"
    json_output = output / f"connections{suffix}.json"

    if not cv2.imwrite(str(image_output), visualized):
        raise OSError(f"Cannot save image: {image_output}")

    json_output.write_text(
        json.dumps(connections, ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )

    num_connections = sum(len(group["connections"]) for group in connections["groups"])
    print(
        f"[{connections['sample_id']}{suffix}] {len(connections['groups'])} groups, "
        f"{num_connections} connections | Saved {output}",
        flush=True,
    )


def save_sample_pair(
    sample_id: int,
    kie_root: Path,
    kie_unwarp_root: Path,
    output_root: Path,
    threshold: float,
    candidate_threshold: float = DEFAULT_CANDIDATE_THRESHOLD,
    top_k: int = DEFAULT_TOP_K,
    max_overlap_ratio: float = DEFAULT_MAX_OVERLAP_RATIO,
) -> None:
    directory = kie_root / str(sample_id)
    unwarp_directory = kie_unwarp_root / str(sample_id)
    output = output_root / str(sample_id)

    if output.resolve() in (directory.resolve(), unwarp_directory.resolve()):
        raise ValueError("Output directory must differ from both KIE input directories.")

    result, connections, visualized = process_sample(directory, threshold)
    unwarp_result, connections_unwarp, visualized_unwarp = process_sample(
        unwarp_directory, threshold
    )

    # Never compare different receipts just because their sample IDs match.
    if (result["file_name"], result["split"]) != (
        unwarp_result["file_name"], unwarp_result["split"]
    ):
        raise ValueError("KIE and KIE-unwarp sample IDs refer to different receipts.")

    candidates = generate_row_candidates(result, candidate_threshold, top_k, max_overlap_ratio)
    candidates_unwarp = generate_row_candidates(unwarp_result, candidate_threshold, top_k, max_overlap_ratio)

    output.mkdir(parents=True, exist_ok=True)
    save_result(output, connections, visualized)
    save_result(output, connections_unwarp, visualized_unwarp, suffix="_unwarp")
    for name, payload in (("candidates.json", candidates), ("candidates_unwarp.json", candidates_unwarp)):
        (output / name).write_text(
            json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False),
            encoding="utf-8",
        )


def sample_ids(root: Path) -> set[int]:
    return {
        int(path.name) for path in root.iterdir()
        if path.is_dir()
        and path.name.isascii()
        and path.name.isdigit()
        and int(path.name) > 0
        and str(int(path.name)) == path.name
        and (path / "result.json").is_file()
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kie-root", type=Path, default=KIE_ROOT)
    parser.add_argument("--kie-unwarp-root", type=Path, default=KIE_UNWARP_ROOT)
    parser.add_argument("--output-root", type=Path, default=OUTPUT_ROOT)
    parser.add_argument("--sample-id", type=int, nargs="+")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD)
    parser.add_argument("--candidate-threshold", type=float, default=DEFAULT_CANDIDATE_THRESHOLD)
    parser.add_argument("--top-k", type=int, default=DEFAULT_TOP_K)
    parser.add_argument("--max-overlap-ratio", type=float, default=DEFAULT_MAX_OVERLAP_RATIO)
    args = parser.parse_args()

    kie_root = REPO_ROOT / args.kie_root
    kie_unwarp_root = REPO_ROOT / args.kie_unwarp_root
    output_root = REPO_ROOT / args.output_root

    if not isfinite(args.threshold) or args.threshold < 0:
        parser.error("--threshold must be finite and non-negative.")
    if not isfinite(args.candidate_threshold) or args.candidate_threshold < 0:
        parser.error("--candidate-threshold must be finite and non-negative.")
    if args.top_k < 1:
        parser.error("--top-k must be positive.")
    if not isfinite(args.max_overlap_ratio) or not 0 <= args.max_overlap_ratio <= 1:
        parser.error("--max-overlap-ratio must be between 0 and 1.")
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive.")
    if args.sample_id and any(i < 1 for i in args.sample_id):
        parser.error("--sample-id must be positive.")
    if not kie_root.is_dir():
        parser.error(f"KIE artifacts not found: {kie_root}")
    if not kie_unwarp_root.is_dir():
        parser.error(f"KIE-unwarp artifacts not found: {kie_unwarp_root}")

    if args.sample_id:
        selected_ids = list(dict.fromkeys(args.sample_id))
    else:
        # Include both sets so missing counterparts are reported explicitly.
        selected_ids = sorted(sample_ids(kie_root) | sample_ids(kie_unwarp_root))

    selected_ids = selected_ids[:args.limit]
    if not selected_ids:
        parser.error("No KIE samples found.")

    failed = 0
    for sample_id in selected_ids:
        try:
            save_sample_pair(
                sample_id, kie_root, kie_unwarp_root, output_root, args.threshold,
                args.candidate_threshold, args.top_k, args.max_overlap_ratio,
            )
        except Exception as exc:
            failed += 1
            print(f"[{sample_id}] {type(exc).__name__}: {exc}", file=sys.stderr)

    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
