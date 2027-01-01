"""Extract phone, date and time from receipts that passed monetary validation."""

import json
import shutil
import sys
from pathlib import Path
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.extraction.receipt_metadata import extract_metadata

SOURCE = (
    ROOT / "artifacts" / "count" / "success_count"
    / "success_spatial" / "success_overlap" / "success_momentary"
)
OUTPUT = ROOT / "artifacts" / "extraction"


def main() -> None:
    if not SOURCE.is_dir():
        raise FileNotFoundError(f"Missing source folder: {SOURCE}")

    samples = sorted(
        (p for p in SOURCE.iterdir() if p.is_dir() and p.name.isdecimal()),
        key=lambda p: int(p.name),
    )

    if not samples:
        raise FileNotFoundError(f"No numbered sample folders in {SOURCE}")

    # Validate all inputs before creating the output.
    prepared = []
    for sample in samples:
        result_path = sample / "result.json"
        visualization = sample / "visualization.png"
        originals = [p for p in sample.glob("original.*") if p.is_file()]

        if not result_path.is_file():
            raise FileNotFoundError(result_path)
        if not visualization.is_file():
            raise FileNotFoundError(visualization)
        if len(originals) != 1:
            raise ValueError(f"Expected exactly one original image in {sample}")

        result = json.loads(result_path.read_text(encoding="utf-8-sig"))
        metadata = extract_metadata(result)
        prepared.append((sample.name, visualization, originals[0], metadata))

    # Build the new output separately so a failed copy does not overwrite
    # the previous extraction results.
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    staging = OUTPUT.with_name(f"extraction_tmp_{uuid4().hex[:8]}")
    staging.mkdir()

    counts = {"phone": 0, "date": 0, "time": 0}
    backup = None

    try:
        for sample_id, visualization, original, metadata in prepared:
            dest = staging / sample_id
            dest.mkdir()

            shutil.copy2(visualization, dest / "visualization.png")
            shutil.copy2(original, dest / original.name)

            (dest / "result.json").write_text(
                json.dumps(metadata, ensure_ascii=False, indent=4) + "\n",
                encoding="utf-8",
            )

            for field in counts:
                counts[field] += metadata[field] is not None

        if OUTPUT.exists():
            backup = OUTPUT.with_name(f"extraction_backup_{uuid4().hex[:8]}")
            OUTPUT.rename(backup)

        try:
            staging.rename(OUTPUT)
        except OSError:
            if backup is not None and not OUTPUT.exists():
                backup.rename(OUTPUT)
            raise
    finally:
        if staging.exists():
            shutil.rmtree(staging)

    if backup is not None:
        print(f"Previous output saved in {backup}")

    print(f"Total: {len(samples)}")
    for field, count in counts.items():
        print(f"{field}: {count}/{len(samples)}")
    print(f"Output: {OUTPUT}")


if __name__ == "__main__":
    main()
