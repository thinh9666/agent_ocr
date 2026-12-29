import json
import shutil
import sys
from collections import Counter
from pathlib import Path
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.validation import count
from src.validation.overlap import validate_overlap
from src.validation.spatial_matching import validate_spatial


SOURCE = ROOT / "artifacts" / "kie_unwarp"
OUTPUT = ROOT / "artifacts" / "count"
DATA_ROOT = (ROOT / "data" / "wildreceipt").resolve()

FILES = ("result.json", "visualization.png")


def original_image(sample_id: int) -> Path:
    result = SOURCE / str(sample_id) / "result.json"
    data = json.loads(result.read_text(encoding="utf-8-sig"))

    file_name = data["file_name"]
    image = (DATA_ROOT / file_name).resolve()

    if not image.is_relative_to(DATA_ROOT):
        raise ValueError(
            f"Invalid image path for sample {sample_id}: {file_name}"
        )

    return image


def label_counts(sample_id: int) -> Counter:
    path = SOURCE / str(sample_id) / "result.json"
    data = json.loads(path.read_text(encoding="utf-8-sig"))

    return Counter(
        node["label_id"]
        for node in data["closedset"]["nodes"]
    )


def fallback_count(ids: list[int]) -> list[int]:
    passed = []

    for sample_id in ids:
        counts = label_counts(sample_id)

        if counts[11] == counts[15] and counts[13] in (0, counts[11]):
            passed.append(sample_id)

    return passed


def main() -> None:
    ids = sorted(
        int(p.name)
        for p in SOURCE.iterdir()
        if p.is_dir() and p.name.isdecimal()
    )

    if not ids:
        raise FileNotFoundError(
            f"No numbered sample folders in {SOURCE}"
        )

    missing = [
        SOURCE / str(i) / name
        for i in ids
        for name in FILES
        if not (SOURCE / str(i) / name).is_file()
    ]

    if missing:
        examples = "\n".join(str(path) for path in missing[:5])

        raise FileNotFoundError(
            f"Missing {len(missing)} files.\n{examples}"
        )

    # Kiểm tra ảnh gốc
    originals = {i: original_image(i) for i in ids}

    for image in originals.values():
        if not image.is_file():
            raise FileNotFoundError(
                f"Missing raw WildReceipt image: {image}"
            )

    # Count validation
    validate_count = getattr(count, "validate_count", fallback_count)

    passed = validate_count(ids)
    failed = set(ids) - set(passed)

    # Spatial validation
    empty = {
        i for i in passed
        if label_counts(i)[11] == 0
    }

    spatial_ids = [
        i for i in passed
        if i not in empty
    ]

    spatial = empty | set(validate_spatial(spatial_ids))

    # Only check overlap for samples that passed spatial validation.
    overlap = set(validate_overlap(sorted(spatial)))

    # Phân loại kết quả
    groups = {
        "failure_count": failed,
        "success_count/success_spatial/success_overlap": overlap,
        "success_count/success_spatial/failure_overlap": spatial - overlap,
        "success_count/failure_spatial": set(passed) - spatial,
    }

    # Backup kết quả cũ
    if OUTPUT.exists():
        backup = OUTPUT.with_name(
            f"count_backup_{uuid4().hex[:8]}"
        )

        OUTPUT.rename(backup)
        print(f"Previous output saved in {backup}")

    # Copy JSON, visualization và ảnh gốc
    for name, members in groups.items():
        folder = OUTPUT / name
        folder.mkdir(parents=True)

        for sample_id in sorted(members):
            dest = folder / str(sample_id)
            dest.mkdir()

            for filename in FILES:
                shutil.copy2(
                    SOURCE / str(sample_id) / filename,
                    dest,
                )

            image = originals[sample_id]

            shutil.copy2(
                image,
                dest / f"original{image.suffix}",
            )

    # Thống kê
    print(f"Total: {len(ids)}")
    print(f"success_count: {len(passed)}")
    print(f"success_spatial: {len(spatial)}")

    for name, members in groups.items():
        print(f"{name}: {len(members)}")


if __name__ == "__main__":
    main()
