"""Extract receipt metadata, products and monetary fields from validated receipts."""

import json
import shutil
import sys
from pathlib import Path
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.extraction.receipt_currency import extract_currency
from src.extraction.receipt_metadata import extract_metadata
from src.extraction.receipt_monetary import extract_monetary
from src.extraction.receipt_products import extract_products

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
        issues = []
        try:
            products = extract_products(result, issues=issues)
        except ValueError as exc:
            # Show count mismatches without losing the remaining samples.
            # Unexpected errors still stop the run rather than being hidden.
            if not str(exc).startswith("Product count mismatch:"):
                raise
            products = None
            issues.append({
                "sample_id": result.get("sample_id", sample.name),
                "code": "product_count_mismatch",
                "detail": str(exc),
            })

        monetary = extract_monetary(result, issues=issues)
        currency = extract_currency(result, issues=issues)
        extracted = {**metadata, "currency": currency, "product": products, **monetary}
        prepared.append((sample.name, visualization, originals[0], extracted, issues))

    # Build the new output separately so a failed copy does not overwrite
    # the previous extraction results.
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    staging = OUTPUT.with_name(f"extraction_tmp_{uuid4().hex[:8]}")
    staging.mkdir()

    counts = {
        "phone": 0,
        "date": 0,
        "time": 0,
        "currency": 0,
        "subtotal": 0,
        "tip": 0,
        "total": 0,
    }
    receipts_with_tax = 0
    fully_parsed_tax_receipts = 0
    resolved_tax_types = 0
    product_count = 0
    product_fields = {
        "product_name": 0,
        "product_quantity": 0,
        "product_price": 0,
    }
    receipts_with_issues = 0
    failed_product_extraction = 0
    backup = None

    try:
        for sample_id, visualization, original, extracted, issues in prepared:
            dest = staging / sample_id
            dest.mkdir()

            shutil.copy2(visualization, dest / "visualization.png")
            shutil.copy2(original, dest / original.name)

            (dest / "result.json").write_text(
                json.dumps(extracted, ensure_ascii=False, indent=4, allow_nan=False) + "\n",
                encoding="utf-8",
            )

            for field in counts:
                counts[field] += extracted[field] is not None

            tax_values = extracted["tax"]
            if tax_values:
                receipts_with_tax += 1
                fully_parsed_tax_receipts += all(value is not None for value in tax_values)
            resolved_tax_types += extracted["tax_type"] is not None

            if issues:
                receipts_with_issues += 1
                (dest / "issues.json").write_text(
                    json.dumps(issues, ensure_ascii=False, indent=4, allow_nan=False) + "\n",
                    encoding="utf-8",
                )

            products = extracted["product"]
            if products is None:
                failed_product_extraction += 1
                continue

            product_count += len(products)
            for product in products:
                for field in product_fields:
                    product_fields[field] += product[field] is not None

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
    print(f"Tax parsed (receipts with tax): {fully_parsed_tax_receipts}/{receipts_with_tax}")
    print(f"Tax type resolved: {resolved_tax_types}/{receipts_with_tax}")
    print(f"Product rows: {product_count}")
    for field, count in product_fields.items():
        print(f"{field}: {count}/{product_count}")
    print(f"Receipts with issues: {receipts_with_issues}/{len(samples)}")
    print(f"Product count mismatches: {failed_product_extraction}")
    print(f"Output: {OUTPUT}")


if __name__ == "__main__":
    main()
