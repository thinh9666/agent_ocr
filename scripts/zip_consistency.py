import argparse
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED


ROOT_DIR = Path(__file__).resolve().parents[1]
ARTIFACTS_DIR = ROOT_DIR / "artifacts"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("status", choices=["success", "failure"])
    args = parser.parse_args()

    source_dir = ARTIFACTS_DIR / args.status
    output_path = ARTIFACTS_DIR / f"{args.status}_consistency.zip"

    if not source_dir.is_dir():
        parser.error(f"Directory not found: {source_dir}")

    files = sorted(source_dir.rglob("consistency.json"))

    if not files:
        print("No consistency.json files found.")
        return

    with ZipFile(output_path, "w", ZIP_DEFLATED) as archive:
        for file in files:
            archive.write(
                file,
                arcname=file.relative_to(source_dir)
            )

    print(f"Total files: {len(files)}")
    print(f"Saved to: {output_path}")


if __name__ == "__main__":
    main()