import argparse
import os
import shutil
import tempfile
import zipfile
from pathlib import Path

from PIL import Image


BASE_DIR = Path(__file__).resolve().parent
IMAGE_SIZE = (256, 256)
CLASS_ARCHIVES = (
    ("Ripen", "ripen_zip"),
    ("Unripen", "unripen_zip"),
    ("Defective", "defective_zip"),
)


def convert_archive(archive_path, class_dir):
    with zipfile.ZipFile(archive_path) as archive:
        entries = sorted(
            (entry for entry in archive.infolist() if not entry.is_dir()),
            key=lambda entry: entry.filename.lower(),
        )
        if not entries:
            raise ValueError(f"No images found in archive: {archive_path}")

        for index, entry in enumerate(entries, start=1):
            if Path(entry.filename).suffix.lower() not in {".jpg", ".jpeg", ".png", ".webp", ".bmp"}:
                raise ValueError(f"Unsupported file in dataset archive: {entry.filename}")

            with archive.open(entry) as source, Image.open(source) as image:
                if image.format == "JPEG":
                    image.draft("RGB", IMAGE_SIZE)
                image = image.convert("RGB")
                image = image.resize(IMAGE_SIZE, Image.Resampling.LANCZOS)
                image.save(class_dir / f"{index:04d}.jpg", format="JPEG", quality=92)

    return len(entries)


def prepare_dataset(args):
    output_dir = Path(args.output_dir)
    if not output_dir.is_absolute():
        output_dir = BASE_DIR / output_dir
    output_dir = output_dir.resolve()
    if output_dir.exists():
        raise FileExistsError(f"Output directory already exists: {output_dir}")
    output_dir.parent.mkdir(parents=True, exist_ok=True)

    staging_dir = Path(tempfile.mkdtemp(prefix=".dataset_uploaded_", dir=output_dir.parent))
    try:
        totals = {}
        for class_name, argument_name in CLASS_ARCHIVES:
            class_dir = staging_dir / class_name
            class_dir.mkdir()
            archive_path = getattr(args, argument_name)
            totals[class_name] = convert_archive(archive_path, class_dir)

        os.replace(staging_dir, output_dir)
    except Exception:
        shutil.rmtree(staging_dir)
        raise

    print(f"Prepared dataset at: {output_dir}")
    for class_name, count in totals.items():
        print(f"  {class_name}: {count} images")


def main():
    parser = argparse.ArgumentParser(
        description="Build the training folder from the three supplied papaya ZIP datasets."
    )
    parser.add_argument("--ripen-zip", required=True)
    parser.add_argument("--unripen-zip", required=True)
    parser.add_argument("--defective-zip", required=True)
    parser.add_argument("--output-dir", default="dataset_uploaded")
    prepare_dataset(parser.parse_args())


if __name__ == "__main__":
    main()
