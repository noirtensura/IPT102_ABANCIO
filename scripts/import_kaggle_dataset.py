"""Import and structure the Kaggle `moonfallidk/bug-bite-images` dataset into `dataset/`.

- Maps Kaggle's 8 folders (`ants`, `bed_bugs`, `chiggers`, `fleas`, `mosquitos`,
  `no_bites`, `spiders`, `ticks`) into BiteLens canonical class folders.
- Handles valid extensionless JPEG files while ignoring `.comments/*.xml` metadata.
- Deduplicates exact binary duplicates (MD5) to guarantee zero train/val/test leakage.
- Preserves Kaggle's official held-out testing split (+ skin_of_color_testing) as `test/`,
  and stratifies unique Kaggle `training/` photos 85% `train/` / 15% `val/`.
- Also saves clean normalized copies in `dataset/raw/<class>/` and updates
  `dataset/metadata.csv` and `dataset/dataset_info.json`.
"""

from __future__ import annotations

import csv
import hashlib
import json
import random
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Tuple

from PIL import Image, ImageOps

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from ml.knowledge_base import CLASSES

KAGGLE_TO_CANONICAL: Dict[str, str] = {
    "mosquitos": "mosquito_bite",
    "fleas": "flea_bite",
    "bed_bugs": "bed_bug_bite",
    "ticks": "tick_bite",
    "ants": "ant_bite",
    "chiggers": "chigger_bite",
    "spiders": "spider_bite",
    "no_bites": "healthy_skin",
}


def _load_clean_rgb(path: Path, max_side: int = 384) -> Tuple[Image.Image, Tuple[int, int]]:
    """Open image, apply EXIF rotation, convert to RGB, and cap overly huge dimensions."""
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im).convert("RGB")
        orig_size = im.size
        if max(im.size) > max_side:
            im.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
        return im.copy(), orig_size


def _collect_split(
    split_root: Path, source_tag: str
) -> Dict[str, List[Tuple[Path, str, str]]]:
    """Return {canonical_class: [(path, md5, source_tag), ...]} for a Kaggle folder."""
    result: Dict[str, List[Tuple[Path, str, str]]] = {c: [] for c in CLASSES}
    if not split_root.exists():
        return result

    for cls_dir in sorted(p for p in split_root.iterdir() if p.is_dir()):
        canonical = KAGGLE_TO_CANONICAL.get(cls_dir.name.lower())
        if not canonical:
            continue
        for f in sorted(cls_dir.iterdir()):
            if not f.is_file() or f.suffix.lower() == ".xml" or f.name.startswith("."):
                continue
            try:
                raw_bytes = f.read_bytes()
                with Image.open(f) as im:
                    im.verify()
                md5 = hashlib.md5(raw_bytes).hexdigest()
                result[canonical].append((f, md5, source_tag))
            except Exception:
                continue
    return result


def import_kaggle_dataset(
    extracted_dir: Path = ROOT_DIR / "dataset" / "_download" / "extracted",
    dataset_dir: Path = ROOT_DIR / "dataset",
    val_ratio: float = 0.15,
    seed: int = 42,
) -> Dict:
    if not extracted_dir.exists():
        raise FileNotFoundError(f"Extracted Kaggle folder not found at {extracted_dir}")

    rng = random.Random(seed)

    train_pool = _collect_split(extracted_dir / "training", "kaggle_training")
    test_std = _collect_split(extracted_dir / "testing", "kaggle_testing")
    test_soc = _collect_split(extracted_dir / "skin_of_color_testing", "kaggle_skin_of_color_testing")

    # Clean existing train / val / test / raw folders
    for folder in ("train", "val", "test", "raw"):
        target = dataset_dir / folder
        if target.exists():
            shutil.rmtree(target)
        for cls in CLASSES:
            (target / cls).mkdir(parents=True, exist_ok=True)

    # Deduplicate globally: hold out unique test images first so test has zero train overlap
    seen_hashes = set()
    final_splits: Dict[str, Dict[str, List[Tuple[Path, str]]]] = {
        "train": {c: [] for c in CLASSES},
        "val": {c: [] for c in CLASSES},
        "test": {c: [] for c in CLASSES},
    }
    duplicates_removed = 0

    # 1. Populate held-out test split (skin_of_color_testing + testing)
    for cls in CLASSES:
        for f, md5, tag in test_soc[cls] + test_std[cls]:
            if md5 in seen_hashes:
                duplicates_removed += 1
                continue
            seen_hashes.add(md5)
            final_splits["test"][cls].append((f, tag))

    # 2. Populate train + val splits strictly from non-overlapping Kaggle training images
    for cls in CLASSES:
        unique_train: List[Tuple[Path, str]] = []
        for f, md5, tag in train_pool[cls]:
            if md5 in seen_hashes:
                duplicates_removed += 1
                continue
            seen_hashes.add(md5)
            unique_train.append((f, tag))

        rng.shuffle(unique_train)
        n_val = max(1, int(round(len(unique_train) * val_ratio)))
        final_splits["val"][cls] = unique_train[:n_val]
        final_splits["train"][cls] = unique_train[n_val:]

    # Write clean RGB JPEGs + raw copies + metadata.csv
    rows: List[Dict[str, str]] = []
    per_class_summary: Dict[str, Dict[str, int]] = {
        cls: {"train": 0, "val": 0, "test": 0, "total": 0} for cls in CLASSES
    }
    source_summary: Dict[str, int] = {}

    for cls in CLASSES:
        counter = 1
        for split in ("train", "val", "test"):
            for src_path, source_tag in final_splits[split][cls]:
                img, _orig_size = _load_clean_rgb(src_path, max_side=384)
                filename = f"{cls}_{split}_{counter:04d}.jpg"
                rel_path = f"{split}/{cls}/{filename}"
                img.save(dataset_dir / rel_path, format="JPEG", quality=92)
                img.save(dataset_dir / "raw" / cls / filename, format="JPEG", quality=92)

                rows.append(
                    {
                        "image_path": rel_path,
                        "class_name": cls,
                        "split": split,
                        "width": str(img.width),
                        "height": str(img.height),
                        "skin_tone_group": source_tag,
                        "source": f"kaggle:moonfallidk/bug-bite-images/{src_path.name}",
                    }
                )
                per_class_summary[cls][split] += 1
                per_class_summary[cls]["total"] += 1
                source_summary[source_tag] = source_summary.get(source_tag, 0) + 1
                counter += 1

    with (dataset_dir / "metadata.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "image_path",
                "class_name",
                "split",
                "width",
                "height",
                "skin_tone_group",
                "source",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)

    info = {
        "name": "Kaggle Bug Bite Images (moonfallidk/bug-bite-images)",
        "dataset_url": "https://www.kaggle.com/datasets/moonfallidk/bug-bite-images",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "source_type": "kaggle_real_photos",
        "image_size": [224, 224],
        "format": "Real RGB JPEG Photos (Deduplicated ImageFolder: train/val/test)",
        "total_images": len(rows),
        "duplicates_removed": duplicates_removed,
        "num_classes": len(CLASSES),
        "classes": CLASSES,
        "splits": {
            "train": sum(per_class_summary[c]["train"] for c in CLASSES),
            "val": sum(per_class_summary[c]["val"] for c in CLASSES),
            "test": sum(per_class_summary[c]["test"] for c in CLASSES),
        },
        "per_class": per_class_summary,
        "source_distribution": source_summary,
        "seed": seed,
    }
    (dataset_dir / "dataset_info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    return info


def main() -> None:
    info = import_kaggle_dataset()
    print(
        f"Imported {info['total_images']} unique real Kaggle images across {info['num_classes']} classes "
        f"(train={info['splits']['train']}, val={info['splits']['val']}, test={info['splits']['test']}, "
        f"duplicates_removed={info['duplicates_removed']})."
    )
    for cls, counts in info["per_class"].items():
        print(f"  {cls:15s}: train={counts['train']:3d} | val={counts['val']:2d} | test={counts['test']:2d} | total={counts['total']:3d}")


if __name__ == "__main__":
    main()
