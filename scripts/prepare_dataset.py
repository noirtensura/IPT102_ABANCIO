"""Prepare, validate, and optionally augment custom real images from dataset/raw/.

Usage:
  1. Place real labeled photos inside `dataset/raw/<class_name>/`:
       dataset/raw/mosquito_bite/
       dataset/raw/flea_bite/
       dataset/raw/bed_bug_bite/
       dataset/raw/tick_bite/
       dataset/raw/ant_bite/
       dataset/raw/healthy_skin/
  2. Run:
       python scripts/prepare_dataset.py --augment --augment-factor 3
  3. Or audit the existing train/val/test dataset without modifying files:
       python scripts/prepare_dataset.py --validate-only
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Tuple

from PIL import Image, ImageEnhance, ImageOps

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from ml.knowledge_base import CLASSES

SUPPORTED_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def _center_crop_resize(img: Image.Image, size: int) -> Image.Image:
    """Convert to RGB, preserve aspect ratio via center crop, and resize cleanly."""
    img = ImageOps.exif_transpose(img).convert("RGB")
    w, h = img.size
    side = min(w, h)
    left = (w - side) // 2
    top = (h - side) // 2
    img = img.crop((left, top, left + side, top + side))
    return img.resize((size, size), Image.Resampling.LANCZOS)


def _augment_image(img: Image.Image, rng: random.Random) -> Image.Image:
    """Create a realistic dermatological augmentation (flips, rotations, lighting jitter)."""
    out = img.copy()
    if rng.random() < 0.5:
        out = ImageOps.mirror(out)
    if rng.random() < 0.5:
        out = ImageOps.flip(out)
    angle = rng.choice([0, 90, 180, 270]) + rng.uniform(-12, 12)
    out = out.rotate(angle, resample=Image.Resampling.BICUBIC, expand=False)
    out = ImageEnhance.Brightness(out).enhance(rng.uniform(0.88, 1.12))
    out = ImageEnhance.Contrast(out).enhance(rng.uniform(0.90, 1.12))
    out = ImageEnhance.Color(out).enhance(rng.uniform(0.92, 1.08))
    return out


def validate_existing_dataset(dataset_dir: Path) -> Dict:
    """Verify integrity and class balance of dataset/train, val, and test."""
    splits = ("train", "val", "test")
    per_class: Dict[str, Dict[str, int]] = {}
    corrupt_files: List[str] = []
    total = 0

    for split in splits:
        split_path = dataset_dir / split
        if not split_path.exists():
            continue
        for class_dir in sorted(p for p in split_path.iterdir() if p.is_dir()):
            cls = class_dir.name
            per_class.setdefault(cls, {"train": 0, "val": 0, "test": 0, "total": 0})
            for img_path in sorted(class_dir.iterdir()):
                if img_path.suffix.lower() not in SUPPORTED_EXTS:
                    continue
                try:
                    with Image.open(img_path) as im:
                        im.verify()
                    per_class[cls][split] += 1
                    per_class[cls]["total"] += 1
                    total += 1
                except Exception:
                    corrupt_files.append(str(img_path))

    report = {
        "valid": len(corrupt_files) == 0 and total > 0,
        "total_images": total,
        "num_classes": len(per_class),
        "per_class": per_class,
        "corrupt_files": corrupt_files,
    }
    return report


def prepare_from_raw(
    dataset_dir: Path,
    image_size: int = 224,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    augment: bool = False,
    augment_factor: int = 2,
    seed: int = 42,
) -> Dict:
    """Split dataset/raw/<class>/ into clean train/val/test with optional train-only augmentation."""
    raw_dir = dataset_dir / "raw"
    if not raw_dir.exists():
        raise FileNotFoundError(f"Raw dataset directory not found: {raw_dir}")

    rng = random.Random(seed)
    class_files: Dict[str, List[Path]] = {}
    for cls_dir in sorted(p for p in raw_dir.iterdir() if p.is_dir()):
        imgs = [p for p in sorted(cls_dir.iterdir()) if p.suffix.lower() in SUPPORTED_EXTS]
        if imgs:
            class_files[cls_dir.name] = imgs

    if len(class_files) < 2:
        raise ValueError(
            "Place labeled images in at least 2 class folders under dataset/raw/<class_name>/ "
            f"(e.g., {', '.join(CLASSES[:3])}) before running prepare_dataset.py."
        )

    for split in ("train", "val", "test"):
        split_dir = dataset_dir / split
        if split_dir.exists():
            shutil.rmtree(split_dir)
        for cls in class_files:
            (split_dir / cls).mkdir(parents=True, exist_ok=True)

    rows: List[Dict[str, str]] = []
    per_class_summary: Dict[str, Dict[str, int]] = {
        cls: {"train": 0, "val": 0, "test": 0, "total": 0} for cls in class_files
    }

    for cls, paths in class_files.items():
        valid_imgs: List[Tuple[Path, Image.Image]] = []
        for p in paths:
            try:
                with Image.open(p) as im:
                    valid_imgs.append((p, _center_crop_resize(im, image_size)))
            except Exception:
                continue

        rng.shuffle(valid_imgs)
        n = len(valid_imgs)
        n_train = max(1, int(round(n * train_ratio)))
        n_val = max(1, int(round(n * val_ratio))) if n >= 3 else 0
        if n_train + n_val >= n and n >= 3:
            n_train = max(1, n - 2)
            n_val = 1

        split_map = {
            "train": valid_imgs[:n_train],
            "val": valid_imgs[n_train : n_train + n_val],
            "test": valid_imgs[n_train + n_val :],
        }

        counter = 1
        for split, items in split_map.items():
            for orig_path, img in items:
                filename = f"{cls}_{split}_{counter:04d}.jpg"
                rel_path = f"{split}/{cls}/{filename}"
                img.save(dataset_dir / rel_path, format="JPEG", quality=92)
                rows.append(
                    {
                        "image_path": rel_path,
                        "class_name": cls,
                        "split": split,
                        "width": str(image_size),
                        "height": str(image_size),
                        "skin_tone_group": "custom_raw",
                        "source": orig_path.name,
                    }
                )
                per_class_summary[cls][split] += 1
                per_class_summary[cls]["total"] += 1
                counter += 1

                # Apply data augmentation strictly on training split (never val/test)
                if augment and split == "train":
                    for aug_idx in range(augment_factor):
                        aug_img = _augment_image(img, rng)
                        aug_name = f"{cls}_{split}_{counter:04d}_aug{aug_idx + 1}.jpg"
                        aug_rel = f"{split}/{cls}/{aug_name}"
                        aug_img.save(dataset_dir / aug_rel, format="JPEG", quality=92)
                        rows.append(
                            {
                                "image_path": aug_rel,
                                "class_name": cls,
                                "split": split,
                                "width": str(image_size),
                                "height": str(image_size),
                                "skin_tone_group": "custom_raw_augmented",
                                "source": orig_path.name,
                            }
                        )
                        per_class_summary[cls][split] += 1
                        per_class_summary[cls]["total"] += 1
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
        "name": "BiteLens Custom Insect Bite Dataset",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "source_type": "custom_raw_augmented" if augment else "custom_raw",
        "image_size": [image_size, image_size],
        "format": "RGB JPEG (ImageFolder compatible: train/val/test)",
        "total_images": len(rows),
        "num_classes": len(class_files),
        "classes": list(class_files.keys()),
        "splits": {
            "train": sum(per_class_summary[c]["train"] for c in class_files),
            "val": sum(per_class_summary[c]["val"] for c in class_files),
            "test": sum(per_class_summary[c]["test"] for c in class_files),
        },
        "per_class": per_class_summary,
        "seed": seed,
    }
    (dataset_dir / "dataset_info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    return info


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Validate existing dataset or prepare custom images from dataset/raw/."
    )
    parser.add_argument("--dataset-dir", type=Path, default=ROOT_DIR / "dataset")
    parser.add_argument("--validate-only", action="store_true", help="Audit train/val/test only.")
    parser.add_argument("--size", type=int, default=224, help="Target square image size.")
    parser.add_argument("--augment", action="store_true", help="Augment training split images.")
    parser.add_argument("--augment-factor", type=int, default=2, help="Augmentations per train image.")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.validate_only:
        report = validate_existing_dataset(args.dataset_dir)
        print(json.dumps(report, indent=2))
        sys.exit(0 if report["valid"] else 1)

    info = prepare_from_raw(
        dataset_dir=args.dataset_dir,
        image_size=args.size,
        augment=args.augment,
        augment_factor=args.augment_factor,
        seed=args.seed,
    )
    print(f"Prepared {info['total_images']} images across {info['num_classes']} classes.")


if __name__ == "__main__":
    main()
