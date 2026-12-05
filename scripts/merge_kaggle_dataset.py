"""Inspect and merge an additional Kaggle image archive into `dataset/` with
both exact MD5 AND perceptual dHash deduplication (zero train/test leakage).

Usage:
  # Audit folders, classes, and genuinely new unique images without modifying dataset/:
  python scripts/merge_kaggle_dataset.py --zip dataset/_download_kaggle2/kaggle2.zip --inspect-only

  # Merge genuinely new unique images into train (85%) and val (15%) while keeping test/ untouched:
  python scripts/merge_kaggle_dataset.py --zip dataset/_download_kaggle2/kaggle2.zip --source-tag kaggle_hibatallah
"""

from __future__ import annotations

import argparse
import collections
import csv
import hashlib
import json
import random
import re
import sys
import tempfile
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
from PIL import Image, ImageOps

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from ml.knowledge_base import CLASSES

SUPPORTED_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ""}

CLASS_ALIASES: Dict[str, str] = {
    "mosquito": "mosquito_bite",
    "mosquitos": "mosquito_bite",
    "mosquitoes": "mosquito_bite",
    "mosquito_bite": "mosquito_bite",
    "mosquito_bites": "mosquito_bite",
    "flea": "flea_bite",
    "fleas": "flea_bite",
    "flea_bite": "flea_bite",
    "flea_bites": "flea_bite",
    "bedbug": "bed_bug_bite",
    "bedbugs": "bed_bug_bite",
    "bed_bug": "bed_bug_bite",
    "bed_bugs": "bed_bug_bite",
    "bed_bug_bite": "bed_bug_bite",
    "bed_bug_bites": "bed_bug_bite",
    "tick": "tick_bite",
    "ticks": "tick_bite",
    "tick_bite": "tick_bite",
    "tick_bites": "tick_bite",
    "ant": "ant_bite",
    "ants": "ant_bite",
    "fire_ant": "ant_bite",
    "fire_ants": "ant_bite",
    "ant_bite": "ant_bite",
    "ant_bites": "ant_bite",
    "chigger": "chigger_bite",
    "chiggers": "chigger_bite",
    "chigger_bite": "chigger_bite",
    "chigger_bites": "chigger_bite",
    "spider": "spider_bite",
    "spiders": "spider_bite",
    "spider_bite": "spider_bite",
    "spider_bites": "spider_bite",
    "no_bite": "healthy_skin",
    "no_bites": "healthy_skin",
    "healthy": "healthy_skin",
    "healthy_skin": "healthy_skin",
    "normal": "healthy_skin",
    "normal_skin": "healthy_skin",
    "clear_skin": "healthy_skin",
}


def map_folder_to_class(folder_name: str) -> Optional[str]:
    slug = re.sub(r"[^a-z0-9]+", "_", folder_name.strip().lower()).strip("_")
    if not slug:
        return None
    if slug in CLASS_ALIASES:
        return CLASS_ALIASES[slug]
    # Check specific tokens cleanly without accidental substring matches (e.g. 'plant' != 'ant')
    tokens = slug.split("_")
    for tok in ("mosquito", "mosquitos", "mosquitoes", "flea", "fleas", "bedbug", "bedbugs", "tick", "ticks", "chigger", "chiggers", "spider", "spiders"):
        if tok in tokens:
            return CLASS_ALIASES[tok]
    if "bed" in tokens and ("bug" in tokens or "bugs" in tokens):
        return "bed_bug_bite"
    if "ant" in tokens or "ants" in tokens:
        return "ant_bite"
    if ("no" in tokens and ("bite" in tokens or "bites" in tokens)) or ("healthy" in tokens and "skin" in tokens) or ("normal" in tokens and "skin" in tokens):
        return "healthy_skin"
    return None


def compute_dhash(img: Image.Image) -> int:
    """Compute a 64-bit perceptual difference hash (9x8 grayscale)."""
    gray = img.convert("L").resize((9, 8), Image.Resampling.BILINEAR)
    arr = np.asarray(gray, dtype=np.int16)
    diff = arr[:, 1:] > arr[:, :-1]
    bits = 0
    for val in diff.flatten():
        bits = (bits << 1) | int(bool(val))
    return bits


def is_near_duplicate(h: int, existing_dhashes: List[int], max_hamming: int = 4) -> bool:
    for eh in existing_dhashes:
        if (h ^ eh).bit_count() <= max_hamming:
            return True
    return False


def _load_clean_rgb(path: Path, max_side: int = 384) -> Image.Image:
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im).convert("RGB")
        if max(im.size) > max_side:
            im.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
        return im.copy()


def _index_existing_dataset(dataset_dir: Path) -> Tuple[Set[str], List[int]]:
    md5s: Set[str] = set()
    dhashes: List[int] = []
    for split in ("train", "val", "test"):
        sdir = dataset_dir / split
        if not sdir.is_dir():
            continue
        for p in sdir.rglob("*.jpg"):
            try:
                md5s.add(hashlib.md5(p.read_bytes()).hexdigest())
                with Image.open(p) as im:
                    dhashes.append(compute_dhash(im))
            except Exception:
                continue
    return md5s, dhashes


def _rebuild_manifests(dataset_dir: Path, source_note: str) -> Dict:
    rows: List[Dict[str, str]] = []
    per_class: Dict[str, Dict[str, int]] = {}
    splits_total = {"train": 0, "val": 0, "test": 0}

    for split in ("train", "val", "test"):
        sdir = dataset_dir / split
        if not sdir.is_dir():
            continue
        for cdir in sorted(p for p in sdir.iterdir() if p.is_dir()):
            cls = cdir.name
            per_class.setdefault(cls, {"train": 0, "val": 0, "test": 0, "total": 0})
            for p in sorted(cdir.iterdir()):
                if p.suffix.lower() not in {".jpg", ".jpeg", ".png", ".webp", ".bmp"}:
                    continue
                with Image.open(p) as im:
                    w, h = im.size
                rows.append(
                    {
                        "image_path": f"{split}/{cls}/{p.name}",
                        "class_name": cls,
                        "split": split,
                        "width": str(w),
                        "height": str(h),
                        "skin_tone_group": "real_photos_combined",
                        "source": source_note,
                    }
                )
                per_class[cls][split] += 1
                per_class[cls]["total"] += 1
                splits_total[split] += 1

    with (dataset_dir / "metadata.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["image_path", "class_name", "split", "width", "height", "skin_tone_group", "source"],
        )
        writer.writeheader()
        writer.writerows(rows)

    ordered = [c for c in CLASSES if c in per_class] + [c for c in per_class if c not in CLASSES]
    info = {
        "name": f"BiteLens Combined Insect Bite Dataset ({source_note})",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "source_type": "real_photos_combined",
        "image_size": [224, 224],
        "format": "Real RGB JPEG Photos (Deduplicated ImageFolder: train/val/test)",
        "total_images": len(rows),
        "num_classes": len(ordered),
        "classes": ordered,
        "splits": splits_total,
        "per_class": {c: per_class[c] for c in ordered},
    }
    (dataset_dir / "dataset_info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    return info


def process_zip(
    zip_path: Path,
    dataset_dir: Path = ROOT_DIR / "dataset",
    source_tag: str = "kaggle2",
    val_ratio: float = 0.15,
    inspect_only: bool = False,
    only_classes: Optional[Set[str]] = None,
    seed: int = 42,
) -> Dict:
    rng = random.Random(seed)
    existing_md5s, existing_dhashes = _index_existing_dataset(dataset_dir)
    print(f"[merge] Indexed existing dataset: {len(existing_md5s)} images ({len(existing_dhashes)} dHashes)")

    with tempfile.TemporaryDirectory() as tmp:
        extract_root = Path(tmp)
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(extract_root)

        folder_counts: Dict[str, int] = collections.Counter()
        mapped_candidates: Dict[str, List[Tuple[Path, Image.Image, int]]] = collections.defaultdict(list)
        unmapped_folders: Dict[str, int] = collections.Counter()
        dup_exact = 0
        dup_perceptual = 0
        invalid = 0

        for f in sorted(extract_root.rglob("*")):
            if not f.is_file() or f.name.startswith(".") or ".comments" in f.parts:
                continue
            if f.suffix.lower() not in SUPPORTED_EXTS:
                continue
            parent_rel = str(f.parent.relative_to(extract_root))
            cls = map_folder_to_class(f.parent.name)
            try:
                raw_bytes = f.read_bytes()
                img = _load_clean_rgb(f, max_side=384)
            except Exception:
                invalid += 1
                continue

            folder_counts[parent_rel] += 1
            if cls is None or (only_classes is not None and cls not in only_classes):
                unmapped_folders[parent_rel] += 1
                continue

            md5 = hashlib.md5(raw_bytes).hexdigest()
            if md5 in existing_md5s:
                dup_exact += 1
                continue
            dh = compute_dhash(img)
            if is_near_duplicate(dh, existing_dhashes, max_hamming=4):
                dup_perceptual += 1
                continue

            existing_md5s.add(md5)
            existing_dhashes.append(dh)
            mapped_candidates[cls].append((f, img, dh))

        print("\n[merge] Discovered image folders in archive:")
        for folder, cnt in sorted(folder_counts.items()):
            mapped = map_folder_to_class(Path(folder).name)
            status = f"-> {mapped}" if mapped else "(skipped: non-matching/other skin lesion)"
            print(f"  {folder:45s}: {cnt:4d} images  {status}")

        new_total = sum(len(v) for v in mapped_candidates.values())
        print(
            f"\n[merge] Audit summary: new_unique={new_total} | exact_dupes_skipped={dup_exact} | "
            f"perceptual_dupes_skipped={dup_perceptual} | unmapped_skipped={sum(unmapped_folders.values())} | invalid={invalid}"
        )
        for cls in CLASSES:
            if mapped_candidates[cls]:
                print(f"  + {cls:15s}: {len(mapped_candidates[cls]):4d} brand-new unique photos")

        if inspect_only:
            return {"inspect_only": True, "new_unique": new_total, "per_class_new": {c: len(mapped_candidates[c]) for c in CLASSES}}

        if new_total == 0:
            print("[merge] No new unique photos to add — dataset unchanged.")
            return {"added": 0}

        # Add genuinely new unique photos ONLY to train (85%) and val (15%) — keep test/ untouched!
        added_train = 0
        added_val = 0
        for cls, items in mapped_candidates.items():
            rng.shuffle(items)
            n_val = max(1, int(round(len(items) * val_ratio))) if len(items) >= 5 else 0
            val_part = items[:n_val]
            train_part = items[n_val:]

            for split_name, part in (("train", train_part), ("val", val_part)):
                out_dir = dataset_dir / split_name / cls
                raw_dir = dataset_dir / "raw" / cls
                out_dir.mkdir(parents=True, exist_ok=True)
                raw_dir.mkdir(parents=True, exist_ok=True)
                for idx, (_orig_p, img, _dh) in enumerate(part, start=1):
                    fname = f"{cls}_{source_tag}_{split_name}_{idx:04d}.jpg"
                    img.save(out_dir / fname, format="JPEG", quality=92)
                    img.save(raw_dir / fname, format="JPEG", quality=92)
                    if split_name == "train":
                        added_train += 1
                    else:
                        added_val += 1

        info = _rebuild_manifests(dataset_dir, source_note="Kaggle1 + Roboflow + Kaggle2 Merged")
        print(
            f"\n[merge] Merged +{added_train} train and +{added_val} val unique photos (test/ held untouched). "
            f"New dataset total: {info['total_images']} images!"
        )
        return info


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect and merge a Kaggle dataset archive with dHash deduplication.")
    parser.add_argument("--zip", type=Path, required=True)
    parser.add_argument("--source-tag", type=str, default="kaggle2")
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--inspect-only", action="store_true")
    parser.add_argument("--only-classes", type=str, default="", help="Comma-separated canonical classes to merge")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    only_set = {c.strip() for c in args.only_classes.split(",") if c.strip()} or None
    process_zip(
        zip_path=args.zip,
        source_tag=args.source_tag,
        val_ratio=args.val_ratio,
        inspect_only=args.inspect_only,
        only_classes=only_set,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
