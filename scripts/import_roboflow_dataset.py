"""Import or merge a Roboflow Universe export into BiteLens `dataset/`.

Supports all common Roboflow export formats automatically:
  1. Image Classification Folder Structure (`train/<class>/`, `valid/<class>/`, `test/<class>/`)
  2. Multi-class / Multi-label CSV (`_classes.csv`)
  3. COCO Object Detection (`_annotations.coco.json` — crops labeled bite boxes with margin)
  4. YOLOv8 / YOLO Object Detection (`data.yaml` + `images/` + `labels/` — crops bite boxes)

Usage:
  # From a downloaded Roboflow zip (merges with existing Kaggle photos by default):
  python scripts/import_roboflow_dataset.py --zip dataset/roboflow.zip --mode merge

  # Or replace the dataset entirely with the Roboflow export:
  python scripts/import_roboflow_dataset.py --zip dataset/roboflow.zip --mode replace

  # Or download directly using your Roboflow API key (requires `pip install roboflow`):
  python scripts/import_roboflow_dataset.py --api-key YOUR_KEY --workspace gala-2005-vmhjz --project insect-bites-aqjrk --version 1 --mode merge
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import shutil
import sys
import tempfile
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from PIL import Image, ImageOps

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from ml.knowledge_base import CLASSES

SUPPORTED_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

# Flexible mapping of common Roboflow class labels -> BiteLens canonical class folders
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
    "clear_skin": "healthy_skin",
    "unbitten": "healthy_skin",
}


def normalize_class_name(raw_name: str) -> Optional[str]:
    """Normalize a Roboflow label into a canonical BiteLens folder name."""
    slug = re.sub(r"[^a-z0-9]+", "_", raw_name.strip().lower()).strip("_")
    if not slug:
        return None
    if slug in CLASS_ALIASES:
        return CLASS_ALIASES[slug]
    for key, target in CLASS_ALIASES.items():
        if key in slug:
            return target
    return slug


def _crop_with_margin(img: Image.Image, x1: float, y1: float, x2: float, y2: float, margin: float = 0.25) -> Image.Image:
    """Crop a bounding box with generous skin context margin and cap size cleanly."""
    w, h = img.size
    bw = max(12.0, x2 - x1)
    bh = max(12.0, y2 - y1)
    cx = (x1 + x2) / 2.0
    cy = (y1 + y2) / 2.0
    side = max(bw, bh) * (1.0 + 2.0 * margin)
    nx1 = max(0, int(round(cx - side / 2.0)))
    ny1 = max(0, int(round(cy - side / 2.0)))
    nx2 = min(w, int(round(cx + side / 2.0)))
    ny2 = min(h, int(round(cy + side / 2.0)))
    if (nx2 - nx1) < 20 or (ny2 - ny1) < 20:
        return img
    return img.crop((nx1, ny1, nx2, ny2))


def _load_rgb(path: Path, max_side: int = 384) -> Image.Image:
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im).convert("RGB")
        if max(im.size) > max_side:
            im.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
        return im.copy()


def _parse_yaml_names(yaml_path: Path) -> List[str]:
    """Minimal zero-dependency parser for YOLO `data.yaml` `names:` list/dict."""
    text = yaml_path.read_text(encoding="utf-8", errors="ignore")
    inline = re.search(r"names\s*:\s*\[([^\]]+)\]", text)
    if inline:
        return [s.strip().strip("'\"") for s in inline.group(1).split(",") if s.strip()]
    lines = text.splitlines()
    names: List[str] = []
    in_names = False
    for line in lines:
        if re.match(r"^\s*names\s*:", line):
            in_names = True
            continue
        if in_names:
            m_list = re.match(r"^\s*-\s*(.+)$", line)
            m_map = re.match(r"^\s*\d+\s*:\s*(.+)$", line)
            if m_list:
                names.append(m_list.group(1).strip().strip("'\""))
            elif m_map:
                names.append(m_map.group(1).strip().strip("'\""))
            elif line.strip() and not line.startswith(" "):
                break
    return names


def _extract_roboflow_samples(extract_root: Path) -> List[Tuple[str, str, Image.Image, str]]:
    """Parse extracted Roboflow folder into [(split, class_name, PIL_Image, source_name), ...]."""
    samples: List[Tuple[str, str, Image.Image, str]] = []

    # Unwrap single nested directory if present
    subdirs = [p for p in extract_root.iterdir() if p.is_dir() and not p.name.startswith("__")]
    if len(subdirs) == 1 and not any((extract_root / s).exists() for s in ("train", "valid", "test")):
        extract_root = subdirs[0]

    split_map = {"train": "train", "valid": "val", "val": "val", "test": "test"}

    # Format A: YOLO (`data.yaml` + `<split>/images` + `<split>/labels`)
    yaml_path = extract_root / "data.yaml"
    yolo_names = _parse_yaml_names(yaml_path) if yaml_path.is_file() else []
    if yolo_names:
        for rf_split, target_split in split_map.items():
            img_dir = extract_root / rf_split / "images"
            lbl_dir = extract_root / rf_split / "labels"
            if not img_dir.is_dir():
                continue
            for img_path in sorted(img_dir.iterdir()):
                if img_path.suffix.lower() not in SUPPORTED_EXTS:
                    continue
                lbl_path = lbl_dir / f"{img_path.stem}.txt"
                if not lbl_path.is_file():
                    continue
                try:
                    full_img = ImageOps.exif_transpose(Image.open(img_path)).convert("RGB")
                    w, h = full_img.size
                    lines = [ln.strip() for ln in lbl_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
                    for b_idx, ln in enumerate(lines):
                        parts = ln.split()
                        if len(parts) < 5:
                            continue
                        cls_id = int(float(parts[0]))
                        if cls_id < 0 or cls_id >= len(yolo_names):
                            continue
                        norm_cls = normalize_class_name(yolo_names[cls_id])
                        if not norm_cls:
                            continue
                        cx, cy, bw, bh = map(float, parts[1:5])
                        crop = _crop_with_margin(
                            full_img, (cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h
                        )
                        if max(crop.size) > 384:
                            crop.thumbnail((384, 384), Image.Resampling.LANCZOS)
                        samples.append((target_split, norm_cls, crop, f"rf_yolo_{img_path.stem}_{b_idx}"))
                except Exception:
                    continue
        if samples:
            return samples

    # Format B: COCO JSON (`<split>/_annotations.coco.json`)
    for rf_split, target_split in split_map.items():
        coco_path = extract_root / rf_split / "_annotations.coco.json"
        if not coco_path.is_file():
            continue
        try:
            coco = json.loads(coco_path.read_text(encoding="utf-8"))
            cat_map = {c["id"]: normalize_class_name(c["name"]) for c in coco.get("categories", [])}
            img_map = {im["id"]: im["file_name"] for im in coco.get("images", [])}
            for a_idx, ann in enumerate(coco.get("annotations", [])):
                cls_name = cat_map.get(ann.get("category_id"))
                fname = img_map.get(ann.get("image_id"))
                if not cls_name or not fname:
                    continue
                img_path = extract_root / rf_split / fname
                if not img_path.is_file():
                    continue
                full_img = ImageOps.exif_transpose(Image.open(img_path)).convert("RGB")
                bx, by, bw, bh = ann.get("bbox", [0, 0, full_img.width, full_img.height])
                crop = _crop_with_margin(full_img, bx, by, bx + bw, by + bh)
                if max(crop.size) > 384:
                    crop.thumbnail((384, 384), Image.Resampling.LANCZOS)
                samples.append((target_split, cls_name, crop, f"rf_coco_{Path(fname).stem}_{a_idx}"))
        except Exception:
            continue
    if samples:
        return samples

    # Format C: TensorFlow Object Detection CSV (`<split>/_annotations.csv`)
    for rf_split, target_split in split_map.items():
        tf_csv = extract_root / rf_split / "_annotations.csv"
        if not tf_csv.is_file():
            continue
        with tf_csv.open("r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            for b_idx, row in enumerate(reader):
                fname = (row.get("filename") or "").strip()
                cls_raw = (row.get("class") or "").strip()
                cls_name = normalize_class_name(cls_raw)
                img_path = extract_root / rf_split / fname
                if not fname or not cls_name or not img_path.is_file():
                    continue
                try:
                    full_img = ImageOps.exif_transpose(Image.open(img_path)).convert("RGB")
                    x1 = float(row.get("xmin", 0))
                    y1 = float(row.get("ymin", 0))
                    x2 = float(row.get("xmax", full_img.width))
                    y2 = float(row.get("ymax", full_img.height))
                    crop = _crop_with_margin(full_img, x1, y1, x2, y2, margin=0.28)
                    if max(crop.size) > 384:
                        crop.thumbnail((384, 384), Image.Resampling.LANCZOS)
                    samples.append((target_split, cls_name, crop, f"rf_tfcsv_{Path(fname).stem}_{b_idx}"))
                except Exception:
                    continue
    if samples:
        return samples

    # Format D: Classification CSV (`<split>/_classes.csv`)
    for rf_split, target_split in split_map.items():
        csv_path = extract_root / rf_split / "_classes.csv"
        if not csv_path.is_file():
            continue
        with csv_path.open("r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            cols = [c for c in (reader.fieldnames or []) if c.strip().lower() != "filename"]
            for row in reader:
                fname = (row.get("filename") or "").strip()
                img_path = extract_root / rf_split / fname
                if not fname or not img_path.is_file():
                    continue
                active = [c for c in cols if str(row.get(c, "0")).strip() == "1"]
                if len(active) != 1:
                    continue
                cls_name = normalize_class_name(active[0])
                if not cls_name:
                    continue
                try:
                    samples.append((target_split, cls_name, _load_rgb(img_path), f"rf_csv_{Path(fname).stem}"))
                except Exception:
                    continue
    if samples:
        return samples

    # Format D: ImageFolder (`<split>/<class>/<image>`)
    for rf_split, target_split in split_map.items():
        sdir = extract_root / rf_split
        if not sdir.is_dir():
            continue
        for cdir in sorted(p for p in sdir.iterdir() if p.is_dir()):
            cls_name = normalize_class_name(cdir.name)
            if not cls_name:
                continue
            for img_path in sorted(cdir.iterdir()):
                if img_path.suffix.lower() not in SUPPORTED_EXTS:
                    continue
                try:
                    samples.append((target_split, cls_name, _load_rgb(img_path), f"rf_dir_{img_path.stem}"))
                except Exception:
                    continue
    return samples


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
                if p.suffix.lower() not in SUPPORTED_EXTS:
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
                        "skin_tone_group": "merged_real_photos",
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

    ordered_classes = [c for c in CLASSES if c in per_class] + [c for c in per_class if c not in CLASSES]
    info = {
        "name": f"BiteLens Insect Bite Dataset ({source_note})",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "source_type": "real_photos_merged",
        "image_size": [224, 224],
        "format": "Real RGB JPEG Photos (ImageFolder: train/val/test)",
        "total_images": len(rows),
        "num_classes": len(ordered_classes),
        "classes": ordered_classes,
        "splits": splits_total,
        "per_class": {c: per_class[c] for c in ordered_classes},
    }
    (dataset_dir / "dataset_info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    return info


def import_roboflow(
    zip_path: Optional[Path] = None,
    folder_path: Optional[Path] = None,
    dataset_dir: Path = ROOT_DIR / "dataset",
    mode: str = "merge",
    only_known_classes: bool = True,
) -> Dict:
    if mode == "replace":
        for folder in ("train", "val", "test", "raw"):
            t = dataset_dir / folder
            if t.exists():
                shutil.rmtree(t)
            t.mkdir(parents=True, exist_ok=True)

    # Collect existing MD5 hashes to avoid any train/val/test duplicates when merging
    seen_hashes = set()
    for split in ("train", "val", "test"):
        sdir = dataset_dir / split
        if not sdir.is_dir():
            continue
        for p in sdir.rglob("*.jpg"):
            seen_hashes.add(hashlib.md5(p.read_bytes()).hexdigest())

    tmp_ctx = tempfile.TemporaryDirectory() if zip_path else None
    try:
        if zip_path:
            extract_root = Path(tmp_ctx.name)
            with zipfile.ZipFile(zip_path, "r") as zf:
                zf.extractall(extract_root)
        elif folder_path:
            extract_root = folder_path
        else:
            raise ValueError("Provide either --zip or --folder (or --api-key).")

        samples = _extract_roboflow_samples(extract_root)
        if not samples:
            raise ValueError("No labeled images found in the Roboflow export. Check export format.")

        added = 0
        skipped_dupes = 0
        skipped_unknown = 0
        for split, cls_name, img, tag in samples:
            if only_known_classes and cls_name not in CLASSES:
                skipped_unknown += 1
                continue
            target_dir = dataset_dir / split / cls_name
            raw_dir = dataset_dir / "raw" / cls_name
            target_dir.mkdir(parents=True, exist_ok=True)
            raw_dir.mkdir(parents=True, exist_ok=True)

            out_path = target_dir / f"{cls_name}_rf_{added + 1:05d}.jpg"
            img.save(out_path, format="JPEG", quality=92)
            md5 = hashlib.md5(out_path.read_bytes()).hexdigest()
            if md5 in seen_hashes:
                out_path.unlink()
                skipped_dupes += 1
                continue
            seen_hashes.add(md5)
            img.save(raw_dir / out_path.name, format="JPEG", quality=92)
            added += 1

        info = _rebuild_manifests(
            dataset_dir,
            source_note="Kaggle + Roboflow Merged" if mode == "merge" else "Roboflow Export",
        )
        print(
            f"[roboflow] Imported {added} unique images (skipped {skipped_dupes} dupes, "
            f"{skipped_unknown} unmapped classes). Dataset total: {info['total_images']} images across {info['num_classes']} classes."
        )
        return info
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()


def main() -> None:
    parser = argparse.ArgumentParser(description="Import/merge a Roboflow export into BiteLens dataset/.")
    parser.add_argument("--zip", type=Path, default=None, help="Path to downloaded Roboflow .zip file")
    parser.add_argument("--folder", type=Path, default=None, help="Path to already-extracted Roboflow folder")
    parser.add_argument("--api-key", type=str, default=None, help="Optional Roboflow API key to download directly")
    parser.add_argument("--workspace", type=str, default="gala-2005-vmhjz")
    parser.add_argument("--project", type=str, default="insect-bites-aqjrk")
    parser.add_argument("--version", type=int, default=1)
    parser.add_argument("--format", type=str, default="folder", help="Roboflow download format: folder, yolov8, coco")
    parser.add_argument("--mode", choices=("merge", "replace"), default="merge")
    parser.add_argument("--include-all-classes", action="store_true", help="Keep classes beyond the 8 core bite classes")
    args = parser.parse_args()

    if args.api_key:
        try:
            from roboflow import Roboflow
        except ImportError as exc:
            raise SystemExit("Install roboflow SDK first: pip install roboflow") from exc
        rf = Roboflow(api_key=args.api_key)
        dl = rf.workspace(args.workspace).project(args.project).version(args.version).download(args.format)
        import_roboflow(
            folder_path=Path(dl.location),
            mode=args.mode,
            only_known_classes=not args.include_all_classes,
        )
        return

    import_roboflow(
        zip_path=args.zip,
        folder_path=args.folder,
        mode=args.mode,
        only_known_classes=not args.include_all_classes,
    )


if __name__ == "__main__":
    main()
