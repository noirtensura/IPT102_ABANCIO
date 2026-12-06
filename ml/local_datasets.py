"""Read the supplied Datasets folders without rewriting the original images."""

from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

from PIL import Image, ImageOps

from scripts.import_kaggle_dataset import KAGGLE_TO_CANONICAL
from scripts.merge_kaggle_dataset import compute_dhash

LOCAL_DATASETS_DIR = Path(__file__).resolve().parents[1] / "Datasets"
BITE_FOLDERS = ("bite_dataset", "bite_dataset_fst")
SPLIT_DIRS = {"train": "train", "val": "validation", "test": "test"}
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


@dataclass(frozen=True)
class BiteImage:
    path: Path
    label: str
    source: str
    split: str
    digest: bytes
    visual_hash: int
    mirrored_hash: int


def is_local_dataset(root: Path) -> bool:
    return root.resolve() == LOCAL_DATASETS_DIR or any((root / name).is_dir() for name in BITE_FOLDERS)


def _image_paths(folder: Path) -> list[Path]:
    return sorted(p for p in folder.glob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS)


def _digest(image: Image.Image) -> bytes:
    return sha256(str(image.size).encode() + image.tobytes()).digest()


def load_bite_splits(root: Path) -> dict[str, list[BiteImage]]:
    """Group duplicates before assigning each group to its highest-priority split."""
    images = []
    for source in BITE_FOLDERS:
        for split, folder in SPLIT_DIRS.items():
            for category in sorted(p for p in (root / source / folder).glob("*") if p.is_dir()):
                paths = _image_paths(category)
                if paths and category.name not in KAGGLE_TO_CANONICAL:
                    raise ValueError(f"Unknown bite category: {category}")
                for path in paths:
                    with Image.open(path) as original:
                        image = ImageOps.exif_transpose(original).convert("RGB")
                    images.append(BiteImage(
                        path, KAGGLE_TO_CANONICAL[category.name], source, split,
                        _digest(image), compute_dhash(image), compute_dhash(ImageOps.mirror(image)),
                    ))

    parents = list(range(len(images)))

    def group(index: int) -> int:
        while parents[index] != index:
            parents[index] = parents[parents[index]]
            index = parents[index]
        return index

    by_digest = {}
    by_filename = {}
    by_label = defaultdict(list)
    for index, image in enumerate(images):
        stem = re.sub(r"\s*\(\d+\)$", "", image.path.stem).casefold()
        filename = (image.label, stem)
        for lookup, key in ((by_digest, image.digest), (by_filename, filename)):
            previous = lookup.setdefault(key, index)
            parents[group(index)] = group(previous)
        for previous in by_label[image.label]:
            other = images[previous].visual_hash
            if min((image.visual_hash ^ other).bit_count(), (image.mirrored_hash ^ other).bit_count()) <= 4:
                parents[group(index)] = group(previous)
        by_label[image.label].append(index)

    groups = defaultdict(list)
    for index, image in enumerate(images):
        groups[group(index)].append(image)

    splits = {split: [] for split in SPLIT_DIRS}
    for candidates in groups.values():
        if len({image.label for image in candidates}) != 1:
            continue
        for split in reversed(SPLIT_DIRS):
            eligible = sorted({image.source for image in candidates if image.split == split})
            if eligible:
                # Alternate the source representative without putting duplicate photos in the split.
                source = eligible[int.from_bytes(candidates[0].digest[:4], "big") % len(eligible)]
                splits[split].append(next(image for image in candidates if image.split == split and image.source == source))
                break

    if any(not images for images in splits.values()):
        raise ValueError(f"Expected non-empty train, validation, and test bite splits under {root}.")
    return splits


def research_skin_splits(root: Path) -> tuple[dict[str, list[Path]], dict[str, int]]:
    bites = load_bite_splits(root)
    paths = {split: [image.path for image in images] for split, images in bites.items()}
    seen = {image.digest for images in bites.values() for image in images}
    counts = {"train": 0, "test": 0}
    for source_split, split in (("validation", "test"), ("train", "train")):
        for category in ("Benign", "Malignant"):
            for path in _image_paths(root / "ddi_dataset" / source_split / category):
                with Image.open(path) as original:
                    digest = _digest(ImageOps.exif_transpose(original).convert("RGB"))
                if digest in seen:
                    continue
                seen.add(digest)
                paths[split].append(path)
                counts[split] += 1
    if not all(counts.values()):
        raise ValueError(f"Expected DDI train and validation photos under {root / 'ddi_dataset'}.")
    return paths, counts
