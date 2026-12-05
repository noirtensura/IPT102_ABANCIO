"""Build a clean, diverse non-skin negative image dataset (`dataset/non_skin/`)
for training the Human-Skin vs. Non-Skin Gatekeeper (`ml/skin_gate.py`).

Combines:
  1. Real everyday object & scene photographs from Imagenette (excluding classes
     where human hands/people frequently appear like tench fish and chainsaws).
  2. Realistic synthetic digital/indoor non-skin surfaces (UI screenshots, text
     documents, charts, flat/gradient walls, foliage/sky/water textures, grids).
"""

from __future__ import annotations

import math
import random
import shutil
import tarfile
from pathlib import Path
from typing import Dict, List

import numpy as np
from PIL import Image, ImageDraw, ImageOps

ROOT_DIR = Path(__file__).resolve().parent.parent
ARCHIVE_PATH = ROOT_DIR / "dataset" / "_download_nonskin" / "imagenette2-160.tgz"
NON_SKIN_DIR = ROOT_DIR / "dataset" / "non_skin"

# Clean zero-human Imagenette synsets:
# dog, cassette player, church/building, French horn, garbage truck, gas pump, golf ball, parachute
CLEAN_SYNSETS = {
    "n02102040": "dog",
    "n02979186": "cassette_player",
    "n03028079": "architecture",
    "n03394916": "instrument",
    "n03417042": "truck",
    "n03425413": "gas_pump",
    "n03445777": "golf_ball",
    "n03888257": "parachute",
}


def _make_digital_negative(idx: int, rng: random.Random, size: int = 256) -> Image.Image:
    """Synthesize diverse non-skin digital/indoor images (docs, UI, nature, walls, geometric)."""
    kind = idx % 6
    if kind == 0:
        # Document / text screenshot on white or dark-mode background
        dark = rng.random() < 0.4
        bg = (rng.randint(18, 34), rng.randint(20, 38), rng.randint(28, 44)) if dark else (248, 249, 252)
        fg = (220, 228, 236) if dark else (30, 38, 48)
        accent = (rng.randint(30, 120), rng.randint(110, 200), rng.randint(180, 245))
        img = Image.new("RGB", (size, size), bg)
        draw = ImageDraw.Draw(img)
        draw.rectangle([0, 0, size, 32], fill=accent)
        y = 48
        while y < size - 18:
            w = rng.randint(60, size - 36)
            h = rng.choice([6, 8, 10])
            color = accent if rng.random() < 0.15 else fg
            draw.rounded_rectangle([18, y, 18 + w, y + h], radius=2, fill=color)
            y += h + rng.randint(8, 16)
        return img

    if kind == 1:
        # Bar / line chart graphic
        img = Image.new("RGB", (size, size), (255, 255, 255))
        draw = ImageDraw.Draw(img)
        draw.line([(28, 24), (28, size - 28), (size - 20, size - 28)], fill=(40, 50, 60), width=2)
        palette = [(15, 118, 110), (37, 99, 235), (217, 93, 57), (124, 58, 237), (22, 163, 74)]
        n_bars = rng.randint(4, 8)
        bw = (size - 64) // n_bars
        for i in range(n_bars):
            bh = rng.randint(24, size - 72)
            x0 = 36 + i * bw
            draw.rectangle([x0, size - 29 - bh, x0 + bw - 8, size - 29], fill=rng.choice(palette))
        return img

    if kind == 2:
        # Cool outdoor nature colors (green foliage, blue sky, water ripples)
        yy, xx = np.mgrid[0:size, 0:size].astype(np.float32) / size
        mode = rng.choice(["foliage", "sky", "water"])
        if mode == "foliage":
            base = np.array([rng.uniform(30, 85), rng.uniform(105, 175), rng.uniform(35, 85)], dtype=np.float32)
        elif mode == "sky":
            base = np.array([rng.uniform(70, 145), rng.uniform(145, 205), rng.uniform(205, 250)], dtype=np.float32)
        else:
            base = np.array([rng.uniform(20, 65), rng.uniform(95, 155), rng.uniform(135, 205)], dtype=np.float32)
        wave = np.sin(xx * rng.uniform(8, 26) + yy * rng.uniform(6, 20)) * 22.0
        noise = np.random.default_rng(idx + 700).normal(0, 12, (size, size, 3)).astype(np.float32)
        arr = np.clip(base[None, None, :] + wave[:, :, None] + noise, 0, 255).astype(np.uint8)
        return Image.fromarray(arr, mode="RGB")

    if kind == 3:
        # Geometric shapes / cartoon / logo graphic
        bg = (rng.randint(180, 255), rng.randint(180, 255), rng.randint(180, 255))
        img = Image.new("RGB", (size, size), bg)
        draw = ImageDraw.Draw(img)
        for _ in range(rng.randint(4, 10)):
            c = (rng.randint(10, 240), rng.randint(10, 240), rng.randint(10, 240))
            x0, y0 = rng.randint(0, size - 40), rng.randint(0, size - 40)
            x1, y1 = x0 + rng.randint(25, 110), y0 + rng.randint(25, 110)
            if rng.random() < 0.5:
                draw.ellipse([x0, y0, x1, y1], fill=c, outline=(20, 20, 20), width=2)
            else:
                draw.rectangle([x0, y0, x1, y1], fill=c, outline=(20, 20, 20), width=2)
        return img

    if kind == 4:
        # Fabric plaid / stripes / checkerboard / tiles
        img = Image.new("RGB", (size, size), (rng.randint(20, 220), rng.randint(20, 220), rng.randint(20, 220)))
        draw = ImageDraw.Draw(img)
        c1 = (rng.randint(0, 255), rng.randint(0, 255), rng.randint(0, 255))
        c2 = (rng.randint(0, 255), rng.randint(0, 255), rng.randint(0, 255))
        step = rng.choice([16, 24, 32])
        for x in range(0, size, step):
            draw.rectangle([x, 0, x + step // 3, size], fill=c1)
        for y in range(0, size, step):
            draw.rectangle([0, y, size, y + step // 3], fill=c2)
        return img

    # Flat dark/gray/cool wall or blank frame with slight sensor grain
    gray = rng.randint(10, 240)
    tint = np.array([gray + rng.randint(-15, 8), gray + rng.randint(-10, 12), gray + rng.randint(-5, 20)], dtype=np.float32)
    noise = np.random.default_rng(idx + 999).normal(0, rng.uniform(2, 10), (size, size, 3)).astype(np.float32)
    arr = np.clip(tint[None, None, :] + noise, 0, 255).astype(np.uint8)
    return Image.fromarray(arr, mode="RGB")


def prepare_non_skin_dataset(
    archive_path: Path = ARCHIVE_PATH,
    out_dir: Path = NON_SKIN_DIR,
    real_per_class: int = 75,
    digital_total: int = 180,
    seed: int = 42,
) -> Dict[str, int]:
    rng = random.Random(seed)
    if out_dir.exists():
        shutil.rmtree(out_dir)
    for sp in ("train", "val", "test"):
        (out_dir / sp).mkdir(parents=True, exist_ok=True)

    saved_images: List[tuple[str, Image.Image]] = []

    # 1. Sample real everyday non-skin object & scene photos from Imagenette archive
    if archive_path.is_file():
        by_synset: Dict[str, List[tarfile.TarInfo]] = {s: [] for s in CLEAN_SYNSETS}
        with tarfile.open(archive_path, "r:gz") as tf:
            for member in tf.getmembers():
                if not member.isfile():
                    continue
                parts = Path(member.name).parts
                for s in CLEAN_SYNSETS:
                    if s in parts and member.name.lower().endswith((".jpg", ".jpeg", ".png")):
                        by_synset[s].append(member)
                        break

            for syn, members in by_synset.items():
                rng.shuffle(members)
                picked = members[:real_per_class]
                label_name = CLEAN_SYNSETS[syn]
                for i, m in enumerate(picked):
                    fobj = tf.extractfile(m)
                    if fobj is None:
                        continue
                    try:
                        with Image.open(fobj) as im:
                            rgb = ImageOps.exif_transpose(im).convert("RGB")
                            if max(rgb.size) > 320:
                                rgb.thumbnail((320, 320), Image.Resampling.LANCZOS)
                            saved_images.append((f"real_{label_name}_{i:04d}.jpg", rgb.copy()))
                    except Exception:
                        continue
        print(f"[non-skin] Extracted {len(saved_images)} real Imagenette non-skin photos across {len(CLEAN_SYNSETS)} categories.")

    # 2. Add project non-skin visual assets (charts, hero optics) + digital UI/document/texture negatives
    for idx in range(digital_total):
        saved_images.append((f"digital_neg_{idx:04d}.jpg", _make_digital_negative(idx, rng, size=256)))

    rng.shuffle(saved_images)
    n = len(saved_images)
    n_train = int(round(n * 0.72))
    n_val = int(round(n * 0.14))

    splits = {
        "train": saved_images[:n_train],
        "val": saved_images[n_train : n_train + n_val],
        "test": saved_images[n_train + n_val :],
    }

    counts = {}
    for sp, items in splits.items():
        for fname, img in items:
            img.save(out_dir / sp / fname, format="JPEG", quality=90)
        counts[sp] = len(items)

    print(f"[non-skin] Ready in {out_dir}: train={counts['train']}, val={counts['val']}, test={counts['test']} (total={n})")
    return counts


if __name__ == "__main__":
    prepare_non_skin_dataset()
