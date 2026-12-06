"""Pretrained deep vision feature extractor (ConvNeXt-Tiny) with local project caching.

Caches ImageNet-1K pretrained weights inside `models/torch_cache/` so inference works
100% offline from both Flask (`app.py`) and XAMPP PHP (`api.php`).
Falls back cleanly to handcrafted features if PyTorch is unavailable.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import List, Tuple

import numpy as np
from PIL import Image, ImageEnhance, ImageOps

ROOT_DIR = Path(__file__).resolve().parent.parent
TORCH_CACHE_DIR = ROOT_DIR / "models" / "torch_cache"

# Ensure weights cache inside the workspace so Apache/XAMPP always has read access
TORCH_CACHE_DIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("TORCH_HOME", str(TORCH_CACHE_DIR))

_BACKBONE_SINGLETON = None


def is_torch_available() -> bool:
    try:
        import torch  # noqa: F401
        import torchvision  # noqa: F401
        return True
    except Exception:
        return False


class DeepVisionEmbedder:
    """Extracts L2-normalized semantic embeddings from pretrained ConvNeXt-Tiny."""

    BACKBONE_NAME = "convnext_tiny"
    EMBEDDING_DIM = 768

    def __init__(self) -> None:
        import torch
        from torchvision.models import ConvNeXt_Tiny_Weights, convnext_tiny

        os.environ["TORCH_HOME"] = str(TORCH_CACHE_DIR)
        torch.set_num_threads(max(1, min(8, os.cpu_count() or 4)))

        weights = ConvNeXt_Tiny_Weights.DEFAULT
        model = convnext_tiny(weights=weights)
        # Strip classification linear layer, keeping global avgpool + LayerNorm + Flatten -> 768-d
        model.classifier = torch.nn.Sequential(
            model.classifier[0],  # LayerNorm2d((768,))
            model.classifier[1],  # Flatten(1)
        )
        model.eval()
        self.model = model
        self.preprocess = weights.transforms()
        self._torch = torch

    def embed_pil_batch(self, images: List[Image.Image], batch_size: int = 32) -> np.ndarray:
        """Compute L2-normalized float32 embeddings (N, 768) for a list of PIL RGB images."""
        torch = self._torch
        all_vecs: List[np.ndarray] = []
        total = len(images)
        with torch.inference_mode():
            for i in range(0, total, batch_size):
                batch = torch.stack([
                    self.preprocess(img.convert("RGB")) for img in images[i : i + batch_size]
                ])
                feats = self.model(batch).cpu().numpy().astype(np.float32)
                norms = np.linalg.norm(feats, axis=1, keepdims=True) + 1e-8
                all_vecs.append(feats / norms)
                done = min(i + batch_size, total)
                if total >= 128 and (done == total or done % 320 == 0):
                    print(f"[backbone] Embedded {done}/{total} views...", flush=True)
        return np.vstack(all_vecs)

    def embed_single_tta(self, img: Image.Image) -> np.ndarray:
        """Test-time augmentation (original + horizontal flip) matching validation/test evaluation."""
        rgb = ImageOps.exif_transpose(img).convert("RGB")
        views = [rgb, ImageOps.mirror(rgb)]
        vecs = self.embed_pil_batch(views, batch_size=2)
        avg = np.mean(vecs, axis=0)
        return (avg / (np.linalg.norm(avg) + 1e-8)).astype(np.float32)


def get_embedder() -> DeepVisionEmbedder:
    """Return cached singleton DeepVisionEmbedder."""
    global _BACKBONE_SINGLETON
    if _BACKBONE_SINGLETON is None:
        _BACKBONE_SINGLETON = DeepVisionEmbedder()
    return _BACKBONE_SINGLETON


def generate_training_views(img: Image.Image) -> List[Image.Image]:
    """Generate 3 clean, border-free dermatological views (no black rotation wedges)."""
    rgb = ImageOps.exif_transpose(img).convert("RGB")
    w, h = rgb.size
    mw, mh = int(w * 0.08), int(h * 0.08)
    zoom = rgb.crop((mw, mh, max(mw + 16, w - mw), max(mh + 16, h - mh)))
    return [rgb, ImageOps.mirror(rgb), zoom]


def extract_hybrid_feature_dim() -> Tuple[int, str]:
    """Return expected deep embedding dimension and backbone name."""
    return DeepVisionEmbedder.EMBEDDING_DIM, DeepVisionEmbedder.BACKBONE_NAME
