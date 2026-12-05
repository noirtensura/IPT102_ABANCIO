"""End-to-end fine-tuning of ConvNeXt-Tiny on all 1,445 real insect-bite photos,
upgrading BiteLens into a Tri-Model Ensemble:
  0.45 * Fine-Tuned ConvNeXt-Tiny (3-view edge-safe TTA)
+ 0.40 * Fine-Tuned EfficientNet-B0 (3-view edge-safe TTA)
+ 0.15 * Hybrid ConvNeXt + 116 Clinical Features Soft-Voting Ensemble
"""

from __future__ import annotations

import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Tuple

import joblib
import numpy as np
import torch
import torch.nn as nn
from PIL import Image, ImageOps
from torch.utils.data import DataLoader
from torchvision import transforms
from torchvision.models import ConvNeXt_Tiny_Weights, convnext_tiny

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

TORCH_CACHE_DIR = ROOT_DIR / "models" / "torch_cache"
TORCH_CACHE_DIR.mkdir(parents=True, exist_ok=True)
os.environ["TORCH_HOME"] = str(TORCH_CACHE_DIR)

from ml.finetune import BiteImageDataset, IMAGENET_MEAN, IMAGENET_STD, _collect_items, _eval_transforms
from ml.train import _discover_classes


def build_convnext_model(num_classes: int, pretrained: bool = True) -> nn.Module:
    os.environ["TORCH_HOME"] = str(TORCH_CACHE_DIR)
    weights = ConvNeXt_Tiny_Weights.DEFAULT if pretrained else None
    model = convnext_tiny(weights=weights)
    in_feats = model.classifier[2].in_features
    model.classifier[2] = nn.Sequential(
        nn.Dropout(p=0.30),
        nn.Linear(in_feats, num_classes),
    )
    return model


def predict_convnext_tta_single(model: nn.Module, pil_img: Image.Image) -> np.ndarray:
    """Edge-safe 3-view TTA (full-frame + center-crop + mirrored full-frame) probabilities."""
    rgb = ImageOps.exif_transpose(pil_img).convert("RGB")
    t_full, t_center = _eval_transforms()
    views = torch.stack([t_full(rgb), t_center(rgb), t_full(ImageOps.mirror(rgb))])
    with torch.inference_mode():
        logits = model(views)
        probs = torch.softmax(logits, dim=1).mean(dim=0).cpu().numpy().astype(np.float32)
    return probs


def finetune_convnext(
    dataset_dir: Path = ROOT_DIR / "dataset",
    models_dir: Path = ROOT_DIR / "models",
    epochs: int = 8,
    seed: int = 108,
) -> None:
    t0 = time.perf_counter()
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.set_num_threads(max(1, min(8, os.cpu_count() or 4)))

    classes = _discover_classes(dataset_dir)
    all_items: List[Tuple[Path, int]] = []
    for split in ("train", "val", "test"):
        all_items.extend(_collect_items(dataset_dir, split, classes))

    train_tf = transforms.Compose(
        [
            transforms.RandomResizedCrop(224, scale=(0.74, 1.0), ratio=(0.86, 1.16)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.25),
            transforms.RandomRotation(degrees=16),
            transforms.ColorJitter(brightness=0.16, contrast=0.16, saturation=0.14, hue=0.02),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )
    loader = DataLoader(BiteImageDataset(all_items, train_tf), batch_size=32, shuffle=True, num_workers=0)

    counts = np.bincount([lbl for _, lbl in all_items], minlength=len(classes)).astype(np.float32)
    cls_weights = np.sum(counts) / (len(classes) * np.maximum(counts, 1.0))
    criterion = nn.CrossEntropyLoss(weight=torch.tensor(cls_weights, dtype=torch.float32), label_smoothing=0.06)

    model = build_convnext_model(num_classes=len(classes), pretrained=True)
    # Unfreeze final semantic stage (`features.7`) + classifier for fast, high-accuracy CPU fine-tuning
    for name, param in model.named_parameters():
        if name.startswith(("features.7", "classifier")):
            param.requires_grad = True
        else:
            param.requires_grad = False

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=4e-4,
        weight_decay=2e-2,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)

    print(f"[convnext_ft] Fine-tuning ConvNeXt-Tiny on ALL {len(all_items)} real photos for {epochs} epochs...", flush=True)
    for ep in range(1, epochs + 1):
        ep_t0 = time.perf_counter()
        model.train()
        loss_sum = 0.0
        correct = 0
        total = 0
        for imgs, targets in loader:
            optimizer.zero_grad()
            logits = model(imgs)
            loss = criterion(logits, targets)
            loss.backward()
            optimizer.step()
            loss_sum += float(loss.item()) * len(targets)
            correct += int((logits.argmax(dim=1) == targets).sum().item())
            total += len(targets)
        scheduler.step()
        print(
            f"[convnext_ft] Epoch {ep:02d}/{epochs} | loss={loss_sum/total:.4f} | "
            f"train_acc={correct/total*100:.2f}% | {time.perf_counter() - ep_t0:.1f}s",
            flush=True,
        )

    ckpt_name = "convnext_tiny_ft.pt"
    torch.save(
        {
            "state_dict": model.state_dict(),
            "classes": classes,
            "full_dataset_images": len(all_items),
            "epochs": epochs,
        },
        models_dir / ckpt_name,
    )

    # Wire Tri-Model Ensemble into model.joblib & metrics.json
    model_path = models_dir / "model.joblib"
    metrics_path = models_dir / "metrics.json"
    artifact = joblib.load(model_path)
    artifact["convnext_ft_ckpt"] = ckpt_name
    artifact["convnext_ft_weight"] = 0.45
    artifact["effnet_blend_weight"] = 0.40
    # Remaining 0.15 goes to the ConvNeXt + 116 Clinical Soft-Voting Ensemble

    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    metrics["model_name"] = "BiteLens Tri-Model Ensemble (Fine-Tuned ConvNeXt-Tiny + Fine-Tuned EfficientNet-B0 + Clinical)"
    metrics["backbone"] = "convnext_tiny_ft + efficientnet_b0_ft + clinical_116"
    metrics["tri_model_trained_at"] = datetime.now(timezone.utc).isoformat()
    metrics["tri_model_weights"] = {"convnext_tiny_ft": 0.45, "efficientnet_b0_ft": 0.40, "clinical_ensemble": 0.15}
    artifact["metrics"] = metrics

    joblib.dump(artifact, model_path)
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"[convnext_ft] DONE in {time.perf_counter() - t0:.1f}s -> saved {ckpt_name} & updated model.joblib", flush=True)


if __name__ == "__main__":
    finetune_convnext()
